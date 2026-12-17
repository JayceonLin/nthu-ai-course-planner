"""對話協調 Agent：把學生說的需求轉成條件，排完之後陪學生調整方案。

- 解析需求（parse）：模型只輸出「語意」層級的欄位（哪幾天、上午／下午、幾學分、課名），
  時間碼與科目代碼由程式換算，避免模型在推理關閉時算錯星期或節次（11/30 bench 實測過）。
- 對話（chat）：用工具查資料再回答，不自己編課。update_constraints 改條件、replan 請介面重新排課、
  explain_course／compare_plans／find_alternatives 查課。
- 只把學生「說出來」的需求轉成條件，不自行加條件；不清楚時一次只問一件事。
"""

from __future__ import annotations

import difflib
import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from planner.llm import CallInfo, LLMClient
from planner.models import Constraint
from planner.timecode import DAY_PARTS, PERIODS, TimecodeError, normalize_day
from planner.tools.plan_tools import (PlanView, compare_plans, explain_course, find_alternatives,
                                      numbered_constraints, plans_overview)

Kind = Literal["free_day", "avoid_slots", "credit_range", "must_include", "must_exclude", "prefer_topic",
               "max_days_per_week"]
Weekday = Literal["一", "二", "三", "四", "五", "六", "日"]
Part = Literal["morning", "noon", "afternoon", "evening"]
WEEKDAYS = "MTWRF"


class Need(BaseModel):
    """模型看到的條件格式（語意欄位），由程式轉成 Constraint。"""

    kind: Kind
    hard: bool = Field(description="「一定、不能、必須、要打工」等是 true；「想、希望、盡量、最好」是 false")
    source_text: str = Field(description="學生的原話（相關的那一小段）")
    days: list[Weekday] = Field(default_factory=list, description="星期，寫「一」到「五」；沒指定星期就空清單")
    parts: list[Part] = Field(default_factory=list, description="時段：morning 上午 1–4 節、noon 中午、"
                                                                 "afternoon 下午 5–8 節、evening 晚上")
    periods: list[str] = Field(default_factory=list, description="指定節次，例如早八 = [\"1\"]")
    min_credits: float | None = None
    max_credits: float | None = None
    course_names: list[str] = Field(default_factory=list, description="課名，照學生說的寫")
    topic: str = ""
    n: int | None = Field(default=None, description="一週最多上課幾天")


class ParsedNeeds(BaseModel):
    needs: list[Need]
    question: str = Field(description="需求不清楚、需要反問時寫一個問題（一次只問一件事）；不需要就空字串")


PARSE_SYSTEM = """你是排課助理的對話協調員。把學生這段話裡「說出來」的排課需求轉成條件，不要自己加學生沒說的條件。

kind 種類與要填的欄位：
- free_day：某天整天不排課 → days
- avoid_slots：避開某些時段 → days（不寫代表週一到週五每天）＋ parts 或 periods。
  上午 = morning（1–4 節）、中午 = noon、下午 = afternoon（5–8 節）、晚上 = evening（9 節以後）；
  早八、第一節、「不想太早」「起不來」= periods ["1"]（只避開第 1 節）；說「上午／早上都不要」才是整個上午
- credit_range：學分範圍 → min_credits、max_credits（只說上限就只填 max_credits）
- must_include／must_exclude：一定要修／不想修的課 → course_names（照學生說的課名）
- prefer_topic：偏好的主題或領域 → topic
- max_days_per_week：一週最多上幾天課 → n

hard：「一定、不能、必須、要打工、要實習」是 true；「想、希望、盡量、最好、可以的話」是 false。
source_text：抄學生的原話（相關的那一小段）。
說法太模糊、會影響排課時（例如「早上不想太早」），在 question 寫一個反問，條件先照最合理的解讀列出並設 hard=false。
沒有任何排課需求就輸出空清單。"""

CHAT_SYSTEM = """你是「AI 排課助理」的對話協調員，幫學生調整下學期的排課方案。

規則：
- 課程的時間、學分、類別、在哪個方案、能不能替換，一律用工具查，不要自己編課或猜時間。
- 學生要改條件（加、刪、改成硬性或軟性）就呼叫 update_constraints；
  學生想看新的課表（例如「幫我重排」「那就這樣排」），或改完條件後學生要求套用，就呼叫 replan。
  replan 要花幾分鐘，學生只是問問題時不要呼叫。
- 「如果…會怎樣」「…會有影響嗎」是在問影響，不是要改：說明目前方案裡哪些課會受影響，
  最後問學生要不要改條件重排；這時不要呼叫 update_constraints 或 replan。
- 比較方案一律呼叫 compare_plans，不要只看下面的摘要。
- 問某天某時段有沒有課，看下面「每天的課」直接回答，第一句先講有或沒有。
- 只把學生說出來的需求變成條件，不要自己加。需求不清楚時，一次只問一件事。
- 回答用繁體中文，簡短直接；提到課就寫課名。"""


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties,
                                                            "required": required}}}


PLAN_ID = {"type": "string", "enum": ["A", "B", "C"]}
TOOLS = [
    _fn("update_constraints", "新增、刪除條件，或把條件改成硬性／軟性。編號是目前條件清單的編號。",
        {"add": {"type": "array", "items": Need.model_json_schema(), "description": "要新增的條件"},
         "remove": {"type": "array", "items": {"type": "integer"}, "description": "要刪除的條件編號"},
         "make_hard": {"type": "array", "items": {"type": "integer"}},
         "make_soft": {"type": "array", "items": {"type": "integer"}}}, []),
    _fn("replan", "用目前的條件重新排課（會花幾分鐘）。", {}, []),
    _fn("explain_course", "查一門課的時間、學分、類別、補哪個缺口、在哪個方案與排進來的理由。",
        {"course": {"type": "string", "description": "課名或課號"}}, ["course"]),
    _fn("compare_plans", "比較兩個方案的差異：課、學分、上課天數。", {"a": PLAN_ID, "b": PLAN_ID}, ["a", "b"]),
    _fn("find_alternatives", "某個方案裡的一門課（例如沒抽到）可以換成哪些不衝堂的課。",
        {"plan": PLAN_ID, "course": {"type": "string"}}, ["plan", "course"]),
]


# ---------------------------------------------------------------- 語意欄位 → Constraint

CourseResolver = Callable[[str], "tuple[str, str] | None"]       # 課名 → (科目代碼, 正式課名)


def course_resolver(conn: sqlite3.Connection, semester: str) -> CourseResolver:
    """課名 → 科目代碼：先找目標學期有開的課，再找所有學期；完全相同 > 包含 > 相似度 0.75 以上。"""
    rows = conn.execute("SELECT subject_code, title, semester FROM courses ORDER BY semester = ? DESC, semester DESC",
                        (semester,)).fetchall()
    titles: dict[str, str] = {}
    for code, title, _ in rows:
        titles.setdefault(code, title)

    def norm(t: str) -> str:
        return re.sub(r"[\s（）()「」]", "", t)

    def resolve(name: str) -> tuple[str, str] | None:
        q = norm(name)
        if not q:
            return None
        code = re.sub(r"\s+", "", name).upper()
        if code in titles:
            return code, titles[code]
        for code, title in titles.items():
            if norm(title) == q:
                return code, title
        hits = [(code, title) for code, title in titles.items() if q in norm(title)]
        if hits:
            return min(hits, key=lambda h: len(h[1]))
        scored = sorted(((difflib.SequenceMatcher(None, q, norm(t)).ratio(), c, t) for c, t in titles.items()),
                        reverse=True)
        if scored and scored[0][0] >= 0.75:
            return scored[0][1], scored[0][2]
        return None

    return resolve


def needs_to_constraints(needs: list[Need], resolve: CourseResolver | None = None) -> tuple[list[Constraint], list[str]]:
    """語意欄位轉成 Constraint；轉不了的回傳說明（給介面提醒學生）。"""
    out: list[Constraint] = []
    notes: list[str] = []
    for n in needs:
        try:
            out += _convert(check_with_text(n), resolve, notes)
        except (ValueError, TimecodeError, ValidationError) as e:
            notes.append(f"「{n.source_text}」沒辦法轉成條件：{str(e).splitlines()[0]}")
    return out, notes


_CN_DAYS = "一二三四五六日"
_DAY_RANGE = re.compile(r"(?:週|星期|禮拜)([一二三四五六日天])\s*(?:到|至|~|～|-|－)\s*(?:週|星期|禮拜)?([一二三四五六日天])")
_DAY_ONE = re.compile(r"(?:週|星期|禮拜)([一二三四五六日天])")
_PART_HINTS = [("早八", None, ["1"]), ("第一節", None, ["1"]), ("第1節", None, ["1"]), ("上午", "morning", None),
               ("早上", "morning", None), ("中午", "noon", None), ("下午", "afternoon", None), ("晚上", "evening", None)]


def days_in_text(text: str) -> list[str]:
    """學生原話裡提到的星期（「週一到週三」會展開），回傳「一」「二」…。"""
    out: list[str] = []
    for a, b in _DAY_RANGE.findall(text):
        i, j = _CN_DAYS.index(a.replace("天", "日")), _CN_DAYS.index(b.replace("天", "日"))
        out += list(_CN_DAYS[i:j + 1])
    text = _DAY_RANGE.sub("", text)
    out += [d.replace("天", "日") for d in _DAY_ONE.findall(text)]
    return list(dict.fromkeys(out))


def check_with_text(n: Need) -> Need:
    """用學生的原話核對模型填的欄位：原話有寫星期就以原話為準；時段沒填就從原話補。

    12/1 實測：「週三下午想空出來」模型漏填星期，變成「每天下午不排課」。
    """
    update: dict = {}
    said = days_in_text(n.source_text)
    if said and n.kind in ("free_day", "avoid_slots") and said != list(n.days):
        update["days"] = said
    parts = list(dict.fromkeys(p for word, p, _ in _PART_HINTS if p and word in n.source_text))
    periods = [x for word, _, ps in _PART_HINTS if ps and word in n.source_text for x in ps]
    if n.kind == "avoid_slots" and not n.parts and not n.periods and (parts or periods):
        update.update(parts=parts, periods=periods)
    if n.kind == "free_day" and (parts or periods):
        # 「週三下午想空出來」只要空下午，不是整天（12/1 實測模型會填成 free_day）
        update.update(kind="avoid_slots", parts=parts, periods=periods)
    return n.model_copy(update=update) if update else n


def _to_cn_day(day) -> str:
    """工具呼叫的參數沒有格式限制，模型可能寫 Fri、週五、F，一律換成「五」。"""
    try:
        return _CN_DAYS["MTWRFSU".index(normalize_day(str(day)))]
    except (TimecodeError, ValueError):
        return str(day)


def _days(n: Need) -> list[str]:
    return [normalize_day(d) for d in n.days]


def _convert(n: Need, resolve: CourseResolver | None, notes: list[str]) -> list[Constraint]:
    base = {"hard": n.hard, "source_text": n.source_text}
    if n.kind == "free_day" or (n.kind == "avoid_slots" and n.days and not n.parts and not n.periods):
        if not n.days:
            raise ValueError("沒有說是哪一天")
        return [Constraint(kind="free_day", params={"day": d}, **base) for d in _days(n)]
    if n.kind == "avoid_slots":
        wanted = {q for part in n.parts for q in DAY_PARTS[part]} | {str(p) for p in n.periods}
        periods = [p for p in PERIODS if p in wanted]
        if not periods:
            raise ValueError("沒有說是哪個時段")
        days = _days(n) or list(WEEKDAYS)
        return [Constraint(kind="avoid_slots", params={"slots": [d + p for d in days for p in periods]}, **base)]
    if n.kind == "credit_range":
        if n.min_credits is None and n.max_credits is None:
            raise ValueError("沒有說幾學分")
        return [Constraint(kind="credit_range", params={"min": n.min_credits or 0, "max": n.max_credits or 99},
                           **base)]
    if n.kind in ("must_include", "must_exclude"):
        codes = []
        for name in n.course_names:
            hit = resolve(name) if resolve else None
            if hit is None:
                notes.append(f"找不到「{name}」這門課，請改用課號或完整課名")
            else:
                codes.append(hit[0])
        return [Constraint(kind=n.kind, params={"subject_codes": codes}, **base)] if codes else []
    if n.kind == "prefer_topic":
        if not n.topic.strip():
            raise ValueError("沒有說是什麼主題")
        return [Constraint(kind="prefer_topic", params={"topic": n.topic.strip()}, **base)]
    if n.kind == "max_days_per_week":
        if n.n is None:
            raise ValueError("沒有說幾天")
        return [Constraint(kind="max_days_per_week", params={"n": n.n}, **base)]
    raise ValueError(f"不認得的條件種類 {n.kind}")


# ---------------------------------------------------------------- Agent

@dataclass
class ParseResult:
    constraints: list[Constraint]
    question: str
    notes: list[str]
    info: CallInfo | None


@dataclass
class ChatReply:
    text: str
    constraints: list[Constraint]
    replan: bool = False
    tool_log: list[dict] = field(default_factory=list)
    calls: list[CallInfo] = field(default_factory=list)


def apply_update(constraints: list[Constraint], args: dict,
                 resolve: CourseResolver | None) -> tuple[list[Constraint], list[str]]:
    """update_constraints 的實作。編號從 1 開始；先改硬軟、再刪、最後加。"""
    notes: list[str] = []
    out = list(constraints)
    n = len(out)

    def valid(ids) -> list[int]:
        good = []
        for i in ids if isinstance(ids, list) else [ids] if ids else []:
            k = int(i) if isinstance(i, (int, float)) or (isinstance(i, str) and i.strip().isdigit()) else None
            if k is not None and 1 <= k <= n:
                good.append(k)
            else:
                notes.append(f"沒有第 {i} 條條件")
        return good

    for i in valid(args.get("make_hard")):
        out[i - 1] = out[i - 1].model_copy(update={"hard": True})
    for i in valid(args.get("make_soft")):
        out[i - 1] = out[i - 1].model_copy(update={"hard": False})
    drop = set(valid(args.get("remove")))
    out = [c for i, c in enumerate(out, start=1) if i not in drop]
    needs = []
    for raw in args.get("add") or []:
        try:
            if isinstance(raw, dict):
                raw = {"source_text": "", **raw}            # 對話時模型常漏寫原話，不要因此整條失敗
                if raw.get("days"):
                    raw["days"] = [_to_cn_day(d) for d in raw["days"]]
            needs.append(Need.model_validate(raw))
        except ValidationError as e:
            notes.append(f"新增的條件格式不對：{str(e).splitlines()[0]}")
    added, more = needs_to_constraints(needs, resolve)
    # 學分範圍、一週最多幾天只能有一條：新的取代舊的（12/1 測試：「學分改成 15 到 18」模型只新增不刪除，
    # 反覆呼叫 update_constraints 到用完回合，沒有重排）
    single = {c.kind for c in added} & {"credit_range", "max_days_per_week"}
    if single:
        replaced = [c for c in out if c.kind in single]
        out = [c for c in out if c.kind not in single]
        if replaced:
            more.append("已取代原本的" + "、".join(dict.fromkeys(
                "學分範圍" if c.kind == "credit_range" else "上課天數上限" for c in replaced)))
    return out + added, notes + more


FINAL_NUDGE = "上面的工具結果已經夠了，請不要再查，直接根據這些結果回答我剛剛的問題。"


class Coordinator:
    agent = "coordinator"

    def __init__(self, llm: LLMClient, *, temperature: float = 0.3, resolve: CourseResolver | None = None,
                 max_tool_rounds: int = 5):
        self.llm, self.temperature, self.resolve = llm, temperature, resolve
        self.max_tool_rounds = max_tool_rounds

    @classmethod
    def from_config(cls, llm: LLMClient, cfg: dict, resolve: CourseResolver | None = None) -> "Coordinator":
        a = cfg["agents"]["coordinator"]
        return cls(llm, temperature=a.get("temperature", 0.3), resolve=resolve)

    def parse(self, text: str) -> ParseResult:
        """學生的需求文字 → 條件清單（推理關閉）。"""
        if not text.strip():
            return ParseResult([], "", [], None)
        messages = [{"role": "system", "content": PARSE_SYSTEM}, {"role": "user", "content": text.strip()}]
        parsed, info, _ = self.llm.structured(messages, ParsedNeeds, thinking=False, temperature=self.temperature,
                                              max_tokens=2000, agent=self.agent)
        constraints, notes = needs_to_constraints(parsed.needs, self.resolve)
        return ParseResult(constraints, parsed.question.strip(), notes, info)

    def chat(self, message: str, history: list[dict], view: PlanView) -> ChatReply:
        """一輪對話：可能呼叫多次工具，最後回一段話。history 是之前的 user／assistant 訊息。"""
        state = ("## 目前的條件\n" + numbered_constraints(view.constraints) +
                 "\n\n## 目前的方案\n" + plans_overview(view))
        messages = [{"role": "system", "content": CHAT_SYSTEM + "\n\n" + state}, *history[-8:],
                    {"role": "user", "content": message}]
        reply = ChatReply(text="", constraints=list(view.constraints))
        for _ in range(self.max_tool_rounds):
            res = self.llm.tool_calls(messages, TOOLS, thinking=False, temperature=self.temperature,
                                      max_tokens=1500, agent=self.agent)
            reply.calls.append(res.info)
            if not res.tool_calls:
                reply.text = res.content.strip()
                break
            messages.append({"role": "assistant", "content": res.content or "", "tool_calls": [
                {**c, "function": {**c["function"], "arguments": json.dumps(c["function"].get("arguments") or {},
                                                                            ensure_ascii=False)}}
                for c in res.tool_calls]})
            for call in res.tool_calls:
                name = call["function"]["name"]
                args = call["function"].get("arguments") or {}
                if not isinstance(args, dict):
                    args = {}
                result = self._run_tool(name, args, view, reply)
                reply.tool_log.append({"tool": name, "args": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": result})
            if reply.replan:
                break
        if not reply.text and not reply.replan and reply.tool_log:
            # 12/14 Demo：問「方案 A 的課如果沒抽到怎麼辦？」，模型每門課各查一次替代課，5 回合用完都沒有回話
            # → 再問一次、這次不給工具，請它根據已經查到的結果直接回答
            res = self.llm.chat(messages + [{"role": "user", "content": FINAL_NUDGE}], thinking=False,
                                temperature=self.temperature, max_tokens=1500, agent=self.agent)
            reply.calls.append(res.info)
            reply.text = res.content.strip()
        if not reply.text:
            reply.text = "好，我用新的條件重新排課，大約要幾分鐘。" if reply.replan else "我整理好了，有需要再跟我說。"
        return reply

    def _run_tool(self, name: str, args: dict, view: PlanView, reply: ChatReply) -> str:
        if name == "update_constraints":
            reply.constraints, notes = apply_update(reply.constraints, args, self.resolve)
            view.constraints = reply.constraints
            return "更新後的條件：\n" + numbered_constraints(reply.constraints) + \
                   ("\n注意：" + "；".join(notes) if notes else "")
        if name == "replan":
            reply.replan = True
            return "已排入重新排課（介面會在這次回覆後開始，大約幾分鐘）。"
        if name == "explain_course":
            return explain_course(view, str(args.get("course", "")))
        if name == "compare_plans":
            return compare_plans(view, str(args.get("a", "A")), str(args.get("b", "B")))
        if name == "find_alternatives":
            return find_alternatives(view, str(args.get("plan", "A")), str(args.get("course", "")))
        return f"沒有這個工具：{name}"
