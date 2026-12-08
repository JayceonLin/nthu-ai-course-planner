"""排課 Agent：從候選清單排出 A/B/C 三個方案（PlanSet），收到程式檢查的回饋就修正。

訊息的排法刻意讓 llama-server 的 prompt 快取能重複使用：
    [system 規則] [user 學生資料＋候選課] → 第 1 次輸出
    … + [assistant 上一次的 JSON] [user 檢查回饋] → 第 2 次輸出
前面不變的部分（最長的候選課清單）在修正輪不用重新讀入。
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from planner.llm import CallInfo, LLMClient
from planner.models import Candidate, Constraint, GapItem, PlanSet, RuleNote, StudentProfile
from planner.timecode import day_name, describe_slots, format_slots, to_timecode
from planner.tools.gap import format_gaps

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
CATEGORY_NAMES = {"required": "必修", "dept_elective": "系選修", "ge": "通識", "interest": "興趣"}


def describe_constraint(c: Constraint, titles: dict[str, str] | None = None) -> str:
    """把限制條件寫成給 LLM 看的一句話。"""
    titles = titles or {}
    p = c.params

    def label(code: str) -> str:
        return f"{titles[code]}（{code}）" if code in titles else code

    text = {
        "avoid_slots": lambda: f"不要排在這些時段：{format_slots(p['slots'])}",
        "free_day": lambda: f"{day_name(p['day'])}整天不排課",
        "credit_range": lambda: f"總學分 {p['min']:g}–{p['max']:g}",
        "must_include": lambda: "一定要修：" + "、".join(label(s) for s in p["subject_codes"]),
        "must_exclude": lambda: "不要修：" + "、".join(label(s) for s in p["subject_codes"]),
        "prefer_topic": lambda: f"偏好和「{p['topic']}」相關的課",
        "max_days_per_week": lambda: f"一週最多上課 {p['n']} 天",
    }[c.kind]()
    return text + (f"（學生說：「{c.source_text}」）" if c.source_text else "")


def candidate_table(candidates: Iterable[Candidate]) -> str:
    rows = ["科號｜課名｜學分｜時間｜類別｜可補的缺口"]
    for c in candidates:
        when = f"{to_timecode(c.slots)}：{describe_slots(c.slots)}" if c.slots else "無固定時間"
        fills = c.fills_group + (f"（符合偏好：{c.topic}）" if c.topic else "")
        rows.append(f"{c.course_id}｜{c.title}｜{c.credits:g}｜{when}｜{CATEGORY_NAMES[c.category]}｜{fills}")
    return "\n".join(rows)


class Scheduler:
    agent = "scheduler"

    def __init__(self, llm: LLMClient, *, thinking: bool = True, temperature: float = 0.4,
                 max_tokens: int = 10000, retries: int = 1, repair_thinking: bool | str | None = None):
        self.llm = llm
        self.thinking = thinking
        # True／False：修正輪都推理／都不推理；"after_first"：第一次修正不推理，還修不好才開推理
        self.repair_thinking = thinking if repair_thinking is None else repair_thinking
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries

    @classmethod
    def from_config(cls, llm: LLMClient, cfg: dict) -> "Scheduler":
        a = cfg["agents"]["scheduler"]
        return cls(llm, thinking=a.get("thinking", True), temperature=a.get("temperature", 0.4),
                   max_tokens=a.get("max_tokens", 10000), repair_thinking=a.get("repair_thinking"))

    def initial_messages(
        self,
        profile: StudentProfile,
        constraints: list[Constraint],
        gaps: list[GapItem],
        candidates: list[Candidate],
        credit_limits: tuple[float, float],
        subject_titles: dict[str, str] | None = None,
        rule_notes: list[RuleNote] | None = None,
    ) -> list[dict]:
        lo, hi = credit_limits
        system = (PROMPT_DIR / "scheduler_system.md").read_text(encoding="utf-8").format(
            credit_min=f"{lo:g}", credit_max=f"{hi:g}")
        hard = [describe_constraint(c, subject_titles) for c in constraints if c.hard and c.kind != "credit_range"]
        soft = [describe_constraint(c, subject_titles) for c in constraints if not c.hard]
        semester = profile.target_semester
        user = "\n".join([
            "## 學生",
            f"{profile.dept} {profile.degree}，適用 {profile.entry_year} 學年度科目表，"
            f"要排 {semester[:3]} 學年度第 {semester[3:4]} 學期的課（{profile.year_level()} 年級）。",
            "",
            "## 畢業缺口",
            format_gaps(gaps),
            "",
            "## 限制條件",
            "硬性（一定要遵守）：",
            *(f"- {h}" for h in hard or ["無"]),
            "軟性（盡量做到）：",
            *(f"- {s}" for s in soft or ["無"]),
            "",
            "## 學分範圍",
            f"每個方案 {lo:g}–{hi:g} 學分",
            "",
            *(["## 相關規定（規定分析的結果）", *(f"- {n.rule}" for n in rule_notes), ""] if rule_notes else []),
            f"## 候選課程（共 {len(candidates)} 門）",
            candidate_table(candidates),
        ])
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def thinking_for(self, repair_round: int) -> bool:
        """第 repair_round 次修正要不要推理（0 = 第一次排課）。

        12/2 加測：修正都不推理快 20–40%，但最難修的 P5 常修不好（推理 4/4、不推理 1/4），
        所以多一個折衷 "after_first"：第一次修正不推理（多數情況這樣就修好），第二次起才推理。
        """
        if repair_round <= 0:
            return self.thinking
        if self.repair_thinking == "after_first":
            return self.thinking and repair_round >= 2
        return bool(self.repair_thinking)

    def propose(self, messages: list[dict], *, repair: bool = False,
                repair_round: int | None = None) -> tuple[PlanSet, CallInfo, str]:
        """repair_round：第幾次修正（0 = 第一次排課）；只給 repair=True 時當作第 1 次修正。"""
        k = repair_round if repair_round is not None else (1 if repair else 0)
        return self.llm.structured(messages, PlanSet, thinking=self.thinking_for(k), temperature=self.temperature,
                                   max_tokens=self.max_tokens, retries=self.retries, agent=self.agent)

    @staticmethod
    def revise(messages: list[dict], last_output: str, feedback: str) -> list[dict]:
        """在原本的對話後面接上一次輸出與檢查回饋（前面不動，才能沿用 prompt 快取）。"""
        return messages + [
            {"role": "assistant", "content": last_output},
            {"role": "user", "content": feedback + "\n\n請依同樣的 JSON 格式輸出修正後完整的三個方案。"},
        ]
