"""V3：用 LangGraph 串起多 Agent 排課流程。

    intake → analyze → confirm ─┬→ rules → schedule → check ─┬→ review ─┬→ finalize
                ↑               │              ↑             │          │
                └── 學生改了選擇 ┘              └─ 有違規／審查有 high 問題（還有修正輪數）

- intake：讀學生資料（之後成績單解析也放這裡）。學號只在這裡用來決定科目表年度，不會進任何 prompt。
- analyze：算畢業缺口、可重疊採計的課、候選課、學分上下限（全部是程式，不呼叫模型）。
- confirm：interrupt 暫停，讓學生確認年級、選擇重疊的課要算在哪一區；改了就回 analyze 重算。
- rules：規定分析 Agent（檢索教務章則＋模型整理重點）。
- schedule：排課 Agent。check：程式檢查，違規就退回修正。
- review：審查 Agent，只看通過檢查的方案；有 high 問題且還有輪數就退回修正。
- finalize：整理結果。依審查意見修改後反而沒通過檢查時，改回上一版通過檢查的方案（審查不能推翻檢查）。

檢查與審查共用修正輪數（config 的 graph.max_rounds）。
狀態只存在記憶體（InMemorySaver），成績單內容與學號不會寫到檔案或資料庫。
"""

from __future__ import annotations

import json
import operator
import re
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ValidationError

from planner import db, models
from planner.agents.reviewer import Reviewer, format_issue, format_review_feedback, high_issues
from planner.agents.rules_analyst import RulesAnalyst
from planner.agents.scheduler import Scheduler
from planner.config import school_credit_limits
from planner.llm import LLMClient, LLMError
from planner.models import (Candidate, Constraint, CountingChoice, GapItem, PlanSet, ReviewReport, RuleNote,
                            StudentProfile, TakenCourse, Violation)
from planner.pipeline import PlanningRun
from planner.tools.candidates import CandidatePool, build_candidates_from_db, relax_exclusive_musts
from planner.tools.checker import (CheckContext, build_check_context, check_plans, count_by_code, format_feedback,
                                   resolve_credit_limits)
from planner.tools.gap import (compute_gaps_from_db, find_overlaps_from_db, format_gaps, format_overlaps,
                               required_group_ids_from_db)
from planner.tools.repair import replacement_hints
from planner.tools.rules_rag import RulesIndex
from planner.tools.transcript import TRANSFER_PREFIX, build_profile, known_subjects, parse_transcript

NODES = ("intake", "analyze", "confirm", "rules", "schedule", "check", "review", "finalize")


class PlannerState(TypedDict, total=False):
    upload: dict | None             # 成績單檔案 {"name", "data"}，intake 讀完就清掉
    skip_confirm: bool              # 對話調整重排時不再停下來確認
    context: dict                   # 沒有 profile 時建立用：dept、degree、target_semester、student_id（可省略）
    transcript: dict                # 成績單讀取摘要（方法、門數、抵免、休學、警告），只在記憶體
    waivable: list[dict]            # 還沒修過的必修（給有抵免學分的人勾選）
    profile: StudentProfile
    constraints: list[Constraint]
    progress: list[GapItem]         # 每一項要求的進度（含已完成的），給介面畫進度條
    confirmed: bool
    reanalyze: bool
    school_limits: list[float]
    credit_limits: list[float]
    gaps: list[GapItem]
    overlaps: list[CountingChoice]
    candidates: list[Candidate]
    excluded: dict[str, int]
    notes: list[str]
    rule_notes: list[RuleNote]
    messages: list[dict]
    raw: str
    plans: PlanSet | None
    violations: list[Violation]
    review: ReviewReport | None
    clean: dict | None              # 最近一版通過檢查的方案 {"plans", "review", "round"}
    rounds: int                     # 已經排課幾次
    route: str
    error: str | None
    warnings: Annotated[list[str], operator.add]
    trace: Annotated[list[dict], operator.add]
    elapsed: Annotated[float, operator.add]
    result: dict


@dataclass
class GraphOptions:
    enable_check: bool = True
    enable_review: bool = True
    enable_rules: bool = True
    max_rounds: int = 3
    confirm: bool = True            # False：不暫停，直接用預設（批次評估用）

    @classmethod
    def from_config(cls, cfg: dict, **override) -> "GraphOptions":
        g = cfg["graph"]
        opts = cls(enable_check=g.get("enable_check", True), enable_review=g.get("enable_review", True),
                   enable_rules=g.get("enable_rules", True), max_rounds=g.get("max_rounds", 3))
        for k, v in override.items():
            if v is not None:
                setattr(opts, k, v)
        return opts

    @property
    def variant(self) -> str:
        off = [name for name, on in (("check", self.enable_check), ("review", self.enable_review),
                                     ("rules", self.enable_rules)) if not on]
        return "V3" + "".join(f"-{x}" for x in off)


@dataclass
class GraphDeps:
    conn: sqlite3.Connection
    llm: LLMClient
    cfg: dict
    index: RulesIndex | None = None
    options: GraphOptions = field(default_factory=GraphOptions)
    log: Callable[[str], None] = print
    repeatable_subjects: list[str] = field(default_factory=list)
    _ctx_cache: dict[str, CheckContext] = field(default_factory=dict)
    _known: dict[str, str] | None = None

    def llm_for(self, agent: str) -> LLMClient:
        """某個 Agent 用的模型。config 的 agents.<agent> 有 base_url 就另外連（V3′ 換審查模型用）。"""
        a = self.cfg.get("agents", {}).get(agent) or {}
        if a.get("base_url"):
            return LLMClient(a["base_url"], model=a.get("model", "local"), timeout=self.cfg["llm"].get("timeout", 600))
        return self.llm

    def known(self) -> dict[str, str]:
        if self._known is None:
            self._known = known_subjects(self.conn)
        return self._known

    def repeatable(self) -> list[str]:
        return list(self.repeatable_subjects) + list(self.cfg["checker"].get("repeatable_subjects") or [])

    def context(self, state: PlannerState) -> CheckContext:
        """檢查用的課程資料（同一份學生資料與候選課只建一次）。"""
        key = json.dumps([state["profile"].model_dump(), [c.model_dump() for c in state.get("constraints", [])],
                          [c.course_id for c in state["candidates"]]], ensure_ascii=False, sort_keys=True)
        if key not in self._ctx_cache:
            lo, hi = state["school_limits"]
            self._ctx_cache.clear()
            self._ctx_cache[key] = build_check_context(
                self.conn, state["profile"], state.get("constraints", []), school_min=lo, school_max=hi,
                candidates=state["candidates"], repeatable_subjects=self.repeatable(),
                similarity_threshold=self.cfg["checker"].get("similarity_threshold", 0.8))
        return self._ctx_cache[key]


def friendly_error(e: Exception) -> str:
    """Pydantic 的驗證錯誤只留第一則中文訊息（去掉「Value error,」與說明網址）。"""
    if isinstance(e, ValidationError):
        msg = e.errors()[0].get("msg", str(e))
        return msg.removeprefix("Value error, ")
    return str(e)


def _serializer() -> JsonPlusSerializer:
    """允許狀態裡出現 planner.models 的 Pydantic 模型（LangGraph 1.2 起要明確登記）。"""
    names = [n for n, obj in vars(models).items()
             if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == models.__name__]
    return JsonPlusSerializer(allowed_msgpack_modules=[("planner.models", n) for n in names])


def _timed(fn: Callable[[PlannerState], dict]) -> Callable[[PlannerState], dict]:
    def wrapper(state: PlannerState) -> dict:
        t0 = time.perf_counter()
        update = fn(state) or {}
        update["elapsed"] = time.perf_counter() - t0
        return update
    wrapper.__name__ = fn.__name__
    return wrapper


# ---------------------------------------------------------------- 確認步驟給前端的資料

def confirm_payload(state: PlannerState) -> dict:
    p = state["profile"]
    lo, hi = state["credit_limits"]
    return {
        "kind": "confirm",
        "target_semester": p.target_semester,
        "progress": [g.model_dump() for g in state.get("progress", [])],
        "student_id_prefix": p.student_id[:3] if p.student_id else "",
        "entry_year": p.entry_year,
        "year_level": p.year_level(),
        "grade_level": p.grade_level,
        "credit_limits": [lo, hi],
        "gaps": [g.model_dump() for g in state["gaps"]],
        "gaps_text": format_gaps(state["gaps"]),
        "overlaps": [c.model_dump() for c in state["overlaps"]],
        "overlaps_text": format_overlaps(state["overlaps"]),
        "notes": state.get("notes", []),
        "candidate_count": len(state["candidates"]),
        "constraints": [c.model_dump() for c in state.get("constraints", [])],
        "transcript": state.get("transcript"),
        "transfer_credits": sum(t.credits for t in p.taken if t.subject_code.startswith(TRANSFER_PREFIX)),
        "waivable": state.get("waivable", []),
        "question": "請確認年級與適用的科目表；可以算在兩個區塊的課，請選要算在哪一區；"
                    "這學期正在修的課請填上（當作會及格）；有抵免學分的話，勾選抵免了哪些必修。",
    }


def previous_semester(semester: str) -> str:
    """11520 → 11510；11510 → 11420（目標學期的前一個學期，也就是現在正在修的學期）。"""
    year, term = int(semester[:3]), semester[3]
    return f"{year}10" if term == "2" else f"{year - 1}20"


def apply_answer(profile: StudentProfile, overlaps: list[CountingChoice], answer: dict,
                 subject_info: Callable[[str], tuple[str, float] | None] | None = None) -> tuple[StudentProfile, list[str]]:
    """把學生在確認步驟的回答套用到學生資料。不合法的選擇略過並回傳說明。

    answer 可以有：count_as（重疊的課算哪區）、grade_level（年級）、
    in_progress（這學期正在修的科目代碼，當作會及格）、waived（抵免了的必修科目代碼）。
    """
    problems: list[str] = []
    count_as = dict(profile.count_as)
    options = {c.subject_code: c.options for c in overlaps}
    for subject, area in (answer.get("count_as") or {}).items():
        if subject not in options:
            problems.append(f"{subject} 不是可以選擇採計區塊的課，已略過")
        elif area not in options[subject]:
            problems.append(f"{subject} 只能算在 {'、'.join(options[subject])}，「{area}」已略過")
        else:
            count_as[subject] = area
    grade = answer.get("grade_level", profile.grade_level) or 0
    if grade and not 1 <= int(grade) <= 8:
        problems.append(f"年級 {grade} 不合理，已略過")
        grade = profile.grade_level

    taken = list(profile.taken)
    have = {t.subject_code for t in taken if t.passed}

    def add(codes, grade_text: str, semester: str) -> float:
        total = 0.0
        for raw in codes or []:
            code = re.sub(r"\s+", "", str(raw)).upper()
            if code in have:
                problems.append(f"{code} 已經在修課紀錄裡，略過")
                continue
            info = subject_info(code) if subject_info else None
            if info is None:
                problems.append(f"找不到科目 {code}，略過")
                continue
            title, credits = info
            taken.append(TakenCourse(subject_code=code, title=title, credits=credits, grade=grade_text,
                                     passed=True, semester=semester))
            have.add(code)
            total += credits
        return total

    add(answer.get("in_progress"), "修課中", previous_semester(profile.target_semester))
    waived = add(answer.get("waived"), "TR", "抵免")
    if waived:
        # 勾選的抵免科目從「沒列科目的抵免學分」裡扣掉，畢業總學分才不會重複算
        pool = sum(t.credits for t in taken if t.subject_code.startswith(TRANSFER_PREFIX))
        if waived > pool:
            problems.append(f"勾選的抵免科目共 {waived:g} 學分，比成績單上的抵免學分 {pool:g} 多，請確認")
        left = waived
        for i, t in enumerate(taken):
            if t.subject_code.startswith(TRANSFER_PREFIX) and left > 0:
                used = min(t.credits, left)
                taken[i] = t.model_copy(update={"credits": t.credits - used})
                left -= used
        taken = [t for t in taken if not (t.subject_code.startswith(TRANSFER_PREFIX) and t.credits <= 0)]
    return profile.model_copy(update={"count_as": count_as, "grade_level": int(grade), "taken": taken}), problems


# ---------------------------------------------------------------- 圖

def build_graph(deps: GraphDeps, *, checkpointer=None):
    cfg, opts, log = deps.cfg, deps.options, deps.log

    def intake(state: PlannerState) -> dict:
        update: dict[str, Any] = {"rounds": 0, "confirmed": not opts.confirm or bool(state.get("skip_confirm")),
                                  "error": None}
        if state.get("upload"):
            up, ctx = state["upload"], state.get("context") or {}
            update["upload"] = None                       # 讀完就丟掉檔案內容
            log("讀取成績單 …")
            try:
                parsed = parse_transcript(up["data"], up.get("name", ""), deps.llm, deps.known())
                p, warns = build_profile(parsed, deps.known(), dept=ctx["dept"], degree=ctx["degree"],
                                         target_semester=ctx["target_semester"],
                                         student_id=ctx.get("student_id", ""))
            except (LLMError, ValueError) as e:
                return {**update, "error": f"成績單讀取失敗：{friendly_error(e)}"}
            secs = sum(c.seconds for c in parsed.calls)
            how = "文字層" if parsed.method == "text" else f"模型讀圖 {len(parsed.calls)} 次、{secs:.0f} 秒"
            log(f"  {how}；{len(parsed.terms)} 個學期、{len(parsed.courses)} 門課；警告 {len(warns)} 則")
            update.update(profile=p, transcript={
                "method": parsed.method, "terms": len(parsed.terms), "courses": len(parsed.courses),
                "transfer_credits": parsed.transfer_credits, "leave_terms": parsed.leave_terms,
                "dept_name": parsed.dept, "warnings": warns})
            update["trace"] = [{"node": "intake", "method": parsed.method, "calls": len(parsed.calls),
                                "seconds": round(secs, 1), "courses": len(parsed.courses), "warnings": len(warns)}]
        elif "profile" not in state:
            return {**update, "error": "需要學生資料或成績單"}
        else:
            p = state["profile"]
        if p.year_level() < 1:
            return {**update, "error": f"目標學期 {p.target_semester} 早於入學年度 {p.entry_year}，請確認學號或目標學期"}
        log(f"學生：{p.dept} {p.degree}，適用 {p.entry_year} 學年度科目表，目標學期 {p.year_level()} 年級；"
            f"已修 {len(p.taken)} 門（及格 {sum(t.passed for t in p.taken)} 門）")
        return update

    def analyze(state: PlannerState) -> dict:
        p, constraints = state["profile"], state.get("constraints", [])
        school_min, school_max = school_credit_limits(cfg, p.degree, p.year_level())
        try:
            limits = resolve_credit_limits(school_min, school_max, constraints)
        except ValueError as e:
            return {"error": str(e)}
        gaps = compute_gaps_from_db(deps.conn, p)
        progress = compute_gaps_from_db(deps.conn, p, include_done=True)
        overlaps = find_overlaps_from_db(deps.conn, p)
        pool = build_candidates_from_db(deps.conn, p, constraints, gaps, repeatable_subjects=deps.repeatable())
        log(f"學分範圍 {limits[0]:g}–{limits[1]:g}；候選課：{pool.summary()}")
        for line in format_overlaps(overlaps):
            log(f"  請你決定：{line}")
        for note in pool.notes:
            log(f"  提醒：{note}")
        required_ids = required_group_ids_from_db(deps.conn, p)
        waivable = []
        for g in gaps:
            if g.group_id in required_ids:
                for code in g.missing_subjects:
                    info = db.subject_info(deps.conn, code)
                    waivable.append({"subject_code": code, "title": info[0] if info else code,
                                     "credits": info[1] if info else None, "group": g.name})
        update = {"school_limits": [school_min, school_max], "credit_limits": list(limits), "gaps": gaps,
                  "overlaps": overlaps, "candidates": pool.candidates, "excluded": pool.excluded, "notes": pool.notes,
                  "waivable": waivable, "progress": progress}
        relaxed, relax_notes = relax_exclusive_musts(constraints, pool.exclusive)
        if relax_notes:
            update["constraints"] = relaxed
            update["notes"] = pool.notes + relax_notes
            log(f"  調整：{relax_notes[0]}")
        if not pool.candidates:
            update["error"] = "沒有任何候選課，請放寬限制條件"
            return update
        # 候選課（每個科目算一次）加起來湊不到學分下限 → 確認步驟就先提醒（12/1 驗證：週一到週五都不排時沒有提醒）
        by_subject: dict[str, float] = {}
        for c in pool.candidates:
            by_subject[c.course_id[5:-2]] = max(by_subject.get(c.course_id[5:-2], 0), c.credits)
        reachable = sum(by_subject.values())
        if reachable < limits[0]:
            blocked = pool.excluded.get("違反硬性限制", 0)
            update["notes"] = update["notes"] + [
                f"候選課全部加起來只有 {reachable:g} 學分，達不到下限 {limits[0]:g} 學分"
                + (f"（有 {blocked} 門課因為你的硬性限制被排除）" if blocked else "") + "，請放寬限制或調整學分範圍。"]
            log(f"  提醒：{update['notes'][-1]}")
        return update

    def confirm(state: PlannerState) -> dict:
        if state.get("confirmed"):
            return {"reanalyze": False}
        answer = interrupt(confirm_payload(state)) or {}
        if answer.get("cancel"):
            return {"error": "已取消", "confirmed": True, "reanalyze": False}
        old = state["profile"]
        profile, problems = apply_answer(old, state["overlaps"], answer,
                                         subject_info=lambda code: db.subject_info(deps.conn, code))
        update: dict[str, Any] = {"profile": profile, "confirmed": True}
        changed = profile != old
        if "constraints" in answer:                       # 學生在確認步驟刪改了條件
            try:
                new_cons = [Constraint.model_validate(c) for c in answer["constraints"]]
            except ValueError as e:
                problems.append(f"條件格式不對，沿用原本的條件：{str(e).splitlines()[0]}")
            else:
                if new_cons != state.get("constraints", []):
                    update["constraints"], changed = new_cons, True
        for msg in problems:
            log(f"  確認：{msg}")
        if changed:
            log("已套用你的選擇，重新計算缺口與候選課")
        return {**update, "reanalyze": changed, "warnings": problems}

    def rules(state: PlannerState) -> dict:
        if state.get("rule_notes") is not None:          # 對話調整重排時沿用上一次的規定分析
            log("沿用規定分析的結果")
            return {}
        if not opts.enable_rules or deps.index is None:
            return {"rule_notes": []}
        analyst = RulesAnalyst.from_config(deps.llm, deps.index, cfg)
        log("規定分析 …")
        try:
            notes, info, hits = analyst.analyze(state["profile"], state["gaps"], state.get("constraints", []))
        except LLMError as e:
            log(f"  規定分析失敗，略過：{e}")
            return {"rule_notes": [], "warnings": [f"規定分析失敗：{e}"], "trace": [{"node": "rules", "error": str(e)}]}
        for n in notes:
            log(f"  {n.rule}（{n.source}）")
        entry = {"node": "rules", "retrieved": [h.chunk.citation for h in hits], "notes": len(notes)}
        if info is not None:
            log(f"  {info.seconds:.0f} 秒，檢索 {len(hits)} 段、整理出 {len(notes)} 條")
            entry.update(info.to_dict())
        return {"rule_notes": notes, "trace": [entry]}

    def schedule(state: PlannerState) -> dict:
        scheduler = Scheduler.from_config(deps.llm, cfg)
        messages = state.get("messages")
        if not messages:
            ctx = deps.context(state)
            titles = {c.subject_code: c.title for c in ctx.catalog.values()}
            messages = scheduler.initial_messages(state["profile"], state.get("constraints", []), state["gaps"],
                                                  state["candidates"], tuple(state["credit_limits"]), titles,
                                                  rule_notes=state.get("rule_notes"))
        rounds = state.get("rounds", 0) + 1
        log(f"第 {rounds} 次排課 …")
        try:
            plans, info, raw = scheduler.propose(messages, repair_round=rounds - 1)
        except LLMError as e:
            log(f"  失敗：{e}")
            return {"error": str(e), "rounds": rounds, "messages": messages,
                    "trace": [{"node": "schedule", "round": rounds, "error": str(e)}]}
        cached = f"、沿用快取 {info.cached_tokens}" if info.cached_tokens else ""
        log(f"  {info.seconds:.0f} 秒（讀入 {info.prompt_tokens}{cached}、生成 {info.gen_tokens} tokens）")
        return {"plans": plans, "raw": raw, "messages": messages, "rounds": rounds, "violations": [],
                "trace": [{"node": "schedule", "round": rounds, "thinking": scheduler.thinking_for(rounds - 1),
                           **info.to_dict(),
                           "plans": {p.plan_id: p.course_ids for p in plans.plans}}]}

    def check(state: PlannerState) -> dict:
        plans, rounds = state["plans"], state["rounds"]
        violations = check_plans(plans, deps.context(state))
        counts = count_by_code(violations)
        log("  檢查：" + ("、".join(f"{k}×{n}" for k, n in counts.items()) or "沒有違規"))
        update: dict[str, Any] = {"violations": violations,
                                  "trace": [{"node": "check", "round": rounds, "violations": counts}]}
        if not violations:
            update["clean"] = {"plans": plans, "review": None, "round": rounds}
            update["route"] = "review" if opts.enable_review else "finalize"
        elif opts.enable_check and rounds <= opts.max_rounds:
            hints = (replacement_hints(plans, violations, state["candidates"], deps.context(state))
                     if cfg["checker"].get("suggest_replacements", True) else None)
            update["messages"] = Scheduler.revise(state["messages"], state["raw"], format_feedback(violations, hints))
            update["route"] = "schedule"
        else:
            update["route"] = "finalize"
        return update

    def review(state: PlannerState) -> dict:
        plans, rounds = state["plans"], state["rounds"]
        ctx = deps.context(state)
        titles = {c.subject_code: c.title for c in ctx.catalog.values()}
        log("審查 …")
        try:
            report, info, hints = Reviewer.from_config(deps.llm_for("reviewer"), cfg).review(
                plans, state["candidates"], year_level=state["profile"].year_level(),
                constraints=state.get("constraints", []), gaps=state["gaps"],
                rule_notes=state.get("rule_notes", []), subject_titles=titles,
                credit_limits=tuple(state["credit_limits"]))
        except LLMError as e:
            log(f"  審查失敗，略過：{e}")
            return {"review": None, "route": "finalize", "warnings": [f"審查失敗：{e}"],
                    "trace": [{"node": "review", "round": rounds, "error": str(e)}]}
        course_titles = {c.course_id: c.title for c in state["candidates"]}
        for issue in report.issues:
            log(f"  {format_issue(issue, course_titles)}")
        high = high_issues(report)
        log(f"  {info.seconds:.0f} 秒；{len(report.issues)} 個問題（high {len(high)}）")
        update: dict[str, Any] = {
            "review": report, "clean": {"plans": plans, "review": report, "round": rounds},
            "trace": [{"node": "review", "round": rounds, **info.to_dict(), "hints": hints,
                       "issues": {k: sum(i.kind == k for i in report.issues)
                                  for k in ("preference", "workload", "rule", "reason")},
                       "high": len(high)}],
        }
        if high and rounds <= opts.max_rounds:
            update["messages"] = Scheduler.revise(state["messages"], state["raw"], format_review_feedback(report))
            update["route"] = "schedule"
        else:
            update["route"] = "finalize"
        return update

    def finalize(state: PlannerState) -> dict:
        plans, violations, report = state.get("plans"), state.get("violations", []), state.get("review")
        error, clean = state.get("error"), state.get("clean")
        warnings: list[str] = []
        fell_back = False
        if clean and (violations or error):
            why = "沒通過程式檢查" if violations else f"排課失敗（{error}）"
            warnings.append(f"依審查意見修改後的方案{why}，改用第 {clean['round']} 次排出、通過檢查的方案")
            plans, violations, report, error, fell_back = clean["plans"], [], clean["review"], None, True
            log(f"  {warnings[-1]}")
        messages = list(state.get("messages") or [])
        if state.get("raw") and not error:
            messages.append({"role": "assistant", "content": state["raw"]})
        lo_hi = state.get("credit_limits")
        run = PlanningRun(
            variant=opts.variant, plans=plans, violations=violations, calls=state.get("rounds", 0),
            seconds=state.get("elapsed", 0.0), gaps=state.get("gaps", []),
            counting_choices=state.get("overlaps", []),
            pool=CandidatePool(state["candidates"], state.get("excluded", {}), state.get("notes", []))
            if "candidates" in state else None,
            credit_limits=tuple(lo_hi) if lo_hi else None, trace=state.get("trace", []), messages=messages,
            error=error, rule_notes=state.get("rule_notes", []), review=report, fell_back=fell_back,
            warnings=state.get("warnings", []) + warnings)
        result = run.to_dict()
        p = state.get("profile")
        result.update(
            transcript=state.get("transcript"),
            constraints=[c.model_dump() for c in state.get("constraints", [])],
            progress=[g.model_dump() for g in state.get("progress", [])],
            target_semester=p.target_semester if p else None,
            student=({"dept": p.dept, "degree": p.degree, "entry_year": p.entry_year, "year_level": p.year_level(),
                      "earned_credits": p.earned_credits(), "taken_count": len(p.taken)} if p else None),
        )
        return {"result": result, "warnings": warnings}

    g = StateGraph(PlannerState)
    for name, fn in (("intake", intake), ("analyze", analyze), ("confirm", confirm), ("rules", rules),
                     ("schedule", schedule), ("check", check), ("review", review), ("finalize", finalize)):
        g.add_node(name, _timed(fn))

    def ok_or_finalize(nxt: str):
        return lambda s: "finalize" if s.get("error") else nxt

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", ok_or_finalize("analyze"), ["analyze", "finalize"])
    g.add_conditional_edges("analyze", ok_or_finalize("confirm"), ["confirm", "finalize"])
    g.add_conditional_edges(
        "confirm", lambda s: "finalize" if s.get("error") else ("analyze" if s.get("reanalyze") else "rules"),
        ["analyze", "rules", "finalize"])
    g.add_edge("rules", "schedule")
    g.add_conditional_edges("schedule", ok_or_finalize("check"), ["check", "finalize"])
    g.add_conditional_edges("check", lambda s: s["route"], ["schedule", "review", "finalize"])
    g.add_conditional_edges("review", lambda s: s["route"], ["schedule", "finalize"])
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver(serde=_serializer()))


# ---------------------------------------------------------------- 執行

def start_state(profile: StudentProfile | None, constraints: list[Constraint], *, upload: dict | None = None,
                context: dict | None = None, rule_notes: list[RuleNote] | None = None,
                confirmed: bool = False) -> dict:
    """流程的起始狀態。對話調整重排時給 rule_notes（沿用）和 confirmed=True（不再停下來確認）。"""
    start: dict[str, Any] = {"constraints": constraints}
    if profile is not None:
        start["profile"] = profile
    if upload is not None:
        start.update(upload=upload, context=context or {})
    if rule_notes is not None:
        start["rule_notes"] = rule_notes
    if confirmed:
        start["skip_confirm"] = True
    return start


def stream_events(app, inp, config: dict):
    """跑流程並逐步回報：("node", 節點名稱, 這一步的更新)、("interrupt", 確認資料)、("done", 結果)。

    inp 是起始狀態，或恢復用的 Command(resume=...)。介面用這個顯示「處理流程」。
    """
    for chunk in app.stream(inp, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                yield "interrupt", update[0].value, None
                return
            yield "node", node, update or {}
    state = app.get_state(config).values
    yield "done", state.get("result"), None


def run_graph(
    deps: GraphDeps,
    profile: StudentProfile | None,
    constraints: list[Constraint],
    *,
    upload: dict | None = None,
    context: dict | None = None,
    answer_fn: Callable[[dict], dict] | None = None,
    thread_id: str | None = None,
) -> dict:
    """跑完整流程。遇到確認步驟就呼叫 answer_fn(payload) 取得學生的回答；沒有 answer_fn 就照預設繼續。

    有成績單時給 upload={"name", "data"} 和 context={"dept", "degree", "target_semester"}，profile 給 None。
    """
    app = build_graph(deps)
    config = {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}, "recursion_limit": 60}
    out = app.invoke(start_state(profile, constraints, upload=upload, context=context), config)
    for _ in range(10):
        if not out.get("__interrupt__"):
            return out["result"]
        payload = out["__interrupt__"][0].value
        # resume 的值不能是空 dict（LangGraph 會當成沒有回答，再暫停一次），所以一定帶 confirmed
        answer = {"confirmed": True, **((answer_fn(payload) if answer_fn else None) or {})}
        out = app.invoke(Command(resume=answer), config)
    raise RuntimeError("確認步驟一直沒有結束")


def graph_mermaid() -> str:
    """流程圖（Mermaid），放報告用。"""
    conn = sqlite3.connect(":memory:")
    try:
        deps = GraphDeps(conn=conn, llm=LLMClient("http://unused"), cfg={"checker": {}})
        return build_graph(deps).get_graph().draw_mermaid()
    finally:
        conn.close()
