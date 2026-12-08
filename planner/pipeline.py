"""排課＋程式檢查的迴圈（V1／V2）。

第 3 週會改成 LangGraph（加上成績單解析、規定分析、審查、確認步驟），
這裡先用一般的 Python 迴圈把「排課 → 檢查 → 退回修正」跑通，也作為消融實驗的 V1、V2。

    V1：enable_check=False，只排一次；仍然會跑檢查，但只用來統計，不退回。
    V2：enable_check=True，有違規就把檢查結果退回，最多修正 max_rounds 輪。
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from planner.agents.scheduler import Scheduler
from planner.config import school_credit_limits
from planner.llm import LLMClient, LLMError
from planner.models import (Constraint, CountingChoice, GapItem, PlanSet, ReviewReport, RuleNote, StudentProfile,
                            Violation)
from planner.tools.candidates import CandidatePool, build_candidates_from_db
from planner.tools.checker import build_check_context, check_plans, count_by_code, format_feedback, resolve_credit_limits
from planner.tools.gap import compute_gaps_from_db, find_overlaps_from_db, format_overlaps
from planner.tools.repair import replacement_hints


@dataclass
class PlanningRun:
    variant: str
    plans: PlanSet | None = None
    violations: list[Violation] = field(default_factory=list)
    calls: int = 0
    seconds: float = 0.0
    gaps: list[GapItem] = field(default_factory=list)
    counting_choices: list[CountingChoice] = field(default_factory=list)
    pool: CandidatePool | None = None
    credit_limits: tuple[float, float] | None = None
    trace: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    error: str | None = None
    # V3 才有
    rule_notes: list[RuleNote] = field(default_factory=list)
    review: ReviewReport | None = None
    fell_back: bool = False            # 依審查意見修改後沒通過檢查，改回上一版通過檢查的方案
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.plans is not None and not self.violations and self.error is None

    def to_dict(self) -> dict:
        return {
            "variant": self.variant,
            "ok": self.ok,
            "error": self.error,
            "calls": self.calls,
            "seconds": round(self.seconds, 1),
            "credit_limits": self.credit_limits,
            "final_violations": count_by_code(self.violations),
            "final_violation_messages": [v.render() for v in self.violations],
            "plans": self.plans.model_dump() if self.plans else None,
            "gaps": [g.model_dump() for g in self.gaps],
            "counting_choices": [c.model_dump() for c in self.counting_choices],
            "candidates": [c.model_dump() for c in self.pool.candidates] if self.pool else [],
            "candidate_summary": self.pool.summary() if self.pool else None,
            "notes": self.pool.notes if self.pool else [],
            "rule_notes": [n.model_dump() for n in self.rule_notes],
            "review": self.review.model_dump() if self.review else None,
            "fell_back": self.fell_back,
            "warnings": self.warnings,
            "trace": self.trace,
            "messages": self.messages,
        }


def run_schedule_loop(
    conn: sqlite3.Connection,
    profile: StudentProfile,
    constraints: list[Constraint],
    llm: LLMClient,
    cfg: dict,
    *,
    enable_check: bool = True,
    max_rounds: int | None = None,
    repeatable_subjects: Iterable[str] = (),
    log: Callable[[str], None] = print,
) -> PlanningRun:
    run = PlanningRun(variant="V2" if enable_check else "V1")
    max_rounds = cfg["graph"]["max_rounds"] if max_rounds is None else max_rounds
    repeatable = list(repeatable_subjects) + list(cfg["checker"].get("repeatable_subjects") or [])
    t0 = time.perf_counter()

    school_min, school_max = school_credit_limits(cfg, profile.degree, profile.year_level())
    try:
        run.credit_limits = resolve_credit_limits(school_min, school_max, constraints)
    except ValueError as e:
        run.error = str(e)
        return run

    run.gaps = compute_gaps_from_db(conn, profile)
    run.counting_choices = find_overlaps_from_db(conn, profile)
    for line in format_overlaps(run.counting_choices):
        log(f"  請你決定：{line}")
    run.pool = build_candidates_from_db(conn, profile, constraints, run.gaps, repeatable_subjects=repeatable)
    log(f"候選課：{run.pool.summary()}")
    for note in run.pool.notes:
        log(f"  提醒：{note}")
    if not run.pool.candidates:
        run.error = "沒有任何候選課，請放寬限制條件"
        return run

    ctx = build_check_context(conn, profile, constraints, school_min=school_min, school_max=school_max,
                              candidates=run.pool.candidates, repeatable_subjects=repeatable,
                              similarity_threshold=cfg["checker"].get("similarity_threshold", 0.8))
    titles = {c.subject_code: c.title for c in ctx.catalog.values()}
    scheduler = Scheduler.from_config(llm, cfg)
    messages = scheduler.initial_messages(profile, constraints, run.gaps, run.pool.candidates,
                                          run.credit_limits, titles)

    for round_no in range(1, max_rounds + 2):
        log(f"第 {round_no} 次排課 …")
        try:
            plans, info, raw = scheduler.propose(messages, repair_round=round_no - 1)
        except LLMError as e:
            run.error = str(e)
            log(f"  失敗：{e}")
            break
        run.calls = round_no
        run.plans = plans
        run.violations = check_plans(plans, ctx)
        counts = count_by_code(run.violations)
        run.trace.append({"round": round_no, **info.to_dict(), "violations": counts,
                          "plans": {p.plan_id: p.course_ids for p in plans.plans}})
        cached = f"、沿用快取 {info.cached_tokens}" if info.cached_tokens else ""
        found = "、".join(f"{k}×{n}" for k, n in counts.items()) or "沒有違規"
        log(f"  {info.seconds:.0f} 秒（讀入 {info.prompt_tokens}{cached}、生成 {info.gen_tokens} tokens）；檢查：{found}")
        if not run.violations or not enable_check or round_no > max_rounds:
            messages = messages + [{"role": "assistant", "content": raw}]
            break
        hints = (replacement_hints(plans, run.violations, run.pool.candidates, ctx)
                 if cfg["checker"].get("suggest_replacements", True) else None)
        messages = scheduler.revise(messages, raw, format_feedback(run.violations, hints))

    run.messages = messages
    run.seconds = time.perf_counter() - t0
    return run
