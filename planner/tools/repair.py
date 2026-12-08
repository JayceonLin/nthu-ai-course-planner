"""程式檢查退回時，順便由程式找出「可以換成哪幾門」給排課 Agent 參考。

11/30–12/1 實測（R1 真實資料）：只告訴模型「A 和 B 衝堂，請換掉一門」，模型換上的課又和別的課衝堂，
排了 3 次才通過（每次約 3 分鐘）。換課這件事程式很容易算：同樣補那個缺口、和方案裡其他課不衝堂、
不是重複科目的候選課，排好讓模型直接挑。
"""

from __future__ import annotations

from collections.abc import Sequence

from planner.models import Candidate, Plan, PlanSet, Violation
from planner.timecode import conflicts, format_slots
from planner.tools.checker import CheckContext

# 這些違規是某一門課本身有問題，換掉它就好
SINGLE_COURSE_CODES = {"UNKNOWN_COURSE", "ALREADY_PASSED", "PREREQ_MISSING", "HARD_CONSTRAINT"}


def alternatives(plan: Plan, drop: str, candidates: Sequence[Candidate], ctx: CheckContext, k: int = 3) -> list[Candidate]:
    """把 drop 從方案拿掉之後，可以放進來的候選課（同一缺口優先、和其他課不衝堂、不是重複科目）。"""
    rest = [ctx.catalog[c] for c in plan.course_ids if c != drop and c in ctx.catalog]
    busy = [s for c in rest for s in c.slots]
    used_subjects = {ctx.canon(c.subject_code) for c in rest}
    in_plan = set(plan.course_ids)
    target = next((c for c in candidates if c.course_id == drop), None)
    pool = []
    for cand in candidates:
        course = ctx.catalog.get(cand.course_id)
        if course is None or cand.course_id in in_plan:
            continue
        if ctx.canon(course.subject_code) in used_subjects or conflicts(cand.slots, busy):
            continue
        same_group = target is not None and cand.fills_group == target.fills_group
        same_credits = target is not None and cand.credits == target.credits
        pool.append((not same_group, not same_credits, -cand.relevance, cand.course_id, cand))
    pool.sort(key=lambda t: t[:4])
    return [t[-1] for t in pool[:k]]


def _describe(c: Candidate) -> str:
    when = format_slots(c.slots) if c.slots else "無固定時間"
    return f"{c.title} [{c.course_id}]（{when}，{c.credits:g} 學分，補{c.fills_group}）"


def replacement_hints(plans: PlanSet, violations: Sequence[Violation], candidates: Sequence[Candidate],
                      ctx: CheckContext, k: int = 3) -> list[str | None]:
    """每個違規一行換課建議（沒有建議就是 None），順序和 violations 一樣。"""
    by_id = {p.plan_id: p for p in plans.plans}
    info = {c.course_id: c for c in candidates}
    hints: list[str | None] = []
    for v in violations:
        plan = by_id.get(v.plan_id)
        if plan is None:
            hints.append(None)
            continue
        if v.code == "TIME_CONFLICT" and len(v.course_ids) == 2:
            # 先試著換掉非必修、相關度低的那一門
            order = sorted(v.course_ids, key=lambda c: (info.get(c) is not None and info[c].category == "required",
                                                         info[c].relevance if c in info else 0))
            parts = []
            for drop in order:
                alts = alternatives(plan, drop, candidates, ctx, k)
                if alts:
                    name = info[drop].title if drop in info else drop
                    parts.append(f"換掉{name}的話可改用：" + "、".join(_describe(a) for a in alts))
            hints.append("；".join(parts) or None)
        elif v.code == "CREDIT_UNDER":
            alts = alternatives(plan, "", candidates, ctx, k)
            hints.append("可以加：" + "、".join(_describe(a) for a in alts) if alts else None)
        elif v.code in SINGLE_COURSE_CODES and v.course_ids:
            alts = alternatives(plan, v.course_ids[0], candidates, ctx, k)
            hints.append("可改用：" + "、".join(_describe(a) for a in alts) if alts else None)
        else:
            hints.append(None)
    return hints
