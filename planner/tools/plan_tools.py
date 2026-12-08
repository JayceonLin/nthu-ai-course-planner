"""對話調整用的查詢工具（純程式，不呼叫模型）：解釋一門課、比較兩組方案、找替代課。

對話協調 Agent 只能透過這些工具拿課程資訊，回答時才不會自己編課。
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from planner.agents.scheduler import CATEGORY_NAMES, describe_constraint
from planner.models import Candidate, Constraint, Plan, PlanSet, ReviewReport
from planner.timecode import DAY_NAMES, TimecodeError, days_used, describe_slots, part_of_day
from planner.tools.checker import CheckContext
from planner.tools.repair import alternatives


@dataclass
class PlanView:
    """對話時看得到的狀態：方案、候選課、條件、審查意見、檢查用的課程資料。"""

    plans: PlanSet | None
    candidates: list[Candidate]
    constraints: list[Constraint] = field(default_factory=list)
    review: ReviewReport | None = None
    ctx: CheckContext | None = None

    def info(self) -> dict[str, Candidate]:
        return {c.course_id: c for c in self.candidates}

    def plan(self, plan_id: str) -> Plan | None:
        pid = plan_id.strip().upper().replace("方案", "")
        return next((p for p in (self.plans.plans if self.plans else []) if p.plan_id == pid), None)


def _norm(text: str) -> str:
    return re.sub(r"[\s（）()「」『』:：\-－_]", "", text).lower()


def find_course(view: PlanView, query: str) -> Candidate | None:
    """課號、科目代碼或課名（可以只寫一部分）→ 候選課。方案裡的課優先。"""
    q = _norm(query)
    if not q:
        return None
    in_plans = {cid for p in (view.plans.plans if view.plans else []) for cid in p.course_ids}
    ordered = sorted(view.candidates, key=lambda c: c.course_id not in in_plans)
    for c in ordered:
        if q in (c.course_id.lower(), c.course_id[5:-2].lower()):
            return c
    for c in ordered:
        if q == _norm(c.title) or q in _norm(c.title):
            return c
    scored = sorted(((difflib.SequenceMatcher(None, q, _norm(c.title)).ratio(), i) for i, c in enumerate(ordered)),
                    reverse=True)
    if scored and scored[0][0] >= 0.6:
        return ordered[scored[0][1]]
    return None


def _when(c: Candidate) -> str:
    return describe_slots(c.slots) if c.slots else "無固定時間"


def explain_course(view: PlanView, query: str) -> str:
    c = find_course(view, query)
    if c is None:
        return f"候選課裡找不到「{query}」。"
    lines = [f"{c.title}（{c.course_id}）：{c.credits:g} 學分，{_when(c)}，類別：{CATEGORY_NAMES[c.category]}，"
             f"可以補：{c.fills_group}。"]
    for p in (view.plans.plans if view.plans else []):
        if c.course_id in p.course_ids:
            reason = next((r.reason for r in p.reasons if r.course_id == c.course_id), "")
            lines.append(f"方案 {p.plan_id} 有排這門課，理由：{reason or '（沒寫）'}")
    if view.plans and not any(c.course_id in p.course_ids for p in view.plans.plans):
        lines.append("三個方案都沒有排這門課。")
    for issue in (view.review.issues if view.review else []):
        if c.course_id in issue.course_ids:
            lines.append(f"審查意見（方案 {issue.plan_id}）：{issue.suggestion}")
    return "\n".join(lines)


def plan_facts(view: PlanView, plan: Plan) -> tuple[float, list[str], dict[str, int]]:
    info = view.info()
    courses = [info[c] for c in plan.course_ids if c in info]
    slots = [s for c in courses for s in c.slots]
    per_day = {DAY_NAMES[d]: sum(1 for s in slots if s[0] == d) for d in days_used(slots)}
    return sum(c.credits for c in courses), [DAY_NAMES[d] for d in days_used(slots)], per_day


def compare_plans(view: PlanView, a: str, b: str) -> str:
    pa, pb = view.plan(a), view.plan(b)
    if pa is None or pb is None:
        return "方案代號要是 A、B、C。"
    info = view.info()
    only_a = [info[c].title for c in pa.course_ids if c not in pb.course_ids and c in info]
    only_b = [info[c].title for c in pb.course_ids if c not in pa.course_ids and c in info]
    same = [info[c].title for c in pa.course_ids if c in pb.course_ids and c in info]
    lines = []
    for p in (pa, pb):
        credits, days, per_day = plan_facts(view, p)
        load = "、".join(f"{d} {n} 節" for d, n in per_day.items())
        lines.append(f"方案 {p.plan_id}：{credits:g} 學分，上課 {len(days)} 天（{load}）。取捨：{p.tradeoff}")
    lines.append("兩個都有：" + ("、".join(same) or "無"))
    lines.append(f"只有方案 {pa.plan_id}：" + ("、".join(only_a) or "無"))
    lines.append(f"只有方案 {pb.plan_id}：" + ("、".join(only_b) or "無"))
    return "\n".join(lines)


def find_alternatives(view: PlanView, plan_id: str, query: str, k: int = 4) -> str:
    """方案裡的某門課（例如沒抽到）可以換成哪些課：同缺口優先、不和方案其他課衝堂。"""
    plan = view.plan(plan_id)
    if plan is None:
        return "方案代號要是 A、B、C。"
    c = find_course(view, query)
    if c is None or c.course_id not in plan.course_ids:
        return f"方案 {plan.plan_id} 裡沒有「{query}」。"
    if view.ctx is None:
        return "目前沒有課程資料可以比對衝堂。"
    alts = alternatives(plan, c.course_id, view.candidates, view.ctx, k)
    if not alts:
        return f"找不到可以代替 {c.title} 又不衝堂的候選課。"
    rows = [f"- {a.title}（{a.course_id}）：{a.credits:g} 學分，{_when(a)}，補 {a.fills_group}" for a in alts]
    return f"方案 {plan.plan_id} 的 {c.title}（補 {c.fills_group}）可以換成：\n" + "\n".join(rows)


def numbered_constraints(constraints: list[Constraint]) -> str:
    if not constraints:
        return "（目前沒有條件）"
    return "\n".join(f"{i}. [{'硬性' if c.hard else '軟性'}] {describe_constraint(c)}"
                     for i, c in enumerate(constraints, start=1))


def week_map(view: PlanView, plan: Plan) -> str:
    """每天上午／中午／下午／晚上有哪些課（程式算好，模型回答「週三下午有課嗎」時直接查）。"""
    info = view.info()
    busy: dict[str, dict[str, list[str]]] = {}
    for cid in plan.course_ids:
        c = info.get(cid)
        for slot in (c.slots if c else []):
            try:
                part = part_of_day(slot[1:])
            except TimecodeError:
                continue
            titles = busy.setdefault(slot[0], {}).setdefault(part, [])
            if c.title not in titles:
                titles.append(c.title)
    days = [d for d in DAY_NAMES if d in "MTWRF" or d in busy]
    out = []
    for d in days:
        parts = busy.get(d)
        if not parts:
            out.append(f"{DAY_NAMES[d]}沒課")
            continue
        order = ["上午", "中午", "下午", "晚上"]
        out.append(DAY_NAMES[d] + " " + "、".join(f"{p}（{'、'.join(parts[p])}）" for p in order if p in parts))
    return "；".join(out)


def plans_overview(view: PlanView) -> str:
    """給對話協調 Agent 的方案摘要（每門課的時間都由程式寫好）。"""
    if not view.plans:
        return "（還沒有方案）"
    info = view.info()
    out = []
    for p in view.plans.plans:
        credits, days, _ = plan_facts(view, p)
        out.append(f"方案 {p.plan_id}（{credits:g} 學分，{'、'.join(days) or '沒有固定上課日'}）：{p.tradeoff}")
        for cid in p.course_ids:
            c = info.get(cid)
            if c:
                out.append(f"  - {c.title}（{c.credits:g} 學分，{_when(c)}，{CATEGORY_NAMES[c.category]}）")
        out.append(f"  每天的課（沒寫的時段就是沒課）：{week_map(view, p)}")
    for issue in (view.review.issues if view.review else []):
        out.append(f"審查意見：方案 {issue.plan_id} {issue.suggestion}")
    return "\n".join(out)
