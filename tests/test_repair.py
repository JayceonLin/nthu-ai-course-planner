from planner import db, demo
from planner.config import load_config, school_credit_limits
from planner.models import PlanSet, Violation
from planner.timecode import conflicts
from planner.tools.candidates import build_candidates_from_db
from planner.tools.checker import build_check_context, check_plans, format_feedback, resolve_credit_limits
from planner.tools.gap import compute_gaps_from_db
from planner.tools.repair import alternatives, replacement_hints
from tests.test_pipeline import BAD, HF, P2, SCM

import pytest


@pytest.fixture
def setup():
    conn = db.connect(":memory:")
    demo.seed_demo(conn)
    cfg = load_config()
    p, cons = P2.profile, P2.constraints
    lo, hi = school_credit_limits(cfg, p.degree, p.year_level())
    gaps = compute_gaps_from_db(conn, p)
    pool = build_candidates_from_db(conn, p, cons, gaps, repeatable_subjects=demo.REPEATABLE)
    ctx = build_check_context(conn, p, cons, school_min=lo, school_max=hi, candidates=pool.candidates,
                              repeatable_subjects=demo.REPEATABLE)
    yield PlanSet.model_validate_json(BAD), pool.candidates, ctx
    conn.close()


def test_alternatives_fit_the_plan(setup):
    plans, cands, ctx = setup
    plan = plans.plans[0]
    alts = alternatives(plan, SCM, cands, ctx, k=5)
    assert alts
    rest = [ctx.catalog[c] for c in plan.course_ids if c != SCM]
    for a in alts:
        assert a.course_id not in plan.course_ids
        assert not conflicts(a.slots, [s for c in rest for s in c.slots])
        assert ctx.catalog[a.course_id].subject_code not in {c.subject_code for c in rest}
    target = next(c for c in cands if c.course_id == SCM)
    groups = [a.fills_group == target.fills_group for a in alts]
    assert groups == sorted(groups, reverse=True)            # 同一缺口的排前面


def test_hints_for_time_conflict(setup):
    plans, cands, ctx = setup
    violations = check_plans(plans, ctx)
    assert [v.code for v in violations] == ["TIME_CONFLICT"]
    hints = replacement_hints(plans, violations, cands, ctx)
    assert hints[0] and "換掉" in hints[0] and "可改用" in hints[0]
    text = format_feedback(violations, hints)
    assert "[TIME_CONFLICT] 方案 A" in text and "  （程式建議）換掉" in text
    assert format_feedback(violations) == format_feedback(violations, [None])   # 沒有建議就跟以前一樣


def test_hints_for_other_codes(setup):
    plans, cands, ctx = setup
    vs = [Violation(code="CREDIT_UNDER", plan_id="B", course_ids=[], message="太少"),
          Violation(code="ALREADY_PASSED", plan_id="C", course_ids=[plans.plans[2].course_ids[0]], message="修過"),
          Violation(code="PLANS_TOO_SIMILAR", plan_id="A", course_ids=[], message="太像"),
          Violation(code="TIME_CONFLICT", plan_id="Z", course_ids=[HF, SCM], message="沒有這個方案")]
    hints = replacement_hints(plans, vs, cands, ctx)
    assert hints[0].startswith("可以加：") and hints[1].startswith("可改用：")
    assert hints[2] is None and hints[3] is None
