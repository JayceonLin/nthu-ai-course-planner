"""單向替代：科目表要求Ｂ版時修Ａ版可以；要求Ａ版時修Ｂ版不行。"""

import pytest

from planner.equiv import EquivalenceMap
from planner.models import Course, Plan, RequirementGroup, StudentProfile, TakenCourse
from planner.nthu_import import derive_ab_substitutions
from planner.tools.candidates import build_candidates
from planner.tools.checker import CheckContext, check_plan
from planner.tools.gap import compute_gaps

B1, A1 = "MATH1030", "MATH1010"           # 微積分Ｂ一（3 學分）、微積分Ａ一（4 學分）
EQ = EquivalenceMap(substitutions=[(B1, A1)])


def taken(code, credits):
    return TakenCourse(subject_code=code, title=code, credits=credits, grade="B", passed=True, semester="11410")


def profile(*codes):
    return StudentProfile(dept="IEEM", degree="學士班", student_id="113999001", target_semester="11520",
                          taken=[taken(c, 4 if c == A1 else 3) for c in codes])


def course(cid, code, title, time="M1M2M3"):
    return Course(course_id=cid, semester="11520", subject_code=code, dept="MATH", title=title, credits=3, time_code=time)


CATALOG = {
    "11520MATH103000": course("11520MATH103000", B1, "微積分Ｂ一"),
    "11520MATH101000": course("11520MATH101000", A1, "微積分Ａ一", "T1T2T3"),
}


def test_direction():
    assert EQ.satisfies(A1, B1)              # 修Ａ版 → 滿足Ｂ版
    assert not EQ.satisfies(B1, A1)          # 修Ｂ版 → 不滿足Ａ版
    assert EQ.covers(A1) == {A1, B1} and EQ.covers(B1) == {B1}


@pytest.mark.parametrize("required, passed, satisfied", [
    (B1, A1, True),
    (A1, B1, False),
    (B1, B1, True),
])
def test_requirement(required, passed, satisfied):
    group = RequirementGroup(group_id="P-REQ", program_id="P", name="系定必修", kind="required",
                             min_credits=3, subjects=[required])
    gaps = compute_gaps([group], profile(passed), EQ)
    assert (gaps == []) is satisfied


def ctx_for(*passed):
    return CheckContext(catalog=CATALOG, passed={c: c for c in passed}, substitutions=[(B1, A1)],
                        credit_min=0, credit_max=30)


def test_checker_already_passed_only_one_way():
    plan_b = Plan(plan_id="A", course_ids=["11520MATH103000"], reasons=[], tradeoff="")
    plan_a = Plan(plan_id="A", course_ids=["11520MATH101000"], reasons=[], tradeoff="")
    vs = check_plan(plan_b, ctx_for(A1))
    assert [v.code for v in vs] == ["ALREADY_PASSED"] and "可以代替它的" in vs[0].message
    assert check_plan(plan_a, ctx_for(B1)) == []          # 修過Ｂ版還想修Ａ版：不擋


def test_checker_a_and_b_in_same_plan_is_duplicate():
    both = Plan(plan_id="A", course_ids=["11520MATH103000", "11520MATH101000"], reasons=[], tradeoff="")
    assert [v.code for v in check_plan(both, ctx_for())] == ["DUPLICATE_SUBJECT"]


def test_prereq_satisfied_by_higher_version():
    adv = course("11520IEEM203000", "IEEM2030", "機率論", "W5W6W7")
    ctx = CheckContext(catalog={**CATALOG, adv.course_id: adv}, passed={A1: "微積分Ａ一"},
                       prerequisites={"IEEM2030": [frozenset({B1})]}, substitutions=[(B1, A1)])
    assert check_plan(Plan(plan_id="A", course_ids=[adv.course_id], reasons=[], tradeoff=""), ctx) == []


def test_candidates_offer_both_versions_for_b_requirement():
    group = RequirementGroup(group_id="P-REQ", program_id="P", name="系定必修", kind="required",
                             min_credits=3, subjects=[B1])
    p = profile()
    gaps = compute_gaps([group], p, EQ)
    pool = build_candidates(CATALOG, p, [], gaps, [group], EQ, {})
    fills = {c.title: (c.category, c.fills_group) for c in pool.candidates}
    assert fills["微積分Ｂ一"] == ("required", "系定必修")
    assert fills["微積分Ａ一"] == ("required", "系定必修（可代替 MATH1030）")


def test_derive_ab_pairs_from_titles():
    titles = {
        "MATH1010": {"微積分Ａ一", "微積分一(數學系)"}, "MATH1030": {"微積分Ｂ一"},
        "PHYS1134": {"普通物理Ａ一"}, "PHYS1133": {"普通物理Ｂ一"},
        "KTLT6001": {"論文寫作Ａ"}, "KTLT6002": {"論文寫作Ｂ"},        # 上下兩部分，不是程度版本
    }
    pairs = {(b, a) for b, a, _ in derive_ab_substitutions(titles)}
    assert pairs == {("MATH1030", "MATH1010"), ("PHYS1133", "PHYS1134")}
