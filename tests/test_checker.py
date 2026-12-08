import dataclasses

import pytest

from planner.models import Candidate, Constraint, PlanSet, TakenCourse
from planner.tools.checker import (
    RULE_CODES,
    build_check_context,
    check_plan,
    check_plans,
    count_by_code,
    format_feedback,
    resolve_credit_limits,
)
from tests.sample_data import DM, GE, ML_FRI, ML_TUE, OPT, OR_, PROG, PROJ, SCHED, STATS, plan


def codes(violations):
    return [v.code for v in violations]


def hard(kind, params, text="測試用限制"):
    return Constraint(kind=kind, hard=True, params=params, source_text=text)


def with_(ctx, **changes):
    """複製一份 context 並修改部分欄位（會重新計算抵免分組）。"""
    return dataclasses.replace(ctx, **changes)


def test_good_plans_pass(ctx, good_plans):
    assert check_plans(good_plans, ctx) == []


def test_accepts_planset(ctx, good_plans):
    assert check_plans(PlanSet(plans=good_plans), ctx) == []


class TestUnknownCourse:
    def test_not_in_catalog(self, ctx):
        vs = check_plan(plan("A", OR_, STATS, OPT, "11520FAKE999900"), ctx)
        assert codes(vs) == ["UNKNOWN_COURSE"]
        assert "11520FAKE999900" in vs[0].message

    def test_not_in_candidates(self, ctx):
        c = with_(ctx, allowed_ids={OR_, STATS, OPT})
        vs = check_plan(plan("A", OR_, STATS, OPT, GE), c)
        assert codes(vs) == ["UNKNOWN_COURSE"]
        assert "候選清單" in vs[0].message and vs[0].course_ids == [GE]

    def test_unknown_course_skipped_by_other_rules(self, ctx):
        """未知課程不再產生衝堂之類的連帶訊息。"""
        vs = check_plan(plan("A", OR_, STATS, OPT, "BAD"), ctx)
        assert codes(vs) == ["UNKNOWN_COURSE"]


class TestTimeConflict:
    def test_conflict_reported_once_per_pair(self, ctx):
        vs = check_plan(plan("A", OR_, ML_TUE, STATS), ctx)
        assert codes(vs) == ["TIME_CONFLICT"]
        v = vs[0]
        assert v.course_ids == [OR_, ML_TUE]
        assert "週二 4、週四 4" in v.message
        assert "請換掉其中一門" in v.message

    def test_course_without_time_never_conflicts(self, ctx):
        assert check_plan(plan("A", OR_, STATS, OPT, PROJ), ctx) == []


class TestDuplicate:
    def test_two_sections_of_same_subject(self, ctx):
        vs = check_plan(plan("A", ML_TUE, ML_FRI, STATS, OPT), ctx)
        assert codes(vs) == ["DUPLICATE_SUBJECT"]
        assert set(vs[0].course_ids) == {ML_TUE, ML_FRI}

    def test_same_id_twice(self, ctx):
        vs = check_plan(plan("A", OR_, STATS, OPT, OPT), ctx)
        assert codes(vs) == ["DUPLICATE_SUBJECT"]
        assert "重複列了兩次" in vs[0].message


class TestAlreadyPassed:
    def test_failed_course_can_be_retaken(self, ctx):
        """工程統計之前被當，可以重修。"""
        assert check_plan(plan("A", STATS, OPT, GE, DM), ctx) == []

    def test_passed_directly(self, ctx):
        c = with_(ctx, passed={**ctx.passed, "STAT3100": "資料探勘"})
        vs = check_plan(plan("A", STATS, OPT, GE, DM), c)
        assert codes(vs) == ["ALREADY_PASSED"]
        assert "你已經修過並及格" in vs[0].message

    def test_passed_via_equivalence(self, ctx):
        c = with_(ctx, passed={**ctx.passed, "IEEM2100": "作業研究（一）"})
        vs = check_plan(plan("A", OR_, STATS, OPT, GE), c)
        assert codes(vs) == ["ALREADY_PASSED"]
        assert "可抵免的 作業研究（一）（IEEM2100）" in vs[0].message

    def test_repeatable_subject_ignored(self, ctx):
        c = with_(ctx, passed={**ctx.passed, "IEEM4100": "專題研究"})
        assert check_plan(plan("A", STATS, OPT, GE, PROJ), c) == []


class TestPrerequisite:
    def test_missing(self, ctx):
        vs = check_plan(plan("A", STATS, OPT, SCHED), ctx)
        assert codes(vs) == ["PREREQ_MISSING"]
        assert "作業研究（IEEM2201）" in vs[0].message

    def test_satisfied(self, ctx):
        """最佳化方法的先修是微積分一，已及格。"""
        assert check_plan(plan("A", STATS, OPT, GE, PROJ), ctx) == []

    def test_satisfied_via_equivalence(self, ctx):
        c = with_(ctx, passed={**ctx.passed, "IEEM2100": "作業研究（一）"})
        assert check_plan(plan("A", STATS, OPT, SCHED), c) == []

    def test_taking_prereq_same_semester_does_not_count(self, ctx):
        vs = check_plan(plan("A", OR_, STATS, SCHED), ctx)
        assert codes(vs) == ["PREREQ_MISSING"]


class TestCredits:
    def test_over(self, ctx):
        vs = check_plan(plan("A", OR_, STATS, OPT, GE, DM, PROJ), ctx)  # 16 學分
        assert codes(vs) == ["CREDIT_OVER"]
        assert "總學分 16 超過上限 15" in vs[0].message
        assert "至少 1 學分" in vs[0].message

    def test_under(self, ctx):
        vs = check_plan(plan("A", OR_, GE), ctx)  # 5 學分
        assert codes(vs) == ["CREDIT_UNDER"]
        assert "請再加至少 4 學分" in vs[0].message

    def test_limits_take_stricter(self):
        cons = [hard("credit_range", {"min": 12, "max": 30})]
        assert resolve_credit_limits(16, 25, cons) == (16, 25)
        cons = [hard("credit_range", {"min": 18, "max": 20})]
        assert resolve_credit_limits(16, 25, cons) == (18, 20)

    def test_soft_range_ignored(self):
        soft = Constraint(kind="credit_range", hard=False, params={"min": 18, "max": 20}, source_text="")
        assert resolve_credit_limits(16, 25, [soft]) == (16, 25)

    def test_contradiction_raises(self):
        with pytest.raises(ValueError, match="互相矛盾"):
            resolve_credit_limits(16, 25, [hard("credit_range", {"min": 10, "max": 12})])


class TestHardConstraints:
    def test_avoid_slots(self, ctx):
        c = with_(ctx, constraints=[hard("avoid_slots", {"slots": "F5F6F7F8"}, "週五下午不要排課")])
        vs = check_plan(plan("A", OR_, STATS, OPT, GE), c)
        assert codes(vs) == ["HARD_CONSTRAINT"]
        assert vs[0].course_ids == [GE]
        assert "週五 7-8" in vs[0].message and "週五下午不要排課" in vs[0].message

    def test_free_day(self, ctx):
        c = with_(ctx, constraints=[hard("free_day", {"day": "五"})])
        vs = check_plan(plan("B", OR_, ML_FRI, DM, PROG), c)
        assert codes(vs) == ["HARD_CONSTRAINT"]
        assert "週五整天空出來" in vs[0].message

    def test_must_include(self, ctx):
        c = with_(ctx, constraints=[hard("must_include", {"subject_codes": ["IEEM3600"]})])
        vs = check_plan(plan("B", OR_, ML_FRI, DM, PROG), c)
        assert codes(vs) == ["HARD_CONSTRAINT"]
        assert "最佳化方法（IEEM3600）" in vs[0].message

    def test_must_include_satisfied_by_equivalent(self, ctx):
        c = with_(ctx, constraints=[hard("must_include", {"subject_codes": ["IEEM2100"]})])
        assert check_plan(plan("A", OR_, STATS, OPT, GE), c) == []

    def test_must_exclude(self, ctx):
        c = with_(ctx, constraints=[hard("must_exclude", {"subject_codes": ["STAT3100"]})])
        vs = check_plan(plan("B", OR_, ML_FRI, DM, PROG), c)
        assert codes(vs) == ["HARD_CONSTRAINT"] and vs[0].course_ids == [DM]

    def test_max_days(self, ctx):
        c = with_(ctx, constraints=[hard("max_days_per_week", {"n": 3})])
        vs = check_plan(plan("A", OR_, STATS, OPT, GE), c)  # 一到五都有課
        assert codes(vs) == ["HARD_CONSTRAINT"]
        assert "5 天" in vs[0].message

    def test_soft_constraints_left_to_reviewer(self, ctx):
        soft = [
            Constraint(kind="max_days_per_week", hard=False, params={"n": 3}, source_text=""),
            Constraint(kind="prefer_topic", hard=False, params={"topic": "機器學習"}, source_text=""),
        ]
        assert check_plan(plan("A", OR_, STATS, OPT, GE), with_(ctx, constraints=soft)) == []


class TestSimilarity:
    def test_identical_plans(self, ctx, good_plans):
        plans = [good_plans[0], plan("B", OR_, STATS, OPT, GE), good_plans[2]]
        vs = check_plans(plans, ctx)
        assert codes(vs) == ["PLANS_TOO_SIMILAR"]
        assert vs[0].plan_id == "B" and "100%" in vs[0].message

    def test_other_section_still_counts_as_same(self, ctx):
        a = plan("A", ML_FRI, STATS, OPT, GE)
        b = plan("B", ML_TUE, STATS, OPT, GE)
        c = plan("C", OR_, ML_FRI, DM, PROG)
        assert "PLANS_TOO_SIMILAR" in codes(check_plans([a, b, c], ctx))

    def test_threshold(self, ctx):
        """5 門裡換 1 門：Jaccard = 4/6 ≈ 0.67，不算太像。"""
        a = plan("A", STATS, OPT, GE, PROJ, DM)
        b = plan("B", STATS, OPT, GE, PROJ, ML_FRI)
        c = plan("C", OR_, ML_FRI, DM, PROG)
        assert check_plans([a, b, c], with_(ctx, credit_max=20)) == []


class TestOutput:
    def test_order_is_plan_then_rule(self, ctx, good_plans):
        bad_a = plan("A", OR_, ML_TUE, "BAD")           # 未知 + 衝堂 + 學分不足
        bad_c = plan("C", STATS, OPT, SCHED, GE)         # 缺先修
        vs = check_plans([bad_a, good_plans[1], bad_c], ctx)
        assert [(v.plan_id, v.code) for v in vs] == [
            ("A", "UNKNOWN_COURSE"),
            ("A", "TIME_CONFLICT"),
            ("A", "CREDIT_UNDER"),
            ("C", "PREREQ_MISSING"),
        ]

    def test_feedback_text(self, ctx, good_plans):
        vs = check_plans([plan("A", OR_, ML_TUE, STATS), good_plans[1], good_plans[2]], ctx)
        text = format_feedback(vs)
        assert text.startswith("程式檢查發現 1 個問題（方案 A）")
        assert "- [TIME_CONFLICT] 方案 A：" in text
        assert format_feedback([]) == "程式檢查通過，沒有發現問題。"

    def test_count_by_code(self, ctx):
        vs = check_plan(plan("A", OR_, ML_TUE, "BAD"), ctx)
        assert count_by_code(vs) == {"UNKNOWN_COURSE": 1, "TIME_CONFLICT": 1, "CREDIT_UNDER": 1}
        assert set(count_by_code(vs)) <= set(RULE_CODES)


def test_build_context_from_db(conn, profile, good_plans):
    cands = [
        Candidate(course_id=cid, title="", credits=3, slots=[], category="required", fills_group="", relevance=1)
        for p in good_plans for cid in p.course_ids
    ]
    ctx = build_check_context(conn, profile, [], school_min=9, school_max=15, candidates=cands,
                              repeatable_subjects=["IEEM4100"])
    assert check_plans(good_plans, ctx) == []

    # 補上舊課名的及格紀錄後，作業研究應該被判定為已修過
    profile.taken.append(TakenCourse(subject_code="IEEM2100", title="作業研究（一）", credits=3,
                                     grade="B", passed=True, semester="11320"))
    ctx = build_check_context(conn, profile, [], school_min=9, school_max=15)
    assert "ALREADY_PASSED" in codes(check_plans(good_plans, ctx))
