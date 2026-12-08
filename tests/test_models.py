import json

import pytest
from pydantic import ValidationError

from planner.models import (
    LLM_OUTPUT_MODELS,
    Constraint,
    Course,
    Plan,
    PlanSet,
)


def con(kind, params, hard=True):
    return Constraint(kind=kind, hard=hard, params=params, source_text="")


class TestConstraint:
    def test_avoid_slots_accepts_timecode_string(self):
        c = con("avoid_slots", {"slots": "F5F6F7F8"})
        assert c.params["slots"] == ["F5", "F6", "F7", "F8"]

    def test_avoid_slots_accepts_list(self):
        c = con("avoid_slots", {"slots": ["m1", "M2M3"]})
        assert c.params["slots"] == ["M1", "M2", "M3"]

    def test_avoid_slots_bad_code(self):
        with pytest.raises(ValidationError, match="星期代碼"):
            con("avoid_slots", {"slots": "X5"})

    @pytest.mark.parametrize("day", ["F", "五", "週五"])
    def test_free_day(self, day):
        assert con("free_day", {"day": day}).params["day"] == "F"

    def test_missing_param(self):
        with pytest.raises(ValidationError, match="缺少參數"):
            con("credit_range", {"min": 12})

    def test_credit_range(self):
        c = con("credit_range", {"min": "15", "max": 20})
        assert c.params == {"min": 15.0, "max": 20.0}
        with pytest.raises(ValidationError, match="大於"):
            con("credit_range", {"min": 22, "max": 18})

    def test_must_include_single_string(self):
        assert con("must_include", {"subject_codes": " IEEM3600 "}).params["subject_codes"] == ["IEEM3600"]

    def test_max_days_range(self):
        assert con("max_days_per_week", {"n": "4"}).params["n"] == 4
        with pytest.raises(ValidationError):
            con("max_days_per_week", {"n": 0})

    def test_unknown_kind(self):
        with pytest.raises(ValidationError):
            con("no_morning", {})


class TestPlanSet:
    @staticmethod
    def _plan(pid):
        return Plan(plan_id=pid, course_ids=[" X "], reasons=[], tradeoff="")

    def test_valid_and_sorted(self):
        ps = PlanSet(plans=[self._plan("C"), self._plan("A"), self._plan("B")])
        assert [p.plan_id for p in ps.plans] == ["A", "B", "C"]
        assert ps.plans[0].course_ids == ["X"]

    def test_needs_exactly_three(self):
        with pytest.raises(ValidationError):
            PlanSet(plans=[self._plan("A"), self._plan("B")])

    def test_ids_must_be_unique(self):
        with pytest.raises(ValidationError, match="A、B、C"):
            PlanSet(plans=[self._plan("A"), self._plan("A"), self._plan("B")])

    def test_parse_from_llm_json(self):
        text = json.dumps({"plans": [
            {"plan_id": p, "course_ids": ["11520IEEM220100"],
             "reasons": [{"course_id": "11520IEEM220100", "reason": "必修"}], "tradeoff": "…"}
            for p in "ABC"
        ]}, ensure_ascii=False)
        ps = PlanSet.model_validate_json(text)
        assert ps.plans[1].reasons[0].reason == "必修"


def test_course_slots_from_timecode():
    c = Course(course_id="X", semester="11520", subject_code="S", dept="D", title="T", credits=3, time_code="R4R3")
    assert c.slots == ["R3", "R4"]


def test_profile_passed_subjects(profile):
    assert profile.passed_subjects() == {"MATH1010": "微積分一", "IEEM1010": "工業工程導論"}
    assert profile.earned_credits() == 7


@pytest.mark.parametrize("model", LLM_OUTPUT_MODELS, ids=lambda m: m.__name__)
def test_llm_schemas_avoid_unsupported_features(model):
    """llama.cpp 的 JSON schema 文法對 prefixItems（tuple）與 anyOf（Optional）支援不完整。"""
    schema = json.dumps(model.model_json_schema())
    for bad in ("prefixItems", "anyOf", "oneOf"):
        assert bad not in schema, f"{model.__name__} 的 schema 用到了 {bad}"


def test_plan_schema_has_length_limits():
    """字串、清單都有上限，llama.cpp 依 schema 產生輸出時就不會無限重複。"""
    from planner.models import PlanSet
    defs = PlanSet.model_json_schema()["$defs"]
    assert defs["CourseReason"]["properties"]["reason"]["maxLength"] == 200
    assert defs["Plan"]["properties"]["tradeoff"]["maxLength"] == 400
    assert defs["Plan"]["properties"]["course_ids"]["maxItems"] == 15
