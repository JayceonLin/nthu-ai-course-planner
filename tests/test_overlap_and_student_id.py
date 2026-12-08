import pytest
from pydantic import ValidationError

from planner.equiv import EquivalenceMap
from planner.models import Course, RequirementGroup, StudentProfile, TakenCourse, entry_year_from_student_id
from planner.tools.candidates import build_candidates
from planner.tools.gap import compute_gaps, find_overlaps, format_overlaps, matching_areas

PID = "IEEM-BS-112"
GROUPS = [
    RequirementGroup(group_id=f"{PID}-REQ", program_id=PID, name="系定必修", kind="required",
                     min_credits=3, subjects=["IEEM3010"]),
    RequirementGroup(group_id=f"{PID}-ECON", program_id=PID, name="經濟學原理（擇一）", kind="elective_pool",
                     min_credits=3, min_courses=1, subjects=["ECON1001", "ECON1002"]),
    RequirementGroup(group_id=f"{PID}-GEC", program_id=PID, name="核心通識", kind="ge",
                     ge_category="核心通識", min_credits=4),
    RequirementGroup(group_id=f"{PID}-GEALL", program_id=PID, name="通識合計", kind="ge",
                     ge_category="核心通識,選修通識", min_credits=6),
]
SUBJECT_GE = {"ECON1001": "核心通識 4", "ECON1002": "核心通識 4", "GEC1103": "核心通識 1", "CL2806": "選修通識 人文"}
EQ = EquivalenceMap()


def profile(**kw) -> StudentProfile:
    taken = [
        TakenCourse(subject_code="ECON1001", title="經濟學原理一", credits=3, grade="B", passed=True, semester="11210"),
        TakenCourse(subject_code="GEC1103", title="價值與實踐", credits=2, grade="A", passed=True, semester="11210"),
        TakenCourse(subject_code="CL2806", title="古今詩詞吟唱", credits=2, grade="A", passed=True, semester="11220"),
    ]
    return StudentProfile(dept="IEEM", degree="學士班", student_id="112999001", target_semester="11520",
                          taken=taken, **kw)


def gaps_by_name(p, **kw):
    return {g.name: g for g in compute_gaps(GROUPS, p, EQ, subject_ge=SUBJECT_GE, include_done=True, **kw)}


class TestStudentId:
    def test_entry_year_from_id(self):
        assert entry_year_from_student_id("112034501") == 112
        p = profile()
        assert p.entry_year == 112 and p.year_level() == 4

    def test_id_overrides_entry_year(self):
        p = StudentProfile(dept="IEEM", degree="學士班", student_id="113000123", entry_year=110,
                           target_semester="11520")
        assert p.entry_year == 113

    @pytest.mark.parametrize("bad", ["abc123456", "0991234567", "12"])
    def test_bad_id(self, bad):
        with pytest.raises(ValidationError, match="學號"):
            StudentProfile(dept="IEEM", degree="學士班", student_id=bad, target_semester="11520")

    def test_needs_id_or_year(self):
        with pytest.raises(ValidationError, match="學號"):
            StudentProfile(dept="IEEM", degree="學士班", target_semester="11520")

    def test_grade_level_override(self):
        """轉學生：適用的科目表年度和實際年級可能不同。"""
        p = StudentProfile(dept="IEEM", degree="學士班", student_id="114999001", grade_level=4, target_semester="11520")
        assert p.entry_year == 114 and p.year_level() == 4


class TestOverlap:
    def test_areas(self):
        assert matching_areas("ECON1001", GROUPS, EQ, SUBJECT_GE) == ["經濟學原理（擇一）", "通識"]
        assert matching_areas("GEC1103", GROUPS, EQ, SUBJECT_GE) == ["通識"]   # 核心通識與通識合計同一區塊

    def test_undecided_defaults_to_first_area(self):
        p = profile()
        [c] = find_overlaps(GROUPS, p, EQ, SUBJECT_GE)
        assert (c.subject_code, c.chosen, c.decided) == ("ECON1001", "經濟學原理（擇一）", False)
        g = gaps_by_name(p)
        assert g["經濟學原理（擇一）"].earned == 3
        assert g["核心通識"].earned == 2 and g["通識合計"].earned == 4       # 經濟學原理一不重複算進通識
        assert "請選擇" in format_overlaps([c])[0]

    @pytest.mark.parametrize("choice", ["通識", "核心通識", "GEC", f"{PID}-GEALL"])
    def test_student_choice(self, choice):
        p = profile(count_as={"ECON1001": choice})
        [c] = find_overlaps(GROUPS, p, EQ, SUBJECT_GE)
        assert c.chosen == "通識" and c.decided
        g = gaps_by_name(p)
        assert g["經濟學原理（擇一）"].earned == 0
        assert g["經濟學原理（擇一）"].missing_subjects == ["ECON1001", "ECON1002"]
        assert g["核心通識"].earned == 5 and g["通識合計"].earned == 7

    def test_unknown_choice_is_ignored(self):
        [c] = find_overlaps(GROUPS, profile(count_as={"ECON1001": "體育"}), EQ, SUBJECT_GE)
        assert not c.decided

    def test_candidate_marks_either_area(self):
        p = profile(count_as={"ECON1001": "通識"})
        p.taken = [t for t in p.taken if t.subject_code != "GEC1103"]     # 讓通識也還有缺口
        gaps = compute_gaps(GROUPS, p, EQ, subject_ge=SUBJECT_GE)
        catalog = {"11520ECON100200": Course(course_id="11520ECON100200", semester="11520", subject_code="ECON1002",
                                              dept="ECON", title="經濟學原理二", credits=3, time_code="M7M8M9",
                                              ge_category="核心通識 4")}
        pool = build_candidates(catalog, p, [], gaps, GROUPS, EQ, {})
        [c] = pool.candidates
        assert c.fills_group == "經濟學原理（擇一）／通識（擇一採計）"
