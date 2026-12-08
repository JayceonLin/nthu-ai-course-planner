import pytest

from planner import db
from planner.models import Course, Plan, StudentProfile, TakenCourse
from planner.tools.checker import CheckContext
from tests.sample_data import (
    DM, EQUIVALENCES, GE, ML_FRI, OPT, OR_, PREREQUISITES, PROG, PROJ, SEM, STATS, make_courses, plan,
)


@pytest.fixture
def catalog() -> dict[str, Course]:
    return {c.course_id: c for c in make_courses()}


@pytest.fixture
def profile() -> StudentProfile:
    return StudentProfile(
        dept="IEEM",
        degree="學士班",
        entry_year=112,
        target_semester=SEM,
        taken=[
            TakenCourse(subject_code="MATH1010", title="微積分一", credits=4, grade="A", passed=True, semester="11210"),
            TakenCourse(subject_code="IEEM1010", title="工業工程導論", credits=3, grade="B+", passed=True, semester="11210"),
            TakenCourse(subject_code="IEEM2300", title="工程統計", credits=3, grade="D", passed=False, semester="11310"),
        ],
    )


@pytest.fixture
def ctx(catalog, profile) -> CheckContext:
    """學分上下限設 9–15，讓小型測試課表也能湊出合法方案。"""
    return CheckContext(
        catalog=catalog,
        passed=profile.passed_subjects(),
        prerequisites={"IEEM3600": {"MATH1010"}, "IEEM4200": {"IEEM2201"}},
        equivalences=[(a, b) for a, b, _ in EQUIVALENCES],
        credit_min=9,
        credit_max=15,
        repeatable_subjects={"IEEM4100"},
    )


@pytest.fixture
def good_plans() -> list[Plan]:
    """三個合法且方向不同的方案（11、12、11 學分）。"""
    return [
        plan("A", OR_, STATS, OPT, GE),
        plan("B", OR_, ML_FRI, DM, PROG),
        plan("C", STATS, ML_FRI, DM, PROJ),
    ]


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.upsert_courses(c, make_courses())
    db.add_prerequisites(c, PREREQUISITES)
    db.add_equivalences(c, EQUIVALENCES)
    yield c
    c.close()
