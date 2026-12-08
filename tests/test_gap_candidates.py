from pathlib import Path

import pytest

from planner import db, demo
from planner.models import Constraint, Persona, StudentProfile, TakenCourse
from planner.tools.candidates import build_candidates_from_db, course_level
from planner.tools.gap import TOTAL_GROUP_ID, compute_gaps_from_db, format_gaps

PERSONA_DIR = Path(__file__).resolve().parent.parent / "eval" / "personas"


@pytest.fixture(scope="module")
def demo_conn():
    conn = db.connect(":memory:")
    demo.seed_demo(conn)
    yield conn
    conn.close()


def persona(pid: str) -> Persona:
    path = next(PERSONA_DIR.glob(f"{pid.lower()}_*.json"))
    return Persona.model_validate_json(path.read_text(encoding="utf-8"))


def by_id(gaps):
    return {g.group_id.split("-")[-1]: g for g in gaps}


def pool_for(conn, pid):
    p = persona(pid)
    return build_candidates_from_db(conn, p.profile, p.constraints, repeatable_subjects=demo.REPEATABLE)


def subjects(pool, conn):
    catalog = db.load_courses(conn, demo.SEMESTER)
    return {catalog[c.course_id].subject_code for c in pool.candidates}


@pytest.mark.parametrize("pid", ["P1", "P2", "P3", "P4", "P5", "P6"])
def test_all_personas_load_and_have_candidates(demo_conn, pid):
    p = persona(pid)
    gaps = compute_gaps_from_db(demo_conn, p.profile)
    assert gaps and gaps[-1].group_id == TOTAL_GROUP_ID
    pool = build_candidates_from_db(demo_conn, p.profile, p.constraints, gaps, repeatable_subjects=demo.REPEATABLE)
    assert pool.candidates


class TestGaps:
    def test_required_first_and_missing_subjects(self, demo_conn):
        gaps = compute_gaps_from_db(demo_conn, persona("P2").profile)
        assert gaps[0].name == "系定必修"
        assert by_id(gaps)["REQ"].missing_subjects == ["IEEM3100", "IEEM3200", "IEEM3300"]

    def test_ge_counted_by_category(self, demo_conn):
        g = by_id(compute_gaps_from_db(demo_conn, persona("P2").profile))
        assert g["GEC"].earned == 4      # 科技與社會、哲學與人生都是核心通識
        assert g["GEE"].earned == 0

    def test_old_course_name_counts_as_passed(self, demo_conn):
        g = by_id(compute_gaps_from_db(demo_conn, persona("P4").profile))
        assert "IEEM2201" not in g["REQ"].missing_subjects   # 舊課名 IEEM2100 已及格
        assert "IEEM2300" in g["REQ"].missing_subjects       # 舊課名 IEEM2350 沒過

    def test_include_done(self, demo_conn):
        p = persona("P3").profile
        assert "GEC" not in by_id(compute_gaps_from_db(demo_conn, p))
        assert "GEC" in by_id(compute_gaps_from_db(demo_conn, p, include_done=True))

    def test_unknown_program(self, demo_conn):
        p = StudentProfile(dept="CS", degree="學士班", entry_year=112, target_semester="11520")
        with pytest.raises(LookupError, match="CS-BS-112"):
            compute_gaps_from_db(demo_conn, p)

    def test_format(self, demo_conn):
        text = format_gaps(compute_gaps_from_db(demo_conn, persona("P2").profile))
        assert "系定必修：已修 26 / 需要 35 學分（還差 9）" in text


class TestCandidates:
    def test_level(self):
        assert course_level("IEEM5610") == 5 and course_level("IEEM2201") == 2 and course_level("XYZ") is None

    def test_free_day_and_grad_courses_excluded(self, demo_conn):
        pool = pool_for(demo_conn, "P2")
        catalog = db.load_courses(demo_conn, demo.SEMESTER)
        assert all("F" not in {s[0] for s in catalog[c.course_id].slots} for c in pool.candidates)
        assert not {"IEEM5610", "EECS5400"} & subjects(pool, demo_conn)
        assert pool.excluded["研究所課程"] == 2

    def test_interest_boosts_relevance(self, demo_conn):
        pool = pool_for(demo_conn, "P2")
        ml = next(c for c in pool.candidates if c.title == "機器學習導論")
        assert ml.category == "dept_elective" and ml.relevance == 0.9
        assert ml.topic and all(c.topic in ("", ml.topic) for c in pool.candidates)

    def test_passed_and_prereq_excluded(self, demo_conn):
        s = subjects(pool_for(demo_conn, "P4"), demo_conn)
        assert "IEEM2201" not in s           # 舊課名已抵免
        assert {"IEEM2300", "MATH1020"} <= s  # 重修
        assert "IEEM3300" not in s           # 先修工程統計沒過

    def test_required_blocked_note(self, demo_conn):
        notes = pool_for(demo_conn, "P2").notes
        assert any("IEEM3300" in n and "週五要打工" in n for n in notes)

    def test_must_include_and_exclude(self, demo_conn):
        pool = pool_for(demo_conn, "P5")
        s = subjects(pool, demo_conn)
        assert "IEEM3600" in s and "STAT3100" not in s
        opt = next(c for c in pool.candidates if c.title == "最佳化方法")
        assert opt.relevance == 1.0

    def test_must_include_clash_note(self, demo_conn):
        notes = pool_for(demo_conn, "P6").notes
        assert any("IEEM2201" in n and "IEEM3200" in n and "衝堂" in n for n in notes)

    def test_must_include_not_offered(self, demo_conn):
        p = persona("P2")
        cons = p.constraints + [Constraint(kind="must_include", hard=True, params={"subject_codes": ["IEEM9999"]},
                                           source_text="")]
        pool = build_candidates_from_db(demo_conn, p.profile, cons)
        assert any("IEEM9999" in n and "沒有開課" in n for n in pool.notes)

    def test_limit_keeps_required(self, demo_conn):
        p = persona("P1")
        pool = build_candidates_from_db(demo_conn, p.profile, p.constraints, limit=6)
        cats = [c.category for c in pool.candidates]
        assert cats.count("required") == 5 and len(cats) == 6
        assert pool.excluded["超過候選上限"] > 0

    def test_repeatable_project_stays(self, demo_conn):
        p = persona("P1")
        p.profile.taken.append(TakenCourse(subject_code="IEEM4100", title="專題研究", credits=2, grade="A",
                                           passed=True, semester="11510"))
        pool = build_candidates_from_db(demo_conn, p.profile, p.constraints, repeatable_subjects=demo.REPEATABLE)
        assert any(c.title == "專題研究" for c in pool.candidates)


def test_relax_exclusive_musts():
    from planner.tools.candidates import relax_exclusive_musts
    cons = [Constraint(kind="must_include", hard=True, params={"subject_codes": ["IEEM2201", "IEEM3200", "IEEM3100"]},
                       source_text="這三門一定要修"),
            Constraint(kind="free_day", hard=True, params={"day": "F"}, source_text="週五打工")]
    out, notes = relax_exclusive_musts(cons, [("IEEM2201", "IEEM3200")])
    assert [(c.kind, c.hard, c.params.get("subject_codes")) for c in out] == [
        ("must_include", True, ["IEEM3100"]), ("free_day", True, None),
        ("must_include", False, ["IEEM2201", "IEEM3200"])]
    assert out[-1].source_text == "這三門一定要修" and "只能選一門" in notes[0]
    again, notes2 = relax_exclusive_musts(out, [("IEEM2201", "IEEM3200")])     # 已經是軟性 → 不再改
    assert again == out and notes2 == []
    assert relax_exclusive_musts(cons, []) == (cons, [])
