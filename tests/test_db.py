from planner import db
from planner.models import Course

from tests.sample_data import SEM, make_courses


def test_load_courses(conn):
    courses = db.load_courses(conn, SEM)
    assert len(courses) == len(make_courses())
    c = courses["11520IEEM220100"]
    assert c.title == "作業研究"
    assert c.slots == ["T3", "T4", "R4"]
    assert courses["11520IEEM410000"].slots == []


def test_other_semester_is_empty(conn):
    assert db.load_courses(conn, "11510") == {}


def test_slots_table_matches_timecode(conn):
    rows = conn.execute(
        "SELECT day || period FROM course_slots WHERE course_id = ? ORDER BY rowid", ("11520IEEM220100",)
    ).fetchall()
    assert sorted(r[0] for r in rows) == sorted(["T3", "T4", "R4"])


def test_upsert_updates_and_rebuilds_slots(conn):
    moved = Course(course_id="11520IEEM220100", semester=SEM, subject_code="IEEM2201", dept="IEEM",
                   title="作業研究", credits=3, time_code="F1F2")
    db.upsert_courses(conn, [moved])
    assert db.load_courses(conn, SEM)["11520IEEM220100"].slots == ["F1", "F2"]
    n = conn.execute("SELECT COUNT(*) FROM course_slots WHERE course_id = ?", ("11520IEEM220100",)).fetchone()[0]
    assert n == 2


def test_find_courses_by_slot_with_sql(conn):
    """course_slots 可以直接用 SQL 找某時段的課，候選課篩選會用到。"""
    rows = conn.execute(
        "SELECT course_id FROM course_slots WHERE day = 'R' AND period = '4' ORDER BY course_id"
    ).fetchall()
    assert [r[0] for r in rows] == ["11520IEEM220100", "11520IEEM350101"]


def test_prerequisites_and_equivalences(conn):
    assert db.load_prerequisites(conn) == {"IEEM3600": [frozenset({"MATH1010"})], "IEEM4200": [frozenset({"IEEM2201"})]}


def test_prerequisite_groups(conn):
    db.set_prerequisites(conn, "IEEM3010", [["MATH1030", "MATH1010"], ["IEEM2010"]], {"MATH1030": "C-"})
    assert db.load_prerequisites(conn)["IEEM3010"] == [frozenset({"MATH1030", "MATH1010"}), frozenset({"IEEM2010"})]
    grade = conn.execute("SELECT min_grade FROM prerequisites WHERE prereq_subject_code = 'MATH1030'").fetchone()[0]
    assert grade == "C-"


def test_repeatable(conn):
    db.set_repeatable(conn, {"LANG2000": "同課號多個主題"})
    assert db.load_repeatable(conn) == {"LANG2000"}
    assert db.load_equivalences(conn) == [("IEEM2100", "IEEM2201")]


def test_connect_is_idempotent(tmp_path):
    path = tmp_path / "courses.db"
    c1 = db.connect(path)
    db.upsert_courses(c1, make_courses()[:1])
    c1.close()
    c2 = db.connect(path)  # 再開一次不會清掉資料
    assert len(db.load_courses(c2, SEM)) == 1
    c2.close()


def test_migrates_old_database(tmp_path):
    """舊版資料庫（requirement_groups 沒有 area 欄位）打開時自動補上。"""
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE requirement_groups (group_id TEXT PRIMARY KEY, program_id TEXT NOT NULL, name TEXT NOT NULL, "
                "kind TEXT NOT NULL, min_credits REAL NOT NULL DEFAULT 0, min_courses INTEGER NOT NULL DEFAULT 0, "
                "source_ref TEXT NOT NULL DEFAULT '', ge_category TEXT)")
    old.commit()
    old.close()
    conn = db.connect(path)
    assert "area" in {r[1] for r in conn.execute("PRAGMA table_info(requirement_groups)")}
    conn.close()
