"""SQLite 資料層：開課資料、科目表、先修與抵免關係。

科目表（哪些課算必修、選修、通識）整份用 SQL 取出，不走 RAG；
RAG 只用來查文字規定（見 tools/rules_rag.py）。
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from planner.models import Course, RequirementGroup, StudentProfile
from planner.timecode import parse_timecode

SCHEMA = """
CREATE TABLE IF NOT EXISTS courses (
    course_id    TEXT PRIMARY KEY,          -- 科號（含學期與班別）
    semester     TEXT NOT NULL,             -- 例如 11520
    subject_code TEXT NOT NULL,             -- 科目代碼（不含學期與班別）
    dept         TEXT NOT NULL,
    title        TEXT NOT NULL,
    credits      REAL NOT NULL,
    instructor   TEXT NOT NULL DEFAULT '',
    time_code    TEXT NOT NULL DEFAULT '',  -- 清大時間碼，例如 T3T4R3R4
    room         TEXT NOT NULL DEFAULT '',
    capacity     INTEGER,
    ge_category  TEXT,
    syllabus     TEXT NOT NULL DEFAULT '',
    note         TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_courses_semester ON courses(semester);
CREATE INDEX IF NOT EXISTS idx_courses_subject  ON courses(subject_code);

CREATE TABLE IF NOT EXISTS course_slots (       -- 由 time_code 展開，方便用 SQL 查時段
    course_id TEXT NOT NULL REFERENCES courses(course_id) ON DELETE CASCADE,
    day       TEXT NOT NULL,
    period    TEXT NOT NULL,
    PRIMARY KEY (course_id, day, period)
);

CREATE TABLE IF NOT EXISTS programs (           -- 學制，例如 IEEM-BS-112
    program_id    TEXT PRIMARY KEY,
    dept          TEXT NOT NULL,
    degree        TEXT NOT NULL,
    entry_year    INTEGER NOT NULL,
    total_credits REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS requirement_groups ( -- 科目表裡的一個要求，例如「系定必修」
    group_id    TEXT PRIMARY KEY,
    program_id  TEXT NOT NULL REFERENCES programs(program_id),
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('required', 'elective_pool', 'ge', 'other')),
    min_credits REAL NOT NULL DEFAULT 0,
    min_courses INTEGER NOT NULL DEFAULT 0,
    source_ref  TEXT NOT NULL DEFAULT '',       -- 出處，例如「112 學年度科目表 第 2 頁」
    ge_category TEXT,                           -- kind = ge 時用來比對開課資料的通識類別開頭
    area        TEXT                            -- 計算學分的區塊（空白＝通識類同一區、其他各自一區）
);

CREATE TABLE IF NOT EXISTS group_courses (
    group_id     TEXT NOT NULL REFERENCES requirement_groups(group_id),
    subject_code TEXT NOT NULL,
    PRIMARY KEY (group_id, subject_code)
);

CREATE TABLE IF NOT EXISTS prerequisites (      -- 同一 alt_group 內任選一科及格即可；不同 alt_group 都要滿足
    subject_code        TEXT NOT NULL,
    alt_group           INTEGER NOT NULL DEFAULT 0,
    prereq_subject_code TEXT NOT NULL,
    min_grade           TEXT,                   -- 擋修說明裡的成績門檻（例如 C-），目前只記錄
    PRIMARY KEY (subject_code, alt_group, prereq_subject_code)
);

CREATE TABLE IF NOT EXISTS repeatable_subjects ( -- 可重複修的科目（同一課號不同主題，例如選讀英文、體育）
    subject_code TEXT PRIMARY KEY,
    reason       TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS substitutions (      -- 單向替代：substitute 可以代替 required，反過來不行（Ａ版可代Ｂ版）
    required_code   TEXT NOT NULL,
    substitute_code TEXT NOT NULL,
    note            TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (required_code, substitute_code)
);

CREATE TABLE IF NOT EXISTS equivalences (       -- 新舊課名、可互相抵免的科目
    subject_code    TEXT NOT NULL,
    equivalent_code TEXT NOT NULL,
    note            TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (subject_code, equivalent_code)
);
"""

_COURSE_COLUMNS = (
    "course_id", "semester", "subject_code", "dept", "title", "credits", "instructor",
    "time_code", "room", "capacity", "ge_category", "syllabus", "note",
)


def connect(path: str | Path = ":memory:", *, check_same_thread: bool = True) -> sqlite3.Connection:
    """開啟資料庫並建立資料表（已存在就跳過）。介面（Streamlit）跨執行緒使用時 check_same_thread=False。"""
    conn = sqlite3.connect(str(path), check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


# 舊版資料庫缺的欄位：(資料表, 欄位, 型別)
_ADDED_COLUMNS = [("requirement_groups", "area", "TEXT")]


def _migrate(conn: sqlite3.Connection) -> None:
    for table, column, ctype in _ADDED_COLUMNS:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ctype}")
    conn.commit()


def upsert_courses(conn: sqlite3.Connection, courses: Iterable[Course]) -> int:
    """新增或更新開課資料，並重建該課的 course_slots。回傳處理筆數。"""
    cols = ", ".join(_COURSE_COLUMNS)
    marks = ", ".join("?" for _ in _COURSE_COLUMNS)
    updates = ", ".join(f"{c} = excluded.{c}" for c in _COURSE_COLUMNS if c != "course_id")
    sql = f"INSERT INTO courses ({cols}) VALUES ({marks}) ON CONFLICT(course_id) DO UPDATE SET {updates}"
    n = 0
    with conn:
        for course in courses:
            conn.execute(sql, [getattr(course, c) for c in _COURSE_COLUMNS])
            conn.execute("DELETE FROM course_slots WHERE course_id = ?", (course.course_id,))
            conn.executemany(
                "INSERT INTO course_slots (course_id, day, period) VALUES (?, ?, ?)",
                [(course.course_id, s[0], s[1]) for s in parse_timecode(course.time_code)],
            )
            n += 1
    return n


def load_courses(conn: sqlite3.Connection, semester: str) -> dict[str, Course]:
    """某學期全部開課資料，course_id → Course。"""
    rows = conn.execute(
        f"SELECT {', '.join(_COURSE_COLUMNS)} FROM courses WHERE semester = ? ORDER BY course_id",
        (semester,),
    ).fetchall()
    return {r["course_id"]: Course(**dict(r)) for r in rows}


def subject_info(conn: sqlite3.Connection, subject_code: str) -> tuple[str, float] | None:
    """科目代碼 → (課名, 學分)，取最近一次開課的資料；沒開過回傳 None。"""
    row = conn.execute("SELECT title, credits FROM courses WHERE subject_code = ? ORDER BY semester DESC LIMIT 1",
                       (subject_code,)).fetchone()
    return (row[0], float(row[1])) if row else None


def add_prerequisites(conn: sqlite3.Connection, pairs: Iterable[tuple[str, str]]) -> None:
    """pairs：(科目, 先修科目)，每一對都是「一定要修過」（各自一個 alt_group）。"""
    with conn:
        for subject, prereq in pairs:
            row = conn.execute("SELECT COALESCE(MAX(alt_group), -1) + 1 FROM prerequisites WHERE subject_code = ?",
                               (subject,)).fetchone()
            conn.execute("INSERT OR IGNORE INTO prerequisites (subject_code, alt_group, prereq_subject_code) "
                         "VALUES (?, ?, ?)", (subject, row[0], prereq))


def set_prerequisites(conn: sqlite3.Connection, subject: str, groups: Iterable[Iterable[str]],
                      min_grades: dict[str, str] | None = None) -> None:
    """整批取代某科目的先修條件：groups 每一組內任選一科及格即可，各組都要滿足。"""
    min_grades = min_grades or {}
    with conn:
        conn.execute("DELETE FROM prerequisites WHERE subject_code = ?", (subject,))
        for i, group in enumerate(groups):
            conn.executemany(
                "INSERT OR IGNORE INTO prerequisites (subject_code, alt_group, prereq_subject_code, min_grade) "
                "VALUES (?, ?, ?, ?)",
                [(subject, i, p, min_grades.get(p)) for p in group],
            )


def load_prerequisites(conn: sqlite3.Connection) -> dict[str, list[frozenset[str]]]:
    """科目 → 先修條件組（每組任選一科即可，所有組都要滿足）。"""
    groups: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    for subject, g, pre in conn.execute("SELECT subject_code, alt_group, prereq_subject_code FROM prerequisites"):
        groups[subject][g].add(pre)
    return {s: [frozenset(v) for _, v in sorted(gs.items())] for s, gs in groups.items()}


def set_repeatable(conn: sqlite3.Connection, subjects: dict[str, str]) -> None:
    """subjects：科目代碼 → 原因。整批取代。"""
    with conn:
        conn.execute("DELETE FROM repeatable_subjects")
        conn.executemany("INSERT INTO repeatable_subjects (subject_code, reason) VALUES (?, ?)", subjects.items())


def load_repeatable(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT subject_code FROM repeatable_subjects")}


def add_equivalences(conn: sqlite3.Connection, pairs: Iterable[tuple[str, str] | tuple[str, str, str]]) -> None:
    """pairs：(科目, 等同科目) 或 (科目, 等同科目, 備註)。"""
    rows = [(p[0], p[1], p[2] if len(p) > 2 else "") for p in pairs]
    with conn:
        conn.executemany(
            "INSERT OR IGNORE INTO equivalences (subject_code, equivalent_code, note) VALUES (?, ?, ?)",
            rows,
        )


def load_equivalences(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    return [(r[0], r[1]) for r in conn.execute("SELECT subject_code, equivalent_code FROM equivalences")]


def add_substitutions(conn: sqlite3.Connection, rows: Iterable[tuple[str, str] | tuple[str, str, str]]) -> None:
    """rows：(被要求的科目, 可以代替它的科目[, 備註])。"""
    data = [(r[0], r[1], r[2] if len(r) > 2 else "") for r in rows]
    with conn:
        conn.executemany("INSERT OR IGNORE INTO substitutions (required_code, substitute_code, note) VALUES (?, ?, ?)",
                         data)


def load_substitutions(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    return [(r[0], r[1]) for r in conn.execute("SELECT required_code, substitute_code FROM substitutions")]


def load_equivalence_map(conn: sqlite3.Connection):
    """等同（雙向）＋替代（單向）合在一起的對照表。"""
    from planner.equiv import EquivalenceMap

    return EquivalenceMap(load_equivalences(conn), load_substitutions(conn))


# ---------------------------------------------------------------- 科目表

def program_id_for(profile: StudentProfile) -> str:
    """學制代碼，例如 IEEM-BS-112（學士班）、IEEM-MS-114（碩士班）。"""
    level = {"學士班": "BS", "碩士班": "MS"}[profile.degree]
    return f"{profile.dept}-{level}-{profile.entry_year}"


def upsert_program(conn: sqlite3.Connection, program_id: str, *, dept: str, degree: str,
                   entry_year: int, total_credits: float) -> None:
    with conn:
        conn.execute(
            "INSERT INTO programs (program_id, dept, degree, entry_year, total_credits) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(program_id) DO UPDATE SET dept = excluded.dept, degree = excluded.degree, "
            "entry_year = excluded.entry_year, total_credits = excluded.total_credits",
            (program_id, dept, degree, entry_year, total_credits),
        )


def load_program(conn: sqlite3.Connection, program_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM programs WHERE program_id = ?", (program_id,)).fetchone()
    return dict(row) if row else None


def upsert_requirement_groups(conn: sqlite3.Connection, groups: Iterable[RequirementGroup]) -> None:
    """新增或更新科目表的要求，並重建每一項對應的科目清單。"""
    with conn:
        for g in groups:
            conn.execute(
                "INSERT INTO requirement_groups "
                "(group_id, program_id, name, kind, min_credits, min_courses, source_ref, ge_category, area) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(group_id) DO UPDATE SET "
                "program_id = excluded.program_id, name = excluded.name, kind = excluded.kind, "
                "min_credits = excluded.min_credits, min_courses = excluded.min_courses, "
                "source_ref = excluded.source_ref, ge_category = excluded.ge_category, area = excluded.area",
                (g.group_id, g.program_id, g.name, g.kind, g.min_credits, g.min_courses, g.source_ref,
                 g.ge_category, g.area),
            )
            conn.execute("DELETE FROM group_courses WHERE group_id = ?", (g.group_id,))
            conn.executemany("INSERT OR IGNORE INTO group_courses (group_id, subject_code) VALUES (?, ?)",
                             [(g.group_id, s) for s in g.subjects])


def load_requirement_groups(conn: sqlite3.Connection, program_id: str) -> list[RequirementGroup]:
    groups = []
    for r in conn.execute("SELECT * FROM requirement_groups WHERE program_id = ? ORDER BY group_id", (program_id,)):
        subjects = [x[0] for x in conn.execute(
            "SELECT subject_code FROM group_courses WHERE group_id = ? ORDER BY subject_code", (r["group_id"],))]
        groups.append(RequirementGroup(**dict(r), subjects=subjects))
    return groups


def load_subject_ge_map(conn: sqlite3.Connection) -> dict[str, str]:
    """科目代碼 → 通識類別（取任一學期的開課資料），用來判斷已修過的課算哪一類通識。"""
    rows = conn.execute(
        "SELECT subject_code, ge_category FROM courses WHERE ge_category IS NOT NULL AND ge_category != '' "
        "ORDER BY semester DESC"
    )
    result: dict[str, str] = {}
    for subject, ge in rows:
        result.setdefault(subject, ge)
    return result
