"""把 data/requirements/*.json（人工整理的科目表）匯入資料庫：programs、requirement_groups、group_courses、
equivalences（雙向抵免）、substitutions（單向替代）。

    .\\.venv\\Scripts\\python.exe scripts\\import_requirements.py

要先跑過 import_courses.py：「專業選修」這類用 dept_pool 指定的要求，會從已匯入的開課資料展開成科目清單。
JSON 格式見 data/requirements/IEEM-BS.json。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner import db  # noqa: E402
from planner.config import load_config, resolve_path  # noqa: E402
from planner.models import RequirementGroup  # noqa: E402

LEVEL = {"學士班": "BS", "碩士班": "MS"}


def expand_dept_pool(conn, dept: str, exclude_subjects: set[str], exclude_titles: list[str]) -> list[str]:
    rows = conn.execute(
        "SELECT subject_code, MAX(title) FROM courses WHERE dept = ? AND credits > 0 GROUP BY subject_code", (dept,)
    ).fetchall()
    return sorted(s for s, title in rows
                  if s not in exclude_subjects and not any(x in (title or "") for x in exclude_titles))


def import_file(conn, path: Path) -> list[str]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    fixed = {s for g in spec["groups"] for s in g.get("subjects", [])}
    lines = []
    for year in spec["entry_years"]:
        pid = f"{spec['dept']}-{LEVEL[spec['degree']]}-{year}"
        db.upsert_program(conn, pid, dept=spec["dept"], degree=spec["degree"], entry_year=year,
                          total_credits=spec["total_credits"])
        groups = []
        for g in spec["groups"]:
            subjects = list(g.get("subjects", []))
            if g.get("dept_pool"):
                subjects += expand_dept_pool(conn, g["dept_pool"], fixed, spec.get("dept_pool_exclude_titles", []))
            groups.append(RequirementGroup(
                group_id=f"{pid}-{g['key']}", program_id=pid, name=g["name"], kind=g["kind"],
                min_credits=g.get("min_credits", 0), min_courses=g.get("min_courses", 0),
                source_ref=g.get("source_ref", spec.get("source", "")), ge_category=g.get("ge_category"),
                subjects=subjects,
            ))
        db.upsert_requirement_groups(conn, groups)
        lines.append(f"{pid}：" + "、".join(f"{g.name} {len(g.subjects) or '-'} 科" for g in groups))
    db.add_equivalences(conn, [tuple(e) for e in spec.get("equivalences", [])])
    db.add_substitutions(conn, [tuple(e) for e in spec.get("substitutions", [])])
    return lines


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    cfg = load_config()
    ap = argparse.ArgumentParser(description="匯入科目表")
    ap.add_argument("--dir", default=str(ROOT / "data" / "requirements"))
    ap.add_argument("--db", default=str(resolve_path(cfg, "db")))
    args = ap.parse_args(argv)

    conn = db.connect(args.db)
    if conn.execute("SELECT COUNT(*) FROM courses").fetchone()[0] == 0:
        print("資料庫裡還沒有開課資料，請先執行 scripts\\import_courses.py")
        return 2
    for path in sorted(Path(args.dir).glob("*.json")):
        print(f"{path.name}")
        for line in import_file(conn, path):
            print(f"  {line}")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
