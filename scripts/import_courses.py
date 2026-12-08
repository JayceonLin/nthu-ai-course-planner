"""把 data/raw/courses/ 裡的清大開課資料匯入資料庫（courses、course_slots、prerequisites、repeatable_subjects）。

    .\\.venv\\Scripts\\python.exe scripts\\import_courses.py
    .\\.venv\\Scripts\\python.exe scripts\\import_courses.py --proxy 11520=11320

--proxy 目標=來源：目標學期的課表還沒公布時，先用來源學期的課表暫代（例如用 113 下代替 115 下）。
115 下課表公布後（課務組的 open_course_data.json 會換成新學期），重新下載並執行一次即可，暫代資料會被取代。

資料來源與下載方式見 data/raw/README.md。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner import db  # noqa: E402
from planner.config import load_config, resolve_path  # noqa: E402
from planner.nthu_import import build, make_proxy, read_sources  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    cfg = load_config()
    ap = argparse.ArgumentParser(description="匯入清大開課資料")
    ap.add_argument("--raw", default=str(resolve_path(cfg, "raw") / "courses"), help="原始檔資料夾")
    ap.add_argument("--db", default=str(resolve_path(cfg, "db")), help="資料庫路徑")
    ap.add_argument("--proxy", action="append", default=[], metavar="目標=來源",
                    help="用來源學期課表暫代目標學期，例如 11520=11320，可重複指定")
    args = ap.parse_args(argv)

    raw = Path(args.raw)
    print(f"讀取 {raw} …")
    records = read_sources(raw)
    print(f"共 {len(records)} 筆原始資料")
    result = build(records)
    for line in result.report.lines():
        print("  " + line)

    courses = list(result.courses)
    for spec in args.proxy:
        target, source = spec.split("=")
        proxy = make_proxy(result.courses, target=target, source=source)
        print(f"  暫代：{target} ← {source}（{len(proxy)} 門）")
        courses += proxy

    conn = db.connect(args.db)
    with conn:
        for spec in args.proxy:          # 重新匯入時先清掉舊的暫代資料
            conn.execute("DELETE FROM courses WHERE semester = ?", (spec.split("=")[0],))
    n = db.upsert_courses(conn, courses)
    for subject, (groups, grades) in result.prerequisites.items():
        db.set_prerequisites(conn, subject, groups, grades)
    db.set_repeatable(conn, result.repeatable)
    db.add_substitutions(conn, result.substitutions)
    conn.close()
    print(f"已寫入 {args.db}：{n} 門課、{len(result.prerequisites)} 個科目的先修條件、"
          f"{len(result.repeatable)} 個可重複修科目、{len(result.substitutions)} 組Ａ／Ｂ版替代")
    return 0


if __name__ == "__main__":
    sys.exit(main())
