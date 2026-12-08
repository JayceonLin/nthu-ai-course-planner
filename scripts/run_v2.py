"""在命令列跑「排課 → 程式檢查 → 退回修正」（V2），或只排一次（V1）。

先用 scripts/start_server.ps1 啟動模型，再執行：

    .\\.venv\\Scripts\\python.exe scripts\\run_v2.py --persona P2
    .\\.venv\\Scripts\\python.exe scripts\\run_v2.py --persona P2 --no-check       # V1：只排一次
    .\\.venv\\Scripts\\python.exe scripts\\run_v2.py --persona all                 # 六個測試人物都跑

沒有指定 --db 時使用 data/demo.db（示範資料，第一次執行會自動建立）。
每次執行的完整紀錄（缺口、候選課、每輪結果、對話內容）存到 eval/results/runs/。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner import db, demo  # noqa: E402
from planner.config import load_config  # noqa: E402
from planner.llm import LLMClient  # noqa: E402
from planner.models import Persona  # noqa: E402
from planner.pipeline import PlanningRun, run_schedule_loop  # noqa: E402
from planner.timecode import days_used, day_name, format_slots  # noqa: E402

PERSONA_DIR = ROOT / "eval" / "personas"


def find_personas(arg: str) -> list[Path]:
    if arg.lower() == "all":
        return sorted(PERSONA_DIR.glob("p*.json"))
    path = Path(arg)
    if path.exists():
        return [path]
    hits = sorted(PERSONA_DIR.glob(f"{arg.lower()}_*.json"))
    if not hits:
        raise SystemExit(f"找不到測試人物 {arg}，可用：{', '.join(p.stem for p in sorted(PERSONA_DIR.glob('p*.json')))}")
    return hits


def print_plans(run: PlanningRun, catalog: dict) -> None:
    if not run.plans:
        return
    for plan in run.plans.plans:
        courses = [catalog[c] for c in plan.course_ids if c in catalog]
        total = sum(c.credits for c in courses)
        days = "、".join(day_name(d) for d in days_used(s for c in courses for s in c.slots))
        print(f"\n方案 {plan.plan_id}：{total:g} 學分，上課日 {days or '無'}")
        print(f"  取捨：{plan.tradeoff}")
        reasons = {r.course_id: r.reason for r in plan.reasons}
        for cid in plan.course_ids:
            c = catalog.get(cid)
            if c is None:
                print(f"  - {cid}（不在開課資料中）")
                continue
            print(f"  - {c.title}（{c.credits:g}）{format_slots(c.slots)}｜{reasons.get(cid, '')}")


def run_one(path: Path, conn, llm: LLMClient, cfg: dict, args, repeatable: list[str]) -> PlanningRun:
    persona = Persona.model_validate_json(path.read_text(encoding="utf-8"))
    variant = "V1" if args.no_check else "V2"
    print(f"\n================ {persona.id} {persona.name}（{variant}）================")
    print(persona.description)
    run = run_schedule_loop(conn, persona.profile, persona.constraints, llm, cfg,
                            enable_check=not args.no_check, max_rounds=args.max_rounds,
                            repeatable_subjects=repeatable)
    catalog = db.load_courses(conn, persona.profile.target_semester)
    print_plans(run, catalog)
    print()
    if run.error:
        print(f"結果：失敗。{run.error}")
    elif run.ok:
        print(f"結果：通過程式檢查（排課 {run.calls} 次，共 {run.seconds:.0f} 秒）")
    else:
        print(f"結果：還有 {len(run.violations)} 個問題（排課 {run.calls} 次，共 {run.seconds:.0f} 秒）")
        for v in run.violations:
            print(f"  {v.render()}")

    out_dir = ROOT / "eval" / "results" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    label = re.sub(r"[^\w.-]+", "_", args.label or variant)
    out = out_dir / f"{label}_{persona.id}_{datetime.now():%Y%m%d-%H%M%S}.json"
    record = {"persona": persona.id, "persona_name": persona.name, "time": datetime.now().isoformat(timespec="seconds"),
              **run.to_dict()}
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"紀錄：{out}")
    return run


def main(argv: list[str] | None = None, llm: LLMClient | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="排課＋程式檢查迴圈（V1／V2）")
    ap.add_argument("--persona", default="P2", help="測試人物代號（P1–P6）、JSON 路徑，或 all")
    ap.add_argument("--db", help="資料庫路徑；預設用示範資料 data/demo.db")
    ap.add_argument("--no-check", action="store_true", help="V1：只排一次，不把檢查結果退回")
    ap.add_argument("--max-rounds", type=int, help="修正輪數上限（預設看 config.yaml）")
    ap.add_argument("--label", help="紀錄檔名稱前綴")
    args = ap.parse_args(argv)

    cfg = load_config()
    if args.db:
        conn, repeatable = db.connect(args.db), []
    else:
        demo_path = ROOT / "data" / "demo.db"
        conn = db.connect(demo_path)
        demo.seed_demo(conn)
        repeatable = list(demo.REPEATABLE)
    llm = llm or LLMClient.from_config(cfg)

    runs = [run_one(p, conn, llm, cfg, args, repeatable) for p in find_personas(args.persona)]
    if len(runs) > 1:
        print("\n================ 總結 ================")
        for p, r in zip(find_personas(args.persona), runs):
            state = "失敗" if r.error else ("通過" if r.ok else f"剩 {len(r.violations)} 個問題")
            print(f"{p.stem}：{state}，排課 {r.calls} 次，{r.seconds:.0f} 秒")
    if any(r.error for r in runs):
        return 2
    return 0 if all(r.ok for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
