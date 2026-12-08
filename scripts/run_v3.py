"""在命令列跑完整的多 Agent 流程（V3，LangGraph）：

    分析缺口 → 確認（年級、重疊的課算哪區）→ 規定分析 → 排課 → 程式檢查 → 審查 → 結果

先用 scripts/start_server.ps1 啟動模型，再執行：

    .\\.venv\\Scripts\\python.exe scripts\\run_v3.py --persona R1 --db data\\courses.db
    .\\.venv\\Scripts\\python.exe scripts\\run_v3.py --persona P2 --yes             # 不問確認問題，直接用預設
    .\\.venv\\Scripts\\python.exe scripts\\run_v3.py --persona all --yes --no-review # 消融實驗：拿掉審查
    .\\.venv\\Scripts\\python.exe scripts\\run_v3.py --transcript 成績單.pdf --db data\\courses.db  # 用真的成績單

規定分析需要先建索引（scripts/build_rule_index.py）；沒有索引時會自動略過規定分析。
每次執行的完整紀錄存到 eval/results/runs/（不含學號）。用 --transcript 時預設不存紀錄（裡面有從成績單推出的缺口），
要存請加 --save-record。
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
from planner.agents.reviewer import format_issue  # noqa: E402
from planner.config import load_config, resolve_path  # noqa: E402
from planner.graph import GraphDeps, GraphOptions, run_graph  # noqa: E402
from planner.llm import LLMClient  # noqa: E402
from planner.models import Persona, ReviewIssue  # noqa: E402
from planner.timecode import day_name, days_used, format_slots  # noqa: E402
from planner.tools.rules_rag import RulesIndex  # noqa: E402

PERSONA_DIR = ROOT / "eval" / "personas"


def find_personas(arg: str) -> list[Path]:
    if arg.lower() == "all":
        return sorted(PERSONA_DIR.glob("p*.json"))
    path = Path(arg)
    if path.exists():
        return [path]
    hits = sorted(PERSONA_DIR.glob(f"{arg.lower()}_*.json"))
    if not hits:
        raise SystemExit(f"找不到測試人物 {arg}")
    return hits


def ask(payload: dict) -> dict:
    """在終端機問確認問題（直接按 Enter = 用預設）。"""
    print("\n---------------- 請確認 ----------------")
    sid = f"學號前三碼 {payload['student_id_prefix']} → " if payload["student_id_prefix"] else ""
    print(f"{sid}適用 {payload['entry_year']} 學年度科目表；目標學期是 {payload['year_level']} 年級，"
          f"每學期 {payload['credit_limits'][0]:g}–{payload['credit_limits'][1]:g} 學分")
    tr = payload.get("transcript")
    if tr:
        how = "文字層" if tr["method"] == "text" else "模型讀圖"
        print(f"成績單（{how}）：{tr['terms']} 個學期、{tr['courses']} 門課；系所：{tr['dept_name'] or '沒讀到'}")
        for w in tr["warnings"]:
            print(f"  ！{w}")
    print("畢業缺口：")
    print(payload["gaps_text"])
    for note in payload["notes"]:
        print(f"提醒：{note}")
    answer: dict = {}
    doing = input("這學期正在修、還沒有成績的課，請輸入科目代碼（例如 IEEM3020，逗號分隔；Enter 略過）：").strip()
    if doing:
        answer["in_progress"] = [x for x in doing.replace("，", ",").split(",") if x.strip()]
    if payload.get("transfer_credits") and payload.get("waivable"):
        print(f"成績單有 {payload['transfer_credits']:g} 學分抵免沒有列出科目。下面是還沒修過的必修：")
        for w in payload["waivable"]:
            print(f"  {w['subject_code']} {w['title']}（{w['credits'] or '?'} 學分，{w['group']}）")
        waived = input("其中已經抵免的請輸入科目代碼（逗號分隔；Enter 略過）：").strip()
        if waived:
            answer["waived"] = [x for x in waived.replace("，", ",").split(",") if x.strip()]
    grade = input(f"年級正確嗎？轉學或休學過的話請輸入實際年級（Enter = {payload['year_level']}）：").strip()
    if grade:
        answer["grade_level"] = int(grade)
    count_as = {}
    for c in payload["overlaps"]:
        opts = c["options"]
        menu = "、".join(f"{i + 1}={o}" for i, o in enumerate(opts))
        pick = input(f"{c['title']}（{c['subject_code']}，{c['credits']:g} 學分）要算在哪一區？{menu}"
                     f"（Enter = {c['chosen']}）：").strip()
        if pick.isdigit() and 1 <= int(pick) <= len(opts):
            count_as[c["subject_code"]] = opts[int(pick) - 1]
        elif not c["decided"]:
            count_as[c["subject_code"]] = c["chosen"]
    if count_as:
        answer["count_as"] = count_as
    return answer


def print_result(r: dict, catalog: dict) -> None:
    if r["rule_notes"]:
        print("\n相關規定：")
        for n in r["rule_notes"]:
            print(f"  - {n['rule']}（{n['source']}）")
    issues = [ReviewIssue(**i) for i in (r["review"] or {}).get("issues", [])]
    titles = {cid: c.title for cid, c in catalog.items()}
    for plan in (r["plans"] or {}).get("plans", []):
        courses = [catalog[c] for c in plan["course_ids"] if c in catalog]
        total = sum(c.credits for c in courses)
        days = "、".join(day_name(d) for d in days_used(s for c in courses for s in c.slots))
        print(f"\n方案 {plan['plan_id']}：{total:g} 學分，上課日 {days or '無'}")
        print(f"  取捨：{plan['tradeoff']}")
        reasons = {x["course_id"]: x["reason"] for x in plan["reasons"]}
        for cid in plan["course_ids"]:
            c = catalog.get(cid)
            print(f"  - {c.title}（{c.credits:g}）{format_slots(c.slots)}｜{reasons.get(cid, '')}" if c
                  else f"  - {cid}（不在開課資料中）")
        for i in issues:
            if i.plan_id == plan["plan_id"]:
                print(f"  ! {format_issue(i, titles)}")
    for w in r["warnings"]:
        print(f"\n注意：{w}")


def run_transcript(conn, llm: LLMClient, cfg: dict, index, args, repeatable: list[str]) -> dict:
    """用真的成績單跑：成績單只讀進記憶體；預設不存紀錄。"""
    constraints = []
    if args.persona:
        constraints = Persona.model_validate_json(find_personas(args.persona)[0].read_text(encoding="utf-8")).constraints
    options = GraphOptions.from_config(cfg, enable_check=False if args.no_check else None,
                                       enable_review=False if args.no_review else None,
                                       enable_rules=False if args.no_rules or index is None else None,
                                       max_rounds=args.max_rounds, confirm=not args.yes)
    path = Path(args.transcript)
    print(f"\n================ 成績單 {path.name}（{options.variant}）================")
    deps = GraphDeps(conn=conn, llm=llm, cfg=cfg, index=index, options=options, repeatable_subjects=repeatable)
    context = {"dept": args.dept, "degree": args.degree, "target_semester": args.target or cfg["target_semester"],
               "student_id": args.student_id or ""}
    r = run_graph(deps, None, constraints, upload={"name": path.name, "data": path.read_bytes()},
                  context=context, answer_fn=ask)
    target = args.target or cfg["target_semester"]
    print_result(r, db.load_courses(conn, target))
    print()
    if r["error"]:
        print(f"結果：失敗。{r['error']}")
    else:
        state = "通過程式檢查" if r["ok"] else f"還有 {len(r['final_violation_messages'])} 個問題"
        print(f"結果：{state}（排課 {r['calls']} 次，共 {r['seconds']:.0f} 秒）")
    if args.save_record:
        save_record(r, "transcript", "真的成績單", args)
    return r


def save_record(r: dict, pid: str, name: str, args, variant: str | None = None) -> None:
    out_dir = ROOT / "eval" / "results" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    label = re.sub(r"[^\w.-]+", "_", args.label or variant or r["variant"])
    out = out_dir / f"{label}_{pid}_{datetime.now():%Y%m%d-%H%M%S}.json"
    record = {"persona": pid, "persona_name": name, "time": datetime.now().isoformat(timespec="seconds"), **r}
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"紀錄：{out}")


def run_one(path: Path, conn, llm: LLMClient, cfg: dict, index, args, repeatable: list[str]) -> dict:
    persona = Persona.model_validate_json(path.read_text(encoding="utf-8"))
    options = GraphOptions.from_config(cfg, enable_check=False if args.no_check else None,
                                       enable_review=False if args.no_review else None,
                                       enable_rules=False if args.no_rules or index is None else None,
                                       max_rounds=args.max_rounds, confirm=not args.yes)
    print(f"\n================ {persona.id} {persona.name}（{options.variant}）================")
    print(persona.description)
    deps = GraphDeps(conn=conn, llm=llm, cfg=cfg, index=index, options=options, repeatable_subjects=repeatable)
    r = run_graph(deps, persona.profile, persona.constraints, answer_fn=ask)
    print_result(r, db.load_courses(conn, persona.profile.target_semester))
    print()
    if r["error"]:
        print(f"結果：失敗。{r['error']}")
    elif r["ok"]:
        review = (r["review"] or {}).get("issues", [])
        print(f"結果：通過程式檢查（排課 {r['calls']} 次，共 {r['seconds']:.0f} 秒）；審查提醒 {len(review)} 條")
    else:
        print(f"結果：還有 {len(r['final_violation_messages'])} 個問題（排課 {r['calls']} 次，共 {r['seconds']:.0f} 秒）")
        for m in r["final_violation_messages"]:
            print(f"  {m}")

    save_record(r, persona.id, persona.name, args, options.variant)
    return r


def main(argv: list[str] | None = None, llm: LLMClient | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="多 Agent 排課流程（V3）")
    ap.add_argument("--persona", help="測試人物代號（P1–P6、R1）、JSON 路徑，或 all；預設 P2。"
                                      "和 --transcript 一起用時只取它的限制條件")
    ap.add_argument("--transcript", help="成績單 PDF 或圖片（只讀進記憶體）")
    ap.add_argument("--student-id", help="學號（成績單上讀不到時用）")
    ap.add_argument("--dept", default="IEEM", help="系所代碼（用成績單時）")
    ap.add_argument("--degree", default="學士班", help="學制（用成績單時）")
    ap.add_argument("--target", help="要排的學期，例如 11520；預設看 config.yaml")
    ap.add_argument("--save-record", action="store_true", help="用成績單時也存紀錄檔（預設不存）")
    ap.add_argument("--db", help="資料庫路徑；預設用示範資料 data/demo.db")
    ap.add_argument("--index", help="規定索引資料夾；預設 data/rules_index")
    ap.add_argument("--yes", action="store_true", help="不問確認問題，直接用預設（批次評估用）")
    ap.add_argument("--no-check", action="store_true", help="消融：不把檢查結果退回")
    ap.add_argument("--no-review", action="store_true", help="消融：不審查")
    ap.add_argument("--no-rules", action="store_true", help="消融：不做規定分析")
    ap.add_argument("--max-rounds", type=int, help="修正輪數上限（預設看 config.yaml）")
    ap.add_argument("--label", help="紀錄檔名稱前綴")
    args = ap.parse_args(argv)

    cfg = load_config()
    if args.db:
        conn, repeatable = db.connect(args.db), []
    else:
        conn = db.connect(ROOT / "data" / "demo.db")
        demo.seed_demo(conn)
        repeatable = list(demo.REPEATABLE)
    index_dir = Path(args.index) if args.index else resolve_path(cfg, "rules_index")
    index = None
    if not args.no_rules:
        if (index_dir / "chunks.jsonl").exists():
            index = RulesIndex.load(index_dir)
            kind = "關鍵字＋向量" if index.has_vectors else "關鍵字"
            print(f"規定索引：{len(index.chunks)} 段（{kind}）")
        else:
            print(f"沒有規定索引 {index_dir}，略過規定分析（先執行 scripts/build_rule_index.py）")
    llm = llm or LLMClient.from_config(cfg)

    if args.transcript:
        r = run_transcript(conn, llm, cfg, index, args, repeatable)
        return 2 if r["error"] else (0 if r["ok"] else 1)
    paths = find_personas(args.persona or "P2")
    results = [run_one(p, conn, llm, cfg, index, args, repeatable) for p in paths]
    if len(results) > 1:
        print("\n================ 總結 ================")
        for p, r in zip(paths, results):
            state = "失敗" if r["error"] else ("通過" if r["ok"] else f"剩 {len(r['final_violation_messages'])} 個問題")
            print(f"{p.stem}：{state}，排課 {r['calls']} 次，{r['seconds']:.0f} 秒")
    if any(r["error"] for r in results):
        return 2
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
