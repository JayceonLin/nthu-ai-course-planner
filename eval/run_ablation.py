"""消融實驗：測試人物 × 版本 × 重複次數，同一份程式只切換設定。

版本：
    V1   純 LLM：排一次，不退回、不審查、不做規定分析（仍然跑程式檢查，只用來統計違規）
    V2   ＋程式檢查：違規就退回修正
    V3   ＋規定分析＋審查（完整系統）
    V3R  V3 拿掉規定分析（看規定分析的貢獻）
    V3P  V3 換審查模型：需要在 config.yaml 的 agents.reviewer 加 base_url（另一個 llama-server）
    V2N  V2 拿掉「替代課提示」（checker.suggest_replacements: false，看修正提示的貢獻）
    V2T  V2 修正時不思考（scheduler.repair_thinking: false）
    V3T  V3 修正時不思考（含審查退回後的修改）
    V2A  V2 第一次修正不思考、之後才思考（repair_thinking: after_first）
    V3A  V3 同上

    .\\.venv\\Scripts\\python.exe eval\\run_ablation.py --variants V1,V2,V3 --personas P --reps 3
    .\\.venv\\Scripts\\python.exe eval\\run_ablation.py --summarize eval\\results\\ablation_20261201-0300.jsonl

P1–P6 用示範資料（data/demo.db），R 開頭的用真實資料（data/courses.db）。
每跑完一次就寫一行 JSONL，中途中斷也不會遺失；--resume 會跳過已經跑過的組合。
另外輸出 *_reasons.csv，給人工逐條核對選課理由、替方案打分數（1–5）。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner import db, demo  # noqa: E402
from planner.config import load_config, resolve_path  # noqa: E402
from planner.graph import GraphDeps, GraphOptions, run_graph  # noqa: E402
from planner.llm import LLMClient  # noqa: E402
from planner.agents.reviewer import suspicious_reasons, suspicious_tradeoffs  # noqa: E402
from planner.models import Candidate, Persona, PlanSet  # noqa: E402
from planner.tools.rules_rag import RulesIndex  # noqa: E402

VARIANTS = {
    "V1": dict(enable_check=False, enable_review=False, enable_rules=False),
    "V2": dict(enable_check=True, enable_review=False, enable_rules=False),
    "V3": dict(enable_check=True, enable_review=True, enable_rules=True),
    "V3R": dict(enable_check=True, enable_review=True, enable_rules=False),
    "V3P": dict(enable_check=True, enable_review=True, enable_rules=True),
    "V2N": dict(enable_check=True, enable_review=False, enable_rules=False),
    "V2T": dict(enable_check=True, enable_review=False, enable_rules=False),
    "V3T": dict(enable_check=True, enable_review=True, enable_rules=True),
    "V2A": dict(enable_check=True, enable_review=False, enable_rules=False),
    "V3A": dict(enable_check=True, enable_review=True, enable_rules=True),
}
CFG_OVERRIDES = {                      # 版本：{(區段…, 設定): 值}，只改這次執行用的設定副本
    "V2N": {("checker", "suggest_replacements"): False},
    "V2T": {("agents", "scheduler", "repair_thinking"): False},
    "V3T": {("agents", "scheduler", "repair_thinking"): False},
    "V2A": {("agents", "scheduler", "repair_thinking"): "after_first"},
    "V3A": {("agents", "scheduler", "repair_thinking"): "after_first"},
}
PERSONA_DIR = ROOT / "eval" / "personas"


def pick_personas(arg: str) -> list[Path]:
    paths = sorted(PERSONA_DIR.glob("*.json"))
    wanted = [x.strip().upper() for x in arg.split(",") if x.strip()]
    out = []
    for p in paths:
        pid = p.stem.split("_")[0].upper()
        if any(pid == w or (len(w) == 1 and pid.startswith(w)) for w in wanted) or arg.lower() == "all":
            out.append(p)
    if not out:
        raise SystemExit(f"找不到測試人物 {arg}")
    return out


def reason_flags(plans: dict | None, candidates: list[dict] | None) -> int | None:
    """最終方案裡，程式抓得到的理由／取捨說明錯誤數（時段、類別、上課日寫錯；和審查用的程式提示相同）。"""
    if not plans or not candidates:
        return None
    try:
        ps = PlanSet.model_validate(plans)
    except ValueError:
        return None
    info = {c["course_id"]: Candidate.model_validate(c) for c in candidates}
    return len(suspicious_reasons(ps, info)) + len(suspicious_tradeoffs(ps, info))


def summarize_run(r: dict) -> dict:
    """一次執行的指標（JSONL 一行）。不存對話內容與候選課，檔案才不會太大。"""
    trace = r.get("trace") or []
    checks = [t for t in trace if t.get("node") == "check"]
    calls = [t for t in trace if t.get("seconds") is not None and t.get("node") in ("rules", "schedule", "review")]
    review = (r.get("review") or {}).get("issues", [])
    plans = (r.get("plans") or {}).get("plans", [])
    return {
        "ok": r.get("ok"), "error": r.get("error"), "calls": r.get("calls"), "seconds": r.get("seconds"),
        "first_violations": sum((checks[0].get("violations") or {}).values()) if checks else None,
        "first_violation_codes": checks[0].get("violations") if checks else None,
        "final_violations": sum((r.get("final_violations") or {}).values()),
        "final_violation_codes": r.get("final_violations"),
        "review_issues": len(review), "review_high": sum(i["severity"] == "high" for i in review),
        "review_kinds": {k: sum(i["kind"] == k for i in review) for k in ("preference", "workload", "rule", "reason")},
        "rule_notes": len(r.get("rule_notes") or []), "fell_back": r.get("fell_back"),
        "gen_tokens": sum(t.get("gen_tokens") or 0 for t in calls),
        "node_seconds": {n: round(sum(t["seconds"] for t in calls if t["node"] == n), 1)
                         for n in ("rules", "schedule", "review")},
        "reason_flags": reason_flags(r.get("plans"), r.get("candidates")),
        "thinking_pattern": "".join("T" if t.get("thinking") else "-" for t in trace
                                    if t.get("node") == "schedule" and "thinking" in t) or None,
        "plans": plans,
    }


def run(args) -> Path:
    cfg = load_config()
    llm = LLMClient.from_config(cfg)
    folder = resolve_path(cfg, "rules_index")
    index = RulesIndex.load(folder) if (folder / "chunks.jsonl").exists() else None
    conns = {}

    def conn_for(pid: str):
        kind = "real" if pid.upper().startswith("R") else "demo"
        if kind not in conns:
            if kind == "demo":
                conns[kind] = db.connect(":memory:")
                demo.seed_demo(conns[kind])
            else:
                conns[kind] = db.connect(resolve_path(cfg, "db"))
        return conns[kind], (list(demo.REPEATABLE) if kind == "demo" else [])

    out = Path(args.out) if args.out else ROOT / "eval" / "results" / f"ablation_{datetime.now():%Y%m%d-%H%M}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done.add((rec["persona"], rec["variant"], rec["rep"]))
    variants = [v.strip().upper() for v in args.variants.split(",")]
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"不認得的版本 {v}，可用：{', '.join(VARIANTS)}")
        if v == "V3P" and not (cfg["agents"]["reviewer"].get("base_url")):
            raise SystemExit("V3P 需要在 config.yaml 的 agents.reviewer 設定 base_url（另一個模型服務）")
    paths = pick_personas(args.personas)
    total = len(paths) * len(variants) * args.reps
    n = 0
    t_all = time.perf_counter()
    for rep in range(1, args.reps + 1):
        for path in paths:
            persona = Persona.model_validate_json(path.read_text(encoding="utf-8"))
            conn, repeatable = conn_for(persona.id)
            for v in variants:
                n += 1
                if (persona.id, v, rep) in done:
                    continue
                cfg_v = json.loads(json.dumps(cfg))
                if v != "V3P":
                    cfg_v["agents"]["reviewer"].pop("base_url", None)
                for keys, value in CFG_OVERRIDES.get(v, {}).items():
                    node = cfg_v
                    for k in keys[:-1]:
                        node = node.setdefault(k, {})
                    node[keys[-1]] = value
                options = GraphOptions.from_config(cfg_v, confirm=False, max_rounds=args.max_rounds, **VARIANTS[v])
                deps = GraphDeps(conn=conn, llm=llm, cfg=cfg_v, index=index, options=options,
                                 log=(print if args.verbose else (lambda s: None)), repeatable_subjects=repeatable)
                print(f"[{n}/{total}] {persona.id} {v} 第 {rep} 次 …", flush=True)
                t0 = time.perf_counter()
                try:
                    r = run_graph(deps, persona.profile, persona.constraints)
                except Exception as e:                     # 一次失敗不影響其他組合
                    r = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": []}
                rec = {"persona": persona.id, "variant": v, "rep": rep,
                       "time": datetime.now().isoformat(timespec="seconds"),
                       "wall_seconds": round(time.perf_counter() - t0, 1), **summarize_run(r)}
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                state = "失敗" if rec["error"] else ("通過" if rec["ok"] else f"剩 {rec['final_violations']} 個違規")
                print(f"    {state}；排課 {rec['calls']} 次、{rec['wall_seconds']:.0f} 秒", flush=True)
    print(f"全部跑完，共 {time.perf_counter() - t_all:.0f} 秒 → {out}")
    return out


def _mean(xs) -> str:
    xs = [x for x in xs if x is not None]
    return f"{statistics.mean(xs):.2f}" if xs else "-"


def summarize(path: Path) -> str:
    """JSONL → 各版本的彙整表（Markdown）＋人工核對用的 CSV。"""
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_v: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_v[r["variant"]].append(r)
    head = ("| 版本 | 次數 | 通過率 | 第一次違規數 | 最終違規數 | 排課次數 | 審查建議 | 審查 high | 改回上一版 | 時間（秒） "
            "| 理由錯誤（程式抓） |\n|---|---|---|---|---|---|---|---|---|---|---|")
    rows = [head]
    for v in sorted(by_v, key=lambda x: list(VARIANTS).index(x) if x in VARIANTS else 99):
        rs = by_v[v]
        passed = sum(1 for r in rs if r["ok"])
        rows.append(f"| {v} | {len(rs)} | {passed / len(rs):.0%} | {_mean(r['first_violations'] for r in rs)} | "
                    f"{_mean(r['final_violations'] for r in rs)} | {_mean(r['calls'] for r in rs)} | "
                    f"{_mean(r.get('review_issues') for r in rs)} | {_mean(r.get('review_high') for r in rs)} | "
                    f"{sum(1 for r in rs if r.get('fell_back'))} | {_mean(r.get('wall_seconds') for r in rs)} | "
                    f"{_mean(r.get('reason_flags') for r in rs)} |")
    codes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in recs:
        for k, n in (r.get("final_violation_codes") or {}).items():
            codes[r["variant"]][k] += n
    if codes:
        rows += ["", "最終違規（全部次數加總）：", ""]
        rows += [f"- {v}：" + "、".join(f"{k}×{n}" for k, n in sorted(c.items())) for v, c in codes.items()]
    per_p = ["", "| 人物 | " + " | ".join(by_v) + " |", "|---|" + "---|" * len(by_v)]
    for pid in sorted({r["persona"] for r in recs}):
        cells = []
        for v in by_v:
            rs = [r for r in by_v[v] if r["persona"] == pid]
            cells.append(f"{sum(r['ok'] for r in rs)}/{len(rs)}" if rs else "-")
        per_p.append(f"| {pid} | " + " | ".join(cells) + " |")
    table = "\n".join(rows + ["", "各人物通過次數："] + per_p)

    review_csv = path.with_name(path.stem + "_reasons.csv")
    with review_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["人物", "版本", "第幾次", "方案", "科號", "選課理由", "理由正確（1/0）", "方案分數（1–5）", "備註"])
        for r in recs:
            for p in r.get("plans") or []:
                reasons = {x["course_id"]: x["reason"] for x in p.get("reasons", [])}
                for cid in p["course_ids"]:
                    w.writerow([r["persona"], r["variant"], r["rep"], p["plan_id"], cid, reasons.get(cid, ""), "", "", ""])
    md = path.with_suffix(".md")
    md.write_text(f"# 消融實驗結果\n\n來源：`{path.name}`，共 {len(recs)} 次\n\n{table}\n", encoding="utf-8")
    return table + f"\n\n已寫出 {md.name} 與 {review_csv.name}"


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="消融實驗")
    ap.add_argument("--variants", default="V1,V2,V3", help=f"逗號分隔，可用：{', '.join(VARIANTS)}")
    ap.add_argument("--personas", default="P", help="P（P1–P6）、R、all，或逗號分隔的代號，例如 P2,R1")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-rounds", type=int)
    ap.add_argument("--out", help="結果 JSONL 路徑")
    ap.add_argument("--resume", action="store_true", help="接著跑，跳過 --out 裡已經有的組合")
    ap.add_argument("--summarize", help="只彙整這個 JSONL，不跑實驗")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.summarize:
        print(summarize(Path(args.summarize)))
        return 0
    out = run(args)
    print(summarize(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
