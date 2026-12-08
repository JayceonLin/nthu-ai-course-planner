"""成績單讀圖正確率（測試清單 A8、B6）：用虛構的成績表圖片（有正確答案）測模型讀圖。模型服務要開著。

    .\\.venv\\Scripts\\python.exe eval\\transcript_tests.py                       # eval/transcript_samples 底下全部
    .\\.venv\\Scripts\\python.exe eval\\transcript_tests.py --file 成績單.pdf --truth 答案.json

樣本（虛構資料，不含任何真實成績）：
  1_clean_page.png        乾淨的整頁（像系統截圖）→ 切表頭／左欄／右欄
  2_phone_photo.jpg       手機翻拍：旋轉 2.5 度、透視、陰影、模糊、JPEG 壓縮
  3_partial_screenshot.png 橫的局部截圖（只有右欄一段）→ 整張讀
比對：每門課的科號、課名、學分、成績（含 # $ @ 符號），學期、休學、實得學分、學號。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner import db  # noqa: E402
from planner.config import load_config, resolve_path  # noqa: E402
from planner.llm import LLMClient  # noqa: E402
from planner.tools.transcript import (known_subjects, parse_transcript, semester_code,  # noqa: E402
                                      split_code)

SAMPLES = ROOT / "eval" / "transcript_samples"


def norm_title(t: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", t or ""))


def norm_code(c: str) -> str:
    parts = split_code(c or "")
    return "".join(parts) if parts else re.sub(r"\W", "", c or "").upper()


def compare(parsed, truth: dict, only_terms: list[str] | None = None) -> dict:
    want_terms = [t for t in truth["terms"] if not only_terms or semester_code(t["term"]) in only_terms]
    got = {semester_code(t.term): t for t in parsed.terms}
    fields = {"code": 0, "title": 0, "credits": 0, "grade": 0}
    total = found = extra = 0
    rows = []
    earned_ok = leave_ok = 0
    for wt in want_terms:
        sem = semester_code(wt["term"])
        gt = got.get(sem)
        if gt is None:
            rows.append(f"✗ 沒讀到學期 {wt['term']}")
            total += len(wt["courses"])
            continue
        leave_ok += gt.leave == wt["leave"]
        if wt["earned"] is None or gt.earned_credits == wt["earned"] or (wt["leave"] and not gt.earned_credits):
            earned_ok += 1
        else:
            rows.append(f"✗ {wt['term']} 實得學分：讀到 {gt.earned_credits}，應為 {wt['earned']}")
        pool = list(gt.courses)
        for wc in wt["courses"]:
            total += 1
            match = next((c for c in pool if norm_code(c.code) == norm_code(wc["code"])), None) or \
                next((c for c in pool if norm_title(c.title) == norm_title(wc["title"])), None)
            if match is None:
                rows.append(f"✗ {wt['term']} 漏讀 {wc['code']} {wc['title']}")
                continue
            pool.remove(match)
            found += 1
            checks = {"code": norm_code(match.code) == norm_code(wc["code"]),
                      "title": norm_title(match.title) == norm_title(wc["title"]),
                      "credits": float(match.credits) == float(wc["credits"]),
                      "grade": match.grade.replace(" ", "") == wc["grade"]}
            for k, v in checks.items():
                fields[k] += v
            if not all(checks.values()):
                rows.append(f"✗ {wt['term']} {wc['code']} {wc['title']}：讀成 {match.code}｜{match.title}｜"
                            f"{match.credits:g}｜{match.grade}")
        extra += len(pool)
        rows += [f"✗ {wt['term']} 多讀一門：{c.code} {c.title}" for c in pool]
    return {"courses": total, "found": found, "extra": extra, "fields": fields,
            "terms": len(want_terms), "terms_found": sum(1 for t in want_terms if semester_code(t["term"]) in got),
            "earned_ok": earned_ok, "leave_ok": leave_ok, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="成績單讀圖正確率")
    ap.add_argument("--file", help="單一檔案（PDF 或圖片）")
    ap.add_argument("--truth", help="正確答案 JSON（預設 eval/transcript_samples/truth.json）")
    ap.add_argument("--label", default="", help="報告檔名後綴，例如模型名稱")
    args = ap.parse_args(argv)
    cfg = load_config()
    llm = LLMClient.from_config(cfg)
    known = known_subjects(db.connect(resolve_path(cfg, "db")))
    truth = json.loads(Path(args.truth or SAMPLES / "truth.json").read_text(encoding="utf-8"))
    files = [Path(args.file)] if args.file else sorted(p for p in SAMPLES.iterdir()
                                                       if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf"))
    lines = [f"# 成績單讀圖正確率（{datetime.now():%Y-%m-%d %H:%M}{' ' + args.label if args.label else ''}）", "",
             "| 檔案 | 讀法 | 時間 | 學號 | 學期 | 課程讀到 | 科號 | 課名 | 學分 | 成績 | 多讀 | 實得學分 | 休學 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    details = []
    for f in files:
        t0 = time.perf_counter()
        parsed = parse_transcript(f.read_bytes(), f.name, llm, known)
        secs = time.perf_counter() - t0
        partial = "partial" in f.name
        only = None
        if partial:                                    # 局部截圖：只比對圖上有的學期
            only = [semester_code(t.term) for t in parsed.terms if semester_code(t.term)]
        r = compare(parsed, truth, only)
        n, fd = r["courses"], r["fields"]
        sid = "—" if partial else ("✓" if parsed.student_id == truth["student_id"] else f"✗ {parsed.student_id}")
        how = f"{parsed.method}（{len(parsed.calls)} 次）"
        lines.append(f"| {f.name} | {how} | {secs:.0f} 秒 | {sid} | {r['terms_found']}/{r['terms']} | "
                     f"{r['found']}/{n} | {fd['code']}/{n} | {fd['title']}/{n} | {fd['credits']}/{n} | {fd['grade']}/{n} | "
                     f"{r['extra']} | {r['earned_ok']}/{r['terms']} | {r['leave_ok']}/{r['terms']} |")
        details += ["", f"## {f.name}", ""] + [f"- {x}" for x in (r["rows"] + parsed.warnings or ["全部正確"])]
        print(lines[-1], flush=True)
    out = ROOT / "eval" / "results" / f"transcript_tests_{datetime.now():%Y%m%d-%H%M}{'_' + args.label if args.label else ''}.md"
    out.write_text("\n".join(lines + details) + "\n", encoding="utf-8")
    print(f"報告：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
