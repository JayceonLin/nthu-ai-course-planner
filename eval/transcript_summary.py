"""用自己的成績單測讀圖：只印統計數字（幾學期、幾門課、科號對不對得上資料庫、實得學分核對），不印、不存內容。

    .\\.venv\\Scripts\\python.exe eval\\transcript_summary.py <成績單.pdf 或圖片> [--expect-courses 37 --expect-terms 10]

成績單內容只在記憶體裡；這支程式不寫任何檔案。印出的只有數量與對錯，
可以貼到測試紀錄（學號、課名、成績都不會出現）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner import db  # noqa: E402
from planner.config import load_config, resolve_path  # noqa: E402
from planner.llm import LLMClient  # noqa: E402
from planner.tools.transcript import known_subjects, parse_transcript, resolve_subject, to_taken  # noqa: E402


def summarize(parsed, known: dict[str, str]) -> dict:
    _, warnings = to_taken(parsed, known)
    courses = [c for t in parsed.terms for c in t.courses]
    checked = [t for t in parsed.terms if t.earned_credits is not None and not t.leave]
    earned_bad = sum(1 for w in warnings if "實得學分" in w)
    return {
        "method": parsed.method, "calls": len(parsed.calls),
        "header": sum(bool(x) for x in (parsed.student_id, parsed.dept, parsed.degree, parsed.entry)),
        "terms": len(parsed.terms), "leave": sum(t.leave for t in parsed.terms),
        "transfer_terms": sum(1 for t in parsed.terms if t.transfer_credits), "courses": len(courses),
        "resolved": sum(1 for c in courses if resolve_subject(c.code, c.title, known)[0]),
        "earned_checked": len(checked), "earned_ok": len(checked) - earned_bad,
        "warnings": len(warnings) + len(parsed.warnings),
    }


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="成績單讀圖統計（不印內容）")
    ap.add_argument("file")
    ap.add_argument("--expect-courses", type=int)
    ap.add_argument("--expect-terms", type=int)
    ap.add_argument("--full-height", action="store_true", help="搭配 --per-part：用全高切法（圖片的切法）")
    ap.add_argument("--per-part", action="store_true",
                    help="PDF 每頁每一塊（表頭／左欄／右欄）分開讀，印每塊讀到的學期代碼與課數（找漏讀用）")
    args = ap.parse_args(argv)
    cfg = load_config()
    known = known_subjects(db.connect(resolve_path(cfg, "db")))
    data = Path(args.file).read_bytes()
    if args.per_part:
        from planner.tools.transcript import read_column, render_pdf, semester_code, split_columns
        llm = LLMClient.from_config(cfg)
        for n, img in enumerate(render_pdf(data), start=1):
            for k, part in enumerate(split_columns(img, full_height=args.full_height)[1:], start=1):
                page, info = read_column(llm, part)
                desc = "、".join(f"{semester_code(t.term) or '接續'}{'（休學）' if t.leave else ''}:{len(t.courses)}"
                                 for t in page.terms)
                print(f"第 {n} 頁{'左' if k == 1 else '右'}欄（{part.size[0]}×{part.size[1]}）：{desc or '沒有學期'}；"
                      f"{info.seconds:.0f} 秒、輸出 {info.gen_tokens} tokens", flush=True)
        return 0
    t0 = time.perf_counter()
    parsed = parse_transcript(data, Path(args.file).name, LLMClient.from_config(cfg), known)
    s = summarize(parsed, known)
    print(f"讀法 {s['method']}（{s['calls']} 次模型呼叫，{time.perf_counter() - t0:.0f} 秒）")
    print(f"表頭 {s['header']}/4 欄有讀到；學期 {s['terms']}（休學 {s['leave']}、有抵免 {s['transfer_terms']}）；"
          f"課程 {s['courses']} 門，科號對上資料庫 {s['resolved']} 門")
    print(f"實得學分核對：{s['earned_ok']}/{s['earned_checked']} 個學期一致；警告 {s['warnings']} 則")
    for i, c in enumerate(parsed.calls, start=1):         # 只印數字，不印內容
        print(f"  呼叫 {i}：{c.seconds:.0f} 秒、讀入 {c.prompt_tokens} tokens、輸出 {c.gen_tokens} tokens、"
              f"嘗試 {c.attempts} 次、結束原因 {c.finish_reason}")
    for w in parsed.warnings:
        if "讀取失敗" in w:
            print("  " + w.split("：")[0])                 # 「第 n 頁第 k 部分讀取失敗」，後面的錯誤訊息可能含內容，不印
    if args.expect_courses is not None:
        print(f"課程數 {'✓' if s['courses'] == args.expect_courses else '✗'}（應為 {args.expect_courses}）")
    if args.expect_terms is not None:
        print(f"學期數 {'✓' if s['terms'] == args.expect_terms else '✗'}（應為 {args.expect_terms}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
