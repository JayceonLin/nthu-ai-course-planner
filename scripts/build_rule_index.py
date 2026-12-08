"""建修課規定檢索索引：教務章則彙輯 PDF → 一條一段 → data/rules_index/。

    .\\.venv\\Scripts\\python.exe scripts\\build_rule_index.py              # 有裝 sentence-transformers 就一起建向量
    .\\.venv\\Scripts\\python.exe scripts\\build_rule_index.py --no-vectors # 只建關鍵字索引（幾秒鐘）

向量模型 bge-m3 第一次會從 Hugging Face 下載約 2.3 GB（存到 HF_HOME，預設在 C 槽使用者資料夾，
C 槽空間不夠時先設定 $env:HF_HOME = "E:\\生成式AI期末\\models\\hf"）。在 CPU 上建索引約需數分鐘。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner.tools.rules_rag import RulesIndex, default_index_dir, extract_chunks  # noqa: E402


def pdf_text(pdf: Path) -> str:
    """優先用 pdfplumber（requirements 裡有），沒有就試 pdftotext 指令。"""
    try:
        import pdfplumber

        with pdfplumber.open(pdf) as doc:
            return "\f".join((page.extract_text(layout=True) or "") for page in doc.pages)
    except ImportError:
        return subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True,
                              encoding="utf-8", check=True).stdout


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="建修課規定檢索索引")
    ap.add_argument("--pdf", default=str(ROOT / "data" / "raw" / "rules" / "教務章則彙輯_114.pdf"))
    ap.add_argument("--source", default="114 學年度教務章則彙輯")
    ap.add_argument("--text", help="已經抽好的文字檔（pdftotext -layout 的輸出），有給就不讀 PDF")
    ap.add_argument("--out", default=str(default_index_dir()))
    ap.add_argument("--no-vectors", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    text = Path(args.text).read_text(encoding="utf-8") if args.text else pdf_text(Path(args.pdf))
    chunks = extract_chunks(text, source=args.source)
    docs = sorted({c.doc for c in chunks})
    print(f"切出 {len(chunks)} 段，來自 {len(docs)} 個辦法：{'、'.join(d.replace('國立清華大學', '') for d in docs)}")
    index = RulesIndex.build(chunks, use_vectors=not args.no_vectors)
    index.save(args.out)
    kind = "關鍵字＋向量（bge-m3）" if index.has_vectors else "只有關鍵字（沒有安裝 sentence-transformers 或指定 --no-vectors）"
    print(f"已存到 {args.out}：{kind}，花了 {time.time() - t0:.0f} 秒")
    for q in ("第四學年每學期最少修幾學分", "成績及格標準"):
        hit = index.search(q, 1)
        if hit:
            print(f"試查「{q}」→ {hit[0].chunk.citation}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
