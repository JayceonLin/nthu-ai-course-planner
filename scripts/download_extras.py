"""下載比較實驗用的額外模型（只需要跑一次）：

- BAAI/bge-m3：規定檢索的向量模型（約 2.3 GB，存到 HF_HOME，預設 E:\\生成式AI期末\\models\\hf）
- unsloth/Qwen3.5-9B-GGUF 的 Q4_K_M 與 mmproj：備援小模型（約 6 GB，存到 E:\\生成式AI期末\\models\\Qwen3.5-9B）

    .\\.venv\\Scripts\\python.exe -m pip install sentence-transformers huggingface_hub
    .\\.venv\\Scripts\\python.exe scripts\\download_extras.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT.parent / "models"
os.environ.setdefault("HF_HOME", str(MODELS / "hf"))

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402


def main() -> int:
    t0 = time.time()
    which = sys.argv[1:] or ["bge", "small"]
    if "bge" in which:
        print("下載 BAAI/bge-m3 …", flush=True)
        path = snapshot_download("BAAI/bge-m3", allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors",
                                                               "pytorch_model.bin", "1_Pooling/*",
                                                               "sentencepiece.bpe.model"])
        print(f"  完成：{path}（{time.time() - t0:.0f} 秒）", flush=True)
    if "small" in which:
        out = MODELS / "Qwen3.5-9B"
        out.mkdir(parents=True, exist_ok=True)
        for name in ("Qwen3.5-9B-Q4_K_M.gguf", "mmproj-F16.gguf"):
            print(f"下載 unsloth/Qwen3.5-9B-GGUF/{name} …", flush=True)
            path = hf_hub_download("unsloth/Qwen3.5-9B-GGUF", name, local_dir=out)
            print(f"  完成：{path}（{time.time() - t0:.0f} 秒）", flush=True)
    print("全部完成", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
