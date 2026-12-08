"""模型服務參數比較（測試清單 A1–A3、A7）：自動關掉、用不同參數重開 llama-server，各跑一次測試。

    .\\.venv\\Scripts\\python.exe scripts\\tune_server.py speed              # 讀入速度：UBatch、NoVision、CpuMoe、MoeCacheMib
    .\\.venv\\Scripts\\python.exe scripts\\tune_server.py repeat --flags=...  # 同一設定完整 bench 跑 3 次
    .\\.venv\\Scripts\\python.exe scripts\\tune_server.py budget             # 推理預算 1024/2048/4096/-1，各跑一次 V2（R1）
    .\\.venv\\Scripts\\python.exe scripts\\tune_server.py small              # Qwen3.5-9B 小模型：bench、V2、讀圖
    .\\.venv\\Scripts\\python.exe scripts\\tune_server.py restart --flags=... # 只用指定參數重開（最後留給消融實驗用）
    .\\.venv\\Scripts\\python.exe scripts\\tune_server.py all                # 上面全部依序跑完，再用最快的設定跑消融實驗

會關掉正在跑的 llama-server。每個設定的伺服器輸出存到 eval/results/server_logs/，
結果彙整到 eval/results/server_tuning_<時間>.md。
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT.parent / "models"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe") if (ROOT / ".venv").exists() else sys.executable
RESULTS = ROOT / "eval" / "results"
LOGS = RESULTS / "server_logs"
BASE = "http://127.0.0.1:8080"
SMALL = ["-Model", str(MODELS / "Qwen3.5-9B" / "Qwen3.5-9B-Q4_K_M.gguf"),
         "-MmProj", str(MODELS / "Qwen3.5-9B" / "mmproj-F16.gguf"), "-CpuMoe", "0"]

SPEED_CONFIGS = {           # 名稱：(英文代號, 參數)
    "預設（CpuMoe 99）": ("default", ["-UBatch", "0"]),   # start_server.ps1 預設已改成 2048，這裡明確關掉
    "UBatch 512": ("ub512", ["-UBatch", "512"]),
    "UBatch 1024": ("ub1024", ["-UBatch", "1024"]),
    "UBatch 2048": ("ub2048", ["-UBatch", "2048"]),
    "NoVision": ("novision", ["-NoVision"]),
    "CpuMoe 38（2 層專家放 GPU）": ("cpumoe38", ["-CpuMoe", "38"]),
    "CpuMoe 37（3 層專家放 GPU）": ("cpumoe37", ["-CpuMoe", "37"]),
    "MoeCacheMib 512": ("moecache512", ["-MoeCacheMib", "512"]),
    "MoeCacheMib 1024": ("moecache1024", ["-MoeCacheMib", "1024"]),
}


def log(msg: str) -> None:
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "tune_server.log").open("a", encoding="utf-8") as f:    # 自己寫 UTF-8，避免 PowerShell 轉碼變亂碼
        f.write(line + "\n")


def stop_server() -> None:
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    for _ in range(30):
        if not healthy(timeout=1):
            break
        time.sleep(1)
    time.sleep(3)


def healthy(timeout: float = 3) -> bool:
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=timeout) as r:
            return r.status == 200 and b"ok" in r.read()
    except Exception:
        return False


def vram_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def start_server(name: str, flags: list[str], wait: int = 900) -> tuple[bool, str]:
    """背景啟動（不跟著這支程式結束），等到 /health 正常。回傳 (成功?, 說明)。"""
    stop_server()
    LOGS.mkdir(parents=True, exist_ok=True)
    out = LOGS / f"{datetime.now():%m%d-%H%M%S}_{''.join(ch if ch.isalnum() else '_' for ch in name)}.log"
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts" / "start_server.ps1"),
           *flags]
    # NEW_PROCESS_GROUP | NO_WINDOW：有自己的（隱藏）主控台，這支程式結束後伺服器繼續跑。
    # 不能用 DETACHED_PROCESS：PowerShell 沒有主控台時什麼都不做就結束（12/1 第一次全部「啟動失敗（沒有輸出）」）
    flags_win = 0x00000200 | 0x08000000
    with out.open("wb") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, creationflags=flags_win)
    t0 = time.time()
    while time.time() - t0 < wait:
        if healthy():
            return True, f"{time.time() - t0:.0f} 秒啟動完成"
        if proc.poll() is not None:
            tail = out.read_bytes()[-1500:].decode("utf-8", "replace")
            return False, f"啟動失敗（{tail.strip().splitlines()[-1] if tail.strip() else '沒有輸出'}）"
        time.sleep(3)
    return False, f"{wait} 秒內沒有啟動完成"


def run(cmd: list[str], timeout: int = 7200) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=timeout,
                       env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    return p.returncode, p.stdout.decode("utf-8", "replace") + p.stderr.decode("utf-8", "replace")


def newest(pattern: str) -> Path | None:
    files = sorted(RESULTS.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def bench(label: str, tests: str | None) -> dict:
    cmd = [PY, "scripts/bench_llm.py", "--label", label] + (["--tests", tests] if tests else [])
    code, out = run(cmd, timeout=3600)
    path = newest(f"bench_{label}_*.json")
    if path is None:
        return {"ok": False, "error": out[-500:]}
    rep = json.loads(path.read_text(encoding="utf-8"))
    v = rep.get("verdict") or {}
    res = rep.get("results") or {}
    ok_n = sum(1 for r in res.values() if r.get("ok"))
    return {"ok": True, "file": path.name, "prompt_tps": v.get("prompt_tps"), "gen_tps": v.get("gen_tps"),
            "passed": f"{ok_n}/{len(res)}", "long_seconds": (res.get("speed_long") or {}).get("seconds")}


def summary_md(title: str, rows: list[dict], cols: list[tuple[str, str]]) -> str:
    lines = [f"## {title}（{datetime.now():%Y-%m-%d %H:%M}）", "", "| " + " | ".join(c for c, _ in cols) + " |",
             "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "")) if r.get(k) is not None else "-" for _, k in cols) + " |")
    return "\n".join(lines) + "\n"


STARTED = datetime.now()


def write_report(section: str) -> Path:
    path = RESULTS / f"server_tuning_{STARTED:%Y%m%d-%H%M}.md"
    with path.open("a", encoding="utf-8") as f:
        f.write("\n" + section)
    return path


def fmt(x, d=1):
    return None if x is None else f"{x:.{d}f}"


def cmd_speed(args) -> list[dict]:
    rows = []
    for name, (key, flags) in SPEED_CONFIGS.items():
        log(f"{name}：啟動 …")
        ok, how = start_server(key, flags)
        row = {"name": name, "flags": " ".join(flags) or "（無）", "start": how}
        if ok:
            row["vram_idle"] = vram_mib()
            r = bench(f"tune-{key}", "speed_short,speed_long")
            row.update(prompt_tps=fmt(r.get("prompt_tps"), 0), gen_tps=fmt(r.get("gen_tps")),
                       long_s=fmt(r.get("long_seconds"), 0), vram_after=vram_mib(),
                       _p=r.get("prompt_tps"), _g=r.get("gen_tps"), _flags=flags, _key=key)
        log(f"   { {k: v for k, v in row.items() if not k.startswith('_')} }")
        rows.append(row)
    path = write_report(summary_md("讀入速度調校（speed_short＋speed_long）", rows, [
        ("設定", "name"), ("參數", "flags"), ("啟動", "start"), ("讀入 tok/s", "prompt_tps"), ("生成 tok/s", "gen_tps"),
        ("長 prompt 秒數", "long_s"), ("VRAM 閒置（MiB）", "vram_idle"), ("VRAM 測完（MiB）", "vram_after")]))
    log(f"結果寫到 {path}")
    return rows


def cmd_repeat(args) -> None:
    flags = shlex.split(args.flags or "")
    ok, how = start_server("repeat", flags)
    if not ok:
        log(f"重複測試：{how}")
        write_report(f"## 重複測試\n\n{how}\n")
        return
    rows = []
    for i in range(1, args.n + 1):
        log(f"完整 bench 第 {i} 次 …")
        r = bench(f"repeat{i}", None)
        rows.append({"i": i, "prompt_tps": fmt(r.get("prompt_tps"), 0), "gen_tps": fmt(r.get("gen_tps")),
                     "passed": r.get("passed"), "file": r.get("file")})
        log(f"   {rows[-1]}")
    write_report(summary_md(f"重複測試（參數：{args.flags or '預設'}）", rows, [
        ("第幾次", "i"), ("讀入 tok/s", "prompt_tps"), ("生成 tok/s", "gen_tps"), ("通過項目", "passed"), ("檔案", "file")]))


def ablation(label: str, variants: str, personas: str) -> dict:
    out = RESULTS / f"{label}.jsonl"
    if out.exists():
        out.unlink()
    code, text = run([PY, "eval/run_ablation.py", "--variants", variants, "--personas", personas, "--out", str(out)])
    recs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    return {"records": recs, "log": text[-800:]}


def cmd_budget(args) -> None:
    base = shlex.split(args.flags or "")
    rows = []
    for b in args.budgets.split(","):
        log(f"推理預算 {b}：啟動 …")
        ok, how = start_server(f"budget{b}", base + [f"-ReasoningBudget:{b}"])   # 冒號寫法：-1 才不會被當成參數名稱
        if not ok:
            rows.append({"budget": b, "note": how})
            continue
        for pid in args.personas.split(","):
            r = ablation(f"budget_{b}_{pid}", "V2", pid)
            for rec in r["records"]:
                rows.append({"budget": b, "persona": rec["persona"], "ok": "通過" if rec["ok"] else "未通過",
                             "first": rec["first_violations"], "final": rec["final_violations"], "calls": rec["calls"],
                             "seconds": fmt(rec["wall_seconds"], 0), "gen": rec["gen_tokens"]})
                log(f"   {rows[-1]}")
    write_report(summary_md("推理預算比較（V2）", rows, [
        ("推理預算", "budget"), ("人物", "persona"), ("結果", "ok"), ("第一次違規", "first"), ("最終違規", "final"),
        ("排課次數", "calls"), ("秒數", "seconds"), ("生成 tokens", "gen")]))


def cmd_small(args) -> None:
    ok, how = start_server("Qwen3.5-9B", SMALL + shlex.split(args.flags or ""))
    if not ok:
        write_report(f"## 小模型 Qwen3.5-9B\n\n啟動失敗：{how}\n")
        return
    rows = []
    r = bench("small-9B", None)
    rows.append({"item": "bench（全部 7 項）", "value": f"讀入 {fmt(r.get('prompt_tps'), 0)} tok/s、生成 "
                                                        f"{fmt(r.get('gen_tps'))} tok/s、通過 {r.get('passed')}",
                 "vram": vram_mib()})
    for pid in args.personas.split(","):
        a = ablation(f"small_V2_{pid}", "V2", pid)
        for rec in a["records"]:
            rows.append({"item": f"V2 {pid}", "value": f"{'通過' if rec['ok'] else '未通過'}；第一次違規 {rec['first_violations']}、"
                                                         f"最終 {rec['final_violations']}、排課 {rec['calls']} 次、"
                                                         f"{rec['wall_seconds']:.0f} 秒", "vram": vram_mib()})
    code, text = run([PY, "eval/transcript_tests.py", "--label", "small-9B"])
    for line in text.splitlines():                 # 每張樣本一行表格：檔案、讀法、時間、學號、學期、課程、科號…
        if line.startswith("| ") and any(ext in line for ext in (".png", ".jpg", ".pdf")):
            rows.append({"item": "成績單讀圖", "value": line.strip("| ").replace(" | ", "；")})
    if code != 0:
        rows.append({"item": "成績單讀圖", "value": "執行失敗：" + text.strip()[-300:]})
    write_report(summary_md("小模型 Qwen3.5-9B（備援）", rows, [("項目", "item"), ("結果", "value"), ("VRAM", "vram")]))
    for row in rows:
        log(f"   {row}")


VRAM_LIMIT = 7800


def pick_best(rows: list[dict]) -> tuple[str, list[str]]:
    """讀入最快、VRAM 不超過 7.8 GB、生成速度沒有比預設慢 5% 以上的設定。NoVision 不選（讀成績單要用到視覺）。"""
    base = next((r for r in rows if r.get("_key") == "default" and r.get("_g")), None)
    ok = [r for r in rows if r.get("_p") and r.get("_key") != "novision"
          and (r.get("vram_after") or 0) <= VRAM_LIMIT and (base is None or r["_g"] >= 0.95 * base["_g"])]
    if not ok:
        return "預設（CpuMoe 99）", ["-UBatch", "0"]
    best = max(ok, key=lambda r: r["_p"])
    if base and best is not base and best["_p"] < 1.05 * base["_p"]:
        return base["name"], list(base["_flags"])     # 快不到 5% 就維持預設
    return best["name"], list(best["_flags"])


def run_ablation_full(out: Path, variants: str, personas: str, reps: int) -> None:
    """長時間的消融實驗：輸出直接寫到 log 檔（不用 capture，跑幾個小時也不會佔記憶體）。"""
    log_path = out.with_suffix(".log")
    log(f"消融實驗 {variants} × {personas} × {reps} 次 → {out.name}（進度看 {log_path.name}）")
    with log_path.open("ab") as fh:
        code = subprocess.call([PY, "eval/run_ablation.py", "--variants", variants, "--personas", personas,
                                "--reps", str(reps), "--out", str(out), "--resume"], cwd=ROOT, stdout=fh,
                               stderr=subprocess.STDOUT, env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    log(f"消融實驗結束（exit {code}），彙整 …")
    code, text = run([PY, "eval/run_ablation.py", "--summarize", str(out)], timeout=600)
    log(f"彙整完成：{out.with_suffix('.md').name}" if code == 0 else f"彙整失敗：{text[-300:]}")


def cmd_all(args) -> None:
    log("===== 全部依序執行：速度 → 重複 → 推理預算 → 小模型 → 消融實驗 =====")
    rows = cmd_speed(args)
    name, flags = pick_best(rows)
    args.flags = " ".join(flags)
    write_report(f"\n**選用設定：{name}**（參數：{args.flags or '無'}；選法：讀入最快、VRAM ≤ {VRAM_LIMIT} MiB、"
                 "生成速度不低於預設 95%、快不到 5% 就維持預設、不選 NoVision）\n")
    log(f"選用設定：{name}（{args.flags or '無參數'}）")
    for step in (cmd_repeat, cmd_budget, cmd_small):
        try:
            step(args)
        except Exception as e:                     # 一步失敗不影響後面
            log(f"{step.__name__} 失敗：{type(e).__name__}: {e}")
    ok, how = start_server("ablation", flags)
    log(f"用選用設定重開模型服務：{how}")
    if not ok:
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run_ablation_full(RESULTS / f"ablation_{stamp}.jsonl", "V1,V2,V3", args.ablation_personas, args.ablation_reps)
    run_ablation_full(RESULTS / f"ablation_{stamp}_repair.jsonl", "V2N,V2T", args.ablation_personas, 1)
    log("===== 全部完成 =====")


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="模型服務參數比較")
    ap.add_argument("what", choices=["speed", "repeat", "budget", "small", "restart", "all"])
    # restart：不測，只用 --flags 重開
    ap.add_argument("--flags", default="", help="start_server.ps1 的參數，例如 \"-UBatch 2048\"")
    ap.add_argument("--final-flags", help="測完重開 35B 時用的參數（預設同 --flags；small 預設不加參數）")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--personas", default="R1", help="推理預算、小模型用哪些測試人物跑 V2")
    ap.add_argument("--budgets", default="0,1024,2048,4096,-1", help="推理預算（0 = 等於不推理，-1 = 不限制）")
    ap.add_argument("--ablation-personas", default="P")
    ap.add_argument("--ablation-reps", type=int, default=3)
    args = ap.parse_args(argv)
    if args.what == "speed":
        cmd_speed(args)
    elif args.what == "repeat":
        cmd_repeat(args)
    elif args.what == "budget":
        cmd_budget(args)
    elif args.what == "small":
        cmd_small(args)
    elif args.what == "all":
        cmd_all(args)
        return 0                                   # 已經用選用設定重開，消融實驗也跑完了
    final = args.final_flags if args.final_flags is not None else (args.flags if args.what != "small" else "")
    ok, how = start_server("final", shlex.split(final or ""))
    log(f"最後用參數「{final or '預設'}」重開模型服務：{how}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
