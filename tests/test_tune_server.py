import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("tune_server", ROOT / "scripts" / "tune_server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "RESULTS", tmp_path)
    monkeypatch.setattr(mod, "LOGS", tmp_path / "logs")
    return mod


def test_pick_best(tmp_path, monkeypatch):
    mod = load(tmp_path, monkeypatch)
    row = lambda key, p, g, v=6500, flags=(): {"name": key, "_key": key, "_p": p, "_g": g, "vram_after": v,  # noqa: E731
                                                 "_flags": list(flags)}
    rows = [row("default", 70, 30), row("ub1024", 90, 30, flags=["-UBatch", "1024"]),
            row("ub2048", 120, 30, v=7900, flags=["-UBatch", "2048"]), row("novision", 200, 31),
            row("cpumoe38", 95, 25, flags=["-CpuMoe", "38"]), {"name": "moecache512", "_key": "moecache512"}]
    assert mod.pick_best(rows) == ("ub1024", ["-UBatch", "1024"])       # 2048 超過 VRAM、38 生成變慢、NoVision 不選
    assert mod.pick_best([row("default", 70, 30, flags=["-UBatch", "0"]),
                          row("ub512", 72, 30, flags=["-UBatch", "512"])]) == ("default", ["-UBatch", "0"])
    assert mod.pick_best([]) == ("預設（CpuMoe 99）", ["-UBatch", "0"])


def test_all_runs_every_step(tmp_path, monkeypatch):
    mod = load(tmp_path, monkeypatch)
    started, calls = [], []
    monkeypatch.setattr(mod, "start_server", lambda name, flags, wait=900: (started.append((name, list(flags))) or (True, "ok")))
    monkeypatch.setattr(mod, "vram_mib", lambda: 6400)
    speeds = {"default": 70, "ub1024": 95}
    monkeypatch.setattr(mod, "bench", lambda label, tests: {"ok": True, "prompt_tps": speeds.get(label[5:], 60),
                                                            "gen_tps": 30, "passed": "7/7", "long_seconds": 40})

    def fake_run(cmd, timeout=7200):
        calls.append(cmd[1:])
        if "--out" in cmd:
            out = Path(cmd[cmd.index("--out") + 1])
            out.write_text(json.dumps({"persona": "R1", "ok": True, "first_violations": 1, "final_violations": 0,
                                       "calls": 2, "wall_seconds": 300, "gen_tokens": 9000}) + "\n", encoding="utf-8")
        return 0, "| 1_clean_page.png | 讀圖 | 30 秒 |\n"

    monkeypatch.setattr(mod, "run", fake_run)
    monkeypatch.setattr(mod.subprocess, "call", lambda cmd, **kw: calls.append(cmd[1:]) or 0)
    assert mod.main(["all", "--budgets", "0,4096"]) == 0
    assert started[0] == ("default", ["-UBatch", "0"]) and ("ablation", ["-UBatch", "1024"]) in started
    assert ("budget0", ["-UBatch", "1024", "-ReasoningBudget:0"]) in started
    assert any(n == "Qwen3.5-9B" for n, _ in started)
    abl = [c for c in calls if c[0] == "eval/run_ablation.py" and "--reps" in c]
    assert [c[c.index("--variants") + 1] for c in abl] == ["V1,V2,V3", "V2N,V2T"]
    report = next(tmp_path.glob("server_tuning_*.md")).read_text(encoding="utf-8")
    assert "**選用設定：UBatch 1024**" in report and "推理預算比較" in report and "小模型" in report
    assert "全部完成" in (tmp_path / "tune_server.log").read_text(encoding="utf-8")
