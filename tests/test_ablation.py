import importlib.util
import json
from pathlib import Path

from planner.llm import LLMClient
from tests.test_app import fake_post

ROOT = Path(__file__).resolve().parent.parent


def load():
    spec = importlib.util.spec_from_file_location("run_ablation", ROOT / "eval" / "run_ablation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pick_personas():
    mod = load()
    assert [p.stem.split("_")[0] for p in mod.pick_personas("P")] == ["p1", "p2", "p3", "p4", "p5", "p6"]
    assert [p.stem.split("_")[0] for p in mod.pick_personas("p2,R1")] == ["p2", "r1"]


def test_run_and_summarize(tmp_path, monkeypatch):
    monkeypatch.setattr(LLMClient, "_post", fake_post)
    mod = load()
    out = tmp_path / "abl.jsonl"
    assert mod.main(["--variants", "V1,V2,V3", "--personas", "P2", "--reps", "2", "--out", str(out)]) == 0
    recs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["variant"], r["rep"]) for r in recs] == [("V1", 1), ("V2", 1), ("V3", 1), ("V1", 2), ("V2", 2), ("V3", 2)]
    assert all(r["ok"] and r["final_violations"] == 0 for r in recs)
    assert recs[2]["review_issues"] == 0 and len(recs[0]["plans"]) == 3
    # 再跑一次 --resume：全部已經有了，不會多寫
    assert mod.main(["--variants", "V1,V2,V3", "--personas", "P2", "--reps", "2", "--out", str(out), "--resume"]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 6
    md = (tmp_path / "abl.md").read_text(encoding="utf-8")
    assert "| V1 | 2 | 100% |" in md and "| P2 | 2/2 | 2/2 | 2/2 |" in md
    rows = (tmp_path / "abl_reasons.csv").read_text(encoding="utf-8-sig").splitlines()
    assert rows[0].startswith("人物,版本,第幾次,方案,科號,選課理由") and len(rows) > 6


def test_v3p_needs_second_server(tmp_path):
    import pytest
    mod = load()
    with pytest.raises(SystemExit):
        mod.main(["--variants", "V3P", "--personas", "P2", "--out", str(tmp_path / "x.jsonl")])


def test_config_override_variants(tmp_path, monkeypatch):
    monkeypatch.setattr(LLMClient, "_post", fake_post)
    mod = load()
    seen = []
    real = mod.GraphDeps

    def spy(**kw):
        seen.append((kw["cfg"]["checker"].get("suggest_replacements", True),
                     kw["cfg"]["agents"]["scheduler"].get("repair_thinking")))
        return real(**kw)

    monkeypatch.setattr(mod, "GraphDeps", spy)
    out = tmp_path / "o.jsonl"
    assert mod.main(["--variants", "V2,V2N,V2T", "--personas", "P2", "--out", str(out)]) == 0
    assert seen[0][0] is True and seen[1][0] is False and seen[2][1] is False and seen[2][0] is True
    assert [json.loads(x)["variant"] for x in out.read_text(encoding="utf-8").splitlines()] == ["V2", "V2N", "V2T"]


def test_reason_flags_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(LLMClient, "_post", fake_post)
    mod = load()
    out = tmp_path / "o.jsonl"
    assert mod.main(["--variants", "V2,V3T", "--personas", "P2", "--out", str(out)]) == 0
    recs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["variant"] for r in recs] == ["V2", "V3T"]
    assert all(isinstance(r["reason_flags"], int) for r in recs)
    assert mod.reason_flags(None, []) is None
