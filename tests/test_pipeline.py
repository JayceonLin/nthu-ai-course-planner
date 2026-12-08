import importlib.util
import json
from pathlib import Path

import pytest

from planner import db, demo
from planner.agents.scheduler import Scheduler, candidate_table, describe_constraint
from planner.config import load_config
from planner.llm import LLMError
from planner.models import Constraint, Persona
from planner.pipeline import run_schedule_loop
from tests.fake_llm import FakeLLM, plans_json, response

ROOT = Path(__file__).resolve().parent.parent
P2 = Persona.model_validate_json(next((ROOT / "eval" / "personas").glob("p2_*.json")).read_text(encoding="utf-8"))

# P2 的課（週五不排課、16–20 學分）
HF, QM, ML, DM, OPT, SCM, PM, ADV, DA = (
    "11520IEEM310000", "11520IEEM320000", "11520IEEM350101", "11520STAT310000", "11520IEEM360000",
    "11520IEEM370000", "11520IEEM390000", "11520IEEM420000", "11520IEEM430000")
GE_AI, GE_ENV, GE_PSY, GE_ART, GE_FILM = (
    "11520GENE140000", "11520GENE150000", "11520GENE210000", "11520GENE130000", "11520GENE220000")

GOOD = plans_json(
    [HF, QM, ML, DM, GE_AI, GE_PSY],          # 16
    [HF, QM, OPT, PM, ADV, GE_ENV],           # 16
    [QM, SCM, DA, ML, GE_ART, GE_FILM],       # 16
)
# 方案 A 放進衝堂的課：人因工程 M5M6W3 與供應鏈管理 M5M6R2
BAD = plans_json(
    [HF, SCM, QM, ML, DM, GE_AI],
    [HF, QM, OPT, PM, ADV, GE_ENV],
    [QM, SCM, DA, ML, GE_ART, GE_FILM],
)


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def demo_conn():
    conn = db.connect(":memory:")
    demo.seed_demo(conn)
    yield conn
    conn.close()


def run(conn, llm, cfg, **kw):
    return run_schedule_loop(conn, P2.profile, P2.constraints, llm, cfg,
                             repeatable_subjects=demo.REPEATABLE, log=lambda s: None, **kw)


def test_first_try_passes(demo_conn, cfg):
    llm = FakeLLM([response(GOOD, reasoning="…")])
    r = run(demo_conn, llm, cfg)
    assert r.ok and r.calls == 1
    assert r.trace[0]["violations"] == {}
    assert r.credit_limits == (16, 20)
    req = llm.requests[0]
    assert req["chat_template_kwargs"]["enable_thinking"] is True
    user = req["messages"][1]["content"]
    assert "週五整天不排課" in user and "偏好和「機器學習」相關的課" in user
    assert "每個方案 16–20 學分" in user


def test_repair_loop_keeps_prefix(demo_conn, cfg):
    llm = FakeLLM([response(BAD), response(GOOD, cache_n=2500, prompt_n=300)])
    r = run(demo_conn, llm, cfg)
    assert r.ok and r.calls == 2
    assert r.trace[0]["violations"] == {"TIME_CONFLICT": 1}
    assert r.trace[1]["cached_tokens"] == 2500
    first, second = llm.requests[0]["messages"], llm.requests[1]["messages"]
    assert second[:2] == first                      # 前面完全一樣，才能沿用 prompt 快取
    assert second[2] == {"role": "assistant", "content": BAD}
    assert "[TIME_CONFLICT] 方案 A" in second[3]["content"]
    assert r.messages[-1] == {"role": "assistant", "content": GOOD}


def test_gives_up_after_max_rounds(demo_conn, cfg):
    llm = FakeLLM([response(BAD)] * 3)
    r = run(demo_conn, llm, cfg, max_rounds=2)
    assert not r.ok and r.calls == 3 and r.error is None
    assert [t["violations"] for t in r.trace] == [{"TIME_CONFLICT": 1}] * 3


def test_v1_does_not_feed_back(demo_conn, cfg):
    llm = FakeLLM([response(BAD)])
    r = run(demo_conn, llm, cfg, enable_check=False)
    assert r.variant == "V1" and r.calls == 1
    assert r.to_dict()["final_violations"] == {"TIME_CONFLICT": 1}


def test_llm_error_recorded(demo_conn, cfg):
    llm = FakeLLM([LLMError("連不到 llama-server")])
    r = run(demo_conn, llm, cfg)
    assert not r.ok and "連不到" in r.error and r.calls == 0


def test_contradictory_credit_range(demo_conn, cfg):
    cons = [Constraint(kind="credit_range", hard=True, params={"min": 6, "max": 9}, source_text="只想修 9 學分")]
    r = run_schedule_loop(demo_conn, P2.profile, cons, FakeLLM([]), cfg, log=lambda s: None)
    assert "互相矛盾" in r.error


def test_describe_and_table():
    titles = {"IEEM3600": "最佳化方法"}
    c = Constraint(kind="must_include", hard=True, params={"subject_codes": ["IEEM3600"]}, source_text="一定要修")
    assert describe_constraint(c, titles) == "一定要修：最佳化方法（IEEM3600）（學生說：「一定要修」）"
    c = Constraint(kind="avoid_slots", hard=True, params={"slots": "M1T1"}, source_text="")
    assert describe_constraint(c) == "不要排在這些時段：週一 1、週二 1"
    from planner.models import Candidate
    table = candidate_table([Candidate(course_id="X", title="專題", credits=2, slots=[], category="dept_elective",
                                       fills_group="系選修", relevance=0.6)])
    assert table.splitlines()[1] == "X｜專題｜2｜無固定時間｜系選修｜系選修"


def test_cli_end_to_end(tmp_path, monkeypatch, cfg):
    spec = importlib.util.spec_from_file_location("run_v2", ROOT / "scripts" / "run_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)        # 示範資料庫與紀錄都寫到暫存資料夾
    (tmp_path / "data").mkdir()
    mod.PERSONA_DIR = ROOT / "eval" / "personas"
    code = mod.main(["--persona", "P2", "--label", "test"], llm=FakeLLM([response(BAD), response(GOOD)]))
    assert code == 0
    out = next((tmp_path / "eval" / "results" / "runs").glob("test_P2_*.json"))
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["ok"] and rec["calls"] == 2 and rec["persona"] == "P2"
    assert rec["trace"][0]["violations"] == {"TIME_CONFLICT": 1}


def test_table_shows_clock_time():
    from planner.models import Candidate
    row = candidate_table([Candidate(course_id="X", title="人因工程二", credits=3, slots=["Ra", "Rb", "Rc"],
                                     category="dept_elective", fills_group="專業選修", relevance=0.6)]).splitlines()[1]
    assert row == "X｜人因工程二｜3｜RaRbRc：週四 a-c（晚上 18:30–21:20）｜系選修｜專業選修"
