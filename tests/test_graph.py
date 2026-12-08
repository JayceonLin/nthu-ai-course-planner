import json
import re

import pytest

from planner import db, demo
from planner.config import load_config
from planner.graph import GraphDeps, GraphOptions, apply_answer, graph_mermaid, run_graph
from planner.llm import LLMError
from planner.models import CountingChoice
from planner.tools.rules_rag import RulesIndex, extract_chunks
from tests.fake_llm import FakeLLM, response
from tests.rules_sample import RULES_TEXT
from tests.test_pipeline import BAD, GOOD, P2

INDEX = RulesIndex.build(extract_chunks(RULES_TEXT, source="114 學年度教務章則彙輯"), use_vectors=False)
NO_ISSUES = response(json.dumps({"issues": []}))
PROFILE = P2.profile.model_copy(update={"student_id": "113999001"})


def rules_reply(payload):
    cite = re.findall(r"【([^】]+)】", payload["messages"][1]["content"])[0]
    return response(json.dumps({"notes": [{"rule": "每學期至少 16 學分", "why_relevant": "三年級", "source": cite}]},
                               ensure_ascii=False))


def high_issue(plan="A"):
    return response(json.dumps({"issues": [{"kind": "preference", "severity": "high", "plan_id": plan,
                                            "course_ids": [], "suggestion": "方案 A 沒有機器學習相關的課"}]},
                               ensure_ascii=False))


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    demo.seed_demo(c)
    yield c
    c.close()


def go(conn, cfg, replies, *, answer_fn=None, index=INDEX, **opts):
    llm = FakeLLM(replies)
    logs: list[str] = []
    options = GraphOptions.from_config(cfg, confirm=answer_fn is not None, **opts)
    deps = GraphDeps(conn=conn, llm=llm, cfg=cfg, index=index, options=options, log=logs.append,
                     repeatable_subjects=demo.REPEATABLE)
    result = run_graph(deps, PROFILE, P2.constraints, answer_fn=answer_fn)
    return result, llm, logs


def test_full_flow(conn, cfg):
    r, llm, logs = go(conn, cfg, [rules_reply, response(GOOD), NO_ISSUES])
    assert r["ok"] and r["variant"] == "V3" and r["calls"] == 1 and not r["fell_back"]
    assert [n["rule"] for n in r["rule_notes"]] == ["每學期至少 16 學分"]
    assert r["review"] == {"issues": []}
    assert [t["node"] for t in r["trace"]] == ["rules", "schedule", "check", "review"]
    sched_user = llm.requests[1]["messages"][1]["content"]
    assert "## 相關規定" in sched_user and "每學期至少 16 學分" in sched_user
    assert "週五" in llm.requests[2]["messages"][1]["content"]           # 審查看得到學生的要求
    every_prompt = json.dumps([q["messages"] for q in llm.requests], ensure_ascii=False)
    assert "113999001" not in every_prompt                                # 學號不進任何 prompt
    assert r["messages"][-1] == {"role": "assistant", "content": GOOD}


def test_check_repair(conn, cfg):
    r, llm, _ = go(conn, cfg, [response(BAD), response(GOOD), NO_ISSUES], enable_rules=False)
    assert r["ok"] and r["calls"] == 2 and r["variant"] == "V3-rules"
    assert [t["node"] for t in r["trace"]] == ["schedule", "check", "schedule", "check", "review"]
    assert "[TIME_CONFLICT] 方案 A" in llm.requests[1]["messages"][-1]["content"]


def test_repair_round_thinking_and_hints(conn, cfg):
    cfg["agents"]["scheduler"]["repair_thinking"] = False
    r, llm, _ = go(conn, cfg, [response(BAD), response(GOOD)], enable_rules=False, enable_review=False)
    assert r["ok"] and r["calls"] == 2
    assert llm.requests[0]["chat_template_kwargs"]["enable_thinking"] is True
    assert llm.requests[1]["chat_template_kwargs"]["enable_thinking"] is False
    assert "（程式建議）換掉" in llm.requests[1]["messages"][-1]["content"]


def test_repair_thinking_after_first(conn, cfg):
    """after_first：第一次修正不推理，還有違規的第二次修正才推理。"""
    cfg["agents"]["scheduler"]["repair_thinking"] = "after_first"
    r, llm, _ = go(conn, cfg, [response(BAD), response(BAD), response(GOOD)], enable_rules=False, enable_review=False)
    assert r["ok"] and r["calls"] == 3
    assert [q["chat_template_kwargs"]["enable_thinking"] for q in llm.requests] == [True, False, True]
    assert [t["thinking"] for t in r["trace"] if t["node"] == "schedule"] == [True, False, True]


def test_review_repair(conn, cfg):
    r, llm, _ = go(conn, cfg, [response(GOOD), high_issue(), response(GOOD), NO_ISSUES], enable_rules=False)
    assert r["ok"] and r["calls"] == 2
    second = llm.requests[2]["messages"]
    assert second[:2] == llm.requests[0]["messages"]                      # 前綴不變，沿用快取
    assert "[必須修正] 方案 A" in second[-1]["content"]


def test_review_cannot_break_checked_plans(conn, cfg):
    """依審查意見修改後衝堂、而且沒有輪數了 → 改回上一版通過檢查的方案。"""
    r, _, logs = go(conn, cfg, [response(GOOD), high_issue(), response(BAD)], enable_rules=False, max_rounds=1)
    assert r["ok"] and r["fell_back"] and r["calls"] == 2
    assert r["final_violations"] == {}
    assert r["plans"]["plans"][0]["course_ids"] == json.loads(GOOD)["plans"][0]["course_ids"]
    assert r["review"]["issues"][0]["severity"] == "high"                 # 保留那一版的審查意見給學生看
    assert any("改用第 1 次" in w for w in r["warnings"])


def test_rounds_exhausted_without_clean_plan(conn, cfg):
    r, _, _ = go(conn, cfg, [response(BAD), response(BAD)], enable_rules=False, max_rounds=1)
    assert not r["ok"] and r["calls"] == 2 and r["final_violations"] == {"TIME_CONFLICT": 1}


def test_v2_equivalent(conn, cfg):
    r, llm, _ = go(conn, cfg, [response(GOOD)], enable_rules=False, enable_review=False)
    assert r["ok"] and r["variant"] == "V3-review-rules" and len(llm.requests) == 1


def test_scheduler_error(conn, cfg):
    r, _, _ = go(conn, cfg, [LLMError("連不上模型")], enable_rules=False)
    assert not r["ok"] and "連不上模型" in r["error"]


def test_rules_failure_is_not_fatal(conn, cfg):
    r, _, _ = go(conn, cfg, [LLMError("逾時"), response(GOOD), NO_ISSUES])
    assert r["ok"] and r["rule_notes"] == [] and any("規定分析失敗" in w for w in r["warnings"])


def test_confirm_interrupt(conn, cfg):
    seen = []

    def answer(payload):
        seen.append(payload)
        return {"grade_level": 4}

    r, llm, logs = go(conn, cfg, [response(GOOD), NO_ISSUES], answer_fn=answer, enable_rules=False)
    assert len(seen) == 1
    p = seen[0]
    assert p["kind"] == "confirm" and p["entry_year"] == 113 and p["student_id_prefix"] == "113"
    assert p["year_level"] == 3 and p["credit_limits"] == [16, 20] and p["gaps_text"]
    assert "重新計算" in "".join(logs)                                    # 改了年級 → 回 analyze 重算
    assert r["ok"] and "4 年級" in llm.requests[0]["messages"][1]["content"]


def test_confirm_accept_defaults(conn, cfg):
    """學生直接按確定（沒有任何修改）也要能繼續，不會一直停在確認步驟。"""
    seen = []
    r, _, logs = go(conn, cfg, [response(GOOD), NO_ISSUES], answer_fn=lambda p: seen.append(p) or {},
                    enable_rules=False)
    assert r["ok"] and len(seen) == 1 and "重新計算" not in "".join(logs)


def test_confirm_cancel(conn, cfg):
    r, llm, _ = go(conn, cfg, [], answer_fn=lambda p: {"cancel": True})
    assert r["error"] == "已取消" and llm.requests == []


def test_apply_answer():
    choice = CountingChoice(subject_code="ECON1001", title="經濟學原理一", credits=3,
                            options=["系定必修", "通識"], chosen="系定必修", decided=False)
    prof, problems = apply_answer(PROFILE, [choice], {"count_as": {"ECON1001": "通識", "XX1000": "通識"},
                                                     "grade_level": 9})
    assert prof.count_as == {"ECON1001": "通識"} and prof.grade_level == 0 and len(problems) == 2
    prof, problems = apply_answer(PROFILE, [choice], {"count_as": {"ECON1001": "體育"}})
    assert prof.count_as == {} and "只能算在" in problems[0]


def test_mermaid():
    text = graph_mermaid()
    for node in ("intake", "analyze", "confirm", "rules", "schedule", "check", "review", "finalize"):
        assert node in text


def test_run_v3_script(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("run_v3", root / "scripts" / "run_v3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    INDEX.save(tmp_path / "idx")
    llm = FakeLLM([rules_reply, response(BAD), response(GOOD), high_issue("B"), response(GOOD), NO_ISSUES])
    code = mod.main(["--persona", str(root / "eval" / "personas" / next(
        p.name for p in (root / "eval" / "personas").glob("p2_*.json"))), "--yes", "--index", str(tmp_path / "idx"),
        "--label", "test"], llm=llm)
    assert code == 0
    rec = json.loads(next((tmp_path / "eval" / "results" / "runs").glob("test_P2_*.json")).read_text(encoding="utf-8"))
    assert rec["ok"] and rec["calls"] == 3 and rec["variant"] == "V3"
    assert [t["node"] for t in rec["trace"]] == ["rules", "schedule", "check", "schedule", "check", "review",
                                                  "schedule", "check", "review"]


def test_transcript_upload_and_confirm(conn, cfg):
    """成績單從 intake 讀進來；確認步驟看得到讀取摘要、可勾選的必修；回答修課中與抵免的科目後重算缺口。"""
    import io
    import pypdfium2 as pdfium
    from tests.test_transcript import REPLIES
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(595, 842)
    buf = io.BytesIO()
    pdf.save(buf)
    header = {**REPLIES[0], "student_id": "113999001"}
    from tests.test_transcript import col
    left = col([{"term": "112學年度第1學期", "transfer_credits": 9, "earned_credits": 9},
                {"term": "113學年度第1學期", "earned_credits": 3,
                 "courses": [{"code": "IEEM101000", "title": "工業工程導論", "credits": 3, "grade": "A"}]}])
    seen, logs = [], []

    def answer(payload):
        seen.append(payload)
        return {"in_progress": ["IEEM2010"], "waived": ["IEEM2300", "NOPE9999"]}

    replies = [response(json.dumps(r, ensure_ascii=False)) for r in (header, left, col([]))] + [response(GOOD)]
    llm = FakeLLM(replies)
    options = GraphOptions.from_config(cfg, enable_rules=False, enable_review=False, enable_check=False)
    deps = GraphDeps(conn=conn, llm=llm, cfg=cfg, options=options, log=logs.append,
                     repeatable_subjects=demo.REPEATABLE)
    r = run_graph(deps, None, [], upload={"name": "t.pdf", "data": buf.getvalue()},
                  context={"dept": "IEEM", "degree": "學士班", "target_semester": "11520"}, answer_fn=answer)
    assert len(seen) == 1
    p = seen[0]
    assert p["transcript"]["method"] == "vlm" and p["transcript"]["courses"] == 1
    assert p["transfer_credits"] == 9 and p["entry_year"] == 113
    assert {w["subject_code"] for w in p["waivable"]} >= {"IEEM2300", "IEEM2010"}
    assert all(w["subject_code"] != "IEEM1010" for w in p["waivable"])
    assert any("找不到科目 NOPE9999" in x for x in logs) and any("重新計算" in x for x in logs)
    req = next(g for g in r["gaps"] if g["name"] == "系定必修")
    assert "IEEM2300" not in req["missing_subjects"] and "IEEM2010" not in req["missing_subjects"]
    total = next(g for g in r["gaps"] if g["name"] == "畢業總學分")
    assert total["earned"] == 9 + 3 + 3                            # 抵免 9（其中 3 分給工程統計）＋導論 3＋修課中 3
    assert r["transcript"]["courses"] == 1 and len(llm.requests) == 4


def test_apply_answer_in_progress_and_waived():
    from planner.models import TakenCourse
    info = {"IEEM3100": ("人因工程", 3.0), "IEEM3200": ("品質管理", 3.0), "IEEM3300": ("系統模擬", 3.0)}
    prof = PROFILE.model_copy(update={"taken": PROFILE.taken + [
        TakenCourse(subject_code="TR-11110", title="抵免學分", credits=5, grade="TR", passed=True, semester="11110")]})
    out, problems = apply_answer(prof, [], {"in_progress": ["ieem3100", "IEEM2010"], "waived": ["IEEM3200", "IEEM3300"]},
                                 subject_info=info.get)
    by = {t.subject_code: t for t in out.taken}
    assert by["IEEM3100"].grade == "修課中" and by["IEEM3100"].semester == "11510" and by["IEEM3100"].passed
    assert by["IEEM3200"].grade == "TR" and by["IEEM3300"].credits == 3
    assert "TR-11110" not in by                                     # 5 學分抵免都分給勾選的科目了
    assert any("IEEM2010 已經在修課紀錄裡" in x for x in problems)
    assert any("比成績單上的抵免學分 5 多" in x for x in problems)


def test_stream_events_and_constraint_edit(conn, cfg):
    """介面用的串流：每個節點一個事件，停在確認；學生在確認步驟改條件 → 重新分析後繼續。"""
    import uuid
    from langgraph.types import Command
    from planner.graph import build_graph, start_state, stream_events
    llm = FakeLLM([response(GOOD), NO_ISSUES])
    deps = GraphDeps(conn=conn, llm=llm, cfg=cfg, options=GraphOptions.from_config(cfg, enable_rules=False),
                     log=lambda s: None, repeatable_subjects=demo.REPEATABLE)
    app = build_graph(deps)
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    events = list(stream_events(app, start_state(PROFILE, P2.constraints), config))
    assert [(k, n) for k, n, _ in events[:2]] == [("node", "intake"), ("node", "analyze")]
    kind, payload, _ = events[-1]
    assert kind == "interrupt" and [c["kind"] for c in payload["constraints"]] == ["prefer_topic", "free_day", "credit_range"]
    edited = [c for c in payload["constraints"] if c["kind"] != "prefer_topic"]       # 刪掉軟性偏好
    events = list(stream_events(app, Command(resume={"confirmed": True, "constraints": edited}), config))
    nodes = [n for k, n, _ in events if k == "node"]
    assert nodes == ["confirm", "analyze", "confirm", "rules", "schedule", "check", "review", "finalize"]
    kind, result, _ = events[-1]
    assert kind == "done" and result["ok"]
    assert [c["kind"] for c in result["constraints"]] == ["free_day", "credit_range"]
    assert result["student"]["entry_year"] == 113 and "student_id" not in json.dumps(result["student"])
    assert any(g["name"] == "系定必修" for g in result["progress"])


def test_replan_reuses_rules_and_skips_confirm(conn, cfg):
    from planner.graph import build_graph, start_state, stream_events
    from planner.models import RuleNote
    import uuid
    llm = FakeLLM([response(GOOD), NO_ISSUES])
    deps = GraphDeps(conn=conn, llm=llm, cfg=cfg, index=INDEX, options=GraphOptions.from_config(cfg),
                     log=lambda s: None, repeatable_subjects=demo.REPEATABLE)
    notes = [RuleNote(rule="每學期至少 16 學分", why_relevant="", source="學則第十二條")]
    start = start_state(PROFILE, P2.constraints, rule_notes=notes, confirmed=True)
    events = list(stream_events(build_graph(deps), start, {"configurable": {"thread_id": uuid.uuid4().hex}}))
    assert not any(k == "interrupt" for k, _, _ in events)
    result = events[-1][1]
    assert result["ok"] and result["rule_notes"][0]["rule"] == "每學期至少 16 學分"
    assert len(llm.requests) == 2                                     # 只有排課與審查，沒有規定分析


def test_confirm_warns_when_candidates_cannot_reach_minimum(conn, cfg):
    """硬性限制太多：候選課加起來湊不到學分下限，確認步驟就提醒（12/1 驗證發現的缺口）。"""
    from planner.models import Constraint
    seen = []
    blocked = [Constraint(kind="free_day", hard=True, params={"day": d}, source_text="") for d in "MTWR"]
    deps = GraphDeps(conn=conn, llm=FakeLLM([]), cfg=cfg, options=GraphOptions.from_config(cfg, enable_rules=False),
                     log=lambda s: None, repeatable_subjects=demo.REPEATABLE)
    run_graph(deps, PROFILE, blocked, answer_fn=lambda p: seen.append(p) or {"cancel": True})
    notes = seen[0]["notes"]
    assert any("達不到下限" in n and "硬性限制被排除" in n for n in notes)
    assert any("週一不排課" in n for n in notes)                   # 沒有原話時用條件標籤說明


def test_must_include_already_passed_note(conn, cfg):
    from planner.models import Constraint
    seen = []
    deps = GraphDeps(conn=conn, llm=FakeLLM([]), cfg=cfg, options=GraphOptions.from_config(cfg, enable_rules=False),
                     log=lambda s: None, repeatable_subjects=demo.REPEATABLE)
    done = sorted(PROFILE.passed_subjects())[0]
    must = [Constraint(kind="must_include", hard=True, params={"subject_codes": [done]}, source_text="")]
    run_graph(deps, PROFILE, must, answer_fn=lambda p: seen.append(p) or {"cancel": True})
    assert f"你指定要修的 {done} 已經修過並及格了，不會再排。" in seen[0]["notes"]


def test_friendly_error():
    from planner.graph import friendly_error
    from planner.models import StudentProfile
    try:
        StudentProfile(dept="IEEM", degree="學士班", student_id="abc", target_semester="11520")
    except ValueError as e:
        assert friendly_error(e).startswith("學號格式看起來不對")
