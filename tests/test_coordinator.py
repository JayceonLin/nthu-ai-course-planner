import json

import pytest

from planner import db, demo
from planner.agents.coordinator import (TOOLS, Coordinator, Need, apply_update, course_resolver,
                                        needs_to_constraints)
from planner.config import load_config, school_credit_limits
from planner.models import Constraint, PlanSet, ReviewIssue, ReviewReport
from planner.tools.candidates import build_candidates_from_db
from planner.tools.checker import build_check_context
from planner.tools.gap import compute_gaps_from_db
from planner.tools.plan_tools import (PlanView, compare_plans, explain_course, find_alternatives, find_course,
                                      numbered_constraints, plans_overview)
from tests.fake_llm import FakeLLM, response
from tests.test_pipeline import GOOD, HF, P2, SCM


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    demo.seed_demo(c)
    yield c
    c.close()


@pytest.fixture
def view(conn):
    cfg = load_config()
    p, cons = P2.profile, P2.constraints
    lo, hi = school_credit_limits(cfg, p.degree, p.year_level())
    pool = build_candidates_from_db(conn, p, cons, compute_gaps_from_db(conn, p), repeatable_subjects=demo.REPEATABLE)
    ctx = build_check_context(conn, p, cons, school_min=lo, school_max=hi, candidates=pool.candidates,
                              repeatable_subjects=demo.REPEATABLE)
    review = ReviewReport(issues=[ReviewIssue(kind="workload", severity="low", plan_id="A", course_ids=[HF],
                                              suggestion="週一課比較多")])
    return PlanView(plans=PlanSet.model_validate_json(GOOD), candidates=pool.candidates, constraints=list(cons),
                    review=review, ctx=ctx)


def need(**kw):
    return Need(**{"hard": True, "source_text": "原話", **kw})


# ---------------------------------------------------------------- 語意欄位 → Constraint

def test_needs_to_constraints():
    resolve = {"機器學習導論": ("IEEM3501", "機器學習導論")}.get
    cons, notes = needs_to_constraints([
        need(kind="free_day", days=["五"]),
        need(kind="avoid_slots", days=["三"], parts=["afternoon"]),
        need(kind="avoid_slots", periods=["1"], hard=False),
        need(kind="avoid_slots", days=["二", "四"]),                       # 只有星期 → 整天不排
        need(kind="credit_range", max_credits=18),
        need(kind="must_include", course_names=["機器學習導論", "不存在的課"]),
        need(kind="prefer_topic", topic=" 人工智慧 "),
        need(kind="max_days_per_week", n=4),
        need(kind="free_day"),                                             # 沒說哪天
    ], resolve)
    got = [(c.kind, c.params, c.hard) for c in cons]
    assert got[0] == ("free_day", {"day": "F"}, True)
    assert got[1] == ("avoid_slots", {"slots": ["W5", "W6", "W7", "W8"]}, True)
    assert got[2] == ("avoid_slots", {"slots": ["M1", "T1", "W1", "R1", "F1"]}, False)
    assert got[3:5] == [("free_day", {"day": "T"}, True), ("free_day", {"day": "R"}, True)]
    assert got[5] == ("credit_range", {"min": 0.0, "max": 18.0}, True)
    assert got[6] == ("must_include", {"subject_codes": ["IEEM3501"]}, True)
    assert got[7][:2] == ("prefer_topic", {"topic": "人工智慧"}) and got[8][:2] == ("max_days_per_week", {"n": 4})
    assert any("不存在的課" in n for n in notes) and any("沒有說是哪一天" in n for n in notes)


def test_course_resolver(conn):
    resolve = course_resolver(conn, "11520")
    assert resolve("機器學習導論") == ("IEEM3501", "機器學習導論")
    assert resolve("機器學習")[0] == "IEEM3501"                            # 包含
    assert resolve("ieem3600") == ("IEEM3600", "最佳化方法")              # 課號
    assert resolve("供應練管理")[0] == "IEEM3700"                         # 錯字，相似度
    assert resolve("量子力學") is None


def test_parse(conn):
    reply = {"needs": [
        {"kind": "free_day", "hard": True, "source_text": "週五要打工", "days": ["五"]},
        {"kind": "prefer_topic", "hard": False, "source_text": "想多修 AI 的課", "topic": "人工智慧"},
    ], "question": "早上不想太早是指第一節嗎？"}
    llm = FakeLLM([response(json.dumps(reply, ensure_ascii=False))])
    out = Coordinator(llm, resolve=course_resolver(conn, "11520")).parse("週五要打工，想多修 AI 的課，早上不想太早")
    assert [c.kind for c in out.constraints] == ["free_day", "prefer_topic"]
    assert out.question == "早上不想太早是指第一節嗎？" and out.notes == []
    req = llm.requests[0]
    assert req["chat_template_kwargs"]["enable_thinking"] is False
    assert req["response_format"]["json_schema"]["name"] == "ParsedNeeds"
    assert Coordinator(FakeLLM([])).parse("   ").constraints == []


# ---------------------------------------------------------------- 查詢工具

def test_find_and_explain(view):
    assert find_course(view, HF).title == "人因工程"
    assert find_course(view, "人因").course_id == HF
    assert find_course(view, "IEEM3100").course_id == HF
    assert find_course(view, "完全沒有這門") is None
    text = explain_course(view, "人因工程")
    assert "人因工程（11520IEEM310000）：3 學分，週一 5-6（下午 13:20–15:10）" in text
    assert "方案 A 有排這門課" in text and "方案 B 有排這門課" in text and "週一課比較多" in text
    assert "找不到" in explain_course(view, "量子力學")


def test_compare_and_alternatives(view):
    text = compare_plans(view, "A", "方案B")
    assert text.startswith("方案 A：16 學分") and "只有方案 A：" in text and "兩個都有：人因工程" in text
    assert compare_plans(view, "A", "D") == "方案代號要是 A、B、C。"
    alt = find_alternatives(view, "A", "人因工程")
    assert alt.startswith("方案 A 的 人因工程（補 ") and "\n- " in alt
    assert "沒有「供應鏈管理」" in find_alternatives(view, "A", "供應鏈管理")   # 方案 A 沒排這門


def test_overview_and_numbering(view):
    assert numbered_constraints(view.constraints).startswith("1. [軟性] 偏好和「機器學習」相關的課")
    assert numbered_constraints([]) == "（目前沒有條件）"
    ov = plans_overview(view)
    assert "方案 A（16 學分" in ov and "人因工程（3 學分，週一 5-6（下午 13:20–15:10）、週三 3（上午" in ov
    assert "審查意見：方案 A 週一課比較多" in ov
    week = next(line for line in ov.splitlines() if line.startswith("  每天的課"))
    assert "週一 下午（人因工程" in week and "沒課" in week


# ---------------------------------------------------------------- 對話

def call(name, args, i=0):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def test_chat_uses_tools_then_answers(view):
    llm = FakeLLM([response("", tool_calls=[call("explain_course", {"course": "人因工程"})]),
                   response("人因工程在週一下午和週三上午，三個方案都有排。")])
    reply = Coordinator(llm).chat("人因工程是什麼時候上？", [{"role": "user", "content": "嗨"},
                                                          {"role": "assistant", "content": "你好"}], view)
    assert reply.text.startswith("人因工程在週一下午") and not reply.replan
    assert [t["tool"] for t in reply.tool_log] == ["explain_course"]
    first, second = llm.requests
    assert first["tools"] == TOOLS and first["chat_template_kwargs"]["enable_thinking"] is False
    assert "## 目前的條件" in first["messages"][0]["content"] and first["messages"][1]["content"] == "嗨"
    assert second["messages"][-1]["role"] == "tool" and "週一 5-6" in second["messages"][-1]["content"]
    assert isinstance(second["messages"][-2]["tool_calls"][0]["function"]["arguments"], str)


def test_chat_update_and_replan(view):
    add = {"kind": "avoid_slots", "hard": True, "source_text": "週三下午想空出來", "days": ["三"], "parts": ["afternoon"]}
    llm = FakeLLM([response("", tool_calls=[call("update_constraints", {"add": [add], "remove": [1]}, 0),
                                            call("replan", {}, 1)])])
    reply = Coordinator(llm).chat("週三下午想空出來，不用管機器學習了，重排吧", [], view)
    assert reply.replan and len(llm.requests) == 1
    kinds = [c.kind for c in reply.constraints]
    assert "prefer_topic" not in kinds and kinds[-1] == "avoid_slots"
    assert reply.constraints[-1].params["slots"] == ["W5", "W6", "W7", "W8"]
    assert "重新排課" in reply.text


def test_chat_answers_after_tool_rounds_run_out(view):
    """12/14 Demo：每門課各查一次替代課，5 回合都在呼叫工具 → 最後不給工具再問一次。"""
    looping = [response("", tool_calls=[call("find_alternatives", {"plan": "A", "course": "人因工程"}, i)])
               for i in range(5)]
    llm = FakeLLM(looping + [response("人因工程沒抽到的話，可以改修下面這些課。")])
    reply = Coordinator(llm).chat("方案 A 的課如果沒抽到怎麼辦？", [], view)
    assert reply.text.startswith("人因工程沒抽到") and not reply.replan
    assert len(llm.requests) == 6 and "tools" not in llm.requests[-1]
    assert llm.requests[-1]["messages"][-1]["role"] == "user" and len(reply.calls) == 6


def test_chat_empty_answer_after_tool_gets_retried(view):
    llm = FakeLLM([response("", tool_calls=[call("compare_plans", {"a": "A", "b": "B"})]),
                   response(""), response("方案 A 週一課比較多。")])
    reply = Coordinator(llm).chat("比較方案 A 和 B", [], view)
    assert reply.text == "方案 A 週一課比較多。" and len(llm.requests) == 3


def test_apply_update_bad_input():
    cons = [Constraint(kind="free_day", hard=True, params={"day": "F"}, source_text="週五")]
    out, notes = apply_update(cons, {"remove": [5], "make_soft": [1], "add": [{"kind": "亂寫"}]}, None)
    assert out[0].hard is False and len(out) == 1
    assert any("沒有第 5 條" in n for n in notes) and any("格式不對" in n for n in notes)


def test_apply_update_replaces_credit_range_and_accepts_text_ids():
    """12/1 測試：「學分改成 15 到 18」模型只新增、沒刪舊的，還把編號寫成字串、漏寫原話。"""
    cons = [Constraint(kind="credit_range", hard=False, params={"min": 12, "max": 18}, source_text="12 到 18"),
            Constraint(kind="free_day", hard=True, params={"day": "F"}, source_text="週五")]
    out, notes = apply_update(cons, {"add": [{"kind": "credit_range", "hard": False, "min_credits": 15,
                                              "max_credits": 18}]}, None)
    assert [c.kind for c in out] == ["free_day", "credit_range"] and out[1].params == {"min": 15, "max": 18}
    assert "已取代原本的學分範圍" in notes
    out, notes = apply_update(cons, {"remove": ["2"]}, None)
    assert [c.kind for c in out] == ["credit_range"] and not notes


def test_days_in_text():
    from planner.agents.coordinator import days_in_text
    assert days_in_text("週三下午想空出來") == ["三"]
    assert days_in_text("週一到週三早八不想上，星期五要打工") == ["一", "二", "三", "五"]
    assert days_in_text("禮拜天也可以") == ["日"]
    assert days_in_text("早上不要太早") == []


def test_check_with_text_fixes_model_mistakes():
    """12/1 實測的錯誤：漏填星期、時段沒填；原話為準。"""
    cons, notes = needs_to_constraints([
        need(kind="avoid_slots", source_text="週三下午想空出來", parts=["afternoon"]),          # 漏填星期
        need(kind="avoid_slots", source_text="早八不想上", hard=False),                        # 時段沒填
        need(kind="free_day", source_text="週五要打工", days=["四"]),                           # 星期填錯
        need(kind="free_day", source_text="週三下午想空出來", days=["三"]),                     # 只要空下午
    ])
    assert [c.params for c in cons] == [{"slots": ["W5", "W6", "W7", "W8"]},
                                        {"slots": ["M1", "T1", "W1", "R1", "F1"]}, {"day": "F"},
                                        {"slots": ["W5", "W6", "W7", "W8"]}]
    assert notes == []


def test_english_days_from_tool_call():
    from planner.timecode import normalize_day
    assert [normalize_day(d) for d in ("Fri", "wed", "Monday", "THU.")] == ["F", "W", "M", "R"]
    out, notes = apply_update([], {"add": [{"kind": "free_day", "hard": True, "source_text": "那天要打工",
                                            "days": ["Fri"]}]}, None)
    assert out[0].params == {"day": "F"} and notes == []


def test_need_schema_restricts_days():
    schema = Need.model_json_schema()
    assert schema["properties"]["days"]["items"]["enum"] == ["一", "二", "三", "四", "五", "六", "日"]
