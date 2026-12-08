"""Streamlit 介面的整合測試（AppTest，不開瀏覽器）：測試人物 P2 → 確認 → 排課結果 → 對話比較方案。"""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from planner.llm import LLMClient  # noqa: E402
from tests.fake_llm import response  # noqa: E402
from tests.test_pipeline import GOOD  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def fake_post(self, payload):
    """依請求內容回應：規定分析、排課、審查、對話（先呼叫工具、再回答）。"""
    system = payload["messages"][0]["content"] if payload["messages"][0]["role"] == "system" else ""
    if payload.get("tools"):
        if payload["messages"][-1]["role"] == "tool":
            return response("方案 A 比方案 B 多了機器學習導論。")
        args = json.dumps({"a": "A", "b": "B"})
        return response("", tool_calls=[{"id": "c1", "type": "function",
                                         "function": {"name": "compare_plans", "arguments": args}}])
    if "規定分析員" in system:
        return response(json.dumps({"notes": []}))
    if "審查員" in system:
        return response(json.dumps({"issues": []}))
    return response(GOOD)


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    return at.run()


def test_full_ui_flow(monkeypatch):
    monkeypatch.setattr(LLMClient, "_post", fake_post)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    next(r for r in at.radio if r.label == "資料來源").set_value("測試人物").run()
    persona = next(s for s in at.selectbox if s.label == "測試人物")
    persona.set_value(next(i for i, o in enumerate(persona.options) if o.startswith("P2"))).run()
    click(at, "開始")
    assert not at.exception, at.exception
    assert at.session_state["stage"] == "confirm"
    assert [e["node"] for e in at.session_state["events"]] == ["intake", "analyze"]
    labels = [c.label for c in at.checkbox]
    assert "週五不排課" in labels and "本學期 16–20 學分" in labels
    click(at, "確認，開始排課")
    assert not at.exception, at.exception
    assert at.session_state["stage"] == "result"
    result = at.session_state["result"]
    assert result["ok"] and result["calls"] == 1
    assert any("下學期課表建議" in m.value for m in at.markdown)
    click(at, "比較方案 A 和 B")
    assert not at.exception, at.exception
    chat = at.session_state["chat"]
    assert chat[-2] == {"role": "user", "content": "比較方案 A 和 B"}
    assert chat[-1]["content"] == "方案 A 比方案 B 多了機器學習導論。"


def test_remaining_violations_are_shown(monkeypatch):
    """修正輪用完還有違規：結果頁要寫「還有 N 個問題」，該方案的違規用紅框列出、課表標出有問題的課。"""
    from tests.test_pipeline import BAD

    def always_bad(self, payload):
        system = payload["messages"][0]["content"] if payload["messages"][0]["role"] == "system" else ""
        if "規定分析員" in system:
            return response(json.dumps({"notes": []}))
        if "審查員" in system:
            return response(json.dumps({"issues": []}))
        return response(BAD)                      # 方案 A 每次都衝堂

    monkeypatch.setattr(LLMClient, "_post", always_bad)
    at = AppTest.from_file(APP, default_timeout=120).run()
    next(r for r in at.radio if r.label == "資料來源").set_value("測試人物").run()
    persona = next(s for s in at.selectbox if s.label == "測試人物")
    persona.set_value(next(i for i, o in enumerate(persona.options) if o.startswith("P2"))).run()
    click(at, "開始")
    click(at, "確認，開始排課")
    assert not at.exception, at.exception
    result = at.session_state["result"]
    assert not result["ok"] and result["calls"] == 4 and result["final_violation_messages"]
    assert any("還有" in c.value and "個問題" in c.value for c in at.caption)
    assert any("方案 A" in e.value and "衝堂" in e.value for e in at.error)
