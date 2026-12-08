import json

import pytest

from planner.equiv import EquivalenceMap
from planner.llm import LLMError
from planner.models import Constraint, PlanSet
from tests.fake_llm import FakeLLM, plans_json, response

GOOD = plans_json(["X1"], ["X2"], ["X3"])
MSGS = [{"role": "user", "content": "排課"}]


def test_structured_success_and_request_shape():
    llm = FakeLLM([response(GOOD, reasoning="想一下", cache_n=300)])
    ps, info, raw = llm.structured(MSGS, PlanSet, thinking=True, temperature=0.4, agent="scheduler")
    assert [p.plan_id for p in ps.plans] == ["A", "B", "C"]
    assert raw == GOOD
    assert info.agent == "scheduler" and info.attempts == 1
    assert info.cached_tokens == 300 and info.reasoning_chars == 3
    req = llm.requests[0]
    assert req["chat_template_kwargs"] == {"enable_thinking": True}
    assert req["response_format"]["type"] == "json_schema"
    assert req["response_format"]["json_schema"]["name"] == "PlanSet"


def test_structured_accepts_code_fence():
    llm = FakeLLM([response("```json\n" + GOOD + "\n```")])
    ps, _, _ = llm.structured(MSGS, PlanSet, thinking=False, temperature=0)
    assert len(ps.plans) == 3


def test_structured_retries_with_error_feedback():
    llm = FakeLLM([response('{"plans": []}'), response(GOOD)])
    ps, info, _ = llm.structured(MSGS, PlanSet, thinking=False, temperature=0, retries=1)
    assert info.attempts == 2 and len(info.errors) == 1
    second = llm.requests[1]["messages"]
    assert second[:1] == MSGS                       # 原本的訊息保持在最前面
    assert second[1] == {"role": "assistant", "content": '{"plans": []}'}
    assert "不符合指定的 JSON 格式" in second[2]["content"]


def test_structured_gives_up():
    llm = FakeLLM([response("not json", finish_reason="length"), response("still bad")])
    with pytest.raises(LLMError, match="重試 1 次後"):
        llm.structured(MSGS, PlanSet, thinking=False, temperature=0, retries=1)


def test_connection_error_is_llm_error():
    llm = FakeLLM([])
    llm.replies = []

    def boom(payload):
        raise LLMError("連不到 llama-server")

    llm._post = boom  # type: ignore[method-assign]
    with pytest.raises(LLMError, match="連不到"):
        llm.chat(MSGS, thinking=False, temperature=0)


def test_tool_calls_arguments_parsed():
    call = {"id": "1", "type": "function", "function": {
        "name": "update_constraints",
        "arguments": json.dumps({"kind": "free_day", "hard": True, "params": {"day": "五"}, "source_text": "週五打工"},
                                ensure_ascii=False)}}
    llm = FakeLLM([response(tool_calls=[call])])
    res = llm.tool_calls(MSGS, tools=[{"type": "function", "function": {"name": "update_constraints"}}])
    args = res.tool_calls[0]["function"]["arguments"]
    assert Constraint.model_validate(args).params["day"] == "F"


def test_real_server_unreachable_message():
    from planner.llm import LLMClient
    llm = LLMClient("http://127.0.0.1:9", timeout=2)
    with pytest.raises(LLMError, match="start_server.ps1"):
        llm.chat(MSGS, thinking=False, temperature=0)


def test_equivalence_map():
    eq = EquivalenceMap([("B", "A"), ("C", "B"), ("X", "Y")])
    assert eq.same("A", "C") and not eq.same("A", "X")
    assert eq.canon("Z") == "Z"
    assert eq.canon_set(["A", "B", "C", "Z"]) == {eq.canon("A"), "Z"}
