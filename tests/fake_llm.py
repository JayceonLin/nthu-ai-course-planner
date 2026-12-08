"""測試用的假模型：不連線，依序回傳事先準備好的回應，並記下每次收到的請求。"""

from __future__ import annotations

import json
from collections.abc import Callable

from planner.llm import LLMClient


def response(content: str = "", *, reasoning: str = "", tool_calls: list | None = None,
             finish_reason: str = "stop", prompt_n: int = 1000, cache_n: int = 0, predicted_n: int = 200) -> dict:
    msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": prompt_n + cache_n, "completion_tokens": predicted_n},
        "timings": {"prompt_n": prompt_n, "cache_n": cache_n, "predicted_n": predicted_n,
                    "prompt_per_second": 100.0, "predicted_per_second": 30.0},
    }


def plans_json(a: list[str], b: list[str], c: list[str]) -> str:
    return json.dumps({"plans": [
        {"plan_id": pid, "course_ids": ids, "reasons": [{"course_id": x, "reason": "測試"} for x in ids],
         "tradeoff": f"方案 {pid}"}
        for pid, ids in zip("ABC", (a, b, c))
    ]}, ensure_ascii=False)


class FakeLLM(LLMClient):
    def __init__(self, replies: list[dict | Exception | Callable[[dict], dict]]):
        super().__init__("http://fake")
        self.replies = list(replies)
        self.requests: list[dict] = []

    def _post(self, payload: dict) -> dict:
        self.requests.append(payload)
        if not self.replies:
            raise AssertionError("假模型沒有更多準備好的回應了")
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r(payload) if callable(r) else r
