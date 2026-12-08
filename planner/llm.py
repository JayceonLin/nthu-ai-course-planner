"""llama-server 呼叫封裝。

依 11/30 測試結果決定的做法：
- thinking 用 chat_template_kwargs.enable_thinking 開關（每次呼叫自己決定）。
- 排課這類需要推理的呼叫，thinking 和 JSON schema 可以一起用（一段式）。
- 35B 模型一次排課約 160 秒，讀入長 prompt 很慢，所以逾時預設 600 秒。
- 修正輪要沿用伺服器的 prompt 快取：呼叫端把不變的內容放在前面、新回饋接在最後（見 agents/scheduler.py）。

只用標準函式庫連線，不需要 openai 套件；每次呼叫都回傳 CallInfo 給流程記錄時間與 token 數。
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """模型呼叫失敗：連不上、逾時、HTTP 錯誤，或重試後輸出仍不合格式。"""


@dataclass
class CallInfo:
    """一次模型呼叫的紀錄（給流程的 trace 與評估統計用）。"""

    agent: str = ""
    seconds: float = 0.0
    attempts: int = 1
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    gen_tokens: int | None = None
    prompt_tps: float | None = None
    gen_tps: float | None = None
    reasoning_chars: int = 0
    finish_reason: str | None = None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChatResult:
    content: str
    reasoning: str
    tool_calls: list[dict]
    info: CallInfo


def _strip_fence(text: str) -> str:
    text = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    return m.group(1) if m else text


class LLMClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080/v1", *, model: str = "local", timeout: float = 600):
        base = base_url.rstrip("/")
        self.base = base[:-3] if base.endswith("/v1") else base
        self.model = model
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 本機連線不走 proxy

    @classmethod
    def from_config(cls, cfg: dict) -> "LLMClient":
        llm = cfg["llm"]
        return cls(llm["base_url"], model=llm.get("model", "local"), timeout=float(llm.get("timeout", 600)))

    # ------------------------------------------------------------ 底層

    def _post(self, payload: dict) -> dict:
        """送出一個 /v1/chat/completions 請求，回傳解析後的 JSON。測試時可以覆寫這個方法。"""
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise LLMError(f"llama-server 回傳 HTTP {e.code}：{body[:300]}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMError(
                f"連不到 llama-server（{self.base}），或超過 {self.timeout:g} 秒沒有回應。"
                f"請確認 scripts\\start_server.ps1 還開著。原因：{e}"
            ) from e

    def chat(
        self,
        messages: list[dict],
        *,
        thinking: bool,
        temperature: float,
        max_tokens: int = 8192,
        response_format: dict | None = None,
        tools: list[dict] | None = None,
        agent: str = "",
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        if response_format:
            payload["response_format"] = response_format
        if tools:
            payload["tools"] = tools
        t0 = time.perf_counter()
        data = self._post(payload)
        secs = time.perf_counter() - t0

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage, timings = data.get("usage") or {}, data.get("timings") or {}
        reasoning = msg.get("reasoning_content") or ""
        info = CallInfo(
            agent=agent,
            seconds=round(secs, 2),
            prompt_tokens=timings.get("prompt_n", usage.get("prompt_tokens")),
            cached_tokens=timings.get("cache_n", (usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
            gen_tokens=timings.get("predicted_n", usage.get("completion_tokens")),
            prompt_tps=timings.get("prompt_per_second"),
            gen_tps=timings.get("predicted_per_second"),
            reasoning_chars=len(reasoning),
            finish_reason=choice.get("finish_reason"),
        )
        return ChatResult(msg.get("content") or "", reasoning, msg.get("tool_calls") or [], info)

    # ------------------------------------------------------------ 結構化輸出

    def structured(
        self,
        messages: list[dict],
        schema: type[T],
        *,
        thinking: bool,
        temperature: float,
        max_tokens: int = 8192,
        retries: int = 1,
        agent: str = "",
    ) -> tuple[T, CallInfo, str]:
        """要求模型依 Pydantic 模型的 JSON schema 輸出，驗證失敗就把錯誤回饋給模型重試。

        回傳 (解析後的物件, 合併的 CallInfo, 模型原始輸出)。原始輸出要放回對話紀錄，
        下一輪修正時才能沿用 prompt 快取。
        """
        fmt = {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
        convo = list(messages)
        total = CallInfo(agent=agent, attempts=0)
        for attempt in range(retries + 1):
            res = self.chat(convo, thinking=thinking, temperature=temperature, max_tokens=max_tokens,
                            response_format=fmt, agent=agent)
            _merge(total, res.info)
            try:
                return schema.model_validate_json(_strip_fence(res.content)), total, res.content
            except ValidationError as e:
                cut = "（輸出被 max_tokens 截斷）" if res.info.finish_reason == "length" else ""
                err = f"第 {attempt + 1} 次輸出不符合格式{cut}：{_short_error(e)}"
                total.errors.append(err)
                convo = convo + [
                    {"role": "assistant", "content": res.content},
                    {"role": "user", "content": f"上面的輸出不符合指定的 JSON 格式：{_short_error(e)}。請依格式完整重新輸出。"},
                ]
        raise LLMError(f"{agent or '模型'}重試 {retries} 次後輸出仍不符合格式。" + "；".join(total.errors))

    # ------------------------------------------------------------ 工具呼叫

    def tool_calls(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        thinking: bool = False,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        agent: str = "",
    ) -> ChatResult:
        """一般對話＋工具；回傳的 tool_calls 已把 arguments 字串解析成 dict（解析失敗保留原字串）。"""
        res = self.chat(messages, thinking=thinking, temperature=temperature, max_tokens=max_tokens,
                        tools=tools, agent=agent)
        for call in res.tool_calls:
            fn = call.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"])
                except json.JSONDecodeError:
                    pass
        return res


def _merge(total: CallInfo, one: CallInfo) -> None:
    total.attempts += 1
    total.seconds = round(total.seconds + one.seconds, 2)
    for f in ("prompt_tokens", "cached_tokens", "gen_tokens"):
        a, b = getattr(total, f), getattr(one, f)
        setattr(total, f, b if a is None else a + (b or 0))
    total.prompt_tps, total.gen_tps = one.prompt_tps, one.gen_tps
    total.reasoning_chars += one.reasoning_chars
    total.finish_reason = one.finish_reason


def _short_error(e: ValidationError) -> str:
    parts = []
    for err in e.errors()[:5]:
        loc = ".".join(str(x) for x in err.get("loc", ()))
        parts.append(f"{loc}: {err.get('msg')}" if loc else str(err.get("msg")))
    return "；".join(parts)
