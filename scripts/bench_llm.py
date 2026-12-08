"""llama-server 測試：速度、thinking 開關、JSON 結構化輸出能否和 thinking 一起用、工具呼叫。

先用 scripts/start_server.ps1 啟動模型，再另開一個視窗執行：

    .\\.venv\\Scripts\\python.exe scripts\\bench_llm.py --label 35B-cpumoe99
    .\\.venv\\Scripts\\python.exe scripts\\bench_llm.py --label 35B-cpumoe99 --quick   # 只測速度與一段式 JSON

測試項目：
    speed_short     短回答生成速度（thinking 關）
    speed_long      讀入約 60 門候選課的長 prompt 速度
    thinking        thinking 開／關是否真的切換；關不掉時改試 reasoning_effort
    json_thinking   thinking 開 + JSON schema，排一個小型課表，再交給程式檢查器
    json_plain      thinking 關 + JSON schema，同一題
    two_stage       備案：先 thinking 自由回答，再關 thinking 轉成 JSON
    tool_call       對話協調 Agent 的工具呼叫（update_constraints）

結果印在畫面上，並寫到 eval/results/bench_<label>_<時間>.json。
這支腳本只用標準函式庫連線，不需要另外裝 openai 套件。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import ValidationError  # noqa: E402

from planner.models import Constraint, PlanSet  # noqa: E402
from planner.timecode import DAYS, format_slots  # noqa: E402
from planner.tools.checker import CheckContext, check_plans, count_by_code  # noqa: E402
from tests.sample_data import EQUIVALENCES, PREREQUISITES, make_courses  # noqa: E402

ALL_TESTS = ("speed_short", "speed_long", "thinking", "json_thinking", "json_plain", "two_stage", "tool_call")
QUICK_TESTS = ("speed_short", "speed_long", "json_thinking")


# ---------------------------------------------------------------- 連線

class Server:
    def __init__(self, base_url: str, timeout: float):
        base = base_url.rstrip("/")
        self.base = base[:-3] if base.endswith("/v1") else base
        self.timeout = timeout
        # 本機連線不要經過系統 proxy
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(self, path: str, timeout: float = 10) -> tuple[int, Any]:
        try:
            with self._opener.open(self.base + path, timeout=timeout) as r:
                body = r.read().decode("utf-8")
                return r.status, json.loads(body) if body else None
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            try:
                return e.code, json.loads(body)
            except json.JSONDecodeError:
                return e.code, {"raw": body}

    def chat(
        self,
        messages: list[dict],
        *,
        thinking: bool,
        max_tokens: int,
        temperature: float = 0.3,
        response_format: dict | None = None,
        tools: list[dict] | None = None,
        extra: dict | None = None,
    ) -> dict:
        payload: dict[str, Any] = {
            "model": "local",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        if response_format:
            payload["response_format"] = response_format
        if tools:
            payload["tools"] = tools
        payload.update(extra or {})
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with self._opener.open(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            return {"ok": False, "seconds": time.perf_counter() - t0, "error": f"HTTP {e.code}：{body[:500]}"}
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            return {"ok": False, "seconds": time.perf_counter() - t0,
                    "error": f"連線失敗或超過 {self.timeout:g} 秒沒有回應：{e}"}
        secs = time.perf_counter() - t0
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        return {
            "ok": True,
            "seconds": secs,
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage") or {},
            "timings": data.get("timings") or {},
        }


def speeds(res: dict) -> dict:
    """從 llama-server 的 timings 取速度；沒有 timings 時用 usage 和總時間粗估。"""
    t, u = res.get("timings") or {}, res.get("usage") or {}
    prompt_n = t.get("prompt_n", u.get("prompt_tokens"))
    gen_n = t.get("predicted_n", u.get("completion_tokens"))
    gen_tps = t.get("predicted_per_second")
    if gen_tps is None and gen_n and res.get("seconds"):
        gen_tps = gen_n / res["seconds"]
    return {
        "prompt_tokens": prompt_n,
        "gen_tokens": gen_n,
        "prompt_tps": t.get("prompt_per_second"),
        "gen_tps": gen_tps,
    }


def _fmt(x: float | None, digits: int = 1) -> str:
    return "?" if x is None else f"{x:.{digits}f}"


def has_thinking(res: dict) -> bool:
    return bool(res.get("reasoning")) or "<think>" in (res.get("content") or "")


# ---------------------------------------------------------------- 測試情境

SCENARIO_LIMITS = (9, 15)
SCENARIO_PASSED = {"MATH1010": "微積分一", "IEEM1010": "工業工程導論"}
SCENARIO_CONSTRAINT = Constraint(kind="free_day", hard=True, params={"day": "F"}, source_text="週五要打工")

SCHED_SYSTEM = """你是大學排課助理。根據學生資料，從候選課程中排出三個方案 A、B、C。
規則：
1. 只能使用候選清單中的科號，完整照抄。
2. 同一個方案內的課，上課時段不能重疊。
3. 學生已經及格的科目不要再排；先修科目沒有及格的課不能排。
4. 每個方案的總學分要在 {lo}–{hi} 學分之間。
5. 一定要遵守學生的硬性限制。
6. 三個方案要有不同的取捨，不要幾乎一樣。
每門課寫一句選課理由，每個方案寫一句取捨說明。"""


def scenario_messages() -> list[dict]:
    lo, hi = SCENARIO_LIMITS
    lines = [
        f"{c.course_id}｜{c.title}｜{c.credits:g} 學分｜{c.time_code or '無固定時間'}（{format_slots(c.slots)}）"
        for c in make_courses()
    ]
    user = "\n".join([
        "學生：工業工程與工程管理學系學士班，112 學年度入學，要排 115 學年度第 2 學期。",
        "已及格：微積分一（MATH1010）、工業工程導論（IEEM1010）",
        "曾修未過：工程統計（IEEM2300），可以重修",
        "先修規定：最佳化方法（IEEM3600）要先修過 MATH1010；進階排程（IEEM4200）要先修過作業研究（IEEM2201）",
        "可重複修：專題研究（IEEM4100）",
        "硬性限制：週五整天不排課（學生說：「週五要打工」）",
        f"學分範圍：{lo}–{hi} 學分",
        "",
        "候選課程（科號｜課名｜學分｜時間）：",
        *lines,
    ])
    return [{"role": "system", "content": SCHED_SYSTEM.format(lo=lo, hi=hi)},
            {"role": "user", "content": user}]


def scenario_context() -> CheckContext:
    lo, hi = SCENARIO_LIMITS
    prereqs: dict[str, set[str]] = {}
    for subj, pre in PREREQUISITES:
        prereqs.setdefault(subj, set()).add(pre)
    return CheckContext(
        catalog={c.course_id: c for c in make_courses()},
        passed=dict(SCENARIO_PASSED),
        prerequisites=prereqs,
        equivalences=[(a, b) for a, b, _ in EQUIVALENCES],
        credit_min=lo,
        credit_max=hi,
        constraints=[SCENARIO_CONSTRAINT],
        repeatable_subjects={"IEEM4100"},
    )


def planset_format() -> dict:
    return {"type": "json_schema", "json_schema": {"name": "PlanSet", "schema": PlanSet.model_json_schema()}}


def evaluate_planset(content: str) -> dict:
    """解析模型輸出的 JSON，再交給程式檢查器。"""
    text = content.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        ps = PlanSet.model_validate_json(text)
    except ValidationError as e:
        return {"valid": False, "error": str(e)[:600]}
    violations = check_plans(ps, scenario_context())
    return {
        "valid": True,
        "plans": {p.plan_id: p.course_ids for p in ps.plans},
        "violations": count_by_code(violations),
        "violation_messages": [v.render() for v in violations],
    }


def long_prompt_messages() -> list[dict]:
    """約 60 門候選課的長 prompt，模擬排課 Agent 實際收到的輸入量。"""
    topics = ["作業研究", "統計", "機器學習", "最佳化", "供應鏈", "品質管理", "人因工程", "生產管理",
              "資料庫", "程式設計", "財務工程", "賽局理論", "模擬", "排程", "專案管理"]
    kinds = ["導論", "專題", "實務", "進階"]
    rows = []
    for i in range(60):
        topic = topics[i % len(topics)]
        title = f"{topic}{kinds[(i // len(topics)) % len(kinds)]}"
        day = DAYS[i % 5]
        start = 1 + (i * 3) % 7
        code = "".join(f"{day}{p}" for p in range(start, min(start + 3, 9)))
        rows.append(
            f"{i + 1:02d}. 11520IEEM{3000 + i * 7:04d}00｜{title}｜3 學分｜{code}｜"
            f"本課程介紹{topic}的核心概念與實務應用，包含課堂講授、個案討論、小組專題與期末報告，"
            f"適合對{topic}有興趣、並希望把所學用在產業問題上的同學修習。"
        )
    user = (f"（測試編號 {time.time_ns()}）以下是 60 門候選課程：\n" + "\n".join(rows)
            + "\n\n請只回答一個數字：清單裡課名含有「機器學習」的課有幾門？")
    return [{"role": "system", "content": "你是排課助理，用繁體中文回答。"}, {"role": "user", "content": user}]


TOOL_UPDATE_CONSTRAINTS = {
    "type": "function",
    "function": {
        "name": "update_constraints",
        "description": (
            "新增一條學生的排課限制。params 依 kind 填寫："
            "avoid_slots 用 {\"slots\": \"F5F6F7F8\"}（清大時間碼）；free_day 用 {\"day\": \"F\"}；"
            "credit_range 用 {\"min\": 15, \"max\": 20}；must_include／must_exclude 用 {\"subject_codes\": [\"IEEM3600\"]}；"
            "prefer_topic 用 {\"topic\": \"機器學習\"}；max_days_per_week 用 {\"n\": 4}。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["avoid_slots", "free_day", "credit_range", "must_include",
                                                    "must_exclude", "prefer_topic", "max_days_per_week"]},
                "hard": {"type": "boolean", "description": "學生說一定、不能、必須時為 true"},
                "params": {"type": "object"},
                "source_text": {"type": "string", "description": "學生的原話"},
            },
            "required": ["kind", "hard", "params", "source_text"],
        },
    },
}


# ---------------------------------------------------------------- 各項測試

def t_speed_short(srv: Server) -> dict:
    res = srv.chat(
        [{"role": "system", "content": "你是清華大學的選課助理，用繁體中文回答。"},
         {"role": "user", "content": "用大約 200 字說明大四下學期選課要注意哪些事。"}],
        thinking=False, max_tokens=400, temperature=0.7,
    )
    if not res["ok"]:
        return {"ok": False, "detail": res["error"], "seconds": res["seconds"]}
    s = speeds(res)
    return {"ok": bool(res["content"]), "seconds": res["seconds"], "metrics": s,
            "detail": f"生成 {s['gen_tokens']} tokens，{_fmt(s['gen_tps'])} tok/s",
            "content": res["content"]}


def t_speed_long(srv: Server) -> dict:
    res = srv.chat(long_prompt_messages(), thinking=False, max_tokens=32, extra={"cache_prompt": False})
    if not res["ok"]:
        return {"ok": False, "detail": res["error"], "seconds": res["seconds"]}
    s = speeds(res)
    return {"ok": True, "seconds": res["seconds"], "metrics": s,
            "detail": f"讀入 {s['prompt_tokens']} tokens，{_fmt(s['prompt_tps'], 0)} tok/s，總共 {res['seconds']:.1f} 秒",
            "content": res["content"]}


def t_thinking(srv: Server) -> dict:
    q = [{"role": "user", "content": "清大時間碼 T3T4 代表星期幾的哪兩節？用一句話回答。"}]
    on = srv.chat(q, thinking=True, max_tokens=4096)
    off = srv.chat(q, thinking=False, max_tokens=256)
    if not (on["ok"] and off["ok"]):
        return {"ok": False, "detail": on.get("error") or off.get("error"),
                "seconds": on["seconds"] + off["seconds"]}
    on_ok = has_thinking(on)
    method = "chat_template_kwargs" if not has_thinking(off) else None
    alt = None
    if method is None:
        alt = srv.chat(q, thinking=False, max_tokens=256, extra={"reasoning_effort": "none"})
        if alt["ok"] and not has_thinking(alt):
            method = "reasoning_effort"
    notes = []
    if "<think>" in on["content"]:
        notes.append("推理內容混在 content 裡，llama-server 沒有拆出 reasoning_content（檢查 --reasoning-format）")
    if not on_ok:
        notes.append("thinking 開啟時沒有任何推理內容")
    detail = (f"開：推理 {len(on['reasoning'])} 字、{on['seconds']:.0f} 秒；關：{off['seconds']:.0f} 秒；"
              f"關閉方式：{method or '關不掉'}")
    return {"ok": on_ok and method is not None,
            "seconds": on["seconds"] + off["seconds"] + (alt["seconds"] if alt else 0),
            "detail": detail + ("；" + "；".join(notes) if notes else ""),
            "thinking_off_method": method,
            "on": {"content": on["content"], "reasoning_chars": len(on["reasoning"])},
            "off": {"content": off["content"]}}


def _json_test(srv: Server, thinking: bool) -> dict:
    res = srv.chat(scenario_messages(), thinking=thinking, max_tokens=8192, temperature=0.4,
                   response_format=planset_format())
    if not res["ok"]:
        return {"ok": False, "detail": res["error"], "seconds": res["seconds"]}
    ev = evaluate_planset(res["content"])
    thought = has_thinking(res)
    s = speeds(res)
    out = {"seconds": res["seconds"], "metrics": s, "finish_reason": res["finish_reason"],
           "thought": thought, "reasoning_chars": len(res["reasoning"]), **ev,
           "content": res["content"], "reasoning_head": res["reasoning"][:2000]}
    if not ev["valid"]:
        cut = "（輸出被 max_tokens 截斷）" if res["finish_reason"] == "length" else ""
        out.update(ok=False, detail=f"JSON 不符合格式{cut}：{ev['error'][:160]}")
    elif thinking and not thought:
        out.update(ok=False, detail="JSON 正確，但沒有推理內容：JSON 格式限制可能讓 thinking 失效")
    else:
        v = ev["violations"]
        found = "、".join(f"{k}×{n}" for k, n in v.items()) if v else "沒有違規"
        out.update(ok=True, detail=f"{res['seconds']:.0f} 秒，推理 {len(res['reasoning'])} 字；程式檢查：{found}")
    return out


def t_json_thinking(srv: Server) -> dict:
    return _json_test(srv, thinking=True)


def t_json_plain(srv: Server) -> dict:
    return _json_test(srv, thinking=False)


def t_two_stage(srv: Server) -> dict:
    msgs = scenario_messages()
    msgs[-1] = {**msgs[-1], "content": msgs[-1]["content"] + "\n\n請先分析，最後列出方案 A、B、C 各自的科號、每門課的理由和方案取捨。"}
    first = srv.chat(msgs, thinking=True, max_tokens=8192, temperature=0.4)
    if not first["ok"]:
        return {"ok": False, "detail": "第一段：" + first["error"], "seconds": first["seconds"]}
    second = srv.chat(
        [{"role": "system", "content": "你是格式轉換器。把使用者提供的排課結果原樣轉成指定的 JSON，不要增減或修改任何課程。"},
         {"role": "user", "content": first["content"]}],
        thinking=False, max_tokens=4096, temperature=0.0, response_format=planset_format(),
    )
    total = first["seconds"] + second["seconds"]
    if not second["ok"]:
        return {"ok": False, "detail": "第二段：" + second["error"], "seconds": total}
    ev = evaluate_planset(second["content"])
    out = {"seconds": total, "stage_seconds": [first["seconds"], second["seconds"]],
           "thought": has_thinking(first), **ev, "content": second["content"]}
    if not ev["valid"]:
        out.update(ok=False, detail=f"第二段 JSON 不符合格式：{ev['error'][:160]}")
    else:
        v = ev["violations"]
        found = "、".join(f"{k}×{n}" for k, n in v.items()) if v else "沒有違規"
        out.update(ok=True, detail=f"兩段共 {total:.0f} 秒（{first['seconds']:.0f} + {second['seconds']:.0f}）；程式檢查：{found}")
    return out


def t_tool_call(srv: Server) -> dict:
    res = srv.chat(
        [{"role": "system", "content": "你是排課助理的對話協調員。學生提到排課限制時，呼叫 update_constraints 記錄下來。"
                                       "清大時間碼：星期 M T W R F 代表週一到週五，第 1–4 節是上午，第 5–8 節是下午。"},
         {"role": "user", "content": "我週五下午要打工，那段時間一定不能排課。"}],
        thinking=False, max_tokens=512, tools=[TOOL_UPDATE_CONSTRAINTS],
    )
    if not res["ok"]:
        return {"ok": False, "detail": res["error"], "seconds": res["seconds"]}
    if not res["tool_calls"]:
        return {"ok": False, "seconds": res["seconds"], "content": res["content"],
                "detail": "模型沒有呼叫工具（確認 llama-server 有開 --jinja）"}
    fn = res["tool_calls"][0].get("function") or {}
    args = fn.get("arguments")
    try:
        args = json.loads(args) if isinstance(args, str) else args
        c = Constraint.model_validate(args)
    except (json.JSONDecodeError, ValidationError, TypeError) as e:
        return {"ok": False, "seconds": res["seconds"], "arguments": args,
                "detail": f"工具參數無法轉成 Constraint：{str(e)[:160]}"}
    expected = c.kind == "avoid_slots" and {"F5", "F6", "F7", "F8"} <= set(c.params["slots"])
    return {"ok": fn.get("name") == "update_constraints", "seconds": res["seconds"],
            "arguments": args, "semantic_match": expected,
            "detail": f"{fn.get('name')}：{c.kind} {c.params} hard={c.hard}"
                      + ("" if expected else "（語意和預期的「避開 F5–F8」不同，請人工確認）")}


TESTS = {
    "speed_short": ("速度：短回答（thinking 關）", t_speed_short),
    "speed_long": ("速度：讀入 60 門候選課", t_speed_long),
    "thinking": ("thinking 開關", t_thinking),
    "json_thinking": ("thinking 開 + JSON 排課", t_json_thinking),
    "json_plain": ("thinking 關 + JSON 排課", t_json_plain),
    "two_stage": ("兩段式：先推理再轉 JSON", t_two_stage),
    "tool_call": ("工具呼叫", t_tool_call),
}


# ---------------------------------------------------------------- 主程式

def wait_ready(srv: Server, max_wait: float = 180) -> dict | None:
    """等模型載入完成，回傳 /props；連不上就回傳 None。"""
    deadline = time.time() + max_wait
    while True:
        try:
            status, _ = srv.get("/health")
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            return None
        if status == 200:
            break
        if time.time() > deadline:
            return None
        print("  模型還在載入，等 5 秒…", flush=True)
        time.sleep(5)
    try:
        _, props = srv.get("/props")
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        props = None
    return props or {}


def summarize(results: dict[str, dict]) -> dict:
    get = lambda name, key: (results.get(name) or {}).get(key)  # noqa: E731
    one_stage_ok = get("json_thinking", "ok")
    two_stage_ok = get("two_stage", "ok")
    if one_stage_ok:
        mode = "one_stage"
    elif two_stage_ok:
        mode = "two_stage"
    elif one_stage_ok is None and two_stage_ok is None:
        mode = "unknown"
    else:
        mode = "failed"
    sched_seconds = get("json_thinking", "seconds") if one_stage_ok else get("two_stage", "seconds") if two_stage_ok else None
    return {
        "thinking_tested": "thinking" in results,
        "gen_tps": (get("speed_short", "metrics") or {}).get("gen_tps"),
        "prompt_tps": (get("speed_long", "metrics") or {}).get("prompt_tps"),
        "thinking_off_method": get("thinking", "thinking_off_method"),
        "scheduler_call_mode": mode,
        "scheduler_seconds": sched_seconds,
        "first_try_violations": get("json_thinking", "violations") if one_stage_ok else get("two_stage", "violations"),
    }


_MODE_TEXT = {
    "one_stage": "一段式（thinking 和 JSON schema 可以同時用）",
    "two_stage": "兩段式（thinking 和 JSON schema 同時用會出問題，改成先推理再轉 JSON）",
    "failed": "兩種方式都失敗，需要檢查 llama-server 版本或縮小 JSON 格式",
    "unknown": "這次沒有測",
}


def print_verdict(v: dict, props: dict, report_path: Path) -> None:
    print("\n===== 結論 =====")
    model = Path(str(props.get("model_path") or "?")).name
    print(f"模型：{model}（{props.get('build_info', '?')}）")
    print(f"生成速度：{_fmt(v['gen_tps'])} tok/s；讀入速度：{_fmt(v['prompt_tps'], 0)} tok/s")
    if v["thinking_tested"]:
        print(f"thinking 關閉方式：{v['thinking_off_method'] or '關不掉（每次呼叫都會推理，會變慢）'}")
    print(f"排課 Agent 呼叫方式：{_MODE_TEXT[v['scheduler_call_mode']]}")
    if v["scheduler_seconds"]:
        s = v["scheduler_seconds"]
        print(f"一次排課實測 {s:.0f} 秒；加上最多 3 輪修正，最壞約 {s * 4 / 60:.1f} 分鐘")
    if v["first_try_violations"] is not None:
        found = "、".join(f"{k}×{n}" for k, n in v["first_try_violations"].items()) or "沒有違規"
        print(f"模型第一次排出的方案，程式檢查結果：{found}")
    print(f"完整結果：{report_path}")


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="llama-server 速度與功能測試")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", default="model", help="這次設定的名稱，例如 35B-cpumoe99")
    ap.add_argument("--timeout", type=float, default=600, help="單次請求最多等幾秒")
    ap.add_argument("--quick", action="store_true", help="只跑速度與一段式 JSON 測試")
    ap.add_argument("--tests", help=f"指定要跑的測試，用逗號分隔：{','.join(ALL_TESTS)}")
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "results"))
    args = ap.parse_args(argv)

    names = args.tests.split(",") if args.tests else list(QUICK_TESTS if args.quick else ALL_TESTS)
    unknown = [n for n in names if n not in TESTS]
    if unknown:
        print(f"未知的測試：{unknown}，可用：{', '.join(ALL_TESTS)}")
        return 2

    srv = Server(args.base_url, args.timeout)
    print(f"連線到 {srv.base} …", flush=True)
    props = wait_ready(srv)
    if props is None:
        print(f"連不到 llama-server（{srv.base}）。請先執行 scripts\\start_server.ps1，"
              "等它顯示 server is listening 之後再跑這支腳本。")
        return 2
    print(f"模型：{Path(str(props.get('model_path') or '?')).name}\n", flush=True)

    results: dict[str, dict] = {}
    for i, name in enumerate(names, 1):
        title, fn = TESTS[name]
        print(f"[{i}/{len(names)}] {title} …", flush=True)
        try:
            r = fn(srv)
        except Exception as e:  # 單項測試出錯不影響其他項目
            r = {"ok": False, "detail": f"程式錯誤：{type(e).__name__}: {e}"}
        results[name] = r
        tag = "通過" if r.get("ok") else "失敗"
        print(f"      [{tag}] {r.get('detail', '')}", flush=True)

    verdict = summarize(results)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^\w.-]+", "_", args.label)
    report_path = out_dir / f"bench_{safe_label}_{datetime.now():%Y%m%d-%H%M%S}.json"
    report = {
        "label": args.label,
        "time": datetime.now().isoformat(timespec="seconds"),
        "base_url": srv.base,
        "server": {k: props.get(k) for k in ("model_path", "build_info", "modalities", "chat_template_caps")},
        "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"),
        "verdict": verdict,
        "results": results,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_verdict(verdict, props, report_path)
    return 0 if all(r.get("ok") for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
