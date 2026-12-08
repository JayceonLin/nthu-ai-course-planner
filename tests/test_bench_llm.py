"""用假的 llama-server 跑過整支 scripts/bench_llm.py，確保真的接上模型時不會因為程式錯誤中斷。

假伺服器有幾種模式，模擬 llama.cpp 可能出現的狀況：
    good                    一切正常
    grammar_kills_thinking  開 JSON schema 時 thinking 消失
    bad_json_with_thinking  thinking + JSON schema 同時用時輸出壞掉的 JSON
    kwargs_ignored          chat_template_kwargs 關不掉 thinking，只有 reasoning_effort 有效
"""

import importlib.util
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.sample_data import DM, ML_TUE, OPT, OR_, PROG, PROJ, STATS

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("bench_llm", ROOT / "scripts" / "bench_llm.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

# 符合測試情境（週五不排課、9–15 學分）的三個合法方案
VALID_PLANS = {"plans": [
    {"plan_id": "A", "course_ids": [OR_, STATS, OPT, DM],
     "reasons": [{"course_id": OR_, "reason": "系必修"}], "tradeoff": "必修優先"},
    {"plan_id": "B", "course_ids": [ML_TUE, STATS, OPT, PROJ],
     "reasons": [{"course_id": ML_TUE, "reason": "興趣"}], "tradeoff": "偏向 AI"},
    {"plan_id": "C", "course_ids": [OR_, DM, PROG, PROJ],
     "reasons": [{"course_id": PROG, "reason": "補程式能力"}], "tradeoff": "偏向資訊"},
]}


class FakeLlama(BaseHTTPRequestHandler):
    mode = "good"

    def log_message(self, *args):  # 不要把請求紀錄印到測試輸出
        pass

    def _send(self, code: int, obj) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/props":
            self._send(200, {"model_path": "C:/models/fake-35B.gguf", "build_info": "b0000-fake",
                             "modalities": {"vision": False}, "default_generation_settings": {"n_ctx": 32768}})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        mode = type(self).mode
        thinking = body.get("chat_template_kwargs", {}).get("enable_thinking", True)
        if mode == "kwargs_ignored":
            thinking = body.get("reasoning_effort") != "none"
        elif body.get("reasoning_effort") == "none":
            thinking = False
        reasoning = "先看學生的限制，再挑課。" if thinking else ""
        msg = {"role": "assistant", "content": "", "reasoning_content": reasoning}

        if body.get("tools"):
            msg["tool_calls"] = [{"id": "call_1", "type": "function", "function": {
                "name": "update_constraints",
                "arguments": json.dumps({"kind": "avoid_slots", "hard": True, "params": {"slots": "F5F6F7F8"},
                                         "source_text": "我週五下午要打工"}, ensure_ascii=False)}}]
        elif body.get("response_format"):
            msg["content"] = json.dumps(VALID_PLANS, ensure_ascii=False)
            if thinking and mode == "grammar_kills_thinking":
                msg["reasoning_content"] = ""
            if thinking and mode == "bad_json_with_thinking":
                msg["content"] = '{"plans": [{"plan_id": "A", "course_ids": ['
        else:
            msg["content"] = "方案 A：作業研究、工程統計……" if thinking else "週二第 3、4 節。"

        self._send(200, {
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500},
            "timings": {"prompt_n": 1200, "prompt_per_second": 450.0, "predicted_n": 300,
                        "predicted_per_second": 21.5},
        })


@pytest.fixture
def fake_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    FakeLlama.mode = "good"


def run(url, tmp_path, *extra):
    code = bench.main(["--base-url", url, "--label", "fake", "--out-dir", str(tmp_path), *extra])
    report = json.loads(next(tmp_path.glob("bench_fake_*.json")).read_text(encoding="utf-8"))
    return code, report


def test_all_good(fake_server, tmp_path, capsys):
    code, report = run(fake_server, tmp_path)
    assert code == 0
    assert all(r["ok"] for r in report["results"].values()), report["results"]
    v = report["verdict"]
    assert v["scheduler_call_mode"] == "one_stage"
    assert v["thinking_off_method"] == "chat_template_kwargs"
    assert v["gen_tps"] == 21.5 and v["prompt_tps"] == 450.0
    assert v["first_try_violations"] == {}
    assert report["results"]["tool_call"]["semantic_match"] is True
    out = capsys.readouterr().out
    assert "一段式" in out and "fake-35B.gguf" in out


def test_grammar_kills_thinking_falls_back_to_two_stage(fake_server, tmp_path):
    FakeLlama.mode = "grammar_kills_thinking"
    code, report = run(fake_server, tmp_path)
    assert code == 1
    assert report["results"]["json_thinking"]["ok"] is False
    assert "thinking 失效" in report["results"]["json_thinking"]["detail"]
    assert report["verdict"]["scheduler_call_mode"] == "two_stage"


def test_bad_json_with_thinking(fake_server, tmp_path):
    FakeLlama.mode = "bad_json_with_thinking"
    code, report = run(fake_server, tmp_path)
    assert report["results"]["json_thinking"]["valid"] is False
    assert report["results"]["json_plain"]["ok"] is True
    assert report["verdict"]["scheduler_call_mode"] == "two_stage"


def test_thinking_off_via_reasoning_effort(fake_server, tmp_path):
    FakeLlama.mode = "kwargs_ignored"
    code, report = run(fake_server, tmp_path, "--tests", "thinking")
    assert report["verdict"]["thinking_off_method"] == "reasoning_effort"


def test_quick_mode(fake_server, tmp_path):
    code, report = run(fake_server, tmp_path, "--quick")
    assert code == 0
    assert list(report["results"]) == list(bench.QUICK_TESTS)


def test_server_not_running(tmp_path, capsys):
    with socket.socket() as s:  # 找一個沒人用的 port
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    code = bench.main(["--base-url", f"http://127.0.0.1:{port}", "--out-dir", str(tmp_path)])
    assert code == 2
    assert "start_server.ps1" in capsys.readouterr().out


def test_evaluate_planset_catches_violations():
    bad = {"plans": [{**p, "course_ids": [OR_, ML_TUE, STATS]} if p["plan_id"] == "A" else p
                     for p in VALID_PLANS["plans"]]}
    ev = bench.evaluate_planset("```json\n" + json.dumps(bad) + "\n```")
    assert ev["valid"] is True
    assert ev["violations"] == {"TIME_CONFLICT": 1}


def test_long_prompt_has_60_courses():
    text = bench.long_prompt_messages()[1]["content"]
    assert text.count("11520IEEM") == 60
