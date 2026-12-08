"""用真的模型試對話協調 Agent：需求轉條件＋對話工具（不用排課，幾十秒就跑完）。

    .\\.venv\\Scripts\\python.exe scripts\\try_coordinator.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner import db, demo  # noqa: E402
from planner.agents.coordinator import Coordinator, course_resolver  # noqa: E402
from planner.config import load_config, school_credit_limits  # noqa: E402
from planner.llm import LLMClient  # noqa: E402
from planner.models import Persona, PlanSet  # noqa: E402
from planner.tools.candidates import build_candidates_from_db  # noqa: E402
from planner.tools.checker import build_check_context  # noqa: E402
from planner.tools.gap import compute_gaps_from_db  # noqa: E402
from planner.tools.plan_tools import PlanView  # noqa: E402
from planner.ui.labels import constraint_label  # noqa: E402

SENTENCES = [
    "週五要打工不能排課，早八不想上，想多修 AI 相關的課，這學期 16 到 20 學分",
    "週三下午想空出來，一定要修機器學習導論，不想修資料庫系統",
    "一週最多上四天，早上不要太早",
    "隨便排就好",
]
QUESTIONS = ["人因工程什麼時候上課？", "比較方案 A 和 C", "方案 A 的機器學習導論如果沒抽到可以換什麼？",
             "週三下午想空出來，幫我重排"]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    cfg = load_config()
    conn = db.connect(":memory:")
    demo.seed_demo(conn)
    coord = Coordinator.from_config(LLMClient.from_config(cfg), cfg, resolve=course_resolver(conn, "11520"))
    print("== 需求轉條件 ==")
    for text in SENTENCES:
        t0 = time.perf_counter()
        out = coord.parse(text)
        print(f"\n「{text}」（{time.perf_counter() - t0:.0f} 秒）")
        for c in out.constraints:
            print(f"  - {constraint_label(c)}（{'一定' if c.hard else '盡量'}）  ← {c.source_text}")
        if out.question:
            print(f"  反問：{out.question}")
        for n in out.notes:
            print(f"  ！{n}")

    print("\n== 對話（測試人物 P2 的假方案）==")
    persona = Persona.model_validate_json(next((ROOT / "eval" / "personas").glob("p2_*.json")).read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT))
    from tests.test_pipeline import GOOD
    p, cons = persona.profile, persona.constraints
    lo, hi = school_credit_limits(cfg, p.degree, p.year_level())
    pool = build_candidates_from_db(conn, p, cons, compute_gaps_from_db(conn, p), repeatable_subjects=demo.REPEATABLE)
    ctx = build_check_context(conn, p, cons, school_min=lo, school_max=hi, candidates=pool.candidates,
                              repeatable_subjects=demo.REPEATABLE)
    view = PlanView(PlanSet.model_validate_json(GOOD), pool.candidates, list(cons), None, ctx)
    history: list[dict] = []
    for q in QUESTIONS:
        t0 = time.perf_counter()
        reply = coord.chat(q, history, view)
        tools = "、".join(f"{t['tool']}({t['args']})" for t in reply.tool_log) or "沒有用工具"
        print(f"\n學生：{q}（{time.perf_counter() - t0:.0f} 秒）\n  工具：{tools}\n  助理：{reply.text}")
        if reply.replan:
            print("  → 要求重排；新條件：" + "；".join(constraint_label(c) for c in reply.constraints))
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": reply.text}]
    return 0


if __name__ == "__main__":
    sys.exit(main())
