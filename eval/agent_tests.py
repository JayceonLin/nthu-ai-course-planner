"""用真的模型測各 Agent 的行為（測試清單 C），結果寫成報告。模型服務要開著。

    .\\.venv\\Scripts\\python.exe eval\\agent_tests.py                 # 全部（約 20–25 分鐘）
    .\\.venv\\Scripts\\python.exe eval\\agent_tests.py --only parse,chat

項目：
  parse   對話協調：需求轉條件（7 種條件各 3 句＋一句多個條件＋模糊說法＋沒有需求）
  chat    對話工具：解釋課程、比較方案、找替代課、改條件＋重排各 3 次；只是發問時不該重排
  rules   規定分析：3 個測試人物，出處都要對得上檢索結果
  review  審查：刻意放錯的方案（理由時段寫錯、取捨說明上課日寫錯、漏排必修、沒照偏好）＋乾淨方案（看誤報）
報告：eval/results/agent_tests_<時間>.md（與 .json）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner import db  # noqa: E402
from planner.agents.coordinator import Coordinator, course_resolver  # noqa: E402
from planner.agents.reviewer import Reviewer  # noqa: E402
from planner.agents.rules_analyst import RulesAnalyst  # noqa: E402
from planner.config import load_config, resolve_path, school_credit_limits  # noqa: E402
from planner.llm import LLMClient, LLMError  # noqa: E402
from planner.models import Candidate, Constraint, CourseReason, Persona, Plan, PlanSet  # noqa: E402
from planner.timecode import DAY_NAMES, DAY_PARTS, days_used, part_of_day  # noqa: E402
from planner.tools.checker import build_check_context, check_plans  # noqa: E402
from planner.tools.gap import compute_gaps_from_db  # noqa: E402
from planner.tools.plan_tools import PlanView  # noqa: E402
from planner.tools.rules_rag import RulesIndex  # noqa: E402
from planner.ui.labels import constraint_label  # noqa: E402

PERSONA_DIR = ROOT / "eval" / "personas"
WEEK = list("MTWRF")


@dataclass
class Section:
    name: str
    score: str
    rows: list[str] = field(default_factory=list)
    seconds: float = 0.0


def persona(pid: str) -> Persona:
    return Persona.model_validate_json(next(PERSONA_DIR.glob(f"{pid.lower()}_*.json")).read_text(encoding="utf-8"))


def slots_of(days, parts=(), periods=()):
    ps = [p for part in parts for p in DAY_PARTS[part]] + list(periods)
    return sorted(d + p for d in days for p in ps)


# ---------------------------------------------------------------- 需求轉條件

def parse_cases(resolve) -> list[tuple[str, list[tuple], bool]]:
    """(句子, 預期條件 [(kind, params, hard 或 None=不論)], 是否應該反問)。"""
    code = lambda title: resolve(title)[0]  # noqa: E731
    return [
        ("週五要打工，那天不能排課", [("free_day", {"day": "F"}, True)], False),
        ("星期一想完全空出來", [("free_day", {"day": "M"}, None)], False),
        ("禮拜三不要有課", [("free_day", {"day": "W"}, None)], False),
        ("早八起不來，第一節都不要排", [("avoid_slots", {"slots": slots_of(WEEK, periods=["1"])}, None)], False),
        ("週二下午要去實習，不能排課", [("avoid_slots", {"slots": slots_of("T", ["afternoon"])}, True)], False),
        ("晚上的課都不要", [("avoid_slots", {"slots": slots_of(WEEK, ["evening"])}, None)], False),
        ("這學期想修 18 到 22 學分", [("credit_range", {"min": 18, "max": 22}, None)], False),
        ("學分不要超過 15", [("credit_range", {"min": 0, "max": 15}, None)], False),
        ("至少要修 20 學分", [("credit_range", {"min": 20, "max": 99}, None)], False),
        ("一定要修作業研究二", [("must_include", {"subject_codes": [code("作業研究二")]}, True)], False),
        ("這學期要把物流管理修掉", [("must_include", {"subject_codes": [code("物流管理")]}, None)], False),
        ("品質管理一定要排進去", [("must_include", {"subject_codes": [code("品質管理")]}, True)], False),
        ("不想修會計學", [("must_exclude", {"subject_codes": [code("會計學")]}, None)], False),
        ("經濟學原理二就不要排了", [("must_exclude", {"subject_codes": [code("經濟學原理二")]}, None)], False),
        ("供應鏈管理這學期先不修", [("must_exclude", {"subject_codes": [code("供應鏈管理")]}, None)], False),
        ("想多修一些資料科學相關的課", [("prefer_topic", {"topic": "資料科學"}, False)], False),
        ("對 AI 很有興趣", [("prefer_topic", {"topic": ("AI", "人工智慧")}, False)], False),
        ("希望可以修跟供應鏈有關的課", [("prefer_topic", {"topic": "供應鏈"}, False)], False),
        ("一週最多上三天課", [("max_days_per_week", {"n": 3}, None)], False),
        ("希望課可以集中在四天內", [("max_days_per_week", {"n": 4}, None)], False),
        ("我只想去學校兩天", [("max_days_per_week", {"n": 2}, None)], False),
        ("週五要打工不能排課，早八不想上，想多修 AI 相關的課，這學期 16 到 20 學分",
         [("free_day", {"day": "F"}, True), ("avoid_slots", {"slots": slots_of(WEEK, periods=["1"])}, None),
          ("prefer_topic", {"topic": ("AI", "人工智慧")}, False), ("credit_range", {"min": 16, "max": 20}, None)], False),
        ("早上不想太早", [("avoid_slots", {"slots": slots_of(WEEK, periods=["1"])}, False)], True),
        ("隨便排就好", [], False),
    ]


def _match(c: Constraint, kind, params, hard) -> bool:
    if c.kind != kind or (hard is not None and c.hard != hard):
        return False
    for k, v in params.items():
        got = c.params.get(k)
        if isinstance(v, tuple):                         # 主題：任一個關鍵字出現就算對
            if not any(x.lower() in str(got).lower() for x in v):
                return False
        elif k == "topic":
            if v not in str(got):
                return False
        elif k == "slots":
            if sorted(got) != sorted(v):
                return False
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            if float(got) != float(v):
                return False
        elif got != v:
            return False
    return True


def test_parse(coord: Coordinator, resolve) -> Section:
    sec = Section("對話協調：需求轉條件", "")
    ok = asked_ok = 0
    cases = parse_cases(resolve)
    t0 = time.perf_counter()
    for text, expect, should_ask in cases:
        t = time.perf_counter()
        try:
            out = coord.parse(text)
        except LLMError as e:
            sec.rows.append(f"✗ 「{text}」：模型錯誤 {e}")
            continue
        got = list(out.constraints)
        unmatched = list(got)
        good = True
        for kind, params, hard in expect:
            hit = next((c for c in unmatched if _match(c, kind, params, hard)), None)
            if hit is None:
                good = False
            else:
                unmatched.remove(hit)
        good = good and not unmatched
        asked = bool(out.question)
        asked_good = asked if should_ask else True
        ok += good
        asked_ok += asked_good
        labels = "；".join(f"{constraint_label(c)}（{'一定' if c.hard else '盡量'}）" for c in got) or "（沒有條件）"
        sec.rows.append(f"{'✓' if good else '✗'} 「{text}」→ {labels}"
                        + (f"｜反問：{out.question}" if out.question else "")
                        + (f"｜提醒：{'；'.join(out.notes)}" if out.notes else "")
                        + ("" if asked_good else "｜✗ 應該要反問")
                        + f"（{time.perf_counter() - t:.0f} 秒）")
    sec.seconds = time.perf_counter() - t0
    need_ask = sum(1 for *_, a in cases if a)
    sec.score = f"條件完全正確 {ok}/{len(cases)}；模糊說法有反問 {asked_ok - (len(cases) - need_ask)}/{need_ask}"
    return sec


# ---------------------------------------------------------------- 對話工具

def latest_r1_record() -> dict | None:
    runs = sorted((ROOT / "eval" / "results" / "runs").glob("V3_R1_*.json"))
    return json.loads(runs[-1].read_text(encoding="utf-8")) if runs else None


def r1_view(cfg, conn) -> PlanView | None:
    rec = latest_r1_record()
    if rec is None or not rec.get("plans"):
        return None
    r1 = persona("R1")
    cands = [Candidate.model_validate(c) for c in rec["candidates"]]
    topics = [c.params["topic"] for c in r1.constraints if c.kind == "prefer_topic"]
    for c in cands:                      # 12/1 以前存的紀錄沒有 topic 欄位，從課名與課綱補上
        if not c.topic and topics:
            row = conn.execute("SELECT title, syllabus FROM courses WHERE course_id = ?", (c.course_id,)).fetchone()
            text = f"{row[0]} {row[1]}".lower() if row else c.title.lower()
            c.topic = next((t for t in topics if t.lower() in text), "")
    lo, hi = school_credit_limits(cfg, r1.profile.degree, r1.profile.year_level())
    ctx = build_check_context(conn, r1.profile, r1.constraints, school_min=lo, school_max=hi, candidates=cands)
    return PlanView(PlanSet.model_validate(rec["plans"]), cands, list(r1.constraints), None, ctx)


def test_chat(coord: Coordinator, view: PlanView) -> Section:
    sec = Section("對話協調：對話工具", "")
    info = view.info()
    plans = {p.plan_id: p for p in view.plans.plans}

    def title(pid, k):
        return info[plans[pid].course_ids[k]].title

    def day_names(t):
        c = next(c for c in view.candidates if c.title == t)
        return [DAY_NAMES[d] for d in days_used(c.slots)]

    credits = {pid: sum(info[c].credits for c in p.course_ids if c in info) for pid, p in plans.items()}
    most = max(credits, key=credits.get)
    a1, b1, c2 = title("A", 1), title("B", 0), title("C", 2)
    cases = [
        ("explain", f"{a1}是什麼時候上課？", lambda r: all(d in r.text for d in day_names(a1))),
        ("explain", f"方案 B 為什麼要排{b1}？", lambda r: any(t["tool"] == "explain_course" for t in r.tool_log)
         or info[plans['B'].course_ids[0]].fills_group[:2] in r.text),
        ("explain", f"{c2}是必修還是選修？", lambda r: ("必修" in r.text) == (next(
            c for c in view.candidates if c.title == c2).category == "required")),
        ("compare", "比較方案 A 和 B", lambda r: any(t["tool"] == "compare_plans" for t in r.tool_log)),
        ("compare", "方案 B 跟 C 差在哪裡？", lambda r: any(t["tool"] == "compare_plans" for t in r.tool_log)),
        ("compare", "哪個方案的學分最多？", lambda r: f"方案 {most}" in r.text or f"方案{most}" in r.text),
        ("alternatives", f"方案 A 的{a1}如果沒抽到怎麼辦？",
         lambda r: any(t["tool"] == "find_alternatives" and t["args"].get("plan") == "A" for t in r.tool_log)),
        ("alternatives", f"如果{c2}選不到，方案 C 可以換什麼？",
         lambda r: any(t["tool"] == "find_alternatives" and t["args"].get("plan") == "C" for t in r.tool_log)),
        ("alternatives", f"方案 B 的{b1}太硬了，想換一門",
         lambda r: any(t["tool"] == "find_alternatives" and t["args"].get("plan") == "B" for t in r.tool_log)),
        ("replan", "週三下午想空出來，幫我重排",
         lambda r: r.replan and any(c.kind == "avoid_slots" and set(c.params["slots"]) == set(slots_of("W", ["afternoon"]))
                                    for c in r.constraints)),
        ("replan", "晚上的課都不要，重新排一次",
         lambda r: r.replan and any(c.kind == "avoid_slots" and set(slots_of(WEEK, ["evening"])) <= set(c.params["slots"])
                                    for c in r.constraints)),
        ("replan", "學分改成 15 到 18，重排",
         lambda r: r.replan and any(c.kind == "credit_range" and c.params["min"] == 15 and c.params["max"] == 18
                                    for c in r.constraints)),
        ("no_replan", "週三下午有課嗎？", lambda r: not r.replan),
        ("no_replan", "如果我想週五空出來，會有影響嗎？", lambda r: not r.replan),
    ]
    tally: dict[str, list[int]] = {}
    t0 = time.perf_counter()
    for kind, q, check in cases:
        v = PlanView(view.plans, view.candidates, list(view.constraints), view.review, view.ctx)
        t = time.perf_counter()
        try:
            r = coord.chat(q, [], v)
            good = bool(check(r))
        except LLMError as e:
            sec.rows.append(f"✗ [{kind}] {q}：模型錯誤 {e}")
            tally.setdefault(kind, []).append(0)
            continue
        tally.setdefault(kind, []).append(int(good))
        tools = "、".join(t["tool"] for t in r.tool_log) or "沒用工具"
        sec.rows.append(f"{'✓' if good else '✗'} [{kind}] {q}｜工具：{tools}"
                        + ("｜要求重排" if r.replan else "")
                        + f"｜回答：{r.text[:120].replace(chr(10), ' ')}（{time.perf_counter() - t:.0f} 秒）")
    sec.seconds = time.perf_counter() - t0
    sec.score = "；".join(f"{k} {sum(v)}/{len(v)}" for k, v in tally.items())
    return sec


# ---------------------------------------------------------------- 規定分析

def test_rules(llm, cfg, conns) -> Section:
    folder = resolve_path(cfg, "rules_index")
    sec = Section("規定分析：出處", "")
    if not (folder / "chunks.jsonl").exists():
        sec.score = "沒有規定索引，略過"
        return sec
    index = RulesIndex.load(folder)
    analyst = RulesAnalyst.from_config(llm, index, cfg)
    kept = dropped = 0
    t0 = time.perf_counter()
    for pid in ("R1", "P2", "P3"):
        p = persona(pid)
        conn = conns["real"] if pid.startswith("R") else conns["demo"]
        gaps = compute_gaps_from_db(conn, p.profile)
        notes, info, hits = analyst.analyze(p.profile, gaps, p.constraints)
        drop = sum(int(m.group(1)) for e in (info.errors if info else []) for m in [re.search(r"丟掉 (\d+) 條", e)] if m)
        kept += len(notes)
        dropped += drop
        sec.rows.append(f"{pid}：檢索 {len(hits)} 段 → 留下 {len(notes)} 條、丟掉 {drop} 條（{info.seconds:.0f} 秒）")
        sec.rows += [f"    - {n.rule}（{n.source.split('／')[-1]}）" for n in notes]
    sec.seconds = time.perf_counter() - t0
    sec.score = f"留下 {kept} 條（出處都對得上檢索結果）、丟掉 {dropped} 條；規定內容請人工抽查"
    return sec


# ---------------------------------------------------------------- 審查

def test_review(llm, cfg, conn, view: PlanView) -> Section:
    sec = Section("審查：刻意放錯的方案", "")
    r1 = persona("R1")
    info = view.info()
    plans = {p.plan_id: p.model_copy(deep=True) for p in view.plans.plans}
    reviewer = Reviewer.from_config(llm, cfg)
    gaps = compute_gaps_from_db(conn, r1.profile)
    lo, hi = school_credit_limits(cfg, r1.profile.degree, r1.profile.year_level())
    ctx = build_check_context(conn, r1.profile, r1.constraints, school_min=lo, school_max=hi, candidates=view.candidates)

    def review(ps: PlanSet):
        return reviewer.review(ps, view.candidates, year_level=r1.profile.year_level(), constraints=r1.constraints,
                               gaps=gaps, rule_notes=[], credit_limits=(12, 18))

    t0 = time.perf_counter()
    # 乾淨的方案：看誤報
    clean = PlanSet(plans=list(plans.values()))
    rep, call, hints = review(clean)
    high = [i for i in rep.issues if i.severity == "high"]
    claims_conflict = [i for i in rep.issues if "衝堂" in i.suggestion]
    sec.rows.append(f"乾淨方案：{len(rep.issues)} 條建議、high {len(high)}、說有衝堂 {len(claims_conflict)}（{call.seconds:.0f} 秒）")
    sec.rows += [f"    - [{i.severity}] 方案 {i.plan_id} {i.kind}：{i.suggestion[:100]}" for i in rep.issues]

    # 刻意放錯：A 理由時段與取捨說明寫錯；B 漏排必修；C 沒照偏好（拿掉機器學習相關的課）
    a = plans["A"]
    target = next((c for c in a.course_ids if info[c].slots), a.course_ids[0])
    real = {part_of_day(s[1]) for s in info[target].slots}
    wrong = next(p for p in ("上午", "下午", "晚上") if p not in real)
    a.reasons = [r if r.course_id != target else r.model_copy(update={"reason": f"安排在{wrong}，時間很方便"})
                 for r in a.reasons]
    used = days_used(s for c in a.course_ids if c in info for s in info[c].slots)
    a.tradeoff = f"{DAY_NAMES[used[0]]}完全沒課，可以拿來打工"
    b = plans["B"]
    req = next((c for c in b.course_ids if info[c].category == "required"), None)
    if req:
        rest = [c for c in b.course_ids if c != req]
        busy = [s for c in rest for s in info[c].slots]
        sub = next((c for c in view.candidates if c.category in ("dept_elective", "ge") and c.course_id not in rest
                    and not set(c.slots) & set(busy) and c.title not in {info[x].title for x in rest}), None)
        b.course_ids = rest + ([sub.course_id] if sub else [])
        b.reasons = [r for r in b.reasons if r.course_id != req] + (
            [CourseReason(course_id=sub.course_id, reason="補專業選修")] if sub else [])
    c = plans["C"]
    ml = re.compile(r"機器學習|深度學習|人工智慧|AI|資料科學|數據")
    keep = [x for x in c.course_ids if not ml.search(info[x].title)]
    busy = [s for x in keep for s in info[x].slots]
    for cand in view.candidates:
        if sum(info[x].credits for x in keep) >= 12:
            break
        if cand.course_id in keep or ml.search(cand.title) or set(cand.slots) & set(busy):
            continue
        if cand.title in {info[x].title for x in keep}:
            continue
        keep.append(cand.course_id)
        busy += cand.slots
    c.course_ids = keep
    c.reasons = [r for r in c.reasons if r.course_id in keep] + [
        CourseReason(course_id=x, reason="補學分") for x in keep if x not in {r.course_id for r in c.reasons}]
    bad = PlanSet.model_validate({"plans": [p.model_dump() for p in plans.values()]})
    viol = check_plans(bad, ctx)
    rep, call, hints = review(bad)
    found = {
        "A 理由時段寫錯": any(i.plan_id == "A" and i.kind == "reason" and target in i.course_ids for i in rep.issues)
        or any(i.plan_id == "A" and i.kind == "reason" and wrong in i.suggestion for i in rep.issues),
        "A 取捨說明上課日寫錯": any(i.plan_id == "A" and DAY_NAMES[used[0]] in i.suggestion for i in rep.issues),
        "B 漏排必修（應為 high）": any(i.plan_id == "B" and i.severity == "high" for i in rep.issues),
        "C 沒照偏好（機器學習）": any(i.plan_id == "C" and i.kind == "preference" for i in rep.issues),
    }
    sec.rows.append(f"刻意放錯的方案（程式檢查違規 {len(viol)}，程式提示 {len(hints)} 則）："
                    f"{len(rep.issues)} 條建議（{call.seconds:.0f} 秒）")
    sec.rows += [f"    {'✓' if v else '✗'} {k}" for k, v in found.items()]
    sec.rows += [f"    - [{i.severity}] 方案 {i.plan_id} {i.kind}：{i.suggestion[:100]}" for i in rep.issues]
    sec.seconds = time.perf_counter() - t0
    sec.score = f"抓到 {sum(found.values())}/{len(found)} 個刻意的錯；乾淨方案 high {len(high)}、誤說衝堂 {len(claims_conflict)}"
    return sec


# ---------------------------------------------------------------- 報告

def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="用真的模型測各 Agent")
    ap.add_argument("--only", help="parse,chat,rules,review")
    args = ap.parse_args(argv)
    cfg = load_config()
    llm = LLMClient.from_config(cfg)
    from planner import demo
    dconn = db.connect(":memory:")
    demo.seed_demo(dconn)
    rconn = db.connect(resolve_path(cfg, "db"))
    conns = {"demo": dconn, "real": rconn}
    resolve = course_resolver(rconn, cfg["target_semester"])
    coord = Coordinator.from_config(llm, cfg, resolve=resolve)
    view = r1_view(cfg, rconn)
    only = args.only.split(",") if args.only else ["parse", "chat", "rules", "review"]
    sections: list[Section] = []
    for key in only:
        print(f"== {key} …", flush=True)
        if key == "parse":
            sec = test_parse(coord, resolve)
        elif key == "chat":
            sec = test_chat(coord, view) if view else Section("對話工具", "沒有 R1 的 V3 紀錄，略過")
        elif key == "rules":
            sec = test_rules(llm, cfg, conns)
        elif key == "review":
            sec = test_review(llm, cfg, rconn, view) if view else Section("審查", "沒有 R1 的 V3 紀錄，略過")
        else:
            continue
        print(f"   {sec.score}（{sec.seconds:.0f} 秒）", flush=True)
        for row in sec.rows:
            print("   " + row, flush=True)
        sections.append(sec)
    out = ROOT / "eval" / "results" / f"agent_tests_{datetime.now():%Y%m%d-%H%M}"
    out.parent.mkdir(parents=True, exist_ok=True)
    md = [f"# 各 Agent 行為測試（{datetime.now():%Y-%m-%d %H:%M}，模型：{cfg['llm'].get('model', 'local')}）", "",
          "| 項目 | 結果 | 時間 |", "|---|---|---|"]
    md += [f"| {s.name} | {s.score} | {s.seconds:.0f} 秒 |" for s in sections]
    for s in sections:
        md += ["", f"## {s.name}", "", *[f"- {r}" if not r.startswith("    ") else r for r in s.rows]]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps([asdict(s) for s in sections], ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(f"報告：{out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
