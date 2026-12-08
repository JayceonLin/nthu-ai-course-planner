"""不需要模型的驗證（測試清單 A5、B、E、F 的自動化部分），結果寫成報告。

    .\\.venv\\Scripts\\python.exe eval\\validate.py
    .\\.venv\\Scripts\\python.exe eval\\validate.py --marker <自己的學號>   # 隱私檢查：確認這些字串沒有出現在檔案裡

項目：
  B2 時間碼對真實開課資料        B3 程式檢查器 20 個案例（真實資料）   B5 候選課篩選（7 個測試人物）
  B7 規定檢索 15 題（關鍵字；有向量就一起比）
  E  錯誤處理與降級（伺服器沒開、逾時、JSON 一直錯、學分矛盾、指定課沒開、限制太多、學號格式、重疊採計）
  F  匯出（CSV、.ics）與存檔重播（模型關掉也能看結果）
  A5 Prompt 快取（從 V3 紀錄）     隱私（掃描 data/ 與 eval/）
報告：eval/results/validation_<時間>.md（與 .json）
"""

from __future__ import annotations

import argparse
import http.server
import json
import re
import socketserver
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner import db, demo  # noqa: E402
from planner.config import load_config, resolve_path, school_credit_limits  # noqa: E402
from planner.llm import LLMClient, LLMError  # noqa: E402
from planner.models import Constraint, Persona, Plan, PlanSet, StudentProfile, TakenCourse  # noqa: E402
from planner.prereq import unmet_groups  # noqa: E402
from planner.timecode import DAY_NAMES, DAYS, conflicts, days_used  # noqa: E402
from planner.tools.candidates import build_candidates_from_db  # noqa: E402
from planner.tools.checker import build_check_context, check_plan, check_plans  # noqa: E402
from planner.tools.gap import compute_gaps_from_db  # noqa: E402

PERSONA_DIR = ROOT / "eval" / "personas"


@dataclass
class Result:
    section: str
    name: str
    status: str                      # pass / fail / skip / info
    summary: str
    details: list[str] = field(default_factory=list)


def persona(pid: str) -> Persona:
    path = next(PERSONA_DIR.glob(f"{pid.lower()}_*.json"))
    return Persona.model_validate_json(path.read_text(encoding="utf-8"))


def real_conn(cfg):
    path = resolve_path(cfg, "db")
    return db.connect(path) if path.exists() and path.stat().st_size > 100_000 else None


def demo_conn():
    conn = db.connect(":memory:")
    demo.seed_demo(conn)
    return conn


# ---------------------------------------------------------------- B2 時間碼

def check_timecodes(cfg) -> Result:
    from planner import nthu_import
    raw = ROOT / "data" / "raw" / "courses"
    if not raw.exists() or not any(raw.glob("*.*")):
        return Result("B", "時間碼對真實開課資料", "skip", "沒有 data/raw/courses 原始檔")
    records = nthu_import.read_sources(raw)
    result = nthu_import.build(records)
    rep = result.report
    total = sum(rep.by_semester.values())
    bad = list(dict.fromkeys(rep.bad_timecodes))
    # 原始資料本身就錯（時間欄沒有任何星期代碼，例如只寫「3」或寫成教室名稱）→ 只能當作沒有固定時間
    source_errors = [(cid, code) for cid, code in bad if not re.search(f"[{DAYS}][1-9abcdn]", code)]
    real_bugs = [x for x in bad if x not in source_errors]
    details = [f"原始資料錯誤（當作沒有固定時間）：{cid} 的時間欄是 {code!r}" for cid, code in source_errors]
    details += [f"程式沒解析出來：{cid} {code!r}" for cid, code in real_bugs]
    status = "pass" if not real_bugs and not rep.bad_ids else "fail"
    return Result("B", "時間碼對真實開課資料", status,
                  f"{total} 門課（{len(rep.by_semester)} 個學期）：程式解析失敗 {len(real_bugs)}；"
                  f"原始資料本身錯誤 {len(source_errors)} 門（其中在要排的學期 "
                  f"{sum(cid.startswith(cfg['target_semester']) for cid, _ in source_errors)} 門）；"
                  f"科號格式不符 {len(rep.bad_ids)}",
                  details + [f"科號格式不符：{x}" for x in rep.bad_ids[:10]])


# ---------------------------------------------------------------- B3 程式檢查器

def check_checker_cases(cfg) -> Result:
    conn = real_conn(cfg)
    if conn is None:
        return Result("B", "程式檢查器 20 個案例", "skip", "沒有 data/courses.db")
    r1 = persona("R1")
    prof, cons = r1.profile, r1.constraints
    lo, hi = school_credit_limits(cfg, prof.degree, prof.year_level())
    ctx = build_check_context(conn, prof, cons, school_min=lo, school_max=hi)
    cat = ctx.catalog
    passed = prof.passed_subjects()
    prereqs = db.load_prerequisites(conn)
    repeatable = db.load_repeatable(conn)
    pool = build_candidates_from_db(conn, prof, cons, compute_gaps_from_db(conn, prof))

    def slots(ids):
        return [s for i in ids if i in cat for s in cat[i].slots]

    def credits(ids):
        return sum(cat[i].credits for i in ids if i in cat)

    # 基準方案：候選課依相關度貪婪挑不衝堂、不同科目，湊到 13–15 學分
    base: list[str] = []
    for c in sorted(pool.candidates, key=lambda c: -c.relevance):
        course = cat.get(c.course_id)
        if not course or not course.slots or conflicts(course.slots, slots(base)):
            continue
        if course.subject_code in {cat[i].subject_code for i in base}:
            continue
        if credits(base) + course.credits <= 15:
            base.append(c.course_id)
        if credits(base) >= 13:
            break
    base_subjects = {cat[i].subject_code for i in base}
    base_days = days_used(slots(base))

    def free_of(cid, ids):
        return not conflicts(cat[cid].slots, slots(ids))

    def fine_alone(cid):
        """這門課單獨看沒問題：本學期有開、沒修過、先修都過、不是方案裡的科目。"""
        c = cat[cid]
        return (c.subject_code not in passed and c.subject_code not in base_subjects and c.slots
                and not unmet_groups(c.subject_code, prereqs, passed, ctx.canon) and c.credits >= 2)

    cases: list[tuple[str, list[str], list[Constraint], set[str], object]] = []

    def add(name, ids, expect, constraints=None, profile_ctx=None):
        cases.append((name, ids, constraints if constraints is not None else cons, set(expect), profile_ctx))

    add("基準方案（候選課挑出、不衝堂）", base, [])
    clash = next((i for i in cat if fine_alone(i) and not free_of(i, base) and credits(base) + cat[i].credits <= 18), None)
    if clash:
        add(f"加一門衝堂的課 {cat[clash].title}", base + [clash], ["TIME_CONFLICT"])
    sections = [i for i in cat if cat[i].subject_code == cat[base[0]].subject_code and i != base[0]]
    sec = next((i for i in sections if free_of(i, base)), sections[0] if sections else None)
    if sec:
        expect = ["DUPLICATE_SUBJECT"] + ([] if free_of(sec, base) else ["TIME_CONFLICT"])
        add(f"同一科目放兩個班別（{cat[sec].title}）", base + [sec], expect)
    add("同一個科號列兩次", base + [base[0]], ["DUPLICATE_SUBJECT"])
    again = next((i for i in cat if cat[i].subject_code in passed and cat[i].subject_code not in repeatable
                  and cat[i].slots and free_of(i, base) and cat[i].subject_code != "IEEM3020"), None)
    if again:
        add(f"加已經及格的課 {cat[again].title}", base + [again], ["ALREADY_PASSED"])
    nopre = next((i for i in cat if cat[i].subject_code not in passed and cat[i].slots and free_of(i, base)
                  and unmet_groups(cat[i].subject_code, prereqs, passed, ctx.canon)
                  and credits(base) + cat[i].credits <= 18), None)
    if nopre:
        add(f"加先修沒過的課 {cat[nopre].title}", base + [nopre], ["PREREQ_MISSING"])
    add("不存在的科號", base + ["11520ZZZZ999900"], ["UNKNOWN_COURSE"])
    other = db.load_courses(conn, "11510")
    old = next((i for i in other if i not in cat), None)
    if old:
        add("別的學期的科號", base + [old], ["UNKNOWN_COURSE"])
    over = list(base)
    for i in cat:
        if credits(over) > 18:
            break
        if fine_alone(i) and free_of(i, over) and cat[i].subject_code not in {cat[x].subject_code for x in over}:
            over.append(i)
    add(f"學分超過 18（{credits(over):g} 學分）", over, ["CREDIT_OVER"])
    under = list(base)
    while credits(under) >= 12 and len(under) > 1:
        under.pop()
    add(f"學分低於 12（{credits(under):g} 學分）", under, ["CREDIT_UNDER"])
    day = base_days[0]
    hard = [c for c in cons if c.kind == "credit_range"]
    add(f"硬性：{DAY_NAMES[day]}不排課", base, ["HARD_CONSTRAINT"],
        hard + [Constraint(kind="free_day", hard=True, params={"day": day}, source_text="")])
    add("硬性：避開方案裡的一個時段", base, ["HARD_CONSTRAINT"],
        hard + [Constraint(kind="avoid_slots", hard=True, params={"slots": [slots(base)[0]]}, source_text="")])
    add("硬性：不修方案裡的一門", base, ["HARD_CONSTRAINT"],
        hard + [Constraint(kind="must_exclude", hard=True, params={"subject_codes": [cat[base[0]].subject_code]},
                           source_text="")])
    must = next((cat[i].subject_code for i in cat if fine_alone(i)), None)
    add("硬性：一定要修的課沒排", base, ["HARD_CONSTRAINT"],
        hard + [Constraint(kind="must_include", hard=True, params={"subject_codes": [must]}, source_text="")])
    add(f"硬性：一週最多 {len(base_days) - 1} 天", base, ["HARD_CONSTRAINT"],
        hard + [Constraint(kind="max_days_per_week", hard=True, params={"n": len(base_days) - 1}, source_text="")])
    add("同樣的條件改成軟性 → 不算違規", base, [],
        hard + [Constraint(kind="free_day", hard=False, params={"day": day}, source_text=""),
                Constraint(kind="max_days_per_week", hard=False, params={"n": 1}, source_text="")])
    retake = next((i for i in cat if cat[i].subject_code == "IEEM3020"), None)
    if retake:
        ids = base if retake in base else ([x for x in base if free_of(retake, [x])] + [retake])
        expect = ["CREDIT_UNDER"] if credits(ids) < 12 else []
        add("重修被當的作業研究二", ids, expect)
    a2 = next((i for i in cat if cat[i].subject_code == "MATH1020" and free_of(i, base)), None)
    b2 = next((i for i in cat if cat[i].subject_code == "MATH1040" and free_of(i, base)), None)
    if a2:
        add("修過微積分Ｂ二，加微積分Ａ二（Ａ可代替Ｂ，反過來不行）", base + [a2],
            ["CREDIT_OVER"] if credits(base + [a2]) > 18 else [])
    if b2:
        add("修過微積分Ｂ二，再加Ｂ二", base + [b2], ["ALREADY_PASSED"])
    cl = next((i for i in cat if cat[i].subject_code == "CL1020" and free_of(i, base)), None)
    if cl:
        add("修過大學中文 CL1010，加可互相抵免的 CL1020", base + [cl], ["ALREADY_PASSED"])
    rep_sub = next((i for i in cat if cat[i].subject_code in repeatable and cat[i].slots and free_of(i, base)
                    and credits(base) + cat[i].credits <= 18), None)
    if rep_sub:
        p2 = prof.model_copy(update={"taken": prof.taken + [TakenCourse(subject_code=cat[rep_sub].subject_code,
                                                                          title="", credits=2, grade="A", passed=True,
                                                                          semester="11410")]})
        add(f"可重複修的主題課 {cat[rep_sub].title}（之前修過）", base + [rep_sub], [], profile_ctx=p2)

    rows, ok = [], 0
    for name, ids, constraints, expect, p_ctx in cases:
        c = build_check_context(conn, p_ctx or prof, constraints, school_min=lo, school_max=hi)
        got = {v.code for v in check_plan(Plan(plan_id="A", course_ids=ids, reasons=[], tradeoff=""), c)}
        good = got == expect
        ok += good
        rows.append(f"{'✓' if good else '✗'} {name}：預期 {sorted(expect) or '無'}，實際 {sorted(got) or '無'}")
    # 方案之間太像
    other_plan = [i for i in pool.candidates if i.course_id not in base][:3]
    sim = PlanSet(plans=[Plan(plan_id="A", course_ids=base, reasons=[], tradeoff=""),
                         Plan(plan_id="B", course_ids=list(base), reasons=[], tradeoff=""),
                         Plan(plan_id="C", course_ids=[c.course_id for c in other_plan], reasons=[], tradeoff="")])
    got = {v.code for v in check_plans(sim, ctx) if v.plan_id in ("A", "B")}
    good = "PLANS_TOO_SIMILAR" in got
    ok += good
    rows.append(f"{'✓' if good else '✗'} 方案 A、B 完全一樣：預期含 PLANS_TOO_SIMILAR，實際 {sorted(got)}")
    total = len(cases) + 1
    return Result("B", "程式檢查器 20 個案例", "pass" if ok == total else "fail",
                  f"{ok}/{total} 個案例和預期一致（R1 真實資料，基準方案 {credits(base):g} 學分）", rows)


# ---------------------------------------------------------------- B5 候選課

def check_candidates(cfg) -> Result:
    rows, bad = [], 0
    dconn, rconn = demo_conn(), real_conn(cfg)
    for path in sorted(PERSONA_DIR.glob("*.json")):
        p = Persona.model_validate_json(path.read_text(encoding="utf-8"))
        conn = rconn if p.id.startswith("R") else dconn
        if conn is None:
            continue
        rep = [] if p.id.startswith("R") else list(demo.REPEATABLE)
        gaps = compute_gaps_from_db(conn, p.profile)
        pool = build_candidates_from_db(conn, p.profile, p.constraints, gaps, repeatable_subjects=rep)
        cat = db.load_courses(conn, p.profile.target_semester)
        ids = {c.course_id for c in pool.candidates}
        subjects = {cat[i].subject_code for i in ids if i in cat}
        problems = []
        # 必修缺口：本學期有開、沒被硬性限制擋掉的，都要在候選裡
        for g in gaps:
            if g.group_id.startswith("REQ") or "必修" in g.name:
                for s in g.missing_subjects:
                    offered = [i for i, c in cat.items() if c.subject_code == s]
                    if offered and s not in subjects and not any(s in n for n in pool.notes):
                        problems.append(f"必修 {s} 有開但不在候選、也沒有說明")
        for c in pool.candidates:
            course = cat.get(c.course_id)
            for k in p.constraints:
                if not k.hard or course is None:
                    continue
                if k.kind == "free_day" and any(s[0] == k.params["day"] for s in course.slots):
                    problems.append(f"{course.title} 違反「{k.params['day']} 不排課」")
                if k.kind == "avoid_slots" and set(course.slots) & set(k.params["slots"]):
                    problems.append(f"{course.title} 排在要避開的時段")
                if k.kind == "must_exclude" and course.subject_code in k.params["subject_codes"]:
                    problems.append(f"{course.title} 是學生說不修的課")
        n = len(pool.candidates)
        if p.id.startswith("R") and not 40 <= n <= 60:      # 真實資料應該接近上限 60；示範資料本來就只有幾十門課
            problems.append(f"候選 {n} 門，不在 40–60 之間")
        if problems:
            bad += 1
        rows.append(f"{'✓' if not problems else '✗'} {p.id}：候選 {n} 門（{pool.summary()}）"
                    + ("；" + "；".join(problems[:4]) if problems else "")
                    + (f"；提醒：{'；'.join(pool.notes)}" if pool.notes else ""))
    return Result("B", "候選課篩選", "pass" if not bad else "fail",
                  f"{len(rows)} 個測試人物：必修缺口都在候選內或有說明、沒有違反硬性限制的課", rows)


# ---------------------------------------------------------------- B7 規定檢索

RAG_QUESTIONS = [
    ("第四學年每學期最少要修幾學分？", [("學則", "第十二條")]),
    ("大一到大三每學期最多可以修幾學分？", [("學則", "第十二條")]),
    ("學分可以超修或少修嗎？要誰同意？", [("學則", "第十二條")]),
    ("成績要拿到多少才算及格？", [("學則", "第二十二條")]),
    ("已經及格的課可以再修一次嗎？", [("學則", "第二十二條")]),
    ("被當的學分超過一半會怎樣？", [("學則", "第二十八條")]),
    ("一學期只修九學分以下也會被二一嗎？", [("學則", "第二十九條")]),
    ("修業年限可以延長幾年？", [("學則", "第十七條")]),
    ("學士班畢業最少要修幾學分？", [("學則", "第十七條")]),
    ("可以選上課時間衝堂的兩門課嗎？", [("學則", "第十六條")]),
    ("休學最多可以休多久？", [("學則", "第三十八條")]),
    ("提前畢業的條件是什麼？", [("學則", "第四十九條")]),
    ("轉學生抵免學分要在什麼時候申請？", [("學生抵免學分辦法", "第二條")]),
    ("抵免多少學分可以提高年級？", [("學生抵免學分辦法", "第四條")]),
    ("學業平均成績 GPA 怎麼計算？", [("學則", "第二十七條"), ("學生成績作業要點", "四、")]),
]


def rag_scores(index, *, docs=None) -> tuple[int, int, list[str]]:
    top1 = top3 = 0
    rows = []
    for q, answers in RAG_QUESTIONS:
        hits = index.search(q, 3, doc_contains=docs)
        found = [i for i, h in enumerate(hits) if any(d in h.chunk.doc and h.chunk.article.startswith(a)
                                                       for d, a in answers)]
        top1 += bool(found and found[0] == 0)
        top3 += bool(found)
        got = "、".join(f"{h.chunk.doc.replace('國立清華大學', '')}{h.chunk.article}" for h in hits)
        rows.append(f"{'✓' if found and found[0] == 0 else ('△' if found else '✗')} {q} → {got}")
    return top1, top3, rows


def check_rag(cfg, use_vectors: bool) -> list[Result]:
    from planner.agents.rules_analyst import GENERAL_DOCS
    from planner.tools.rules_rag import RulesIndex
    folder = resolve_path(cfg, "rules_index")
    if not (folder / "chunks.jsonl").exists():
        return [Result("B", "規定檢索", "skip", "沒有 data/rules_index")]
    out = []
    kw = RulesIndex.load(folder, use_vectors=False)
    for label, docs in (("全部辦法", None), ("一般學生常用辦法（規定分析實際用的範圍）", GENERAL_DOCS)):
        t1, t3, rows = rag_scores(kw, docs=docs)
        n = len(RAG_QUESTIONS)
        out.append(Result("B", f"規定檢索：關鍵字，{label}", "info",
                          f"第 1 名命中 {t1}/{n}、前 3 名命中 {t3}/{n}", rows))
    if use_vectors:
        try:
            loaded = RulesIndex.load(folder)
            t0 = time.perf_counter()
            vec = loaded if loaded.has_vectors else RulesIndex.build(kw.chunks, use_vectors=True)
            build_s = time.perf_counter() - t0
        except Exception as e:                                    # 沒裝 sentence-transformers
            out.append(Result("B", "規定檢索：關鍵字＋向量", "skip", f"無法建向量：{e}"))
        else:
            if vec.has_vectors:
                for label, docs in (("全部辦法", None), ("一般學生常用辦法", GENERAL_DOCS)):
                    t1, t3, rows = rag_scores(vec, docs=docs)
                    n = len(RAG_QUESTIONS)
                    out.append(Result("B", f"規定檢索：關鍵字＋向量（bge-m3），{label}", "info",
                                      f"第 1 名命中 {t1}/{n}、前 3 名命中 {t3}/{n}（CPU 建 {len(kw.chunks)} 段向量 "
                                      f"{build_s:.0f} 秒）", rows))
    return out


# ---------------------------------------------------------------- E 錯誤處理

class _Handler(http.server.BaseHTTPRequestHandler):
    mode = "slow"

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.server.mode == "slow":
            time.sleep(5)
            body = b"{}"
        else:
            body = json.dumps({"choices": [{"message": {"content": "這不是 JSON {", "role": "assistant"},
                                            "finish_reason": "stop"}], "usage": {}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def log_message(self, *a):
        pass


def _serve(mode: str):
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler)
    srv.mode = mode
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def check_errors(cfg) -> Result:
    from planner.graph import GraphDeps, GraphOptions, run_graph
    from planner.models import PlanSet as PS
    rows, bad = [], 0

    def row(ok: bool, text: str):
        nonlocal bad
        bad += not ok
        rows.append(f"{'✓' if ok else '✗'} {text}")

    # 1. 伺服器沒開
    t0 = time.perf_counter()
    try:
        LLMClient("http://127.0.0.1:9", timeout=10).structured([{"role": "user", "content": "hi"}], PS, retries=0,
                                                                thinking=False, temperature=0)
        row(False, "伺服器沒開：竟然沒有報錯")
    except LLMError as e:
        row(time.perf_counter() - t0 < 5 and "start_server" in str(e),
            f"伺服器沒開：{time.perf_counter() - t0:.1f} 秒內報錯「{str(e)[:60]}…」")
    # 2. 逾時
    srv = _serve("slow")
    t0 = time.perf_counter()
    try:
        LLMClient(f"http://127.0.0.1:{srv.server_address[1]}", timeout=1).structured(
            [{"role": "user", "content": "hi"}], PS, retries=0, thinking=False, temperature=0)
        row(False, "逾時：沒有報錯")
    except LLMError as e:
        row(time.perf_counter() - t0 < 4, f"逾時（timeout 1 秒、伺服器 5 秒才回）：{time.perf_counter() - t0:.1f} 秒報錯，不會卡住")
    srv.shutdown()
    # 3. JSON 一直錯 → 流程回報錯誤，不會整個當掉
    srv = _serve("garbage")
    dconn = demo_conn()
    p2 = persona("P2")
    cfg2 = json.loads(json.dumps(cfg))
    deps = GraphDeps(conn=dconn, llm=LLMClient(f"http://127.0.0.1:{srv.server_address[1]}", timeout=10), cfg=cfg2,
                     options=GraphOptions.from_config(cfg2, confirm=False, enable_rules=False), log=lambda s: None,
                     repeatable_subjects=list(demo.REPEATABLE))
    r = run_graph(deps, p2.profile, p2.constraints)
    row(bool(r.get("error")) and not r.get("ok"), f"模型一直回壞掉的 JSON：流程結束並回報「{str(r.get('error'))[:50]}…」")
    srv.shutdown()

    def analyze_only(profile, constraints, conn=None, rep=None):
        d = GraphDeps(conn=conn or dconn, llm=LLMClient("http://127.0.0.1:9"), cfg=cfg2,
                      options=GraphOptions.from_config(cfg2, confirm=True, enable_rules=False), log=lambda s: None,
                      repeatable_subjects=list(demo.REPEATABLE) if rep is None else rep)
        payload = {}

        def ans(p):
            payload.update(p)
            return {"cancel": True}
        res = run_graph(d, profile, constraints, answer_fn=ans)
        return res, payload

    # 4. 學分範圍矛盾
    res, _ = analyze_only(p2.profile, [Constraint(kind="credit_range", hard=True, params={"min": 26, "max": 30},
                                                  source_text="想修 26–30 學分")])
    row("學分" in str(res.get("error")), f"學分範圍超過學校上限：{res.get('error')}")
    # 5. 指定的課本學期沒開、或已經修過
    offered = {c.subject_code for c in db.load_courses(dconn, p2.profile.target_semester).values()}
    all_subjects = {r[0] for r in dconn.execute("SELECT DISTINCT subject_code FROM courses")}
    passed = p2.profile.passed_subjects()
    missing = next((s for s in sorted(all_subjects - offered) if s not in passed), "IEEM9999")
    res, payload = analyze_only(p2.profile, [Constraint(kind="must_include", hard=True,
                                                        params={"subject_codes": [missing]}, source_text="")])
    notes = payload.get("notes", [])
    row(any(missing in n and "沒有開課" in n for n in notes), f"指定的 {missing} 本學期沒開 → 確認步驟提醒：{notes}")
    done = sorted(passed)[0]
    res, payload = analyze_only(p2.profile, [Constraint(kind="must_include", hard=True,
                                                        params={"subject_codes": [done]}, source_text="")])
    notes = payload.get("notes", [])
    row(any(done in n and "已經修過" in n for n in notes), f"指定的 {done} 已經修過 → 提醒：{notes}")
    # 6. 硬性限制太多
    every = [Constraint(kind="free_day", hard=True, params={"day": d}, source_text="") for d in "MTWR"]
    res, payload = analyze_only(p2.profile, every)
    notes = payload.get("notes", [])
    msg = res.get("error") if res.get("error") != "已取消" else "；".join(notes)
    row(any("達不到下限" in n for n in notes) or "沒有任何候選課" in str(res.get("error")),
        f"硬性限制太多（週一到週四都不排）：{msg[:120]}")
    # 7. 學號格式
    for sid in ("abc123456", "099123456", "12345"):
        try:
            StudentProfile(dept="IEEM", degree="學士班", student_id=sid, target_semester="11520")
            row(False, f"學號 {sid} 沒有被擋下")
        except ValueError as e:
            from planner.graph import friendly_error
            msg = friendly_error(e)
            row("學號" in msg, f"學號 {sid}：{msg}")
    # 8. 重疊採計：經濟學原理一改算通識 → 經濟學原理那一項變回缺學分
    rconn = real_conn(cfg)
    if rconn is not None:
        r1 = persona("R1")
        g_default = {g.name: g.required - g.earned for g in compute_gaps_from_db(rconn, r1.profile, include_done=True)}
        moved = r1.profile.model_copy(update={"count_as": {"ECON1001": "通識"}})
        g_moved = {g.name: g.required - g.earned for g in compute_gaps_from_db(rconn, moved, include_done=True)}
        econ = [k for k in g_default if "經濟" in k]
        changed = econ and g_moved[econ[0]] > g_default[econ[0]]
        row(bool(changed), f"經濟學原理一改算通識：「{econ[0] if econ else '?'}」缺口 "
                           f"{g_default.get(econ[0], '?') if econ else '?'} → {g_moved.get(econ[0], '?') if econ else '?'} 學分")
    return Result("E", "錯誤處理與降級", "pass" if not bad else "fail", f"{len(rows) - bad}/{len(rows)} 項符合預期", rows)


# ---------------------------------------------------------------- F 匯出與重播

def check_export_and_replay(cfg) -> Result:
    from planner.models import Candidate
    from planner.ui.export import plan_csv, plan_ics
    rows, bad = [], 0
    runs = sorted((ROOT / "eval" / "results" / "runs").glob("V3_R1_*.json"))
    if not runs:
        return Result("F", "匯出與存檔重播", "skip", "沒有 V3 執行紀錄")
    rec = json.loads(runs[-1].read_text(encoding="utf-8"))
    plans = PlanSet.model_validate(rec["plans"])
    cands = [Candidate.model_validate(c) for c in rec["candidates"]]
    text = plan_csv(plans.plans[0], cands)
    ok = text.startswith("﻿") and len(text.splitlines()) == len(plans.plans[0].course_ids) + 1
    bad += not ok
    rows.append(f"{'✓' if ok else '✗'} CSV：有 BOM（Excel 中文不亂碼）、{len(text.splitlines()) - 1} 門課")
    ics = plan_ics(plans.plans[0], cands, first_monday=date(2027, 2, 22), weeks=16)
    events = ics.count("BEGIN:VEVENT")
    try:
        import icalendar
        cal = icalendar.Calendar.from_ical(ics)
        parsed = [e for e in cal.walk("VEVENT")]
        ok = len(parsed) == events and all(e.get("RRULE") for e in parsed)
        how = f"用 icalendar 套件解析成功，{len(parsed)} 個每週重複事件"
    except ImportError:
        ok = events > 0 and ics.count("END:VEVENT") == events and "RRULE:FREQ=WEEKLY;COUNT=16" in ics
        how = f"結構檢查（沒有 icalendar 套件），{events} 個事件"
    bad += not ok
    rows.append(f"{'✓' if ok else '✗'} .ics：{how}")
    # 存檔重播：模型關掉也能看
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        rows.append("- 存檔重播：沒有安裝 streamlit，略過")
    else:
        orig = LLMClient._post

        def boom(self, payload):
            raise LLMError("模型關掉了（重播測試）")
        LLMClient._post = boom
        try:
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
            from planner.pipeline import PlanningRun  # noqa: F401
            at.session_state["result"] = rec
            at.session_state["stage"] = "result"
            at.session_state["source_label"] = "存檔重播"
            at.run()
            shown = any("下學期課表建議" in m.value for m in at.markdown)
            ok = not at.exception and shown
            rows.append(f"{'✓' if ok else '✗'} 存檔重播（模型關掉）：{'課表正常顯示' if ok else at.exception}")
            bad += not ok
        finally:
            LLMClient._post = orig
    return Result("F", "匯出與存檔重播", "pass" if not bad else "fail", f"{len(rows) - bad}/{len(rows)} 項符合預期", rows)


# ---------------------------------------------------------------- A5 Prompt 快取

def check_prompt_cache() -> Result:
    rows = []
    for path in sorted((ROOT / "eval" / "results" / "runs").glob("V*_*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        sched = [t for t in rec.get("trace", []) if t.get("node") == "schedule" and t.get("prompt_tokens") is not None]
        if len(sched) < 2:
            continue
        first = sched[0]
        later = sched[1:]
        cached = [t.get("cached_tokens", 0) for t in later]
        rows.append(f"{path.name}：第 1 次讀入 {first['prompt_tokens']} tokens；之後各次沿用快取 "
                    + "、".join(f"{c}" for c in cached) + "，新讀入 "
                    + "、".join(f"{t['prompt_tokens']}" for t in later))
    if not rows:
        return Result("A", "Prompt 快取", "skip", "沒有修正輪的紀錄")
    ok = all("沿用快取 0" not in r for r in rows)
    return Result("A", "Prompt 快取", "pass" if ok else "fail",
                  "修正輪都沿用了前一次讀過的內容（只需要讀新加的回饋）" if ok else "有修正輪沒有沿用快取", rows)


# ---------------------------------------------------------------- 隱私

def check_privacy(markers: list[str]) -> Result:
    if not markers:
        return Result("E", "隱私：檔案裡沒有成績單內容", "skip", "沒有給 --marker（例如自己的學號）")
    hits = []
    for folder in (ROOT / "data", ROOT / "eval", ROOT.parent / "models"):
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if not path.is_file() or path.stat().st_size > 50_000_000 or path.suffix in (".gguf", ".safetensors", ".bin"):
                continue
            try:
                data = path.read_bytes()
            except OSError:
                continue
            for m in markers:
                if m.encode("utf-8") in data:
                    hits.append(f"{path.relative_to(ROOT.parent)} 含有指定字串")
    pdfs = [p for p in (ROOT / "data").rglob("*.pdf") if "raw" not in p.parts]
    rows = hits + [f"data/ 底下有 PDF：{p.name}" for p in pdfs]
    return Result("E", "隱私：檔案裡沒有成績單內容", "pass" if not rows else "fail",
                  f"掃描 data/、eval/、models/：{'沒有找到' if not rows else f'{len(rows)} 處有問題'}", rows)


# ---------------------------------------------------------------- 報告

def render(results: list[Result], pytest_line: str | None) -> str:
    icon = {"pass": "✅", "fail": "❌", "skip": "⏭️", "info": "ℹ️"}
    lines = [f"# 驗證報告（{datetime.now():%Y-%m-%d %H:%M}）", ""]
    if pytest_line:
        lines += [f"- pytest：{pytest_line}", ""]
    lines += ["| 區 | 項目 | 結果 | 摘要 |", "|---|---|---|---|"]
    lines += [f"| {r.section} | {r.name} | {icon[r.status]} | {r.summary} |" for r in results]
    for r in results:
        if r.details:
            lines += ["", f"## {r.section}．{r.name}", "", *[f"- {d}" for d in r.details]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="不需要模型的驗證")
    ap.add_argument("--marker", action="append", default=[], help="隱私檢查要找的字串（例如自己的學號），可給多個")
    ap.add_argument("--vectors", action="store_true", help="規定檢索也比較 bge-m3 向量（需要 sentence-transformers）")
    ap.add_argument("--pytest", help="pytest 的結果摘要（例如「258 passed」），放進報告")
    ap.add_argument("--only", help="只跑某幾項，逗號分隔：timecode,checker,candidates,rag,errors,export,cache,privacy")
    args = ap.parse_args(argv)
    cfg = load_config()
    steps = {
        "timecode": lambda: [check_timecodes(cfg)],
        "checker": lambda: [check_checker_cases(cfg)],
        "candidates": lambda: [check_candidates(cfg)],
        "rag": lambda: check_rag(cfg, args.vectors),
        "errors": lambda: [check_errors(cfg)],
        "export": lambda: [check_export_and_replay(cfg)],
        "cache": lambda: [check_prompt_cache()],
        "privacy": lambda: [check_privacy(args.marker)],
    }
    only = [x.strip() for x in args.only.split(",")] if args.only else list(steps)
    results: list[Result] = []
    for key in only:
        t0 = time.perf_counter()
        try:
            got = steps[key]()
        except Exception as e:
            got = [Result("?", key, "fail", f"驗證程式出錯：{type(e).__name__}: {e}",
                          traceback.format_exc().splitlines()[-6:])]
        for r in got:
            print(f"[{r.status}] {r.section} {r.name}：{r.summary}（{time.perf_counter() - t0:.1f} 秒）", flush=True)
        results += got
    out = ROOT / "eval" / "results" / f"validation_{datetime.now():%Y%m%d-%H%M}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(render(results, args.pytest), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(f"報告：{out.with_suffix('.md')}")
    return 0 if all(r.status != "fail" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
