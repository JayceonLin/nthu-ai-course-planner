"""AI 排課助理：Streamlit 三欄介面。

    .\\.venv\\Scripts\\streamlit.exe run app.py

左欄：學生資料、畢業進度、需求（條件標籤）。中欄：三個方案的課表、理由、審查建議。
右欄：和助理調整（對話協調 Agent，結果頁放在最上面，對話紀錄在固定高度的框裡捲動）、
處理流程（每個節點完成就打勾）。

介面不自己做判斷，只負責啟動／恢復流程、顯示狀態。流程狀態只放在記憶體（st.session_state），
關掉程式就清空；成績單不寫入任何檔案。
"""

from __future__ import annotations

import json
import sys
import uuid
from datetime import date
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.types import Command  # noqa: E402

from planner import db, demo  # noqa: E402
from planner.agents.coordinator import Coordinator, course_resolver  # noqa: E402
from planner.agents.scheduler import CATEGORY_NAMES  # noqa: E402
from planner.config import load_config, resolve_path, school_credit_limits  # noqa: E402
from planner.graph import GraphDeps, GraphOptions, build_graph, start_state, stream_events  # noqa: E402
from planner.llm import LLMClient, LLMError  # noqa: E402
from planner.models import Candidate, Constraint, Persona, PlanSet, ReviewReport, RuleNote  # noqa: E402
from planner.timecode import DAY_NAMES  # noqa: E402
from planner.tools.plan_tools import PlanView, plan_facts  # noqa: E402
from planner.tools.rules_rag import RulesIndex  # noqa: E402
from planner.ui.export import plan_csv, plan_ics  # noqa: E402
from planner.ui.labels import NODE_LABELS, constraint_label, node_needs_attention, node_summary  # noqa: E402
from planner.ui.timetable import render_timetable, table_height  # noqa: E402

st.set_page_config(page_title="AI 排課助理", page_icon=":material/calendar_month:", layout="wide")

SERVER_HINT = "模型服務沒有回應。請在 PowerShell 執行 `scripts\\start_server.ps1`，等出現 server is listening 再試一次。"
REQUEST_EXAMPLE = "例如：週五要打工不能排課、早八不想上、想多修 AI 相關的課、這學期 16 到 20 學分"

CSS = """
<style>
.block-container{padding-top:3.2rem;max-width:1500px}
.app-title{font-size:1.35rem;font-weight:700;margin:0}
.app-sub{color:#64748b;font-size:.9rem;margin:0}
.steps{display:flex;gap:8px;align-items:center;justify-content:center;margin-top:6px}
.step{padding:6px 14px;border-radius:999px;background:#f1f5f9;color:#475569;font-size:.9rem}
.step.on{background:#3b4fd8;color:white;font-weight:600}
.step.done{background:#e2e8f0;color:#334155}
.card-title{font-weight:700;font-size:1.05rem;margin-bottom:.3rem}
.kv{display:grid;grid-template-columns:80px 1fr;row-gap:6px;font-size:.92rem;margin-bottom:10px}
.kv span:nth-child(odd){color:#64748b}
.chip{display:inline-block;border:1px solid #cbd5e1;border-radius:999px;padding:4px 12px;margin:3px 4px 3px 0;
  font-size:.88rem;background:white}
.chip.hard{border-color:#3b4fd8;color:#1e3a8a}
.metric{background:#f8fafc;border-radius:10px;padding:10px 14px}
.metric .l{color:#64748b;font-size:.85rem}.metric .v{font-size:1.5rem;font-weight:700}
.flow-row{display:flex;gap:10px;margin:6px 0;font-size:.92rem}
.flow-row .ic{width:22px;height:22px;border-radius:50%;display:flex;align-items:center;justify-content:center;
  font-size:.8rem;flex:none}
.flow-row .ok{background:#dcfce7;color:#166534}.flow-row .warn{background:#fef3c7;color:#92400e}
.flow-row .bad{background:#fee2e2;color:#991b1b}
.flow-row .sub{color:#64748b;font-size:.85rem}
.review{background:#fffbeb;border:1px solid #fcd34d;border-radius:10px;padding:12px 16px;margin-top:8px}
/* 對話紀錄框：依視窗高度在 260–460px 之間，讓輸入框不用往下捲就看得到（高度由外層的 flex 決定） */
div:has(> .st-key-chat_log){--chat-h:clamp(260px,calc(100vh - 500px),460px);
  flex:0 0 var(--chat-h)!important;height:var(--chat-h)!important}
</style>
"""


# ---------------------------------------------------------------- 資源（跨重新執行共用）

@st.cache_resource
def get_cfg() -> dict:
    return load_config()


@st.cache_resource
def get_conn(kind: str):
    """kind = real（data/courses.db）或 demo（記憶體裡的示範資料）。"""
    if kind == "demo":
        conn = db.connect(":memory:", check_same_thread=False)
        demo.seed_demo(conn)
        return conn
    return db.connect(resolve_path(get_cfg(), "db"), check_same_thread=False)


@st.cache_resource
def get_index() -> RulesIndex | None:
    folder = resolve_path(get_cfg(), "rules_index")
    return RulesIndex.load(folder) if (folder / "chunks.jsonl").exists() else None


def real_db_ready() -> bool:
    path = resolve_path(get_cfg(), "db")
    return path.exists() and path.stat().st_size > 100_000


def personas() -> list[tuple[Path, Persona]]:
    out = []
    for path in sorted((ROOT / "eval" / "personas").glob("*.json")):
        out.append((path, Persona.model_validate_json(path.read_text(encoding="utf-8"))))
    return out


# ---------------------------------------------------------------- 狀態

ss = st.session_state
DEFAULTS = dict(stage="input", events=[], logs=[], payload=None, result=None, chat=[], constraints=[],
                parse_question="", parse_notes=[], profile=None, app=None, config=None, deps=None,
                conn_kind="demo", source_label="", replan_pending=False, error=None, constraints_dirty=False)
for k, v in DEFAULTS.items():
    if k not in ss:
        ss[k] = v if not isinstance(v, list) else list(v)


def reset() -> None:
    for k, v in DEFAULTS.items():
        ss[k] = v if not isinstance(v, list) else list(v)


def make_deps(kind: str) -> GraphDeps:
    cfg = get_cfg()
    return GraphDeps(conn=get_conn(kind), llm=LLMClient.from_config(cfg), cfg=cfg, index=get_index(),
                     options=GraphOptions.from_config(cfg), log=ss.logs.append,
                     repeatable_subjects=list(demo.REPEATABLE) if kind == "demo" else [])


def coordinator(target: str) -> Coordinator:
    cfg = get_cfg()
    return Coordinator.from_config(LLMClient.from_config(cfg), cfg,
                                   resolve=course_resolver(get_conn(ss.conn_kind), target))


def run_stream(inp) -> None:
    """跑流程到下一個暫停點（確認）或結束，邊跑邊顯示每個節點的結果。"""
    ss.error = None
    with st.status("處理中，排課一次大約要幾分鐘…", expanded=True) as status:
        try:
            for kind, a, b in stream_events(ss.app, inp, ss.config):
                if kind == "node":
                    summary = node_summary(a, b)
                    ss.events.append({"node": a, "summary": summary, "seconds": round(b.get("elapsed", 0), 1),
                                      "bad": bool(b.get("error")), "warn": node_needs_attention(a, b)})
                    status.write(f"**{NODE_LABELS.get(a, a)}**：{summary}")
                    status.update(label=f"{NODE_LABELS.get(a, a)}完成，繼續處理…")
                elif kind == "interrupt":
                    ss.payload, ss.stage = a, "confirm"
                    status.update(label="請確認需求", state="complete", expanded=False)
                elif kind == "done":
                    finish(a)
                    status.update(label="排課完成", state="complete", expanded=False)
        except LLMError as e:
            ss.error = f"{e}\n\n{SERVER_HINT}"
            status.update(label="模型呼叫失敗", state="error")
        except Exception as e:  # 介面不能整個當掉，把錯誤顯示出來
            ss.error = f"{type(e).__name__}: {e}"
            status.update(label="發生錯誤", state="error")


def finish(result: dict) -> None:
    if ss.stage != "result":
        ss.scroll_to_top = True   # 剛進結果頁：回到頁面最上面，對話框和課表不用捲動就看得到
    ss.result, ss.stage = result, "result"
    ss.constraints = [Constraint.model_validate(c) for c in result.get("constraints", [])]
    ss.constraints_dirty = False
    if ss.app is not None:
        ss.profile = ss.app.get_state(ss.config).values.get("profile")


def new_thread(kind: str) -> None:
    ss.deps = make_deps(kind)
    ss.app = build_graph(ss.deps)
    ss.config = {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": 60}


def replan() -> None:
    """對話調整：沿用學生資料與規定分析，用目前的條件重排（不再停下來確認）。"""
    if ss.profile is None:
        ss.error = "這份結果是從存檔載入的，沒有學生資料，不能重排。"
        return
    notes = [RuleNote(**n) for n in (ss.result or {}).get("rule_notes", [])]
    ss.events = []
    new_thread(ss.conn_kind)
    run_stream(start_state(ss.profile, list(ss.constraints), rule_notes=notes, confirmed=True))


def current_view() -> PlanView:
    r = ss.result or {}
    plans = PlanSet.model_validate(r["plans"]) if r.get("plans") else None
    cands = [Candidate.model_validate(c) for c in r.get("candidates", [])]
    review = ReviewReport.model_validate(r["review"]) if r.get("review") else None
    ctx = None
    if ss.profile is not None and ss.deps is not None and cands:
        lo, hi = school_credit_limits(get_cfg(), ss.profile.degree, ss.profile.year_level())
        ctx = ss.deps.context({"profile": ss.profile, "constraints": list(ss.constraints), "candidates": cands,
                               "school_limits": [lo, hi]})
    return PlanView(plans, cands, list(ss.constraints), review, ctx)


# ---------------------------------------------------------------- 頁首

def header() -> None:
    cfg = get_cfg()
    sem = (ss.result or {}).get("target_semester") or cfg["target_semester"]
    left, mid, right = st.columns([1.3, 2, 1.3])
    with left:
        st.markdown(f'<p class="app-title">AI 排課助理</p><p class="app-sub">國立清華大學 · '
                    f'{sem[:3]} 學年度第 {sem[3]} 學期</p>', unsafe_allow_html=True)
    with mid:
        order = ["input", "confirm", "result"]
        now = order.index(ss.stage)
        names = ["1 學生資料", "2 需求確認", "3 排課結果"]
        steps = "".join(f'<span class="step {"on" if i == now else ("done" if i < now else "")}">'
                        f'{"✓ " if i < now else ""}{n}</span>' for i, n in enumerate(names))
        st.markdown(f'<div class="steps">{steps}</div>', unsafe_allow_html=True)
    with right:
        if ss.stage == "result" and (ss.result or {}).get("plans"):
            view = current_view()
            plan = view.plan(ss.get("plan_pick") or "A")
            c1, c2 = st.columns(2)
            c1.download_button("下載課表", plan_csv(plan, view.candidates), file_name=f"課表_方案{plan.plan_id}.csv",
                               mime="text/csv", use_container_width=True)
            with c2.popover("匯出到行事曆", use_container_width=True):
                cal = cfg.get("calendar") or {}
                first = st.date_input("開學那週的星期一", value=date.fromisoformat(cal.get("first_monday", "2027-02-22")))
                weeks = st.number_input("上課週數", 1, 20, int(cal.get("weeks", 16)))
                st.caption("日期是暫定的，請對照學校行事曆。")
                st.download_button("下載 .ics", plan_ics(plan, view.candidates, first_monday=first, weeks=int(weeks)),
                                   file_name=f"課表_方案{plan.plan_id}.ics", mime="text/calendar",
                                   use_container_width=True)


# ---------------------------------------------------------------- 左欄

def input_form() -> None:
    with st.container(border=True):
        st.markdown('<div class="card-title">學生資料</div>', unsafe_allow_html=True)
        sources = ["上傳成績單", "測試人物"]
        source = st.radio("資料來源", sources, horizontal=True, index=1 if not real_db_ready() else 0,
                          label_visibility="collapsed")
        upload, persona_path = None, None
        if source == "上傳成績單":
            if not real_db_ready():
                st.warning("還沒有匯入真實開課資料（data/courses.db），請先執行 scripts\\import_courses.py。")
            upload = st.file_uploader("成績單（PDF 或圖片）", type=["pdf", "png", "jpg", "jpeg"])
            st.caption("成績單只在記憶體裡處理，不會存檔。掃描檔由本機模型讀圖，2 頁約 1–2 分鐘。")
            sid = st.text_input("學號（成績單讀不到時才需要）", value="")
        else:
            options = personas()
            labels = [f"{p.id} {p.name}" for _, p in options]
            pick = st.selectbox("測試人物", range(len(options)), format_func=lambda i: labels[i])
            persona_path = options[pick][0]
            st.caption(options[pick][1].description)
            sid = ""
        c1, c2 = st.columns(2)
        dept = c1.selectbox("系所", ["IEEM"], format_func=lambda d: "工業工程與工程管理學系")
        degree = c2.selectbox("學制", ["學士班"])
        target = st.text_input("要排的學期", value=get_cfg()["target_semester"], help="例如 11520 = 115 學年度第 2 學期")
    with st.container(border=True):
        st.markdown('<div class="card-title">下學期的需求</div>', unsafe_allow_html=True)
        text = st.text_area("用自己的話寫", placeholder=REQUEST_EXAMPLE, height=110, label_visibility="collapsed")
        st.caption("助理會整理成條件標籤，下一步可以刪改。測試人物已經有預設的條件，也可以再補充。")
    if st.button("開始", type="primary", use_container_width=True):
        if source == "上傳成績單" and upload is None:
            st.error("請先上傳成績單。")
            return
        start(source, upload, persona_path, dept, degree, target.strip(), sid.strip(), text)
        st.rerun()
    with st.expander("載入之前存的結果（demo 備案）"):
        saved = st.file_uploader("結果 JSON", type=["json"], key="replay")
        if saved is not None and st.button("載入"):
            reset()
            finish(json.loads(saved.getvalue().decode("utf-8")))
            ss.source_label = "存檔重播"
            st.rerun()


def merge_constraints(old: list[Constraint], new: list[Constraint]) -> list[Constraint]:
    """加入新條件，同樣種類、同樣參數的不重複加（新的那條的硬軟設定為準）。"""
    out = list(old)
    for c in new:
        same = next((i for i, o in enumerate(out) if o.kind == c.kind and o.params == c.params), None)
        if same is None:
            out.append(c)
        else:
            out[same] = out[same].model_copy(update={"hard": c.hard or out[same].hard})
    return out


def start(source, upload, persona_path, dept, degree, target, sid, text) -> None:
    reset()
    persona = None
    if persona_path is not None:
        persona = Persona.model_validate_json(Path(persona_path).read_text(encoding="utf-8"))
        ss.conn_kind = "real" if persona.id.upper().startswith("R") else "demo"
        ss.source_label = f"測試人物 {persona.id}"
    else:
        ss.conn_kind = "real"
        ss.source_label = "成績單"
    constraints = list(persona.constraints) if persona else []
    if text.strip():
        try:
            with st.spinner("整理你的需求…"):
                parsed = coordinator(target).parse(text)
        except LLMError as e:
            ss.error = f"{e}\n\n{SERVER_HINT}"
            return
        constraints = merge_constraints(constraints, parsed.constraints)
        ss.parse_question, ss.parse_notes = parsed.question, parsed.notes
    ss.constraints = constraints
    new_thread(ss.conn_kind)
    if persona is not None:
        profile = persona.profile.model_copy(update={"target_semester": target}) if target else persona.profile
        run_stream(start_state(profile, constraints))
    else:
        run_stream(start_state(None, constraints, upload={"name": upload.name, "data": upload.getvalue()},
                               context={"dept": dept, "degree": degree, "target_semester": target, "student_id": sid}))


def student_card(info: dict) -> None:
    with st.container(border=True):
        st.markdown('<div class="card-title">學生資料</div>', unsafe_allow_html=True)
        rows = [("系所", "工業工程與工程管理學系"), ("學制", info.get("degree", "學士班")),
                ("科目表", f"{info.get('entry_year')} 學年度"), ("年級", f"{info.get('year_level')} 年級"),
                ("資料來源", ss.source_label)]
        if info.get("earned_credits") is not None:
            rows.append(("已修", f"{info.get('taken_count')} 門、及格 {info['earned_credits']:g} 學分"))
        st.markdown('<div class="kv">' + "".join(f"<span>{k}</span><span>{v}</span>" for k, v in rows) + "</div>",
                    unsafe_allow_html=True)


def progress_card(progress: list[dict], extra: float = 0.0, plan_id: str | None = None) -> None:
    if not progress:
        return
    with st.container(border=True):
        st.markdown('<div class="card-title">畢業進度</div>', unsafe_allow_html=True)
        for g in progress:
            req, got = g["required"] or 0, g["earned"]
            st.markdown(f"<div style='display:flex;justify-content:space-between;font-size:.9rem'>"
                        f"<span>{g['name']}</span><span>{got:g} / {req:g} 學分</span></div>", unsafe_allow_html=True)
            st.progress(min(1.0, got / req) if req else 1.0)
        total = next((g for g in progress if g["group_id"] == "TOTAL"), None)
        if total and plan_id and extra:
            st.info(f"修完方案 {plan_id} 後：總學分 {total['earned'] + extra:g} / {total['required']:g}")


def constraint_chips(constraints: list[Constraint], titles: dict[str, str] | None = None) -> None:
    if not constraints:
        st.caption("（沒有條件）")
        return
    chips = "".join(f'<span class="chip {"hard" if c.hard else ""}">{constraint_label(c, titles)}'
                    f'{" · 一定" if c.hard else " · 盡量"}</span>' for c in constraints)
    st.markdown(chips, unsafe_allow_html=True)


def confirm_form() -> None:
    p = ss.payload
    student_card({"degree": "學士班", "entry_year": p["entry_year"], "year_level": p["year_level"]})
    progress_card(p.get("progress", []))
    tr = p.get("transcript")
    if tr and tr.get("warnings"):
        with st.expander(f"成績單讀取提醒（{len(tr['warnings'])}）", expanded=True):
            for w in tr["warnings"]:
                st.markdown(f"- {w}")
    with st.container(border=True):
        st.markdown('<div class="card-title">我理解的需求</div>', unsafe_allow_html=True)
        st.caption("從你的話整理出的條件。取消勾選就刪掉；打開「一定」是硬性條件，程式會嚴格檢查，"
                   "關掉是盡量做到。滑到條件上可以看到你的原話。")
        if ss.parse_question:
            st.info(f"助理想確認：{ss.parse_question}")
        for note in ss.parse_notes:
            st.warning(note)
        kept: list[Constraint] = []
        tid = ss.config["configurable"]["thread_id"]
        for i, c in enumerate(ss.constraints):
            a, b = st.columns([3, 1.5], vertical_alignment="center")
            keep = a.checkbox(constraint_label(c), value=True, key=f"keep_{i}_{tid}",
                              help=f"學生說：「{c.source_text}」" if c.source_text else None)
            hard = b.toggle("一定", value=c.hard, key=f"hard_{i}_{tid}")
            if keep:
                kept.append(c.model_copy(update={"hard": hard}))
        more = st.text_input("新增條件", placeholder="例如：週三下午想空出來")
        if st.button("加入", disabled=not more.strip()):
            try:
                parsed = coordinator(p.get("target_semester") or get_cfg()["target_semester"]).parse(more)
            except LLMError as e:
                ss.error = f"{e}\n\n{SERVER_HINT}"
            else:
                ss.constraints = merge_constraints(kept, parsed.constraints)
                ss.parse_question, ss.parse_notes = parsed.question, parsed.notes
            st.rerun()
    answer: dict = {"constraints": [c.model_dump() for c in kept]}
    with st.container(border=True):
        st.markdown('<div class="card-title">請確認</div>', unsafe_allow_html=True)
        grade = st.number_input("目標學期是幾年級（轉學、休學過請改成實際年級）", 1, 8, int(p["year_level"]))
        if grade != p["year_level"]:
            answer["grade_level"] = int(grade)
        count_as = {}
        for c in p.get("overlaps", []):
            pick = st.radio(f"{c['title']}（{c['credits']:g} 學分）要算在哪一區？", c["options"],
                            index=c["options"].index(c["chosen"]) if c["chosen"] in c["options"] else 0)
            count_as[c["subject_code"]] = pick
        if count_as:
            answer["count_as"] = count_as
        doing = st.text_input("這學期正在修、還沒有成績的課（科目代碼，逗號分隔）", placeholder="例如 IEEM3020, CS1356")
        if doing.strip():
            answer["in_progress"] = [x.strip() for x in doing.replace("，", ",").split(",") if x.strip()]
        if p.get("transfer_credits") and p.get("waivable"):
            st.caption(f"成績單有 {p['transfer_credits']:g} 學分抵免沒有列出科目。已經抵免的必修請勾選：")
            opts = {f"{w['title']}（{w['subject_code']}）": w["subject_code"] for w in p["waivable"]}
            picked = st.multiselect("已抵免的必修", list(opts))
            if picked:
                answer["waived"] = [opts[x] for x in picked]
    if st.button("確認，開始排課", type="primary", use_container_width=True):
        ss.constraints = kept
        run_stream(Command(resume={"confirmed": True, **answer}))
        st.rerun()
    if st.button("重新開始", use_container_width=True):
        reset()
        st.rerun()


def result_left() -> None:
    r = ss.result
    if r.get("student"):
        student_card(r["student"])
    view = current_view()
    pid = ss.get("plan_pick") or "A"
    plan = view.plan(pid)
    extra = plan_facts(view, plan)[0] if plan else 0.0
    progress_card(r.get("progress", []), extra, pid if plan else None)
    with st.container(border=True):
        st.markdown('<div class="card-title">我理解的需求</div>', unsafe_allow_html=True)
        titles = {c.course_id[5:-2]: c.title for c in view.candidates}
        constraint_chips(list(ss.constraints), titles)
        if ss.constraints_dirty:
            st.warning("條件改過了，課表還是舊的。")
            if st.button("用新條件重排", type="primary", use_container_width=True):
                replan()
                st.rerun()
        st.caption("想改條件，直接跟右邊的助理說。")
    with st.container(border=True):
        st.download_button("下載這次結果（JSON，demo 備案）", json.dumps(r, ensure_ascii=False, indent=1),
                           file_name="排課結果.json", mime="application/json", use_container_width=True)
        if ss.source_label == "成績單":
            st.caption("這份檔案含有從成績單推出的缺口與修課進度，請自行保管。")
        if st.button("重新開始", use_container_width=True):
            reset()
            st.rerun()


# ---------------------------------------------------------------- 中欄

def plan_label(view: PlanView, pid: str) -> str:
    plan = view.plan(pid)
    if plan is None:
        return f"方案 {pid}"
    credits, days, _ = plan_facts(view, plan)
    return f"方案 {pid} · {credits:g} 學分"


def result_middle() -> None:
    r = ss.result
    view = current_view()
    st.markdown("### 下學期課表建議")
    if r.get("error") and not r.get("plans"):
        st.error(f"排課失敗：{r['error']}")
        return
    if not view.plans:
        st.warning("沒有排出方案。")
        return
    status = "全部通過衝堂、學分與先修檢查" if r["ok"] else f"還有 {len(r['final_violation_messages'])} 個問題（紅框標示）"
    st.caption(f"共 3 組方案，{status}；排課 {r['calls']} 次、共 {r['seconds']:.0f} 秒")
    pid = st.segmented_control("方案", ["A", "B", "C"], format_func=lambda x: plan_label(view, x), default="A",
                               key="plan_pick", label_visibility="collapsed") or "A"
    plan = view.plan(pid)
    st.caption(f"取捨：{plan.tradeoff}")
    info = view.info()
    credits, days, _ = plan_facts(view, plan)
    required = sum(1 for c in plan.course_ids if c in info and info[c].category == "required")
    bad = [v for v in r.get("final_violation_messages", []) if f"方案 {pid}" in v]
    free = [DAY_NAMES[d] for d in "MTWRF" if DAY_NAMES[d] not in days]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, [("總學分", f"{credits:g}"), ("必修", f"{required} 門"),
                                          ("衝堂／違規", str(len(bad))), ("空堂日", "、".join(free) or "無")]):
        col.markdown(f'<div class="metric"><div class="l">{label}</div><div class="v">{value}</div></div>',
                     unsafe_allow_html=True)
    free_days = [c.params["day"] for c in ss.constraints if c.kind == "free_day"]
    flagged = [cid for v in bad for cid in plan.course_ids if cid in v]
    st.html(render_timetable(plan.course_ids, view.candidates, free_days=free_days, highlight=flagged))
    for v in bad:
        st.error(v)
    issues = [i for i in (view.review.issues if view.review else []) if i.plan_id == pid]
    if issues:
        body = "".join(f"<li>{'<b>重要</b> ' if i.severity == 'high' else ''}{i.suggestion}</li>" for i in issues)
        st.markdown(f'<div class="review"><b>審查 Agent 建議</b><ul style="margin:.4rem 0 0 1rem">{body}</ul></div>',
                    unsafe_allow_html=True)
    with st.expander("每門課的選課理由", expanded=False):
        reasons = {x.course_id: x.reason for x in plan.reasons}
        for cid in plan.course_ids:
            c = info.get(cid)
            name = f"{c.title}（{c.credits:g} 學分，{CATEGORY_NAMES[c.category]}）" if c else cid
            st.markdown(f"- **{name}**：{reasons.get(cid, '')}")
    if r.get("rule_notes"):
        with st.expander("相關規定（規定分析 Agent）"):
            for n in r["rule_notes"]:
                st.markdown(f"- {n['rule']}  \n  <small>{n['source']}</small>", unsafe_allow_html=True)
    notes = (r.get("notes") or []) + (r.get("warnings") or [])
    if notes:
        with st.expander(f"提醒（{len(notes)}）"):
            for n in notes:
                st.markdown(f"- {n}")


def confirm_middle() -> None:
    p = ss.payload
    st.markdown("### 排課前的確認")
    st.caption(f"適用 {p['entry_year']} 學年度科目表、{p['year_level']} 年級，每學期 "
               f"{p['credit_limits'][0]:g}–{p['credit_limits'][1]:g} 學分；候選課 {p['candidate_count']} 門。")
    with st.container(border=True):
        st.markdown('<div class="card-title">畢業缺口</div>', unsafe_allow_html=True)
        st.text(p["gaps_text"] or "沒有缺口")
    for line in p.get("overlaps_text", []):
        st.info(line)
    for note in p.get("notes", []):
        st.warning(note)


def input_middle() -> None:
    st.markdown("### 下學期課表建議")
    st.markdown(
        "1. 左邊選資料來源：上傳成績單，或用測試人物試用。\n"
        "2. 用自己的話寫下需求，助理會整理成條件。\n"
        "3. 確認條件後開始排課：規定分析 → 排課 → 程式檢查 → 審查，大約幾分鐘。\n"
        "4. 比較三個方案，有想改的地方直接跟右邊的助理說。")
    st.caption("所有計算都在這台電腦上，成績單不會上傳到網路，也不會存檔。")


# ---------------------------------------------------------------- 右欄

def flow_card() -> None:
    with st.container(border=True):
        st.markdown('<div class="card-title">處理流程</div>', unsafe_allow_html=True)
        if not ss.events:
            st.caption("還沒開始。")
        rows = []
        for e in ss.events:
            cls = "bad" if e["bad"] else ("warn" if e.get("warn") else "ok")
            mark = "!" if cls != "ok" else "✓"
            secs = f"（{e['seconds']:.0f} 秒）" if e["seconds"] >= 1 else ""
            rows.append(f'<div class="flow-row"><div class="ic {cls}">{mark}</div><div>'
                        f'{NODE_LABELS.get(e["node"], e["node"])}<div class="sub">{e["summary"]}{secs}</div></div></div>')
        st.markdown("".join(rows), unsafe_allow_html=True)


QUICK = ["比較方案 A 和 B", "方案 A 的課如果沒抽到怎麼辦？", "為什麼方案 A 要排這些課？"]
CHAT_HEIGHT = 420   # 對話紀錄框的高度（像素）；實際高度由 CSS 依視窗高度調整


def chat_card() -> None:
    with st.container(border=True):
        st.markdown('<div class="card-title">和助理調整</div>', unsafe_allow_html=True)
        if not ss.chat:
            ss.chat.append({"role": "assistant", "content": "排好了。可以問我某門課的時間、比較方案，"
                                                             "或直接說想怎麼改，例如「週三下午想空出來」。"})
        # 像聊天室窗：框的高度固定，訊息多了在框裡上下捲動，有新訊息時自動捲到最下面
        with st.container(height=CHAT_HEIGHT, border=True, key="chat_log", autoscroll=True):
            for m in ss.chat:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
        clicked = None
        for q in QUICK:
            if st.button(q, use_container_width=True):
                clicked = q
        with st.form("chat_form", clear_on_submit=True, border=False):   # 不能叫 chat：和 ss.chat 同名會出錯
            a, b = st.columns([3.2, 1.3], vertical_alignment="bottom")
            text = a.text_input("告訴助理想怎麼調整", placeholder="例如：週三下午想空出來", label_visibility="collapsed")
            sent = b.form_submit_button("送出", use_container_width=True)
        message = clicked or (text.strip() if sent else "")
        if message:
            talk(message)
            st.rerun()


def talk(message: str) -> None:
    history = [m for m in ss.chat if m["role"] in ("user", "assistant")][1:]
    ss.chat.append({"role": "user", "content": message})
    view = current_view()
    try:
        with st.spinner("助理思考中…"):
            reply = coordinator((ss.result or {}).get("target_semester") or get_cfg()["target_semester"]).chat(
                message, history, view)
    except LLMError as e:
        ss.chat.append({"role": "assistant", "content": f"模型沒有回應：{e}"})
        return
    ss.chat.append({"role": "assistant", "content": reply.text})
    if reply.constraints != list(ss.constraints):
        ss.constraints = reply.constraints
        ss.constraints_dirty = True
    if reply.replan:
        replan()
        if ss.stage == "result" and not ss.error:
            ss.chat.append({"role": "assistant", "content": "新的課表排好了，已經更新在中間。"})


# ---------------------------------------------------------------- 版面

st.markdown(CSS, unsafe_allow_html=True)
header()
st.divider()
if ss.error:
    st.error(ss.error)
left, middle, right = st.columns([1.3, 2.3, 1.3], gap="medium")
with left:
    if ss.stage == "input":
        input_form()
    elif ss.stage == "confirm":
        confirm_form()
    else:
        result_left()
with middle:
    if ss.stage == "input":
        input_middle()
    elif ss.stage == "confirm":
        confirm_middle()
    else:
        result_middle()
with right:
    if ss.stage == "result" and (ss.result or {}).get("plans"):
        chat_card()        # 排好之後最常用的是對話，放在不用往下捲就看得到的位置
    flow_card()
if ss.pop("scroll_to_top", False):
    # 按「確認，開始排課」時頁面已經往下捲，排好後 Streamlit 會停在原來的位置，這裡捲回最上面
    st.html("""<script>setTimeout(() => { window.scrollTo(0, 0);
      for (const e of document.querySelectorAll('*'))
        if (e.scrollTop > 0 && !e.closest('.st-key-chat_log')) e.scrollTop = 0; }, 150);</script>""",
            unsafe_allow_javascript=True)
