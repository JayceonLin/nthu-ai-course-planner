import json

from planner.agents.reviewer import (Reviewer, clean_report, format_issue, format_review_feedback, high_issues,
                                     gap_hints, plan_summary, preference_hints, suspicious_reasons,
                                     suspicious_tradeoffs)
from planner.models import Candidate, Constraint, PlanSet, ReviewIssue, ReviewReport, RuleNote
from tests.fake_llm import FakeLLM, response

C = {
    "HF": Candidate(course_id="HF", title="人因工程", credits=3, slots=["M5", "M6", "W3"], category="required",
                    fills_group="系定必修", relevance=1.0),
    "ML": Candidate(course_id="ML", title="機器學習", credits=3, slots=["Ra", "Rb", "Rc"], category="dept_elective",
                    fills_group="專業選修", relevance=0.8),
    "GE": Candidate(course_id="GE", title="電影賞析", credits=2, slots=["T1", "T2"], category="ge",
                    fills_group="核心通識 2", relevance=0.5),
    "OR": Candidate(course_id="OR", title="作業研究", credits=3, slots=["T3", "T4", "R3"], category="required",
                    fills_group="系定必修", relevance=1.0),
}


def plans(reasons_a=None) -> PlanSet:
    ra = reasons_a or {"HF": "必修", "ML": "晚上的課，補專業選修", "GE": "通識"}
    return PlanSet.model_validate({"plans": [
        {"plan_id": "A", "course_ids": ["HF", "ML", "GE"],
         "reasons": [{"course_id": k, "reason": v} for k, v in ra.items()], "tradeoff": "A"},
        {"plan_id": "B", "course_ids": ["HF", "OR"], "reasons": [], "tradeoff": "B"},
        {"plan_id": "C", "course_ids": ["OR", "GE"], "reasons": [], "tradeoff": "C"},
    ]})


def test_plan_summary():
    s = plan_summary(["HF", "ML", "GE"], C)
    assert s == "8 學分；上課 4 天：週一 2 節（5–6）、週二 2 節（1–2）、週三 1 節（3–3）、週四 3 節（a–c）；晚上的課 1 門"
    assert plan_summary([], C) == "0 學分；沒有固定上課時間"


def test_suspicious_reasons():
    assert suspicious_reasons(plans(), C) == []
    bad = plans({"HF": "下午的必修", "ML": "下午上課，是必修", "GE": "不想上早八所以選這門通識"})
    hints = suspicious_reasons(bad, C)
    assert len(hints) == 2 and all("方案 A ML" in h for h in hints)   # HF 下午正確、GE 有否定詞不判斷
    assert "下午" in hints[0] and "晚上 18:30–21:20" in hints[0]
    assert "「必修」" in hints[1] and "類別是「系選修」" in hints[1]
    # 子句裡有否定或在講衝不衝堂的不判斷；其他子句照樣檢查（12/1 R1：「週四下午至晚上」實際是 7-8 節）
    mixed = plans({"HF": "安排在週一下午，與週四晚上的課程不衝突", "ML": "時間在週四下午至晚上，和下午的課不衝堂"})
    hints = suspicious_reasons(mixed, C)
    assert len(hints) == 1 and "ML" in hints[0] and "理由寫「下午」" in hints[0]
    cat = plans({"GE": "補系定必修"})
    assert "類別是「通識」" in suspicious_reasons(cat, C)[0]


def issue(**kw):
    base = {"kind": "preference", "severity": "low", "plan_id": "A", "course_ids": [], "suggestion": "x"}
    return ReviewIssue(**{**base, **kw})


def test_clean_report():
    raw = ReviewReport(issues=[
        issue(plan_id="D"),                                               # 沒有這個方案
        issue(kind="reason", severity="high", course_ids=["ML", "OR"]),   # 理由問題降為 low、OR 不在方案 A
        issue(kind="workload", severity="high", plan_id="B", course_ids=["HF"], suggestion="週一太滿"),
        issue(kind="workload", severity="high", plan_id="B", course_ids=["HF"], suggestion="週一太滿"),  # 重複
    ])
    out = clean_report(raw, plans()).issues
    assert [(i.plan_id, i.kind, i.severity, i.course_ids) for i in out] == [
        ("B", "workload", "high", ["HF"]), ("A", "reason", "low", ["ML"])]
    assert len(high_issues(ReviewReport(issues=out))) == 1 and high_issues(None) == []


def test_feedback_and_issue_text():
    report = ReviewReport(issues=[
        issue(kind="workload", severity="high", plan_id="B", course_ids=["HF"], suggestion="把 HF 換成 ML"),
        issue(kind="reason", plan_id="A", course_ids=["ML"], suggestion="理由應改為晚上"),
        issue(kind="preference", plan_id="C", suggestion="可以多選機器學習相關"),
    ])
    fb = format_review_feedback(report)
    assert "[必須修正] 方案 B（HF） 負擔：把 HF 換成 ML" in fb
    assert "[順便修正] 方案 A（ML） 理由：理由應改為晚上" in fb
    assert "參考建議" in fb and "方案 C 偏好：可以多選機器學習相關" in fb
    assert format_issue(report.issues[0], {"HF": "人因工程"}) == "[重要] 方案 B（人因工程） 負擔：把 HF 換成 ML"


def test_review_call():
    reply = {"issues": [
        {"kind": "reason", "severity": "high", "plan_id": "A", "course_ids": ["ML"], "suggestion": "理由應為晚上"},
        {"kind": "preference", "severity": "low", "plan_id": "Z", "course_ids": [], "suggestion": "不存在的方案"},
    ]}
    llm = FakeLLM([response(json.dumps(reply, ensure_ascii=False))])
    bad = plans({"HF": "必修", "ML": "下午的選修", "GE": "通識"})
    soft = Constraint(kind="prefer_topic", hard=False, params={"topic": "機器學習"}, source_text="想修機器學習")
    report, info, hints = Reviewer(llm).review(
        bad, list(C.values()), year_level=4, constraints=[soft], gaps=[],
        rule_notes=[RuleNote(rule="第四學年至少 9 學分", why_relevant="", source="學則第十二條")])
    assert [(i.kind, i.severity) for i in report.issues] == [("reason", "low")]
    assert len(hints) == 1
    req = llm.requests[0]
    assert req["chat_template_kwargs"]["enable_thinking"] is True
    user = req["messages"][1]["content"]
    assert "4 年級" in user and "偏好和「機器學習」相關的課" in user and "第四學年至少 9 學分" in user
    assert "摘要：8 學分" in user and "## 程式提示" in user
    assert "ML｜機器學習｜3｜RaRbRc：週四 a-c（晚上 18:30–21:20）｜系選修｜專業選修｜下午的選修" in user
    assert "## 其他可以替換的候選課" not in user               # 四門都用到了


def test_suspicious_tradeoffs():
    ps = PlanSet.model_validate({"plans": [
        {"plan_id": "A", "course_ids": ["HF", "ML"], "reasons": [],
         "tradeoff": "課程集中安排於週一、週三、週四與週五，適合希望週二、週五完全無課的學生。"},
        {"plan_id": "B", "course_ids": ["OR"], "reasons": [], "tradeoff": "學時分配於週二至週四，週一、週五沒課。"},
        {"plan_id": "C", "course_ids": ["GE"], "reasons": [], "tradeoff": "只有一門通識。"},
    ]})
    assert suspicious_tradeoffs(ps, C) == ["方案 A 取捨說明說課排在週五，但那天沒有課（實際上課日：週一、週三、週四）"]
    ps.plans[1].tradeoff = "週二、週六整天沒課"
    assert suspicious_tradeoffs(ps, C)[1] == "方案 B 取捨說明說週二沒課，但週二有作業研究（週二）"


def test_gap_hints():
    from planner.models import GapItem
    from planner.tools.gap import TOTAL_GROUP_ID
    total = GapItem(group_id=TOTAL_GROUP_ID, name="畢業總學分", required=129, earned=120,
                    missing_subjects=[], source_ref="")
    ids = {k: f"11520{k}{n}00" for k, n in (("HF", "1000"), ("ML", "2000"), ("GE", "3000"), ("OR", "4000"))}
    cands = [c.model_copy(update={"course_id": ids[k]}) for k, c in C.items()]
    ps = PlanSet.model_validate({"plans": [
        {"plan_id": "A", "course_ids": [ids["HF"], ids["ML"], ids["GE"]], "reasons": [], "tradeoff": ""},
        {"plan_id": "B", "course_ids": [ids["HF"], ids["OR"]], "reasons": [], "tradeoff": ""},
        {"plan_id": "C", "course_ids": [ids["ML"], ids["GE"], ids["OR"]], "reasons": [], "tradeoff": ""},
    ]})
    hints = gap_hints(ps, cands, [total], year_level=4, credit_max=25)
    assert hints[:2] == ["方案 A 沒有排必修缺口的作業研究（本學期有開）", "方案 C 沒有排必修缺口的人因工程（本學期有開）"]
    assert [h[:22] for h in hints[2:]] == ["方案 A 共 8 學分，畢業總學分還差 9，", "方案 B 共 6 學分，畢業總學分還差 9，",
                                           "方案 C 共 8 學分，畢業總學分還差 9，"]
    assert "這學期修完仍差 3 學分（如果這是最後一學期就會影響畢業）" in hints[3]
    capped = gap_hints(ps, cands, [total], year_level=4, credit_max=8)
    assert len(capped) == 3 and "超過這學期的學分上限 8" in capped[2]
    assert len(gap_hints(ps, cands, [total], year_level=3)) == 2


def test_preference_hints():
    cands = [c.model_copy(update={"topic": "機器學習" if k == "ML" else ""}) for k, c in C.items()]
    want = Constraint(kind="prefer_topic", params={"topic": "機器學習"}, hard=False, source_text="")
    hints = preference_hints(plans(), cands, [want])
    assert hints == ["方案 B 沒有排任何跟「機器學習」相關的課（候選課裡有機器學習），學生有這個偏好",
                     "方案 C 沒有排任何跟「機器學習」相關的課（候選課裡有機器學習），學生有這個偏好"]
    assert preference_hints(plans(), list(C.values()), [want]) == []          # 候選課裡沒有相關的課就不提示
    assert preference_hints(plans(), cands, []) == []
