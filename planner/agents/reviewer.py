"""審查 Agent：從學生的角度看已經通過程式檢查的三個方案，找出偏好、負擔、規定、理由四類問題。

- 只審查程式檢查通過的方案；硬性規則由程式負責，審查結果不能推翻程式。
- 每個方案的上課天數、每天節數、最早／最晚節次由程式先算好，模型不用自己數。
- 選課理由裡提到的時段、類別先用程式比對課程資料，可疑的列為「程式提示」交給模型確認。
- 輸出經過整理：方案代號不存在的問題丟掉、課號只留該方案裡有的、理由問題一律降為 low。
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from planner.agents.scheduler import CATEGORY_NAMES, describe_constraint
from planner.llm import CallInfo, LLMClient
from planner.models import Candidate, Constraint, GapItem, PlanSet, ReviewIssue, ReviewReport, RuleNote
from planner.timecode import DAY_NAMES, PERIODS, days_used, describe_slots, part_of_day, to_timecode
from planner.tools.gap import TOTAL_GROUP_ID, format_gaps

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
KIND_NAMES = {"preference": "偏好", "workload": "負擔", "rule": "規定", "reason": "理由"}
MAX_ISSUES = 8


# ---------------------------------------------------------------- 程式先算好的方案摘要

def plan_summary(course_ids: Iterable[str], info: dict[str, Candidate]) -> str:
    """一個方案的學分、上課天數、每天節數與最早／最晚節次。"""
    courses = [info[c] for c in course_ids if c in info]
    slots = [s for c in courses for s in c.slots]
    credits = sum(c.credits for c in courses)
    if not slots:
        return f"{credits:g} 學分；沒有固定上課時間"
    per_day: dict[str, list[str]] = defaultdict(list)
    for s in slots:
        per_day[s[0]].append(s[1])
    days = days_used(slots)
    parts = []
    for d in days:
        ps = sorted(per_day[d], key=PERIODS.index)
        parts.append(f"{DAY_NAMES[d]} {len(ps)} 節（{ps[0]}–{ps[-1]}）")
    evening = sum(1 for c in courses if any(part_of_day(s[1]) == "晚上" for s in c.slots))
    tail = f"；晚上的課 {evening} 門" if evening else ""
    return f"{credits:g} 學分；上課 {len(days)} 天：" + "、".join(parts) + tail


# ---------------------------------------------------------------- 理由與課程資料比對

_PART_WORDS = {"上午": ("上午", "早上", "早八", "一早"), "下午": ("下午",), "晚上": ("晚上", "夜間", "晚間")}
_NEGATION = re.compile(r"不|沒|避開|空出|免|非|衝突|衝堂")
_CATEGORY_WORDS = {"required": ("必修",), "ge": ("通識",), "dept_elective": ("專業選修", "系選修")}
_CLAUSE = re.compile(r"[，,。；;、！？\n]")


def _plain_clauses(text: str) -> list[str]:
    """切成子句，去掉有否定或在講別門課衝不衝堂的子句（例如「與週四晚上的課不衝突」）。"""
    return [c for c in _CLAUSE.split(text) if c and not _NEGATION.search(c)]


def suspicious_reasons(plans: PlanSet, info: dict[str, Candidate]) -> list[str]:
    """理由裡提到的時段或類別和課程資料對不上的地方（保守判斷，只當提示）。"""
    out: list[str] = []
    for plan in plans.plans:
        for r in plan.reasons:
            c = info.get(r.course_id)
            if c is None:
                continue
            text = "，".join(_plain_clauses(r.reason))
            parts = {part_of_day(s[1]) for s in c.slots}
            said = [p for p, words in _PART_WORDS.items() if any(w in text for w in words)]
            wrong = [p for p in said if p not in parts]
            if c.slots and wrong:
                out.append(f"方案 {plan.plan_id} {c.course_id} {c.title}：理由寫「{'、'.join(wrong)}」，"
                           f"但實際是 {describe_slots(c.slots)}")
            for cat, words in _CATEGORY_WORDS.items():
                word = next((w for w in words if w in text), None)
                if word and c.category != cat and word not in c.fills_group:
                    out.append(f"方案 {plan.plan_id} {c.course_id} {c.title}：理由說是「{word}」，"
                               f"但候選表的類別是「{CATEGORY_NAMES[c.category]}」（補 {c.fills_group}）")
                    break
    return out


_DAY_RE = re.compile(r"(?:週|星期|禮拜)([一二三四五六日天])")
_DAY_CODE = {"一": "M", "二": "T", "三": "W", "四": "R", "五": "F", "六": "S", "日": "U", "天": "U"}
_FREE_WORDS = re.compile(r"無課|沒課|沒有課|空堂|空檔|空出|留白|不排課|不上課|完全空|整天休息")
_ON_WORDS = re.compile(r"安排(在|於)|集中(在|於)|分配(在|於)|上課日|只在|分布(在|於)")


def suspicious_tradeoffs(plans: PlanSet, info: dict[str, Candidate]) -> list[str]:
    """取捨說明裡「哪天沒課」「課集中在哪幾天」和實際上課日對不上的地方。"""
    out: list[str] = []
    for plan in plans.plans:
        courses = [info[c] for c in plan.course_ids if c in info]
        used = set(days_used(s for c in courses for s in c.slots))
        actual = "、".join(DAY_NAMES[d] for d in days_used(s for c in courses for s in c.slots)) or "無"
        for clause in re.split(r"[，。；！？\n]", plan.tradeoff):
            days = [_DAY_CODE[m] for m in _DAY_RE.findall(clause)]
            if not days:
                continue
            if _FREE_WORDS.search(clause):
                busy = [d for d in dict.fromkeys(days) if d in used]
                if busy:
                    names = "、".join(DAY_NAMES[d] for d in busy)
                    which = "、".join(f"{c.title}（{DAY_NAMES[d]}）" for d in busy for c in courses
                                      if any(s[0] == d for s in c.slots))
                    out.append(f"方案 {plan.plan_id} 取捨說明說{names}沒課，但{names}有{which}")
            elif _ON_WORDS.search(clause):
                extra = [d for d in dict.fromkeys(days) if d not in used]
                if extra:
                    out.append(f"方案 {plan.plan_id} 取捨說明說課排在{'、'.join(DAY_NAMES[d] for d in extra)}，"
                               f"但那天沒有課（實際上課日：{actual}）")
    return out


def _subject(course_id: str) -> str:
    """11520IEEM302000 → IEEM3020（去掉學期與班別）。"""
    return course_id[5:-2]


def gap_hints(plans: PlanSet, candidates: list[Candidate], gaps: list[GapItem], year_level: int,
              credit_max: float | None = None) -> list[str]:
    """必修缺口有開課卻沒排；四年級以上這學期修完仍不夠畢業學分（分成「上限內補得完」與「上限也補不完」）。"""
    out: list[str] = []
    required = {}
    for c in candidates:
        if c.category == "required":
            required.setdefault(_subject(c.course_id), c.title)
    for plan in plans.plans:
        have = {_subject(c) for c in plan.course_ids}
        missed = [t for subj, t in required.items() if subj not in have]
        if missed:
            out.append(f"方案 {plan.plan_id} 沒有排必修缺口的{'、'.join(missed)}（本學期有開）")
    total_missing = next((max(0.0, g.required - g.earned) for g in gaps if g.group_id == TOTAL_GROUP_ID), 0)
    if year_level < 4 or total_missing <= 0:
        return out
    if credit_max is not None and total_missing > credit_max:
        out.append(f"畢業總學分還差 {total_missing:g}，超過這學期的學分上限 {credit_max:g}，本學期不可能修完；"
                   "這是學分範圍造成的，任何方案都改不了，只需提醒（low）")
        return out
    for plan in plans.plans:
        credits = sum(c.credits for c in candidates if c.course_id in plan.course_ids)
        if 0 < credits < total_missing:
            out.append(f"方案 {plan.plan_id} 共 {credits:g} 學分，畢業總學分還差 {total_missing:g}，"
                       f"這學期修完仍差 {total_missing - credits:g} 學分（如果這是最後一學期就會影響畢業）")
    return out


def preference_hints(plans: PlanSet, candidates: list[Candidate], constraints: list[Constraint]) -> list[str]:
    """學生有偏好主題、候選課裡也有相關的課，方案卻一門都沒排（12/1 測試：審查沒發現方案 C 拿掉了機器學習的課）。"""
    out: list[str] = []
    for con in constraints:
        if con.kind != "prefer_topic":
            continue
        topic = str(con.params.get("topic", "")).strip()
        related = [c for c in candidates if topic and c.topic.lower() == topic.lower()]
        if not related:
            continue
        titles = list(dict.fromkeys(c.title for c in related))
        for plan in plans.plans:
            if not any(c.course_id in plan.course_ids for c in related):
                out.append(f"方案 {plan.plan_id} 沒有排任何跟「{topic}」相關的課（候選課裡有"
                           f"{'、'.join(titles[:4])}{'等' if len(titles) > 4 else ''}），學生有這個"
                           f"{'硬性要求' if con.hard else '偏好'}")
    return out


# ---------------------------------------------------------------- 輸出整理

def clean_report(report: ReviewReport, plans: PlanSet) -> ReviewReport:
    members = {p.plan_id: set(p.course_ids) for p in plans.plans}
    seen: set[tuple] = set()
    kept: list[ReviewIssue] = []
    for issue in report.issues:
        if issue.plan_id not in members:
            continue
        ids = [c for c in issue.course_ids if c in members[issue.plan_id]]
        sev = "low" if issue.kind == "reason" else issue.severity
        key = (issue.plan_id, issue.kind, tuple(sorted(ids)), issue.suggestion.strip())
        if key in seen:
            continue
        seen.add(key)
        kept.append(issue.model_copy(update={"course_ids": ids, "severity": sev}))
    kept.sort(key=lambda i: (i.severity != "high", i.plan_id))
    return ReviewReport(issues=kept[:MAX_ISSUES])


def high_issues(report: ReviewReport | None) -> list[ReviewIssue]:
    return [i for i in report.issues if i.severity == "high"] if report else []


def format_review_feedback(report: ReviewReport) -> str:
    """把審查結果寫成退回給排課 Agent 的訊息（high 一定要改，理由錯誤順便修正，其他 low 參考）。"""
    lines = ["審查發現以下問題，請修正："]
    for i in report.issues:
        if i.severity == "high" or i.kind == "reason":
            tag = "必須修正" if i.severity == "high" else "順便修正"
            ids = f"（{'、'.join(i.course_ids)}）" if i.course_ids else ""
            lines.append(f"- [{tag}] 方案 {i.plan_id}{ids} {KIND_NAMES[i.kind]}：{i.suggestion}")
    others = [i for i in report.issues if i.severity != "high" and i.kind != "reason"]
    if others:
        lines.append("以下是參考建議，不影響畢業，可以改善就改：")
        lines += [f"- 方案 {i.plan_id} {KIND_NAMES[i.kind]}：{i.suggestion}" for i in others]
    lines.append("修改後仍然必須沒有衝堂、學分在範圍內，而且只能使用候選表裡的課。")
    return "\n".join(lines)


def format_issue(issue: ReviewIssue, titles: dict[str, str] | None = None) -> str:
    titles = titles or {}
    names = "、".join(titles.get(c, c) for c in issue.course_ids)
    level = "重要" if issue.severity == "high" else "提醒"
    return f"[{level}] 方案 {issue.plan_id}{'（' + names + '）' if names else ''} {KIND_NAMES[issue.kind]}：{issue.suggestion}"


# ---------------------------------------------------------------- Agent

class Reviewer:
    agent = "reviewer"

    def __init__(self, llm: LLMClient, *, thinking: bool = True, temperature: float = 0.1, max_tokens: int = 8000):
        self.llm = llm
        self.thinking, self.temperature, self.max_tokens = thinking, temperature, max_tokens

    @classmethod
    def from_config(cls, llm: LLMClient, cfg: dict) -> "Reviewer":
        a = cfg["agents"]["reviewer"]
        return cls(llm, thinking=a.get("thinking", True), temperature=a.get("temperature", 0.1),
                   max_tokens=a.get("max_tokens", 8000))

    def messages(self, plans: PlanSet, candidates: list[Candidate], *, year_level: int,
                 constraints: list[Constraint], gaps: list[GapItem], rule_notes: list[RuleNote],
                 subject_titles: dict[str, str] | None = None, hints: list[str] | None = None) -> list[dict]:
        info = {c.course_id: c for c in candidates}
        system = (PROMPT_DIR / "reviewer_system.md").read_text(encoding="utf-8")
        hard = [describe_constraint(c, subject_titles) for c in constraints if c.hard]
        soft = [describe_constraint(c, subject_titles) for c in constraints if not c.hard]
        lines = [
            "## 學生",
            f"{year_level} 年級。",
            "硬性要求：" + ("；".join(hard) or "無"),
            "軟性偏好：" + ("；".join(soft) or "無"),
            "",
            "## 畢業缺口（排課前）",
            format_gaps(gaps),
            "",
            "## 相關規定",
            *([f"- {n.rule}（{n.source}）" for n in rule_notes] or ["（沒有特別需要注意的規定）"]),
        ]
        for plan in plans.plans:
            reasons = {r.course_id: r.reason for r in plan.reasons}
            lines += ["", f"## 方案 {plan.plan_id}", f"摘要：{plan_summary(plan.course_ids, info)}",
                      f"取捨說明：{plan.tradeoff}", "課號｜課名｜學分｜時間｜類別｜補哪個缺口｜選課理由"]
            for cid in plan.course_ids:
                c = info.get(cid)
                if c is None:
                    lines.append(f"{cid}｜（不在候選表）｜｜｜｜｜{reasons.get(cid, '')}")
                    continue
                when = f"{to_timecode(c.slots)}：{describe_slots(c.slots)}" if c.slots else "無固定時間"
                lines.append(f"{cid}｜{c.title}｜{c.credits:g}｜{when}｜{CATEGORY_NAMES[c.category]}｜"
                             f"{c.fills_group}｜{reasons.get(cid, '（沒寫）')}")
        if hints:
            lines += ["", "## 程式提示（程式比對課程資料找到的可能問題，請確認是否真的有問題、屬於哪一類、嚴重程度）",
                      *(f"- {h}" for h in hints)]
        unused = [c for c in candidates if not any(c.course_id in p.course_ids for p in plans.plans)]
        if unused:
            lines += ["", "## 其他可以替換的候選課", "課號｜課名｜學分｜時間｜類別｜補哪個缺口"]
            for c in unused[:40]:
                when = f"{to_timecode(c.slots)}：{describe_slots(c.slots)}" if c.slots else "無固定時間"
                lines.append(f"{c.course_id}｜{c.title}｜{c.credits:g}｜{when}｜{CATEGORY_NAMES[c.category]}｜{c.fills_group}")
        return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines)}]

    def review(self, plans: PlanSet, candidates: list[Candidate], **kw) -> tuple[ReviewReport, CallInfo, list[str]]:
        info = {c.course_id: c for c in candidates}
        limits = kw.pop("credit_limits", None)
        hints = (suspicious_reasons(plans, info) + suspicious_tradeoffs(plans, info)
                 + gap_hints(plans, candidates, kw.get("gaps", []), kw.get("year_level", 0),
                             limits[1] if limits else None)
                 + preference_hints(plans, candidates, kw.get("constraints", [])))
        report, call, _ = self.llm.structured(self.messages(plans, candidates, hints=hints, **kw), ReviewReport,
                                              thinking=self.thinking, temperature=self.temperature,
                                              max_tokens=self.max_tokens, agent=self.agent)
        return clean_report(report, plans), call, hints
