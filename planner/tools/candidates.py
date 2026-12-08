"""候選課篩選：從本學期全部開課中，用程式挑出值得讓排課 Agent 考慮的課。

排課 Agent 只能從這份清單選課，所以這裡先把「一定不能選」的課刪掉，LLM 只負責取捨：
1. 先排除：已及格（含抵免）、先修沒過、本身就違反硬性限制（避開時段、空出某天、不修）、
   學士班一到三年級的研究所課程（5xxx 以上，學生指定要修的除外；大四以上可以選，但排序靠後）。
2. 再分類：必修缺口 → required；系選修池還有缺 → dept_elective；通識還有缺 → ge；
   課名或簡介符合學生興趣 → interest；學生指定要修 → 一律放入。其他課不放。
3. 排序並截到 limit 門（預設 60）；必修缺口與指定要修的課不會被截掉。

興趣比對目前用關鍵字，第 3 週有了 bge-m3 之後可以換成語意相似度（relevance 欄位）。
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from planner import db
from planner import prereq as pq
from planner.ui.labels import constraint_label
from planner.equiv import EquivalenceMap
from planner.models import Candidate, Constraint, Course, GapItem, RequirementGroup, StudentProfile
from planner.tools.checker import blocking_constraint
from planner.timecode import conflicts
from planner.tools.gap import TOTAL_GROUP_ID, compute_gaps, ge_matches, matching_areas

_CATEGORY_ORDER = {"required": 0, "dept_elective": 1, "interest": 2, "ge": 3}


@dataclass
class CandidatePool:
    candidates: list[Candidate]
    excluded: dict[str, int] = field(default_factory=dict)   # 排除原因 → 門數
    notes: list[str] = field(default_factory=list)            # 要在確認步驟提醒學生的事
    exclusive: list[tuple[str, str]] = field(default_factory=list)  # 指定要修、但所有班別都衝堂的兩門課

    def summary(self) -> str:
        cats = Counter(c.category for c in self.candidates)
        parts = [f"{len(self.candidates)} 門候選課（" + "、".join(f"{k} {v}" for k, v in cats.items()) + "）"]
        if self.excluded:
            parts.append("排除：" + "、".join(f"{k} {v}" for k, v in self.excluded.items()))
        return "；".join(parts)


def course_level(subject_code: str) -> int | None:
    """科目代碼第一個數字代表適合的年級：1–4 學士班、5 以上研究所。"""
    m = re.search(r"(\d)\d{3}$", subject_code)
    return int(m.group(1)) if m else None


def _topics(constraints: Iterable[Constraint]) -> list[str]:
    return [c.params["topic"].strip() for c in constraints if c.kind == "prefer_topic" and c.params["topic"].strip()]


def _matches_topic(course: Course, topics: list[str]) -> str:
    """課名或課綱提到學生偏好的主題 → 回傳那個主題；都沒有回傳空字串。"""
    text = f"{course.title} {course.syllabus}".lower()
    return next((t for t in topics if t.lower() in text), "")


def build_candidates(
    catalog: dict[str, Course],
    profile: StudentProfile,
    constraints: list[Constraint],
    gaps: list[GapItem],
    groups: list[RequirementGroup],
    equiv: EquivalenceMap,
    prerequisites: dict,
    *,
    repeatable_subjects: Iterable[str] = (),
    limit: int = 60,
    max_sections: int = 3,
) -> CandidatePool:
    passed_keys = equiv.covered_set(t.subject_code for t in profile.taken if t.passed)   # 含「修過Ａ版＝Ｂ版已滿足」
    repeatable = equiv.canon_set(repeatable_subjects)
    prereqs = pq.normalize(prerequisites)
    topics = _topics(constraints)
    must = {equiv.canon(s): s for c in constraints if c.kind == "must_include" for s in c.params["subject_codes"]}

    gap_by_id = {g.group_id: g for g in gaps if g.group_id != TOTAL_GROUP_ID}
    open_groups = [g for g in groups if g.group_id in gap_by_id]
    required_missing: dict[str, str] = {}      # canon 科目 → 要求名稱
    required_code: dict[str, str] = {}         # canon 科目 → 科目表上的代碼（顯示用）
    pool_open: dict[str, str] = {}
    ge_open: list[RequirementGroup] = []       # 還有缺的通識要求
    for g in groups:
        gap = gap_by_id.get(g.group_id)
        if gap is None:
            continue
        if g.kind == "required":
            for s in gap.missing_subjects:
                required_missing[equiv.canon(s)] = g.name
                required_code[equiv.canon(s)] = s
        elif g.kind == "elective_pool":
            for s in g.subjects:
                pool_open.setdefault(equiv.canon(s), g.name)
        elif g.kind == "ge":
            ge_open.append(g)

    excluded: Counter[str] = Counter()
    picked: list[Candidate] = []
    sections: dict[str, int] = defaultdict(int)
    offered_keys: set[str] = set()
    blocked: dict[str, str] = {}               # canon 科目 → 被排除的原因（給必修、指定要修的課寫提醒）

    for course in sorted(catalog.values(), key=lambda c: c.course_id):
        key = equiv.canon(course.subject_code)
        cov = equiv.covers(course.subject_code)          # 這門課能滿足哪些科目（Ａ版也能補Ｂ版的缺）
        offered_keys |= cov
        is_must = bool(cov & must.keys())
        level = course_level(course.subject_code)

        grad_course = profile.degree == "學士班" and level is not None and level >= 5
        if grad_course and not is_must and profile.year_level() < 4:
            excluded["研究所課程"] += 1
            continue
        if key in passed_keys and key not in repeatable:   # 修過Ｂ版的人，Ａ版不算已修過（可以再修，但不會補到缺口）
            excluded["已修過"] += 1
            continue
        missing_pre = pq.unmet_groups(course.subject_code, prereqs, passed_keys, equiv.canon)
        if missing_pre:
            excluded["先修未過"] += 1
            blocked[key] = f"先修 {pq.describe(missing_pre)} 還沒及格"
            continue
        con = blocking_constraint(course, constraints, equiv.canon)
        if con is not None:
            excluded["違反硬性限制"] += 1
            blocked[key] = f"開課時段違反你的限制「{con.source_text or constraint_label(con)}」"
            continue

        topic_hit = _matches_topic(course, topics) if topics else ""
        ge_name = next((g.name for g in ge_open if ge_matches(course.ge_category, g)), None)
        req_key = next((k for k in sorted(cov) if k in required_missing), None)
        pool_key = next((k for k in sorted(cov) if k in pool_open), None)
        if req_key:
            cat, fills, rel = "required", required_missing[req_key], 1.0
            if req_key != key:
                fills += f"（可代替 {required_code[req_key]}）"
        elif pool_key:
            cat, fills, rel = "dept_elective", pool_open[pool_key], 0.6
        elif ge_name:
            cat, fills, rel = "ge", ge_name, 0.4
        elif topic_hit or is_must:
            cat, fills, rel = "interest", "興趣", 0.5
        else:
            excluded["和缺口、興趣無關"] += 1
            continue
        if topic_hit:
            rel += 0.3
        if grad_course:
            rel -= 0.1                       # 大四以上可以修研究所課程，但排在大學部課程後面
        if is_must:
            rel = 1.0
        areas = matching_areas(course.subject_code, open_groups, equiv, {course.subject_code: course.ge_category or ""})
        if len(areas) > 1:
            fills = "／".join(areas) + "（擇一採計）"
        if sections[key] >= max_sections:
            excluded["班別太多"] += 1
            continue
        sections[key] += 1
        picked.append(Candidate(course_id=course.course_id, title=course.title, credits=course.credits,
                                slots=course.slots, category=cat, fills_group=fills, relevance=round(min(rel, 1.0), 2),
                                topic=topic_hit))

    picked.sort(key=lambda c: (_CATEGORY_ORDER[c.category] if c.relevance < 1.0 else -1, -c.relevance, c.course_id))
    keep = [c for c in picked if c.category == "required" or c.relevance >= 1.0]
    rest = [c for c in picked if c not in keep]
    room = max(limit - len(keep), 0)
    if len(rest) > room:
        excluded["超過候選上限"] += len(rest) - room
    final = keep + rest[:room]
    final.sort(key=lambda c: (_CATEGORY_ORDER[c.category], -c.relevance, c.course_id))

    notes: list[str] = []
    picked_keys = equiv.covered_set(catalog[c.course_id].subject_code for c in final)
    for key, code in must.items():
        if key in picked_keys:
            continue
        if key in passed_keys and key not in repeatable:
            notes.append(f"你指定要修的 {code} 已經修過並及格了，不會再排。")
        elif key not in offered_keys:
            notes.append(f"你指定要修的 {code} 這學期沒有開課。")
        else:
            notes.append(f"你指定要修的 {code} 沒辦法排入：{blocked.get(key, '不在候選範圍內')}。")
    # 指定要修的課兩兩之間，如果所有班別都衝堂，就不可能同時修
    exclusive: list[tuple[str, str]] = []
    must_sections = {key: [catalog[c.course_id] for c in final
                           if key in equiv.covers(catalog[c.course_id].subject_code)]
                     for key in must if key in picked_keys}
    keys = sorted(must_sections)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if all(conflicts(x.slots, y.slots) for x in must_sections[a] for y in must_sections[b]):
                notes.append(f"你指定要修的 {must[a]} 和 {must[b]} 所有班別都衝堂，不可能同時修，請選一門。")
                exclusive.append((must[a], must[b]))
    for key, gname in required_missing.items():
        if key in picked_keys or key in must:
            continue
        code = required_code[key]
        if key not in offered_keys:
            notes.append(f"{gname}的 {code} 這學期沒有開課。")
        elif key in blocked:
            notes.append(f"{gname}的 {code} 這學期排不進來：{blocked[key]}。")

    return CandidatePool(final, dict(excluded), notes, exclusive)


def relax_exclusive_musts(constraints: list[Constraint],
                          pairs: Iterable[tuple[str, str]]) -> tuple[list[Constraint], list[str]]:
    """指定要修（硬性）的課裡有兩門所有班別都衝堂 → 這兩門改成「盡量修」，方案各挑一門。

    12/1 消融實驗：P6 指定 IEEM2201、IEEM3200（所有班別都衝堂），學生沒在確認步驟選一門時，
    V2／V3 每次都留下 3 個違規（兩門都排就衝堂、只排一門就違反硬性條件），怎麼修都不會過。
    只改硬性的；已經是軟性的不動（確認後重新分析時不會重複改）。
    """
    codes = {c for pair in pairs for c in pair}
    out: list[Constraint] = []
    moved: list[str] = []
    source = ""
    for con in constraints:
        if con.kind == "must_include" and con.hard:
            subjects = list(con.params.get("subject_codes", []))
            drop = [x for x in subjects if x in codes]
            if drop:
                moved += [x for x in drop if x not in moved]
                source = source or con.source_text
                keep = [x for x in subjects if x not in codes]
                if keep:
                    out.append(con.model_copy(update={"params": {**con.params, "subject_codes": keep}}))
                continue
        out.append(con)
    if not moved:
        return constraints, []
    out.append(Constraint(kind="must_include", hard=False, params={"subject_codes": moved}, source_text=source))
    note = (f"{'、'.join(moved)} 只能選一門，已先改成「盡量修」，每個方案會挑其中一門；"
            "想指定哪一門，請把另一門從「一定要修」刪掉。")
    return out, [note]


def build_candidates_from_db(conn: sqlite3.Connection, profile: StudentProfile, constraints: list[Constraint],
                             gaps: list[GapItem] | None = None, *, repeatable_subjects: Iterable[str] = (),
                             limit: int = 60) -> CandidatePool:
    equiv = db.load_equivalence_map(conn)
    groups = db.load_requirement_groups(conn, db.program_id_for(profile))
    if gaps is None:
        program = db.load_program(conn, db.program_id_for(profile))
        gaps = compute_gaps(groups, profile, equiv, total_credits=program["total_credits"] if program else None,
                            subject_ge=db.load_subject_ge_map(conn))
    repeatable = set(repeatable_subjects) | db.load_repeatable(conn)
    return build_candidates(db.load_courses(conn, profile.target_semester), profile, constraints, gaps, groups,
                            equiv, db.load_prerequisites(conn), repeatable_subjects=repeatable, limit=limit)
