"""畢業缺口計算：比對科目表與已及格的課，列出還差哪些。

規則（全部由程式計算，不交給 LLM）：
- required（必修）：科目表裡還沒及格的科目都是缺口；可抵免的舊課名算已修過。
- elective_pool（選修池）：已及格的池內學分未達 min_credits 就是缺口，池內沒修過的科目都可以補。
- ge（通識）：已及格、且開課資料標成該通識類別的學分未達 min_credits 就是缺口。
- other（體育、服務學習等）：不計算。
- 另外一項「畢業總學分」。

重疊採計：每項要求屬於一個「區塊」（area）。通識類的要求同屬「通識」區塊，可以重複採計
（核心通識的課也算進通識合計）；其他要求各自一區。一門課如果同時符合兩個區塊
（例如經濟學原理一：系定必修，也是核心通識），學分只能算一邊——
學生在 profile.count_as 指定；還沒指定就先算在排序較前的區塊，並由 find_overlaps() 列出來請學生決定。
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable

from planner import db
from planner.equiv import EquivalenceMap
from planner.models import CountingChoice, GapItem, RequirementGroup, StudentProfile, TakenCourse

TOTAL_GROUP_ID = "TOTAL"
_KIND_ORDER = {"required": 0, "elective_pool": 1, "ge": 2, "other": 3}


def ge_matches(ge_category: str | None, group: RequirementGroup) -> bool:
    """通識類別是否符合這項要求；group.ge_category 可以用逗號列多個開頭，例如「核心通識,選修通識」。"""
    if not ge_category:
        return False
    prefixes = [p.strip() for p in (group.ge_category or group.name).split(",") if p.strip()]
    return any(ge_category.startswith(p) for p in prefixes)


def matches_group(subject_code: str, group: RequirementGroup, equiv: EquivalenceMap,
                  subject_ge: dict[str, str]) -> bool:
    if group.kind == "other":
        return False
    if equiv.covers(subject_code) & equiv.canon_set(group.subjects):   # 含等同與「Ａ版代替Ｂ版」
        return True
    return group.kind == "ge" and ge_matches(subject_ge.get(subject_code), group)


def matching_areas(subject_code: str, groups: list[RequirementGroup], equiv: EquivalenceMap,
                   subject_ge: dict[str, str]) -> list[str]:
    """這個科目可以算在哪些區塊（依要求的排序：必修 → 選修 → 通識）。"""
    areas: list[str] = []
    for g in _sorted(groups):
        if matches_group(subject_code, g, equiv, subject_ge) and g.area_name not in areas:
            areas.append(g.area_name)
    return areas


def _sorted(groups: Iterable[RequirementGroup]) -> list[RequirementGroup]:
    return sorted(groups, key=lambda g: (_KIND_ORDER[g.kind], g.group_id))


def _resolve_choice(value: str, options: list[str], groups: list[RequirementGroup]) -> str | None:
    """學生的選擇可以寫區塊名稱、要求名稱或要求代碼（例如「通識」「核心通識」「GEC」）。"""
    value = value.strip()
    for g in groups:
        if g.area_name in options and value in (g.area_name, g.name, g.group_id, g.group_id.rsplit("-", 1)[-1]):
            return g.area_name
    return None


def allocate(
    groups: list[RequirementGroup],
    profile: StudentProfile,
    equiv: EquivalenceMap,
    subject_ge: dict[str, str],
) -> tuple[list[tuple[TakenCourse, str | None]], list[CountingChoice]]:
    """決定每門已及格的課算在哪個區塊。回傳 ([(課, 區塊或 None)], 重疊的課)。"""
    groups = _sorted(groups)
    placed: list[tuple[TakenCourse, str | None]] = []
    overlaps: list[CountingChoice] = []
    for t in profile.taken:
        if not t.passed:
            continue
        options = matching_areas(t.subject_code, groups, equiv, subject_ge)
        if len(options) <= 1:
            placed.append((t, options[0] if options else None))
            continue
        wanted = profile.count_as.get(t.subject_code)
        chosen = _resolve_choice(wanted, options, groups) if wanted else None
        overlaps.append(CountingChoice(subject_code=t.subject_code, title=t.title, credits=t.credits,
                                       options=options, chosen=chosen or options[0], decided=chosen is not None))
        placed.append((t, chosen or options[0]))
    return placed, overlaps


def compute_gaps(
    groups: Iterable[RequirementGroup],
    profile: StudentProfile,
    equiv: EquivalenceMap,
    *,
    total_credits: float | None = None,
    subject_ge: dict[str, str] | None = None,
    include_done: bool = False,
) -> list[GapItem]:
    """回傳各項要求的缺口；include_done=True 時連已達成的也列出（給介面顯示進度）。"""
    subject_ge = subject_ge or {}
    groups = _sorted(groups)
    placed, _ = allocate(groups, profile, equiv, subject_ge)
    out: list[GapItem] = []

    for g in groups:
        if g.kind == "other":
            continue
        counted = [t for t, area in placed
                   if area == g.area_name and matches_group(t.subject_code, g, equiv, subject_ge)]
        counted_keys = equiv.covered_set(t.subject_code for t in counted)
        earned = sum(t.credits for t in counted)
        if g.kind == "ge":
            missing: list[str] = []
            has_gap = earned < g.min_credits or len(counted) < g.min_courses
        else:
            # 已及格但學生選擇算在別區的課，對這一項來說不算修過
            missing = [s for s in g.subjects if equiv.canon(s) not in counted_keys]
            if g.kind == "required":
                has_gap = bool(missing)
            else:
                has_gap = earned < g.min_credits or len(counted_keys) < g.min_courses
        if has_gap or include_done:
            out.append(GapItem(group_id=g.group_id, name=g.name, required=g.min_credits, earned=earned,
                               missing_subjects=missing, source_ref=g.source_ref))

    if total_credits is not None:
        earned_total = profile.earned_credits()
        if earned_total < total_credits or include_done:
            out.append(GapItem(group_id=TOTAL_GROUP_ID, name="畢業總學分", required=total_credits,
                               earned=earned_total, missing_subjects=[], source_ref="學則：畢業總學分"))
    return out


def find_overlaps(groups: Iterable[RequirementGroup], profile: StudentProfile, equiv: EquivalenceMap,
                  subject_ge: dict[str, str] | None = None) -> list[CountingChoice]:
    """已及格、可以算在兩個以上區塊的課（要請學生決定算哪一邊）。"""
    return allocate(_sorted(groups), profile, equiv, subject_ge or {})[1]


def _load(conn: sqlite3.Connection, profile: StudentProfile):
    program_id = db.program_id_for(profile)
    program = db.load_program(conn, program_id)
    if program is None:
        raise LookupError(f"資料庫裡沒有學制 {program_id} 的科目表，請先匯入")
    return (program, db.load_requirement_groups(conn, program_id), db.load_equivalence_map(conn),
            db.load_subject_ge_map(conn))


def compute_gaps_from_db(conn: sqlite3.Connection, profile: StudentProfile, *,
                         include_done: bool = False) -> list[GapItem]:
    program, groups, equiv, subject_ge = _load(conn, profile)
    return compute_gaps(groups, profile, equiv, total_credits=program["total_credits"],
                        subject_ge=subject_ge, include_done=include_done)


def required_group_ids_from_db(conn: sqlite3.Connection, profile: StudentProfile) -> set[str]:
    """必修類的要求（缺口裡列的是一門一門的必修科目）。"""
    _, groups, _, _ = _load(conn, profile)
    return {g.group_id for g in groups if g.kind == "required"}


def find_overlaps_from_db(conn: sqlite3.Connection, profile: StudentProfile) -> list[CountingChoice]:
    _, groups, equiv, subject_ge = _load(conn, profile)
    return find_overlaps(groups, profile, equiv, subject_ge)


def format_overlaps(choices: Iterable[CountingChoice]) -> list[str]:
    """給學生看的提醒文字。"""
    lines = []
    for c in choices:
        opts = "或".join(f"「{o}」" for o in c.options)
        if c.decided:
            lines.append(f"{c.title}（{c.subject_code}，{c.credits:g} 學分）可以算在{opts}，你選了「{c.chosen}」。")
        else:
            lines.append(f"{c.title}（{c.subject_code}，{c.credits:g} 學分）可以算在{opts}，只能算一邊，"
                         f"請選擇；目前暫時算在「{c.chosen}」。")
    return lines


def format_gaps(gaps: Iterable[GapItem]) -> str:
    """給 LLM 與人看的缺口摘要。"""
    lines = []
    for g in gaps:
        left = max(g.required - g.earned, 0)
        line = f"- {g.name}：已修 {g.earned:g} / 需要 {g.required:g} 學分（還差 {left:g}）"
        if g.missing_subjects:
            shown = g.missing_subjects[:15]
            more = f" 等 {len(g.missing_subjects)} 門" if len(g.missing_subjects) > 15 else ""
            line += f"；尚未修過：{'、'.join(shown)}{more}"
        lines.append(line)
    return "\n".join(lines) if lines else "（沒有缺口）"
