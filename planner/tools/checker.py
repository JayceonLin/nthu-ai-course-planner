"""程式檢查器：用確定性的規則檢查排課 Agent 產出的三個方案。

LLM 只負責「選哪些課、為什麼」，凡是算得出對錯的規則都在這裡檢查。
檢查結果會原封不動餵回排課 Agent 修正，所以每則訊息都要講清楚：哪個方案、哪幾門課、該怎麼改。

規則代碼（輸出也依這個順序排列）：
    UNKNOWN_COURSE     科號不在本學期開課資料或候選清單中
    TIME_CONFLICT      同一方案內兩門課時段重疊
    DUPLICATE_SUBJECT  同一科目（或可互相抵免的科目）放了兩個班別，或同一科號重複
    ALREADY_PASSED     已經修過並及格（含可抵免的舊課）
    PREREQ_MISSING     先修科目還沒及格
    CREDIT_OVER        總學分超過上限（學校規定與學生設定取較嚴者）
    CREDIT_UNDER       總學分低於下限
    HARD_CONSTRAINT    違反學生的硬性限制（避開時段、空出某天、必修、不修、每週天數）
    PLANS_TOO_SIMILAR  兩個方案的科目重複率超過門檻（Jaccard > 0.8）

設計取捨：
- 不在開課資料或候選清單裡的課不列入其他檢查，避免同一個錯誤產生一串連帶訊息。
- prefer_topic 這類偏好無法用程式判斷，交給審查 Agent。
- 軟性限制（hard=False）也交給審查 Agent，這裡只檢查硬性限制。
"""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from planner import db
from planner import prereq as pq
from planner.equiv import EquivalenceMap
from planner.models import Candidate, Constraint, Course, Plan, PlanSet, StudentProfile, Violation
from planner.timecode import conflicts, day_name, days_used, format_slots

RULE_CODES = (
    "UNKNOWN_COURSE",
    "TIME_CONFLICT",
    "DUPLICATE_SUBJECT",
    "ALREADY_PASSED",
    "PREREQ_MISSING",
    "CREDIT_OVER",
    "CREDIT_UNDER",
    "HARD_CONSTRAINT",
    "PLANS_TOO_SIMILAR",
)
_RULE_ORDER = {code: i for i, code in enumerate(RULE_CODES)}


def _num(x: float) -> str:
    """11.0 → "11"，2.5 → "2.5"。"""
    return f"{x:g}"


@dataclass
class CheckContext:
    """檢查一組方案需要的全部資料。用 build_check_context() 從資料庫建立，測試時可直接建構。"""

    catalog: dict[str, Course]                                 # 本學期開課資料 course_id → Course
    passed: dict[str, str] = field(default_factory=dict)       # 已及格科目代碼 → 課名
    prerequisites: dict = field(default_factory=dict)            # 見 planner/prereq.py，也接受舊格式
    equivalences: Iterable[tuple[str, str]] = ()
    substitutions: Iterable[tuple[str, str]] = ()                  # (被要求的科目, 可以代替它的科目)
    credit_min: float = 0
    credit_max: float = 99
    constraints: list[Constraint] = field(default_factory=list)
    allowed_ids: set[str] | None = None                        # 候選清單；None 表示不限制
    repeatable_subjects: set[str] = field(default_factory=set) # 可重複修的科目，例如專題
    similarity_threshold: float = 0.8

    def __post_init__(self) -> None:
        self._equiv = EquivalenceMap(self.equivalences, self.substitutions)
        self._prereqs = pq.normalize(self.prerequisites)
        # 每個科目（canon）被哪些已及格的課滿足：自己、等同的課、可以代替它的課
        self._passed_by_canon: dict[str, list[str]] = defaultdict(list)
        for code in sorted(self.passed):
            for key in self._equiv.covers(code):
                self._passed_by_canon[key].append(code)
        self._repeatable = {self.canon(c) for c in self.repeatable_subjects}
        self._subject_titles = {c.subject_code: c.title for c in self.catalog.values()}

    def canon(self, subject_code: str) -> str:
        return self._equiv.canon(subject_code)

    def subject_label(self, subject_code: str) -> str:
        title = self._subject_titles.get(subject_code) or self.passed.get(subject_code)
        return f"{title}（{subject_code}）" if title else subject_code


def course_label(c: Course) -> str:
    return f"{c.title} [{c.course_id}]"


def blocking_constraint(course: Course, constraints: Iterable[Constraint],
                        canon=lambda s: s) -> Constraint | None:
    """這門課本身是否就違反某條硬性限制（避開時段、空出某天、不修）。給候選課篩選先排除用。"""
    for con in constraints:
        if not con.hard:
            continue
        p = con.params
        if con.kind == "avoid_slots" and conflicts(course.slots, p["slots"]):
            return con
        if con.kind == "free_day" and p["day"] in days_used(course.slots):
            return con
        if con.kind == "must_exclude" and canon(course.subject_code) in {canon(c) for c in p["subject_codes"]}:
            return con
    return None


def resolve_credit_limits(school_min: float, school_max: float, constraints: Iterable[Constraint]) -> tuple[float, float]:
    """學校規定與學生硬性學分範圍取較嚴者。兩者矛盾時拋出 ValueError，讓確認步驟提醒學生。"""
    lo, hi = float(school_min), float(school_max)
    for c in constraints:
        if c.kind == "credit_range" and c.hard:
            lo = max(lo, c.params["min"])
            hi = min(hi, c.params["max"])
    if lo > hi:
        raise ValueError(
            f"學分範圍互相矛盾：學校規定 {_num(school_min)}–{_num(school_max)} 學分，"
            f"加上你的設定後變成 {_num(lo)}–{_num(hi)}，請調整學分範圍"
        )
    return lo, hi


def build_check_context(
    conn: sqlite3.Connection,
    profile: StudentProfile,
    constraints: list[Constraint],
    *,
    school_min: float,
    school_max: float,
    candidates: Iterable[Candidate] | None = None,
    repeatable_subjects: Iterable[str] = (),
    similarity_threshold: float = 0.8,
) -> CheckContext:
    credit_min, credit_max = resolve_credit_limits(school_min, school_max, constraints)
    return CheckContext(
        catalog=db.load_courses(conn, profile.target_semester),
        passed=profile.passed_subjects(),
        prerequisites=db.load_prerequisites(conn),
        equivalences=db.load_equivalences(conn),
        substitutions=db.load_substitutions(conn),
        credit_min=credit_min,
        credit_max=credit_max,
        constraints=list(constraints),
        allowed_ids=None if candidates is None else {c.course_id for c in candidates},
        repeatable_subjects=set(repeatable_subjects) | db.load_repeatable(conn),
        similarity_threshold=similarity_threshold,
    )


# ---------------------------------------------------------------- 單一方案

def _resolve(plan: Plan, ctx: CheckContext, out: list[Violation]) -> list[Course]:
    """把科號換成 Course；同時處理重複科號與未知科號。"""
    pid = plan.plan_id
    seen: set[str] = set()
    courses: list[Course] = []
    for cid in plan.course_ids:
        if cid in seen:
            out.append(Violation(code="DUPLICATE_SUBJECT", plan_id=pid, course_ids=[cid],
                                 message=f"方案 {pid}：{cid} 重複列了兩次，請刪掉一個。"))
            continue
        seen.add(cid)
        course = ctx.catalog.get(cid)
        if course is None:
            out.append(Violation(code="UNKNOWN_COURSE", plan_id=pid, course_ids=[cid],
                                 message=f"方案 {pid}：科號 {cid} 不在本學期開課資料中，請只從候選清單選課。"))
        elif ctx.allowed_ids is not None and cid not in ctx.allowed_ids:
            out.append(Violation(code="UNKNOWN_COURSE", plan_id=pid, course_ids=[cid],
                                 message=f"方案 {pid}：{course_label(course)} 不在候選清單中，請只從候選清單選課。"))
        else:
            courses.append(course)
    return courses


def _check_time(pid: str, courses: Sequence[Course], out: list[Violation]) -> None:
    for i, a in enumerate(courses):
        for b in courses[i + 1:]:
            overlap = conflicts(a.slots, b.slots)
            if overlap:
                out.append(Violation(
                    code="TIME_CONFLICT", plan_id=pid, course_ids=[a.course_id, b.course_id],
                    message=(f"方案 {pid}：{course_label(a)}（{format_slots(a.slots)}）與 "
                             f"{course_label(b)}（{format_slots(b.slots)}）在 {format_slots(overlap)} 衝堂，"
                             f"請換掉其中一門。"),
                ))


def _duplicate_groups(courses: Sequence[Course], ctx: CheckContext) -> list[list[Course]]:
    """同一方案裡互相重複的課：同科目、等同，或一門可以代替另一門（例如微積分Ａ一和Ｂ一）。"""
    groups: list[tuple[set[str], list[Course]]] = []
    for c in courses:
        cov = ctx._equiv.covers(c.subject_code)
        hit = [g for g in groups if g[0] & cov]
        merged_keys, merged = set(cov), [c]
        for g in hit:
            merged_keys |= g[0]
            merged = g[1] + merged
            groups.remove(g)
        groups.append((merged_keys, merged))
    order = {id(c): i for i, c in enumerate(courses)}
    return [sorted(g[1], key=lambda c: order[id(c)]) for g in groups if len(g[1]) > 1 and not (g[0] & ctx._repeatable)]


def _check_subjects(pid: str, courses: Sequence[Course], ctx: CheckContext, out: list[Violation]) -> None:
    for group in _duplicate_groups(courses, ctx):
        labels = "、".join(course_label(c) for c in group)
        out.append(Violation(
            code="DUPLICATE_SUBJECT", plan_id=pid, course_ids=[c.course_id for c in group],
            message=f"方案 {pid}：{labels} 是同一門科目的不同班別或版本（或可互相抵免），只能留一門。",
        ))

    for c in courses:
        key = ctx.canon(c.subject_code)
        if key in ctx._repeatable:
            continue
        passed_codes = ctx._passed_by_canon.get(key)
        if passed_codes:
            if c.subject_code in passed_codes:
                why = "你已經修過並及格"
            elif ctx.canon(passed_codes[0]) == key:
                why = f"你已經修過可抵免的 {ctx.subject_label(passed_codes[0])}"
            else:
                why = f"你已經修過可以代替它的 {ctx.subject_label(passed_codes[0])}"
            out.append(Violation(code="ALREADY_PASSED", plan_id=pid, course_ids=[c.course_id],
                                 message=f"方案 {pid}：{course_label(c)} {why}，不用再修，請換掉。"))

    passed_keys = set(ctx._passed_by_canon)
    for c in courses:
        missing = pq.unmet_groups(c.subject_code, ctx._prereqs, passed_keys, ctx.canon)
        if missing:
            labels = pq.describe(missing, ctx.subject_label)
            out.append(Violation(code="PREREQ_MISSING", plan_id=pid, course_ids=[c.course_id],
                                 message=f"方案 {pid}：{course_label(c)} 需要先修過 {labels}，你還沒有及格紀錄，請換掉。"))


def _check_credits(pid: str, courses: Sequence[Course], ctx: CheckContext, out: list[Violation]) -> None:
    total = sum(c.credits for c in courses)
    ids = [c.course_id for c in courses]
    if total > ctx.credit_max:
        out.append(Violation(code="CREDIT_OVER", plan_id=pid, course_ids=ids,
                             message=(f"方案 {pid}：總學分 {_num(total)} 超過上限 {_num(ctx.credit_max)}，"
                                      f"請拿掉至少 {_num(total - ctx.credit_max)} 學分。")))
    elif total < ctx.credit_min:
        out.append(Violation(code="CREDIT_UNDER", plan_id=pid, course_ids=ids,
                             message=(f"方案 {pid}：總學分 {_num(total)} 低於下限 {_num(ctx.credit_min)}，"
                                      f"請再加至少 {_num(ctx.credit_min - total)} 學分。")))


def _check_constraints(pid: str, courses: Sequence[Course], ctx: CheckContext, out: list[Violation]) -> None:
    keys_in_plan = ctx._equiv.covered_set(c.subject_code for c in courses)   # 修Ａ版也算有放指定的Ｂ版
    for con in ctx.constraints:
        if not con.hard:
            continue
        said = f"（你說：「{con.source_text}」）" if con.source_text else ""
        p = con.params

        if con.kind == "avoid_slots":
            for c in courses:
                hit = conflicts(c.slots, p["slots"])
                if hit:
                    out.append(Violation(code="HARD_CONSTRAINT", plan_id=pid, course_ids=[c.course_id],
                                         message=(f"方案 {pid}：{course_label(c)}（{format_slots(c.slots)}）"
                                                  f"排在你不要上課的時段 {format_slots(hit)}{said}，請換掉。")))

        elif con.kind == "free_day":
            for c in courses:
                if p["day"] in days_used(c.slots):
                    out.append(Violation(code="HARD_CONSTRAINT", plan_id=pid, course_ids=[c.course_id],
                                         message=(f"方案 {pid}：{course_label(c)}（{format_slots(c.slots)}）"
                                                  f"排在{day_name(p['day'])}，但你希望{day_name(p['day'])}整天空出來{said}，請換掉。")))

        elif con.kind == "must_include":
            for code in p["subject_codes"]:
                if ctx.canon(code) not in keys_in_plan:
                    out.append(Violation(code="HARD_CONSTRAINT", plan_id=pid, course_ids=[],
                                         message=f"方案 {pid}：沒有放入你指定要修的 {ctx.subject_label(code)}{said}，請加進去。"))

        elif con.kind == "must_exclude":
            banned = {ctx.canon(code) for code in p["subject_codes"]}
            for c in courses:
                if ctx.canon(c.subject_code) in banned:
                    out.append(Violation(code="HARD_CONSTRAINT", plan_id=pid, course_ids=[c.course_id],
                                         message=f"方案 {pid}：{course_label(c)} 是你指定不修的課{said}，請換掉。"))

        elif con.kind == "max_days_per_week":
            used = days_used(s for c in courses for s in c.slots)
            if len(used) > p["n"]:
                names = "、".join(day_name(d) for d in used)
                out.append(Violation(code="HARD_CONSTRAINT", plan_id=pid, course_ids=[c.course_id for c in courses],
                                     message=(f"方案 {pid}：課分散在 {len(used)} 天（{names}），超過你要求的每週最多 "
                                              f"{p['n']} 天{said}，請把課集中到較少天。")))
        # credit_range 已併入學分上下限；prefer_topic 交給審查 Agent。


def check_plan(plan: Plan, ctx: CheckContext) -> list[Violation]:
    """檢查單一方案（不含方案間比較）。"""
    out: list[Violation] = []
    courses = _resolve(plan, ctx, out)
    _check_time(plan.plan_id, courses, out)
    _check_subjects(plan.plan_id, courses, ctx, out)
    _check_credits(plan.plan_id, courses, ctx, out)
    _check_constraints(plan.plan_id, courses, ctx, out)
    out.sort(key=lambda v: _RULE_ORDER[v.code])
    return out


# ---------------------------------------------------------------- 方案之間

def _check_similarity(plans: Sequence[Plan], ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    keyed = []
    for plan in plans:
        known = [ctx.catalog[cid] for cid in dict.fromkeys(plan.course_ids) if cid in ctx.catalog]
        keyed.append((plan, {ctx.canon(c.subject_code): c.course_id for c in known}))
    for i, (pa, ka) in enumerate(keyed):
        for pb, kb in keyed[i + 1:]:
            union = ka.keys() | kb.keys()
            if not union:
                continue
            shared = ka.keys() & kb.keys()
            jaccard = len(shared) / len(union)
            if jaccard > ctx.similarity_threshold:
                out.append(Violation(
                    code="PLANS_TOO_SIMILAR", plan_id=pb.plan_id, course_ids=[kb[k] for k in sorted(shared)],
                    message=(f"方案 {pb.plan_id} 和方案 {pa.plan_id} 有 {round(jaccard * 100)}% 的科目相同，"
                             f"三個方案應該各有取捨，請把方案 {pb.plan_id} 換成不同方向的組合。"),
                ))
    return out


def check_plans(plans: PlanSet | Sequence[Plan], ctx: CheckContext) -> list[Violation]:
    """檢查全部方案，回傳依「方案 → 規則代碼」排序的違規清單；空清單代表全部通過。"""
    plan_list = list(plans.plans if isinstance(plans, PlanSet) else plans)
    out: list[Violation] = []
    for plan in plan_list:
        out.extend(check_plan(plan, ctx))
    out.extend(_check_similarity(plan_list, ctx))
    return out


def format_feedback(violations: Sequence[Violation], suggestions: Sequence[str | None] | None = None) -> str:
    """把違規清單轉成要餵回排課 Agent 的文字。suggestions：每個違規一行程式算好的換課建議（見 tools/repair.py）。"""
    if not violations:
        return "程式檢查通過，沒有發現問題。"
    bad_plans = sorted({v.plan_id for v in violations})
    lines = [f"程式檢查發現 {len(violations)} 個問題（方案 {'、'.join(bad_plans)}）。"
             "請只修改有問題的方案，沒有問題的方案保持原樣："]
    for i, v in enumerate(violations):
        lines.append(f"- {v.render()}")
        hint = suggestions[i] if suggestions and i < len(suggestions) else None
        if hint:
            lines.append(f"  （程式建議）{hint}")
    return "\n".join(lines)


def count_by_code(violations: Iterable[Violation]) -> dict[str, int]:
    """各規則的違規次數，給評估實驗統計用。"""
    counts = Counter(v.code for v in violations)
    return {code: counts[code] for code in RULE_CODES if counts[code]}
