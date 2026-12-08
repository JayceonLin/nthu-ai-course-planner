"""核心資料格式。

分成兩類：
- 給 LLM 當輸出格式的模型（Constraint、PlanSet、ReviewReport …）：
  會轉成 JSON schema 交給 llama-server 做結構化輸出，所以只用 llama.cpp 文法支援得好的寫法——
  不用 tuple（prefixItems）、不用 Optional（anyOf），鍵值不固定的資料才用 dict。
  tests/test_models.py 會自動檢查這條規則。
- 只在程式內部用的模型（Course）：可以自由使用 Optional 等寫法。
"""

from __future__ import annotations

import re
from functools import cached_property
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from planner.timecode import TimecodeError, normalize_day, normalize_slots, parse_timecode

Degree = Literal["學士班", "碩士班"]
PlanId = Literal["A", "B", "C"]


# ---------------------------------------------------------------- 學生資料

class TakenCourse(BaseModel):
    subject_code: str
    title: str
    credits: float
    grade: str
    passed: bool
    semester: str


def entry_year_from_student_id(student_id: str) -> int:
    """清大學號前三碼就是適用修課規定（科目表）的學年度，例如 112034501 → 112。"""
    sid = student_id.strip()
    if not re.fullmatch(r"\d{3}[0-9A-Za-z]{3,}", sid):
        raise ValueError(f"學號格式看起來不對：{student_id!r}（應以三位數學年度開頭，例如 112034501）")
    year = int(sid[:3])
    if not 100 <= year <= 199:
        raise ValueError(f"學號前三碼 {year} 不是合理的學年度")
    return year


class StudentProfile(BaseModel):
    """學生資料。學號只用來判斷適用哪一屆的修課規定，不會送進模型的 prompt。"""

    dept: str
    degree: Degree
    student_id: str = ""            # 有學號時，前三碼決定 entry_year（適用的科目表年度）
    entry_year: int = 0             # 沒有學號時才需要直接填
    grade_level: int = 0            # 目標學期是幾年級；0 = 由 entry_year 推算（轉學生、休學過的人可以直接填）
    target_semester: str
    taken: list[TakenCourse] = Field(default_factory=list)
    count_as: dict[str, str] = Field(default_factory=dict)   # 可以算在兩個區塊的課：科目代碼 → 學生選的區塊

    @model_validator(mode="after")
    def _entry_year(self) -> "StudentProfile":
        if self.student_id.strip():
            self.entry_year = entry_year_from_student_id(self.student_id)
        elif not self.entry_year:
            raise ValueError("需要學號（前三碼判斷適用的科目表）或入學年度")
        return self

    def passed_subjects(self) -> dict[str, str]:
        """已及格的科目代碼 → 課名。"""
        return {t.subject_code: t.title for t in self.taken if t.passed}

    def earned_credits(self) -> float:
        return sum(t.credits for t in self.taken if t.passed)

    def year_level(self) -> int:
        """目標學期是第幾學年，例如 112 入學、排 115 學年度 → 4（延畢會大於 4）。學分上下限依這個決定。"""
        if self.grade_level:
            return self.grade_level
        return int(self.target_semester[:3]) - self.entry_year + 1


# ---------------------------------------------------------------- 限制條件

ConstraintKind = Literal[
    "avoid_slots",
    "free_day",
    "credit_range",
    "must_include",
    "must_exclude",
    "prefer_topic",
    "max_days_per_week",
]

REQUIRED_PARAMS: dict[str, tuple[str, ...]] = {
    "avoid_slots": ("slots",),
    "free_day": ("day",),
    "credit_range": ("min", "max"),
    "must_include": ("subject_codes",),
    "must_exclude": ("subject_codes",),
    "prefer_topic": ("topic",),
    "max_days_per_week": ("n",),
}


class Constraint(BaseModel):
    """學生的一條偏好或限制。由對話協調 Agent 從自然語言轉出，學生確認後才生效。

    params 依 kind 而定：
    - avoid_slots: {"slots": ["F5", "F6"]}（也接受 "F5F6F7F8" 這種時間碼字串）
    - free_day: {"day": "F"}（也接受「五」「週五」）
    - credit_range: {"min": 16, "max": 20}
    - must_include / must_exclude: {"subject_codes": ["IEEM3600"]}
    - prefer_topic: {"topic": "機器學習"}
    - max_days_per_week: {"n": 4}
    """

    kind: ConstraintKind
    hard: bool
    params: dict[str, Any]
    source_text: str

    @model_validator(mode="after")
    def _normalize_params(self) -> "Constraint":
        need = REQUIRED_PARAMS[self.kind]
        missing = [k for k in need if k not in self.params]
        if missing:
            raise ValueError(f"{self.kind} 缺少參數 {missing}，params 需要包含 {list(need)}")
        p = dict(self.params)
        try:
            if self.kind == "avoid_slots":
                p["slots"] = normalize_slots(p["slots"])
                if not p["slots"]:
                    raise ValueError("avoid_slots 的 slots 不能是空的")
            elif self.kind == "free_day":
                p["day"] = normalize_day(str(p["day"]))
            elif self.kind == "credit_range":
                p["min"], p["max"] = float(p["min"]), float(p["max"])
                if p["min"] > p["max"]:
                    raise ValueError(f"credit_range 的 min（{p['min']}）大於 max（{p['max']}）")
            elif self.kind in ("must_include", "must_exclude"):
                codes = p["subject_codes"]
                if isinstance(codes, str):
                    codes = [codes]
                p["subject_codes"] = [c.strip() for c in codes if c.strip()]
                if not p["subject_codes"]:
                    raise ValueError(f"{self.kind} 的 subject_codes 不能是空的")
            elif self.kind == "max_days_per_week":
                p["n"] = int(p["n"])
                if not 1 <= p["n"] <= 7:
                    raise ValueError("max_days_per_week 的 n 要介於 1 到 7")
        except TimecodeError as e:
            raise ValueError(str(e)) from e
        self.params = p
        return self


class ConstraintList(BaseModel):
    constraints: list[Constraint]


# ---------------------------------------------------------------- 開課資料（內部用）

class Course(BaseModel):
    """一個開課班別，對應資料庫 courses 表的一列。只在程式內部使用。"""

    course_id: str          # 科號，含學期與班別，例如 11520IEEM220100
    semester: str           # 例如 11520 = 115 學年度第 2 學期
    subject_code: str       # 科目代碼，不含學期與班別，同一科目不同班別相同
    dept: str
    title: str
    credits: float
    instructor: str = ""
    time_code: str = ""
    room: str = ""
    capacity: int | None = None
    ge_category: str | None = None
    syllabus: str = ""
    note: str = ""

    @cached_property
    def slots(self) -> list[str]:
        return parse_timecode(self.time_code)


class RequirementGroup(BaseModel):
    """科目表裡的一項要求，例如「系定必修」「系選修至少 15 學分」「核心通識 8 學分」。內部用。"""

    group_id: str
    program_id: str
    name: str
    kind: Literal["required", "elective_pool", "ge", "other"]
    min_credits: float = 0
    min_courses: int = 0
    source_ref: str = ""
    ge_category: str | None = None      # kind = ge 時，用開課資料的通識類別開頭比對，例如「核心通識」
    area: str | None = None             # 計算學分的區塊；同區塊的要求可以重複採計（核心通識也算進通識合計）
    subjects: list[str] = Field(default_factory=list)

    @property
    def area_name(self) -> str:
        """沒指定時：通識類的要求同屬「通識」，其他每項要求自成一區。"""
        return self.area or ("通識" if self.kind == "ge" else self.name)


class CountingChoice(BaseModel):
    """一門已及格、可以算在兩個以上區塊的課（例如經濟學原理一：系定必修或核心通識）。學分只能算一邊，由學生決定。"""

    subject_code: str
    title: str
    credits: float
    options: list[str]
    chosen: str
    decided: bool                       # False：學生還沒選，暫時算在 chosen


class Persona(BaseModel):
    """測試人物：一份學生資料加上他的限制條件。"""

    id: str
    name: str
    description: str
    profile: StudentProfile
    constraints: list[Constraint] = Field(default_factory=list)


# ---------------------------------------------------------------- 流程中間產物

class GapItem(BaseModel):
    group_id: str
    name: str
    required: float
    earned: float
    missing_subjects: list[str]
    source_ref: str


class Candidate(BaseModel):
    course_id: str
    title: str
    credits: float
    slots: list[str]
    category: Literal["required", "dept_elective", "ge", "interest"]
    fills_group: str
    relevance: float
    topic: str = ""          # 符合學生哪個偏好主題（課名或課綱有提到）；不符合是空字串


# ---------------------------------------------------------------- 排課 Agent 輸出

# 長度上限會寫進 JSON schema，llama.cpp 依 schema 限制輸出：12/1 有兩次模型在字串裡無限重複到 max_tokens
# 被截斷（一次 8403 字的一行），整次排課失敗。消融實驗 1086 條理由最長 130 字、取捨說明最長 164 字、一個方案最多 10 門課。
class CourseReason(BaseModel):
    course_id: str = Field(max_length=20)
    reason: str = Field(max_length=200)


class Plan(BaseModel):
    plan_id: PlanId
    course_ids: list[str] = Field(max_length=15)
    reasons: list[CourseReason] = Field(max_length=15)
    tradeoff: str = Field(max_length=400)

    @field_validator("course_ids")
    @classmethod
    def _strip_ids(cls, v: list[str]) -> list[str]:
        return [x.strip() for x in v]


class PlanSet(BaseModel):
    plans: list[Plan] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def _unique_ids(self) -> "PlanSet":
        ids = [p.plan_id for p in self.plans]
        if len(set(ids)) != len(ids):
            raise ValueError(f"三個方案的 plan_id 必須是 A、B、C 各一個，目前是 {ids}")
        self.plans.sort(key=lambda p: p.plan_id)
        return self


# ---------------------------------------------------------------- 檢查與審查

class Violation(BaseModel):
    code: str
    plan_id: str
    course_ids: list[str]
    message: str

    def render(self) -> str:
        return f"[{self.code}] {self.message}"


class ReviewIssue(BaseModel):
    kind: Literal["preference", "workload", "rule", "reason"]
    severity: Literal["high", "low"]
    plan_id: str
    course_ids: list[str]
    suggestion: str


class ReviewReport(BaseModel):
    issues: list[ReviewIssue]


class RuleNote(BaseModel):
    """規定分析 Agent 的一條輸出：一句話規定＋為什麼和這位學生有關＋出處。"""

    rule: str
    why_relevant: str
    source: str


class RuleNotes(BaseModel):
    notes: list[RuleNote]


# 會交給 LLM 當結構化輸出格式的模型；測試會檢查它們的 JSON schema。
LLM_OUTPUT_MODELS: tuple[type[BaseModel], ...] = (
    ConstraintList,
    PlanSet,
    ReviewReport,
    StudentProfile,
    RuleNotes,
)
