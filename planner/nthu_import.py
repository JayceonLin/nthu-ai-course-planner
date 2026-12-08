"""清大課務組開課資料的解析與匯入。

資料來源（課務組「課程資料 JSON／Excel 下載」）有三種欄位格式，這裡統一轉成 Course：
- 最新 JSON（open_course_data.json）：課程中文名稱、學分數、教室與上課時間（"教室\\t時間" 一行一組）、
  授課教師（"中文\\t英文" 一行一位）、擋修說明（HTML）、必選修說明
- 舊 JSON（11120-11220）：中文課名、學分、上課時間、教室、教師、此課程已列入之系所班別
- Excel（111–113 全部、114 上）：同舊 JSON，部分工作表另有擋修說明／擋修、通識分類

科號格式：學期 5 碼 + 系所代碼（2–4 字母，不足補空白）+ 課號 4 碼 + 班別 2 碼，例如 "11510AES 450100"。
系統內部的 course_id 去掉空白（"11510AES450100"），避免 LLM 抄錯；subject_code = 系所 + 課號（"AES4501"）。
"""

from __future__ import annotations

import html
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from planner.models import Course
from planner.timecode import TimecodeError, parse_timecode, to_timecode

_ID_RE = re.compile(r"^(\d{5})([A-Z]+)\s*(\d{4})(\d{2})$")

# 不同來源的同義欄位（越前面越優先）
_FIELDS = {
    "course_id": ("科號",),
    "title": ("課程中文名稱", "中文課名"),
    "title_en": ("課程英文名稱", "英文課名"),
    "credits": ("學分數", "學分"),
    "time": ("上課時間",),
    "room": ("教室",),
    "room_time": ("教室與上課時間",),
    "teacher": ("授課教師", "教師"),
    "capacity": ("人限",),
    "ge": ("通識類別", "通識分類"),
    "note": ("備註", "備註欄"),
    "tags": ("必選修說明", "列必選修系所班別", "此課程已列入之系所班別"),
    "prereq": ("擋修說明", "擋修"),
    "stopped": ("停開註記",),
}


def parse_course_id(raw: str) -> tuple[str, str, str, str] | None:
    """"11510AES 450100" → ("11510", "AES", "4501", "00")；格式不符回傳 None。"""
    m = _ID_RE.match((raw or "").strip())
    return (m.group(1), m.group(2), m.group(3), m.group(4)) if m else None


def _clean(v) -> str:
    if v is None:
        return ""
    return str(v).strip()


def normalize_record(rec: dict) -> dict:
    """把任一來源的一筆資料轉成統一欄位的 dict（值都是字串）。"""
    out = {}
    for key, names in _FIELDS.items():
        out[key] = next((_clean(rec[n]) for n in names if n in rec and _clean(rec[n])), "")
    return out


def merge_records(records: Iterable[dict]) -> dict:
    """同一科號出現在多個來源時，每個欄位取第一個非空值。"""
    merged: dict = {}
    for r in records:
        for k, v in r.items():
            if v and not merged.get(k):
                merged[k] = v
    return merged


def normalize_ge(text: str) -> str | None:
    """通識類別統一成「核心通識 1–4」「選修通識 人文／社會／自然」。"""
    t = (text or "").strip()
    if not t:
        return None
    m = re.match(r"核心通識\s*Core GE courses\s*(\d)", t)
    if m:
        return f"核心通識 {m.group(1)}"
    for key, short in (("人文", "人文"), ("社會", "社會"), ("自然", "自然")):
        if t.startswith(key):
            return f"選修通識 {short}"
    return t


def parse_time_room(rec: dict) -> tuple[str, str]:
    """回傳 (時間碼, 教室)。最新 JSON 的「教室與上課時間」一行一組 "教室\\t時間"。"""
    if rec.get("room_time"):
        times, rooms = [], []
        for line in rec["room_time"].splitlines():
            parts = [p.strip() for p in line.split("\t")]
            if len(parts) >= 2:
                rooms.append(parts[0])
                times.append(parts[1])
            elif parts and parts[0]:
                times.append(parts[0])
        return "".join(times), "、".join(r for r in rooms if r)
    return rec.get("time", ""), rec.get("room", "")


def parse_teachers(text: str) -> str:
    names = []
    for line in (text or "").splitlines():
        first = line.split("\t")[0].strip()
        names += [n.strip() for n in re.split(r"[,，、]", first) if n.strip()]
    return "、".join(dict.fromkeys(names))


def parse_prereq_html(text: str) -> tuple[list[list[str]], dict[str, str]]:
    """擋修說明 → (條件組, 科目名稱 → 成績門檻)。

    「任選一科」→ 全部放同一組；「一定要有」→ 每科各一組。「曾修…（免修測試／AP）」這類不是課的條件略過。
    """
    if not text:
        return [], {}
    t = html.unescape(text)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    t = re.sub(r"<[^>]+>", "", t)
    body = t.split("先修科目", 1)[-1]
    names, grades = [], {}
    for line in body.splitlines():
        line = line.strip(" :：　")
        if not line or line.startswith("上述條件") or line.startswith("曾修") or line.startswith("擋修對象"):
            continue
        m = re.match(r"(.+?)-成績需(.+?)以上$", line)
        name = (m.group(1) if m else line).strip()
        if m:
            grades[name] = m.group(2).strip()
        names.append(name)
    if not names:
        return [], {}
    if "任選" in t:
        return [names], grades
    return [[n] for n in names], grades


def is_topic_course(titles: Iterable[str]) -> bool:
    """同一課號底下有兩種以上「課名-主題」寫法的課（選讀英文-…、書報討論--…）可以重複修。

    只是改名（工程圖學一→工程圖學）或分班（微積分Ａ一／微積分一(數學系)）的課不算。
    """
    return len({t for t in titles if re.search(r"[-－]", t)}) >= 2


_AB_RE = re.compile(r"^(.+?)[ＡＢAB]([一二三四])$")


def derive_ab_substitutions(titles_by_subject: dict[str, set[str]]) -> list[tuple[str, str, str]]:
    """找出「ＸＡ一／ＸＢ一」這種程度不同的版本：Ａ版可以代替Ｂ版，反過來不行。

    只認 Ａ／Ｂ 後面接一、二、三、四的課名（微積分Ａ一、普通物理Ｂ二）；
    「論文寫作Ａ／Ｂ」這種分上下兩部分的課不算。回傳 [(Ｂ版科目, Ａ版科目, 備註)]。
    """
    versions: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)   # (系所, 課名去掉版本) → {"A": 科目, "B": 科目}
    for subject, titles in titles_by_subject.items():
        dept = re.match(r"[A-Z]+", subject).group(0)
        for t in titles:
            m = _AB_RE.match(t.strip())
            if not m:
                continue
            ver = "A" if t.strip()[len(m.group(1))] in "ＡA" else "B"
            versions[(dept, m.group(1) + m.group(2))][ver] = subject
    out = []
    for (_, name), v in sorted(versions.items()):
        if "A" in v and "B" in v and v["A"] != v["B"]:
            out.append((v["B"], v["A"], f"{name}：Ａ版可以代替Ｂ版（反過來不行）"))
    return out


def _title_key(title: str) -> str:
    return re.sub(r"\s+", "", title or "")


@dataclass
class ImportReport:
    by_semester: dict[str, int] = field(default_factory=dict)
    stopped: int = 0
    bad_ids: list[str] = field(default_factory=list)
    bad_timecodes: list[tuple[str, str]] = field(default_factory=list)
    prereq_subjects: int = 0
    prereq_unmapped: dict[str, int] = field(default_factory=dict)
    repeatable: dict[str, str] = field(default_factory=dict)
    substitutions: list[tuple[str, str, str]] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = ["各學期課數：" + "、".join(f"{k} {v}" for k, v in sorted(self.by_semester.items())),
               f"停開略過：{self.stopped}",
               f"科號格式不符：{len(self.bad_ids)}" + (f"（例：{self.bad_ids[:3]}）" if self.bad_ids else ""),
               f"時間碼解析失敗：{len(self.bad_timecodes)}"
               + (f"（例：{self.bad_timecodes[:5]}）" if self.bad_timecodes else ""),
               f"有先修條件的科目：{self.prereq_subjects}；找不到對應課號的先修名稱：{len(self.prereq_unmapped)} 種",
               f"可重複修的科目：{len(self.repeatable)}",
               f"Ａ版可代替Ｂ版：{len(self.substitutions)} 組"
               + (f"（{'、'.join(n.split('：')[0] for _, _, n in self.substitutions)}）" if self.substitutions else "")]
        return out


@dataclass
class ImportResult:
    courses: list[Course]
    prerequisites: dict[str, tuple[list[list[str]], dict[str, str]]]   # 科目 → (條件組[科目代碼], 門檻)
    repeatable: dict[str, str]
    substitutions: list[tuple[str, str, str]]                          # (Ｂ版, Ａ版, 備註)
    tags: dict[str, str]                                               # course_id → 必選修說明原文
    report: ImportReport


def build(records: Iterable[dict]) -> ImportResult:
    """把各來源 normalize 後的資料轉成 Course，並整理先修、可重複修。"""
    report = ImportReport()
    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("course_id"):
            grouped[r["course_id"].replace(" ", "")].append(r)

    courses: list[Course] = []
    tags: dict[str, str] = {}
    prereq_html: dict[str, tuple[str, str]] = {}            # subject → (學期, html)，取最新學期
    titles_by_subject: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, int] = defaultdict(int)

    for key, recs in sorted(grouped.items()):
        rec = merge_records(recs)
        parsed = parse_course_id(rec["course_id"])
        if parsed is None:
            report.bad_ids.append(rec["course_id"])
            continue
        sem, dept, num, sec = parsed
        if rec.get("stopped"):
            report.stopped += 1
            continue
        time_raw, room = parse_time_room(rec)
        try:
            time_code = to_timecode(parse_timecode(time_raw))
        except TimecodeError:
            report.bad_timecodes.append((key, time_raw))
            time_code = ""
        try:
            credits = float(rec.get("credits") or 0)
        except ValueError:
            credits = 0.0
        cap = rec.get("capacity", "")
        subject = dept + num
        title = rec.get("title", "")
        titles_by_subject[subject].add(title)
        note_parts = [p for p in (rec.get("note", ""),) if p]
        courses.append(Course(
            course_id=key, semester=sem, subject_code=subject, dept=dept, title=title, credits=credits,
            instructor=parse_teachers(rec.get("teacher", "")), time_code=time_code, room=room,
            capacity=int(cap) if cap.isdigit() else None, ge_category=normalize_ge(rec.get("ge", "")),
            syllabus=rec.get("title_en", ""), note="；".join(note_parts),
        ))
        counts[sem] += 1
        if rec.get("tags"):
            tags[key] = rec["tags"]
        if rec.get("prereq") and (subject not in prereq_html or sem > prereq_html[subject][0]):
            prereq_html[subject] = (sem, rec["prereq"])

    # 課名 → 科目代碼（先修條件用名稱寫，要換成代碼）
    title_index: dict[str, set[str]] = defaultdict(set)
    for subject, titles in titles_by_subject.items():
        for t in titles:
            title_index[_title_key(t)].add(subject)

    def lookup(name: str, own_dept: str) -> set[str]:
        for candidate in (name, re.sub(r"[（(].*?[)）]", "", name)):
            hits = title_index.get(_title_key(candidate))
            if hits:
                same = {h for h in hits if h.startswith(own_dept)}
                return same or hits
        return set()

    prerequisites = {}
    unmapped: dict[str, int] = defaultdict(int)
    for subject, (_, raw) in prereq_html.items():
        groups, grades = parse_prereq_html(raw)
        dept = re.match(r"[A-Z]+", subject).group(0)
        code_groups, code_grades = [], {}
        for g in groups:
            codes: set[str] = set()
            for name in g:
                found = lookup(name, dept)
                if not found:
                    unmapped[name] += 1
                codes |= found
                for c in found:
                    if name in grades:
                        code_grades[c] = grades[name]
            if codes:
                code_groups.append(sorted(codes))
        if code_groups:
            prerequisites[subject] = (code_groups, code_grades)

    repeatable = {s: f"同一課號有 {len(t)} 種「課名-主題」" for s, t in titles_by_subject.items()
                  if is_topic_course(t)}
    report.by_semester = dict(counts)
    report.prereq_subjects = len(prerequisites)
    report.prereq_unmapped = dict(unmapped)
    substitutions = derive_ab_substitutions(titles_by_subject)
    report.repeatable = repeatable
    report.substitutions = substitutions
    return ImportResult(courses, prerequisites, repeatable, substitutions, tags, report)


def make_proxy(courses: Iterable[Course], *, target: str, source: str) -> list[Course]:
    """用 source 學期的課表當作 target 學期的暫代資料（科號前 5 碼換掉，備註註明）。"""
    out = []
    for c in courses:
        if c.semester != source:
            continue
        note = f"暫代資料：沿用 {source} 學期課表（{target} 課表公布後請重新匯入）"
        out.append(c.model_copy(update={"course_id": target + c.course_id[5:], "semester": target,
                                        "note": "；".join(x for x in (c.note, note) if x)}))
    return out


# ---------------------------------------------------------------- 讀檔

def read_json(path: Path) -> list[dict]:
    data = json.loads(path.read_bytes().decode("utf-8-sig"))
    if isinstance(data, dict):          # 舊 JSON 包在 {"工作表1": [...]}
        data = [r for v in data.values() if isinstance(v, list) for r in v]
    return [normalize_record(r) for r in data]


def read_xlsx(path: Path) -> list[dict]:
    import openpyxl  # 只有匯入 Excel 時才需要

    out = []
    wb = openpyxl.load_workbook(path, read_only=True)
    for ws in wb.worksheets:
        rows = ws.iter_rows(values_only=True)
        header = next(rows, None)
        if not header or "科號" not in header or "上課時間" not in header:
            continue                      # 只讀主資料表（有上課時間欄的工作表）
        for row in rows:
            rec = {h: v for h, v in zip(header, row) if h}
            if rec.get("科號"):
                out.append(normalize_record(rec))
    wb.close()
    return out


def read_sources(raw_dir: Path) -> list[dict]:
    """依優先順序讀入 raw_dir 底下所有 .json 與 .xlsx（檔名排序，latest 最優先）。"""
    files = sorted(raw_dir.glob("*.json"), key=lambda p: (0 if "latest" in p.name else 1, p.name))
    files += sorted(raw_dir.glob("*.xlsx"), reverse=True)
    records: list[dict] = []
    for f in files:
        records += read_json(f) if f.suffix == ".json" else read_xlsx(f)
    return records
