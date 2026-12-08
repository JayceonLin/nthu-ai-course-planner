"""成績單解析：清大「學生歷年成績表」→ 修課紀錄（StudentProfile.taken）。

讀法：
1. PDF 有可靠的文字層（學校系統直接下載的 PDF）→ 直接抽文字解析。
2. 掃描檔、手機翻拍、截圖，或文字層是品質很差的 OCR（Adobe Scan 之類）→ 交給本機 VLM 看圖。
   每頁切成表頭、左欄、右欄分開讀，字比較大、比較不會讀錯。
3. 不管哪一種，讀完都用程式驗證：科號要能在開課資料裡找到（找不到就用課名比對修正 OCR 錯字），
   每學期及格學分加總要等於成績單上的「實得學分」。對不上的列成警告，在確認步驟讓學生看。

成績單只在記憶體裡處理：PDF 轉圖、送模型都不落地，也不寫進資料庫或紀錄檔。
"""

from __future__ import annotations

import base64
import difflib
import io
import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from planner.llm import CallInfo, LLMClient, LLMError
from planner.models import StudentProfile, TakenCourse

PASS_GRADES = {"A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "P", "TR"}
ALL_GRADES = PASS_GRADES | {"D", "E", "X", "N", "W"}
GRADE_FLAGS = "#$@*"          # 英文授課、遠距、不及格、成績未到（成績表下方的說明）
TRANSFER_PREFIX = "TR-"        # 只有總數、沒有列科目的抵免學分

# OCR 常見的字母／數字混淆
_TO_DIGIT = str.maketrans({"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "|": "1", "Z": "2",
                           "S": "5", "B": "8", "G": "6", "T": "7"})
_TO_LETTER = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"})


# ---------------------------------------------------------------- 模型輸出格式（也是文字層解析的中間格式）

class TranscriptCourse(BaseModel):
    code: str = Field(description="科號，照成績單寫，例如 IEEM201000、CS 135500")
    title: str = Field(description="科目名稱")
    credits: float = Field(description="學分")
    grade: str = Field(description="等級制成績，連同前面的符號照抄，例如 A+、#A、$A+、B-、@D、W")


class TranscriptTerm(BaseModel):
    term: str = Field(description="學期標題，例如「113學年度第1學期」「114學年度暑期課程」")
    leave: bool = Field(default=False, description="這學期寫「本學期休學」就是 true")
    transfer_credits: float = Field(default=0, description="「**抵免學分**」後面的學分數，沒有就是 0")
    earned_credits: float | None = Field(default=None, description="這學期的「實得學分」，寫「-」或沒有就是 null")
    courses: list[TranscriptCourse] = Field(default_factory=list)


class TranscriptPage(BaseModel):
    student_id: str = Field(default="", description="學號（這一張圖上沒有就空字串）")
    dept: str = Field(default="", description="系所組別")
    degree: str = Field(default="", description="學制，例如 學士班")
    entry: str = Field(default="", description="入學年月，例如 112年9月")
    remarks: str = Field(default="", description="備註欄的文字")
    terms: list[TranscriptTerm] = Field(default_factory=list)


# 給模型的格式：欄位全部必填（有預設值的欄位模型可以整個省略，12/1 實測表頭就因此全部空白）
class VlmHeader(BaseModel):
    student_id: str = Field(description="學號，9 位數字")
    dept: str = Field(description="系所組別")
    degree: str = Field(description="學制，例如 學士班")
    entry: str = Field(description="入學年月，例如 112年9月")


class VlmTerm(BaseModel):
    term: str = Field(description="學期標題，例如「113學年度第1學期」；從上一欄接過來、沒有標題的寫「接續」")
    leave: bool = Field(description="這學期寫「本學期休學」就是 true")
    transfer_credits: float = Field(description="「**抵免學分**」後面的學分數，沒有就是 0")
    earned_credits: float | None = Field(description="這學期統計裡的「實得學分」，寫「-」或沒有就是 null")
    courses: list[TranscriptCourse]


class VlmColumn(BaseModel):
    terms: list[VlmTerm]
    remarks: str = Field(description="「備註」欄的文字，這張圖上沒有就空字串")


# ---------------------------------------------------------------- 解析結果

@dataclass
class ParsedTranscript:
    student_id: str = ""
    dept: str = ""
    degree: str = ""
    entry: str = ""
    remarks: str = ""
    terms: list[TranscriptTerm] = field(default_factory=list)
    method: str = ""                                  # text / vlm
    warnings: list[str] = field(default_factory=list)
    calls: list[CallInfo] = field(default_factory=list)

    @property
    def leave_terms(self) -> int:
        return sum(t.leave for t in self.terms)

    @property
    def transfer_credits(self) -> float:
        return sum(t.transfer_credits for t in self.terms)

    @property
    def courses(self) -> list[TranscriptCourse]:
        return [c for t in self.terms for c in t.courses]


def merge_pages(pages: Iterable[TranscriptPage]) -> ParsedTranscript:
    """多頁（每頁左右欄）合併；同一學期跨欄或跨頁的課接在一起。"""
    out = ParsedTranscript()
    by_term: dict[str, TranscriptTerm] = {}
    for page in pages:
        for attr in ("student_id", "dept", "degree", "entry"):
            if not getattr(out, attr) and getattr(page, attr).strip():
                setattr(out, attr, getattr(page, attr).strip())
        remark = clean_remarks(page.remarks)
        if remark and remark not in out.remarks:
            out.remarks = (out.remarks + "；" + remark).strip("；")
        for term in page.terms:
            key = semester_code(term.term) or re.sub(r"\s+", "", term.term)
            if key not in by_term:
                by_term[key] = term.model_copy(deep=True)
                out.terms.append(by_term[key])
                continue
            t = by_term[key]
            t.leave = t.leave or term.leave
            t.transfer_credits = t.transfer_credits or term.transfer_credits
            # 統計在學期的最後面，所以後讀到的（接續那一段）比較可信
            # （12/1 實測：模型在左欄自己編了一個實得學分，真正的寫在右欄最上面）
            if term.earned_credits is not None:
                t.earned_credits = term.earned_credits
            seen = {(c.code, c.title) for c in t.courses}
            t.courses += [c for c in term.courses if (c.code, c.title) not in seen]
    out.terms.sort(key=lambda t: semester_code(t.term) or "99999")
    return out


# ---------------------------------------------------------------- 正規化

def clean_remarks(text: str) -> str:
    """備註只留有意義的部分。模型常把頁尾的印製日期、「以下選修」、成績表下方編號的說明也抄進來。"""
    text = re.sub(r"印製日期[:：]?[^；;。]*?頁", "", text)
    text = re.sub(r"\**以下選修\**", "", text)
    text = re.sub(r"^\s*備註[:：]", "", text)
    text = re.split(r"(?:說明[:：]\s*)?(?<![\d.])1\.", text)[0]        # 「1.」開始是成績表的編號說明
    parts = [p.strip(" 。") for p in re.split(r"[；;\n]", text)]
    return "；".join(p for p in parts if p)


def semester_code(term: str) -> str | None:
    """「113學年度第1學期」→ 11310；「114學年度暑期課程」→ 11430。"""
    t = re.sub(r"\s+", "", term)
    m = re.search(r"(\d{3})學年度?(?:第([12一二])學期|(暑))", t)
    if not m:
        return None
    if m.group(3):
        return f"{m.group(1)}30"
    return m.group(1) + {"一": "1", "二": "2"}.get(m.group(2), m.group(2)) + "0"


def parse_grade(raw: str) -> tuple[str, str]:
    """「#A+」→ ("A+", "#")；「@D」→ ("D", "@")。符號說明見成績表下方。"""
    s = re.sub(r"\s+", "", raw).replace("＋", "+").replace("－", "-").replace("–", "-")
    flags = "".join(ch for ch in s if ch in GRADE_FLAGS)
    grade = "".join(ch for ch in s if ch not in GRADE_FLAGS).upper()
    if grade in ("TR", "抵免"):
        grade = "TR"
    return grade, flags


def is_passed(grade: str, flags: str) -> bool:
    return grade in PASS_GRADES and "@" not in flags and "*" not in flags


def split_code(code: str) -> tuple[str, str] | None:
    """科號 → (系所代碼, 4 位數字)，順便修正字母與數字互相看錯的地方（O↔0、I↔1、S↔5…）。

    「CS 135500」→ ("CS", "1355")；「IEEM2O1000」→ ("IEEM", "2010")；「IEEM2010」（沒有班別）也可以。
    """
    s = re.sub(r"[^0-9A-Za-z|]", "", code).upper()
    for section in (2, 0):
        n = len(s) - 4 - section
        if not 1 <= n <= 4:
            continue
        dept = s[:n].translate(_TO_LETTER)
        digits = s[n:n + 4].translate(_TO_DIGIT)
        tail = s[n + 4:].translate(_TO_DIGIT)
        if dept.isalpha() and digits.isdigit() and (not tail or tail.isdigit()):
            return dept, digits
    return None


def known_subjects(conn: sqlite3.Connection) -> dict[str, str]:
    """資料庫裡所有學期出現過的科目代碼 → 課名。"""
    return {r[0]: r[1] for r in conn.execute("SELECT subject_code, title FROM courses GROUP BY subject_code")}


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, re.sub(r"\W", "", a), re.sub(r"\W", "", b)).ratio()


def resolve_subject(code: str, title: str, known: dict[str, str]) -> tuple[str | None, str | None]:
    """科號 → 資料庫裡的科目代碼。回傳 (代碼, 修正說明)；找不到回傳 (None, 說明)。

    先照字面找；找不到就在「數字相同」或「系所相同」的科目裡用課名比對（OCR 把 IEEM 讀成 IEFM 之類）。
    """
    parts = split_code(code)
    if parts is None:
        same_title = [s for s, t in known.items() if _similar(t, title) >= 0.9]
        if len(same_title) == 1:
            return same_title[0], f"科號「{code}」看不清楚，依課名「{title}」判斷為 {same_title[0]}"
        return None, f"科號「{code}」（{title}）格式不對"
    dept, digits = parts
    subject = dept + digits
    if subject in known:
        return subject, None
    pool = [s for s in known if s.endswith(digits) or s.startswith(dept)]
    scored = sorted(((_similar(known[s], title), s) for s in pool), reverse=True)
    if scored and scored[0][0] >= 0.75:
        best = scored[0][1]
        return best, f"科號「{code}」在開課資料找不到，依課名「{title}」修正為 {best}"
    return subject, f"科號「{code}」（{title}）在開課資料找不到，照原樣保留"


# ---------------------------------------------------------------- 轉成修課紀錄

def to_taken(parsed: ParsedTranscript, known: dict[str, str]) -> tuple[list[TakenCourse], list[str]]:
    """把解析結果轉成 TakenCourse，並檢查每學期的實得學分。"""
    taken: list[TakenCourse] = []
    warnings: list[str] = []
    for term in parsed.terms:
        sem = semester_code(term.term) or ""
        label = re.sub(r"\s+", "", term.term)
        if term.transfer_credits:
            taken.append(TakenCourse(subject_code=f"{TRANSFER_PREFIX}{sem or label}", title="抵免學分（成績單未列科目）",
                                     credits=term.transfer_credits, grade="TR", passed=True, semester=sem))
        earned = term.transfer_credits
        for c in term.courses:
            grade, flags = parse_grade(c.grade)
            subject, note = resolve_subject(c.code, c.title, known)
            if note:
                warnings.append(f"{label}：{note}")
            if grade not in ALL_GRADES:
                warnings.append(f"{label}：{c.title} 的成績「{c.grade}」看不懂，先當作不及格，請確認")
            passed = is_passed(grade, flags)
            if "*" in flags:
                warnings.append(f"{label}：{c.title} 成績未到，先當作還沒及格")
            taken.append(TakenCourse(subject_code=subject or re.sub(r"\W", "", c.code), title=c.title,
                                     credits=c.credits, grade=(flags + grade) if flags else grade,
                                     passed=passed, semester=sem))
            if passed:
                earned += c.credits
        if term.earned_credits is not None and abs(earned - term.earned_credits) > 0.01:
            warnings.append(f"{label}：讀到的及格學分合計 {earned:g}，成績單寫實得學分 {term.earned_credits:g}，"
                            "可能有課漏讀或讀錯，請核對")
    return taken, warnings


def suggested_grade_level(entry_year: int, target_semester: str, leave_terms: int) -> int:
    """依學號年度推算年級，扣掉休學的學年（休學兩學期 = 少一年）。"""
    return int(target_semester[:3]) - entry_year + 1 - leave_terms // 2


def build_profile(parsed: ParsedTranscript, known: dict[str, str], *, dept: str, degree: str,
                  target_semester: str, student_id: str = "") -> tuple[StudentProfile, list[str]]:
    """解析結果 → StudentProfile。學號以成績單上的為主（可以由參數覆蓋）。"""
    taken, warnings = to_taken(parsed, known)
    sid = (student_id or parsed.student_id).strip()
    profile = StudentProfile(dept=dept, degree=degree, student_id=sid, target_semester=target_semester, taken=taken)
    if parsed.leave_terms >= 2:
        by_id = profile.year_level()
        grade = suggested_grade_level(profile.entry_year, target_semester, parsed.leave_terms)
        if grade != by_id:
            profile = profile.model_copy(update={"grade_level": grade})
            warnings.append(f"成績單有 {parsed.leave_terms} 個學期休學，年級從 {by_id} 改為 {grade}，請在確認步驟核對")
    if parsed.transfer_credits:
        warnings.append(f"成績單有抵免學分共 {parsed.transfer_credits:g} 學分，但沒有列出是哪些科目；"
                        "目前只算進畢業總學分，抵免了哪些必修或通識請在確認步驟勾選")
    return profile, parsed.warnings + warnings


# ---------------------------------------------------------------- 讀圖（VLM）

HEADER_PROMPT = """這是清華大學「學生歷年成績表」最上面的表頭。請照實抄出學號、系所組別、學制、入學年月（例如 112年9月），
輸出 JSON。不需要姓名。"""

COLUMN_PROMPT = """這是清華大學「學生歷年成績表」的左半邊或右半邊（最上面可能有一部分表頭，不用抄）。請把看到的課程內容照實抄成 JSON。

成績表上每個學期的順序是：
  1. 學期標題（例如「113學年度第1學期(113年9月至113年12月)」）
  2. 這學期的課，或「**抵免學分**  9」，或「本學期休學」
  3. 這學期的統計：等級制成績平均、班排名、對應百分制平均、T分數平均、實得學分、累計學分數……
所以統計一定屬於「它上面最近的那個學期」，不是下面的學期。
這張圖最上面如果還沒出現學期標題就先有課或統計，那是上一欄最後一個學期的延續，請放進 term 寫「接續」的項目。

每個學期抄：學期標題、是否本學期休學、抵免學分、這學期的「實得學分」（不是累計學分數）、每一門課。
每門課抄科號、科目名稱、學分、等級制成績；成績前面的符號（# $ @ *）要一起抄，例如 #A+、$A+。
「**以下選修**」只是分隔線，不是課。T分數、班排名、平均不用抄。
最下面如果有「備註」，抄進 remarks。看不清楚的字照最可能的寫，不要省略任何一門課；
被圖片邊緣切掉一半、看不完整的那一列不要抄（另一半的圖會有）。"""


def render_pdf(data: bytes, *, scale: float = 2.5) -> list:
    """PDF → 每頁一張 PIL 圖（只在記憶體）。scale 2.5 約 180 dpi。"""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    try:
        return [pdf[i].render(scale=scale).to_pil() for i in range(len(pdf))]
    finally:
        pdf.close()


def split_columns(img, *, full_height: bool = True) -> list:
    """一頁切成「表頭」「左欄」「右欄」三張圖（清大成績表是左右兩欄）。

    full_height=True（手機翻拍、圖片）：左右欄從頁面最上面切到最下面。翻拍有背景邊、歪斜時表頭高度每張都不一樣，
    固定比例切很容易切掉第一個學期標題（12/1 用模擬翻拍測出來的）。
    full_height=False（PDF，掃描 App 已經裁好、轉正）：左右欄從表頭底下開始。12/1 真實掃描成績單用全高切法
    少讀 2 個學期、4 門課，用這個切法 37 門全對。
    表頭圖只拿來讀學號等欄位。
    """
    w, h = img.size
    mid = w // 2
    if full_height:
        pad = int(w * 0.02)
        return [img.crop((0, 0, w, int(h * 0.25))), img.crop((0, 0, mid + pad, h)), img.crop((mid - pad, 0, w, h))]
    top, col_top, pad = int(h * 0.2), int(h * 0.18), int(w * 0.01)   # 欄從表頭底下一點點開始，第一個學期標題才不會被切到
    return [img.crop((0, 0, w, top)), img.crop((0, col_top, mid + pad, h)), img.crop((mid - pad, col_top, w, h))]


def image_data_url(img, *, max_side: int = 1600) -> str:
    img = img.convert("RGB")
    if max(img.size) > max_side:
        ratio = max_side / max(img.size)
        img = img.resize((int(img.size[0] * ratio), int(img.size[1] * ratio)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _ask_image(llm: LLMClient, img, prompt: str, schema, max_tokens: int, max_side: int = 1600):
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image_data_url(img, max_side=max_side)}},
        {"type": "text", "text": prompt},
    ]}]
    obj, info, _ = llm.structured(messages, schema, thinking=False, temperature=0.0, max_tokens=max_tokens,
                                  agent="transcript_vlm")
    return obj, info


def read_header(llm: LLMClient, img, *, max_tokens: int = 500) -> tuple[TranscriptPage, CallInfo]:
    head, info = _ask_image(llm, img, HEADER_PROMPT, VlmHeader, max_tokens)
    return TranscriptPage(**head.model_dump()), info


COLUMN_MAX_SIDE = 2200     # 整欄（頁面全高）不要縮太小：12/1 縮到 1600 時字太小，真實掃描成績單有一欄讀到超出長度失敗


def read_column(llm: LLMClient, img, *, max_tokens: int = 6000) -> tuple[TranscriptPage, CallInfo]:
    col, info = _ask_image(llm, img, COLUMN_PROMPT, VlmColumn, max_tokens, max_side=COLUMN_MAX_SIDE)
    terms = []
    for t in col.terms:
        courses = [c for c in t.courses if c.code.strip() or c.title.strip()]
        if courses or t.leave or t.transfer_credits or t.earned_credits:
            terms.append(TranscriptTerm(**{**t.model_dump(), "courses": [c.model_dump() for c in courses]}))
    return TranscriptPage(terms=terms, remarks=col.remarks), info


def _passed_credits(courses: Iterable[TranscriptCourse]) -> float:
    return sum(c.credits for c in courses if is_passed(*parse_grade(c.grade)))


def fix_misplaced_continuation(pages: list[TranscriptPage]) -> list[str]:
    """一欄最上面常是上一學期的統計（「接續」），接著才是下一個學期的標題和課。模型有時把下一個學期的課
    算到「接續」底下，下一個學期反而 0 門課（12/1 真實掃描成績單：第 1 頁右欄 9 門課被算到接續）。

    只有在兩邊的實得學分都對得上時才搬：上一學期原本的課加抵免＝接續段寫的實得學分，
    而且接續段的課剛好等於下一個學期的實得學分。對不上就不動，交給確認步驟的實得學分警告。
    """
    notes: list[str] = []
    prev = None                                              # 上一張圖最後一個有學期代碼的學期
    for page in pages:
        terms = page.terms
        if (prev is not None and len(terms) >= 2 and semester_code(terms[0].term) is None and terms[0].courses
                and not terms[1].courses and not terms[1].leave and terms[1].earned_credits is not None):
            cont, nxt = terms[0], terms[1]
            prev_earned = cont.earned_credits if cont.earned_credits is not None else prev.earned_credits
            prev_ok = prev_earned is not None and abs(_passed_credits(prev.courses) + prev.transfer_credits
                                                      - prev_earned) < 0.01
            if prev_ok and abs(_passed_credits(cont.courses) - nxt.earned_credits) < 0.01:
                nxt.courses, cont.courses = cont.courses, []
                label = re.sub(r"\s+", "", nxt.term)
                notes.append(f"{label}：{len(nxt.courses)} 門課原本被接到上一學期，依實得學分移回")
        prev = next((t for t in reversed(terms) if semester_code(t.term)), prev)
    return notes


def _attach_continuations(pages: list[TranscriptPage]) -> None:
    """「接續」的學期接到前一張圖的最後一個學期。"""
    last: str | None = None
    for page in pages:
        for term in page.terms:
            if semester_code(term.term) is None and last:
                term.term = last
            last = term.term if semester_code(term.term) else last


def parse_with_vlm(llm: LLMClient, images: Sequence, *, split: bool = True, full_height: bool = True) -> ParsedTranscript:
    """每頁切成表頭、左欄、右欄分別讀，最後合併。"""
    pages: list[TranscriptPage] = []
    calls: list[CallInfo] = []
    warnings: list[str] = []
    for n, img in enumerate(images, start=1):
        parts = split_columns(img, full_height=full_height) if split else [img]
        for k, part in enumerate(parts):
            if split and k == 0 and n > 1:
                continue                                     # 每頁表頭都一樣，讀第一頁的就好
            try:
                if split and k == 0:
                    page, info = read_header(llm, part)
                elif split:
                    page, info = read_column(llm, part)
                else:                                        # 一整張圖（截圖）：表頭和課分開問兩次
                    head, info0 = read_header(llm, part)
                    page, info = read_column(llm, part)
                    page = page.model_copy(update={k2: getattr(head, k2) for k2 in ("student_id", "dept", "degree", "entry")})
                    calls.append(info0)
            except LLMError as e:
                warnings.append(f"第 {n} 頁第 {k + 1} 部分讀取失敗：{e}")
                continue
            pages.append(page)
            calls.append(info)
    warnings += fix_misplaced_continuation(pages)
    _attach_continuations(pages)
    parsed = merge_pages(pages)
    parsed.method, parsed.calls, parsed.warnings = "vlm", calls, warnings
    return parsed


# ---------------------------------------------------------------- 文字層

_COURSE_LINE = re.compile(
    r"([A-Z]{1,4}\s?\d{6})\s+(\S.*?)\s+(\d+(?:\.\d)?)\s+([#$@*]*(?:A\+|A-|A|B\+|B-|B|C\+|C-|C|D|E|X|P|N|W|TR))"
    r"(?:\s+\d+\.\d+)?\s*$")
_TERM_LINE = re.compile(r"(\d{3}\s*學年度\s*(?:第\s*[12]\s*學期|暑期課程))")


def text_columns(data: bytes) -> list[str]:
    """PDF 文字層，每頁切左右兩欄各自抽文字（左欄在前）。沒有文字層就是空字串。"""
    import pdfplumber

    out: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            mid = page.width / 2
            for box in ((0, 0, mid, page.height), (mid, 0, page.width, page.height)):
                out.append(page.crop(box).extract_text() or "")
    return out


def parse_text(columns: Sequence[str]) -> ParsedTranscript:
    pages: list[TranscriptPage] = []
    last_term: str | None = None
    for text in columns:
        page = TranscriptPage()
        if m := re.search(r"學號\s*(\d{9})", text):
            page.student_id = m.group(1)
        if m := re.search(r"入學年月\s*(\d{3}年\d{1,2}月)", text):
            page.entry = m.group(1)
        if m := re.search(r"備註[:：]\s*(.+)", text):
            page.remarks = m.group(1).strip()
        current: TranscriptTerm | None = TranscriptTerm(term=last_term) if last_term else None
        if current:
            page.terms.append(current)
        for line in text.splitlines():
            line = line.strip()
            if m := _TERM_LINE.search(line):
                current = TranscriptTerm(term=re.sub(r"\s+", "", m.group(1)))
                page.terms.append(current)
                last_term = current.term
                continue
            if current is None:
                continue
            if "本學期休學" in line:
                current.leave = True
            elif m := re.search(r"抵免學分\**\s*(\d+(?:\.\d)?)", line):
                current.transfer_credits = float(m.group(1))
            elif m := re.search(r"實得學分\s*[:：]\s*(\d+(?:\.\d)?)", line):
                current.earned_credits = float(m.group(1))
            elif m := _COURSE_LINE.search(line):
                current.courses.append(TranscriptCourse(code=m.group(1), title=m.group(2).strip(),
                                                        credits=float(m.group(3)), grade=m.group(4)))
        pages.append(page)
    parsed = merge_pages(pages)
    parsed.method = "text"
    return parsed


def text_is_reliable(parsed: ParsedTranscript, known: dict[str, str]) -> bool:
    """文字層解析結果可以直接用嗎：有學號、有課、科號都對得上、每學期學分都對得上。"""
    if not parsed.courses or not parsed.student_id:
        return False
    for c in parsed.courses:
        parts = split_code(c.code)
        if parts is None or "".join(parts) not in known:
            return False
    _, warnings = to_taken(parsed, known)
    return not warnings


# ---------------------------------------------------------------- 入口

def parse_transcript(data: bytes, filename: str, llm: LLMClient | None, known: dict[str, str]) -> ParsedTranscript:
    """PDF 先試文字層，不可靠再用 VLM；圖片直接用 VLM。"""
    is_pdf = data[:5] == b"%PDF-" or filename.lower().endswith(".pdf")
    if is_pdf:
        try:
            parsed = parse_text(text_columns(data))
            if text_is_reliable(parsed, known):
                return parsed
        except Exception:                                    # 文字層壞掉就改讀圖
            pass
        if llm is None:
            raise LLMError("這份 PDF 沒有可靠的文字層，需要啟動模型讀圖")
        return parse_with_vlm(llm, render_pdf(data), full_height=False)
    if llm is None:
        raise LLMError("圖片成績單需要啟動模型讀圖")
    from PIL import Image

    img = Image.open(io.BytesIO(data))
    # 直式、接近 A4 比例的是整頁翻拍 → 照成績表的左右兩欄切；其他（網頁截圖等）整張讀
    looks_like_page = img.size[1] / img.size[0] > 1.25
    return parse_with_vlm(llm, [img], split=looks_like_page)
