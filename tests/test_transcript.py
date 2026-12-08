"""成績單解析。全部用虛構的資料（不放任何真實成績單內容）。"""

import io
import json

import pytest
from PIL import Image

from planner.llm import LLMError
from planner.tools.transcript import (
    ParsedTranscript, TranscriptPage, build_profile, merge_pages, parse_grade, parse_text, parse_transcript,
    parse_with_vlm, resolve_subject, semester_code, split_code, suggested_grade_level, text_is_reliable, to_taken,
)
from tests.fake_llm import FakeLLM, response

KNOWN = {"IEEM1010": "工業工程導論", "MATH1010": "微積分一", "PE1110": "大一體育", "IEEM3020": "作業研究二",
         "CS1355": "計算機程式設計一", "GE1200": "科技與社會", "WZ2005": "文學經典", "IEEM3050": "人因工程一"}


def course(code, title, credits, grade):
    return {"code": code, "title": title, "credits": credits, "grade": grade}


def col(terms, remarks=""):
    """模型輸出的一欄（VlmColumn 的欄位都必填）。"""
    base = {"leave": False, "transfer_credits": 0, "earned_credits": None, "courses": []}
    return {"terms": [{**base, **t} for t in terms], "remarks": remarks}


HEADER = {"student_id": "112999001", "dept": "工業工程與工程管理學系", "degree": "學士班", "entry": "112年9月"}
P1_LEFT = {"terms": [
    {"term": "111學年度第1學期", "transfer_credits": 9, "earned_credits": 9, "courses": []},
    {"term": "112學年度第1學期", "earned_credits": 7, "courses": [
        course("IEEM101000", "工業工程導論", 3, "#A"), course("MATH101001", "微積分一", 4, "B+"),
        course("PE 111001", "大一體育", 0, "A")]},
    {"term": "112學年度第2學期", "leave": True},
]}
P1_RIGHT = {"terms": [
    {"term": "113學年度第1學期", "earned_credits": 14, "courses": [    # 模型在這裡編了一個錯的實得學分
        course("IEFM302000", "作業研究二", 3, "@D"), course("CS 135500", "計算機程式設計一", 3, "$A+")]},
]}
P2_LEFT = {"terms": [
    {"term": "接續", "earned_credits": 5, "courses": [course("GE 120000", "科技與社會", 2, "A-")]},   # 統計在接續這段
    {"term": "113學年度第2學期", "leave": True},
]}
P2_RIGHT = {"remarks": "備註：轉學：112學年度上學期轉入；印製日期：115年10月01日，第2之2頁；**以下選修**", "terms": [
    {"term": "113學年度暑期課程", "earned_credits": 2, "courses": [course("WZ 200500", "文學經典", 2, "A-")]},
]}
P2_RIGHT_EMPTY_ROW = {"term": "接續", "courses": [course("", "", 0, "")]}          # 模型對空白欄會吐出空的一列
REPLIES = [HEADER, col(P1_LEFT["terms"]), col(P1_RIGHT["terms"]), col(P2_LEFT["terms"]),
           col(P2_RIGHT["terms"] + [P2_RIGHT_EMPTY_ROW], P2_RIGHT["remarks"])]


def fake_llm(replies=REPLIES):
    return FakeLLM([response(json.dumps(r, ensure_ascii=False)) for r in replies])


def blank(w=300, h=420):
    return Image.new("RGB", (w, h), "white")


# ---------------------------------------------------------------- 正規化

def test_semester_code_and_grade():
    assert semester_code("113學年度第1學期") == "11310"
    assert semester_code("114 學年度 第 2 學期 (115年2月至115年6月)") == "11420"
    assert semester_code("114學年度暑期課程") == "11430"
    assert semester_code("接續") is None
    assert parse_grade("#A+") == ("A+", "#") and parse_grade("$ A-") == ("A-", "$")
    assert parse_grade("@D") == ("D", "@") and parse_grade("B＋") == ("B+", "")


def test_split_code_fixes_ocr_confusions():
    assert split_code("CS 135500") == ("CS", "1355")
    assert split_code("IEEM2O1000") == ("IEEM", "2010")         # 字母 O 讀成數字的位置
    assert split_code("1EEM201000") == ("IEEM", "2010")         # 數字 1 讀成字母的位置
    assert split_code("E 100104") == ("E", "1001")
    assert split_code("IEEM2010") == ("IEEM", "2010")           # 沒有班別
    assert split_code("看不清楚") is None


def test_resolve_subject():
    assert resolve_subject("IEEM101000", "工業工程導論", KNOWN) == ("IEEM1010", None)
    code, note = resolve_subject("IEFM302000", "作業研究二", KNOWN)
    assert code == "IEEM3020" and "修正為 IEEM3020" in note
    code, note = resolve_subject("「EEM305000", "人因工程一", KNOWN)
    assert code == "IEEM3050"
    code, note = resolve_subject("XYZ999900", "不存在的課", KNOWN)
    assert code == "XYZ9999" and "照原樣保留" in note


# ---------------------------------------------------------------- 讀圖

def test_vlm_reads_header_and_columns():
    llm = fake_llm()
    parsed = parse_with_vlm(llm, [blank(), blank()])
    assert len(llm.requests) == 5                               # 第 1 頁表頭＋左右欄，第 2 頁只讀左右欄
    first = llm.requests[0]
    assert first["chat_template_kwargs"]["enable_thinking"] is False
    assert first["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert first["response_format"]["json_schema"]["name"] == "VlmHeader"
    assert llm.requests[1]["response_format"]["json_schema"]["name"] == "VlmColumn"
    schema = llm.requests[1]["response_format"]["json_schema"]["schema"]
    assert set(schema["$defs"]["VlmTerm"]["required"]) == {"term", "leave", "transfer_credits", "earned_credits", "courses"}
    assert parsed.method == "vlm" and parsed.student_id == "112999001"
    assert parsed.remarks == "轉學：112學年度上學期轉入"
    assert [semester_code(t.term) for t in parsed.terms] == ["11110", "11210", "11220", "11310", "11320", "11330"]
    assert all(c.title for t in parsed.terms for c in t.courses)          # 空白的列丟掉了
    t113 = parsed.terms[3]                                      # 跨頁的學期接起來了
    assert [c.title for c in t113.courses] == ["作業研究二", "計算機程式設計一", "科技與社會"]
    assert t113.earned_credits == 5                             # 後面（接續）讀到的統計優先
    assert parsed.leave_terms == 2 and parsed.transfer_credits == 9


def test_vlm_failure_is_a_warning():
    llm = FakeLLM([response(json.dumps(HEADER)), LLMError("逾時"), response(json.dumps(REPLIES[2]))])
    parsed = parse_with_vlm(llm, [blank()])
    assert len(parsed.calls) == 2 and "第 1 頁第 2 部分讀取失敗" in parsed.warnings[0]


def test_build_profile():
    parsed = parse_with_vlm(fake_llm(), [blank(), blank()])
    profile, warnings = build_profile(parsed, KNOWN, dept="IEEM", degree="學士班", target_semester="11520")
    assert profile.entry_year == 112 and profile.year_level() == 3   # 115-112+1 = 4，休學一年 → 3
    by_code = {t.subject_code: t for t in profile.taken}
    assert by_code["IEEM3020"].passed is False and by_code["IEEM3020"].grade == "@D"
    assert by_code["CS1355"].grade == "$A+" and by_code["CS1355"].passed
    assert by_code["TR-11110"].credits == 9 and by_code["TR-11110"].passed
    assert profile.earned_credits() == 9 + 7 + 3 + 2 + 2
    assert any("修正為 IEEM3020" in w for w in warnings)
    assert any("年級從 4 改為 3" in w for w in warnings)
    assert any("抵免學分共 9 學分" in w for w in warnings)
    assert not any("實得學分" in w for w in warnings)              # 每學期學分都對得上


def test_earned_credit_mismatch_is_reported():
    page = TranscriptPage.model_validate({"terms": [{"term": "113學年度第1學期", "earned_credits": 6, "courses": [
        course("CS 135500", "計算機程式設計一", 3, "A")]}]})
    _, warnings = to_taken(merge_pages([page]), KNOWN)
    assert warnings == ["113學年度第1學期：讀到的及格學分合計 3，成績單寫實得學分 6，可能有課漏讀或讀錯，請核對"]


def test_student_id_is_required():
    parsed = merge_pages([TranscriptPage.model_validate(col(P1_LEFT["terms"]))])
    with pytest.raises(ValueError):
        build_profile(parsed, KNOWN, dept="IEEM", degree="學士班", target_semester="11520")
    profile, _ = build_profile(parsed, KNOWN, dept="IEEM", degree="學士班", target_semester="11520",
                               student_id="112999001")
    assert profile.entry_year == 112


def test_suggested_grade_level():
    assert suggested_grade_level(111, "11520", 0) == 5
    assert suggested_grade_level(111, "11520", 2) == 4
    assert suggested_grade_level(111, "11520", 3) == 4


# ---------------------------------------------------------------- 文字層

COLUMNS = [
    "學號 112999001 姓名 測試\n入學年月 112年9月\n112學年度第1學期(112年9月至113年1月)\n"
    "IEEM101000 工業工程導論 3 #A 60.10\nMATH101001 微積分一 4 B+ 55.00\n**以下選修**\n"
    "PE 111001 大一體育 0 A 50.00\n等級制成績平均：4.00 班排名：1/70\n實得學分：7 累計學分數：7 操行：A\n"
    "113學年度第1學期(113年9月至114年1月)\nCS 135500 計算機程式設計一 3 $A+ 58.15",
    "GE 120000 科技與社會 2 A- 52.00\n實得學分：5 累計學分數：12\n備註：轉學：112學年度上學期轉入。",
]


def test_parse_text_layer():
    parsed = parse_text(COLUMNS)
    assert parsed.method == "text" and parsed.student_id == "112999001" and parsed.entry == "112年9月"
    assert [(semester_code(t.term), len(t.courses), t.earned_credits) for t in parsed.terms] == [
        ("11210", 3, 7), ("11310", 2, 5)]
    assert text_is_reliable(parsed, KNOWN)


def test_unreliable_text_layer():
    garbled = ["學號 112999001\n113星年南第磾期\nIEFM307100 會計學 3 Bt- 47.33"]
    assert not text_is_reliable(parse_text(garbled), KNOWN)
    wrong_sum = [COLUMNS[0], COLUMNS[1].replace("實得學分：5", "實得學分：8")]
    assert not text_is_reliable(parse_text(wrong_sum), KNOWN)


def test_parse_transcript_routes_to_vlm():
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(595, 842)
    buf = io.BytesIO()
    pdf.save(buf)
    data = buf.getvalue()
    parsed = parse_transcript(data, "scan.pdf", fake_llm(REPLIES[:3]), KNOWN)    # 沒有文字層 → 讀圖
    assert parsed.method == "vlm" and len(parsed.calls) == 3
    with pytest.raises(LLMError):
        parse_transcript(data, "scan.pdf", None, KNOWN)
    png = io.BytesIO()
    blank(420, 300).save(png, format="PNG")                                     # 橫的截圖 → 不切欄
    parsed = parse_transcript(png.getvalue(), "photo.png", fake_llm(REPLIES[:2]), KNOWN)   # 截圖：表頭＋內容各問一次
    assert parsed.method == "vlm" and parsed.student_id == "112999001" and len(parsed.calls) == 2
    assert [semester_code(t.term) for t in parsed.terms] == ["11110", "11210", "11220"]


def test_clean_remarks():
    from planner.tools.transcript import clean_remarks
    raw = ("轉學：112學年度上學期轉入。書卷獎：114下；1.本表僅供查驗畢業資格使用。2.暑修成績不列入當學期之平均"
           "3.@不及格 4.#英文授課；印製日期：115年10月01日，第1之2頁；**以下選修**")
    assert clean_remarks(raw) == "轉學：112學年度上學期轉入。書卷獎：114下"
    assert clean_remarks("備註：轉學：112學年度上學期轉入") == "轉學：112學年度上學期轉入"
    assert clean_remarks("") == ""


def test_split_columns_modes():
    from PIL import Image
    from planner.tools.transcript import split_columns
    img = Image.new("RGB", (1000, 2000), "white")
    head, left, right = split_columns(img)                      # 圖片（翻拍）：全高
    assert head.size == (1000, 500) and left.size == (520, 2000) and right.size == (520, 2000)
    head, left, right = split_columns(img, full_height=False)   # PDF：從表頭底下開始
    assert head.size == (1000, 400) and left.size == (510, 1640) and right.size == (510, 1640)


def test_fix_misplaced_continuation():
    """12/1 真實掃描：右欄最上面是上一學期的統計，模型把下一學期的 9 門課也算到「接續」底下。"""
    from planner.tools.transcript import TranscriptCourse, TranscriptPage, TranscriptTerm, fix_misplaced_continuation

    def course(code, credits, grade="A"):
        return TranscriptCourse(code=code, title=code, credits=credits, grade=grade)

    left = TranscriptPage(terms=[TranscriptTerm(term="113學年度第1學期", courses=[course("A1", 3), course("A2", 2)])])
    right = TranscriptPage(terms=[
        TranscriptTerm(term="接續", earned_credits=5, courses=[course("B1", 3), course("B2", 3), course("B3", 1, "D")]),
        TranscriptTerm(term="113學年度第2學期", earned_credits=6),
        TranscriptTerm(term="114學年度第1學期", earned_credits=3, courses=[course("C1", 3)])])
    notes = fix_misplaced_continuation([left, right])
    assert [c.code for c in right.terms[1].courses] == ["B1", "B2", "B3"] and right.terms[0].courses == []
    assert notes == ["113學年度第2學期：3 門課原本被接到上一學期，依實得學分移回"]

    # 實得學分對不上（例如課真的是跨欄的上一學期）就不動
    right2 = TranscriptPage(terms=[
        TranscriptTerm(term="接續", earned_credits=11, courses=[course("B1", 3), course("B2", 3)]),
        TranscriptTerm(term="113學年度第2學期", earned_credits=6)])
    assert fix_misplaced_continuation([left, right2]) == [] and len(right2.terms[0].courses) == 2
