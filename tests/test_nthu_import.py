import importlib.util
import json
from pathlib import Path

import pytest

from planner import db
from planner.models import Course
from planner.nthu_import import (
    build,
    is_topic_course,
    make_proxy,
    normalize_ge,
    normalize_record,
    parse_course_id,
    parse_prereq_html,
    parse_teachers,
    parse_time_room,
    read_sources,
)

ROOT = Path(__file__).resolve().parent.parent

# 依真實資料格式縮減的範例
LATEST = [
    {"科號": "11510IEEM301000", "課程中文名稱": "作業研究一", "課程英文名稱": "Operations Research I", "學分數": "3",
     "人限": "80", "通識類別": "", "停開註記": "", "教室與上課時間": "ENG I工一 107\tT7T8T9\n",
     "授課教師": "王小明\tWANG, XIAO-MING\n李大華\tLEE, DA-HUA\n", "備註": " ",
     "擋修說明": "<div>\n  擋修對象 : 大學部 <br>\n  先修科目 : <BR><BR>線性代數-成績需C-以上<BR>工程數學一：線性代數-成績需C-以上"
             "<BR><br>上述條件任選一科，則不擋修。</div>",
     "必選修說明": "工工系113B  必修\t"},
    {"科號": "11510IEEM201000", "課程中文名稱": "線性代數", "學分數": "3", "教室與上課時間": "ENG I工一 103\tM3M4W2\n",
     "授課教師": "", "必選修說明": "工工系114B  必修\t", "停開註記": ""},
    {"科號": "11510LANG200001", "課程中文名稱": "中高級選讀英文-科普閱讀", "學分數": "2",
     "教室與上課時間": "綜三\tM5M6\n", "停開註記": ""},
    {"科號": "11510GEC 110300", "課程中文名稱": "價值與實踐", "學分數": "3", "通識類別": "核心通識Core GE courses1",
     "教室與上課時間": "人社\tR3R4\n", "停開註記": ""},
    {"科號": "11510XYZ 999900", "課程中文名稱": "停開的課", "學分數": "2", "教室與上課時間": "", "停開註記": "停開"},
]
OLD = {"工作表1": [
    {"科號": "11320IEEM302000", "中文課名": "作業研究二", "學分": 3, "上課時間": "W3W4F3", "教室": "工一107",
     "教師": "王小明", "此課程已列入之系所班別": "工工系112B  必修"},
    {"科號": "11320LANG200005", "中文課名": "中高級選讀英文-短篇故事選讀", "學分": 2, "上課時間": "M7M8", "教室": "綜三"},
    {"科號": "11320QQ  100000", "中文課名": "時間怪怪的課", "學分": 1, "上課時間": "SINICA中研院"},
]}


def test_parse_course_id():
    assert parse_course_id("11510AES 450100") == ("11510", "AES", "4501", "00")
    assert parse_course_id("11510IEEM301000") == ("11510", "IEEM", "3010", "00")
    assert parse_course_id("bad") is None


def test_normalize_ge():
    assert normalize_ge("核心通識Core GE courses 3") == "核心通識 3"
    assert normalize_ge("核心通識Core GE courses1") == "核心通識 1"
    assert normalize_ge("社會科學領域 Elective GE course: Social Sciences") == "選修通識 社會"
    assert normalize_ge("") is None


def test_time_room_and_teachers():
    rec = normalize_record(LATEST[0])
    assert parse_time_room(rec) == ("T7T8T9", "ENG I工一 107")
    assert parse_teachers(rec["teacher"]) == "王小明、李大華"
    old = normalize_record(OLD["工作表1"][0])
    assert parse_time_room(old) == ("W3W4F3", "工一107")
    assert parse_teachers("陳之碩, 黃郁棻") == "陳之碩、黃郁棻"


def test_parse_prereq_any_vs_all():
    groups, grades = parse_prereq_html(LATEST[0]["擋修說明"])
    assert groups == [["線性代數", "工程數學一：線性代數"]] and grades["線性代數"] == "C-"
    groups, grades = parse_prereq_html("先修科目 : <BR><BR>工程統計-成績需D以上<BR>機率論<BR><br>上述條件一定要有，則不擋修。")
    assert groups == [["工程統計"], ["機率論"]] and grades == {"工程統計": "D"}
    groups, _ = parse_prereq_html("先修科目 : <BR>微積分一-成績需C-以上<BR>曾修微積分Ａ一(基本科目免修測試)<BR>上述條件任選一科")
    assert groups == [["微積分一"]]
    assert parse_prereq_html("") == ([], {})


def test_topic_course_detection():
    assert is_topic_course(["中高級選讀英文-科普閱讀", "中高級選讀英文-短篇故事選讀"])
    assert not is_topic_course(["微積分Ａ一", "微積分一(數學系)"])        # 分班不是重複修
    assert not is_topic_course(["工程圖學一", "工程圖學"])                 # 改名不是重複修


def test_build(tmp_path):
    (tmp_path / "open_course_data_latest.json").write_text(json.dumps(LATEST, ensure_ascii=False), encoding="utf-8-sig")
    (tmp_path / "11320.json").write_text(json.dumps(OLD, ensure_ascii=False), encoding="utf-8")
    result = build(read_sources(tmp_path))
    ids = {c.course_id for c in result.courses}
    assert "11510GEC110300" in ids and "11510XYZ999900" not in ids     # 去掉空白、略過停開
    assert result.report.stopped == 1
    assert result.report.bad_timecodes == [("11320QQ100000", "SINICA中研院")]
    oper = next(c for c in result.courses if c.course_id == "11510IEEM301000")
    assert (oper.subject_code, oper.credits, oper.time_code, oper.capacity) == ("IEEM3010", 3, "T7T8T9", 80)
    assert next(c for c in result.courses if c.subject_code == "GEC1103").ge_category == "核心通識 1"
    # 先修：課名換成課號，同系優先
    groups, grades = result.prerequisites["IEEM3010"]
    assert groups == [["IEEM2010"]] and grades == {"IEEM2010": "C-"}
    assert set(result.repeatable) == {"LANG2000"}
    assert result.tags["11320IEEM302000"] == "工工系112B  必修"


def test_proxy():
    c = Course(course_id="11320IEEM302000", semester="11320", subject_code="IEEM3020", dept="IEEM",
               title="作業研究二", credits=3, time_code="W3W4F3")
    [p] = make_proxy([c], target="11520", source="11320")
    assert p.course_id == "11520IEEM302000" and p.semester == "11520" and "暫代" in p.note
    assert make_proxy([c], target="11520", source="11310") == []


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scripts_end_to_end(tmp_path, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "open_course_data_latest.json").write_text(json.dumps(LATEST, ensure_ascii=False), encoding="utf-8-sig")
    (raw / "11320.json").write_text(json.dumps(OLD, ensure_ascii=False), encoding="utf-8")
    dbp = tmp_path / "courses.db"
    assert _load_script("import_courses").main(["--raw", str(raw), "--db", str(dbp), "--proxy", "11520=11320"]) == 0
    req_dir = tmp_path / "req"
    req_dir.mkdir()
    (req_dir / "IEEM-BS.json").write_text(json.dumps({
        "dept": "IEEM", "degree": "學士班", "entry_years": [112], "total_credits": 129,
        "groups": [
            {"key": "REQ", "name": "系定必修", "kind": "required", "min_credits": 6, "subjects": ["IEEM3010", "IEEM3020"]},
            {"key": "PRO", "name": "專業選修", "kind": "elective_pool", "min_credits": 21, "dept_pool": "IEEM"},
        ],
        "equivalences": [["IEEM3020", "IEEM3021", "測試"]],
    }, ensure_ascii=False), encoding="utf-8")
    assert _load_script("import_requirements").main(["--dir", str(req_dir), "--db", str(dbp)]) == 0
    conn = db.connect(dbp)
    assert len(db.load_courses(conn, "11520")) == 3                  # 暫代 11520 = 113 下的 3 門
    groups = {g.name: g for g in db.load_requirement_groups(conn, "IEEM-BS-112")}
    assert groups["專業選修"].subjects == ["IEEM2010"]                # IEEM 課扣掉必修
    assert db.load_repeatable(conn) == {"LANG2000"}
    assert ("IEEM3020", "IEEM3021") in db.load_equivalences(conn)
    conn.close()
    out = capsys.readouterr().out
    assert "時間碼解析失敗：1" in out and "暫代：11520 ← 11320（3 門）" in out


def test_real_requirements_json_is_consistent():
    """data/requirements/IEEM-BS.json：系定必修 66 + 經濟學原理 3 = 科目表的 69 學分。"""
    spec = json.loads((ROOT / "data" / "requirements" / "IEEM-BS.json").read_text(encoding="utf-8"))
    groups = {g["key"]: g for g in spec["groups"]}
    assert groups["REQ"]["min_credits"] + groups["ECON"]["min_credits"] == 69
    assert len(groups["REQ"]["subjects"]) == len(set(groups["REQ"]["subjects"])) == 25
    assert set(groups["REQ"]["subject_names"]) == set(groups["REQ"]["subjects"])
