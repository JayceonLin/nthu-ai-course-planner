"""示範資料：虛構的工工系課表、科目表、先修與抵免關係。

真實的清大開課資料與科目表匯入之前，用這份資料開發與測試整個流程。
課名與科號都是虛構的，只模仿清大格式（科號 = 學期 5 碼 + 系所 4 碼 + 課號 4 碼 + 班別 2 碼）。

刻意放進去的狀況：
- 作業研究（T3T4R4）與品質管理（T3T4R3）兩門必修衝堂（測試人物 P6）
- 機器學習導論、計算機程式設計各有兩個班，其中一班在週五
- 研究所課程（5xxx）標題含「深度學習」「機器學習」，學士班不該被選進候選
- 先修：系統模擬要先修工程統計、進階排程要先修作業研究 …
- 抵免：IEEM2100（舊課名）= 作業研究、IEEM2350（舊課名）= 工程統計
"""

from __future__ import annotations

import sqlite3

from planner import db
from planner.models import Course, RequirementGroup

SEMESTER = "11520"
ENTRY_YEARS = (111, 112, 113, 114)

# (科號, 科目代碼, 開課系所, 課名, 學分, 時間碼, 通識類別, 課程簡介)
COURSES: list[tuple[str, str, str, str, float, str, str | None, str]] = [
    # 系定必修
    ("11520IEEM101000", "IEEM1010", "IEEM", "工業工程導論", 3, "T1T2R2", None, "介紹工業工程的領域與方法。"),
    ("11520MATH102000", "MATH1020", "MATH", "微積分二", 4, "M1M2R1W2", None, "多變數微積分與級數。"),
    ("11520IEEM201000", "IEEM2010", "IEEM", "工程經濟", 3, "M7M8W8", None, "現金流量、投資評估與折舊。"),
    ("11520IEEM220100", "IEEM2201", "IEEM", "作業研究", 3, "T3T4R4", None, "線性規劃、單形法、對偶與敏感度分析。"),
    ("11520IEEM230000", "IEEM2300", "IEEM", "工程統計", 3, "M3M4W4", None, "機率分配、估計、假設檢定與迴歸。"),
    ("11520IEEM240000", "IEEM2400", "IEEM", "生產計畫與管制", 3, "W5W6R5", None, "需求預測、MRP、存貨與產能規劃。"),
    ("11520IEEM310000", "IEEM3100", "IEEM", "人因工程", 3, "M5M6W3", None, "人體計測、工作設計與人機介面。"),
    ("11520IEEM320000", "IEEM3200", "IEEM", "品質管理", 3, "T3T4R3", None, "統計製程管制、抽樣檢驗與六標準差。"),
    ("11520IEEM330000", "IEEM3300", "IEEM", "系統模擬", 3, "F3F4R6", None, "離散事件模擬、輸入分析與模擬實驗設計。"),
    ("11520EECS100101", "EECS1001", "EECS", "計算機程式設計", 3, "T7T8R7", None, "Python 程式設計基礎。"),
    ("11520EECS100102", "EECS1001", "EECS", "計算機程式設計", 3, "W7W8F7", None, "Python 程式設計基礎。"),
    # 系選修
    ("11520IEEM350101", "IEEM3501", "IEEM", "機器學習導論", 3, "T5T6R6", None, "監督式與非監督式學習、模型評估，以製造資料為例。"),
    ("11520IEEM350102", "IEEM3501", "IEEM", "機器學習導論", 3, "F2F3F4", None, "監督式與非監督式學習、模型評估，以製造資料為例。"),
    ("11520IEEM360000", "IEEM3600", "IEEM", "最佳化方法", 3, "W5W6W7", None, "非線性規劃、整數規劃與啟發式演算法。"),
    ("11520IEEM370000", "IEEM3700", "IEEM", "供應鏈管理", 3, "M5M6R2", None, "供應鏈設計、配送網路與牛鞭效應。"),
    ("11520IEEM380000", "IEEM3800", "IEEM", "資料庫系統", 3, "W3W4F4", None, "關聯式資料庫、SQL 與資料倉儲。"),
    ("11520IEEM390000", "IEEM3900", "IEEM", "專案管理", 2, "W8W9", None, "專案排程、要徑法與風險管理。"),
    ("11520IEEM420000", "IEEM4200", "IEEM", "進階排程", 3, "R7R8R9", None, "機台排程、派工法則與排程演算法。"),
    ("11520IEEM430000", "IEEM4300", "IEEM", "數據分析實務", 3, "T7T8T9", None, "以 Python 做資料清理、視覺化與預測模型。"),
    ("11520IEEM440000", "IEEM4400", "IEEM", "智慧製造", 3, "F5F6F7", None, "物聯網、數位孿生與 AI 在工廠的應用。"),
    ("11520STAT310000", "STAT3100", "STAT", "資料探勘", 3, "M7M8M9", None, "分類、分群、關聯規則與機器學習模型。"),
    ("11520IEEM410000", "IEEM4100", "IEEM", "專題研究", 2, "", None, "在指導教授下進行專題研究。"),
    # 研究所課程（學士班不列入候選）
    ("11520IEEM561000", "IEEM5610", "IEEM", "深度學習與製造應用", 3, "W2W3W4", None, "深度學習模型在製造的應用。"),
    ("11520EECS540000", "EECS5400", "EECS", "機器學習理論", 3, "T2T3T4", None, "學習理論、泛化與最佳化。"),
    # 外系
    ("11520EECS360000", "EECS3600", "EECS", "人工智慧概論", 3, "F6F7F8", None, "搜尋、知識表示、機器學習與深度學習入門。"),
    ("11520EECS204000", "EECS2040", "EECS", "資料結構", 3, "T5T6R5", None, "陣列、串列、樹、圖與演算法分析。"),
    ("11520ECON200000", "ECON2000", "ECON", "個體經濟學", 3, "W1W2F1", None, "消費者與廠商行為、市場結構。"),
    ("11520LANG200000", "LANG2000", "LANG", "英文寫作", 2, "M1M2", None, "學術英文寫作。"),
    # 通識
    ("11520GENE110000", "GENE1100", "GENE", "科技與社會", 2, "F7F8", "核心通識 二", "科技發展對社會的影響。"),
    ("11520GENE120000", "GENE1200", "GENE", "哲學與人生", 2, "MaMb", "核心通識 一", "哲學思考與人生議題。"),
    ("11520GENE130000", "GENE1300", "GENE", "藝術欣賞", 2, "W8W9", "核心通識 四", "繪畫、建築與音樂欣賞。"),
    ("11520GENE140000", "GENE1400", "GENE", "人工智慧與社會", 2, "TnRn", "核心通識 二", "人工智慧的倫理、法律與社會影響。"),
    ("11520GENE150000", "GENE1500", "GENE", "環境與永續", 2, "R5R6", "核心通識 三", "氣候變遷與永續發展。"),
    ("11520GENE210000", "GENE2100", "GENE", "心理學導論", 2, "T9Ta", "選修通識", "心理學的基本概念。"),
    ("11520GENE220000", "GENE2200", "GENE", "電影與文化", 2, "WaWb", "選修通識", "從電影看文化與社會。"),
    ("11520GENE230000", "GENE2300", "GENE", "數位行銷", 2, "F3F4", "選修通識", "社群媒體與數位行銷策略。"),
]

REQUIRED = ["IEEM1010", "MATH1010", "MATH1020", "IEEM2010", "IEEM2201", "IEEM2300",
            "IEEM2400", "IEEM3100", "IEEM3200", "IEEM3300", "EECS1001"]
ELECTIVE_POOL = ["IEEM3501", "IEEM3600", "IEEM3700", "IEEM3800", "IEEM3900", "IEEM4200",
                 "IEEM4300", "IEEM4400", "STAT3100", "IEEM4100"]

PREREQUISITES = [
    ("MATH1020", "MATH1010"),
    ("IEEM3600", "MATH1010"),
    ("IEEM3300", "IEEM2300"),
    ("IEEM4200", "IEEM2201"),
    ("IEEM3501", "EECS1001"),
    ("IEEM4300", "EECS1001"),
]
EQUIVALENCES = [
    ("IEEM2100", "IEEM2201", "舊課名：作業研究（一）"),
    ("IEEM2350", "IEEM2300", "舊課名：機率與統計"),
]
REPEATABLE = ["IEEM4100"]


def make_courses() -> list[Course]:
    return [
        Course(course_id=cid, semester=SEMESTER, subject_code=sc, dept=dept, title=title, credits=cr,
               time_code=tc, ge_category=ge, syllabus=desc)
        for cid, sc, dept, title, cr, tc, ge, desc in COURSES
    ]


def make_groups(entry_year: int) -> list[RequirementGroup]:
    pid = f"IEEM-BS-{entry_year}"
    ref = f"{entry_year} 學年度工工系學士班必修科目表（示範資料）"
    return [
        RequirementGroup(group_id=f"{pid}-REQ", program_id=pid, name="系定必修", kind="required",
                         min_credits=35, subjects=REQUIRED, source_ref=ref),
        RequirementGroup(group_id=f"{pid}-ELEC", program_id=pid, name="系選修", kind="elective_pool",
                         min_credits=15, subjects=ELECTIVE_POOL, source_ref=ref),
        RequirementGroup(group_id=f"{pid}-GEC", program_id=pid, name="核心通識", kind="ge",
                         min_credits=8, ge_category="核心通識", source_ref=ref),
        RequirementGroup(group_id=f"{pid}-GEE", program_id=pid, name="選修通識", kind="ge",
                         min_credits=4, ge_category="選修通識", source_ref=ref),
    ]


def seed_demo(conn: sqlite3.Connection) -> None:
    """把示範資料寫進資料庫（可重複執行）。"""
    db.upsert_courses(conn, make_courses())
    for year in ENTRY_YEARS:
        db.upsert_program(conn, f"IEEM-BS-{year}", dept="IEEM", degree="學士班", entry_year=year, total_credits=128)
        db.upsert_requirement_groups(conn, make_groups(year))
    db.add_prerequisites(conn, PREREQUISITES)
    db.add_equivalences(conn, EQUIVALENCES)
