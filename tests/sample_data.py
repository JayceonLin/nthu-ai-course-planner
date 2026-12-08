"""共用測試資料。課程、科號與學生紀錄都是虛構的，只模仿清大的格式。

本學期課表（11520）：

    科號              科目代碼   課名          學分  時間
    11520IEEM220100   IEEM2201   作業研究       3    T3T4R4
    11520IEEM230000   IEEM2300   工程統計       3    M3M4W4
    11520IEEM350101   IEEM3501   機器學習導論   3    T4R3R4   ← 與作業研究衝 T4、R4
    11520IEEM350102   IEEM3501   機器學習導論   3    F2F3F4   ← 同科目另一班
    11520IEEM360000   IEEM3600   最佳化方法     3    W5W6W7   ← 先修 MATH1010（已及格）
    11520IEEM420000   IEEM4200   進階排程       3    R7R8R9   ← 先修 IEEM2201（未修）
    11520STAT310000   STAT3100   資料探勘       3    M7M8M9
    11520GENE110000   GENE1100   科技與社會     2    F7F8
    11520IEEM410000   IEEM4100   專題研究       2    （無固定時間，可重複修）
    11520EECS100100   EECS1001   計算機程式設計 3    T7T8R7

抵免：IEEM2100（舊課名）= IEEM2201
"""

from planner.models import Course, Plan

SEM = "11520"

_COURSES = [
    ("11520IEEM220100", "IEEM2201", "IEEM", "作業研究", 3, "T3T4R4"),
    ("11520IEEM230000", "IEEM2300", "IEEM", "工程統計", 3, "M3M4W4"),
    ("11520IEEM350101", "IEEM3501", "IEEM", "機器學習導論", 3, "T4R3R4"),
    ("11520IEEM350102", "IEEM3501", "IEEM", "機器學習導論", 3, "F2F3F4"),
    ("11520IEEM360000", "IEEM3600", "IEEM", "最佳化方法", 3, "W5W6W7"),
    ("11520IEEM420000", "IEEM4200", "IEEM", "進階排程", 3, "R7R8R9"),
    ("11520STAT310000", "STAT3100", "STAT", "資料探勘", 3, "M7M8M9"),
    ("11520GENE110000", "GENE1100", "GENE", "科技與社會", 2, "F7F8"),
    ("11520IEEM410000", "IEEM4100", "IEEM", "專題研究", 2, ""),
    ("11520EECS100100", "EECS1001", "EECS", "計算機程式設計", 3, "T7T8R7"),
]

PREREQUISITES = [("IEEM3600", "MATH1010"), ("IEEM4200", "IEEM2201")]
EQUIVALENCES = [("IEEM2100", "IEEM2201", "舊課名：作業研究（一）")]

# 方便測試引用的科號
OR_ = "11520IEEM220100"
STATS = "11520IEEM230000"
ML_TUE = "11520IEEM350101"
ML_FRI = "11520IEEM350102"
OPT = "11520IEEM360000"
SCHED = "11520IEEM420000"
DM = "11520STAT310000"
GE = "11520GENE110000"
PROJ = "11520IEEM410000"
PROG = "11520EECS100100"


def make_courses() -> list[Course]:
    return [
        Course(course_id=cid, semester=SEM, subject_code=sc, dept=dept, title=title, credits=cr, time_code=tc)
        for cid, sc, dept, title, cr, tc in _COURSES
    ]


def plan(pid: str, *course_ids: str) -> Plan:
    return Plan(plan_id=pid, course_ids=list(course_ids), reasons=[], tradeoff="")
