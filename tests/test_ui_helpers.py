from datetime import date

from planner.models import Candidate, Plan
from planner.ui.export import plan_csv, plan_ics
from planner.ui.timetable import render_timetable, table_height

CANDS = [
    Candidate(course_id="11520IEEM310000", title="人因工程", credits=3, slots=["M5", "M6", "W3"],
              category="required", fills_group="系定必修", relevance=1),
    Candidate(course_id="11520IEEM350100", title="機器學習<導論>", credits=3, slots=["Ra", "Rb", "Rc"],
              category="dept_elective", fills_group="專業選修", relevance=0.8),
    Candidate(course_id="11520GENE140000", title="專題", credits=2, slots=[], category="ge",
              fills_group="核心通識", relevance=0.3),
]
PLAN = Plan(plan_id="A", course_ids=[c.course_id for c in CANDS] + ["11520XXXX000000"],
            reasons=[{"course_id": "11520IEEM310000", "reason": "必修，補缺口"}], tradeoff="t")


def test_timetable_html():
    out = render_timetable(PLAN.course_ids, CANDS, free_days=["F"], highlight=["11520IEEM350100"])
    assert out.count('rowspan="2"') == 1                          # 人因工程週一 5–6 合併成一格
    assert "5–6 節" in out and "3 節" in out and "a–c 節" in out
    assert "機器學習&lt;導論&gt;" in out                         # 課名有跳脫
    assert "border:2px solid #dc2626" in out                     # 標記的課
    assert "週五空出" in out and "沒有固定時間：專題" in out
    assert "<th>週六</th>" not in out
    assert table_height(PLAN.course_ids, CANDS) > table_height(["11520IEEM310000"], CANDS)


def test_csv():
    text = plan_csv(PLAN, CANDS)
    assert text.startswith("﻿方案,科號,課名")
    assert "A,11520IEEM310000,人因工程,3,M5M6W3,週一 5-6（下午 13:20–15:10）、週三 3（上午 10:10–11:00）,必修,系定必修,必修，補缺口" in text
    assert "11520XXXX000000" in text


def test_ics():
    text = plan_ics(PLAN, CANDS, first_monday=date(2027, 2, 24), weeks=16)   # 不是星期一 → 往前找
    assert text.startswith("BEGIN:VCALENDAR\r\n") and text.endswith("END:VCALENDAR\r\n")
    assert text.count("BEGIN:VEVENT") == 3                       # 週一 5–6、週三 3、週四 a–c；沒時間的不放
    assert "DTSTART;TZID=Asia/Taipei:20270222T132000" in text and "DTEND;TZID=Asia/Taipei:20270222T151000" in text
    assert "DTSTART;TZID=Asia/Taipei:20270225T183000" in text and "DTEND;TZID=Asia/Taipei:20270225T212000" in text
    assert "RRULE:FREQ=WEEKLY;COUNT=16" in text and "SUMMARY:機器學習<導論>" in text


def test_ics_escape():
    from planner.ui.export import _esc
    bs = chr(92)
    assert _esc("a;b,c" + bs + "d\ne") == "a" + bs + ";b" + bs + ",c" + bs * 2 + "d" + bs + "ne"
