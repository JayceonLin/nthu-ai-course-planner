"""匯出：方案 → CSV（試算表）與 .ics（行事曆，每週重複）。"""

from __future__ import annotations

import csv
import io
from datetime import date, datetime, timedelta, timezone

from planner.agents.scheduler import CATEGORY_NAMES
from planner.models import Candidate, Plan
from planner.timecode import DAYS, PERIOD_TIMES, PERIODS, describe_slots, to_timecode


def plan_csv(plan: Plan, candidates: list[Candidate]) -> str:
    info = {c.course_id: c for c in candidates}
    reasons = {r.course_id: r.reason for r in plan.reasons}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["方案", "科號", "課名", "學分", "時間碼", "上課時間", "類別", "補哪個缺口", "選課理由"])
    for cid in plan.course_ids:
        c = info.get(cid)
        if c is None:
            w.writerow([plan.plan_id, cid, "", "", "", "", "", "", reasons.get(cid, "")])
            continue
        w.writerow([plan.plan_id, cid, c.title, f"{c.credits:g}", to_timecode(c.slots),
                    describe_slots(c.slots) if c.slots else "無固定時間", CATEGORY_NAMES[c.category],
                    c.fills_group, reasons.get(cid, "")])
    return "\ufeff" + buf.getvalue()          # 加 BOM，Excel 打開中文才不會亂碼


def _runs(periods: list[str]) -> list[tuple[str, str]]:
    idx = sorted(PERIODS.index(p) for p in periods)
    out: list[list[int]] = []
    for i in idx:
        if out and i == out[-1][-1] + 1:
            out[-1].append(i)
        else:
            out.append([i])
    return [(PERIODS[r[0]], PERIODS[r[-1]]) for r in out]


def _esc(text: str) -> str:
    """iCalendar 文字要跳脫反斜線、分號、逗號與換行。"""
    for a, b in (("\\", "\\\\"), (";", "\\;"), (",", "\\,"), ("\n", "\\n")):
        text = text.replace(a, b)
    return text


def plan_ics(plan: Plan, candidates: list[Candidate], *, first_monday: date, weeks: int = 16,
             calendar_name: str = "下學期課表") -> str:
    """每門課每個上課時段一個每週重複的事件（台北時間），從 first_monday 那週開始、共 weeks 週。"""
    if first_monday.weekday() != 0:
        first_monday -= timedelta(days=first_monday.weekday())
    info = {c.course_id: c for c in candidates}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//course-planner//NTHU//ZH-TW", "CALSCALE:GREGORIAN",
             f"X-WR-CALNAME:{_esc(calendar_name)}", "X-WR-TIMEZONE:Asia/Taipei",
             "BEGIN:VTIMEZONE", "TZID:Asia/Taipei", "BEGIN:STANDARD", "DTSTART:19700101T000000",
             "TZOFFSETFROM:+0800", "TZOFFSETTO:+0800", "TZNAME:CST", "END:STANDARD", "END:VTIMEZONE"]
    for cid in plan.course_ids:
        c = info.get(cid)
        if c is None or not c.slots:
            continue
        for d in DAYS:
            periods = [s[1] for s in c.slots if s[0] == d]
            for first, last in _runs(periods):
                day = first_monday + timedelta(days=DAYS.index(d))
                start = PERIOD_TIMES[first][0].replace(":", "")
                end = PERIOD_TIMES[last][1].replace(":", "")
                lines += ["BEGIN:VEVENT", f"UID:{cid}-{d}{first}-{plan.plan_id}@course-planner", f"DTSTAMP:{stamp}",
                          f"DTSTART;TZID=Asia/Taipei:{day:%Y%m%d}T{start}00",
                          f"DTEND;TZID=Asia/Taipei:{day:%Y%m%d}T{end}00",
                          f"RRULE:FREQ=WEEKLY;COUNT={weeks}",
                          f"SUMMARY:{_esc(c.title)}",
                          f"DESCRIPTION:{_esc(f'{cid}｜{c.credits:g} 學分｜{CATEGORY_NAMES[c.category]}｜補 {c.fills_group}')}",
                          "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"
