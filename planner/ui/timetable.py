"""課表格子：方案 → HTML（星期 × 節次），依類別上色。"""

from __future__ import annotations

import html
from collections.abc import Iterable

from planner.models import Candidate
from planner.timecode import DAY_NAMES, PERIOD_TIMES, PERIODS, slot_index

CATEGORY_STYLE = {
    "required": ("必修", "#dbe5fb", "#1e3a8a"),
    "dept_elective": ("系選修", "#d7f0e5", "#14532d"),
    "ge": ("通識", "#f8e8c6", "#78350f"),
    "interest": ("興趣選修", "#e7e0f8", "#4c1d95"),
}

CSS = """
<style>
.tt{border-collapse:separate;border-spacing:4px;width:100%;table-layout:fixed;font-family:inherit}
.tt th{font-weight:600;font-size:14px;padding:4px;color:#334155}
.tt td.p{width:56px;font-size:12px;color:#64748b;vertical-align:top;text-align:left;padding:2px 4px}
.tt td.p b{display:block;font-size:13px;color:#334155}
.tt td.e{background:#f8fafc;border-radius:6px}
.tt td.free{background:repeating-linear-gradient(45deg,#f8fafc,#f8fafc 8px,#f1f5f9 8px,#f1f5f9 16px);
  border:1px dashed #cbd5e1;border-radius:8px;text-align:center;color:#64748b;font-size:13px}
.tt td.c{border-radius:8px;padding:6px 8px;vertical-align:top;font-size:13px;line-height:1.35}
.tt td.c .k{font-size:11px;opacity:.85}
.tt td.c .t{font-weight:700;font-size:14px;margin:2px 0}
.tt td.c .m{font-size:12px;opacity:.9}
.tt tr.noon td.p, .tt tr.noon td.e{height:14px}
.legend{display:flex;gap:16px;font-size:13px;color:#475569;margin-top:6px;flex-wrap:wrap}
.legend span i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:4px;vertical-align:-1px}
</style>
"""


def _runs(periods: list[str]) -> list[list[str]]:
    """同一天連續的節次合併：["2","3","4","6"] → [["2","3","4"], ["6"]]。"""
    idx = sorted(PERIODS.index(p) for p in periods)
    runs: list[list[int]] = []
    for i in idx:
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return [[PERIODS[i] for i in r] for r in runs]


def render_timetable(course_ids: Iterable[str], candidates: Iterable[Candidate], *,
                     free_days: Iterable[str] = (), highlight: Iterable[str] = ()) -> str:
    """一個方案的課表 HTML。free_days：學生要求空出的星期代碼（畫成斜線格）；highlight：要標紅框的課號。"""
    info = {c.course_id: c for c in candidates}
    courses = [info[c] for c in course_ids if c in info]
    highlight = set(highlight)
    free = [d for d in free_days]
    days = ["M", "T", "W", "R", "F"] + [d for d in "SU" if any(s[0] == d for c in courses for s in c.slots)]
    used = [s[1] for c in courses for s in c.slots]
    lo = min([PERIODS.index(p) for p in used] + [0])
    hi = max([PERIODS.index(p) for p in used] + [PERIODS.index("8")])
    rows = list(PERIODS[lo:hi + 1])

    # (節次, 星期) → 要畫的格子：("start", 課, 跨幾列) / ("skip",)
    cells: dict[tuple[str, str], tuple] = {}
    for c in courses:
        for d in {s[0] for s in c.slots}:
            for run in _runs([s[1] for s in c.slots if s[0] == d]):
                if (run[0], d) in cells:                  # 衝堂：後面那門只標記，不覆蓋
                    continue
                cells[(run[0], d)] = ("start", c, len(run), run)
                for p in run[1:]:
                    cells[(p, d)] = ("skip",)

    out = [CSS, '<table class="tt"><tr><th></th>' + "".join(f"<th>{DAY_NAMES[d]}</th>" for d in days) + "</tr>"]
    for i, p in enumerate(rows):
        start, _ = PERIOD_TIMES[p]
        label = "午" if p == "n" else p
        tr = '<tr class="noon">' if p == "n" else "<tr>"
        row = [tr, f'<td class="p"><b>{label}</b>{start if p != "n" else ""}</td>']
        for d in days:
            if d in free and not any(s[0] == d for c in courses for s in c.slots):
                if i == 0:
                    row.append(f'<td class="free" rowspan="{len(rows)}">{DAY_NAMES[d]}空出<br>符合你的需求</td>')
                continue
            cell = cells.get((p, d))
            if cell is None:
                row.append('<td class="e"></td>')
            elif cell[0] == "start":
                _, c, span, run = cell
                kind, bg, fg = CATEGORY_STYLE[c.category]
                border = "border:2px solid #dc2626;" if c.course_id in highlight else ""
                periods = run[0] if len(run) == 1 else f"{run[0]}–{run[-1]}"
                row.append(f'<td class="c" rowspan="{span}" style="background:{bg};color:{fg};{border}">'
                           f'<div class="k">{kind}</div><div class="t">{html.escape(c.title)}</div>'
                           f'<div class="m">{c.credits:g} 學分 · {periods} 節</div></td>')
        out.append("".join(row) + "</tr>")
    out.append("</table>")
    no_time = [c for c in courses if not c.slots]
    if no_time:
        out.append('<div class="legend">沒有固定時間：' + "、".join(html.escape(c.title) for c in no_time) + "</div>")
    out.append('<div class="legend">' + "".join(
        f'<span><i style="background:{bg}"></i>{name}</span>' for name, bg, _ in CATEGORY_STYLE.values()) + "</div>")
    return "\n".join(out)


def table_height(course_ids: Iterable[str], candidates: Iterable[Candidate]) -> int:
    """給 st.components.html 用的高度（像素）。"""
    info = {c.course_id: c for c in candidates}
    used = [s[1] for cid in course_ids if cid in info for s in info[cid].slots]
    lo = min([PERIODS.index(p) for p in used] + [0])
    hi = max([PERIODS.index(p) for p in used] + [PERIODS.index("8")])
    return 90 + (hi - lo + 1) * 58


def slot_order(slot: str) -> tuple[int, int]:
    return slot_index(slot)
