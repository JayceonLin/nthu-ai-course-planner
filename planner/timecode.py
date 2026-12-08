"""清華大學上課時間碼解析。

時間碼由「星期代碼 + 節次代碼」重複組成，例如 T3T4R3R4 = 週二 3、4 節 + 週四 3、4 節。

- 星期：M T W R F S U（週一到週日）
- 節次：1 2 3 4 n 5 6 7 8 9 a b c d（n 是中午，9 之後是傍晚與晚間）

資料來源：清大課務組「認識課號與課程代碼」頁面。

本模組統一用「節次格」字串表示一個時段，例如 "T3"、"Mn"、"Fa"：
第一個字是大寫星期代碼，第二個字是節次代碼（數字或小寫字母）。
"""

from __future__ import annotations

import re
from collections.abc import Iterable

DAYS = "MTWRFSU"
DAY_NAMES = dict(zip(DAYS, ["週一", "週二", "週三", "週四", "週五", "週六", "週日"]))
_DAY_ALIASES = {
    **{d: d for d in DAYS},
    **{name: d for d, name in DAY_NAMES.items()},
    **{name.replace("週", "星期"): d for d, name in DAY_NAMES.items()},
    **{name[-1]: d for d, name in DAY_NAMES.items()},
    "週天": "U", "星期天": "U", "天": "U",
    # 模型偶爾會用英文（12/1 實測：推理關閉時寫出 Fri、wed）
    **{en: d for d, names in zip(DAYS, [("mon", "monday"), ("tue", "tues", "tuesday"), ("wed", "wednesday"),
                                         ("thu", "thur", "thurs", "thursday"), ("fri", "friday"),
                                         ("sat", "saturday"), ("sun", "sunday")]) for en in names},
}

PERIODS = ("1", "2", "3", "4", "n", "5", "6", "7", "8", "9", "a", "b", "c", "d")
PERIOD_TIMES = {
    "1": ("08:00", "08:50"),
    "2": ("09:00", "09:50"),
    "3": ("10:10", "11:00"),
    "4": ("11:10", "12:00"),
    "n": ("12:10", "13:00"),
    "5": ("13:20", "14:10"),
    "6": ("14:20", "15:10"),
    "7": ("15:30", "16:20"),
    "8": ("16:30", "17:20"),
    "9": ("17:30", "18:20"),
    "a": ("18:30", "19:20"),
    "b": ("19:30", "20:20"),
    "c": ("20:30", "21:20"),
    "d": ("21:30", "22:20"),
}

# 學生常用的「上午 / 中午 / 下午 / 晚上」對應的節次，給限制條件轉換用。
DAY_PARTS = {
    "morning": ("1", "2", "3", "4"),
    "noon": ("n",),
    "afternoon": ("5", "6", "7", "8"),
    "evening": ("9", "a", "b", "c", "d"),
}

_SEPARATORS = re.compile(r"[\s,，、;；/]+")


class TimecodeError(ValueError):
    """時間碼格式錯誤。"""


def _slot_key(slot: str) -> tuple[int, int]:
    return DAYS.index(slot[0]), PERIODS.index(slot[1])


def _make_slot(day_ch: str, period_ch: str, source: str, pos: int) -> str:
    day = day_ch.upper()
    period = period_ch.lower()
    if day not in DAYS:
        raise TimecodeError(f"無法解析時間碼 {source!r}：第 {pos + 1} 個字元 {day_ch!r} 不是星期代碼（應為 {DAYS} 之一）")
    if period not in PERIODS:
        raise TimecodeError(f"無法解析時間碼 {source!r}：第 {pos + 2} 個字元 {period_ch!r} 不是節次代碼（應為 {''.join(PERIODS)} 之一）")
    return day + period


def parse_timecode(code: str | None) -> list[str]:
    """把時間碼字串拆成排序、去重後的節次格清單。

    >>> parse_timecode("T3T4R3R4")
    ['T3', 'T4', 'R3', 'R4']

    空字串或 None 代表沒有固定上課時間（例如專題、實習），回傳空清單。
    星期代碼與節次字母不分大小寫；空白、逗號、頓號會被忽略。
    """
    if code is None:
        return []
    compact = _SEPARATORS.sub("", code)
    if not compact:
        return []
    if len(compact) % 2:
        raise TimecodeError(f"無法解析時間碼 {code!r}：長度不是偶數，最後一個節次不完整")
    slots = {_make_slot(compact[i], compact[i + 1], code, i) for i in range(0, len(compact), 2)}
    return sorted(slots, key=_slot_key)


def normalize_slots(items: str | Iterable[str] | None) -> list[str]:
    """接受時間碼字串或字串清單（每個元素可以是 "F5" 或 "F5F6"），合併成標準節次格清單。"""
    if items is None:
        return []
    if isinstance(items, str):
        return parse_timecode(items)
    merged: set[str] = set()
    for item in items:
        merged.update(parse_timecode(item))
    return sorted(merged, key=_slot_key)


def to_timecode(slots: Iterable[str]) -> str:
    """節次格清單轉回清大時間碼字串。"""
    return "".join(normalize_slots(list(slots)))


def normalize_day(day: str) -> str:
    """把 "F"、"f"、"五"、"週五"、"星期五" 都轉成星期代碼 "F"。"""
    key = day.strip()
    if key.upper() in DAYS and len(key) == 1:
        return key.upper()
    if key in _DAY_ALIASES:
        return _DAY_ALIASES[key]
    if key.lower().rstrip(".") in _DAY_ALIASES:
        return _DAY_ALIASES[key.lower().rstrip(".")]
    raise TimecodeError(f"無法辨識星期 {day!r}")


def day_name(day: str) -> str:
    return DAY_NAMES[normalize_day(day)]


def day_slots(day: str, parts: Iterable[str] | None = None) -> list[str]:
    """某一天的所有節次格；parts 可指定 morning / noon / afternoon / evening。"""
    d = normalize_day(day)
    if parts is None:
        periods = PERIODS
    else:
        wanted = set()
        for part in parts:
            if part not in DAY_PARTS:
                raise ValueError(f"未知的時段 {part!r}，可用：{', '.join(DAY_PARTS)}")
            wanted.update(DAY_PARTS[part])
        periods = tuple(p for p in PERIODS if p in wanted)
    return [d + p for p in periods]


def conflicts(a: Iterable[str], b: Iterable[str]) -> list[str]:
    """兩組節次格重疊的部分（已排序）。"""
    return sorted(set(a) & set(b), key=_slot_key)


def days_used(slots: Iterable[str]) -> list[str]:
    """有上課的星期代碼（依週一到週日排序）。"""
    used = {s[0] for s in slots}
    return [d for d in DAYS if d in used]


def slot_time(slot: str) -> tuple[str, str]:
    """節次格的開始與結束時間，例如 "Mn" → ("12:10", "13:00")。"""
    return PERIOD_TIMES[slot[1]]


def slot_index(slot: str) -> tuple[int, int]:
    """(星期索引, 節次索引)，給課表格子定位用。"""
    return _slot_key(slot)


def format_slots(slots: Iterable[str]) -> str:
    """給人看的時段文字，例如 ["T3","T4","R4"] → "週二 3-4、週四 4"。

    同一天連續的節次會合併成範圍（依 1 2 3 4 n 5 … 的順序判斷連續）。
    """
    ordered = normalize_slots(list(slots))
    if not ordered:
        return "無固定時間"
    parts: list[str] = []
    for day in days_used(ordered):
        idx = [PERIODS.index(s[1]) for s in ordered if s[0] == day]
        runs: list[list[int]] = [[idx[0]]]
        for i in idx[1:]:
            if i == runs[-1][-1] + 1:
                runs[-1].append(i)
            else:
                runs.append([i])
        text = ",".join(
            PERIODS[r[0]] if len(r) == 1 else f"{PERIODS[r[0]]}-{PERIODS[r[-1]]}" for r in runs
        )
        parts.append(f"{DAY_NAMES[day]} {text}")
    return "、".join(parts)


def part_of_day(period: str) -> str:
    """節次屬於上午／中午／下午／晚上（9 節 17:30 起算晚上）。"""
    for name, label in (("morning", "上午"), ("noon", "中午"), ("afternoon", "下午"), ("evening", "晚上")):
        if period in DAY_PARTS[name]:
            return label
    raise TimecodeError(f"未知的節次 {period!r}")


def describe_slots(slots: Iterable[str]) -> str:
    """含實際時間與時段的說明，給 LLM 看，避免把晚上的課說成下午。

    ["T3","T4","Ra","Rb"] → "週二 3-4（上午 10:10–12:00）、週四 a-b（晚上 18:30–20:20）"
    """
    ordered = normalize_slots(list(slots))
    if not ordered:
        return "無固定時間"
    parts: list[str] = []
    for day in days_used(ordered):
        idx = [PERIODS.index(s[1]) for s in ordered if s[0] == day]
        runs: list[list[int]] = [[idx[0]]]
        for i in idx[1:]:
            if i == runs[-1][-1] + 1:
                runs[-1].append(i)
            else:
                runs.append([i])
        for r in runs:
            first, last = PERIODS[r[0]], PERIODS[r[-1]]
            label = first if first == last else f"{first}-{last}"
            p1, p2 = part_of_day(first), part_of_day(last)
            when = p1 if p1 == p2 else f"{p1}到{p2}"
            parts.append(f"{DAY_NAMES[day]} {label}（{when} {PERIOD_TIMES[first][0]}–{PERIOD_TIMES[last][1]}）")
    return "、".join(parts)
