import pytest

from planner.timecode import (
    describe_slots,
    part_of_day,
    TimecodeError,
    conflicts,
    day_name,
    day_slots,
    days_used,
    format_slots,
    normalize_day,
    normalize_slots,
    parse_timecode,
    slot_index,
    slot_time,
    to_timecode,
)


class TestParse:
    def test_basic(self):
        assert parse_timecode("T3T4R3R4") == ["T3", "T4", "R3", "R4"]

    def test_sorted_and_deduplicated(self):
        assert parse_timecode("R3T4T3T3") == ["T3", "T4", "R3"]

    def test_noon_and_evening_periods(self):
        assert parse_timecode("M4MnM5") == ["M4", "Mn", "M5"]
        assert parse_timecode("W9WaWbWcWd") == ["W9", "Wa", "Wb", "Wc", "Wd"]

    def test_case_insensitive(self):
        assert parse_timecode("mNtA") == ["Mn", "Ta"]

    def test_separators_ignored(self):
        assert parse_timecode("T3T4, R3 R4") == ["T3", "T4", "R3", "R4"]
        assert parse_timecode("T3T4、R3R4") == ["T3", "T4", "R3", "R4"]

    @pytest.mark.parametrize("code", ["", "   ", None])
    def test_empty_means_no_fixed_time(self, code):
        assert parse_timecode(code) == []

    @pytest.mark.parametrize(
        "code, hint",
        [
            ("X3", "星期代碼"),
            ("T0", "節次代碼"),
            ("Te", "節次代碼"),
            ("T", "偶數"),
            ("T3T", "偶數"),
        ],
    )
    def test_invalid(self, code, hint):
        with pytest.raises(TimecodeError) as e:
            parse_timecode(code)
        assert hint in str(e.value)

    def test_round_trip(self):
        assert to_timecode(parse_timecode("R4T3T4R3")) == "T3T4R3R4"


class TestHelpers:
    def test_normalize_slots_accepts_mixed_input(self):
        assert normalize_slots(["F5F6", "f7", "F5"]) == ["F5", "F6", "F7"]
        assert normalize_slots("F5F6") == ["F5", "F6"]
        assert normalize_slots(None) == []

    @pytest.mark.parametrize("raw", ["F", "f", "五", "週五", "星期五", " F "])
    def test_normalize_day(self, raw):
        assert normalize_day(raw) == "F"

    def test_normalize_day_sunday_aliases(self):
        assert normalize_day("日") == "U"
        assert normalize_day("星期天") == "U"

    def test_normalize_day_invalid(self):
        with pytest.raises(TimecodeError):
            normalize_day("八")

    def test_day_name(self):
        assert day_name("R") == "週四"

    def test_day_slots(self):
        assert day_slots("F", ["afternoon"]) == ["F5", "F6", "F7", "F8"]
        assert day_slots("五", ["noon", "morning"]) == ["F1", "F2", "F3", "F4", "Fn"]
        assert len(day_slots("M")) == 14
        with pytest.raises(ValueError):
            day_slots("M", ["midnight"])

    def test_conflicts(self):
        assert conflicts(["T3", "T4"], ["T4", "R3"]) == ["T4"]
        assert conflicts(["T3"], ["R3"]) == []

    def test_days_used(self):
        assert days_used(["R3", "M1", "R4", "F5"]) == ["M", "R", "F"]

    def test_slot_time_and_index(self):
        assert slot_time("Mn") == ("12:10", "13:00")
        assert slot_time("Fd") == ("21:30", "22:20")
        assert slot_index("T4") == (1, 3)
        assert slot_index("Tn") == (1, 4)


class TestFormat:
    def test_ranges(self):
        assert format_slots(["T3", "T4", "R3", "R4"]) == "週二 3-4、週四 3-4"

    def test_gap_in_periods(self):
        assert format_slots(["M1", "M2", "M4"]) == "週一 1-2,4"

    def test_single_and_noon(self):
        assert format_slots(["Fn"]) == "週五 n"

    def test_run_across_noon(self):
        assert format_slots(["M4", "Mn", "M5"]) == "週一 4-5"

    def test_empty(self):
        assert format_slots([]) == "無固定時間"


def test_part_of_day():
    assert [part_of_day(p) for p in "4n59a"] == ["上午", "中午", "下午", "晚上", "晚上"]


def test_describe_slots():
    assert describe_slots(["T3", "T4", "Ra", "Rb", "Rc"]) == "週二 3-4（上午 10:10–12:00）、週四 a-c（晚上 18:30–21:20）"
    assert describe_slots(["M7", "M8", "M9"]) == "週一 7-9（下午到晚上 15:30–18:20）"
    assert describe_slots([]) == "無固定時間"
