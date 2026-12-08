"""介面上的短標籤：條件、節點進度。"""

from __future__ import annotations

from planner.models import Constraint
from planner.timecode import DAY_NAMES, DAY_PARTS, PERIODS, days_used, format_slots

PART_NAMES = {"morning": "上午", "noon": "中午", "afternoon": "下午", "evening": "晚上"}


def _periods_label(periods: list[str]) -> str:
    ps = set(periods)
    names = [PART_NAMES[k] for k, v in DAY_PARTS.items() if set(v) <= ps]
    covered = {p for k, v in DAY_PARTS.items() if PART_NAMES[k] in names for p in v}
    rest = [p for p in PERIODS if p in ps - covered]
    if rest == ["1"] and not names:
        return "第 1 節（早八）"
    parts = names + ([f"第 {'、'.join(rest)} 節"] if rest else [])
    return "、".join(parts)


def constraint_label(c: Constraint, titles: dict[str, str] | None = None) -> str:
    titles = titles or {}
    p = c.params
    if c.kind == "free_day":
        return f"{DAY_NAMES[p['day']]}不排課"
    if c.kind == "avoid_slots":
        slots = p["slots"]
        days = days_used(slots)
        by_day = {d: [s[1] for s in slots if s[0] == d] for d in days}
        same = len({tuple(v) for v in by_day.values()}) == 1
        if same:
            when = _periods_label(next(iter(by_day.values())))
            where = "每天" if days == list("MTWRF") else "、".join(DAY_NAMES[d] for d in days)
            return f"{where}{when}不排課"
        return f"避開 {format_slots(slots)}"
    if c.kind == "credit_range":
        lo, hi = p["min"], p["max"]
        if hi >= 99:
            return f"至少 {lo:g} 學分"
        if lo <= 0:
            return f"最多 {hi:g} 學分"
        return f"本學期 {lo:g}–{hi:g} 學分"
    if c.kind in ("must_include", "must_exclude"):
        names = "、".join(titles.get(s, s) for s in p["subject_codes"])
        return ("一定要修：" if c.kind == "must_include" else "不修：") + names
    if c.kind == "prefer_topic":
        return f"優先 {p['topic']} 相關的課"
    if c.kind == "max_days_per_week":
        return f"一週最多上 {p['n']} 天"
    return c.kind


NODE_LABELS = {
    "intake": "讀取學生資料",
    "analyze": "分析畢業缺口",
    "confirm": "確認需求",
    "rules": "規定分析 Agent",
    "schedule": "排課 Agent",
    "check": "程式檢查",
    "review": "審查 Agent",
    "finalize": "整理結果",
}


def node_summary(node: str, update: dict) -> str:
    """每個節點完成時，右欄「處理流程」那一行的說明。"""
    trace = (update.get("trace") or [{}])[-1]
    if update.get("error"):
        return f"失敗：{update['error']}"
    if node == "intake":
        t = update.get("transcript")
        if t:
            how = "文字層" if t["method"] == "text" else "模型讀圖"
            return f"成績單（{how}）：{t['terms']} 個學期、{t['courses']} 門課"
        return "使用輸入的學生資料"
    if node == "analyze":
        gaps = [g for g in update.get("gaps", []) if g.group_id != "TOTAL"]
        return f"還有 {len(gaps)} 項要求未完成；候選課 {len(update.get('candidates', []))} 門"
    if node == "confirm":
        return "已確認" + ("，重新計算" if update.get("reanalyze") else "")
    if node == "rules":
        if "rule_notes" not in update:
            return "沿用上一次的結果"
        return f"找出 {len(update['rule_notes'])} 條相關規定"
    if node == "schedule":
        secs = trace.get("seconds")
        return f"第 {update.get('rounds', '?')} 次排課" + (f"（{secs:.0f} 秒）" if secs else "")
    if node == "check":
        v = trace.get("violations") or {}
        return "全部通過" if not v else "發現 " + "、".join(f"{k}×{n}" for k, n in v.items()) + "，退回修正"
    if node == "review":
        if update.get("review") is None:
            return "略過"
        issues = update["review"].issues
        high = sum(i.severity == "high" for i in issues)
        return f"{len(issues)} 項建議" + (f"（{high} 項重要，退回修正）" if high and update.get("route") == "schedule" else "")
    if node == "finalize":
        return "完成"
    return ""


def node_needs_attention(node: str, update: dict) -> bool:
    """處理流程要標黃色驚嘆號的步驟：檢查有違規、審查有建議、確認後重算。"""
    if node == "check":
        return bool(update.get("violations"))
    if node == "review":
        return bool(update.get("review") and update["review"].issues)
    return False
