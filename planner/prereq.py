"""先修條件：每門課有幾組條件，每一組內任選一科及格即可，所有組都要滿足。

清大擋修說明常見兩種寫法：
- 「上述條件任選一科，則不擋修」→ 一組（例如微積分一／A一／B一任一門及格）
- 「上述條件一定要有」→ 每一科各自一組

舊格式（科目 → 先修科目集合，全部都要修過）會自動轉成新格式。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

PrereqMap = dict[str, list[frozenset[str]]]


def normalize(prereqs: Mapping[str, Iterable] | None) -> PrereqMap:
    out: PrereqMap = {}
    for subject, value in (prereqs or {}).items():
        if isinstance(value, (set, frozenset)) and all(isinstance(x, str) for x in value):
            out[subject] = [frozenset({x}) for x in sorted(value)]
        else:
            out[subject] = [frozenset(g) for g in value]
    return out


def unmet_groups(subject: str, prereqs: PrereqMap, passed_keys: set[str],
                 canon: Callable[[str], str] = lambda s: s) -> list[frozenset[str]]:
    """還沒滿足的條件組（組內沒有任何一科及格）。"""
    return [g for g in prereqs.get(subject, []) if not any(canon(p) in passed_keys for p in g)]


def describe(groups: Iterable[frozenset[str]], label: Callable[[str], str] = lambda s: s) -> str:
    """["A 或 B", "C"] → "A 或 B、C" """
    return "、".join(" 或 ".join(label(p) for p in sorted(g)) for g in groups)
