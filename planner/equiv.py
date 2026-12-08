"""抵免與替代：判斷「修過 X」能不能算「修過 Y」。

兩種關係：
- 等同（雙向）：新舊課名、上下學期不同課號的同一門課。A ≡ B，修過哪一個都算兩個都修過。
- 替代（單向）：程度較高的版本可以代替較低的版本，反過來不行。
  例如科目表要求微積分Ｂ一，修微積分Ａ一可以；要求Ａ一時，修Ｂ一不行。

檢查器、缺口計算、候選課篩選都用同一份對照，避免一邊說「已修過」、另一邊又把它當缺口。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable


class EquivalenceMap:
    def __init__(self, pairs: Iterable[tuple[str, str]] = (), substitutions: Iterable[tuple[str, str]] = ()):
        """pairs：(科目, 等同科目)；substitutions：(被要求的科目, 可以代替它的科目)。"""
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in pairs:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        self._canon = {x: find(x) for x in parent}

        self._replaces: dict[str, set[str]] = defaultdict(set)   # canon(代替者) → {canon(被代替者)}
        for required, substitute in substitutions:
            self._replaces[self.canon(substitute)].add(self.canon(required))

    def canon(self, subject_code: str) -> str:
        """同一組等同科目回傳同一個代表代碼；沒有等同關係的科目回傳自己。"""
        return self._canon.get(subject_code, subject_code)

    def same(self, a: str, b: str) -> bool:
        return self.canon(a) == self.canon(b)

    def canon_set(self, subject_codes: Iterable[str]) -> set[str]:
        return {self.canon(s) for s in subject_codes}

    def covers(self, subject_code: str) -> set[str]:
        """修過這個科目，等於滿足了哪些科目（canon 代碼）：自己＋等同的＋它可以代替的。"""
        key = self.canon(subject_code)
        return {key} | self._replaces.get(key, set())

    def covered_set(self, subject_codes: Iterable[str]) -> set[str]:
        out: set[str] = set()
        for s in subject_codes:
            out |= self.covers(s)
        return out

    def satisfies(self, taken: str, required: str) -> bool:
        """修過 taken 能不能當作修過 required。"""
        return self.canon(required) in self.covers(taken)
