"""規定分析 Agent：依學生的處境檢索教務章則，整理出和下學期排課有關的規定（附出處）。

檢索由程式決定（依年級、缺口、限制產生固定的查詢），LLM 只負責從檢索到的條文挑出相關的、改寫成白話。
輸出的出處必須是這次檢索到的條文之一，對不上的直接丟掉，避免模型自己編規定。
"""

from __future__ import annotations

import re
from pathlib import Path

from planner.llm import CallInfo, LLMClient
from planner.models import Constraint, GapItem, RuleNote, RuleNotes, StudentProfile
from planner.tools.gap import format_gaps
from planner.tools.rules_rag import RuleHit, RulesIndex

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


# 一般學士班學生排課會用到的辦法；雙主修、輔系、學分學程、校外實習等等只有申請的人才相關，先不查
GENERAL_DOCS = ("學則", "學生成績作業要點", "學生抵免學分辦法", "校際選課實施辦法", "遠距教學課程實施辦法")
_GRAD_ONLY = re.compile(r"研究生|碩士班|博士班")


def build_queries(profile: StudentProfile, gaps: list[GapItem], constraints: list[Constraint]) -> list[str]:
    """依學生處境決定要查哪些規定（用條文裡實際的寫法，關鍵字檢索才找得到）。"""
    year = profile.year_level()
    which = "第四學年" if year >= 4 else "第一至第三學年"
    queries = [
        f"每學期應修習學分數{which}不得少於不得多於",
        "學業成績等級計分法以C-為及格",
        "選課須接受導師輔導並於加退選期間完成",
    ]
    if any(not t.passed for t in profile.taken):
        queries += ["學期學業成績不及格科目之學分數達二分之一退學", "重複修習已及格之科目學分"]
    if year >= 4:
        queries.append("修業期滿修足應修科目與學分准予畢業")
    if year > 4:
        queries.append("學士班修業年限延長修業年限")
    if any(c.kind == "credit_range" for c in constraints):
        queries.append("情況特殊經導師及系主任核可得超修或酌減學分數")
    return queries


def _for_degree(hit: RuleHit, degree: str) -> bool:
    """學士班學生不需要只講研究生的條文（開頭就寫研究生、全文沒提到學士）。"""
    text = hit.chunk.text
    return not (degree == "學士班" and _GRAD_ONLY.search(text[:30]) and "學士" not in text)


def retrieve(index: RulesIndex, queries: list[str], *, degree: str = "學士班", k: int = 2,
             limit: int = 10, docs: tuple[str, ...] | None = GENERAL_DOCS) -> list[RuleHit]:
    """每個查詢取前 k 段（去掉不適用學制的），合併去重，最多 limit 段。"""
    seen: dict[str, RuleHit] = {}
    for q in queries:
        for h in [h for h in index.search(q, k + 3, doc_contains=docs) if _for_degree(h, degree)][:k]:
            seen.setdefault(h.chunk.chunk_id, h)
    return list(seen.values())[:limit]


def resolve_source(source: str, hits: list[RuleHit]) -> RuleHit | None:
    """模型寫的出處 → 檢索到的條文。接受編號（R3、r3、【R3】）或完整出處；對不上就回傳 None。"""
    s = re.sub(r"\s+", "", source).strip("【】[]")
    m = re.fullmatch(r"[Rr](\d+)(?:｜.*)?", s)
    if m:
        i = int(m.group(1))
        return hits[i - 1] if 1 <= i <= len(hits) else None
    for h in hits:
        if s == re.sub(r"\s+", "", h.chunk.citation):
            return h
    return None


class RulesAnalyst:
    agent = "rules_analyst"

    def __init__(self, llm: LLMClient, index: RulesIndex, *, thinking: bool = True, temperature: float = 0.2,
                 max_tokens: int = 6000):
        self.llm, self.index = llm, index
        self.thinking, self.temperature, self.max_tokens = thinking, temperature, max_tokens

    @classmethod
    def from_config(cls, llm: LLMClient, index: RulesIndex, cfg: dict) -> "RulesAnalyst":
        a = cfg["agents"]["rules_analyst"]
        return cls(llm, index, thinking=a.get("thinking", True), temperature=a.get("temperature", 0.2),
                   max_tokens=a.get("max_tokens", 6000))

    def messages(self, profile: StudentProfile, gaps: list[GapItem], constraints: list[Constraint],
                 hits: list[RuleHit]) -> list[dict]:
        system = (PROMPT_DIR / "rules_analyst_system.md").read_text(encoding="utf-8")
        cons = "；".join(c.source_text or c.kind for c in constraints) or "無"
        user = "\n".join([
            "## 學生",
            f"{profile.degree}，{profile.year_level()} 年級，適用 {profile.entry_year} 學年度科目表；"
            f"不及格科目 {sum(not t.passed for t in profile.taken)} 門。",
            "學生的要求：" + cons,
            "",
            "## 畢業缺口",
            format_gaps(gaps),
            "",
            "## 檢索到的條文",
            *(f"【R{i}｜{h.chunk.citation}】{h.chunk.text}" for i, h in enumerate(hits, start=1)),
        ])
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def analyze(self, profile: StudentProfile, gaps: list[GapItem],
                constraints: list[Constraint]) -> tuple[list[RuleNote], CallInfo | None, list[RuleHit]]:
        hits = retrieve(self.index, build_queries(profile, gaps, constraints), degree=profile.degree)
        if not hits:
            return [], None, []
        notes, info, _ = self.llm.structured(self.messages(profile, gaps, constraints, hits), RuleNotes,
                                             thinking=self.thinking, temperature=self.temperature,
                                             max_tokens=self.max_tokens, agent=self.agent)
        kept = []
        for n in notes.notes:
            hit = resolve_source(n.source, hits)
            if hit is not None:
                kept.append(n.model_copy(update={"source": hit.chunk.citation}))
        if len(kept) < len(notes.notes):
            dropped = [n.source for n in notes.notes if resolve_source(n.source, hits) is None]
            info.errors.append(f"丟掉 {len(dropped)} 條出處對不上檢索結果的規定：{'、'.join(dropped)}")
        return kept, info, hits


def format_rule_notes(notes: list[RuleNote]) -> str:
    return "\n".join(f"- {n.rule}（{n.source}）" for n in notes) or "（沒有特別需要注意的規定）"
