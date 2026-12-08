"""修課規定檢索：把教務章則彙輯切成「一條一段」，用關鍵字＋向量混合檢索。

資料：data/raw/rules/教務章則彙輯_114.pdf（pdftotext 抽文字），只取和選課有關的辦法，
不含招生、獎學金、論文、各系科目表附錄（科目表已經結構化存在資料庫）。

檢索：
- 關鍵字：中文字元二字組（bigram）的 BM25，純 Python，不需要額外套件。對「第十二條」「學分上限」這類精確字詞很準。
- 向量：bge-m3（sentence-transformers），語意相近但用字不同時找得到。沒安裝時自動只用關鍵字。
- 兩者用 RRF（reciprocal rank fusion）合併。

索引存在 data/rules_index/：chunks.jsonl（段落與出處）＋ embeddings.npy（有向量時）。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

CN_NUM = "一二三四五六七八九十百零"
EMBED_MODEL = "BAAI/bge-m3"

# 和選課無關的辦法（標題含這些字就不收）
EXCLUDE_TITLE = re.compile(r"招生|試場|學位考試|論文|獎學金|獎助|傑出教學|教學助理|推廣教育|組織架構|委員會設置|"
                           r"離校|雙聯|華語課程|英語授課獎勵|研究生與論文|倫理|書卷獎|優等獎|教育學程|進修人員|"
                           r"全時選讀生|逕修讀博士|逕行修讀博士|轉校|出境期間")
_TOC_RE = re.compile(rf"^\s*[{CN_NUM}]+、\s*(\S.*?)\s*\d*\s*$")
_ARTICLE_RE = re.compile(rf"^\s*第\s*([{CN_NUM}\d]+(?:\s*之\s*[{CN_NUM}\d]+)?)\s*條")
_POINT_RE = re.compile(rf"^\s*([{CN_NUM}]{{1,3}})、")


@dataclass
class RuleChunk:
    chunk_id: str
    doc: str            # 辦法名稱，例如「國立清華大學學則」
    article: str        # 「第十二條」「三、」或「前言」
    text: str
    page: int           # PDF 頁碼（從 1 開始）
    source: str         # 例如「114 學年度教務章則彙輯」

    @property
    def citation(self) -> str:
        return f"{self.source}／{self.doc}{self.article}（PDF 第 {self.page} 頁）"


# ---------------------------------------------------------------- 切段

def _clean_line(line: str) -> str:
    return re.sub(r"\s+", "", line)


def parse_toc(text: str) -> list[str]:
    """目錄裡的辦法名稱（到「附錄」為止）。"""
    titles = []
    for line in text.splitlines()[:200]:
        if "附錄" in line and titles:
            break
        m = _TOC_RE.match(line)
        if m and "國立清華大學" in m.group(1) or (m and "台灣聯合大學" in m.group(1)):
            titles.append(re.sub(r"\s+", "", m.group(1)))
    return titles


def extract_chunks(text: str, *, source: str, max_chars: int = 700) -> list[RuleChunk]:
    """pdftotext -layout 的輸出 → 每條規定一段（太長再切）。"""
    titles = parse_toc(text)
    pages = text.split("\f")
    lines: list[tuple[int, str]] = []
    for pno, page in enumerate(pages, start=1):
        for line in page.splitlines():
            lines.append((pno, line))

    # 找每個辦法在內文的起點（目錄之後，第一次單獨出現標題的那一行）
    toc_end = next((i for i, (_, l) in enumerate(lines) if "附錄" in l and "學分表" in l), 0) + 1
    starts: list[tuple[int, str]] = []
    pos = toc_end
    for title in titles:
        for i in range(pos, len(lines)):
            if _clean_line(lines[i][1]) == title:
                starts.append((i, title))
                pos = i + 1
                break
    # 最後一個辦法之後就是附錄科目表
    appendix = next((i for i in range(pos, len(lines))
                     if "學年度入學學生必修科目" in _clean_line(lines[i][1])), len(lines))
    bounds = [(s, starts[k + 1][0] if k + 1 < len(starts) else appendix, t) for k, (s, t) in enumerate(starts)]

    chunks: list[RuleChunk] = []
    for start, end, title in bounds:
        if EXCLUDE_TITLE.search(title):
            continue
        doc_short = title.replace("國立清華大學", "") or title
        current_label, buf, buf_page = "前言", [], lines[start][0]

        def flush():
            body = re.split(r"【[^】]*修正歷程】|修正歷程：", "".join(buf))[0].strip()   # 去掉每個辦法最後的修法紀錄
            if len(body) < 15 or (len(body) < 80 and re.search(r"經.{0,20}會議.{0,10}通過後(公布)?(施行|實施)", body)):
                return
            for k in range(0, len(body), max_chars):
                piece = body[max(0, k - 80): k + max_chars] if k else body[:max_chars]
                label = current_label if len(body) <= max_chars else f"{current_label}（{k // max_chars + 1}）"
                chunks.append(RuleChunk(chunk_id=f"{source}:{doc_short}:{label}:{len(chunks)}", doc=title,
                                        article=label, text=piece, page=buf_page, source=source))

        for i in range(start + 1, end):
            pno, raw = lines[i]
            line = _clean_line(raw)
            if not line or re.fullmatch(r"\d{1,3}", line):          # 空行、頁碼
                continue
            m = _ARTICLE_RE.match(raw) or (_POINT_RE.match(raw) if "要點" in title or "原則" in title else None)
            if m:
                flush()
                current_label = f"第{m.group(1).replace(' ', '')}條" if m.re is _ARTICLE_RE else f"{m.group(1)}、"
                buf, buf_page = [], pno
            buf.append(line)
        flush()
    return chunks


# ---------------------------------------------------------------- 關鍵字（BM25，中文二字組）

def _bigrams(text: str) -> list[str]:
    t = re.sub(r"[\s，。、；：「」（）()『』【】,.;:!?！？／/]", "", text)
    return [t[i:i + 2] for i in range(len(t) - 1)] or ([t] if t else [])


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(_bigrams(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = Counter(_bigrams(query))
        out = []
        for tf, ln in zip(self.tfs, self.lens):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out


# ---------------------------------------------------------------- 索引

def _load_embedder():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    return SentenceTransformer(EMBED_MODEL, device="cpu")


@dataclass
class RuleHit:
    chunk: RuleChunk
    score: float

    def to_text(self) -> str:
        return f"【{self.chunk.citation}】{self.chunk.text}"


class RulesIndex:
    def __init__(self, chunks: list[RuleChunk], embeddings=None, embedder=None):
        self.chunks = chunks
        self.bm25 = BM25([f"{c.doc}{c.article}{c.text}" for c in chunks])
        self.embeddings = embeddings          # numpy array (n, d)，已正規化；None 表示只用關鍵字
        self._embedder = embedder

    @property
    def has_vectors(self) -> bool:
        return self.embeddings is not None

    # ---- 建立與存取
    @classmethod
    def build(cls, chunks: list[RuleChunk], *, use_vectors: bool = True) -> "RulesIndex":
        embedder = _load_embedder() if use_vectors else None
        emb = None
        if embedder is not None:
            emb = embedder.encode([f"{c.doc} {c.article}\n{c.text}" for c in chunks], batch_size=16,
                                  normalize_embeddings=True, show_progress_bar=True)
        return cls(chunks, emb, embedder)

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        meta = {"count": len(self.chunks), "vectors": self.has_vectors, "model": EMBED_MODEL if self.has_vectors else None}
        (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.has_vectors:
            import numpy as np
            np.save(folder / "embeddings.npy", self.embeddings)

    @classmethod
    def load(cls, folder: str | Path, *, use_vectors: bool = True) -> "RulesIndex":
        folder = Path(folder)
        with open(folder / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [RuleChunk(**json.loads(line)) for line in f if line.strip()]
        emb, embedder = None, None
        if use_vectors and (folder / "embeddings.npy").exists():
            embedder = _load_embedder()
            if embedder is not None:
                import numpy as np
                emb = np.load(folder / "embeddings.npy")
        return cls(chunks, emb, embedder)

    # ---- 檢索
    def search(self, query: str, k: int = 5, *, doc_contains: str | tuple[str, ...] | None = None,
               rrf_k: int = 60) -> list[RuleHit]:
        """關鍵字（BM25）與向量（有建的話）各排一次名次，用 RRF 合併。

        doc_contains：只查辦法名稱含這些字的條文（字串或多個字串任一符合）。
        """
        names = (doc_contains,) if isinstance(doc_contains, str) else doc_contains
        idx = [i for i, c in enumerate(self.chunks) if not names or any(n in c.doc for n in names)]
        if not idx:
            return []
        kw = self.bm25.scores(query)
        rank_kw = sorted(idx, key=lambda i: -kw[i])
        fused: Counter[int] = Counter()
        for r, i in enumerate(rank_kw[:50]):
            if kw[i] > 0:
                fused[i] += 1 / (rrf_k + r)
        if self.has_vectors and self._embedder is not None:
            q = self._embedder.encode([query], normalize_embeddings=True)[0]
            sims = self.embeddings @ q
            for r, i in enumerate(sorted(idx, key=lambda i: -sims[i])[:50]):
                fused[i] += 1 / (rrf_k + r)
        return [RuleHit(self.chunks[i], round(s, 5)) for i, s in fused.most_common(k)]


def default_index_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "data" / "rules_index"
