from planner.tools.rules_rag import RulesIndex, extract_chunks, parse_toc
from tests.rules_sample import RULES_TEXT

SOURCE = "114 學年度教務章則彙輯"


def chunks():
    return extract_chunks(RULES_TEXT, source=SOURCE)


def test_parse_toc():
    assert parse_toc(RULES_TEXT) == ["國立清華大學學則", "國立清華大學學生成績作業要點", "國立清華大學學生獎學金辦法"]


def test_chunks_by_article():
    labels = [(c.doc.replace("國立清華大學", ""), c.article) for c in chunks()]
    assert labels == [("學則", "第一條"), ("學則", "第十二條"), ("學則", "第二十二條"), ("學則", "第二十八條"),
                      ("學則", "第五十九條"), ("學生成績作業要點", "一、"), ("學生成績作業要點", "二、")]
    # 獎學金辦法排除、施行條文與修正歷程去掉、附錄科目表不進來
    text = "".join(c.text for c in chunks())
    assert "獎學金" not in text and "修正歷程" not in text and "微積分" not in text


def test_chunk_text_and_citation():
    c = next(c for c in chunks() if c.article == "第十二條")
    assert c.text.startswith("第十二條學生每學期應修習學分數") and c.text.endswith("酌減當學期應修習學分數。")
    assert c.page == 2
    assert c.citation == "114 學年度教務章則彙輯／國立清華大學學則第十二條（PDF 第 2 頁）"


def test_long_article_is_split():
    long = RULES_TEXT.replace("第一條  本學則依大學法及相關法令訂定之。", "第一條  " + "本學則依大學法訂定之，" * 40)
    parts = [c for c in extract_chunks(long, source=SOURCE, max_chars=150) if c.article.startswith("第一條")]
    assert len(parts) > 2 and parts[0].article == "第一條（1）" and all(len(p.text) <= 230 for p in parts)


def test_keyword_search():
    idx = RulesIndex.build(chunks(), use_vectors=False)
    assert not idx.has_vectors
    assert idx.search("第四學年每學期最少修幾學分", 1)[0].chunk.article == "第十二條"
    assert idx.search("不及格學分二分之一會退學嗎", 1)[0].chunk.article == "第二十八條"
    hits = idx.search("C-為及格", 5, doc_contains=("成績作業要點",))
    assert hits and all("成績作業要點" in h.chunk.doc for h in hits)
    assert idx.search("完全無關的查詢詞彙ZZ", 3) == []
    assert idx.search("及格", 3, doc_contains="不存在的辦法") == []


def test_save_and_load(tmp_path):
    idx = RulesIndex.build(chunks(), use_vectors=False)
    idx.save(tmp_path)
    again = RulesIndex.load(tmp_path, use_vectors=False)
    assert [c.chunk_id for c in again.chunks] == [c.chunk_id for c in idx.chunks]
    assert again.search("第四學年學分", 1)[0].chunk.article == "第十二條"


def test_hit_text():
    idx = RulesIndex.build(chunks(), use_vectors=False)
    hit = idx.search("第四學年學分", 1)[0]
    assert hit.to_text().startswith("【114 學年度教務章則彙輯／國立清華大學學則第十二條（PDF 第 2 頁）】第十二條")
