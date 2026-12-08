import json
import re

from planner.agents.rules_analyst import GENERAL_DOCS, RulesAnalyst, build_queries, format_rule_notes, retrieve
from planner.models import Constraint, GapItem, RuleNote, StudentProfile, TakenCourse
from planner.tools.rules_rag import RulesIndex, extract_chunks
from tests.fake_llm import FakeLLM, response
from tests.rules_sample import RULES_TEXT

INDEX = RulesIndex.build(extract_chunks(RULES_TEXT, source="114 學年度教務章則彙輯"), use_vectors=False)


def profile(year_sid="112999001", failed=False, grade=0):
    taken = [TakenCourse(subject_code="IEEM3020", title="作業研究", credits=3, grade="D", passed=False,
                         semester="11410")] if failed else []
    return StudentProfile(dept="IEEM", degree="學士班", student_id=year_sid, target_semester="11520",
                          taken=taken, grade_level=grade)


CREDIT = Constraint(kind="credit_range", hard=True, params={"min": 12, "max": 18}, source_text="想修 12 到 18 學分")
GAPS = [GapItem(group_id="PRO", name="專業選修", required=21, earned=12, missing_subjects=[], source_ref="")]


def test_queries_follow_situation():
    q4 = build_queries(profile(failed=True), GAPS, [CREDIT])
    assert q4[0].startswith("每學期應修習學分數第四學年")
    assert any("二分之一" in q for q in q4) and any("超修" in q for q in q4) and any("准予畢業" in q for q in q4)
    q2 = build_queries(profile("114999001"), GAPS, [])
    assert q2[0].startswith("每學期應修習學分數第一至第三學年")
    assert not any("二分之一" in q or "超修" in q or "畢業" in q for q in q2)
    assert any("延長修業" in q for q in build_queries(profile("111999001"), GAPS, []))


def test_retrieve_dedupes_and_skips_graduate_rules():
    hits = retrieve(INDEX, ["學業成績及格", "成績以C-為及格", "研究生成績及格"], k=3)
    ids = [h.chunk.chunk_id for h in hits]
    assert len(ids) == len(set(ids))
    assert not any("研究生" in h.chunk.text for h in hits)
    assert all(any(d in h.chunk.doc for d in GENERAL_DOCS) for h in hits)


def _notes_from_prompt():
    def reply(payload):
        user = payload["messages"][1]["content"]
        rid = re.search(r"【(R\d+)｜[^】]*學則第十二條", user).group(1)
        full = re.search(r"【R\d+｜([^】]*學則第二十八條[^】]*)】", user).group(1)
        notes = [{"rule": "第四學年每學期至少 9 學分、最多 25 學分", "why_relevant": "你是四年級", "source": rid},
                 {"rule": "不及格學分達二分之一累計兩次退學", "why_relevant": "有不及格", "source": full},
                 {"rule": "每學期一定要修體育", "why_relevant": "編的", "source": "不存在的辦法第一條"},
                 {"rule": "編號超出範圍", "why_relevant": "", "source": "R99"}]
        return response(json.dumps({"notes": notes}, ensure_ascii=False))
    return reply


def test_analyze_keeps_only_cited_rules():
    llm = FakeLLM([_notes_from_prompt()])
    analyst = RulesAnalyst(llm, INDEX, thinking=False)
    notes, info, hits = analyst.analyze(profile(failed=True), GAPS, [CREDIT])
    assert [n.rule for n in notes] == ["第四學年每學期至少 9 學分、最多 25 學分", "不及格學分達二分之一累計兩次退學"]
    assert notes[0].source == "114 學年度教務章則彙輯／國立清華大學學則第十二條（PDF 第 2 頁）"   # 編號換成完整出處
    assert all(n.source in {h.chunk.citation for h in hits} for n in notes)
    assert "丟掉 2 條" in info.errors[0] and "R99" in info.errors[0]
    req = llm.requests[0]
    assert req["chat_template_kwargs"]["enable_thinking"] is False
    text = json.dumps(req["messages"], ensure_ascii=False)
    assert "112999001" not in text                         # 學號不進 prompt
    assert "4 年級" in text and "想修 12 到 18 學分" in text and "專業選修" in text


def test_no_hits_means_no_call():
    empty = RulesIndex([], None, None)
    llm = FakeLLM([])
    notes, info, hits = RulesAnalyst(llm, empty).analyze(profile(), GAPS, [])
    assert notes == [] and info is None and hits == [] and llm.requests == []


def test_format_rule_notes():
    n = RuleNote(rule="以 C- 為及格", why_relevant="", source="學則第二十二條")
    assert format_rule_notes([n]) == "- 以 C- 為及格（學則第二十二條）"
    assert "沒有" in format_rule_notes([])


def test_resolve_source():
    from planner.agents.rules_analyst import resolve_source
    hits = INDEX.search("學分及格退學", 3)
    assert len(hits) == 3
    assert resolve_source("R2", hits) is hits[1] and resolve_source("【r1】", hits) is hits[0]
    assert resolve_source(f"R3｜{hits[2].chunk.citation}", hits) is hits[2]
    assert resolve_source(hits[0].chunk.citation.replace("／", " ／"), hits) is hits[0]
    assert resolve_source("R0", hits) is None and resolve_source("學則", hits) is None
