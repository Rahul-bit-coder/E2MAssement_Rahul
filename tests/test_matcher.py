"""Test suite for the resume/JD matcher.

Run with:  pytest -q      (from the project root)

Covers: skill extraction & token boundaries, JD must/nice classification,
scoring math (semantic similarity, jaccard, weight renormalisation), the
explanation layer, and the end-to-end ``analyze`` output including HTML safety.
"""

import os

import pytest

from matcher import analyze
from matcher.core import _highlight
from matcher.explain import build_narrative, build_suggestions
from matcher.parser import clean_text, extract_text
from matcher.scoring import (
    classify_jd_skills,
    compute_match,
    jaccard,
    semantic_similarity,
    verdict_for,
)
from matcher.skills import extract_skills, find_skill_spans, group_by_category

HERE = os.path.dirname(__file__)
SAMPLES = os.path.join(HERE, "..", "sample_data")


# --------------------------------------------------------------------------- #
# Skill extraction                                                             #
# --------------------------------------------------------------------------- #
def test_extract_basic_skills():
    skills = extract_skills("Experienced in Python, Django and PostgreSQL.")
    assert {"Python", "Django", "PostgreSQL"} <= set(skills)


def test_aliases_map_to_canonical():
    skills = set(extract_skills("Worked with reactjs, k8s and postgres."))
    assert {"React", "Kubernetes", "PostgreSQL"} <= skills


def test_token_boundary_java_vs_javascript():
    # 'java' must not be reported just because 'javascript' is present.
    only_js = set(extract_skills("I write JavaScript every day."))
    assert "JavaScript" in only_js
    assert "Java" not in only_js
    both = set(extract_skills("I know Java and JavaScript."))
    assert {"Java", "JavaScript"} <= both


def test_symbol_skills_cpp_and_csharp():
    skills = set(extract_skills("Fluent in C++ and C#, not plain c."))
    assert "C++" in skills
    assert "C#" in skills


def test_skill_at_end_of_sentence_and_in_slash_list():
    # Regression: trailing period / slash separators must not block matches.
    skills = set(extract_skills("Stack: Python/Django. Also Flask."))
    assert {"Python", "Django", "Flask"} <= skills


def test_no_false_positive_on_empty():
    assert extract_skills("") == {}
    assert find_skill_spans("") == []


def test_plural_alias_matches_singular_skill():
    # Regression for the reported bug: 'LLMs' (plural) must map to 'LLM'.
    assert "LLM" in extract_skills("Experience with LLMs and RAG")
    assert "LLM" in extract_skills("Worked with an LLM")          # singular still works
    assert "REST API" in extract_skills("Designed REST APIs")     # 'rest api' -> 'REST APIs'
    assert "Microservices" in extract_skills("We run microservices")


def test_singular_text_matches_plural_canonical():
    # Reverse direction: singular text must map to a plural-named skill.
    assert "Data Structures and Algorithms" in extract_skills("strong algorithm design")
    assert "Data Structures and Algorithms" in extract_skills("strong algorithms design")
    assert "Data Structures and Algorithms" in extract_skills(
        "solid data structure knowledge"
    )


def test_dsa_variants_map_to_one_canonical_skill():
    expected = "Data Structures and Algorithms"
    variants = [
        "DSA",
        "Data Structure",
        "Data Structures",
        "Algorithm",
        "Algorithms",
        "Data Structures and Algorithms",
    ]
    for variant in variants:
        assert extract_skills(variant) == {expected: "Tools/Practices"}


def test_common_semantic_variants_map_to_canonical_skills():
    cases = {
        "DSA": "Data Structures and Algorithms",
        "Data Structures and Algorithms": "Data Structures and Algorithms",
        "Data Structure": "Data Structures and Algorithms",
        "Algorithms": "Data Structures and Algorithms",
        "Machine Learning": "Machine Learning",
        "ML": "Machine Learning",
        "AWS": "AWS",
        "Amazon Web Services": "AWS",
        "SQL Server": "SQL",
        "MS SQL": "SQL",
        "Microsoft SQL": "SQL",
        "JS": "JavaScript",
        "JavaScript": "JavaScript",
        "RAG": "Retrieval-Augmented Generation",
        "Retrieval-Augmented Generation": "Retrieval-Augmented Generation",
        "DBMS": "DBMS",
        "DataBase Management System": "DBMS",
    }
    for text, expected in cases.items():
        assert expected in extract_skills(text)


def test_auto_plural_is_add_only_and_guarded():
    # Acronyms/words whose trailing 's' is not a plural must not be truncated.
    assert "AWS" in extract_skills("deployed on AWS")
    assert "AWS" not in extract_skills("what an aw moment")       # never matches bare 'aw'
    assert "Pandas" not in extract_skills("a panda in the zoo")   # never matches 'panda'
    # 'oop' -> 'oops' is explicitly suppressed.
    assert "OOP" not in extract_skills("oops, wrong file")
    # And the existing java/javascript boundary is unaffected.
    assert "Java" not in extract_skills("I write JavaScript")


def test_group_by_category_orders_categories():
    grouped = group_by_category(["Python", "Docker", "React"])
    assert list(grouped.keys()) == ["Language", "Frontend", "Cloud/DevOps"]


# --------------------------------------------------------------------------- #
# JD must-have / nice-to-have classification                                   #
# --------------------------------------------------------------------------- #
def test_classify_must_vs_nice_by_section():
    jd = (
        "Requirements:\n"
        "- Must have Python and Django.\n"
        "Nice to have:\n"
        "- Kubernetes and React.\n"
    )
    labels = classify_jd_skills(jd)
    assert labels["Python"] == "must"
    assert labels["Django"] == "must"
    assert labels["Kubernetes"] == "nice"
    assert labels["React"] == "nice"


def test_inline_nice_cue_overrides_section():
    jd = "You will use Docker. Familiarity with Redis is a plus."
    labels = classify_jd_skills(jd)
    assert labels["Docker"] == "must"       # unmarked -> default must
    assert labels["Redis"] == "nice"        # 'a plus' -> nice


def test_llm_only_jd_skills_follow_must_nice_sections(monkeypatch):
    # LLM-only skills are not taxonomy spans, but they should still inherit the
    # JD section/cue label when the text mentions them.
    from matcher import llm

    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(
        llm,
        "extract_skills_llm",
        lambda text: {"Go": "Language", "Event Streaming": "Other"}
        if "Go" in text or "event streaming" in text
        else {},
    )
    monkeypatch.setattr(llm, "embedding_similarity", lambda a, b: None)

    jd = (
        "Requirements:\n"
        "- Python.\n"
        "Nice to have:\n"
        "- Exposure to Go.\n"
        "- Experience with event streaming.\n"
    )
    res = compute_match("", jd)
    assert res["must_have"] == ["Python"]
    assert set(res["nice_to_have"]) == {"Event Streaming", "Go"}


# --------------------------------------------------------------------------- #
# Scoring math                                                                 #
# --------------------------------------------------------------------------- #
def test_jaccard():
    assert jaccard(set(), set()) == 0.0
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)


def test_semantic_similarity_range_and_identity():
    assert semantic_similarity("", "anything") == 0.0
    text = "python django postgresql docker aws engineer"
    assert semantic_similarity(text, text) == pytest.approx(1.0)
    low = semantic_similarity("python django backend", "graphic design photoshop")
    assert 0.0 <= low < 0.3


def test_perfect_match_scores_high_all_must_covered():
    resume = "Python Django PostgreSQL Docker AWS REST APIs"
    jd = "Requirements: must have Python, Django, PostgreSQL, Docker, AWS and REST APIs."
    res = compute_match(resume, jd)
    assert res["missing_must"] == []
    assert res["score"] >= 70          # all must-haves present -> strong-ish
    assert res["components"]["must_have_coverage"]["percent"] == 100


def test_missing_must_have_detected_and_penalised():
    resume = "I know HTML and CSS and some design."
    jd = "Requirements: must have Python, Django and PostgreSQL."
    res = compute_match(resume, jd)
    assert set(res["missing_must"]) == {"Python", "Django", "PostgreSQL"}
    assert res["score"] < 40           # no required skills -> weak/poor
    assert res["components"]["must_have_coverage"]["percent"] == 0


def test_weights_renormalise_when_no_nice_to_have():
    resume = "Python developer"
    jd = "Must have Python."           # no nice-to-have bucket at all
    res = compute_match(resume, jd)
    assert "nice_to_have_coverage" not in res["components"]
    # Weights are rounded to 4 dp for display, so allow a small tolerance.
    total = sum(c["weight"] for c in res["components"].values())
    assert total == pytest.approx(1.0, abs=1e-3)  # weights still ~sum to 1


def test_verdict_bands():
    assert verdict_for(95) == "Strong match"
    assert verdict_for(65) == "Good match"
    assert verdict_for(45) == "Partial match"
    assert verdict_for(25) == "Weak match"
    assert verdict_for(5) == "Poor match"


# --------------------------------------------------------------------------- #
# Explanation layer                                                            #
# --------------------------------------------------------------------------- #
def test_narrative_and_suggestions_mention_gaps():
    resume = "HTML CSS designer"
    jd = "Requirements: must have Python and Django."
    res = compute_match(resume, jd)
    narrative = build_narrative(res)
    suggestions = build_suggestions(res)
    assert "Python" in narrative and "Django" in narrative
    assert any("Python" in s for s in suggestions)


def test_suggestions_positive_when_no_gaps():
    resume = "Python Django"
    jd = "Must have Python and Django."
    res = compute_match(resume, jd)
    suggestions = build_suggestions(res)
    assert suggestions  # never empty


# --------------------------------------------------------------------------- #
# Parser                                                                       #
# --------------------------------------------------------------------------- #
def test_clean_text_collapses_whitespace():
    assert clean_text("a    b\r\n\r\n\r\n\r\nc") == "a b\n\nc"


def test_extract_text_from_plain_bytes():
    assert extract_text(b"Python and Docker", "notes.txt") == "Python and Docker"


def test_pdf_upload_is_rejected():
    # PDFs are intentionally not parsed — by magic bytes or by extension.
    with pytest.raises(ValueError):
        extract_text(b"%PDF-1.7 ...", "resume.pdf")
    with pytest.raises(ValueError):
        extract_text(b"anything", "resume.pdf")


# --------------------------------------------------------------------------- #
# Highlighting / HTML safety                                                   #
# --------------------------------------------------------------------------- #
def test_highlight_wraps_skills_and_escapes_html():
    html = _highlight("I use Python <script>", {"Python": "match"})
    assert '<mark class="hl match"' in html
    assert "&lt;script&gt;" in html       # injected HTML is escaped
    assert "<script>" not in html


# --------------------------------------------------------------------------- #
# End-to-end                                                                   #
# --------------------------------------------------------------------------- #
def test_analyze_end_to_end_structure():
    res = analyze("Python Django Docker", "Must have Python and Django. Nice to have Docker and React.")
    for key in ("score", "verdict", "components", "matched", "missing_must",
                "explanation", "highlight"):
        assert key in res
    assert 0 <= res["score"] <= 100
    assert "narrative" in res["explanation"]
    assert "resume" in res["highlight"] and "jd" in res["highlight"]


def test_analyze_on_sample_files_is_strong_match():
    with open(os.path.join(SAMPLES, "sample_resume.txt")) as fh:
        resume = fh.read()
    with open(os.path.join(SAMPLES, "sample_jd.txt")) as fh:
        jd = fh.read()
    res = analyze(resume, jd)
    # The sample resume was written to cover every must-have in the sample JD.
    assert res["missing_must"] == []
    assert res["score"] >= 60
    assert "Python" in res["matched"]


def test_analyze_handles_empty_inputs_gracefully():
    res = analyze("", "")
    assert res["score"] == 0
    assert res["matched"] == []


# --------------------------------------------------------------------------- #
# LLM backend (offline behaviour — no network)                                 #
# --------------------------------------------------------------------------- #
from matcher import llm  # noqa: E402


def test_llm_disabled_by_default_in_tests():
    # conftest forces the offline path, so nothing should call the network.
    assert llm.available() is False
    assert llm.extract_skills_llm("Python and Docker") is None
    assert llm.embedding_similarity("a", "b") is None


def test_compute_match_reports_offline_backend_without_key():
    res = compute_match("Python Django", "Must have Python and Django.")
    assert res["llm"]["used"] is False
    assert res["llm"]["semantic_backend"] == "lexical-cosine"


def test_llm_json_array_parser_tolerates_prose():
    parsed = llm._parse_json_array('Sure! Here you go: ["Python", "AWS", " CI/CD "] done.')
    assert parsed == ["Python", "AWS", "CI/CD"]
    assert llm._parse_json_array("no array here") is None


def test_llm_cosine_matches_hand_calc():
    assert llm._cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert llm._cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert llm._cosine([0, 0], [1, 1]) == 0.0


def test_llm_extract_merges_into_compute_match(monkeypatch):
    # Simulate the LLM finding a skill the taxonomy lacks; it must appear in the
    # skill sets and the result must flag the LLM as used.
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "extract_skills_llm",
                        lambda text: {"Prompt Engineering": "Other"})
    monkeypatch.setattr(llm, "embedding_similarity", lambda a, b: 0.9)
    res = compute_match("I do Prompt Engineering", "Need Prompt Engineering.")
    assert "Prompt Engineering" in res["matched"]
    assert res["llm"]["used"] is True
    assert res["llm"]["semantic_backend"] == "nvidia-embedding"
    assert res["components"]["semantic_similarity"]["percent"] == 90
