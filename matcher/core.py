"""Orchestrator: tie parsing, scoring and explanation together.

``analyze(resume_text, jd_text)`` is the single public entry point used by the
CLI, the Flask app and the tests.
"""

from __future__ import annotations

from html import escape
from typing import Dict, List

from .explain import build_explanation
from .scoring import compute_match
from .skills import find_skill_spans


def _highlight(text: str, classes_by_skill: Dict[str, str]) -> str:
    """Return HTML with skill occurrences wrapped in coloured ``<mark>`` tags.

    ``classes_by_skill`` maps a canonical skill to a CSS class name. Skills not
    in the map are left as plain (escaped) text. Everything is HTML-escaped, so
    the output is safe to drop into a template with ``| safe``.
    """
    spans = [s for s in find_skill_spans(text) if s.skill in classes_by_skill]
    spans.sort(key=lambda s: s.start)

    out: List[str] = []
    cursor = 0
    for span in spans:
        if span.start < cursor:  # safety: skip any residual overlap
            continue
        out.append(escape(text[cursor:span.start]))
        cls = classes_by_skill[span.skill]
        out.append(
            f'<mark class="hl {cls}" title="{escape(span.skill)}">'
            f"{escape(text[span.start:span.end])}</mark>"
        )
        cursor = span.end
    out.append(escape(text[cursor:]))
    return "".join(out).replace("\n", "<br>")


def analyze(resume_text: str, jd_text: str, use_llm: bool = None) -> dict:
    """Full analysis of a resume against a job description.

    ``use_llm`` defaults to ``None``, meaning "use the LLM backend if an NVIDIA
    key is configured, otherwise run fully offline".

    Returns a JSON-serialisable dict containing:

    * ``score`` (0-100) and ``verdict``
    * ``components`` – the weighted score breakdown
    * ``llm`` – which backend produced the semantic score (embedding vs lexical)
    * matched / missing / extra skill lists
    * ``explanation`` – narrative + suggestions + category groupings
    * ``highlight`` – pre-rendered HTML for the resume and JD panels
    """
    resume_text = resume_text or ""
    jd_text = jd_text or ""

    result = compute_match(resume_text, jd_text, use_llm=use_llm)
    result["explanation"] = build_explanation(result)

    # Build the colour map used for the two highlighted panels.
    matched = set(result["matched"])
    missing_must = set(result["missing_must"])
    missing_nice = set(result["missing_nice"])
    extra = set(result["extra"])

    jd_classes = {}
    for s in matched:
        jd_classes[s] = "match"
    for s in missing_must:
        jd_classes[s] = "missing-must"
    for s in missing_nice:
        jd_classes[s] = "missing-nice"

    resume_classes = {}
    for s in matched:
        resume_classes[s] = "match"
    for s in extra:
        resume_classes[s] = "extra"

    result["highlight"] = {
        "resume": _highlight(resume_text, resume_classes),
        "jd": _highlight(jd_text, jd_classes),
    }
    result["inputs"] = {"resume_text": resume_text, "jd_text": jd_text}
    return result
