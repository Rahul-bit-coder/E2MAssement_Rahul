"""Explanation & suggestion generation.

Turns the raw numbers from :mod:`matcher.scoring` into human-readable output:

* a narrative paragraph,
* the matched / missing skill breakdown, and
* concrete, prioritised suggestions for improving the resume.

This is templated (deterministic) rather than LLM-generated so it works offline
and is easy to unit-test, but the phrasing is written to read naturally.
"""

from __future__ import annotations

from typing import List

from .skills import group_by_category


def _join(items: List[str]) -> str:
    """Human-friendly comma list: 'A', 'A and B', 'A, B and C'."""
    items = list(items)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f" and {items[-1]}"


def build_narrative(result: dict) -> str:
    """A short paragraph summarising the overall fit."""
    score = result["score"]
    verdict = result["verdict"].lower()
    must = result["must_have"]
    matched_must = result["matched_must"]
    missing_must = result["missing_must"]

    parts = [f"This resume is a **{verdict}** for the role, scoring {score}/100."]

    if must:
        parts.append(
            f"It covers {len(matched_must)} of {len(must)} must-have "
            f"requirement(s)"
            + (f" ({_join(matched_must)})" if matched_must else "")
            + "."
        )
    if missing_must:
        parts.append(
            f"The most important gap is the missing must-have skill(s): "
            f"**{_join(missing_must)}**."
        )
    elif must:
        parts.append("Every must-have requirement is present — a great sign.")

    if result["matched_nice"]:
        parts.append(
            f"It also brings preferred skills like {_join(result['matched_nice'])}."
        )
    if result["extra"]:
        extra = result["extra"][:6]
        parts.append(
            f"Additional transferable skills on the resume include "
            f"{_join(extra)}."
        )
    return " ".join(parts)


def build_suggestions(result: dict) -> List[str]:
    """Prioritised, actionable improvement suggestions."""
    suggestions: List[str] = []

    for skill in result["missing_must"]:
        suggestions.append(
            f"Add evidence of **{skill}** — it is a required skill for this role. "
            f"If you have any exposure, describe a project or task that used it."
        )
    for skill in result["missing_nice"][:5]:
        suggestions.append(
            f"Consider mentioning **{skill}** (a preferred skill) if you have "
            f"relevant experience — it would strengthen your application."
        )

    if result["score"] < 60 and result["missing_must"]:
        suggestions.append(
            "Mirror the job description's wording for the skills you do have — "
            "applicant tracking systems match on exact keywords."
        )
    if not result["missing_must"] and result["score"] >= 60:
        suggestions.append(
            "You meet the core requirements — tailor your summary to lead with "
            f"{_join(result['matched_must'][:3])} to grab the recruiter's attention."
        )
    if not suggestions:
        suggestions.append(
            "No critical gaps detected. Quantify your achievements (numbers, "
            "impact) to stand out further."
        )
    return suggestions


def build_explanation(result: dict) -> dict:
    """Assemble the complete explanation block used by the API and UI."""
    return {
        "narrative": build_narrative(result),
        "suggestions": build_suggestions(result),
        "matched_by_category": group_by_category(result["matched"]),
        "missing_must_by_category": group_by_category(result["missing_must"]),
        "missing_nice_by_category": group_by_category(result["missing_nice"]),
        "extra_by_category": group_by_category(result["extra"]),
    }
