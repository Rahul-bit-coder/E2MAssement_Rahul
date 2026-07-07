"""Match scoring.

The final score (0-100) blends four signals, as suggested by the brief:

1. **Must-have skill coverage** – fraction of the JD's *required* skills the
   resume contains. Weighted highest, because missing a hard requirement is the
   thing that gets a resume rejected.
2. **Nice-to-have skill coverage** – fraction of the JD's *preferred* skills.
3. **Semantic similarity** – token cosine similarity between the two documents.
   This is a lightweight, dependency-free stand-in for "LLM-based semantic
   similarity"; it rewards resumes that talk about the same *things* even when a
   specific skill keyword is absent. (An LLM/embedding backend can be swapped in
   here – see ``semantic_similarity``.)
4. **Overall skill overlap** – Jaccard overlap of *all* detected skills.

Weights are renormalised when a bucket is empty (e.g. a JD with no explicit
nice-to-haves), so the score is always a clean 0-100.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional

from . import llm
from .skills import extract_skills, find_skill_spans

# --------------------------------------------------------------------------- #
# Must-have / nice-to-have classification                                      #
# --------------------------------------------------------------------------- #
# Cue phrases that flag the *context* a JD skill appears in.
_NICE_CUES = [
    "nice to have", "nice-to-have", "preferred", "a plus", "plus", "bonus",
    "desirable", "good to have", "optional", "ideally", "would be great",
    "familiarity with", "exposure to", "advantage",
]
_MUST_CUES = [
    "required", "must have", "must-have", "must", "requirement", "essential",
    "proficient", "expert", "strong", "solid", "proven", "minimum",
    "at least", "years of experience", "hands-on", "hands on", "mandatory",
]

# Header lines like "Nice to have:" / "Requirements:" switch the active bucket
# for the bullets that follow.
_NICE_HEADER = re.compile(
    r"\b(nice[\s-]*to[\s-]*have|preferred|bonus|good[\s-]*to[\s-]*have|"
    r"desirable|pluses?)\b",
    re.IGNORECASE,
)
_MUST_HEADER = re.compile(
    r"\b(requirements?|must[\s-]*have|required|qualifications?|"
    r"what you.ll need|essential)\b",
    re.IGNORECASE,
)

# English stopwords for the semantic similarity token vectors.
_STOPWORDS = set(
    """a an the and or but if then else for to of in on at by with from as is are
    was were be been being this that these those it its we you they he she i our your
    their his her will would should could can may might must have has had do does did
    not no nor so than too very s t just about into over under out up down more most
    who whom which what when where why how all any both each few other some such only
    own same also per via etc using use used work working experience skills skill
    ability strong proficient knowledge understanding team teams role position job
    candidate candidates company we're you'll years year""".split()
)


def _tokenize(text: str) -> List[str]:
    """Lowercase word tokens (keeps ``+ # . -`` so ``c++`` survives)."""
    return re.findall(r"[a-z0-9][a-z0-9+#.\-]*", text.lower())


def semantic_similarity(text_a: str, text_b: str) -> float:
    """Cosine similarity of stopword-filtered term-frequency vectors (0-1).

    This is the pluggable "semantic" component. To use real embeddings/LLM,
    replace the body with a call that returns cosine similarity of two vectors.
    """
    def vec(text: str) -> Counter:
        return Counter(
            tok for tok in _tokenize(text)
            if tok not in _STOPWORDS and len(tok) > 1
        )

    va, vb = vec(text_a), vec(text_b)
    if not va or not vb:
        return 0.0
    common = set(va) & set(vb)
    dot = sum(va[t] * vb[t] for t in common)
    norm = math.sqrt(sum(v * v for v in va.values())) * math.sqrt(
        sum(v * v for v in vb.values())
    )
    return dot / norm if norm else 0.0


def jaccard(set_a: set, set_b: set) -> float:
    """Jaccard overlap of two sets (0-1)."""
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _word_tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9+#]+", (text or "").lower())


def _singular(token: str) -> str:
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def _line_mentions_skill(line: str, skill: str) -> bool:
    """Best-effort check for LLM-only skills not present in the taxonomy.

    Taxonomy skills are classified from exact spans. LLM-only skills need a
    lighter text check so their must/nice label follows the JD section where the
    model found them, instead of defaulting to must-have.
    """
    skill_tokens = [_singular(t) for t in _word_tokens(skill) if t != "and"]
    line_tokens = [_singular(t) for t in _word_tokens(line)]
    if not skill_tokens or not line_tokens:
        return False
    if len(skill_tokens) == 1:
        return skill_tokens[0] in line_tokens
    return all(token in line_tokens for token in skill_tokens)


def _label_for_segment(segment: str, current: str) -> str:
    low = segment.lower()
    has_nice_cue = any(cue in low for cue in _NICE_CUES)
    has_must_cue = any(cue in low for cue in _MUST_CUES)
    if has_must_cue:
        return "must"
    if has_nice_cue:
        return "nice"
    return current


def _set_label(labels: Dict[str, str], skill: str, label: str) -> None:
    # "must" dominates once assigned.
    if labels.get(skill) == "must":
        return
    labels[skill] = label


def classify_jd_skills(
    jd_text: str,
    skill_names: Optional[Iterable[str]] = None,
) -> Dict[str, str]:
    """Label each JD skill as ``"must"`` or ``"nice"``.

    Strategy: walk the JD line by line, tracking the current section (a
    "Nice to have:" header flips subsequent bullets to *nice*). Inline cues on
    the same line as a skill override the section. If a skill shows up as a
    hard requirement anywhere, "must" wins.
    """
    labels: Dict[str, str] = {}
    skill_names = set(skill_names or [])
    current = "must"  # sensible default: unmarked skills read as required

    for line in jd_text.split("\n"):
        # Section headers are line-level: "Nice to have:" flips the bucket for
        # the bullets that follow.
        if _NICE_HEADER.search(line) and not _MUST_HEADER.search(line):
            current = "nice"
        elif _MUST_HEADER.search(line):
            current = "must"

        # Cue detection is sentence-level, so two sentences sharing one line
        # ("You will use Docker. Familiarity with Redis is a plus.") are judged
        # independently.
        for segment in re.split(r"[.;]+", line):
            label = _label_for_segment(segment, current)

            for span in find_skill_spans(segment):
                _set_label(labels, span.skill, label)

            for skill in skill_names:
                if skill not in labels and _line_mentions_skill(segment, skill):
                    _set_label(labels, skill, label)
    return labels


# --------------------------------------------------------------------------- #
# Weights for the four score components.                                       #
# --------------------------------------------------------------------------- #
WEIGHTS = {
    "must_have_coverage": 0.55,
    "nice_to_have_coverage": 0.15,
    "semantic_similarity": 0.15,
    "skill_overlap": 0.15,
}


def _merge_skills(base: Dict[str, str], extra) -> None:
    """Fold LLM-extracted ``{skill: category}`` into the taxonomy result.

    The deterministic taxonomy result wins on category (it is authoritative),
    so we only *add* skills the regex layer missed.
    """
    if extra:
        for skill, category in extra.items():
            base.setdefault(skill, category)


def compute_match(resume_text: str, jd_text: str, use_llm: bool = None) -> dict:
    """Compute the full match result for a resume/JD pair.

    Skill extraction always runs the deterministic taxonomy; when ``use_llm`` is
    enabled (default: on whenever an NVIDIA key is configured) it is *augmented*
    with LLM-extracted skills, and the semantic-similarity component uses real
    embedding cosine instead of the lexical stand-in. Both LLM steps degrade to
    the offline path on any error, so the result is always well-formed.

    Returns a dict with the score, the component breakdown, and the matched /
    missing / extra skill lists used by the explanation and UI layers.
    """
    if use_llm is None:
        use_llm = llm.available()

    resume_skills = extract_skills(resume_text)          # {skill: category}
    jd_skills = extract_skills(jd_text)

    semantic_backend = "lexical-cosine"
    llm_semantic = None
    llm_used = False
    if use_llm:
        r_extra = llm.extract_skills_llm(resume_text)
        j_extra = llm.extract_skills_llm(jd_text)
        if r_extra is not None or j_extra is not None:
            llm_used = True
        _merge_skills(resume_skills, r_extra)
        _merge_skills(jd_skills, j_extra)

        sim = llm.embedding_similarity(resume_text, jd_text)
        if sim is not None:
            llm_semantic = sim
            semantic_backend = "nvidia-embedding"
            llm_used = True

    labels = classify_jd_skills(jd_text, jd_skills)      # {skill: must|nice}

    must = [s for s in jd_skills if labels.get(s) == "must"]
    nice = [s for s in jd_skills if labels.get(s) == "nice"]

    matched = sorted(set(resume_skills) & set(jd_skills))
    matched_must = sorted(s for s in must if s in resume_skills)
    missing_must = sorted(s for s in must if s not in resume_skills)
    matched_nice = sorted(s for s in nice if s in resume_skills)
    missing_nice = sorted(s for s in nice if s not in resume_skills)
    # Skills the candidate has that the JD never asked for (transferable extras).
    extra = sorted(set(resume_skills) - set(jd_skills))

    must_cov = len(matched_must) / len(must) if must else None
    nice_cov = len(matched_nice) / len(nice) if nice else None
    # Embedding cosine when the LLM path produced one; else the lexical stand-in.
    semantic = llm_semantic if llm_semantic is not None else semantic_similarity(
        resume_text, jd_text
    )
    overlap = jaccard(set(resume_skills), set(jd_skills))

    # Assemble only the components that apply, then renormalise the weights.
    raw_components = {
        "must_have_coverage": must_cov,
        "nice_to_have_coverage": nice_cov,
        "semantic_similarity": semantic,
        "skill_overlap": overlap,
    }
    active = {k: v for k, v in raw_components.items() if v is not None}
    total_w = sum(WEIGHTS[k] for k in active)
    score = sum(v * WEIGHTS[k] for k, v in active.items()) / total_w if total_w else 0.0
    score_100 = round(score * 100)

    components = {
        k: {
            "value": round(v, 4),
            "weight": round(WEIGHTS[k] / total_w, 4) if total_w else 0.0,
            "percent": round(v * 100),
        }
        for k, v in active.items()
    }

    return {
        "score": score_100,
        "verdict": verdict_for(score_100),
        "components": components,
        "llm": {
            "used": llm_used,
            "semantic_backend": semantic_backend,
            "chat_model": llm.CHAT_MODEL if llm_used else None,
            "embed_model": llm.EMBED_MODEL if semantic_backend == "nvidia-embedding" else None,
        },
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "labels": labels,
        "must_have": sorted(must),
        "nice_to_have": sorted(nice),
        "matched": matched,
        "matched_must": matched_must,
        "missing_must": missing_must,
        "matched_nice": matched_nice,
        "missing_nice": missing_nice,
        "extra": extra,
    }


def verdict_for(score: int) -> str:
    """Map a 0-100 score to a short human verdict band."""
    if score >= 80:
        return "Strong match"
    if score >= 60:
        return "Good match"
    if score >= 40:
        return "Partial match"
    if score >= 20:
        return "Weak match"
    return "Poor match"
