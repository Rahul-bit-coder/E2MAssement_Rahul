"""Optional LLM backend (NVIDIA NIM — OpenAI-compatible API).

This is the module that fulfils the two "LLM" branches of the brief:

* **LLM-based skill / entity extraction** — :func:`extract_skills_llm` asks a
  chat model to pull technical skills out of free text, catching things the
  curated taxonomy in :mod:`matcher.skills` never listed (e.g. "Prompt
  Engineering", "RAG", "AI Agents").
* **LLM-based semantic similarity** — :func:`embedding_similarity` embeds the
  resume and the JD with an NVIDIA embedding model and returns their cosine
  similarity. This is the real replacement for the lexical token-cosine
  stand-in in :func:`matcher.scoring.semantic_similarity`.

Design rules
------------
* **Opt-in & graceful.** Everything is gated on ``NVIDIA_API_KEY`` being set.
  Without a key (or on any network error / timeout / malformed payload) each
  function returns ``None`` so the deterministic offline path takes over — the
  tool never hard-fails just because the LLM is unreachable.
* **No third-party dependency.** Uses ``urllib`` from the stdlib, so it runs in
  the same zero-install environment as the rest of the project.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from typing import Dict, List, Optional

# --------------------------------------------------------------------------- #
# Configuration (all overridable via environment variables)                    #
# --------------------------------------------------------------------------- #
BASE_URL = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
CHAT_MODEL = os.environ.get("NVIDIA_CHAT_MODEL", "meta/llama-3.1-8b-instruct")
EMBED_MODEL = os.environ.get("NVIDIA_EMBED_MODEL", "nvidia/nv-embedqa-e5-v5")
_TIMEOUT = float(os.environ.get("NVIDIA_TIMEOUT", "30"))


def load_env(path: Optional[str] = None) -> None:
    """Minimal ``.env`` loader (no python-dotenv dependency).

    Reads ``KEY=VALUE`` lines from the project ``.env`` and copies them into
    ``os.environ`` **without** overwriting variables already set. Called by the
    CLI / web app at start-up; intentionally *not* called on import, so the test
    suite stays hermetic (no key = deterministic offline path).
    """
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        return


def api_key() -> Optional[str]:
    return os.environ.get("NVIDIA_API_KEY") or None


def available() -> bool:
    """True when the LLM path should be used (key present, not disabled)."""
    if os.environ.get("RJD_DISABLE_LLM"):
        return False
    return bool(api_key())


# --------------------------------------------------------------------------- #
# Low-level HTTP (stdlib only)                                                  #
# --------------------------------------------------------------------------- #
def _post(path: str, payload: dict) -> Optional[dict]:
    """POST JSON to the NVIDIA endpoint; return parsed JSON or ``None``."""
    key = api_key()
    if not key:
        return None
    req = urllib.request.Request(
        BASE_URL.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


# --------------------------------------------------------------------------- #
# Embeddings → semantic similarity                                             #
# --------------------------------------------------------------------------- #
def _embed(texts: List[str], input_type: str) -> Optional[List[List[float]]]:
    data = _post(
        "/embeddings",
        {
            "model": EMBED_MODEL,
            "input": texts,
            "input_type": input_type,      # embedqa models require query/passage
            "encoding_format": "float",
            "truncate": "END",
        },
    )
    if not data or "data" not in data:
        return None
    try:
        rows = sorted(data["data"], key=lambda r: r.get("index", 0))
        return [r["embedding"] for r in rows]
    except (KeyError, TypeError):
        return None


def _chunks(text: str, size: int = 1500, max_chunks: int = 8) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    return [text[i:i + size] for i in range(0, len(text), size)][:max_chunks]


def _doc_vector(text: str, input_type: str) -> Optional[List[float]]:
    """Mean-pooled embedding of a (possibly long) document."""
    chunks = _chunks(text)
    if not chunks:
        return None
    vecs = _embed(chunks, input_type)
    if not vecs:
        return None
    dim = len(vecs[0])
    return [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def embedding_similarity(resume_text: str, jd_text: str) -> Optional[float]:
    """LLM/embedding-based semantic similarity in ``[0, 1]``.

    Returns ``None`` when the LLM path is unavailable so the caller can fall
    back to the lexical stand-in.
    """
    if not available():
        return None
    if not (resume_text or "").strip() or not (jd_text or "").strip():
        return 0.0
    va = _doc_vector(resume_text, "passage")
    vb = _doc_vector(jd_text, "passage")
    if va is None or vb is None:
        return None
    return max(0.0, min(1.0, _cosine(va, vb)))


# --------------------------------------------------------------------------- #
# Chat → skill / entity extraction                                             #
# --------------------------------------------------------------------------- #
_EXTRACT_SYSTEM = (
    "You are an expert technical recruiter and resume parser. "
    "Extract every concrete technical skill, tool, framework, platform, "
    "language, database, cloud service or applied-AI capability explicitly "
    "mentioned in the text. Use short, canonical names (e.g. 'AWS', not "
    "'Amazon Web Services'; 'Prompt Engineering'; 'CI/CD'). "
    "Normalize common variants to the same industry term: use "
    "'Data Structures and Algorithms' for 'DSA', 'Data Structure', "
    "'Data Structures', 'Algorithm' or 'Algorithms'; use 'Machine Learning' "
    "for 'ML'; use 'SQL' for 'SQL Server', 'MS SQL' or 'Microsoft SQL'; "
    "use 'Retrieval-Augmented Generation' for 'RAG'; use 'DBMS' for "
    "'Database Management System'. "
    "Do NOT invent skills that are not present. "
    "Respond with ONLY a JSON array of strings and nothing else."
)


def _parse_json_array(content: str) -> Optional[List[str]]:
    """Pull a JSON array of strings out of a model reply, tolerating prose."""
    if not content:
        return None
    match = re.search(r"\[.*\]", content, re.DOTALL)
    if not match:
        return None
    try:
        items = json.loads(match.group(0))
    except ValueError:
        return None
    if not isinstance(items, list):
        return None
    return [str(x).strip() for x in items if str(x).strip()]


def extract_skills_llm(text: str) -> Optional[Dict[str, str]]:
    """LLM skill extraction, canonicalised against the taxonomy where possible.

    Returns ``{skill: category}`` (categorising known skills via the taxonomy
    and tagging genuinely new ones as ``"Other"``), or ``None`` on any failure.
    """
    if not available() or not (text or "").strip():
        return None
    # Imported lazily to avoid a circular import (skills has no LLM dependency).
    from .skills import category_of, extract_skills

    data = _post(
        "/chat/completions",
        {
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": _EXTRACT_SYSTEM},
                {"role": "user", "content": (text or "")[:12000]},
            ],
            "temperature": 0,
            "max_tokens": 600,
        },
    )
    if not data:
        return None
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None

    names = _parse_json_array(content)
    if names is None:
        return None

    found: Dict[str, str] = {}
    for name in names:
        # Prefer the deterministic canonical form when the taxonomy knows it, so
        # LLM output lines up with regex output (and across resume vs JD).
        canonical = extract_skills(name)
        if canonical:
            for skill, category in canonical.items():
                found[skill] = category
        else:
            clean = " ".join(name.split())[:40]
            if clean:
                found.setdefault(clean, category_of(clean))
    return found or None


def status() -> Dict[str, Optional[str]]:
    """Human-readable snapshot of the LLM configuration (for CLI / API)."""
    on = available()
    return {
        "enabled": on,
        "base_url": BASE_URL if on else None,
        "chat_model": CHAT_MODEL if on else None,
        "embed_model": EMBED_MODEL if on else None,
    }
