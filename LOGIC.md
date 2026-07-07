# LOGIC.md — How the tool was designed & built

This document explains the reasoning behind the design, how each piece of the
logic works, the trade-offs made, and the exact steps to run everything.

---

## 1. Goal restated

> Given a **resume** and a **job description (JD)**, extract the relevant skills
> from both, compute a **match score (0–100)**, and explain **which skills
> match, which important ones are missing, and how to improve.**

Two design constraints drove every decision:

1. **It must actually run for a reviewer**, with no API keys or paid services.
   → so the default path is fully offline (curated NLP + token similarity),
   with clean seams to plug an LLM in later.
2. **Every number must be explainable.** A resume score that a candidate can't
   act on is useless, so the score is a transparent weighted blend, and the
   explanation is derived from the same data that produced the score.

---

## 2. Architecture (data flow)

```
        resume text / file                 JD text / file
                │                                │
                ▼                                ▼
        parser.extract_text  ─────────────  parser.extract_text     (Step A: parse)
                │                                │
                └──────────────┬─────────────────┘
                               ▼
          skills.extract_skills / find_skill_spans                  (Step B: extract)
                               │
                               ▼
   scoring.classify_jd_skills  →  must-have vs nice-to-have         (Step C: classify)
                               │
                               ▼
        scoring.compute_match (4 weighted components)               (Step D: score)
                               │
                               ▼
      explain.build_explanation (narrative + suggestions)          (Step E: explain)
                               │
                               ▼
        core.analyze  →  + HTML highlighting  →  result dict        (Step F: assemble)
                               │
                ┌──────────────┴───────────────┐
                ▼                               ▼
          app.py (web UI + JSON API)       cli.py (terminal)        (Step G: present)
```

Each step is a separate module so it can be tested and swapped independently.

---

## 3. Step-by-step logic

### Step A — Parsing (`matcher/parser.py`)

- Accepts raw bytes + a filename and decodes as text (UTF-8, falling back to
  latin-1). Input is **plain text only** (pasted, or `.txt`/`.md` upload).
- PDFs are **not** parsed: if PDF bytes/extension are detected, `extract_text`
  raises a clear `ValueError` and the UI/API asks the user to paste text
  instead — this keeps extraction deterministic and dependency-free.
- `clean_text()` normalises whitespace **but keeps newlines**, because the
  must-have/nice-to-have classifier later relies on line structure.

### Step B — Skill extraction (`matcher/skills.py`)

This is the "extract skills / entities using simple NLP" layer.

- A **taxonomy** maps each canonical skill → `(category, [aliases])`.
  Example: `"React" → ("Frontend", ["react", "react.js", "reactjs"])`.
- Extraction scans text for any alias using a **boundary-aware regex** so that:
  - `java` does **not** match inside `javascript`,
  - `c` does **not** leak out of `c++` / `c#`,
  - but a skill at the end of a sentence (`Flask.`) or in a slash list
    (`Python/Django`) **still** matches.
- The boundary is a custom character class `[A-Za-z0-9+#]`. Crucially it
  **excludes** `.` `/` `-` — an early bug included `.`/`/`, which silently
  dropped `Flask.`, `AWS.`, and `Python/Django`. (This is now a regression test:
  `test_skill_at_end_of_sentence_and_in_slash_list`.)
- **Singular/plural normalisation.** Because the right boundary treats a trailing
  `s` as *part of the token*, a literal alias like `llm` used to miss `LLMs`, and
  `rest api` missed `REST APIs` (the reported bug). Fixed at compile time in
  `_alias_regex`: any alias ending in a letter gets an **optional** trailing
  `(?:es|s)?`. It is deliberately *add-only* — it never makes an existing `s`
  optional — so acronyms/words where the `s` is not a plural (`AWS`→never `aw`,
  `pandas`→never `panda`, `CSS`→never `cs`) can't be truncated into false
  matches. Symbol-terminated aliases (`c++`, `c#`) are untouched, and a tiny
  blocklist suppresses the one collision (`oop`→`oops`). Two plural-only rows
  (`Algorithms`, `Data Structures`) were switched to singular base aliases so the
  auto-plural covers both directions. (Regressions:
  `test_plural_alias_matches_singular_skill`,
  `test_singular_text_matches_plural_canonical`,
  `test_auto_plural_is_add_only_and_guarded`.)
- Overlapping matches are resolved **longest-first** so `spring boot` reports as
  `Spring` once, and `data analysis` isn't double-counted with `data`.

**Why a taxonomy instead of an LLM by default?** Determinism, zero cost, zero
latency, and testability. The cost is recall — a skill must be in the dictionary.
Adding one is a single line, and the taxonomy is grouped by category so the UI
gets nice groupings for free.

### Step C — Must-have vs nice-to-have (`scoring.classify_jd_skills`)

Weighted scoring ("must-have vs nice-to-have") requires knowing which JD skills
are hard requirements. We infer this from the JD's own language:

- **Section headers** (line-level): a line like `Nice to have:` flips the active
  bucket to *nice* for the bullets that follow; `Requirements:` flips it back.
- **Inline cues** (sentence-level): phrases like `must have`, `required`,
  `proven`, `at least N years` → *must*; `preferred`, `a plus`, `bonus`,
  `familiarity with` → *nice*.
- Classification is done **per sentence**, not per line, so
  `"You will use Docker. Familiarity with Redis is a plus."` correctly marks
  Docker as *must* and Redis as *nice*. (Regression:
  `test_inline_nice_cue_overrides_section`.)
- Unmarked skills default to **must-have** (a conservative choice — better to
  flag a possibly-required skill than hide it), and *must* wins over *nice* if a
  skill appears both ways.

### Step D — Scoring (`scoring.compute_match`)

The final score blends the four signals the brief suggested:

| Component | Weight | What it measures |
|---|---|---|
| `must_have_coverage` | **0.55** | fraction of required JD skills present in the resume |
| `nice_to_have_coverage` | 0.15 | fraction of preferred JD skills present |
| `semantic_similarity` | 0.15 | token cosine similarity of the two documents |
| `skill_overlap` | 0.15 | Jaccard overlap of *all* detected skills |

```
score = Σ(valueᵢ · weightᵢ) / Σ(weightᵢ)   ×  100
```

- **Must-have coverage is weighted highest** because a missing hard requirement
  is the single biggest reason a resume is rejected.
- **Semantic similarity** has two backends. Offline (default) it is
  `scoring.semantic_similarity`: a dependency-free cosine over stopword-filtered
  term-frequency vectors that rewards resumes discussing the same *topics* even
  when an exact keyword is absent. When an NVIDIA key is configured, this seam is
  filled by **real embedding cosine** (`llm.embedding_similarity`, see §3.5) and
  `compute_match` uses that value instead. The rest of the score is unchanged.
- **Weights renormalise** when a component is absent (e.g. a JD with no
  nice-to-haves), so the score is always a clean 0–100.
  (Regression: `test_weights_renormalise_when_no_nice_to_have`.)

Score → verdict bands: ≥80 Strong, ≥60 Good, ≥40 Partial, ≥20 Weak, else Poor.

### Step 3.5 — Optional LLM backend (`matcher/llm.py`)

The brief allows extracting skills "using **LLM or** simple NLP" and scoring via
"**LLM-based semantic similarity**." Both LLM branches live in one opt-in module
that talks to **NVIDIA NIM** (an OpenAI-compatible API) over stdlib `urllib`
(no new dependency):

- **LLM skill extraction** (`extract_skills_llm`): a chat model (`llama-3.1-8b`)
  returns a JSON array of skills; each is canonicalised back through the taxonomy
  where known and tagged `Other` otherwise. In `compute_match` this is **merged**
  with — not a replacement for — the deterministic taxonomy result (the taxonomy
  wins on categories). This is what surfaces `Prompt Engineering`, `RAG`,
  `AI Agents`, `Containerization`, `dlib`/`snnTorch`, etc.
- **Embedding semantic similarity** (`embedding_similarity`): both documents are
  chunked, embedded with `nv-embedqa-e5-v5`, mean-pooled to one vector each, and
  compared by cosine — the real version of the §3.D semantic component.

Three properties keep it safe:

1. **Opt-in.** Gated on `NVIDIA_API_KEY`; `available()` also honours
   `RJD_DISABLE_LLM`. The key is read from a `.env` via `load_env()`, called by
   the CLI/app but **not** on import — so `pytest` stays offline and
   deterministic (`conftest.py` additionally forces `RJD_DISABLE_LLM`).
2. **Graceful degradation.** Every network/timeout/parse error returns `None`, so
   `compute_match` transparently falls back to the offline path. The result
   always carries an `llm` block (`used`, `semantic_backend`, models) so callers
   can see which engine produced the numbers.
3. **Determinism where it matters.** Because two independent LLM calls can name a
   novel skill differently across resume vs JD, genuinely common terms
   (`GitOps`, `Infrastructure as Code`, `RAG`, …) were added to the taxonomy so
   they match by exact canonical form on **both** sides regardless of the LLM.

### Step E — Explanation (`matcher/explain.py`)

Templated (deterministic) so it's testable and offline, but written to read
naturally:

- `build_narrative` — a paragraph: verdict, must-have coverage ratio, the single
  most important gap, preferred skills present, transferable extras.
- `build_suggestions` — prioritised actions: fill each missing must-have first,
  then optional nice-to-haves, plus ATS-keyword advice when the score is low, or
  a positioning tip when there are no gaps.
- Both are computed from the **same** matched/missing lists that produced the
  score, so the explanation can never contradict the number.

### Step F — Assembly & highlighting (`matcher/core.py`)

`analyze()` wires A–E together and adds **HTML highlighting**: it re-runs span
detection over each document and wraps matched/missing/extra skills in coloured
`<mark>` tags. All surrounding text is **HTML-escaped first**, so a resume
containing `<script>` is rendered inert (Regression:
`test_highlight_wraps_skills_and_escapes_html`; also verified end-to-end against
the running server). The return value is a single JSON-serialisable dict.

### Step G — Presentation

- **`app.py`** — Flask. `GET /` form, `POST /analyze` renders results,
  `POST /api/analyze` returns JSON, `GET /health` reports pdf support. A tiny
  Jinja filter renders inline `**bold**` from the narrative safely.
- **`cli.py`** — same `analyze()` output as an ASCII report (with `--json`).
- **`templates/index.html`** — one self-contained page: score gauge, component
  bars, category-grouped skill pills, narrative, suggestions, and the two
  highlighted document panels with a colour legend.

---

## 4. Key trade-offs (and why)

| Decision | Alternative | Why this choice |
|---|---|---|
| Curated taxonomy (+ optional LLM merge) | LLM-only extraction | Offline, deterministic, testable by default; LLM adds recall when a key is present |
| Token cosine by default, NVIDIA embeddings when keyed | Embeddings-only | No keys/latency/cost offline; real semantics available on demand, same seam |
| Cue-based must/nice | ML classifier | Transparent and debuggable; good enough for real JD phrasing |
| Custom regex boundary | plain `\b` | `\b` mishandles `c++`, `c#`, `.net`; custom class handles symbols |
| Templated explanation | LLM prose | Guaranteed consistent with the score; no hallucination risk |

---

## 5. How to run (quick reference)

```bash
cd resume_jd_matcher
python3 -m pip install -r requirements.txt   # Flask (+ optional pdfplumber, pytest)

# Web UI
python3 app.py                               # http://127.0.0.1:5000

# CLI on the bundled samples
python3 cli.py --resume sample_data/sample_resume.txt --jd sample_data/sample_jd.txt

# Tests
python3 -m pytest -q                         # 35 passed

# Optional: enable the LLM backend
echo 'NVIDIA_API_KEY=nvapi-...' > .env
python3 cli.py --resume demo/rahul_resume.txt --jd demo/devops_jd.txt
```

---

## 6. What I'd add next

- ~~Embedding-backed semantic similarity~~ — **done** (`llm.embedding_similarity`).
- ~~Optional LLM pass to extract skills the taxonomy misses~~ — **done**
  (`llm.extract_skills_llm`, merged in `compute_match`).
- Fuzzy alignment of LLM-only ("Other") skills across resume/JD (e.g. embedding
  or edit-distance clustering) so differently-phrased novel skills still match.
- Experience/seniority matching (years, titles) as a fifth score component.
- `.docx` parsing and multi-resume ranking against one JD.
