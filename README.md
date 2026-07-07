# Resume &lt;&gt; JD Matcher

A tool that compares a **resume** against a **job description (JD)**, extracts the
relevant skills from both, computes a **0–100 match score**, and produces a
**narrative explanation** with matched skills, missing skills, and concrete
suggestions for improvement.

It runs fully **offline** by default — no API keys, no network calls. Skill
extraction uses a curated taxonomy ("simple NLP") and semantic similarity uses a
token cosine measure, so it works out of the box.

It **also has an optional LLM mode**: set an `NVIDIA_API_KEY` and the matcher
augments taxonomy extraction with LLM-extracted skills and swaps the lexical
similarity for real **embedding cosine** (NVIDIA NIM). The LLM path degrades
gracefully — any network error falls back to the offline path — so the tool
never hard-fails. See [LLM mode](#llm-mode-nvidia) and [`LOGIC.md`](LOGIC.md).

Input is **plain text** (pasted, or `.txt`/`.md` upload); PDFs are not parsed.

---

## What you get

- **Match score (0–100)** with a verdict band (Poor → Strong).
- **Score breakdown** across four weighted components:
  must-have coverage, nice-to-have coverage, semantic similarity, skill overlap.
- **Skill breakdown**: matched, missing must-have, missing nice-to-have, and
  extra (transferable) skills — grouped by category.
- **Narrative explanation** + prioritised **improvement suggestions**.
- **Highlighted documents**: the resume and JD with matched (green), missing
  required (red), missing preferred (amber), and extra (blue) skills marked.

---

## How it works

The same pipeline is used by the web app, CLI, JSON API, and library function:

1. **Read input**: the user pastes resume/JD text or uploads `.txt` / `.md`
   files.
2. **Parse text**: uploaded bytes are decoded, whitespace is normalised, and
   line breaks are preserved because JD sections like `Requirements` and
   `Nice to have` affect scoring.
3. **Extract skills**: the offline path uses a curated taxonomy of skills,
   aliases, and categories. When LLM mode is enabled, NVIDIA chat extraction
   adds extra skills/entities that the taxonomy may not know yet.
4. **Normalise equivalent skills**: variants are converted to one canonical
   skill before comparison. Examples:
   - `DSA`, `Data Structure`, `Algorithms` -> `Data Structures and Algorithms`
   - `ML` -> `Machine Learning`
   - `Amazon Web Services` -> `AWS`
   - `SQL Server`, `MS SQL`, `Microsoft SQL` -> `SQL`
   - `JS` -> `JavaScript`
   - `RAG` -> `Retrieval-Augmented Generation`
   - `Database Management System` -> `DBMS`
5. **Classify JD requirements**: JD skills are labelled as `must` or `nice`
   using section headers and cue words. A `Requirements` section means hard
   requirements; a `Nice to have`, `preferred`, `familiarity with`, or `plus`
   cue means preferred skills.
6. **Calculate the score**: must-have coverage, nice-to-have coverage,
   semantic similarity, and skill overlap are combined into one 0-100 score.
7. **Explain the decision**: the matched/missing skill lists drive the narrative
   explanation and improvement suggestions, so the explanation stays aligned
   with the score.
8. **Render output**: the UI/API/CLI show the score, component breakdown,
   matched skills, missing skills, suggestions, and highlighted documents.

---

## Decision logic

The matcher is intentionally explainable rather than a black box:

- **Matched skills** show why the resume fits the JD.
- **Missing must-have skills** are treated as the most important gaps.
- **Missing nice-to-have skills** are useful improvements but carry less
  penalty.
- **Extra resume skills** are shown as transferable strengths.
- **Semantic similarity** gives credit when the resume and JD discuss similar
  responsibilities even if every keyword is not identical.

Score verdicts:

| Score | Verdict |
|---:|---|
| 80-100 | Strong match |
| 60-79 | Good match |
| 40-59 | Partial match |
| 20-39 | Weak match |
| 0-19 | Poor match |

---

## Project layout

```
resume_jd_matcher/
├── app.py                 # Flask web app + JSON API
├── cli.py                 # command-line runner
├── matcher/               # core library (pure Python, no web deps)
│   ├── skills.py          # skill taxonomy + boundary-aware, plural-tolerant extraction
│   ├── parser.py          # plain-text extraction (no PDF)
│   ├── scoring.py         # must/nice classification + score math
│   ├── llm.py             # optional NVIDIA LLM backend (extraction + embeddings)
│   ├── explain.py         # narrative + suggestions
│   └── core.py            # analyze() orchestrator + HTML highlighting
├── templates/index.html   # single-page frontend
├── tests/test_matcher.py  # pytest suite (35 tests)
├── sample_data/           # sample_resume.txt + sample_jd.txt
├── requirements.txt
├── README.md
└── LOGIC.md               # how the logic was designed, step by step
```

---

## Setup

Requires Python 3.8+.

```bash
cd resume_jd_matcher
python3 -m pip install -r requirements.txt
```

> Input is plain text only. Paste the text or upload a `.txt`/`.md` file — PDFs
> are not parsed (export/copy the text out of the PDF first).

---

## Run it

### 1. Web app (recommended)

```bash
python3 app.py
# open http://127.0.0.1:5000
```

Paste resume + JD text (or upload `.txt`/`.md` files) and click **Analyze match**.

### 2. Command line

```bash
python3 cli.py --resume sample_data/sample_resume.txt --jd sample_data/sample_jd.txt
# add --json for machine-readable output
```

### 3. As a library

```python
from matcher import analyze

result = analyze(resume_text, jd_text)
print(result["score"], result["verdict"])
print(result["missing_must"])
print(result["explanation"]["narrative"])
```

### 4. JSON API

```bash
curl -s -X POST http://127.0.0.1:5000/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"resume_text":"Python Django Docker","jd_text":"Must have Python and Django. Nice to have Docker."}'
```

---

## LLM mode (NVIDIA)

By default the tool is fully offline. To enable the LLM backend, put your key in
a `.env` file at the project root (loaded automatically by the CLI and web app):

```
NVIDIA_API_KEY=nvapi-...
NVIDIA_CHAT_MODEL=meta/llama-3.1-8b-instruct     # optional override
NVIDIA_EMBED_MODEL=nvidia/nv-embedqa-e5-v5       # optional override
```

With a key present:

- **Skill extraction** = taxonomy **+** an LLM pass that catches skills the
  taxonomy never listed (e.g. *Prompt Engineering, Retrieval-Augmented
  Generation, AI Agents*). The two are merged; the taxonomy is authoritative on
  categories.
- **Semantic similarity** = cosine of **NVIDIA embeddings** of the two documents
  (mean-pooled over chunks), replacing the lexical stand-in.

Every response reports which backend produced it under `result["llm"]`, and the
CLI prints it. Force offline any time with `cli.py --no-llm` or `RJD_DISABLE_LLM=1`.

```bash
python3 cli.py --resume demo/rahul_resume.txt --jd demo/devops_jd.txt          # LLM if key set
python3 cli.py --resume demo/rahul_resume.txt --jd demo/devops_jd.txt --no-llm # force offline
curl -s http://127.0.0.1:5000/health   # shows LLM enabled + models
```

> The `.env` holds a secret — keep it out of version control.

---

## Run the tests

```bash
python3 -m pytest -q
```

Expected: `35 passed`. The suite is hermetic — it forces the offline path, so it
never makes a network call even if `NVIDIA_API_KEY` is set in your shell.

---

## Scoring at a glance

```
final = ( 0.55 · must_have_coverage
        + 0.15 · nice_to_have_coverage
        + 0.15 · semantic_similarity
        + 0.15 · skill_overlap ) · 100
```

Component definitions:

- `must_have_coverage = matched required JD skills / all required JD skills`
- `nice_to_have_coverage = matched preferred JD skills / all preferred JD skills`
- `semantic_similarity = embedding cosine` in LLM mode, otherwise lexical cosine
- `skill_overlap = intersection(resume skills, JD skills) / union(resume skills, JD skills)`

Weights are renormalised when a component is absent, for example when a JD has
no explicit nice-to-have skills. Full rationale is in [`LOGIC.md`](LOGIC.md).

Example component block:

```json
{
  "must_have_coverage": {"percent": 100, "weight": 0.55},
  "nice_to_have_coverage": {"percent": 33, "weight": 0.15},
  "semantic_similarity": {"percent": 61, "weight": 0.15},
  "skill_overlap": {"percent": 36, "weight": 0.15}
}
```

The final score is rounded to the nearest integer and returned with:

- `verdict`
- `matched`, `missing_must`, `missing_nice`, and `extra`
- grouped category breakdowns
- narrative explanation
- improvement suggestions
- highlighted resume/JD HTML for the web UI

## Known limitations

- Offline extraction is taxonomy-based, so a skill must be in `matcher/skills.py`
  (easy to extend — one line per skill), or surfaced by the optional LLM pass.
  Bare, ambiguous tokens like `go`, `r`, `c` are only matched via qualified
  aliases (`golang`, `r programming`, `c language`) to avoid false positives on
  common English words. Singular/plural variants (`LLM`/`LLMs`, `API`/`APIs`) are
  normalised automatically.
- Must-have vs nice-to-have is inferred from cue words/section headers; unusual
  JD phrasing may misclassify. It defaults unmarked skills to *must-have*.
- LLM-extracted skills that fall outside the taxonomy are matched by exact
  (normalised) name across the two documents, so a skill the LLM phrases
  differently on each side may not line up — adding it to the taxonomy makes it
  deterministic on both sides.
