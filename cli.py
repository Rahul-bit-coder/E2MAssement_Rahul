"""Command-line runner for the matcher (no web server needed).

Usage
-----
    python cli.py --resume sample_data/sample_resume.txt --jd sample_data/sample_jd.txt
    python cli.py --resume resume.txt --jd jd.txt --json

Accepts plain-text files (.txt / .md). PDFs are not parsed.
"""

from __future__ import annotations

import argparse
import json
import sys

from matcher import analyze, llm
from matcher.parser import extract_text_from_path


def _bar(pct: int, width: int = 24) -> str:
    filled = round(pct / 100 * width)
    return "█" * filled + "░" * (width - filled)


def render(result: dict) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append(f"  MATCH SCORE: {result['score']}/100  —  {result['verdict']}")
    lines.append("=" * 60)
    info = result.get("llm", {})
    backend = info.get("semantic_backend", "lexical-cosine")
    if info.get("used"):
        lines.append(f"  Skill extraction: taxonomy + LLM ({info.get('chat_model')})")
        lines.append(f"  Semantic score:   {backend} ({info.get('embed_model')})")
    else:
        lines.append("  Engine: offline (taxonomy NLP + lexical cosine) — no LLM key set")
    lines.append("")
    lines.append("Score components:")
    for name, c in result["components"].items():
        label = name.replace("_", " ").title()
        lines.append(f"  {label:<24} {_bar(c['percent'])} {c['percent']:>3}%")
    lines.append("")
    lines.append(f"Matched skills ({len(result['matched'])}): "
                 + (", ".join(result["matched"]) or "none"))
    lines.append(f"Missing must-have ({len(result['missing_must'])}): "
                 + (", ".join(result["missing_must"]) or "none"))
    lines.append(f"Missing nice-to-have ({len(result['missing_nice'])}): "
                 + (", ".join(result["missing_nice"]) or "none"))
    lines.append(f"Extra skills ({len(result['extra'])}): "
                 + (", ".join(result["extra"]) or "none"))
    lines.append("")
    lines.append("Explanation:")
    narrative = result["explanation"]["narrative"].replace("**", "")
    lines.append("  " + narrative)
    lines.append("")
    lines.append("Suggestions:")
    for s in result["explanation"]["suggestions"]:
        lines.append("  • " + s.replace("**", ""))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Resume <> JD matcher")
    ap.add_argument("--resume", required=True, help="Path to resume (.txt/.md)")
    ap.add_argument("--jd", required=True, help="Path to job description (.txt/.md)")
    ap.add_argument("--json", action="store_true", help="Output raw JSON")
    ap.add_argument("--no-llm", action="store_true",
                    help="Force the offline path even if an NVIDIA key is set")
    args = ap.parse_args(argv)

    llm.load_env()  # pick up NVIDIA_API_KEY from .env if present
    use_llm = False if args.no_llm else None

    resume_text = extract_text_from_path(args.resume)
    jd_text = extract_text_from_path(args.jd)
    result = analyze(resume_text, jd_text, use_llm=use_llm)

    if args.json:
        result.pop("highlight", None)
        print(json.dumps(result, indent=2))
    else:
        print(render(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
