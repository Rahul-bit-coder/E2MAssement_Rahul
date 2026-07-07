"""Flask web frontend + JSON API for the resume/JD matcher.

Run:
    python app.py
then open http://127.0.0.1:5000

Routes
------
GET  /            -> the form (paste text or upload .txt/.md files)
POST /analyze     -> renders the results page (score, breakdown, highlights)
POST /api/analyze -> JSON API (accepts JSON body or form/file upload)
GET  /health      -> liveness check
"""

from __future__ import annotations

import re
from html import escape
from markupsafe import Markup

from flask import Flask, jsonify, render_template, request

from matcher import analyze, llm
from matcher.parser import extract_text

llm.load_env()  # pick up NVIDIA_API_KEY from .env before the first request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload cap


@app.template_filter("mdbold")
def mdbold(text: str) -> Markup:
    """Render inline **bold** markdown safely (everything else is escaped)."""
    out = escape(text or "")
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", str(out))
    return Markup(out)


def _read_input(text_field: str, file_field: str) -> str:
    """Prefer an uploaded file; otherwise fall back to the pasted text field."""
    file = request.files.get(file_field)
    if file and file.filename:
        return extract_text(file.read(), filename=file.filename)
    return (request.form.get(text_field) or "").strip()


@app.route("/")
def index():
    return render_template("index.html", result=None)


@app.route("/analyze", methods=["POST"])
def analyze_form():
    try:
        resume_text = _read_input("resume_text", "resume_file")
        jd_text = _read_input("jd_text", "jd_file")
    except ValueError as exc:
        return render_template("index.html", result=None, error=str(exc))

    if not resume_text or not jd_text:
        return render_template(
            "index.html",
            result=None,
            error="Please provide both a resume and a job description.",
            resume_text=resume_text,
            jd_text=jd_text,
        )

    result = analyze(resume_text, jd_text)
    return render_template("index.html", result=result)


@app.route("/api/analyze", methods=["POST"])
def analyze_api():
    """JSON API. Accepts either a JSON body or multipart form/file upload."""
    try:
        if request.is_json:
            data = request.get_json(silent=True) or {}
            resume_text = (data.get("resume_text") or "").strip()
            jd_text = (data.get("jd_text") or "").strip()
        else:
            resume_text = _read_input("resume_text", "resume_file")
            jd_text = _read_input("jd_text", "jd_file")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if not resume_text or not jd_text:
        return jsonify({"error": "resume_text and jd_text are both required"}), 400

    result = analyze(resume_text, jd_text)
    # Drop the pre-rendered HTML from the API payload; keep it pure data.
    result.pop("highlight", None)
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "llm": llm.status()})


if __name__ == "__main__":
    import os

    # Port 5000 is often taken on macOS (AirPlay Receiver); allow override.
    port = int(os.environ.get("PORT", "5000"))
    app.run(debug=True, port=port, use_reloader=False)
