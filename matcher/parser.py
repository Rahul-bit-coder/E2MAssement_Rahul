"""Text extraction / parsing.

Text-only by design: the tool accepts pasted text and plain-text uploads
(``.txt`` / ``.md``). PDF parsing is intentionally **not** supported — upload a
plain-text version of the resume/JD instead. Nothing here needs the network or
an API key.
"""

from __future__ import annotations

import re


def clean_text(text: str) -> str:
    """Normalise whitespace while preserving line breaks (used for parsing)."""
    if not text:
        return ""
    # Normalise newlines, collapse runs of spaces/tabs, cap blank-line runs.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text(data: bytes, filename: str = "") -> str:
    """Extract clean text from uploaded bytes.

    Decodes as UTF-8 (falling back to latin-1). PDFs are not parsed; if PDF
    bytes are passed in we raise a clear error so the caller can tell the user
    to supply plain text.

    Parameters
    ----------
    data:
        Raw file bytes.
    filename:
        Original file name (used only for the error message).
    """
    if filename.lower().endswith(".pdf") or data[:5] == b"%PDF-":
        raise ValueError(
            "PDF parsing is not supported — please paste the text or upload a "
            ".txt / .md file."
        )
    try:
        raw = data.decode("utf-8")
    except UnicodeDecodeError:
        raw = data.decode("latin-1", "ignore")
    return clean_text(raw)


def extract_text_from_path(path: str) -> str:
    """Convenience helper: read a text file from disk and extract its text."""
    with open(path, "rb") as fh:
        return extract_text(fh.read(), filename=path)
