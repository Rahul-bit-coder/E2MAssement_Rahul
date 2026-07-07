"""Pytest setup: make the project root importable and keep the suite hermetic.

``import matcher`` must resolve to this project, and the tests must never hit
the network — so we force the LLM backend off for the whole session regardless
of any ``NVIDIA_API_KEY`` in the developer's environment.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))


@pytest.fixture(autouse=True)
def _disable_llm(monkeypatch):
    """Guarantee the deterministic offline path during tests."""
    monkeypatch.setenv("RJD_DISABLE_LLM", "1")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
