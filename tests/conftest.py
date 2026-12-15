"""Shared test fixtures."""

import pytest

import app.llm as llm_module


@pytest.fixture(autouse=True)
def no_real_backoff(monkeypatch):
    """Retry backoff never really sleeps in tests; the requested delays are
    recorded instead so a test can assert on them."""
    delays: list[float] = []
    monkeypatch.setattr(llm_module, "_sleep", delays.append)
    return delays
