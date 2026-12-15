"""Bounded recovery from transient provider failures.

Covers the failure modes seen live against Gemini (HTTP 503 "high demand" and
calls that stall until the client timeout) plus retry exhaustion, Retry-After,
the overall time budget and permanent errors. No network and no real sleeping:
the clock and sleep are fakes.
"""

import json
import logging
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.answer import answer_question
from app.config import Settings
from app.corpus import load_corpus
from app.llm import LLMConfig, LLMConfigError, LLMProviderError, RetryPolicy, _retry_after, complete_with_retry
from app.main import create_app
from app.retrieval import BM25Retriever

ROOT = Path(__file__).resolve().parent.parent
Q1 = "How many days of annual leave do I get after my probation ends?"
GOOD = json.dumps(
    {"answerable": True, "claims": [{"text": "You get 20 working days.", "evidence_ids": ["01.3.1"]}], "uncovered_parts": []}
)


def unavailable(retry_after=None):
    return LLMProviderError("LLM provider returned HTTP 503", retryable=True, code="server_error", retry_after=retry_after)


def timed_out():
    return LLMProviderError("LLM provider timed out", retryable=True, code="timeout")


def rate_limited(retry_after=None):
    return LLMProviderError("rate limit", retryable=True, code="rate_limit", retry_after=retry_after)


def auth_error():
    return LLMProviderError("LLM provider rejected the API key", retryable=False, code="auth")


class FakeClock:
    """A clock that only moves when the code under test sleeps or calls the model."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class ScriptedLLM:
    """Plays back replies/exceptions; each call can also consume fake time."""

    def __init__(self, *script, clock=None, call_seconds=0.0):
        self.script = list(script)
        self.timeouts: list[float] = []
        self.clock = clock
        self.call_seconds = call_seconds

    @property
    def calls(self):
        return len(self.timeouts)

    def complete(self, system, user, timeout=None):
        self.timeouts.append(timeout)
        if self.clock is not None:
            self.clock.now += self.call_seconds
        if not self.script:
            raise AssertionError("LLM called more times than scripted")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run(llm, clock, budget=50.0, per_call=25.0, policy=RetryPolicy(), jitter=1.0):
    return complete_with_retry(
        llm,
        "sys",
        "user",
        deadline=clock() + budget,
        per_call_timeout=per_call,
        policy=policy,
        sleep=clock.sleep,
        clock=clock,
        jitter=lambda: jitter,
    )


# ---------------------------------------------------------------------------
# complete_with_retry
# ---------------------------------------------------------------------------


def test_transient_503_then_success_backs_off_and_recovers():
    clock = FakeClock()
    llm = ScriptedLLM(unavailable(), "ok")
    assert run(llm, clock) == ("ok", 2)
    assert clock.sleeps == [1.0]  # base delay, jitter factor 1.0


def test_backoff_grows_and_is_capped():
    clock = FakeClock()
    policy = RetryPolicy(max_attempts=5, base_delay=1.0, max_delay=4.0)
    llm = ScriptedLLM(unavailable(), unavailable(), unavailable(), unavailable(), "ok")
    assert run(llm, clock, policy=policy) == ("ok", 5)
    assert clock.sleeps == [1.0, 2.0, 4.0, 4.0]


def test_jitter_keeps_delay_between_half_and_full():
    policy = RetryPolicy()
    assert policy.backoff(2, jitter=0.0) == 1.0
    assert policy.backoff(2, jitter=1.0) == 2.0


def test_timeout_is_retried_immediately_with_the_remaining_budget():
    clock = FakeClock()
    llm = ScriptedLLM(timed_out(), "ok", clock=clock, call_seconds=25.0)
    assert run(llm, clock) == ("ok", 2)
    assert clock.sleeps == []  # the timeout itself was the wait
    assert llm.timeouts == [25.0, 24.0]  # second call gets what is left of 50 s, minus 1 s headroom


def test_rate_limit_is_retried_with_backoff():
    clock = FakeClock()
    llm = ScriptedLLM(rate_limited(), "ok")
    assert run(llm, clock) == ("ok", 2)
    assert clock.sleeps == [1.0]


def test_retry_exhaustion_raises_the_last_provider_error():
    clock = FakeClock()
    llm = ScriptedLLM(unavailable(), timed_out(), unavailable())
    with pytest.raises(LLMProviderError) as info:
        run(llm, clock)
    assert info.value.code == "server_error" and info.value.attempts == 3
    assert llm.calls == 3  # bounded: never more than max_attempts


@pytest.mark.parametrize(
    "error",
    [
        auth_error(),
        LLMProviderError("not found", retryable=False, code="not_found"),
        LLMProviderError("HTTP 400", retryable=False, code="bad_request"),
    ],
    ids=["auth", "not_found", "bad_request"],
)
def test_permanent_errors_are_never_retried(error):
    clock = FakeClock()
    llm = ScriptedLLM(error, "never used")
    with pytest.raises(LLMProviderError) as info:
        run(llm, clock)
    assert info.value is error and info.value.attempts == 1
    assert llm.calls == 1 and clock.sleeps == []


def test_short_retry_after_is_honoured():
    clock = FakeClock()
    llm = ScriptedLLM(unavailable(retry_after=3.0), "ok")
    assert run(llm, clock) == ("ok", 2)
    assert clock.sleeps == [3.0]  # longer than our own 1 s backoff


def test_long_retry_after_gives_up_at_once():
    clock = FakeClock()
    llm = ScriptedLLM(rate_limited(retry_after=40.0), "never used")
    with pytest.raises(LLMProviderError) as info:
        run(llm, clock)
    assert info.value.code == "rate_limit" and llm.calls == 1 and clock.sleeps == []


def test_no_retry_when_budget_cannot_fit_another_useful_call():
    """Two stalled calls use up the budget: the real error (timeout) is
    reported, not a generic budget message and never a refusal."""
    clock = FakeClock()
    llm = ScriptedLLM(timed_out(), timed_out(), "never used", clock=clock, call_seconds=24.0)
    with pytest.raises(LLMProviderError) as info:
        run(llm, clock, budget=50.0, per_call=25.0)
    assert info.value.code == "timeout" and info.value.attempts == 2
    assert llm.calls == 2


def test_budget_too_small_for_first_call():
    clock = FakeClock()
    llm = ScriptedLLM("never used")
    with pytest.raises(LLMProviderError) as info:
        run(llm, clock, budget=2.0)
    assert info.value.code == "budget_exhausted" and llm.calls == 0


def test_max_attempts_one_disables_retries():
    clock = FakeClock()
    llm = ScriptedLLM(unavailable(), "never used")
    with pytest.raises(LLMProviderError):
        run(llm, clock, policy=RetryPolicy(max_attempts=1))
    assert llm.calls == 1


def test_retry_hook_reports_code_attempt_and_delay():
    clock = FakeClock()
    seen = []
    complete_with_retry(
        ScriptedLLM(unavailable(), "ok"), "s", "u", deadline=clock() + 50, per_call_timeout=25,
        on_retry=lambda exc, n, d: seen.append((exc.code, n, d)), sleep=clock.sleep, clock=clock, jitter=lambda: 1.0,
    )
    assert seen == [("server_error", 1, 1.0)]


# ---------------------------------------------------------------------------
# Retry-After parsing and configuration
# ---------------------------------------------------------------------------


def _exc_with_headers(headers):
    class E(Exception):
        pass

    e = E()
    e.response = httpx.Response(503, headers=headers)
    return e


@pytest.mark.parametrize(
    "headers, expected",
    [
        ({"retry-after": "3"}, 3.0),
        ({"retry-after-ms": "1500"}, 1.5),
        ({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, None),
        ({}, None),
    ],
)
def test_retry_after_header_parsing(headers, expected):
    assert _retry_after(_exc_with_headers(headers)) == expected


def test_real_sdk_503_carries_retry_after():
    openai = pytest.importorskip("openai")
    from app.llm import OpenAICompatibleClient

    client = OpenAICompatibleClient(LLMConfig(api_key="k", model="m", base_url="https://example.test/v1"))
    req = httpx.Request("POST", "https://example.test/v1/chat/completions")
    err = openai.InternalServerError("HTTP 503", response=httpx.Response(503, request=req, headers={"retry-after": "2"}), body=None)

    def create(**kwargs):
        raise err

    client._client.chat.completions.create = create
    with pytest.raises(LLMProviderError) as info:
        client.complete("s", "u")
    assert (info.value.code, info.value.retryable, info.value.retry_after) == ("server_error", True, 2.0)


def test_max_attempts_config():
    base = {"LLM_API_KEY": "k", "LLM_MODEL": "m"}
    assert LLMConfig.from_env(base).max_attempts == 3
    assert LLMConfig.from_env({**base, "LLM_MAX_ATTEMPTS": "1"}).max_attempts == 1
    for bad in ("0", "6", "x"):
        with pytest.raises(LLMConfigError, match="LLM_MAX_ATTEMPTS"):
            LLMConfig.from_env({**base, "LLM_MAX_ATTEMPTS": bad})


# ---------------------------------------------------------------------------
# Answer layer: provider retries do not consume the validation retry
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(ROOT / "policies")


@pytest.fixture(scope="module")
def retriever(corpus):
    return BM25Retriever(corpus)


class PromptRecordingLLM(ScriptedLLM):
    def __init__(self, *script):
        super().__init__(*script)
        self.prompts = []

    def complete(self, system, user, timeout=None):
        self.prompts.append(user)
        return super().complete(system, user, timeout)


def test_503_then_answer_keeps_citations(corpus, retriever):
    llm = PromptRecordingLLM(unavailable(), GOOD)
    result = answer_question(Q1, corpus, retriever, llm, max_docs=4)
    assert result.answerable and result.evidence_ids == ("01.3.1",) and result.attempts == 2
    assert "rejected" not in llm.prompts[1]  # same prompt: the provider failed, not the model


def test_provider_retry_does_not_use_up_the_validation_retry(corpus, retriever):
    llm = PromptRecordingLLM(unavailable(), "not json", unavailable(), GOOD)
    result = answer_question(Q1, corpus, retriever, llm, max_docs=4)
    assert result.answerable and result.attempts == 4
    assert "rejected" in llm.prompts[2] and "rejected" in llm.prompts[3]  # corrective turn, retried after 503


def test_exhausted_503s_are_a_failure_not_a_refusal(corpus, retriever):
    llm = ScriptedLLM(unavailable(), unavailable(), unavailable())
    with pytest.raises(LLMProviderError) as info:
        answer_question(Q1, corpus, retriever, llm, max_docs=4)
    assert info.value.code == "server_error" and info.value.attempts == 3


def test_retry_policy_from_settings_is_used(corpus, retriever):
    llm = ScriptedLLM(unavailable(), "never used")
    with pytest.raises(LLMProviderError):
        answer_question(Q1, corpus, retriever, llm, max_docs=4, retry_policy=RetryPolicy(max_attempts=1))
    assert llm.calls == 1


# ---------------------------------------------------------------------------
# API: contract preserved through retries
# ---------------------------------------------------------------------------


def api(llm, max_attempts=3):
    settings = Settings(llm=LLMConfig(api_key="placeholder-key-for-tests", model="m", max_attempts=max_attempts))
    return TestClient(create_app(settings, llm_client=llm), raise_server_exceptions=False)


def test_api_recovers_from_transient_503(no_real_backoff, caplog):
    llm = ScriptedLLM(unavailable(), unavailable(), GOOD)
    with api(llm) as client, caplog.at_level(logging.INFO, logger="policy_qa"):
        response = client.post("/ask", json={"question": Q1})
    assert response.status_code == 200
    body = response.json()
    assert list(body) == ["question", "answered", "answer", "citations"]
    assert body["answered"] is True and body["citations"]
    assert llm.calls == 3 and len(no_real_backoff) == 2  # backed off twice
    assert caplog.text.count("retrying in") == 2 and "code=server_error" in caplog.text


@pytest.mark.parametrize(
    "script, message",
    [
        ([unavailable()] * 3, "LLM provider unavailable"),
        ([timed_out()] * 3, "LLM provider timed out"),
        ([auth_error()], "LLM provider authentication failed"),
    ],
    ids=["503-exhausted", "timeout-exhausted", "auth-permanent"],
)
def test_api_failures_stay_500_errors(script, message, caplog):
    llm = ScriptedLLM(*script)
    with api(llm) as client, caplog.at_level(logging.INFO, logger="policy_qa"):
        response = client.post("/ask", json={"question": Q1})
    assert response.status_code == 500 and response.json() == {"error": message}
    assert llm.calls == len(script)
    assert f"attempts={len(script)}" in caplog.text
