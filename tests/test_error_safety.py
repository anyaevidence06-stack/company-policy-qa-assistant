"""Sensitive information must never leave the server in an error response,
and must be redacted from server logs.

Every fake failure below deliberately carries secrets: API keys in several
provider formats, a bearer token, an internal URL, an organisation id and a raw
provider response body.
"""

import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMConfig, LLMProviderError, OpenAICompatibleClient
from app.log_safety import REDACTED, redact
from app.main import PROVIDER_MESSAGES, create_app
from tests.fake_secrets import GOOGLE_STYLE, GROQ_STYLE, JWT_STYLE, OPENAI_STYLE, PLAIN_CONFIG_KEY

openai = pytest.importorskip("openai")

CONFIGURED_KEY = PLAIN_CONFIG_KEY  # matches no pattern: only the literal rule catches it
SECRETS = [
    CONFIGURED_KEY,
    OPENAI_STYLE,
    GOOGLE_STYLE,
    GROQ_STYLE,
    JWT_STYLE,
    "org-PRIVATE-ORG-7788",
    "internal-gateway.corp.example",
    "req_INTERNAL_REQUEST_ID",
]
SENSITIVE_TEXT = (
    f"401 Unauthorized: Authorization: Bearer {SECRETS[1]} rejected; key={CONFIGURED_KEY}; "
    f"also tried {SECRETS[2]} and {SECRETS[3]} token {SECRETS[4]} for {SECRETS[5]} "
    f"via https://{SECRETS[6]}/v1 request {SECRETS[7]} body={{\"error\": \"invalid api key {SECRETS[1]}\"}}"
)
Q = "How many days of annual leave do I get after my probation ends?"
ALLOWED_PUBLIC = set(PROVIDER_MESSAGES.values()) | {
    "LLM provider is not configured",
    "The language model returned an unusable response",
    "Citation verification failed",
    "Internal server error",
}


class RaisingLLM:
    def __init__(self, exc):
        self.exc = exc

    def complete(self, system, user, timeout=None):
        raise self.exc


def settings():
    return Settings(llm=LLMConfig(api_key=CONFIGURED_KEY, model="m", base_url="https://example.test/v1"))


def run(llm, caplog):
    with caplog.at_level(logging.DEBUG):
        with TestClient(create_app(settings(), llm_client=llm), raise_server_exceptions=False) as client:
            response = client.post("/ask", json={"question": Q})
    return response, caplog.text


def assert_nothing_leaks(response, log_text):
    assert response.status_code == 500
    body = response.json()
    assert list(body) == ["error"] and body["error"] in ALLOWED_PUBLIC
    for secret in SECRETS:
        assert secret not in response.text, f"leaked to client: {secret}"
        assert secret not in log_text, f"leaked to log: {secret}"


@pytest.mark.parametrize("code", sorted(LLMProviderError.CODES))
def test_provider_error_text_never_reaches_the_client_or_log(caplog, code):
    response, log_text = run(RaisingLLM(LLMProviderError(SENSITIVE_TEXT, retryable=False, code=code)), caplog)
    assert_nothing_leaks(response, log_text)
    assert response.json()["error"] == PROVIDER_MESSAGES[code]
    assert f"LLMProviderError code={code}" in log_text  # the log still says what failed


def test_unknown_code_falls_back_to_generic_message(caplog):
    response, log_text = run(RaisingLLM(LLMProviderError(SENSITIVE_TEXT, retryable=False, code="weird")), caplog)
    assert_nothing_leaks(response, log_text)
    assert response.json()["error"] == "LLM provider error"


def test_unexpected_exception_logs_type_and_location_but_no_message(caplog):
    """No exception message text is logged at all: only the type chain and
    code locations. So every planted secret is absent, including non-credential
    details such as hostnames, account and request ids."""
    response, log_text = run(RaisingLLM(RuntimeError(SENSITIVE_TEXT)), caplog)
    assert_nothing_leaks(response, log_text)
    assert response.json() == {"error": "Internal server error"}
    assert "RuntimeError at " in log_text and "in complete" in log_text  # still debuggable
    assert "Traceback" not in log_text


def test_chained_exception_types_are_logged_without_messages(caplog):
    def fail():
        try:
            raise KeyError(SENSITIVE_TEXT)
        except KeyError as inner:
            raise ValueError(SENSITIVE_TEXT) from inner

    class ChainLLM:
        def complete(self, system, user, timeout=None):
            fail()

    response, log_text = run(ChainLLM(), caplog)
    assert_nothing_leaks(response, log_text)
    assert "ValueError <- KeyError" in log_text


def test_model_reply_text_is_not_logged_on_failure_or_success(caplog):
    """Model output is provider response content: logs keep only problem categories."""
    marker = "MODEL-PRIVATE-TEXT-5531"
    bad_claim = '{"answerable": true, "claims": [{"text": "%s 77 days", "evidence_ids": ["99.9.9"]}], "uncovered_parts": []}' % marker
    good_and_bad = (
        '{"answerable": true, "claims": [{"text": "You get 20 working days.", "evidence_ids": ["01.3.1"]},'
        ' {"text": "%s", "evidence_ids": ["99.9.9"]}], "uncovered_parts": []}' % marker
    )

    class Replies:
        def __init__(self, *r):
            self.r = list(r)

        def complete(self, system, user, timeout=None):
            return self.r.pop(0)

    for llm in (Replies("not json " + marker, "still not json " + marker), Replies(bad_claim, bad_claim), Replies(good_and_bad, good_and_bad)):
        caplog.clear()
        response, log_text = run(llm, caplog)
        assert marker not in log_text
        assert marker not in response.text
    assert "dropped=['Dropped claim (cites unknown evidence ID '" in log_text or "Dropped unsupported claim" in log_text


def test_every_provider_code_has_a_fixed_message():
    assert set(LLMProviderError.CODES) == set(PROVIDER_MESSAGES)
    for message in PROVIDER_MESSAGES.values():
        assert message.startswith("LLM ") and len(message) < 60


def test_embedding_fallback_warning_has_no_exception_text():
    from app.corpus import load_corpus
    from app.config import PROJECT_ROOT
    from app.retrieval import build_retriever

    class Broken:
        def embed_documents(self, texts):
            raise OSError(SENSITIVE_TEXT)

        def embed_query(self, text):
            raise OSError(SENSITIVE_TEXT)

    _, warning = build_retriever(load_corpus(PROJECT_ROOT / "policies"), "hybrid", embedder=Broken())
    assert warning == "Embedding model unavailable (OSError); using BM25 only."


@pytest.mark.parametrize(
    "sdk_error, expected",
    [
        (openai.AuthenticationError, "LLM provider authentication failed"),
        (openai.RateLimitError, "LLM provider rate limit exceeded"),
        (openai.InternalServerError, "LLM provider unavailable"),
        (openai.BadRequestError, "LLM provider rejected the request"),
    ],
)
def test_real_sdk_errors_with_sensitive_bodies(caplog, sdk_error, expected):
    """The real client, with the SDK raising errors whose messages and bodies
    contain secrets (providers sometimes echo part of the key back)."""
    status = {"AuthenticationError": 401, "RateLimitError": 429, "InternalServerError": 500, "BadRequestError": 400}[sdk_error.__name__]
    request = httpx.Request("POST", f"https://{SECRETS[6]}/v1/chat/completions", headers={"Authorization": f"Bearer {CONFIGURED_KEY}"})
    exc = sdk_error(SENSITIVE_TEXT, response=httpx.Response(status, request=request, text=SENSITIVE_TEXT), body={"error": SENSITIVE_TEXT})

    client = OpenAICompatibleClient(settings().llm)

    def create(**kwargs):
        raise exc

    client._client.chat.completions.create = create
    response, log_text = run(client, caplog)
    assert_nothing_leaks(response, log_text)
    assert response.json()["error"] == expected
    assert f"cause={sdk_error.__name__}" in log_text and f"status={status}" in log_text  # useful diagnosis


def test_redact_covers_each_secret_shape():
    cleaned = redact(SENSITIVE_TEXT, secrets=(CONFIGURED_KEY,))
    for secret in SECRETS[:5]:
        assert secret not in cleaned
    assert "AIza" not in redact(f"GET /v1/models?key={GOOGLE_STYLE}&alt=json")
    assert redact("https://host/v1?key=abc123def&alt=json") == "https://host/v1?[REDACTED]&alt=json"
    assert redact("nothing secret here: 20 working days") == "nothing secret here: 20 working days"


def test_http_client_loggers_are_quietened():
    """The SDK logs each request URL at INFO via httpx (or httpx2 in newer
    SDK versions). install() raises them to WARNING."""
    from app import log_safety

    for name in ("openai", "httpx", "httpx2", "httpcore"):
        logging.getLogger(name).setLevel(logging.NOTSET)
    log_safety.install(logging.getLogger("policy_qa_test"), secrets=())
    for name in ("openai", "httpx", "httpx2", "httpcore"):
        assert logging.getLogger(name).level >= logging.WARNING
