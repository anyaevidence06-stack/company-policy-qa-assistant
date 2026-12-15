"""Stage 5 API tests with FastAPI's TestClient.

The app is built with ``create_app(settings, llm_client)`` so every test injects
its own settings and a scripted model. No API key or network is used.
"""

import ipaddress
import json
import logging
import socket

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.config import Settings
from app.llm import LLMConfig, LLMProviderError
from app.main import create_app
from app.retrieval import BM25Retriever
from app.validation.citations import PARTIAL_GENERIC, REFUSAL_TEXT, CitationError
from tests.fake_secrets import OPENAI_STYLE, UNIT_TEST_KEY

Q1 = "How many days of annual leave do I get after my probation ends?"
Q11 = (
    "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
    "Is that within the limit, and who needs to approve my claim?"
)
Q14 = "Can I bring my dog to the office?"
REFUSAL_REPLY = {"answerable": False, "claims": [], "uncovered_parts": []}
CONTRACT_KEYS = ["question", "answered", "answer", "citations"]
INTERNAL_WORDS = ["warnings", "notes", "refusal_reason", "supplied_evidence_ids", "complete", "attempts", "uncovered_parts", "evidence_ids"]


class ScriptedLLM:
    def __init__(self, *script):
        self.script = list(script)
        self.calls = 0

    def complete(self, system, user, timeout=None):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, str) else json.dumps(item)


def claims_reply(*claims, uncovered=()):
    return {
        "answerable": True,
        "claims": [{"text": t, "evidence_ids": list(ids)} for t, ids in claims],
        "uncovered_parts": list(uncovered),
    }


def no_llm_settings():
    return Settings(llm=None, llm_error="Missing required environment variable(s): LLM_API_KEY, LLM_MODEL.")


@pytest.fixture
def make_client():
    clients = []

    def _make(*script, settings=None, llm=None):
        llm = llm if llm is not None else ScriptedLLM(*script)
        client = TestClient(create_app(settings or no_llm_settings(), llm_client=llm), raise_server_exceptions=False)
        client.__enter__()  # runs the lifespan (start-up)
        clients.append(client)
        return client, llm

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


def assert_error(response, status):
    assert response.status_code == status
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert list(body) == ["error"] and isinstance(body["error"], str) and body["error"]
    assert "detail" not in body
    return body["error"]


# 1 + 19. Health -------------------------------------------------------------


def test_1_health_exact_response(make_client):
    client, _ = make_client()
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    assert r.headers["content-type"] == "application/json"


def test_19_health_works_with_no_llm_credentials_from_env():
    settings = Settings.from_env({})  # nothing configured at all
    assert settings.llm is None and "LLM_API_KEY" in settings.llm_error
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.app.state.llm_client is None
        assert isinstance(client.app.state.retriever, BM25Retriever)  # BM25 by default


# 2. Successful answer -------------------------------------------------------


def test_2_successful_answer(make_client):
    client, llm = make_client(claims_reply(("You get 20 working days of paid annual leave after probation.", ["01.3.1"])))
    r = client.post("/ask", json={"question": Q1})
    assert r.status_code == 200
    assert r.json() == {
        "question": Q1,
        "answered": True,
        "answer": "You get 20 working days of paid annual leave after probation.",
        "citations": [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "3",
                "quote": "Full-time employees receive **20 working days** of paid annual leave per calendar year after completing probation.",
            }
        ],
    }
    assert llm.calls == 1


# 3. Refusal -----------------------------------------------------------------


def test_3_refusal_response(make_client):
    client, _ = make_client(REFUSAL_REPLY)
    r = client.post("/ask", json={"question": Q14})
    assert r.status_code == 200
    assert r.json() == {"question": Q14, "answered": False, "answer": REFUSAL_TEXT, "citations": []}


# 4. Partial answer ----------------------------------------------------------


def test_4_partial_answer_states_the_gap(make_client):
    mixed = claims_reply(
        ("You get 20 working days of annual leave after probation.", ["01.3.1"]),
        ("You can sell unused days back.", ["99.9.9"]),  # unknown ID: dropped after retry
    )
    client, llm = make_client(mixed, mixed)
    body = client.post("/ask", json={"question": Q1}).json()
    assert body["answered"] is True
    assert body["answer"].endswith(PARTIAL_GENERIC)
    assert "sell" not in body["answer"]
    assert [c["section"] for c in body["citations"]] == ["3"]
    assert llm.calls == 2


def test_4b_uncovered_parts_are_named_in_the_answer(make_client):
    reply = claims_reply(("You get 20 working days.", ["01.3.1"]), uncovered=["whether leave can be sold back"])
    client, _ = make_client(reply)
    body = client.post("/ask", json={"question": Q1}).json()
    assert body["answer"] == "You get 20 working days. The policy documents do not cover: whether leave can be sold back."


# 5. Multiple citations ------------------------------------------------------


def test_5_multiple_citations_from_two_documents(make_client):
    reply = claims_reply(
        ("Yes. The domestic hotel limit is NGN 80,000 per night, so NGN 70,000 is within it.", ["04.4.1"]),
        ("Items above NGN 50,000 need approval from your line manager and Finance.", ["05.3.2"]),
    )
    client, _ = make_client(reply)
    body = client.post("/ask", json={"question": Q11}).json()
    assert [(c["doc_id"], c["section"]) for c in body["citations"]] == [
        ("04_business_travel_policy", "4"),
        ("05_expense_reimbursement_policy", "3"),
    ]


# 6. Exact echo --------------------------------------------------------------


@pytest.mark.parametrize("question", ["  How much paternity leave do I get?  ", "Line one\nline two?", "Café — NGN 25,000 gift?"])
def test_6_question_is_echoed_exactly(make_client, question):
    client, _ = make_client(REFUSAL_REPLY)
    assert client.post("/ask", json={"question": question}).json()["question"] == question


# 7-12. Input validation -----------------------------------------------------


def test_7_missing_question(make_client):
    client, llm = make_client()
    assert "required" in assert_error(client.post("/ask", json={"q": "x"}), 422)
    assert llm.calls == 0


@pytest.mark.parametrize("value", ["", "   ", "\n\t "], ids=["empty", "spaces", "whitespace"])
def test_8_9_empty_and_whitespace_questions(make_client, value):
    client, llm = make_client()
    assert "empty" in assert_error(client.post("/ask", json={"question": value}), 422)
    assert llm.calls == 0


def test_10_question_length_limit(make_client):
    client, _ = make_client(REFUSAL_REPLY)
    assert "1000" in assert_error(client.post("/ask", json={"question": "a" * 1001}), 422)
    assert client.post("/ask", json={"question": "a" * 1000}).status_code == 200  # boundary is allowed


@pytest.mark.parametrize("value", [123, 1.5, True, None, ["a question"], {"text": "a question"}])
def test_11_non_string_question(make_client, value):
    client, _ = make_client()
    assert "string" in assert_error(client.post("/ask", json={"question": value}), 422)


@pytest.mark.parametrize(
    "raw, status",
    [
        (b'{"question": "unterminated', 400),
        (b"", 400),
        (b"question=hello", 400),
        (b"\xff\xfe", 400),
        (b'["How much leave?"]', 422),
        (b'"How much leave?"', 422),
    ],
)
def test_12_malformed_json(make_client, raw, status):
    client, _ = make_client()
    assert_error(client.post("/ask", content=raw, headers={"Content-Type": "application/json"}), status)


# 13-16. Failures are 500s, never refusals -----------------------------------


def test_13_provider_timeout(make_client):
    timeout = LLMProviderError("LLM provider timed out", retryable=True, code="timeout")
    client, llm = make_client(timeout, timeout, timeout)
    assert assert_error(client.post("/ask", json={"question": Q1}), 500) == "LLM provider timed out"
    assert llm.calls == 3  # bounded retries within the budget, then a 500 (never a refusal)


def test_14_missing_api_configuration(make_client):
    client = TestClient(create_app(no_llm_settings()), raise_server_exceptions=False)
    with client:
        assert client.get("/health").status_code == 200
        assert assert_error(client.post("/ask", json={"question": Q1}), 500) == "LLM provider is not configured"


def test_15_citation_validation_failure(make_client, monkeypatch):
    def broken(result, corpus):
        raise CitationError("Evidence 01.3.1 no longer matches its source file")

    monkeypatch.setattr(main_module, "build_final_answer", broken)
    client, _ = make_client(claims_reply(("You get 20 working days.", ["01.3.1"])))
    assert assert_error(client.post("/ask", json={"question": Q1}), 500) == "Citation verification failed"


def test_16_unexpected_exception_is_a_generic_500(make_client):
    client, _ = make_client(RuntimeError("boom: internal path /srv/secret"))
    message = assert_error(client.post("/ask", json={"question": Q1}), 500)
    assert message == "Internal server error"


def test_unusable_model_output_is_a_500_not_a_refusal(make_client):
    client, _ = make_client("not json", "still not json")
    assert assert_error(client.post("/ask", json={"question": Q1}), 500) == "The language model returned an unusable response"


# 17. Error shape everywhere -------------------------------------------------


@pytest.mark.parametrize(
    "method, path, status",
    [("get", "/ask", 405), ("get", "/nope", 404), ("post", "/health", 405), ("put", "/ask", 405)],
)
def test_17_framework_errors_use_the_contract_shape(make_client, method, path, status):
    client, _ = make_client()
    assert_error(getattr(client, method)(path), status)


# 18. No internal fields -----------------------------------------------------


@pytest.mark.parametrize(
    "script",
    [
        [claims_reply(("You get 20 working days.", ["01.3.1"]))],
        [REFUSAL_REPLY],
        [claims_reply(("You get 20 working days.", ["01.3.1"]), ("Bad.", ["99.9.9"]))] * 2,
        [claims_reply(("Invented 8% rule.", ["01.3.1"]))] * 2,  # becomes a no_supported_claims refusal
    ],
    ids=["answer", "refusal", "partial", "validated_refusal"],
)
def test_18_no_internal_fields_leak(make_client, script):
    client, _ = make_client(*script)
    r = client.post("/ask", json={"question": Q1})
    body = r.json()
    assert r.status_code == 200 and list(body) == CONTRACT_KEYS
    for c in body["citations"]:
        assert list(c) == ["doc_id", "section", "quote"]
    for word in INTERNAL_WORDS:
        assert word not in r.text


# 20. Start-up makes no network request and no LLM call ----------------------


def _is_loopback(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode()
    if host is None or host == "localhost":
        return True
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False  # any other hostname would need DNS and an external connection


def block_external_network(monkeypatch) -> list:
    """Make every non-loopback connection or DNS lookup fail and record it.

    Loopback and Unix-domain sockets stay allowed: asyncio needs them for its
    own event-loop wake-up channel (on Windows, socket.socketpair() connects to
    127.0.0.1), and they never leave the machine. Returns the list of blocked
    attempts so a test can assert it stays empty.
    """
    attempts = []
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_create_connection, real_getaddrinfo = socket.create_connection, socket.getaddrinfo

    def external(address) -> bool:
        # AF_UNIX addresses are paths (str/bytes); IP addresses are tuples.
        return isinstance(address, tuple) and not _is_loopback(address[0])

    def refuse(what):
        attempts.append(what)
        raise OSError(f"external network disabled in test: {what}")

    def connect(sock, address):
        if external(address):
            refuse(("connect", address))
        return real_connect(sock, address)

    def connect_ex(sock, address):
        if external(address):
            refuse(("connect_ex", address))
        return real_connect_ex(sock, address)

    def create_connection(address, *args, **kwargs):
        if external(address):
            refuse(("create_connection", address))
        return real_create_connection(address, *args, **kwargs)

    def getaddrinfo(host, *args, **kwargs):
        if not _is_loopback(host):
            refuse(("getaddrinfo", host))
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return attempts


def test_20_startup_makes_no_network_requests(monkeypatch):
    attempts = block_external_network(monkeypatch)

    # A real provider client, configured but never called during start-up.
    settings = Settings(llm=LLMConfig(api_key=UNIT_TEST_KEY, model="test-model", base_url="https://example.invalid/v1"))
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json() == {"status": "ok"}
    assert attempts == []


def test_20_also_holds_with_windows_style_loopback_socketpair(monkeypatch):
    """Windows' asyncio event loop builds its internal socket pair by connecting
    to 127.0.0.1. Reproduce that on every platform: start-up must still pass."""
    monkeypatch.setattr(socket, "socketpair", socket._fallback_socketpair)
    test_20_startup_makes_no_network_requests(monkeypatch)


def test_20_guard_blocks_external_and_allows_loopback(monkeypatch):
    """The guard must actually catch external traffic, or test 20 proves nothing."""
    attempts = block_external_network(monkeypatch)

    # External: refused before any packet is sent (203.0.113.0/24 is a documentation range).
    with pytest.raises(OSError, match="external network disabled"):
        socket.create_connection(("203.0.113.10", 443), timeout=1)
    with socket.socket() as s, pytest.raises(OSError, match="external network disabled"):
        s.connect(("203.0.113.10", 443))
    with pytest.raises(OSError, match="external network disabled"):
        socket.getaddrinfo("example.invalid", 443)
    assert [a[0] for a in attempts] == ["create_connection", "connect", "getaddrinfo"]

    # Loopback: a real local connection still works.
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.create_connection(server.getsockname(), timeout=1):
            pass
    a, b = socket._fallback_socketpair()  # the Windows-style pair
    a.close()
    b.close()
    assert len(attempts) == 3  # nothing new recorded for loopback


def test_20b_startup_does_not_call_the_llm(make_client):
    _, llm = make_client()
    assert llm.calls == 0


# Secrets and configuration --------------------------------------------------


def test_api_key_never_reaches_responses_or_logs(make_client, caplog):
    settings = Settings(llm=LLMConfig(api_key=OPENAI_STYLE, model="m"))
    failing = ScriptedLLM(LLMProviderError("LLM provider rejected the API key", retryable=False, code="auth"))
    client, _ = make_client(settings=settings, llm=failing)
    with caplog.at_level(logging.DEBUG):
        r = client.post("/ask", json={"question": Q1})
    assert r.status_code == 500 and OPENAI_STYLE not in r.text
    assert OPENAI_STYLE not in caplog.text


def test_settings_from_env():
    s = Settings.from_env(
        {"PORT": "9000", "RETRIEVER": "BM25", "MAX_DOCS": "3", "LLM_API_KEY": "k", "LLM_MODEL": "m", "LLM_TIMEOUT_SECONDS": "20"}
    )
    assert (s.port, s.retriever, s.max_docs, s.llm.timeout_seconds) == (9000, "bm25", 3, 20.0)
    assert Settings.from_env({}).port == 8000


@pytest.mark.parametrize("env", [{"PORT": "eighty"}, {"PORT": "70000"}, {"RETRIEVER": "vector"}, {"MAX_DOCS": "0"}])
def test_invalid_settings_fail_loudly(env):
    with pytest.raises(ValueError):
        Settings.from_env(env)


def test_bad_policies_dir_stops_startup():
    with pytest.raises(Exception, match="not found"):
        with TestClient(create_app(Settings(policies_dir=__import__("pathlib").Path("/nonexistent")))):
            pass
