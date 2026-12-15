"""Provider-client tests. The network call is replaced, so no key is needed.

Checks that each real OpenAI-SDK exception becomes the right LLMProviderError
(retryable or not) and that the request carries the settings we rely on.
"""

from types import SimpleNamespace

import pytest

openai = pytest.importorskip("openai")
import httpx  # noqa: E402  (installed with openai)

from app.llm import LLMConfig, LLMProviderError, OpenAICompatibleClient  # noqa: E402
from tests.fake_secrets import UNIT_TEST_KEY  # noqa: E402

REQ = httpx.Request("POST", "https://example.test/v1/chat/completions")


def status_error(cls, code):
    return cls(f"HTTP {code}", response=httpx.Response(code, request=REQ), body=None)


@pytest.fixture
def client():
    return OpenAICompatibleClient(LLMConfig(api_key=UNIT_TEST_KEY, model="test-model", base_url="https://example.test/v1"))


def patch_create(client, behaviour):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if isinstance(behaviour, Exception):
            raise behaviour
        return behaviour

    client._client.chat.completions.create = create
    return calls


def ok_response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_successful_call_sends_expected_settings(client):
    calls = patch_create(client, ok_response('{"answerable": false, "claims": []}'))
    assert client.complete("sys", "user", timeout=12) == '{"answerable": false, "claims": []}'
    sent = calls[0]
    assert sent["model"] == "test-model"
    assert sent["temperature"] == 0
    assert sent["timeout"] == 12
    assert sent["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in sent["messages"]] == ["system", "user"]


def test_json_mode_can_be_disabled():
    c = OpenAICompatibleClient(LLMConfig(api_key="k", model="m", json_mode=False))
    calls = patch_create(c, ok_response("{}"))
    c.complete("s", "u")
    assert "response_format" not in calls[0]


def test_sdk_does_not_retry_on_its_own(client):
    assert client._client.max_retries == 0


@pytest.mark.parametrize(
    "exc, retryable, message",
    [
        (openai.APITimeoutError(request=REQ), True, "timed out"),
        (openai.APIConnectionError(request=REQ), True, "connect"),
        (status_error(openai.RateLimitError, 429), True, "rate limit"),
        (status_error(openai.InternalServerError, 503), True, "HTTP 503"),
        (status_error(openai.AuthenticationError, 401), False, "API key"),
        (status_error(openai.PermissionDeniedError, 403), False, "API key"),
        (status_error(openai.NotFoundError, 404), False, "not found"),
        (status_error(openai.BadRequestError, 400), False, "HTTP 400"),
    ],
)
def test_sdk_errors_map_to_provider_errors(client, exc, retryable, message):
    patch_create(client, exc)
    with pytest.raises(LLMProviderError, match=message) as info:
        client.complete("s", "u")
    assert info.value.retryable is retryable


@pytest.mark.parametrize("response", [ok_response(None), ok_response(""), SimpleNamespace(choices=[])])
def test_empty_replies_are_failures_not_refusals(client, response):
    patch_create(client, response)
    with pytest.raises(LLMProviderError):
        client.complete("s", "u")


def test_api_key_never_appears_in_error_messages(client):
    patch_create(client, status_error(openai.AuthenticationError, 401))
    with pytest.raises(LLMProviderError) as info:
        client.complete("s", "u")
    assert UNIT_TEST_KEY not in str(info.value)
