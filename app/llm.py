"""Provider layer: the only module that knows how to talk to an LLM.

Everything provider-specific lives here. The answer layer depends only on the
``LLMClient`` protocol (one method: system + user text in, raw text out), so
switching between Gemini, Groq, OpenAI, a local Ollama server or anything else
with an OpenAI-compatible endpoint is a configuration change, not a code change.

Configuration (environment variables):

    LLM_API_KEY           required. For a local server that ignores keys, any
                          non-empty value works (e.g. "ollama").
    LLM_MODEL             required, e.g. a Gemini Flash model id copied from
                          AI Studio. Kept out of code because ids are retired.
    LLM_BASE_URL          optional. Unset means OpenAI itself. Examples:
                          https://generativelanguage.googleapis.com/v1beta/openai/
                          https://api.groq.com/openai/v1
                          http://localhost:11434/v1
    LLM_TIMEOUT_SECONDS   optional, default 25. Per call.
    LLM_JSON_MODE         optional, default true. Ask the provider for JSON
                          output (response_format). Set false if a provider
                          rejects the parameter; the parser copes either way.

Errors are split so the API can tell a refusal from a failure:
  * LLMConfigError   - the service is misconfigured (missing key or model).
  * LLMProviderError - the call failed (timeout, rate limit, auth, 5xx...).
    ``retryable`` says whether trying again could help.
Neither is ever turned into "the documents do not contain this".
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol


class AnswerGenerationError(Exception):
    """Base class for every technical failure while producing an answer.

    The API layer maps these to HTTP 500. They must never become a refusal.
    """


class LLMConfigError(AnswerGenerationError):
    pass


class LLMProviderError(AnswerGenerationError):
    """A failed provider call.

    ``code`` is a fixed category used to build the public error message; the
    free-text message is for server logs only and is never sent to clients.
    """

    CODES = frozenset(
        {"timeout", "connection", "rate_limit", "auth", "not_found", "server_error", "bad_request",
         "empty_response", "budget_exhausted", "provider_error"}
    )

    def __init__(self, message: str, retryable: bool, code: str = "provider_error") -> None:
        super().__init__(message)
        self.retryable = retryable
        self.code = code if code in self.CODES else "provider_error"


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    model: str
    base_url: str | None = None
    timeout_seconds: float = 25.0
    json_mode: bool = True

    def __repr__(self) -> str:  # never print the key in logs or tracebacks
        return f"LLMConfig(model={self.model!r}, base_url={self.base_url!r}, timeout={self.timeout_seconds}, json_mode={self.json_mode})"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "LLMConfig":
        env = os.environ if env is None else env
        api_key = env.get("LLM_API_KEY", "").strip()
        model = env.get("LLM_MODEL", "").strip()
        missing = [name for name, value in (("LLM_API_KEY", api_key), ("LLM_MODEL", model)) if not value]
        if missing:
            raise LLMConfigError(
                f"Missing required environment variable(s): {', '.join(missing)}. "
                "Copy .env.example to .env and fill them in."
            )
        try:
            timeout = float(env.get("LLM_TIMEOUT_SECONDS", "25"))
        except ValueError as exc:
            raise LLMConfigError("LLM_TIMEOUT_SECONDS must be a number") from exc
        if not 1 <= timeout <= 55:
            raise LLMConfigError("LLM_TIMEOUT_SECONDS must be between 1 and 55 (requests must finish within 60 s)")
        json_mode = env.get("LLM_JSON_MODE", "true").strip().lower() not in {"0", "false", "no"}
        base_url = env.get("LLM_BASE_URL", "").strip() or None
        return cls(api_key=api_key, model=model, base_url=base_url, timeout_seconds=timeout, json_mode=json_mode)


class LLMClient(Protocol):
    def complete(self, system: str, user: str, timeout: float | None = None) -> str:
        """Return the model's raw text reply, or raise LLMProviderError."""
        ...


class OpenAICompatibleClient:
    """Calls any provider that implements the OpenAI chat-completions API."""

    def __init__(self, config: LLMConfig) -> None:
        import openai  # imported here so tests and BM25 tooling never need it

        self._openai = openai
        self.config = config
        # max_retries=0: retries are decided by the answer layer, which knows
        # the overall 60-second budget. The SDK's own retries would not.
        self._client = openai.OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            max_retries=0,
        )

    def complete(self, system: str, user: str, timeout: float | None = None) -> str:
        oa = self._openai
        kwargs = {
            "model": self.config.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "timeout": timeout or self.config.timeout_seconds,
        }
        if self.config.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = self._client.chat.completions.create(**kwargs)
        except oa.APITimeoutError as exc:
            raise LLMProviderError("LLM provider timed out", retryable=True, code="timeout") from exc
        except oa.APIConnectionError as exc:
            raise LLMProviderError("Could not connect to the LLM provider", retryable=True, code="connection") from exc
        except oa.RateLimitError as exc:
            raise LLMProviderError("LLM provider rate limit or quota exceeded", retryable=True, code="rate_limit") from exc
        except (oa.AuthenticationError, oa.PermissionDeniedError) as exc:
            raise LLMProviderError("LLM provider rejected the API key", retryable=False, code="auth") from exc
        except oa.NotFoundError as exc:
            raise LLMProviderError(f"LLM model or endpoint not found ({self.config.model})", retryable=False, code="not_found") from exc
        except oa.APIStatusError as exc:
            raise LLMProviderError(
                f"LLM provider returned HTTP {exc.status_code}",
                retryable=exc.status_code >= 500,
                code="server_error" if exc.status_code >= 500 else "bad_request",
            ) from exc
        except oa.OpenAIError as exc:
            raise LLMProviderError(f"LLM provider error: {type(exc).__name__}", retryable=False, code="provider_error") from exc

        if not response.choices:
            raise LLMProviderError("LLM provider returned no choices", retryable=True, code="empty_response")
        content = response.choices[0].message.content
        if not content:
            # Some providers return an empty message when a safety filter or
            # length limit triggers. That is a failure, not a refusal.
            raise LLMProviderError("LLM provider returned an empty message", retryable=True, code="empty_response")
        return content

