"""Service settings, read once from environment variables.

A ``.env`` file in the project root is loaded if present (values already set
in the real environment win). Only the LLM settings are secret, and they are
optional at start-up: the service starts and ``GET /health`` works without
them; ``POST /ask`` then returns a 500 configuration error.

    PORT                  default 8000
    POLICIES_DIR          default <project>/policies
    RETRIEVER             "bm25" (default) or "hybrid" (needs fastembed + model download)
    MAX_DOCS              documents shown to the model per question, default 4
    EMBEDDING_CACHE_DIR   where the hybrid model is cached, default <project>/.cache/fastembed
    LOG_LEVEL             default INFO
    LLM_API_KEY, LLM_MODEL, LLM_BASE_URL, LLM_TIMEOUT_SECONDS, LLM_JSON_MODE,
    LLM_MAX_ATTEMPTS
                          see app/llm.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from app.llm import LLMConfig, LLMConfigError

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Total time allowed for answer generation per request. The contract allows 60 s;
# the rest is headroom for retrieval, validation and HTTP.
ANSWER_BUDGET_SECONDS = 50.0


def load_dotenv_file() -> None:
    """Load <project>/.env without overriding variables that are already set."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # optional convenience; real env vars still work
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    port: int = 8000
    policies_dir: Path = PROJECT_ROOT / "policies"
    retriever: str = "bm25"
    max_docs: int = 4
    embedding_cache_dir: str = str(PROJECT_ROOT / ".cache" / "fastembed")
    log_level: str = "INFO"
    # Either a valid LLM configuration or the reason there is none.
    llm: LLMConfig | None = None
    llm_error: str | None = None

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        env = dict(os.environ) if env is None else env

        def integer(name: str, default: int, low: int, high: int) -> int:
            raw = env.get(name, "").strip()
            if not raw:
                return default
            try:
                value = int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
            return value

        retriever = env.get("RETRIEVER", "bm25").strip().lower() or "bm25"
        if retriever not in {"bm25", "hybrid"}:
            raise ValueError(f"RETRIEVER must be 'bm25' or 'hybrid', got {retriever!r}")

        llm, llm_error = None, None
        try:
            llm = LLMConfig.from_env(env)
        except LLMConfigError as exc:
            llm_error = str(exc)

        policies = env.get("POLICIES_DIR", "").strip()
        return cls(
            port=integer("PORT", 8000, 1, 65535),
            policies_dir=Path(policies) if policies else PROJECT_ROOT / "policies",
            retriever=retriever,
            max_docs=integer("MAX_DOCS", 4, 1, 10),
            embedding_cache_dir=env.get("EMBEDDING_CACHE_DIR", "").strip() or str(PROJECT_ROOT / ".cache" / "fastembed"),
            log_level=(env.get("LOG_LEVEL", "INFO").strip() or "INFO").upper(),
            llm=llm,
            llm_error=llm_error,
        )
