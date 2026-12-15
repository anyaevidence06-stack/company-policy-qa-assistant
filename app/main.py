"""FastAPI service: GET /health and POST /ask, exactly as in API_CONTRACT.md.

Request flow for POST /ask:

    parse + validate body          -> 400/422 {"error": ...} on bad input
    answer_question (Stage 2 + 3)  -> AnswerResult
    build_final_answer (Stage 4)   -> FinalAnswer (answer / partial / refusal)
    FinalAnswer.to_response        -> the four contract fields, HTTP 200

Any AnswerGenerationError (configuration, provider, model output, citation
integrity) and any unexpected exception becomes HTTP 500 {"error": ...}. No
path turns a failure into a refusal.

Start-up (lifespan) loads and verifies the corpus and builds the retriever once.
It makes no LLM call and, with the default BM25 retriever, no network request.
Missing LLM settings do not stop start-up, so /health works without a key.

Run with ``python -m app`` (uses PORT) or ``uvicorn app.main:app --port 8000``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import log_safety
from app.answer import LLMOutputError, answer_question
from app.config import ANSWER_BUDGET_SECONDS, Settings, load_dotenv_file
from app.corpus import load_corpus
from app.llm import AnswerGenerationError, LLMClient, LLMConfigError, LLMProviderError, OpenAICompatibleClient, RetryPolicy
from app.retrieval import build_retriever
from app.validation.citations import CitationError, build_final_answer

logger = logging.getLogger("policy_qa")

MAX_QUESTION_CHARS = 1000


class BadRequest(Exception):
    """Invalid client input. ``status`` is 400 for unparseable JSON, else 422."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


def error_response(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def parse_question(body: bytes) -> str:
    """Return the question exactly as received, or raise BadRequest."""
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise BadRequest("Request body must be valid JSON", status=400) from None
    if not isinstance(data, dict):
        raise BadRequest("Request body must be a JSON object")
    if "question" not in data:
        raise BadRequest("Field 'question' is required")
    question = data["question"]
    if not isinstance(question, str):
        raise BadRequest("Field 'question' must be a string")
    if not question.strip():
        raise BadRequest("Field 'question' must not be empty")
    if len(question) > MAX_QUESTION_CHARS:
        raise BadRequest(f"Field 'question' must be at most {MAX_QUESTION_CHARS} characters")
    return question


# Fixed public messages. Responses never include exception text, so nothing a
# provider puts in an error (keys, URLs, request IDs, account names, raw response
# bodies) can reach a client.
PROVIDER_MESSAGES = {
    "timeout": "LLM provider timed out",
    "budget_exhausted": "LLM provider timed out",
    "connection": "LLM provider unavailable",
    "server_error": "LLM provider unavailable",
    "empty_response": "LLM provider returned no answer",
    "rate_limit": "LLM provider rate limit exceeded",
    "auth": "LLM provider authentication failed",
    "not_found": "LLM model not available",
    "bad_request": "LLM provider rejected the request",
    "provider_error": "LLM provider error",
}


def failure_message(exc: Exception) -> str:
    """A short, stable, safe message for a 500 response, chosen by error type
    and code only. The exception's own text goes to the (redacted) log."""
    if isinstance(exc, LLMConfigError):
        return "LLM provider is not configured"
    if isinstance(exc, LLMProviderError):
        return PROVIDER_MESSAGES.get(getattr(exc, "code", ""), PROVIDER_MESSAGES["provider_error"])
    if isinstance(exc, LLMOutputError):
        return "The language model returned an unusable response"
    if isinstance(exc, CitationError):
        return "Citation verification failed"
    return "Internal server error"


_QUOTED = re.compile(r'\s*\("[^"]*"?\)')  # claim i ("model text") -> claim i


def problem_categories(problems) -> list[str]:
    """Reduce validation problems/notes to their category, dropping any text that
    came from the model (quoted claim text, or text after a colon)."""
    out = []
    for p in problems:
        if p.startswith("refusal_reason="):
            continue
        text = _QUOTED.sub("", str(p))
        text = text.rsplit(":", 1)[0] if ":" in text else text  # drop trailing values / claim text
        out.append(text.strip()[:100])
    return out


def describe_failure(exc: BaseException) -> str:
    """Diagnostic line for the log: type, code and the underlying library error
    type (e.g. AuthenticationError), without the library's message text."""
    parts = [type(exc).__name__]
    if getattr(exc, "code", None):
        parts.append(f"code={exc.code}")
    if isinstance(getattr(exc, "attempts", None), int):
        parts.append(f"attempts={exc.attempts}")
    cause = exc.__cause__
    if cause is not None:
        status = getattr(cause, "status_code", None)
        parts.append(f"cause={type(cause).__name__}" + (f" status={status}" if status else ""))
    return " ".join(parts)


def create_app(settings: Settings | None = None, llm_client: LLMClient | None = None) -> FastAPI:
    """Build the application.

    ``settings`` defaults to the environment (read at start-up, not import).
    ``llm_client`` lets tests inject a fake model; normally it is built from
    the LLM settings.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = settings
        if cfg is None:
            load_dotenv_file()
            cfg = Settings.from_env()
        logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        log_safety.install(logger, secrets=(cfg.llm.api_key,) if cfg.llm else ())

        corpus = load_corpus(cfg.policies_dir)  # verified; a bad corpus stops start-up
        retriever, warning = build_retriever(corpus, cfg.retriever, cache_dir=cfg.embedding_cache_dir)
        if warning:
            logger.warning(warning)  # built from the exception type only (app.retrieval)

        client = llm_client
        if client is None and cfg.llm is not None:
            client = OpenAICompatibleClient(cfg.llm)  # constructs only; no network call
        if client is None:
            logger.warning("LLM not configured (%s). /health works; /ask will return 500.", cfg.llm_error)

        app.state.settings = cfg
        app.state.corpus = corpus
        app.state.retriever = retriever
        app.state.llm_client = client
        logger.info(
            "Ready: %d documents, %d evidence units, retriever=%s, model=%s",
            len(corpus.documents),
            len(corpus.units_by_id),
            retriever.name,
            cfg.llm.model if cfg.llm else "(none)",
        )
        yield

    app = FastAPI(title="Company Policy Q&A Assistant", lifespan=lifespan)

    # Backstops so that no error ever uses FastAPI's default {"detail": ...} shape.
    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException):
        return error_response(exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return error_response(422, "Invalid request")

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception):
        logger.error("Unhandled error: %s", log_safety.exception_summary(exc))
        return error_response(500, "Internal server error")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/ask")
    async def ask(request: Request):
        started = time.monotonic()
        try:
            question = parse_question(await request.body())
        except BadRequest as exc:
            return error_response(exc.status, str(exc))

        state = request.app.state
        if state.llm_client is None:
            logger.error("POST /ask refused: %s", state.settings.llm_error)
            return error_response(500, "LLM provider is not configured")

        per_call = state.settings.llm.timeout_seconds if state.settings.llm else 25.0
        retry_policy = RetryPolicy(max_attempts=state.settings.llm.max_attempts) if state.settings.llm else RetryPolicy()

        def run():
            result = answer_question(
                question,
                state.corpus,
                state.retriever,
                state.llm_client,
                max_docs=state.settings.max_docs,
                budget_seconds=ANSWER_BUDGET_SECONDS,
                per_call_timeout=per_call,
                retry_policy=retry_policy,
            )
            return result, build_final_answer(result, state.corpus)

        try:
            result, final = await run_in_threadpool(run)
        except AnswerGenerationError as exc:
            if isinstance(exc, LLMProviderError):
                # Provider error text can contain account names, URLs, request
                # IDs or echoed keys: log only the structured description.
                logger.error("POST /ask failed after %.1fs [%s]", time.monotonic() - started, describe_failure(exc))
            elif isinstance(exc, LLMOutputError):
                # Problems can quote the model's reply; log them without that text.
                logger.error("POST /ask failed [%s]: %s", describe_failure(exc), "; ".join(problem_categories(exc.problems)))
            else:
                # Config and citation messages are fixed text written by this service.
                logger.error("POST /ask failed [%s]: %s", describe_failure(exc), exc)
            return error_response(500, failure_message(exc))
        except Exception as exc:  # noqa: BLE001 - anything unexpected is still a 500, never a refusal
            logger.error("POST /ask failed unexpectedly: %s", log_safety.exception_summary(exc))
            return error_response(500, "Internal server error")

        kind = "answer" if final.answered and final.complete else "partial" if final.answered else "refusal"
        logger.info(
            "POST /ask %s in %.1fs: citations=%d attempts=%d docs=%s refusal_reason=%s dropped=%s",
            kind,
            time.monotonic() - started,
            len(final.citations),
            result.attempts,
            ",".join(d[:2] for d in result.context_doc_ids),
            result.refusal_reason,
            problem_categories(final.notes),  # categories only, never the model's claim text
        )
        return JSONResponse(status_code=200, content=final.to_response(question))

    return app


app = create_app()
