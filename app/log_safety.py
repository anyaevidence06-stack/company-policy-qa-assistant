"""Keep credentials out of server logs.

``RedactingFilter`` is attached to the service logger. It rewrites each log
record before any handler formats it: the message and, for logger.exception,
the full traceback text are passed through ``redact``. That covers secrets
that arrive inside exception messages from third-party code, which we do not
control.

Redaction is defence in depth. The main rule is still: never put secrets or
raw provider responses into log messages in the first place.
"""

from __future__ import annotations

import logging
import re
import traceback

REDACTED = "[REDACTED]"

# Common credential shapes. Kept broad on purpose: a false positive in a log is
# harmless; a leaked key is not.
PATTERNS = [
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)\b(authorization|x-api-key|api[-_]?key|access[-_]?token|token|secret|password)\b\s*[:=]\s*[\"']?[^\s\"',}]+"),
    re.compile(r"(?i)\bkey\s*[:=]\s*[\"']?[^\s\"'&,}]+"),  # e.g. ?key=... in Gemini URLs
    re.compile(r"\bsk-[A-Za-z0-9_-]{6,}"),  # OpenAI / Anthropic style
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),  # Google API keys
    re.compile(r"\bgsk_[A-Za-z0-9]{10,}"),  # Groq
    re.compile(r"\bey[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}"),  # JWTs
]


def redact(text: str, secrets: tuple[str, ...] = ()) -> str:
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, REDACTED)
    for pattern in PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


class RedactingFilter(logging.Filter):
    def __init__(self, secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.secrets = tuple(s for s in secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage(), self.secrets)
        record.args = ()
        if record.exc_info:
            # Pre-format the traceback; formatters use exc_text when it is set.
            record.exc_text = redact("".join(traceback.format_exception(*record.exc_info)).rstrip(), self.secrets)
        return True


def install(logger: logging.Logger, secrets: tuple[str, ...] = ()) -> None:
    """Attach exactly one RedactingFilter to ``logger`` (replacing any older one)."""
    for f in list(logger.filters):
        if isinstance(f, RedactingFilter):
            logger.removeFilter(f)
    logger.addFilter(RedactingFilter(secrets))
    # Library loggers can print request details at DEBUG; keep them quieter.
    for name in ("openai", "httpx", "httpx2", "httpcore"):
        logging.getLogger(name).setLevel(max(logging.WARNING, logging.getLogger(name).level))


def exception_summary(exc: BaseException, max_frames: int = 8) -> str:
    """Describe an exception for the log WITHOUT any exception message text.

    Gives the exception type chain (including causes) and the innermost code
    locations as file:line in function. Messages are omitted because they can
    carry anything: provider response bodies, URLs, account ids, user input.
    Types and locations are enough to find the failing line in the code.
    """
    chain, seen = [], set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    frames = traceback.extract_tb(exc.__traceback__)[-max_frames:]
    where = " > ".join(f"{_short_path(f.filename)}:{f.lineno} in {f.name}" for f in frames)
    return f"{' <- '.join(chain)}" + (f" at {where}" if where else "")


def _short_path(path: str) -> str:
    marker = "/app/"
    return "app/" + path.split(marker, 1)[1] if marker in path else path.rsplit("/", 1)[-1]
