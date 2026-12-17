# Company Policy Q&A Assistant

[![Tests](https://github.com/anyaevidence06-stack/company-policy-qa-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/anyaevidence06-stack/company-policy-qa-assistant/actions/workflows/tests.yml)

A small FastAPI service that answers employee questions about company policies
using only the supplied policy documents, with a citation for every claim. When
the documents do not establish an answer it refuses instead of guessing.

**Demo video (about 4 minutes):** https://www.loom.com/share/6cf5e20a6948494b88e641c299755b28

## At a glance

| | |
|---|---|
| **Official evaluation** (15 questions, live) | 12 correct answers, 3 correct refusals, 0 failures |
| **Automated tests** | 287, run by GitHub Actions on every push, no API key needed |
| **Stress test** (10 harder questions of my own) | 5 correct, 3 correct refusals, 2 failures, documented [below](#stress-test-10-extra-questions) |
| **Policy corpus** | 10 documents, 48 sections, 107 verified evidence units |
| **Model** | Groq `openai/gpt-oss-120b`; any OpenAI-compatible provider works |

**Key design decision:** the model never writes a citation. It only points to
evidence IDs; the server builds every citation from those validated IDs and the
original policy text.

More detail: [results](#results) · [write-up](WRITEUP.md) (where it struggled,
improvements, limitations) · [`results.csv`](results.csv)

## How it works

```
POST /ask {"question": ...}
  -> BM25 retrieval over policy sections, expanded to whole documents (app/retrieval.py)
  -> every sentence labelled with an evidence ID such as [04.4.1]      (app/answer.py)
  -> one LLM call, JSON only: claims + the evidence IDs behind each    (app/llm.py)
  -> deterministic validation: IDs must exist and have been shown to
     the model, numbers must come from the cited evidence or the question
  -> citations built from the corpus, never from model text            (app/validation/citations.py)
  -> {"question", "answered", "answer", "citations"}                   (app/main.py)
```

* **Answers vs refusals vs failures are kept apart.** A refusal is a normal
  `200` answer with `answered: false`. Any technical failure (missing
  configuration, provider down, unusable model output) is an HTTP `500`
  `{"error": ...}` and is never presented as a refusal.
* **Provider-agnostic.** Any OpenAI-compatible endpoint works (Gemini, Groq,
  OpenAI, local Ollama). Switching provider is a `.env` change.
* **No secrets in responses or logs.** Error responses use fixed messages;
  logs record error categories and status codes only, and a redacting filter
  removes the configured key and key-shaped strings.

## Setup (Windows PowerShell)

Requires Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then fill in LLM_API_KEY and LLM_MODEL
```

## Run

```powershell
python -m app
```

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/ask -ContentType 'application/json' -Body '{"question": "How many days of annual leave do I get after probation?"}'
```

`GET /health` works without any LLM settings; `POST /ask` returns a `500`
configuration error until they are set.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | (required) | Provider key. Never commit it; `.env` is git-ignored. |
| `LLM_MODEL` | (required) | Model id, e.g. a Gemini Flash id from AI Studio. |
| `LLM_BASE_URL` | OpenAI | OpenAI-compatible endpoint (see `.env.example`). |
| `LLM_TIMEOUT_SECONDS` | `25` | Per provider call (1–55). |
| `LLM_MAX_ATTEMPTS` | `3` | Provider calls per model turn on transient failures (1–5). |
| `LLM_JSON_MODE` | `true` | Request JSON output (`response_format`). |
| `RETRIEVER` | `bm25` | `bm25`, or `hybrid` (needs `requirements-hybrid.txt`). |
| `MAX_DOCS` | `4` | Policy documents shown to the model per question. |
| `PORT` / `LOG_LEVEL` | `8000` / `INFO` | Service settings. |

## Reliability: transient provider failures

Free-tier LLM endpoints fail intermittently under load. Measured against Gemini
on 2026-12-15, two distinct failure modes occurred for the same prompt:

* **Provider HTTP 503** ("model is currently experiencing high demand"), returned in 2–3 s.
* **Client-side timeout:** the call stalls with no response, even with a 55 s
  timeout, while successful calls took about 17 s.

Recovery (`app/llm.py: complete_with_retry`), always inside a 50 s answer budget
so each request finishes within the 60 s contract:

* The OpenAI SDK's own retries are off (`max_retries=0`); the service decides,
  because only it knows the remaining time budget.
* 503 / 429 / connection errors: retry with jittered exponential backoff
  (about 1 s, then 2 s, capped at 4 s). A provider `Retry-After` of up to 10 s is
  honoured; a longer one ends the request with the real error.
* Timeouts: retried at once (the wait already happened) with the remaining budget.
* Auth, 404 and 400 errors are permanent: never retried.
* At most `LLM_MAX_ATTEMPTS` provider calls per model turn. Provider retries
  do not use up the single corrective retry used for invalid model output.
* When retries are exhausted, the client gets `500` with
  `"LLM provider unavailable"` or `"LLM provider timed out"`; the log line gives
  the code, HTTP status, attempt count and elapsed time.

If a provider is persistently overloaded, retries cannot fix that. Switch
`LLM_MODEL` or `LLM_BASE_URL` in `.env` instead.

## Tests

```powershell
python -m pytest -q
```

No test needs a key or network access; provider calls, clocks and backoff
sleeps are faked. `tests/test_retry.py` covers transient 503s, timeouts,
`Retry-After`, retry exhaustion, the time budget and permanent errors.

## Evaluation

```powershell
python -m eval.retrieval_eval
```

```powershell
python -m eval.run_eval --label "gemini <model id>"
```

`retrieval_eval` measures retrieval only, with no LLM. `run_eval` sends the 15
assessment questions to the running service and writes `results.csv` plus a
review sheet. Its suggested outcomes are checked by hand. See
`eval/PROVENANCE.md` for where each input came from.

## Setup on macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then fill in LLM_API_KEY and LLM_MODEL
python -m app           # serves on PORT (default 8000)
```

## Stress test (10 extra questions)

The official questions mostly use the policies' own wording. To find where the
system breaks, I wrote 10 harder questions of my own (`eval/stress/`): two
paraphrases, a value just over a limit, an exact boundary, a multi-part
question, a rule that depends on grade, a topic that looks unsupported but is
covered, a near-miss refusal, an ambiguous question and a prompt injection.
They were run against the live service (Groq `openai/gpt-oss-120b`, 17 December
2026) and reviewed by hand. They are kept separate from the official results.

After manual review: **5 correct answers, 3 correct refusals, 2 failures**.

- **S1, retrieval failure.** "What time off do I get as a new dad when my baby
  arrives?" was refused. The policy says "fathers" and "child", so BM25 never
  retrieved the parental leave policy. A retrieval check run before the
  evaluation predicted this; semantic or hybrid retrieval is the natural fix.
- **S3, conclusion beyond the evidence.** For a NGN 85,000 hotel it correctly
  said the NGN 80,000 limit is exceeded, but added that the cost "cannot be
  claimed", which the policy does not say. The citation was real; the
  conclusion went further than it. A claim-level support check would catch this.
- It refused the bereavement, ambiguous and prompt-injection questions, and
  correctly answered the gym question that looks unsupported but is covered.
- Two automatic outcomes were changed after review (S3 to `partially_correct`,
  S6 to `correct`), with reasons in `eval/stress/results.csv`;
  `eval/stress/review.md` and `run_log.json` keep the raw automatic outcomes.

## Results

Run on 2026-12-15 against the live `POST /ask` endpoint with Groq
`openai/gpt-oss-120b` (`python -m eval.run_eval --label "groq openai/gpt-oss-120b"`).
All 15 requests returned HTTP 200, each in 2.7 to 4.2 seconds, with no provider errors.

Every answer and refusal was checked by hand against the policy text. One
automatic outcome was changed after that review: the key-fact check marked Q11
`partially_correct` because the answer text does not repeat the NGN 80,000
figure. The cited quote states that limit and both conclusions (within the
limit; line manager and Finance approval) are correct, so it is recorded as
`correct` with a note. The automatic checks confirm facts and citations, not
reasoning, which is why every row was reviewed manually.

Per-question results are in `results.csv`, the review sheet in
`eval/review.md`, and the raw API responses in `eval/run_log.json`.

- Correct answers: 12
- Correct refusals: 3
- Failures: 0
