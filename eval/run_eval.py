"""Run the 15 test questions against the RUNNING service and write results.csv.

This script talks to the service only over HTTP (POST /ask), so every row is a
genuine API response from whatever model the service is configured with. It
never imports the answer pipeline and never mocks anything.

Usage (service already running, real provider configured in .env):

    python -m eval.run_eval --label "gemini <model id>"
    python -m eval.run_eval --url http://localhost:8000 --out results.csv --label "..."

Outputs:
    results.csv          the contract file: id, question, answered, answer,
                         citations, outcome, notes
    eval/review.md       side-by-side sheet for the human review
    eval/run_log.json    raw responses, HTTP status, latency, checks, label, time

How ``outcome`` is decided. These are AUTOMATIC SUGGESTIONS from conservative
checks, never pre-filled:
  * request failed or broke the contract              -> incorrect
  * should refuse:  refused -> correct_refusal;  answered -> missed_refusal
  * should answer:  refused -> wrong_refusal
                    invalid citation                  -> incorrect
                    no required section and no key fact -> incorrect
                    some required section or key fact missing -> partially_correct
                    everything found                  -> correct
"correct" only means the checks found the expected sections and key facts. The
checks cannot tell whether the answer's reasoning is right, so every row must be
read in eval/review.md and the outcome edited where your judgement differs.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.corpus import load_corpus
from app.validation.citations import REFUSAL_TEXT, Citation, citation_problems

ROOT = Path(__file__).resolve().parent.parent
RESULT_COLUMNS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]
OUTCOMES = {"correct", "partially_correct", "incorrect", "correct_refusal", "wrong_refusal", "missed_refusal"}
CONTRACT_KEYS = ["question", "answered", "answer", "citations"]
CITATION_KEYS = ["doc_id", "section", "quote"]
TIME_LIMIT_SECONDS = 60.0
PROVISIONAL = "provisional: automatic checks only, not yet human-reviewed"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class Case:
    id: str
    question: str
    answerable: bool
    required_sections: list[str]
    reference_answer: str
    key_facts: list[dict]


def load_cases(questions_path: Path, expected_path: Path, reference_path: Path) -> list[Case]:
    with open(questions_path, encoding="utf-8", newline="") as f:
        questions = [(r["id"].strip(), r["question"]) for r in csv.DictReader(f)]
    with open(expected_path, encoding="utf-8", newline="") as f:
        expected = {r["id"]: r for r in csv.DictReader(f)}
    reference = json.loads(reference_path.read_text("utf-8"))
    cases = []
    for qid, question in questions:
        exp, ref = expected[qid], reference[qid]
        cases.append(
            Case(
                id=qid,
                question=question,
                answerable=exp["answerable"].strip().lower() == "true",
                required_sections=[s for s in exp["required_sections"].split(";") if s],
                reference_answer=ref["reference_answer"],
                key_facts=ref["key_facts"],
            )
        )
    return cases


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


@dataclass
class HttpResult:
    status: int | None  # None if no HTTP response at all
    body: dict | None
    text: str
    seconds: float
    error: str | None = None  # transport problem (connection refused, timeout...)
    content_type: str = ""


def _opener():
    # The evaluation targets your own service: bypass any HTTP(S)_PROXY setting.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_question(url: str, question: str, timeout: float) -> HttpResult:
    data = json.dumps({"question": question}).encode("utf-8")
    request = urllib.request.Request(f"{url}/ask", data=data, headers={"Content-Type": "application/json"}, method="POST")
    started = time.monotonic()
    try:
        with _opener().open(request, timeout=timeout) as response:
            status, text = response.status, response.read().decode("utf-8")
            content_type = response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:  # 4xx/5xx still carry a body
        status, text = exc.code, exc.read().decode("utf-8", "replace")
        content_type = exc.headers.get("Content-Type", "") if exc.headers else ""
    except Exception as exc:  # noqa: BLE001 - connection refused, timeout, ...
        return HttpResult(None, None, "", time.monotonic() - started, error=f"{type(exc).__name__}: {exc}")
    seconds = time.monotonic() - started
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        body = None
    return HttpResult(status, body if isinstance(body, dict) else None, text, seconds, content_type=content_type)


def check_health(url: str) -> None:
    try:
        with _opener().open(f"{url}/health", timeout=10) as response:
            body = json.loads(response.read())
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Service not reachable at {url}/health ({exc}). Start it first: python -m app") from None
    if body != {"status": "ok"}:
        raise SystemExit(f"Unexpected /health response: {body}")


# ---------------------------------------------------------------------------
# Scoring (pure functions, unit-tested separately)
# ---------------------------------------------------------------------------


def normalise(text: str) -> str:
    text = text.lower().replace("**", "")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return " ".join(text.split())


def contract_problems(question: str, result: HttpResult) -> list[str]:
    """Every way a response can break API_CONTRACT.md (or this service's own
    refusal wording). Any problem makes the row ``incorrect``."""
    if result.error:
        return [f"request failed: {result.error}"]
    if result.status != 200:
        detail = result.body.get("error") if result.body else result.text[:120]
        return [f"HTTP {result.status}: {detail}"]
    problems = []
    if result.seconds > TIME_LIMIT_SECONDS:
        problems.append(f"took {result.seconds:.1f}s (limit {TIME_LIMIT_SECONDS:.0f}s)")
    if result.content_type and not result.content_type.startswith("application/json"):
        problems.append(f"Content-Type is {result.content_type!r}")
    body = result.body
    if body is None:
        return problems + ["response is not a JSON object"]
    if set(body) != set(CONTRACT_KEYS):  # field set matters; JSON key order does not
        problems.append(f"response fields are {sorted(body)}, expected {sorted(CONTRACT_KEYS)}")
    if body.get("question") != question:
        problems.append("question was not echoed exactly")
    answered = body.get("answered")
    if not isinstance(answered, bool):
        problems.append("'answered' is not a boolean")
    answer = body.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        problems.append("'answer' is missing or empty")
    elif answered is False and answer != REFUSAL_TEXT:
        problems.append(f"refusal wording is {answer[:60]!r}, expected {REFUSAL_TEXT!r}")
    citations = body.get("citations")
    if not isinstance(citations, list):
        problems.append("'citations' is not a list")
        return problems
    if answered is True and not citations:
        problems.append("answered with no citations")
    if answered is False and citations:
        problems.append("refusal with citations")
    for c in citations:
        if not isinstance(c, dict) or set(c) != set(CITATION_KEYS):
            problems.append(f"malformed citation {str(c)[:80]}")
            continue
        if not all(isinstance(c[k], str) and c[k].strip() for k in CITATION_KEYS):
            problems.append(f"citation with an empty or non-string field: {str(c)[:80]}")
            continue
        if c["doc_id"].endswith(".md"):
            problems.append(f"doc_id {c['doc_id']!r} includes .md")
        if not c["section"].isdigit():
            problems.append(f"section {c['section']!r} is not a top-level section number")
    return problems


@dataclass
class Scored:
    outcome: str
    notes: str
    checks: dict = field(default_factory=dict)


def score(case: Case, result: HttpResult, corpus) -> Scored:
    problems = contract_problems(case.question, result)
    if problems:
        return Scored("incorrect", "; ".join(problems), {"contract_problems": problems})

    body = result.body
    cited = [f"{c['doc_id']}#{c['section']}" for c in body["citations"]]
    checks: dict = {"cited_sections": cited}

    if not case.answerable:
        if body["answered"]:
            return Scored(
                "missed_refusal",
                f"Answered although the documents do not cover this; cited {', '.join(dict.fromkeys(cited))}",
                checks,
            )
        return Scored("correct_refusal", "", checks)

    if not body["answered"]:
        return Scored("wrong_refusal", f"Refused, but the answer is in {', '.join(case.required_sections)}", checks)

    bad = []
    for c in body["citations"]:
        for p in citation_problems(Citation(c["doc_id"], c["section"], c["quote"]), corpus):
            bad.append(f"{c['doc_id']}#{c['section']}: {p}")
    checks["citation_problems"] = bad
    if bad:
        return Scored("incorrect", "Invalid citation: " + "; ".join(bad), checks)

    missing_sections = [s for s in case.required_sections if s not in cited]
    answer = normalise(body["answer"])
    missing_facts = [f["label"] for f in case.key_facts if not re.search(f["pattern"], answer)]
    checks.update(missing_sections=missing_sections, missing_facts=missing_facts)

    if len(missing_sections) == len(case.required_sections) and len(missing_facts) == len(case.key_facts):
        return Scored("incorrect", f"Cited none of {', '.join(case.required_sections)} and stated none of the key facts", checks)
    notes = []
    if missing_sections:
        notes.append(f"did not cite {', '.join(missing_sections)}")
    if missing_facts:
        notes.append(f"answer does not state: {', '.join(missing_facts)}")
    if notes:
        text = "; ".join(notes)
        return Scored("partially_correct", text[0].upper() + text[1:], checks)
    return Scored("correct", "", checks)


def citations_column(body: dict | None) -> str:
    if not body or not isinstance(body.get("citations"), list):
        return ""
    keys = [f"{c.get('doc_id')}#{c.get('section')}" for c in body["citations"] if isinstance(c, dict)]
    return ";".join(dict.fromkeys(keys))


def results_row(case: Case, result: HttpResult, scored: Scored) -> dict:
    body = result.body if result.status == 200 and result.body else None
    answered = body.get("answered") if body else None
    return {
        "id": case.id,
        "question": case.question,
        "answered": "true" if answered is True else "false" if answered is False else "",
        "answer": body.get("answer", "") if body else "",
        "citations": citations_column(body),
        "outcome": scored.outcome,
        "notes": scored.notes,
    }


def summary(rows: list[dict]) -> dict[str, int]:
    counts = {o: 0 for o in sorted(OUTCOMES)}
    for r in rows:
        counts[r["outcome"]] += 1
    return counts


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_results(path: Path, rows: list[dict]) -> None:
    for row in rows:  # guard the deliverable's format
        assert list(row) == RESULT_COLUMNS, f"bad columns {list(row)}"
        assert row["outcome"] in OUTCOMES, f"bad outcome {row['outcome']!r}"
        assert row["answered"] in {"true", "false", ""}
        assert row["outcome"] in {"correct", "correct_refusal"} or row["notes"].strip(), f"row {row['id']} needs a note"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)


def write_review(path: Path, label: str, when: str, cases, results, scored_list) -> None:
    lines = [
        "# Evaluation review sheet",
        "",
        f"Model/provider: **{label}**  ·  Run: {when}",
        "",
        "Outcomes below are automatic suggestions. Read each answer against the reference and the",
        "quotes, then edit `outcome` and `notes` in results.csv wherever your judgement differs.",
        "The checks confirm sections and key facts are present; they cannot confirm the reasoning.",
        "",
    ]
    for case, result, s in zip(cases, results, scored_list):
        body = result.body or {}
        lines += [
            f"## Q{case.id}: {case.question}",
            "",
            f"- Suggested outcome: **{s.outcome}**" + (f" ({s.notes})" if s.notes else ""),
            f"- HTTP {result.status if result.status else 'n/a'} in {result.seconds:.1f}s",
            f"- Expected: {'answer from ' + ', '.join(case.required_sections) if case.answerable else 'refusal'}",
            f"- Reference: {case.reference_answer}",
            "",
            "**API answer:** " + (str(body.get("answer")) if body.get("answer") else f"(none: {result.error or result.text[:200]})"),
            "",
        ]
        for c in body.get("citations", []) if isinstance(body.get("citations"), list) else []:
            lines.append(f"- `{c.get('doc_id')}#{c.get('section')}`: {c.get('quote')}")
        lines += ["", "Reviewer decision: ______  Notes: ______", "", "---", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--label", required=True, help="Provider and model the service is using, recorded in the outputs")
    parser.add_argument("--out", type=Path, default=ROOT / "results.csv")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval/test_questions.csv")
    parser.add_argument("--expected", type=Path, default=ROOT / "eval/expected_sections.csv")
    parser.add_argument("--reference", type=Path, default=ROOT / "eval/reference_answers.json")
    parser.add_argument("--review", type=Path, default=ROOT / "eval/review.md")
    parser.add_argument("--log", type=Path, default=ROOT / "eval/run_log.json")
    parser.add_argument("--timeout", type=float, default=65.0, help="Seconds to wait per request")
    parser.add_argument("--pause", type=float, default=5.0, help="Seconds between questions (free-tier rate limits)")
    args = parser.parse_args(argv)

    label = args.label.strip()
    if not label:
        raise SystemExit("--label must name the provider and exact model the service is using")
    url = args.url.rstrip("/")
    check_health(url)
    cases = load_cases(args.questions, args.expected, args.reference)
    corpus = load_corpus(ROOT / "policies")
    when = datetime.now(timezone.utc).isoformat(timespec="seconds")

    results, scored_list, rows, log = [], [], [], []
    for i, case in enumerate(cases):
        if i and args.pause:
            time.sleep(args.pause)
        result = post_question(url, case.question, args.timeout)
        try:
            s = score(case, result, corpus)
        except Exception as exc:  # noqa: BLE001 - one odd response must not end the run or count as success
            s = Scored("incorrect", f"Scorer could not evaluate the response ({type(exc).__name__}); review manually")
        results.append(result)
        scored_list.append(s)
        rows.append(results_row(case, result, s))
        log.append(
            {
                "id": case.id,
                "http_status": result.status,
                "seconds": round(result.seconds, 2),
                "transport_error": result.error,
                "response": result.body if result.body is not None else result.text,
                "suggested_outcome": s.outcome,
                "checks": s.checks,
            }
        )
        print(f"Q{case.id:>2}  {str(result.status or 'ERR'):>3}  {result.seconds:5.1f}s  {s.outcome:<17} {s.notes[:70]}")

    write_results(args.out, rows)
    write_review(args.review, label, when, cases, results, scored_list)
    args.log.write_text(
        json.dumps({"label": label, "url": url, "run_at": when, "outcome_status": PROVISIONAL, "questions": log}, indent=2, ensure_ascii=False),
        "utf-8",
    )

    counts = summary(rows)
    failures = len(rows) - counts["correct"] - counts["correct_refusal"]
    print(f"\nModel: {label}  ({PROVISIONAL})")
    print("Suggested outcomes:", ", ".join(f"{k}={v}" for k, v in counts.items() if v))
    print(f"Correct answers: {counts['correct']}  Correct refusals: {counts['correct_refusal']}  Failures: {failures}")
    print(f"\nWrote {args.out}, {args.review}, {args.log}")
    print("NEXT: read eval/review.md and edit outcome/notes in results.csv where your judgement differs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
