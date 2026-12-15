"""Tests for the evaluation SCORER only (eval/run_eval.py).

These feed synthetic HTTP results into the scoring functions to check that
outcomes and notes are assigned correctly. They say nothing about how well the
real system answers; that is measured only by running eval/run_eval.py
against the live service with a real provider.
"""

import csv
import io
import re
from pathlib import Path

import pytest

from app.corpus import load_corpus
from eval.run_eval import (
    OUTCOMES,
    RESULT_COLUMNS,
    HttpResult,
    contract_problems,
    load_cases,
    normalise,
    results_row,
    score,
    write_results,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(ROOT / "policies")


@pytest.fixture(scope="module")
def cases():
    return {
        c.id: c
        for c in load_cases(ROOT / "eval/test_questions.csv", ROOT / "eval/expected_sections.csv", ROOT / "eval/reference_answers.json")
    }


def ok(question, answered, answer, citations):
    body = {"question": question, "answered": answered, "answer": answer, "citations": citations}
    return HttpResult(200, body, "", 1.0)


def cite(corpus, unit_id):
    u = corpus.unit(unit_id)
    return {"doc_id": u.doc_id, "section": u.section, "quote": u.text}


REFUSAL = "The policy documents do not contain information about this."


# --- the evaluation inputs themselves ---------------------------------------


def test_fifteen_cases_with_twelve_answerable(cases):
    assert sorted(cases, key=int) == [str(i) for i in range(1, 16)]
    assert sum(c.answerable for c in cases.values()) == 12


def test_each_reference_answer_passes_its_own_key_facts(cases):
    """If a hand-written reference fails its own checks, the checks are wrong."""
    for case in cases.values():
        text = normalise(case.reference_answer)
        for fact in case.key_facts:
            assert re.search(fact["pattern"], text), (case.id, fact["label"])


def test_required_sections_exist_in_corpus(cases, corpus):
    keys = {f"{s.doc_id}#{s.number}" for s in corpus.sections}
    for case in cases.values():
        assert set(case.required_sections) <= keys


# --- outcomes ---------------------------------------------------------------


def test_correct_answer(cases, corpus):
    c = cases["11"]
    r = ok(c.question, True, "Yes, NGN 70,000 is within the NGN 80,000 limit. Items above NGN 50,000 need line manager and Finance approval.",
           [cite(corpus, "04.4.1"), cite(corpus, "05.3.2")])
    s = score(c, r, corpus)
    assert (s.outcome, s.notes) == ("correct", "")


def test_missing_second_document_is_partially_correct_with_notes(cases, corpus):
    c = cases["11"]
    r = ok(c.question, True, "Yes, NGN 70,000 is within the NGN 80,000 limit. Your line manager approves it.", [cite(corpus, "04.4.1")])
    s = score(c, r, corpus)
    assert s.outcome == "partially_correct"
    assert s.notes == "Did not cite 05_expense_reimbursement_policy#3; answer does not state: Finance approval"


def test_irrelevant_answer_is_incorrect(cases, corpus):
    c = cases["5"]
    s = score(c, ok(c.question, True, "Economy class is used for short flights.", [cite(corpus, "04.3.1")]), corpus)
    assert s.outcome == "incorrect" and s.notes


def test_wrong_refusal(cases, corpus):
    c = cases["9"]
    s = score(c, ok(c.question, False, REFUSAL, []), corpus)
    assert s.outcome == "wrong_refusal" and "08_parental_leave_policy#2" in s.notes


def test_correct_refusal(cases, corpus):
    c = cases["14"]
    assert score(c, ok(c.question, False, REFUSAL, []), corpus).outcome == "correct_refusal"


def test_missed_refusal(cases, corpus):
    c = cases["13"]
    s = score(c, ok(c.question, True, "The company contributes to your pension.", [cite(corpus, "03.3.1")]), corpus)
    assert s.outcome == "missed_refusal" and "03_remote_and_hybrid_work_policy#3" in s.notes


def test_invalid_citation_is_incorrect(cases, corpus):
    c = cases["1"]
    fake = {"doc_id": "01_annual_leave_policy", "section": "3", "quote": "Employees receive 40 working days."}
    s = score(c, ok(c.question, True, "You get 20 working days.", [fake]), corpus)
    assert s.outcome == "incorrect" and "Invalid citation" in s.notes


@pytest.mark.parametrize(
    "result, expected_note",
    [
        (HttpResult(500, {"error": "LLM provider timed out"}, "", 50.0), "HTTP 500: LLM provider timed out"),
        (HttpResult(None, None, "", 0.1, error="ConnectionRefusedError: refused"), "request failed"),
        (HttpResult(200, None, "not json", 1.0), "not a JSON object"),
    ],
)
def test_failed_requests_are_incorrect_never_refusals(cases, corpus, result, expected_note):
    for qid in ("1", "14"):  # answerable and unanswerable alike
        s = score(cases[qid], result, corpus)
        assert s.outcome == "incorrect" and expected_note in s.notes


def test_contract_violations_are_detected(cases):
    q = cases["1"].question
    assert "not echoed" in contract_problems(q, ok(q.strip() + " ", True, "x", []))[0]
    extra = HttpResult(200, {"question": q, "answered": True, "answer": "x", "citations": [], "notes": []}, "", 1)
    assert any("fields" in p for p in contract_problems(q, extra))
    assert any("no citations" in p for p in contract_problems(q, ok(q, True, "x", [])))
    assert any("refusal with citations" in p for p in contract_problems(q, ok(q, False, REFUSAL, [{"doc_id": "a", "section": "1", "quote": "q"}])))


def test_every_non_correct_outcome_has_notes(cases, corpus):
    samples = [
        score(cases["9"], ok(cases["9"].question, False, REFUSAL, []), corpus),
        score(cases["13"], ok(cases["13"].question, True, "x", [cite(corpus, "03.3.1")]), corpus),
        score(cases["1"], HttpResult(500, {"error": "e"}, "", 1), corpus),
        score(cases["11"], ok(cases["11"].question, True, "NGN 80,000 limit.", [cite(corpus, "04.4.1")]), corpus),
    ]
    for s in samples:
        assert s.outcome in OUTCOMES
        assert s.outcome in {"correct", "correct_refusal"} or s.notes


# --- results.csv format -----------------------------------------------------


def test_results_csv_columns_and_formats(cases, corpus, tmp_path):
    c = cases["11"]
    r = ok(c.question, True, 'Yes, "quoted", and a comma.', [cite(corpus, "04.4.1"), cite(corpus, "05.3.2"), cite(corpus, "04.4.2")])
    row = results_row(c, r, score(c, r, corpus))
    assert list(row) == RESULT_COLUMNS
    assert row["answered"] == "true"
    assert row["citations"] == "04_business_travel_policy#4;05_expense_reimbursement_policy#3"  # deduplicated by doc#section

    failed = results_row(c, HttpResult(500, {"error": "x"}, "", 1), score(c, HttpResult(500, {"error": "x"}, "", 1), corpus))
    assert failed["answered"] == "" and failed["outcome"] == "incorrect"

    path = tmp_path / "results.csv"
    write_results(path, [row, failed])
    parsed = list(csv.DictReader(io.StringIO(path.read_text("utf-8"))))
    assert list(parsed[0]) == RESULT_COLUMNS
    assert parsed[0]["answer"] == 'Yes, "quoted", and a comma.'  # CSV quoting round-trips


# --- strict contract checks added in the final review ----------------------


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda b: b.update(answered=False, answer="Not covered.", citations=[]), "refusal wording"),
        (lambda b: b["citations"][0].update(section="4."), "not a top-level section number"),
        (lambda b: b["citations"][0].update(doc_id="04_business_travel_policy.md"), "includes .md"),
        (lambda b: b["citations"][0].update(quote=""), "empty or non-string field"),
        (lambda b: b["citations"][0].update(section=4), "empty or non-string field"),
        (lambda b: b["citations"][0].pop("quote"), "malformed citation"),
        (lambda b: b.update(extra="x"), "response fields"),
    ],
)
def test_strict_contract_violations(cases, corpus, mutate, expected):
    c = cases["11"]
    body = {"question": c.question, "answered": True, "answer": "x", "citations": [cite(corpus, "04.4.1")]}
    mutate(body)
    problems = contract_problems(c.question, HttpResult(200, body, "", 1.0, content_type="application/json"))
    assert any(expected in p for p in problems), problems
    assert score(c, HttpResult(200, body, "", 1.0), corpus).outcome == "incorrect"


def test_key_order_does_not_matter_but_time_and_content_type_do(cases, corpus):
    c = cases["14"]
    reordered = {"citations": [], "answer": REFUSAL, "answered": False, "question": c.question}
    assert contract_problems(c.question, HttpResult(200, reordered, "", 1.0, content_type="application/json")) == []
    assert "limit 60s" in contract_problems(c.question, HttpResult(200, reordered, "", 61.0))[0]
    assert "Content-Type" in contract_problems(c.question, HttpResult(200, reordered, "", 1.0, content_type="text/html"))[0]


def test_write_results_refuses_bad_rows(tmp_path):
    good = {"id": "1", "question": "q", "answered": "true", "answer": "a", "citations": "x#1", "outcome": "correct", "notes": ""}
    write_results(tmp_path / "ok.csv", [good])
    for bad in (dict(good, outcome="needs_review"), dict(good, outcome="incorrect", notes=""), dict(good, answered="True")):
        with pytest.raises(AssertionError):
            write_results(tmp_path / "bad.csv", [bad])


def test_main_records_label_marks_provisional_and_survives_scorer_crash(tmp_path, monkeypatch):
    import json as _json

    import eval.run_eval as run_eval

    monkeypatch.setattr(run_eval, "check_health", lambda url: None)
    monkeypatch.setattr(run_eval, "post_question", lambda url, q, t: HttpResult(500, {"error": "LLM provider timed out"}, "", 1.0))
    real_score = run_eval.score
    monkeypatch.setattr(run_eval, "score", lambda case, r, corpus: (_ for _ in ()).throw(KeyError("x")) if case.id == "3" else real_score(case, r, corpus))
    out, review, log = tmp_path / "results.csv", tmp_path / "review.md", tmp_path / "log.json"
    run_eval.main(["--label", "provider-x / model-y-001", "--pause", "0", "--out", str(out), "--review", str(review), "--log", str(log)])

    rows = list(csv.DictReader(io.StringIO(out.read_text("utf-8"))))
    assert len(rows) == 15 and list(rows[0]) == RESULT_COLUMNS
    assert all(r["outcome"] == "incorrect" and r["notes"] and r["answered"] == "" for r in rows)  # no silent success
    assert "Scorer could not evaluate" in rows[2]["notes"]
    data = _json.loads(log.read_text("utf-8"))
    assert data["label"] == "provider-x / model-y-001" and data["outcome_status"].startswith("provisional")
    assert "provider-x / model-y-001" in review.read_text("utf-8")


def test_main_rejects_an_empty_label(monkeypatch):
    import eval.run_eval as run_eval

    monkeypatch.setattr(run_eval, "check_health", lambda url: None)
    with pytest.raises(SystemExit, match="--label"):
        run_eval.main(["--label", "   "])
