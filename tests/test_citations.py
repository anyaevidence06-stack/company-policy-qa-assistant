"""Stage 4 tests: citation construction and verification.

Deterministic: AnswerResults are built by hand or produced by the Stage 3
pipeline with a scripted LLM. No API key is needed.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from app.answer import AnswerResult, Claim, answer_question
from app.corpus import load_corpus, normalize_for_match
from app.llm import AnswerGenerationError
from app.retrieval import BM25Retriever
from app.validation.citations import (
    PARTIAL_GENERIC,
    REFUSAL_TEXT,
    Citation,
    CitationError,
    build_final_answer,
    citation_problems,
)

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ROOT / "policies"


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(POLICIES)


@pytest.fixture
def fresh_corpus():
    """A private copy for tests that tamper with the corpus."""
    return load_corpus(POLICIES)


def supplied(corpus, *doc_prefixes):
    return tuple(
        u.unit_id for d in corpus.documents if d.doc_id[:2] in doc_prefixes for s in d.sections for u in s.units
    )


def answer(corpus, claims, docs=("01", "04", "05", "07"), **kwargs):
    return AnswerResult(
        answerable=True,
        claims=tuple(Claim(t, tuple(ids)) for t, ids in claims),
        supplied_evidence_ids=supplied(corpus, *docs),
        **kwargs,
    )


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies = list(replies)

    def complete(self, system, user, timeout=None):
        return self.replies.pop(0)


# 1. ------------------------------------------------------------------------


def test_1_valid_single_document_citation(corpus):
    final = build_final_answer(
        answer(corpus, [("You get 20 working days of paid annual leave after probation", ["01.3.1"])]), corpus
    )
    assert final.answered and final.complete
    assert final.answer == "You get 20 working days of paid annual leave after probation."
    assert final.citations == (
        Citation(
            "01_annual_leave_policy",
            "3",
            "Full-time employees receive **20 working days** of paid annual leave per calendar year after completing probation.",
        ),
    )


# 2. ------------------------------------------------------------------------


def test_2_valid_multi_document_answer_end_to_end(corpus):
    """Q11 through Stage 3 (scripted model) and Stage 4: both policies cited."""
    q11 = (
        "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
        "Is that within the limit, and who needs to approve my claim?"
    )
    model_reply = json.dumps(
        {
            "answerable": True,
            "claims": [
                {"text": "Yes. The domestic hotel limit is NGN 80,000 per night, so NGN 70,000 is within it.", "evidence_ids": ["04.4.1"]},
                {"text": "Items above NGN 50,000 need approval from your line manager and Finance.", "evidence_ids": ["05.3.2"]},
            ],
            "uncovered_parts": [],
        }
    )
    result = answer_question(q11, corpus, BM25Retriever(corpus), ScriptedLLM(model_reply))
    final = build_final_answer(result, corpus)
    assert [(c.doc_id, c.section) for c in final.citations] == [
        ("04_business_travel_policy", "4"),
        ("05_expense_reimbursement_policy", "3"),
    ]
    assert final.complete
    assert final.to_response(q11)["citations"][1]["quote"] == "Items **above NGN 50,000**: line manager **and** Finance approval."


# 3. ------------------------------------------------------------------------


def test_3_quotes_are_exact_slices_of_the_original_files(corpus):
    ids = ["10.3.1", "05.5.2", "06.2.1", "08.2.2"]  # en dash, bold-wrapped, email, apostrophe
    final = build_final_answer(answer(corpus, [("Fact.", [i]) for i in ids], docs=("05", "06", "08", "10")), corpus)
    for citation in final.citations:
        source = (POLICIES / f"{citation.doc_id}.md").read_text("utf-8")
        assert citation.quote in source  # byte-for-byte, not just after normalisation
        assert normalize_for_match(citation.quote) in normalize_for_match(source)
    assert final.citations[0].quote.startswith("Employees in **grades 1–4**")
    assert final.citations[1].quote == "**Alcohol is not reimbursable.**"


# 4. ------------------------------------------------------------------------


def test_4_unknown_evidence_id_is_never_cited(corpus):
    final = build_final_answer(answer(corpus, [("You get 20 days.", ["99.9.9"])]), corpus)
    assert final.answered is False and final.citations == ()
    assert any("unknown evidence ID '99.9.9'" in n for n in final.notes)


@pytest.mark.parametrize("bad_id", ["4.4.1", "04-4-1", "04.4", "04.4.1 ", "", "04.4.99"])
def test_4b_malformed_or_missing_ids_are_unknown(corpus, bad_id):
    final = build_final_answer(answer(corpus, [("Fact.", [bad_id])]), corpus)
    assert not final.answered and final.citations == ()


# 5. ------------------------------------------------------------------------


def test_5_evidence_not_supplied_to_the_model_is_rejected(corpus):
    # 10.1.1 is real, but only documents 01 and 04 were in the model's context.
    result = answer(corpus, [("The working week is 40 hours.", ["10.1.1"])], docs=("01", "04"))
    final = build_final_answer(result, corpus)
    assert not final.answered and final.citations == ()
    assert any("not supplied to the model" in n for n in final.notes)


# 6. ------------------------------------------------------------------------


def test_6_incorrect_document_id_fails_verification(corpus):
    quote = corpus.unit("04.4.1").text
    assert citation_problems(Citation("04_business_travel_policy", "4", quote), corpus) == []
    assert "does not appear in 05_expense_reimbursement_policy" in citation_problems(
        Citation("05_expense_reimbursement_policy", "4", quote), corpus
    )[0]
    assert "unknown doc_id" in citation_problems(Citation("04_business_travel_policy.md", "4", quote), corpus)[0]


def test_6b_corpus_unit_with_wrong_document_is_caught(fresh_corpus):
    unit = fresh_corpus.unit("04.4.1")
    fresh_corpus.units_by_id["04.4.1"] = replace(unit, doc_id="05_expense_reimbursement_policy")
    with pytest.raises(CitationError, match="claims document"):
        build_final_answer(answer(fresh_corpus, [("Limit is NGN 80,000.", ["04.4.1"])]), fresh_corpus)


# 7. ------------------------------------------------------------------------


def test_7_incorrect_section_number_fails_verification(corpus):
    quote = corpus.unit("04.4.1").text
    assert "not in section 5" in citation_problems(Citation("04_business_travel_policy", "5", quote), corpus)[0]
    assert "has no section '9'" in citation_problems(Citation("04_business_travel_policy", "9", quote), corpus)[0]
    assert "has no section '4.'" in citation_problems(Citation("04_business_travel_policy", "4.", quote), corpus)[0]


def test_7b_corpus_unit_with_wrong_section_is_caught(fresh_corpus):
    unit = fresh_corpus.unit("04.4.1")
    fresh_corpus.units_by_id["04.4.1"] = replace(unit, section="5")
    with pytest.raises(CitationError, match="not in section 5"):
        build_final_answer(answer(fresh_corpus, [("Limit is NGN 80,000.", ["04.4.1"])]), fresh_corpus)


# 8. ------------------------------------------------------------------------


def test_8_model_supplied_quote_fields_are_ignored(corpus):
    model_reply = json.dumps(
        {
            "answerable": True,
            "claims": [
                {
                    "text": "You get 20 working days.",
                    "evidence_ids": ["01.3.1"],
                    "doc_id": "99_made_up_policy",
                    "section": "7",
                    "quote": "Employees receive 40 days of annual leave.",
                }
            ],
            "citations": [{"doc_id": "99_made_up_policy", "section": "7", "quote": "Employees receive 40 days."}],
        }
    )
    q1 = "How many days of annual leave do I get after my probation ends?"
    final = build_final_answer(answer_question(q1, corpus, BM25Retriever(corpus), ScriptedLLM(model_reply)), corpus)
    response = json.dumps(final.to_response(q1))
    assert "99_made_up_policy" not in response and "40 days" not in response
    assert final.citations == (Citation("01_annual_leave_policy", "3", corpus.unit("01.3.1").text),)


def test_8b_fabricated_quote_never_passes_verification(corpus):
    fake = Citation("01_annual_leave_policy", "3", "Full-time employees receive **40 working days** of paid annual leave.")
    assert citation_problems(fake, corpus)


# 9. ------------------------------------------------------------------------


def test_9_duplicate_evidence_references_produce_one_citation(corpus):
    result = answer(
        corpus,
        [
            ("Carry over up to 5 days.", ["01.5.1", "01.5.1"]),
            ("Use them by 31 March.", ["01.5.2", "01.5.1"]),
        ],
    )
    final = build_final_answer(result, corpus)
    assert [c.quote for c in final.citations] == [corpus.unit("01.5.1").text, corpus.unit("01.5.2").text]
    # Same section, different sentences: two citations, both labelled section 5.
    assert {c.section for c in final.citations} == {"5"}


# 10. -----------------------------------------------------------------------


def test_10_answerable_with_empty_claims_is_a_technical_failure(corpus):
    with pytest.raises(CitationError, match="answerable but has no claims"):
        build_final_answer(AnswerResult(True, (), supplied_evidence_ids=("01.3.1",)), corpus)


# 11. -----------------------------------------------------------------------


def test_11_partially_supported_answer_keeps_only_supported_claims(corpus):
    result = answer(
        corpus,
        [
            ("You must repay 50% of the cost, which is NGN 150,000.", ["07.4.1"]),
            ("Unused leave is paid out at your basic daily rate.", ["99.1.1"]),  # unsupported
        ],
    )
    final = build_final_answer(result, corpus)
    assert final.answered and not final.complete
    assert final.answer == f"You must repay 50% of the cost, which is NGN 150,000. {PARTIAL_GENERIC}"
    assert [(c.doc_id, c.section) for c in final.citations] == [("07_learning_and_development_policy", "4")]


def test_11b_uncovered_parts_are_stated_explicitly(corpus):
    result = answer(
        corpus,
        [("You get 20 working days of annual leave after probation.", ["01.3.1"])],
        uncovered_parts=("whether unused leave can be sold back  ", "the pension contribution."),
    )
    final = build_final_answer(result, corpus)
    assert not final.complete
    assert final.answer.endswith(
        "The policy documents do not cover: whether unused leave can be sold back; the pension contribution."
    )
    assert len(final.citations) == 1


def test_11c_claims_dropped_in_stage_3_also_mark_the_answer_incomplete(corpus):
    result = answer(
        corpus,
        [("You get 20 working days.", ["01.3.1"])],
        warnings=("Dropped unsupported claim: claim 2 states numbers not found in its cited evidence: 5",),
    )
    final = build_final_answer(result, corpus)
    assert not final.complete and final.answer.endswith(PARTIAL_GENERIC)
    assert "numbers not found" in final.notes[0]


# 12. -----------------------------------------------------------------------


@pytest.mark.parametrize("reason", ["not_in_documents", "no_supported_claims", None])
def test_12_complete_refusal_has_exact_text_and_no_citations(corpus, reason):
    result = AnswerResult(False, refusal_reason=reason)
    final = build_final_answer(result, corpus)
    response = final.to_response("Can I bring my dog to the office?")
    assert response == {
        "question": "Can I bring my dog to the office?",
        "answered": False,
        "answer": "The policy documents do not contain information about this.",
        "citations": [],
    }
    assert final.answer == REFUSAL_TEXT


# 13. -----------------------------------------------------------------------


def test_13_answer_with_only_unsupported_claims_becomes_the_refusal(corpus):
    result = answer(
        corpus,
        [
            ("The company contributes 8% to your pension.", []),  # no evidence
            ("Pension is paid monthly.", ["10.1.1"]),  # not supplied (docs 01,04,05,07)
        ],
    )
    final = build_final_answer(result, corpus)
    assert final.answered is False and final.answer == REFUSAL_TEXT and final.citations == ()
    assert "refusal_reason=no_supported_claims" in final.notes


def test_13b_valid_quote_does_not_prove_the_interpretation(corpus):
    """Documented limitation: a wrong claim that cites a real, relevant line is
    accepted here. Semantic entailment is not checked deterministically; it is
    judged by hand in results.csv."""
    result = answer(corpus, [("Finance approval is not needed for items above NGN 50,000.", ["05.3.2"])])
    final = build_final_answer(result, corpus)
    assert final.answered and final.citations[0].section == "3"


# 14. -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"answerable": True}, "Expected an AnswerResult"),
        (AnswerResult("yes", (Claim("x", ("01.3.1",)),), supplied_evidence_ids=("01.3.1",)), "must be a bool"),
        (AnswerResult(True, [Claim("x", ("01.3.1",))], supplied_evidence_ids=("01.3.1",)), "tuple of Claim"),
        (AnswerResult(True, (("x", ("01.3.1",)),), supplied_evidence_ids=("01.3.1",)), "tuple of Claim"),
        (AnswerResult(False, (Claim("x", ("01.3.1",)),)), "refusal but contains claims"),
        (AnswerResult(True, (Claim("x", ("01.3.1",)),)), "which evidence was supplied"),
        (AnswerResult(True, (Claim("  ", ("01.3.1",)),), supplied_evidence_ids=("01.3.1",)), "no text"),
        (AnswerResult(True, (Claim("x", ["01.3.1"]),), supplied_evidence_ids=("01.3.1",)), "tuple of str"),
        (AnswerResult(True, (Claim("x", ("01.3.1",)),), uncovered_parts=["a"], supplied_evidence_ids=("01.3.1",)), "uncovered_parts"),
    ],
)
def test_14_malformed_answer_results_raise(corpus, bad, message):
    with pytest.raises(CitationError, match=message):
        build_final_answer(bad, corpus)


def test_14b_citation_errors_are_technical_failures():
    assert issubclass(CitationError, AnswerGenerationError)


# 15. -----------------------------------------------------------------------


def _fingerprint(corpus):
    return [(u.unit_id, u.doc_id, u.section, u.text, u.start, u.end) for u in corpus.units_by_id.values()]


def test_15_building_answers_never_changes_the_corpus_or_files(corpus):
    files_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in POLICIES.glob("*.md")}
    units_before = _fingerprint(corpus)
    every_unit = [("Fact.", [uid]) for uid in corpus.units_by_id]
    all_ids = tuple(corpus.units_by_id)
    final = build_final_answer(AnswerResult(True, tuple(Claim(t, tuple(i)) for t, i in every_unit), supplied_evidence_ids=all_ids), corpus)
    assert len(final.citations) == 107  # every evidence unit is citable
    assert all(citation_problems(c, corpus) == [] for c in final.citations)
    assert _fingerprint(corpus) == units_before
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in POLICIES.glob("*.md")} == files_before


def test_15b_tampered_evidence_text_is_caught(fresh_corpus):
    unit = fresh_corpus.unit("04.4.1")
    fresh_corpus.units_by_id["04.4.1"] = replace(unit, text="Domestic hotels: maximum **NGN 90,000 per night**.")
    with pytest.raises(CitationError, match="no longer matches its source"):
        build_final_answer(answer(fresh_corpus, [("Limit is NGN 90,000.", ["04.4.1"])]), fresh_corpus)


# Response shape ------------------------------------------------------------


def test_response_has_exactly_the_contract_fields_and_echoes_question(corpus):
    question = "  How many days of annual leave do I get?  "
    final = build_final_answer(answer(corpus, [("You get 20 working days.", ["01.3.1"])]), corpus)
    response = final.to_response(question)
    assert list(response) == ["question", "answered", "answer", "citations"]
    assert response["question"] == question  # not stripped
    assert list(response["citations"][0]) == ["doc_id", "section", "quote"]
    assert isinstance(response["citations"][0]["section"], str)
    assert "complete" not in response and "notes" not in response
