"""Stage 4: turn a Stage 3 ``AnswerResult`` into the final answer and citations.

Input:  ``AnswerResult`` (claims that point to evidence IDs) + the ``Corpus``.
Output: ``FinalAnswer`` (answered, answer text, citations), or an exception.

Where every citation field comes from:

    doc_id  <- corpus.unit(id).doc_id    (parsed from the file name)
    section <- corpus.unit(id).section   (parsed from the "## N." heading)
    quote   <- corpus.unit(id).text      (an exact slice of the original file)

The model's output contributes only evidence IDs and claim wording. Nothing
the model writes is ever used as a doc_id, section or quote.

Three levels of checking, each with a different consequence:

1. Structure of the AnswerResult (types, answerable vs claims, supplied IDs).
   Broken structure means a bug upstream -> ``CitationError`` (HTTP 500).
2. Each claim's evidence. A claim with no evidence, or citing an ID that does
   not exist or was not shown to the model, is *unsupported*: it is dropped,
   its citations are never emitted, and the answer is marked incomplete. If no
   claim survives, the result is the standard refusal.
3. Corpus integrity. Every citation is re-verified against the original file
   text and its section. If that fails, the corpus or code is corrupt ->
   ``CitationError`` (HTTP 500). This should never fire; it is a tripwire.

What this module does NOT do: prove that a claim's meaning follows from its
quote (semantic entailment). A citation can be exact and still be misread by
the model, e.g. "Finance approval is not needed" citing the line that says it
is. That cannot be decided by string or number checks, so it is left to the
human review recorded in results.csv (outcome / notes columns).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.answer import AnswerResult, Claim
from app.corpus import Corpus, EvidenceUnit, quote_matches_source
from app.llm import AnswerGenerationError

# Exact wording required by API_CONTRACT.md for a refusal.
REFUSAL_TEXT = "The policy documents do not contain information about this."
PARTIAL_GENERIC = "Part of your question could not be answered from the policy documents."

UNIT_ID_RE = re.compile(r"^\d{2}\.\d+\.\d+$")


class CitationError(AnswerGenerationError):
    """The answer could not be safely cited. Always a technical failure (500)."""


@dataclass(frozen=True)
class Citation:
    doc_id: str
    section: str
    quote: str

    def to_dict(self) -> dict[str, str]:
        return {"doc_id": self.doc_id, "section": self.section, "quote": self.quote}


@dataclass(frozen=True)
class FinalAnswer:
    """The answer as the API will return it, plus diagnostics that are not sent.

    ``complete`` is False when part of the question was not answered; the
    answer text then says so explicitly. ``notes`` explain dropped claims and
    refusal reasons for logs and the evaluation; they are never shown to the
    user as facts.
    """

    answered: bool
    answer: str
    citations: tuple[Citation, ...]
    complete: bool = True
    notes: tuple[str, ...] = ()

    def to_response(self, question: str) -> dict:
        """Exactly the fields in API_CONTRACT.md, in contract order."""
        return {
            "question": question,  # echoed unchanged, as received
            "answered": self.answered,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
        }


def refusal(notes: tuple[str, ...] = ()) -> FinalAnswer:
    return FinalAnswer(answered=False, answer=REFUSAL_TEXT, citations=(), complete=True, notes=notes)


# ---------------------------------------------------------------------------
# Level 1: structure
# ---------------------------------------------------------------------------


def _check_structure(result: AnswerResult) -> None:
    if not isinstance(result, AnswerResult):
        raise CitationError(f"Expected an AnswerResult, got {type(result).__name__}")
    if not isinstance(result.answerable, bool):
        raise CitationError("AnswerResult.answerable must be a bool")
    if not isinstance(result.claims, tuple) or not all(isinstance(c, Claim) for c in result.claims):
        raise CitationError("AnswerResult.claims must be a tuple of Claim")
    if not isinstance(result.uncovered_parts, tuple) or not all(isinstance(u, str) for u in result.uncovered_parts):
        raise CitationError("AnswerResult.uncovered_parts must be a tuple of str")
    if not result.answerable and result.claims:
        raise CitationError("AnswerResult is a refusal but contains claims")
    if result.answerable and not result.claims:
        raise CitationError("AnswerResult is answerable but has no claims")
    if result.answerable and not result.supplied_evidence_ids:
        raise CitationError("AnswerResult does not record which evidence was supplied to the model")
    for c in result.claims:
        if not isinstance(c.text, str) or not c.text.strip():
            raise CitationError("A claim has no text")
        if not isinstance(c.evidence_ids, tuple) or not all(isinstance(i, str) for i in c.evidence_ids):
            raise CitationError("Claim.evidence_ids must be a tuple of str")


# ---------------------------------------------------------------------------
# Level 2: claim support (by evidence availability, not by meaning)
# ---------------------------------------------------------------------------


def _claim_problem(claim: Claim, corpus: Corpus, supplied: set[str]) -> str | None:
    """Return why a claim cannot be cited, or None if every ID is acceptable.

    A claim citing any unacceptable ID is dropped whole: if it leaned on
    evidence that does not exist, its remaining citations cannot be assumed
    to carry it.
    """
    if not claim.evidence_ids:
        return "has no evidence IDs"
    for unit_id in claim.evidence_ids:
        if not UNIT_ID_RE.match(unit_id) or unit_id not in corpus.units_by_id:
            return f"cites unknown evidence ID {unit_id!r}"
        if unit_id not in supplied:
            return f"cites evidence {unit_id} that was not supplied to the model"
    return None


# ---------------------------------------------------------------------------
# Level 3: integrity of each citation against the original files
# ---------------------------------------------------------------------------


def citation_problems(citation: Citation, corpus: Corpus) -> list[str]:
    """Independently verify one citation against the original document text.

    Does not use evidence IDs at all: it checks that the document exists, the
    section number exists in it, and the quote occurs inside that section of
    the original file under the contract's matching rules. Usable on any
    citation, including ones built by hand in tests or read back from results.
    """
    problems = []
    try:
        doc = corpus.document(citation.doc_id)
    except KeyError:
        return [f"unknown doc_id {citation.doc_id!r}"]
    sections = {s.number: s for s in doc.sections}
    section = sections.get(citation.section)
    if section is None:
        return [f"{citation.doc_id} has no section {citation.section!r}"]
    if not quote_matches_source(citation.quote, doc.raw[section.start : section.end]):
        if quote_matches_source(citation.quote, doc.raw):
            problems.append(f"quote is in {citation.doc_id} but not in section {citation.section}")
        else:
            problems.append(f"quote does not appear in {citation.doc_id}")
    return problems


def _unit_integrity(unit: EvidenceUnit, unit_id: str, corpus: Corpus) -> None:
    if unit.unit_id != unit_id:
        raise CitationError(f"Corpus maps {unit_id} to unit {unit.unit_id}")
    doc = corpus.document(unit.doc_id)
    if not unit_id.startswith(unit.doc_id[:2] + "."):
        raise CitationError(f"Evidence {unit_id} claims document {unit.doc_id}")
    if doc.raw[unit.start : unit.end] != unit.text:
        raise CitationError(f"Evidence {unit_id} no longer matches its source file")


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _sentence(text: str) -> str:
    text = " ".join(text.split())
    return text if text.endswith((".", "!", "?")) else text + "."


def _clean_part(part: str) -> str:
    part = " ".join(part.split()).rstrip(".")
    return part[:200]


def build_final_answer(result: AnswerResult, corpus: Corpus) -> FinalAnswer:
    """Validate an AnswerResult and build the final answer with citations."""
    _check_structure(result)

    if not result.answerable:
        reason = result.refusal_reason or "not_in_documents"
        return refusal(notes=(f"refusal_reason={reason}",) + result.warnings)

    supplied = set(result.supplied_evidence_ids)
    kept: list[Claim] = []
    notes: list[str] = list(result.warnings)  # claims Stage 3 already dropped
    for claim in result.claims:
        problem = _claim_problem(claim, corpus, supplied)
        if problem:
            notes.append(f"Dropped claim ({problem}): {claim.text.strip()[:80]}")
        else:
            kept.append(claim)

    if not kept:
        return refusal(notes=("refusal_reason=no_supported_claims",) + tuple(notes))

    citations: list[Citation] = []
    seen: set[tuple[str, str, str]] = set()
    for claim in kept:
        for unit_id in claim.evidence_ids:
            unit = corpus.unit(unit_id)
            _unit_integrity(unit, unit_id, corpus)
            citation = Citation(doc_id=unit.doc_id, section=unit.section, quote=unit.text)
            problems = citation_problems(citation, corpus)
            if problems:
                raise CitationError(f"Citation for {unit_id} failed verification: {'; '.join(problems)}")
            key = (citation.doc_id, citation.section, citation.quote)
            if key not in seen:
                seen.add(key)
                citations.append(citation)

    sentences = [_sentence(c.text) for c in kept]
    uncovered = [p for p in (_clean_part(u) for u in result.uncovered_parts) if p]
    dropped_any = len(kept) < len(result.claims) or bool(result.warnings)
    complete = not uncovered and not dropped_any
    if uncovered:
        sentences.append(f"The policy documents do not cover: {'; '.join(uncovered)}.")
    elif dropped_any:
        sentences.append(PARTIAL_GENERIC)

    return FinalAnswer(
        answered=True,
        answer=" ".join(sentences),
        citations=tuple(citations),
        complete=complete,
        notes=tuple(notes),
    )
