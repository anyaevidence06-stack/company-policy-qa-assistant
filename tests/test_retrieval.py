"""Tests for app.retrieval. No network or embedding model is needed: the hybrid
retriever is tested with small fake embedders."""

import csv
from pathlib import Path

import pytest

from app.corpus import load_corpus
from app.retrieval import (
    BM25Retriever,
    HybridRetriever,
    build_retriever,
    expand_to_documents,
    stem,
    tokenize,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAX_DOCS = 4


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(ROOT / "policies")


@pytest.fixture(scope="module")
def bm25(corpus):
    return BM25Retriever(corpus)


# --- text processing -------------------------------------------------------


def test_tokenize_normalises_numbers_and_drops_stopwords():
    assert tokenize("Is NGN 70,000 **within** the limit?") == ["ngn", "70000", "within", "limit"]


@pytest.mark.parametrize(
    "forms",
    [
        ("approve", "approved", "approval", "approves"),
        ("claim", "claims", "claimed"),
        ("resign", "resigns"),
        ("certification", "certifications"),
        ("policy", "policies"),
        ("day", "days"),
    ],
)
def test_stemming_makes_word_forms_meet(forms):
    assert len({stem(w) for w in forms}) == 1, {w: stem(w) for w in forms}


def test_stem_leaves_numbers_and_short_words_alone():
    assert stem("80000") == "80000"
    assert stem("gym") == "gym"
    assert stem("loss") == "loss"


# --- BM25 ------------------------------------------------------------------


def test_bm25_indexes_every_section(bm25, corpus):
    assert len(bm25.sections) == len(corpus.sections) == 48


@pytest.mark.parametrize(
    "question, expected",
    [
        # Not from the test set, so these check general behaviour, not tuning.
        ("What is the daily allowance for international travel?", "04_business_travel_policy#5"),
        ("How long must my password be?", "06_it_equipment_and_security_policy#3"),
        ("Do I get overtime pay in grade 3?", "10_working_hours_and_overtime_policy#3"),
        ("How many paid sick days are there each year?", "02_sick_leave_policy#1"),
        ("Is alcohol reimbursable?", "05_expense_reimbursement_policy#5"),
    ],
)
def test_bm25_top_hit_for_unseen_questions(bm25, question, expected):
    assert bm25.search(question, k=1)[0].key == expected


def test_bm25_respects_k_and_drops_zero_scores(bm25):
    assert len(bm25.search("annual leave", k=3)) == 3
    assert bm25.search("zzz qqq", k=10) == []
    assert all(h.score > 0 for h in bm25.search("leave", k=48))


def test_bm25_is_deterministic(corpus):
    q = "Who approves my hotel claim?"
    a = [h.key for h in BM25Retriever(corpus).search(q, 10)]
    b = [h.key for h in BM25Retriever(corpus).search(q, 10)]
    assert a == b


def test_unanswerable_questions_still_return_hits(bm25):
    # Retrieval never refuses. The answer step must decide, so no score threshold.
    assert bm25.search("What percentage of my salary does the company contribute to my pension?", k=5)


# --- document expansion ----------------------------------------------------


def test_expand_to_documents_deduplicates_in_rank_order(corpus, bm25):
    ranked = bm25.search("I stayed in a hotel; who needs to approve my expense claim?", k=48)
    docs = expand_to_documents(corpus, ranked, max_docs=3)
    ids = [d.doc_id for d in docs]
    assert len(ids) == len(set(ids)) == 3
    first_seen = list(dict.fromkeys(h.section.doc_id for h in ranked))
    assert ids == first_seen[:3]


def test_expand_handles_fewer_hits_than_max(corpus, bm25):
    assert expand_to_documents(corpus, [], max_docs=4) == []


def test_all_required_documents_reach_the_answer_step(corpus, bm25):
    """Regression guard: with BM25 and the default expansion, every section a
    correct answer needs is inside the documents passed to the LLM."""
    questions = {r["id"]: r["question"] for r in csv.DictReader(open(ROOT / "eval/test_questions.csv", encoding="utf-8"))}
    for row in csv.DictReader(open(ROOT / "eval/expected_sections.csv", encoding="utf-8")):
        required = [s for s in row["required_sections"].split(";") if s]
        docs = {d.doc_id for d in expand_to_documents(corpus, bm25.search(questions[row["id"]], 48), DEFAULT_MAX_DOCS)}
        for section_key in required:
            assert section_key.split("#")[0] in docs, (row["id"], section_key)


# --- hybrid + fallback -----------------------------------------------------


class KeywordEmbedder:
    """Fake 'semantic' model: a section's vector marks which concept words occur.
    It knows that 'stolen' and 'lost' mean the same, which BM25 does not."""

    CONCEPTS = [("lost", "stolen", "loss", "theft"), ("budget", "training", "learning")]

    def _vec(self, text):
        t = text.lower()
        return [1.0 if any(w in t for w in group) else 0.0 for group in self.CONCEPTS] + [0.01]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def test_hybrid_can_promote_a_semantic_match(corpus, bm25):
    q = "My phone was stolen"  # BM25 has no 'phone'; 'stolen' appears once
    hybrid = HybridRetriever(corpus, embedder=KeywordEmbedder())
    bm25_rank = [h.key for h in bm25.search(q, 48)].index("06_it_equipment_and_security_policy#2")
    hybrid_rank = [h.key for h in hybrid.search(q, 48)].index("06_it_equipment_and_security_policy#2")
    assert hybrid_rank <= bm25_rank
    assert hybrid_rank == 0


def test_hybrid_returns_every_section_with_k_48(corpus):
    hybrid = HybridRetriever(corpus, embedder=KeywordEmbedder())
    keys = [h.key for h in hybrid.search("anything", 48)]
    assert len(keys) == len(set(keys)) == 48


class BrokenEmbedder:
    def embed_documents(self, texts):
        raise OSError("model download blocked")

    def embed_query(self, text):
        raise OSError("model download blocked")


class ShortEmbedder(KeywordEmbedder):
    def embed_documents(self, texts):
        return super().embed_documents(texts)[:-1]


@pytest.mark.parametrize("embedder", [BrokenEmbedder(), ShortEmbedder()])
def test_hybrid_falls_back_to_bm25_when_embeddings_fail(corpus, embedder):
    retriever, warning = build_retriever(corpus, "hybrid", embedder=embedder)
    assert isinstance(retriever, BM25Retriever)
    assert "using BM25 only" in warning


def test_build_retriever_modes(corpus):
    r, w = build_retriever(corpus, "bm25")
    assert isinstance(r, BM25Retriever) and w is None
    r, w = build_retriever(corpus, "hybrid", embedder=KeywordEmbedder())
    assert isinstance(r, HybridRetriever) and w is None
    with pytest.raises(ValueError):
        build_retriever(corpus, "vector")
