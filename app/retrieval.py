"""Retrieve the policy sections most relevant to a question.

Design:
  * The unit of retrieval is a whole ``## N.`` section (48 of them). Sections are
    short, topical, and they are exactly the granularity a citation needs.
  * Each section is indexed together with its document title and section title,
    so "Leaving the company" or "Expense Reimbursement" count as evidence of
    topic even when the body text uses other words.
  * BM25 is implemented here (about 40 lines) rather than imported, so the
    scoring is fully visible and has no dependency.
  * After ranking sections we "expand" to whole documents: the answer step sees
    the complete text of the top few policies. The documents are tiny (about
    300 tokens each), and this rescues the case where the second section a
    question needs shares no words with the question.

Retrieval never decides whether a question is answerable. Unrelated questions
still get results (BM25 always ranks something); the answer step must refuse.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from app.corpus import Corpus, Document, Section

# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------

# Function words that carry no topic. Question words ("how", "when", "what")
# are included because every question has them and no policy is "about" them.
STOPWORDS = frozenset(
    """
    a about after all also am an and any are as at be been before being both but by
    can could did do does doing for from get gets got had has have having he her his
    how i if in into is it its just me more most much my no not of on or our out over
    per same should so some such than that the their them then there these they this
    those to too under up us was we were what when where which while who whom why will
    with would you your yours
    """.split()
)

TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?|[a-z]+")


def stem(word: str) -> str:
    """A deliberately small suffix stripper.

    It only needs to make plural/verb forms meet ("claims"/"claim",
    "approved"/"approval"/"approve", "resigns"/"resign"). Full Porter/Snowball
    stemming would add a dependency for no measurable gain on 48 sections.
    """
    if word.isdigit() or len(word) <= 3:
        return word
    for suffix, replacement in (
        ("ies", "y"),
        ("sses", "ss"),
        ("ations", "ate"),
        ("ation", "ate"),
        ("ing", ""),
        ("ed", ""),
        ("al", ""),
        ("es", "e"),
        ("s", ""),
    ):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "s" and word.endswith(("ss", "us", "is")):
                return word
            word = word[: -len(suffix)] + replacement
            break
    # "approve" and "approv" (from "approved") should meet.
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("**", "")
    tokens = []
    for tok in TOKEN_RE.findall(text):
        tok = tok.replace(",", "")  # "80,000" -> "80000"
        if tok in STOPWORDS:
            continue
        tokens.append(stem(tok))
    return tokens


def section_index_text(doc: Document, section: Section) -> str:
    """What gets indexed for a section: document title, section title, body."""
    return f"{doc.title}\n{section.title}\n{section.text}"


# ---------------------------------------------------------------------------
# Retrievers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoredSection:
    section: Section
    score: float

    @property
    def key(self) -> str:
        return f"{self.section.doc_id}#{self.section.number}"


class Retriever(Protocol):
    name: str

    def search(self, question: str, k: int) -> list[ScoredSection]: ...


class BM25Retriever:
    """Okapi BM25 over section texts.

    score(q, d) = sum over query terms t of
        idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    with idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)), which is never negative.

    k1 controls how fast repeated terms stop adding score; b controls how much
    long sections are penalised. The standard defaults suit short sections.
    """

    name = "bm25"

    def __init__(self, corpus: Corpus, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.sections: list[Section] = []
        self.term_freqs: list[Counter] = []
        self.lengths: list[int] = []
        for doc in corpus.documents:
            for sec in doc.sections:
                tokens = tokenize(section_index_text(doc, sec))
                self.sections.append(sec)
                self.term_freqs.append(Counter(tokens))
                self.lengths.append(len(tokens))
        n = len(self.sections)
        self.avg_len = sum(self.lengths) / n
        doc_freq = Counter(t for tf in self.term_freqs for t in tf)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def scores(self, question: str) -> list[float]:
        query = tokenize(question)
        result = []
        for tf, length in zip(self.term_freqs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
            s = 0.0
            for term in query:  # repeated query words count again, as in standard BM25
                f = tf.get(term, 0)
                if f:
                    s += self.idf[term] * f * (self.k1 + 1) / (f + norm)
            result.append(s)
        return result

    def search(self, question: str, k: int) -> list[ScoredSection]:
        scored = [ScoredSection(sec, s) for sec, s in zip(self.sections, self.scores(question))]
        # Stable sort: ties keep corpus order, so results are deterministic.
        scored.sort(key=lambda x: -x.score)
        return [s for s in scored[:k] if s.score > 0]


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """BGE-small via fastembed (ONNX on CPU, no PyTorch).

    Imported lazily so the BM25-only service never needs fastembed installed.
    The first run downloads about 130 MB from Hugging Face into ``cache_dir``.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed adds the instruction prefix BGE models expect for queries.
        return [float(x) for x in next(iter(self.model.query_embed([text])))]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class HybridRetriever:
    """BM25 plus embeddings, merged with reciprocal rank fusion (RRF).

    RRF score = sum over the two rankings of 1 / (rrf_k + rank). It only uses
    ranks, so we never have to put BM25 scores (unbounded) and cosine
    similarities (-1..1) on the same scale. rrf_k = 60 is the usual default;
    it stops a single first place from dominating.
    """

    name = "hybrid"

    def __init__(self, corpus: Corpus, embedder: Embedder | None = None, rrf_k: int = 60) -> None:
        self.bm25 = BM25Retriever(corpus)
        self.embedder = embedder or FastEmbedder()
        self.rrf_k = rrf_k
        texts = [section_index_text(corpus.document(s.doc_id), s) for s in self.bm25.sections]
        self.vectors = self.embedder.embed_documents(texts)
        if len(self.vectors) != len(texts):
            raise RuntimeError("embedder returned the wrong number of vectors")

    def search(self, question: str, k: int) -> list[ScoredSection]:
        sections = self.bm25.sections
        bm25_scores = self.bm25.scores(question)
        q = self.embedder.embed_query(question)
        dense_scores = [_cosine(q, v) for v in self.vectors]

        fused = [0.0] * len(sections)
        for scores in (bm25_scores, dense_scores):
            order = sorted(range(len(sections)), key=lambda i: -scores[i])
            for rank, i in enumerate(order, start=1):
                fused[i] += 1.0 / (self.rrf_k + rank)

        ranked = sorted(range(len(sections)), key=lambda i: -fused[i])
        return [ScoredSection(sections[i], fused[i]) for i in ranked[:k]]


def build_retriever(corpus: Corpus, mode: str = "bm25", embedder: Embedder | None = None, cache_dir: str | None = None):
    """Create the configured retriever, falling back to BM25 if embeddings fail.

    Returns ``(retriever, warning)``; ``warning`` is None unless a fallback
    happened, so the caller can log it. Any failure to load the model (package
    missing, no network for the first download, corrupt cache) is a fallback,
    not a crash, because BM25 alone already reaches every required document.
    """
    if mode == "bm25":
        return BM25Retriever(corpus), None
    if mode != "hybrid":
        raise ValueError(f"RETRIEVER must be 'bm25' or 'hybrid', not {mode!r}")
    try:
        if embedder is None:
            embedder = FastEmbedder(cache_dir=cache_dir)
        return HybridRetriever(corpus, embedder=embedder), None
    except Exception as exc:  # noqa: BLE001 - any load failure means fall back
        return BM25Retriever(corpus), f"Embedding model unavailable ({type(exc).__name__}); using BM25 only."


# ---------------------------------------------------------------------------
# Document expansion
# ---------------------------------------------------------------------------


def expand_to_documents(corpus: Corpus, ranked: list[ScoredSection], max_docs: int) -> list[Document]:
    """Return the whole documents behind the top-ranked sections.

    Documents are taken in the order their best section appears, without
    duplicates, up to ``max_docs``.
    """
    seen: list[str] = []
    for hit in ranked:
        if hit.section.doc_id not in seen:
            seen.append(hit.section.doc_id)
        if len(seen) == max_docs:
            break
    return [corpus.document(doc_id) for doc_id in seen]
