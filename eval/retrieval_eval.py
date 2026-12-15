"""Measure retrieval quality on the 15 test questions, with no LLM involved.

For every answerable question we know which sections a correct answer needs
(eval/expected_sections.csv, labelled by hand). We report:

  * rank          - position of each required section in the ranked list
  * sec_recall@k  - share of required sections found in the top-k sections
  * doc_recall@N  - share of required sections whose whole document is among
                    the N documents passed to the answer step (what matters,
                    because the LLM sees whole expanded documents)

Usage:
    python -m eval.retrieval_eval                 # BM25
    python -m eval.retrieval_eval --retriever hybrid
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from app.corpus import load_corpus
from app.retrieval import build_retriever, expand_to_documents

ROOT = Path(__file__).resolve().parent.parent


def load_cases():
    questions = {r["id"]: r["question"] for r in csv.DictReader(open(ROOT / "eval/test_questions.csv", encoding="utf-8"))}
    cases = []
    for row in csv.DictReader(open(ROOT / "eval/expected_sections.csv", encoding="utf-8")):
        required = [s for s in row["required_sections"].split(";") if s]
        cases.append((row["id"], questions[row["id"]], row["answerable"] == "true", required))
    return cases


def get_retriever(name: str, corpus):
    retriever, warning = build_retriever(corpus, name)
    if warning:
        # Comparing "hybrid" numbers that are really BM25 would be misleading.
        raise SystemExit(f"Cannot evaluate '{name}': {warning}")
    return retriever


def evaluate(retriever, corpus, ks=(3, 5, 8), doc_ns=(2, 3, 4), verbose=True):
    all_ranked = {}
    totals = {f"sec@{k}": 0 for k in ks} | {f"doc@{n}": 0 for n in doc_ns}
    needed = 0
    rows = []
    for qid, question, answerable, required in load_cases():
        ranked = retriever.search(question, k=len(corpus.sections))
        all_ranked[qid] = ranked
        keys = [h.key for h in ranked]
        if not answerable:
            top = ranked[0] if ranked else None
            rows.append((qid, "REFUSE", f"top hit {top.key} score={top.score:.2f}" if top else "no hits"))
            continue
        ranks = {r: (keys.index(r) + 1 if r in keys else None) for r in required}
        needed += len(required)
        for k in ks:
            totals[f"sec@{k}"] += sum(1 for r in ranks.values() if r and r <= k)
        for n in doc_ns:
            docs = {d.doc_id for d in expand_to_documents(corpus, ranked, n)}
            totals[f"doc@{n}"] += sum(1 for r in required if r.split("#")[0] in docs)
        rows.append((qid, "answer", ", ".join(f"{r}→{ranks[r]}" for r in required)))

    if verbose:
        print(f"\nRetriever: {retriever.name}\n")
        for qid, kind, detail in rows:
            print(f"  Q{qid:>2} {kind:<7} {detail}")
        print()
        for name, hits in totals.items():
            print(f"  {name:<7} {hits}/{needed} = {hits / needed:.0%}")
    return totals, needed, all_ranked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", default="bm25", choices=["bm25", "hybrid", "compare"])
    args = parser.parse_args()
    corpus = load_corpus(ROOT / "policies")
    names = ["bm25", "hybrid"] if args.retriever == "compare" else [args.retriever]
    for name in names:
        evaluate(get_retriever(name, corpus), corpus)


if __name__ == "__main__":
    main()
