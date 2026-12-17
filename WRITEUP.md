# Company Policy Q&A Assistant: Write-up

**Developer:** Evidence Anya  
**Repository:** https://github.com/anyaevidence06-stack/company-policy-qa-assistant

## 1. Overview

Employees at the fictional Kestrel Nova Ltd have ten policy documents covering
leave, travel, expenses, IT equipment and conduct. Many answers depend on a
specific limit, deadline or approval rule, sometimes spread across two policies.

I built a REST service that answers these questions in plain language using only
those documents, cites the exact supporting text, and refuses when the documents
do not contain the answer.

## 2. How it works

1. **Evidence preparation.** Each policy is split into its numbered sections (48)
   and then into single sentences (107 evidence units). Every unit is an exact
   slice of the original file, and this is checked when the service starts.
2. **Retrieval.** BM25 ranks the sections against the question. The top 4 whole
   documents, not only the matching sentences, are passed to the model.
3. **Answering.** The model returns JSON: short claims, each pointing to the
   evidence IDs that support it (for example `[04.4.1]`).
4. **Validation and citations.** The server rejects IDs that do not exist or were
   not shown to the model, and numbers that do not come from the evidence or the
   question. It then builds every citation (document, section, quote) itself,
   from the original files.
5. **Response.** `POST /ask` returns the answer and citations, or the refusal
   "The policy documents do not contain information about this."

| Technology | Purpose |
|---|---|
| Python, FastAPI | Service and request validation (`GET /health`, `POST /ask`) |
| BM25 (own implementation) | Retrieval over policy sections |
| Groq, `openai/gpt-oss-120b` | Language model, through any OpenAI-compatible endpoint |
| Pytest | 287 automated tests |
| CSV, JSON | Evaluation results and raw API logs |

## 3. Key decisions

- **BM25 instead of a vector database.** The corpus is about 3,000 tokens, so a
  vector store would add setup with no clear benefit. A BM25 + embedding hybrid
  is implemented with a BM25 fallback, but BM25 is the default because it already
  delivered every document the 15 questions needed.
- **Whole documents as context.** Some answers need a second section that shares
  no words with the question. Passing whole documents (each about 300 tokens)
  fixed this cheaply.
- **Citations built by the server.** The model only points to evidence IDs and
  never writes a quote, document name or section number. Every quote is copied
  from the original file, so a citation cannot be invented.
- **Refusals kept apart from failures.** A refusal means the evidence does not
  answer the question. A provider error, timeout or invalid model output returns
  HTTP 500 instead, so a failure is never reported as a refusal.
- **Bounded retries.** Timeouts, rate limits and server errors are retried, but
  each call is capped by the time left in a 50-second budget, keeping every
  request under the 60-second limit.

## 4. Results

All 15 assessment questions were run against the live service on 15 December
2026 with Groq `openai/gpt-oss-120b`.

| Outcome | Count |
|---|---:|
| Correct answers | 12 |
| Correct refusals | 3 |
| Failures | 0 |

Every request returned HTTP 200 in 2.7 to 4.2 seconds, and every citation passes
the exact-quote check. I reviewed each answer and refusal by hand against the
policy text. One automatic outcome was changed: the key-fact check marked the
hotel question (Q11) partially correct because the answer did not repeat
"NGN 80,000". The cited quote states that limit, and both conclusions (within the
limit; line manager and Finance approval) are right, so it is recorded as
correct with a note in `results.csv`.

The 287 automated tests cover document parsing and quote verification,
retrieval, answer validation, citation building, the API contract (including
error responses), log safety and the evaluation scorer, and run without an API
key.

I also wrote a separate stress test of 10 harder questions (paraphrases,
boundaries, a near-miss refusal, an ambiguous question and a prompt injection).
After manual review it scored 5 correct answers, 3 correct refusals and 2
failures; both failures are described below.

## 5. Where it struggled

No official question failed, but the stress test and development showed several weaknesses:

1. **Retrieval vocabulary gaps.** The approval rule needed for Q11 ranked 10th in
   BM25 because it never uses the word "claim", and the lost-laptop section (Q7)
   ranked 5th because "lost" also appears in the leave policies. Passing whole
   documents rescued both, but the stress test showed the limit: "new dad" and
   "baby" never matched the parental leave policy's "fathers" and "child", so
   the policy was not retrieved and the assistant wrongly refused.
2. **Correct but minimal answers.** Q9 gives the 10 days of paternity leave but
   not that they must be taken within 3 months; Q4 names the anchor days but not
   the 2-days-a-week rule; Q10 reaches the right conclusion without stating the
   NGN 15,000 threshold.
3. **Conclusions beyond the evidence.** In the stress test, a NGN 85,000 hotel
   was correctly flagged as over the NGN 80,000 limit, but the answer added that
   the cost "cannot be claimed", which the policy does not say. The citation was
   real; the conclusion went further than it.
4. **Literal automatic scoring.** The Q11 case above showed that a key-fact check
   cannot judge meaning, which is why every outcome was reviewed by hand.
5. **Provider reliability.** The Gemini free tier returned 503 errors, timeouts
   and quota errors during development. This led to the bounded retries and to
   running the evaluation on Groq's free tier.
6. **Testing on Windows.** A test that blocks network access failed on Windows,
   where Python's event loop uses a local connection internally. The test now
   blocks only external traffic.

## 6. What I would improve

1. **A larger, harder test set:** grow the 10-question stress test, especially
   paraphrased questions (where it failed) and near-miss refusals.
2. **Check meaning, not only citations.** The server proves every quote is real
   and correctly located, but not that the claim follows from it. A second
   checking pass would catch a correct quote attached to a wrong conclusion.
3. **More complete answers:** ask the model to include the conditions and
   exceptions in the cited section, and score completeness.
4. **Measure the hybrid retriever.** It is implemented but was not measured,
   because the embedding model could not be downloaded in my build environment.
   The stress-test paraphrase failure is the case it should fix.
5. **Repeat runs across models** to measure how much answers vary.

## 7. Known limitations

- Evaluated on the 15 official questions and 10 stress questions of my own,
  with one model, in one run each. Model output can vary
  between runs even at temperature 0.
- The expected sections and reference answers used for scoring were written by
  me; the assessment supplies only the questions.
- The number check blocks figures with no source in the evidence or question,
  but cannot prove the arithmetic is the right arithmetic.
- Retrieval never refuses on its own; refusal depends on the model's judgement,
  backed by the server's evidence checks.
- The policy parser is deliberately strict: unsupported Markdown such as tables
  stops start-up rather than risking wrong citations.
- Free-tier limits (Groq currently documents 100 requests a day for this model)
  make the default setup unsuitable for production traffic.
- English only, single-turn questions, no authentication.
