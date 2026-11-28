# CGPRR Private AI Platform — Part E Prototype

CPU-only, zero-external-API Python prototype for **NEET.info Counsellor Assist** (grounded Q&A + numeric guard + 40-question evaluation) and **Hirrx Match** (doctor-JD ranking + fairness & maternity-gap audit).

## One-Command Run
```bash
make demo
# or:
python3 run_demo.py
```

## What Is Real vs. Stubbed
- **Real:**
  - Synthetic dataset of 28 documents (12 fee notices across 6 colleges × 2 session years, 6 bond rules, 10 noise docs), 40 evaluation questions (12 Romanized Hindi/Bengali, 8 unanswerable), 30 doctor resumes, and 5 hospital JDs (`src/data_gen.py`).
  - Okapi BM25 + Dense character-ngram TF-IDF/SVD semantic retrieval with Reciprocal Rank Fusion (RRF), Romanized Hindi/Bengali normalizer, and strict `session_year` metadata filter (`src/rag_engine.py`).
  - Deterministic **Numeric Guard** (`src/numeric_guard.py`) that verifies every number in an answer appears in a cited chunk (blocking/rewriting ungrounded numbers), with 6 `unittest` unit tests (`tests/test_numeric_guard.py`).
  - **Hirrx Match** (`src/hirrx_matcher.py`) with rule-based NMC specialty/degree eligibility, skill+experience scoring, 2-line explanations, Group-A/Group-B top-10 fairness report, and counterfactual maternity-leave invariance check.
- **Stubbed:**
  - **LLM Generator:** Replaced with deterministic extractive synthesis from the top retrieved document (`src/rag_engine.py`) so the suite runs on any laptop CPU in <2s without downloading multi-GB weights. In production, this swaps cleanly to `Model M (14B)` / `Model L (32B)` via vLLM.
  - **Neural Bi-Encoder / Cross-Encoder:** Replaced with `sklearn` char-ngram SVD + Okapi BM25. In production, swap to `BGE-M3` + `bge-reranker-v2-m3` on the RTX 6000 GPU.

## What I Would Do With Two More Weeks
1. Replace the char-ngram SVD retriever with `BGE-M3` multilingual embeddings + `bge-reranker-v2-m3` to fix colloquial Romanized Bengali/Hindi queries (like `Q32`) without English anchor words.
2. Wire vLLM serving `Model M (14B)` 4-bit + `Model L (32B)` 4-bit with prefix caching and test the numeric guard against real LLM outputs on the 500-question counsellor golden set.
3. Add `PaddleOCR` + `Docling` table-extraction pipeline for scanned state fee gazettes and DPDP Act tombstoned vector deletion.
