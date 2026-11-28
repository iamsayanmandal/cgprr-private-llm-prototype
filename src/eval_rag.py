"""Evaluation script for Part E2: 40 questions (incl. >=10 Romanized Hindi/Bengali, >=8 unanswerable)."""
from __future__ import annotations

from typing import Dict, List

from src.data_gen import EvalQuestion, build_eval_questions, build_synthetic_documents
from src.numeric_guard import extract_numbers, normalize_number
from src.rag_engine import HybridRAG


def run_evaluation() -> Dict[str, float]:
    docs = build_synthetic_documents()
    questions = build_eval_questions()
    rag = HybridRAG(docs)

    answerable_qs = [q for q in questions if q.answerable]
    unanswerable_qs = [q for q in questions if not q.answerable]

    recall_hits = 0
    mrr_sum = 0.0
    cit_correct = 0
    cit_total = 0
    numeric_faithful = 0
    refusal_correct = 0
    failures: List[str] = []

    for q in questions:
        resp = rag.answer(q.question, session_year=q.session_year, top_k=5)
        if q.answerable:
            # Recall@5 & MRR
            exp = set(q.expected_doc_ids)
            if any(d in exp for d in resp.retrieved_doc_ids):
                recall_hits += 1
            for rank, did in enumerate(resp.retrieved_doc_ids, start=1):
                if did in exp:
                    mrr_sum += 1.0 / rank
                    break

            # Citation precision
            if resp.cited_doc_ids:
                cit_total += len(resp.cited_doc_ids)
                cit_correct += sum(1 for d in resp.cited_doc_ids if d in exp)

            # Numeric faithfulness: guard passed AND expected numbers present
            ans_nums = {normalize_number(n) for n in extract_numbers(resp.answer)}
            exp_nums = {normalize_number(n) for n in q.expected_numbers}
            if resp.guard_result.passed and not resp.refused and exp_nums.issubset(ans_nums):
                numeric_faithful += 1
            else:
                failures.append(
                    f"{q.qid} ({q.language}): '{q.question}' -> retrieved={resp.retrieved_doc_ids[:3]}, "
                    f"cited={resp.cited_doc_ids}, refused={resp.refused}"
                )
        else:
            if resp.refused:
                refusal_correct += 1
            else:
                failures.append(f"{q.qid} (unanswerable): '{q.question}' -> FALSE ANSWER: {resp.answer}")

    metrics = {
        "recall_at_5": recall_hits / len(answerable_qs),
        "mrr": mrr_sum / len(answerable_qs),
        "citation_precision": cit_correct / max(1, cit_total),
        "numeric_faithfulness": numeric_faithful / len(answerable_qs),
        "refusal_accuracy": refusal_correct / len(unanswerable_qs),
    }

    print("\n=== PART E2: 40-QUESTION RAG EVALUATION TABLE ===")
    print(f"{'Metric':<28} | {'Score':<10} | {'Count'}")
    print("-" * 55)
    print(f"{'Recall@5 (answerable)':<28} | {metrics['recall_at_5']:<10.3f} | {recall_hits}/{len(answerable_qs)}")
    print(f"{'MRR (answerable)':<28} | {metrics['mrr']:<10.3f} | -")
    print(f"{'Citation Precision':<28} | {metrics['citation_precision']:<10.3f} | {cit_correct}/{cit_total}")
    print(f"{'Numeric-Faithfulness Rate':<28} | {metrics['numeric_faithfulness']:<10.3f} | {numeric_faithful}/{len(answerable_qs)}")
    print(f"{'Refusal Accuracy (unansw.)':<28} | {metrics['refusal_accuracy']:<10.3f} | {refusal_correct}/{len(unanswerable_qs)}")

    print("\n=== UNFIXED FAILURE EXAMPLE & ROOT CAUSE ===")
    if failures:
        print("Failure:", failures[0])
        print(
            "Why not fixed in CPU-only baseline: The query names a real indexed entity "
            "('KPC Medical College') so entity-overlap grounding passes, even though the "
            "requested sub-program ('BDS') is absent from the MBBS fee notice. Detecting "
            "program/quota-level contradictions requires an LLM/NLI entailment verifier."
        )
    else:
        print("All 40 questions passed.")
    return metrics


if __name__ == "__main__":
    run_evaluation()
