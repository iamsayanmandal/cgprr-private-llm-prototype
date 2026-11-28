"""Single-command runner for Part E: Unit tests + Grounded Q&A demo + 40-Q Eval + Hirrx Match."""
from __future__ import annotations

import sys
import unittest

from src.data_gen import build_synthetic_documents
from src.eval_rag import run_evaluation
from src.hirrx_matcher import run_hirrx_demo
from src.rag_engine import HybridRAG


def main() -> int:
    print("=== 1. RUNNING UNIT TESTS (NUMERIC GUARD & FAIRNESS) ===")
    suite = unittest.defaultTestLoader.discover("tests", pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1

    print("\n=== 2. SAMPLE GROUNDED Q&A (INCIDENT 1 & SESSION FILTER) ===")
    rag = HybridRAG(build_synthetic_documents())
    for q, yr in [
        ("What is the Haryana private medical college bond?", "2026-27"),
        ("KPC Medical College er 2026-27 tuition fee koto taka?", "2026-27"),
        ("What was KPC Medical College tuition fee in 2025-26?", "2025-26"),
        ("What is the 2026-27 tuition fee for AIIMS Delhi?", "2026-27"),
    ]:
        resp = rag.answer(q, session_year=yr)
        print(f"Q ({yr}): {q}\n  -> {resp.answer}\n  [refused={resp.refused}, guard={resp.guard_result.action}]")

    run_evaluation()
    run_hirrx_demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
