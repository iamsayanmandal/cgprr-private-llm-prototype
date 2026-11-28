from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Set

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_-])(\d+(?:,\d+)*(?:\.\d+)?)(?![A-Za-z0-9_-])")
_DOC_ID_RE = re.compile(r"\[?DOC-\d+\]?")


@dataclass(frozen=True)
class GuardResult:
    passed: bool
    answer: str
    ungrounded_numbers: List[str]
    action: str  # "pass" | "blocked" | "rewritten"


def normalize_number(token: str) -> str:
    clean = token.replace(",", "").strip()
    if "." in clean:
        clean = clean.rstrip("0").rstrip(".")
    return clean


def extract_numbers(text: str) -> List[str]:
    stripped = _DOC_ID_RE.sub(" ", text)
    return _NUM_RE.findall(stripped)


def verify_numeric_faithfulness(
    answer: str,
    cited_chunks: List[str],
    mode: str = "block",
) -> GuardResult:
    if not answer.strip():
        return GuardResult(True, answer, [], "pass")

    source_nums: Set[str] = {
        normalize_number(n)
        for chunk in cited_chunks
        for n in extract_numbers(chunk)
    }

    ans_nums = extract_numbers(answer)
    ungrounded = [n for n in ans_nums if normalize_number(n) not in source_nums]

    if not ungrounded:
        return GuardResult(True, answer, [], "pass")

    if mode == "rewrite":
        kept: List[str] = []
        for sent in re.split(r"(?<=[.!?])\s+", answer.strip()):
            if all(normalize_number(n) in source_nums for n in extract_numbers(sent)):
                kept.append(sent)
        if kept:
            return GuardResult(False, " ".join(kept), ungrounded, "rewritten")

    refusal = (
        "I cannot verify the exact numeric figure in the retrieved official documents "
        "for this session. Please check with a senior NEET.info counsellor."
    )
    return GuardResult(False, refusal, ungrounded, "blocked")
