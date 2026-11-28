from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_gen import Document
from src.numeric_guard import GuardResult, verify_numeric_faithfulness

ROMAN_MAP: Dict[str, str] = {
    "koto": "how much",
    "taka": "inr rupees",
    "khoroch": "fee cost",
    "kharcha": "fee cost",
    "kitna": "how much",
    "kitni": "how much",
    "kitne": "how much",
    "rupaye": "inr rupees",
    "fees": "fee tuition",
    "saal": "year",
    "mein": "in",
    "ka": "of",
    "ki": "of",
    "er": "of",
    "te": "in",
    "chilo": "was",
    "hai": "is",
    "kya": "what",
    "porar": "study",
    "jonno": "for",
    "lagbe": "required",
    "daktari": "mbbs medical",
    "shotangsho": "percent",
    "up": "uttar pradesh",
}

GENERIC_WORDS = {
    "what", "is", "was", "the", "for", "in", "of", "how", "much", "and", "to",
    "when", "does", "are", "2026", "2027", "2025", "26", "27", "2026-27", "2025-26",
    "medical", "college", "fee", "fees", "bond", "penalty", "hostel", "tuition",
    "inr", "mbbs", "pg", "ug", "quota", "official", "notice", "annual", "course",
    "year", "private", "state", "rural", "service", "minimum", "required",
    "stipends", "paid", "residents", "rank", "cut", "off", "er", "ka", "ki", "te",
    "mein", "koto", "taka", "kitna", "kitni", "kitne", "kya", "hai", "khoroch",
    "kharcha", "chilo", "saal", "rupaye", "cost", "rupees", "years", "aur", "open",
}


def normalize_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9-]+", query.lower())
    expanded = list(tokens)
    for tok in tokens:
        if tok in ROMAN_MAP:
            expanded.extend(ROMAN_MAP[tok].split())
    return " ".join(expanded)


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())


@dataclass
class QAResponse:
    query: str
    answer: str
    cited_doc_ids: List[str]
    retrieved_doc_ids: List[str]
    refused: bool
    guard_result: GuardResult


class HybridRAG:
    def __init__(self, docs: List[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.doc_map: Dict[str, Document] = {d.doc_id: d for d in docs}
        self.k1 = k1
        self.b = b

        corpus_strings = [
            f"{d.title} {d.state} {d.college} {d.session_year} {d.text}" for d in docs
        ]
        self.corpus_tokens = [tokenize(s) for s in corpus_strings]
        self.doc_lens = [len(t) for t in self.corpus_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))

        self.df: Counter[str] = Counter()
        for toks in self.corpus_tokens:
            for t in set(toks):
                self.df[t] += 1
        self.n_docs = len(docs)

        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        tfidf_mat = self.vectorizer.fit_transform(corpus_strings)
        n_comp = min(24, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=max(2, n_comp), random_state=42)
        self.dense_matrix = self.svd.fit_transform(tfidf_mat)

    def _bm25_scores(self, query_tokens: List[str], indices: List[int]) -> Dict[int, float]:
        scores: Dict[int, float] = {}
        q_counts = Counter(query_tokens)
        for idx in indices:
            tf_map = Counter(self.corpus_tokens[idx])
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_counts:
                if term not in tf_map:
                    continue
                df = self.df.get(term, 0)
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                tf = tf_map[term]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                score += idf * (tf * (self.k1 + 1.0)) / max(1e-9, denom)
            scores[idx] = score
        return scores

    def retrieve(
        self,
        query: str,
        session_year: Optional[str] = "2026-27",
        top_k: int = 5,
    ) -> List[Tuple[Document, float]]:
        norm_q = normalize_query(query)
        q_tokens = tokenize(norm_q)

        if session_year:
            valid_indices = [
                i for i, d in enumerate(self.docs)
                if d.session_year in (session_year, "general")
            ]
        else:
            valid_indices = list(range(len(self.docs)))

        bm25 = self._bm25_scores(q_tokens, valid_indices)
        bm25_ranked = sorted(valid_indices, key=lambda i: bm25[i], reverse=True)

        q_vec = self.svd.transform(self.vectorizer.transform([norm_q]))
        sims = cosine_similarity(q_vec, self.dense_matrix[valid_indices])[0]
        dense_ranked = [valid_indices[pos] for pos in np.argsort(-sims)]

        # Reciprocal Rank Fusion (k=60)
        rrf: Dict[int, float] = {i: 0.0 for i in valid_indices}
        for rank, idx in enumerate(bm25_ranked):
            if bm25[idx] > 0:
                rrf[idx] += 1.0 / (60.0 + rank + 1)
        for rank, idx in enumerate(dense_ranked):
            rrf[idx] += 0.6 / (60.0 + rank + 1)

        final_ranked = sorted(valid_indices, key=lambda i: rrf[i], reverse=True)[:top_k]
        return [(self.docs[i], rrf[i]) for i in final_ranked]

    def answer(
        self,
        query: str,
        session_year: Optional[str] = "2026-27",
        top_k: int = 5,
    ) -> QAResponse:
        hits = self.retrieve(query, session_year=session_year, top_k=top_k)
        retrieved_ids = [d.doc_id for d, _ in hits]
        if not hits:
            refusal = "I do not have official documents matching this query."
            return QAResponse(query, refusal, [], retrieved_ids, True, verify_numeric_faithfulness(refusal, []))

        norm_q = normalize_query(query)
        q_toks = set(tokenize(norm_q)) - GENERIC_WORDS

        top_doc, top_score = hits[0]
        entity_toks = set(tokenize(f"{top_doc.title} {top_doc.state} {top_doc.college}")) - GENERIC_WORDS
        body_toks = set(tokenize(top_doc.text)) - GENERIC_WORDS

        if top_score < 0.012 or (len(q_toks & entity_toks) == 0 and len(q_toks & body_toks) < 2):
            refusal = (
                "I cannot answer this because no official document in the indexed "
                f"{session_year or 'all'} records covers this college or rule."
            )
            return QAResponse(query, refusal, [], retrieved_ids, True, verify_numeric_faithfulness(refusal, []))

        cited_ids = [top_doc.doc_id]
        draft = f"According to [{top_doc.doc_id}] ({top_doc.title}): {top_doc.text}"
        gr = verify_numeric_faithfulness(draft, [top_doc.text], mode="block")
        return QAResponse(
            query=query,
            answer=gr.answer,
            cited_doc_ids=cited_ids if gr.passed else [],
            retrieved_doc_ids=retrieved_ids,
            refused=not gr.passed,
            guard_result=gr,
        )
