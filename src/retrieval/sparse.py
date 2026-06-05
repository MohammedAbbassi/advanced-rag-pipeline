import math
import re
from collections import Counter
from typing import Optional


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: list[list[str]] = []
        self.doc_ids: list[str] = []
        self.documents: list[str] = []
        self.metadata: list[dict] = []
        self.avg_doc_length: float = 0.0
        self.doc_frequencies: list[Counter] = []
        self.idf: dict[str, float] = {}
        self.vocabulary: set[str] = set()

    def build_index(self, texts: list[str], doc_ids: list[str], metadata: list[dict] | None = None):
        self.documents = texts
        self.doc_ids = doc_ids
        self.metadata = metadata or [{} for _ in texts]
        self.corpus = [self._tokenize(t) for t in texts]
        self.avg_doc_length = sum(len(tokens) for tokens in self.corpus) / max(len(self.corpus), 1)
        self.doc_frequencies = [Counter(tokens) for tokens in self.corpus]
        self.vocabulary = set()
        for tokens in self.corpus:
            self.vocabulary.update(tokens)
        N = len(self.corpus)
        self.idf = {}
        for term in self.vocabulary:
            df = sum(1 for tokens in self.corpus if term in tokens)
            self.idf[term] = math.log(1 + (N - df + 0.5) / (df + 0.5))

    def retrieve(self, query: str, k: int = 10) -> list[dict]:
        query_tokens = self._tokenize(query)
        scores = [self._score_document(query_tokens, i) for i in range(len(self.corpus))]

        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:k]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            results.append({
                "id": self.doc_ids[idx],
                "content": self.documents[idx],
                "metadata": self.metadata[idx],
                "score": float(scores[idx]),
                "retriever": "sparse",
            })

        return results

    def _score_document(self, query_tokens: list[str], doc_idx: int) -> float:
        doc_tokens = self.corpus[doc_idx]
        doc_len = len(doc_tokens)
        doc_freq = self.doc_frequencies[doc_idx]
        score = 0.0
        for term in set(query_tokens):
            if term not in self.idf:
                continue
            tf = doc_freq.get(term, 0)
            if tf == 0:
                continue
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_length)
            score += self.idf[term] * numerator / denominator
        return score

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        text = text.lower()
        tokens = re.findall(r'\b[a-z0-9]+\b', text)
        return tokens


class SparseRetriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.bm25 = BM25(k1=k1, b=b)

    def build_index(self, texts: list[str], doc_ids: list[str], metadata: list[dict] | None = None):
        self.bm25.build_index(texts, doc_ids, metadata)

    def retrieve(self, query: str, k: int = 10) -> list[dict]:
        return self.bm25.retrieve(query, k)

    @property
    def doc_ids(self) -> list[str]:
        return self.bm25.doc_ids

    @property
    def documents(self) -> list[str]:
        return self.bm25.documents
