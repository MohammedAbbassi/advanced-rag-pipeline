from typing import Optional

from .dense import DenseRetriever
from .sparse import SparseRetriever


class ReciprocalRankFusion:
    def __init__(self, k: int = 60):
        self.k = k

    def fuse(self, *ranked_lists: list[dict], weights: list[float] | None = None) -> list[dict]:
        if weights is None:
            weights = [1.0 / len(ranked_lists)] * len(ranked_lists)

        scores: dict[str, float] = {}
        results_map: dict[str, dict] = {}

        for ranked_list, weight in zip(ranked_lists, weights):
            for rank, item in enumerate(ranked_list):
                item_id = item["id"]
                rrf_score = weight * (1.0 / (self.k + rank + 1))
                scores[item_id] = scores.get(item_id, 0.0) + rrf_score
                if item_id not in results_map:
                    results_map[item_id] = item

        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        results = []
        for item_id in sorted_ids:
            result = dict(results_map[item_id])
            result["score"] = scores[item_id]
            result["retriever"] = "hybrid"
            results.append(result)

        return results


class HybridRetriever:
    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        rrf_k: int = 60,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
    ):
        self.dense = dense_retriever
        self.sparse = sparse_retriever
        self.fusion = ReciprocalRankFusion(k=rrf_k)
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def build_index(self, texts: list[str], doc_ids: list[str], metadata: list[dict] | None = None):
        self.dense.build_index(texts, doc_ids, metadata)
        self.sparse.build_index(texts, doc_ids, metadata)

    def retrieve(self, query: str, k: int = 10) -> list[dict]:
        dense_results = self.dense.retrieve(query, k)
        sparse_results = self.sparse.retrieve(query, k)

        fused = self.fusion.fuse(
            dense_results,
            sparse_results,
            weights=[self.dense_weight, self.sparse_weight],
        )

        return fused[:k]
