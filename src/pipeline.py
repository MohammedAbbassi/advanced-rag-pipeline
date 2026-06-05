import yaml
from pathlib import Path
from typing import Optional

from .ingestion import DocumentLoader, Chunker
from .retrieval import DenseRetriever, SparseRetriever, HybridRetriever
from .reranking import CrossEncoderReranker
from .generation import LLMGenerator
from .evaluation import Evaluator, RetrievalMetrics, GenerationMetrics


class RAGPipeline:
    def __init__(self, config_path: str | dict | None = None):
        self.config = self._load_config(config_path)
        self.loader = DocumentLoader()
        self.chunker = Chunker(**self.config["chunking"])
        self.retriever = self._build_retriever()
        self.reranker = CrossEncoderReranker(**self.config["reranking"])
        self.generator = LLMGenerator(**self.config["generation"])
        self.evaluator = Evaluator()
        self._is_indexed = False

    def _load_config(self, config_path: str | dict | None = None) -> dict:
        if isinstance(config_path, dict):
            return config_path
        if config_path is None:
            config_path = Path(__file__).resolve().parent.parent / "config.yaml"
        with open(config_path) as f:
            return yaml.safe_load(f)

    def _build_retriever(self) -> HybridRetriever:
        dense = DenseRetriever(**self.config["embedding"])
        sparse = SparseRetriever(**self.config["sparse"])
        return HybridRetriever(
            dense_retriever=dense,
            sparse_retriever=sparse,
            **self.config["hybrid"],
        )

    def ingest(self, source: str | Path) -> int:
        documents = self.loader.load(source)
        chunks = self.chunker.chunk(documents)
        texts = [c.content for c in chunks]
        doc_ids = [c.id for c in chunks]
        metadata = [c.metadata for c in chunks]
        self.retriever.build_index(texts, doc_ids, metadata)
        self._is_indexed = True
        return len(chunks)

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        if not self._is_indexed:
            raise RuntimeError("No documents indexed. Call ingest() first.")
        k = top_k or self.config["retrieval"]["top_k"]
        return self.retriever.retrieve(query, k)

    def rerank(self, query: str, documents: list[dict]) -> list[dict]:
        rerank_k = self.config["retrieval"]["rerank_top_k"]
        return self.reranker.rerank(query, documents, top_k=rerank_k)

    def answer(self, query: str, retrieve_only: bool = False) -> dict:
        if not self._is_indexed:
            raise RuntimeError("No documents indexed. Call ingest() first.")

        results = self.retrieve(query)
        reranked = self.rerank(query, results)

        if retrieve_only:
            return {"query": query, "documents": reranked}

        generation = self.generator.generate(query, reranked)
        return {
            "query": query,
            "answer": generation.answer,
            "documents": reranked,
            "usage": generation.usage,
        }

    def evaluate_retrieval(
        self,
        queries: list[str],
        relevant_docs: list[list[str]],
        ks: list[int] | None = None,
    ) -> RetrievalMetrics:
        retrieved_lists = []
        for q in queries:
            results = self.retrieve(q, top_k=max(ks) if ks else 20)
            retrieved_lists.append([r["id"] for r in results])
        relevant_sets = [set(docs) for docs in relevant_docs]
        return self.evaluator.evaluate_retrieval(retrieved_lists, relevant_sets, ks)

    def evaluate_generation(
        self,
        queries: list[str],
        answers: list[str],
        top_k: int = 5,
    ) -> GenerationMetrics:
        contexts = []
        for q in queries:
            results = self.retrieve(q, top_k=top_k)
            reranked = self.rerank(q, results)
            contexts.append([d["content"] for d in reranked])
        return self.evaluator.evaluate_generation(queries, answers, contexts)

    def save(self, path: str):
        if hasattr(self.retriever, "dense"):
            self.retriever.dense.save(f"{path}/dense")
        import pickle
        import json
        with open(f"{path}/config.json", "w") as f:
            json.dump(self.config, f)

    def load(self, path: str):
        if hasattr(self.retriever, "dense"):
            self.retriever.dense.load(f"{path}/dense")
        self._is_indexed = True
