import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RetrievalMetrics:
    mrr: float = 0.0
    recall_at_k: dict[int, float] = field(default_factory=dict)
    precision_at_k: dict[int, float] = field(default_factory=dict)
    ndcg_at_k: dict[int, float] = field(default_factory=dict)
    map: float = 0.0
    hit_rate: float = 0.0

    def dict(self) -> dict:
        return {
            "mrr": self.mrr,
            "recall_at_k": self.recall_at_k,
            "precision_at_k": self.precision_at_k,
            "ndcg_at_k": self.ndcg_at_k,
            "map": self.map,
            "hit_rate": self.hit_rate,
        }


@dataclass
class GenerationMetrics:
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    context_relevance: float = 0.0

    def dict(self) -> dict:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevance": self.answer_relevance,
            "context_relevance": self.context_relevance,
        }


class RetrievalEval:
    @staticmethod
    def mrr(retrieved: list[str], relevant: set[str]) -> float:
        for i, doc_id in enumerate(retrieved):
            if doc_id in relevant:
                return 1.0 / (i + 1)
        return 0.0

    @staticmethod
    def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
        if not relevant:
            return 0.0
        return len(set(retrieved[:k]) & relevant) / len(relevant)

    @staticmethod
    def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
        if k == 0:
            return 0.0
        return len(set(retrieved[:k]) & relevant) / k

    @staticmethod
    def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
        dcg = 0.0
        for i, doc_id in enumerate(retrieved[:k]):
            if doc_id in relevant:
                dcg += 1.0 / math.log2(i + 2)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def average_precision(retrieved: list[str], relevant: set[str]) -> float:
        if not relevant:
            return 0.0
        hits = 0
        sum_prec = 0.0
        for i, doc_id in enumerate(retrieved):
            if doc_id in relevant:
                hits += 1
                sum_prec += hits / (i + 1)
        return sum_prec / len(relevant)

    @staticmethod
    def hit_rate(retrieved: list[str], relevant: set[str]) -> float:
        return 1.0 if set(retrieved) & relevant else 0.0

    def evaluate(
        self,
        retrieved_lists: list[list[str]],
        relevant_lists: list[set[str]],
        ks: list[int] | None = None,
    ) -> RetrievalMetrics:
        if ks is None:
            ks = [1, 3, 5, 10, 20]
        if len(retrieved_lists) != len(relevant_lists):
            raise ValueError("retrieved_lists and relevant_lists must have the same length")

        n = len(retrieved_lists)
        metrics = RetrievalMetrics()

        mrr_sum = 0.0
        recall_sums = {k: 0.0 for k in ks}
        precision_sums = {k: 0.0 for k in ks}
        ndcg_sums = {k: 0.0 for k in ks}
        ap_sum = 0.0
        hr_sum = 0.0

        for retrieved, relevant in zip(retrieved_lists, relevant_lists):
            mrr_sum += self.mrr(retrieved, relevant)
            for k in ks:
                recall_sums[k] += self.recall_at_k(retrieved, relevant, k)
                precision_sums[k] += self.precision_at_k(retrieved, relevant, k)
                ndcg_sums[k] += self.ndcg_at_k(retrieved, relevant, k)
            ap_sum += self.average_precision(retrieved, relevant)
            hr_sum += self.hit_rate(retrieved, relevant)

        metrics.mrr = mrr_sum / n
        metrics.recall_at_k = {k: recall_sums[k] / n for k in ks}
        metrics.precision_at_k = {k: precision_sums[k] / n for k in ks}
        metrics.ndcg_at_k = {k: ndcg_sums[k] / n for k in ks}
        metrics.map = ap_sum / n
        metrics.hit_rate = hr_sum / n

        return metrics


class GenerationEval:
    def evaluate(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
    ) -> GenerationMetrics:
        try:
            return self._evaluate_with_ragas(questions, answers, contexts)
        except ImportError:
            return self._evaluate_heuristic(questions, answers, contexts)

    def _evaluate_with_ragas(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
    ) -> GenerationMetrics:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_relevancy

        data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
        }
        dataset = Dataset.from_dict(data)
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_relevancy],
        )
        return GenerationMetrics(
            faithfulness=float(result["faithfulness"]),
            answer_relevance=float(result["answer_relevancy"]),
            context_relevance=float(result["context_relevancy"]),
        )

    def _evaluate_heuristic(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
    ) -> GenerationMetrics:
        n = len(questions)
        faithfulness_scores = []
        answer_rel_scores = []
        context_rel_scores = []

        for q, a, ctx_list in zip(questions, answers, contexts):
            faithfulness_scores.append(self._faithfulness_heuristic(a, ctx_list))
            answer_rel_scores.append(self._answer_relevance_heuristic(q, a))
            context_rel_scores.append(self._context_relevance_heuristic(q, ctx_list))

        return GenerationMetrics(
            faithfulness=sum(faithfulness_scores) / n if n > 0 else 0.0,
            answer_relevance=sum(answer_rel_scores) / n if n > 0 else 0.0,
            context_relevance=sum(context_rel_scores) / n if n > 0 else 0.0,
        )

    @staticmethod
    def _faithfulness_heuristic(answer: str, contexts: list[str]) -> float:
        import re
        if not contexts or not answer:
            return 0.0
        context_text = " ".join(contexts).lower()
        answer_sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
        if not answer_sentences:
            return 0.0
        supported = 0
        for sentence in answer_sentences:
            words = set(re.findall(r'\b[a-z0-9]+\b', sentence.lower()))
            if not words:
                continue
            overlap = sum(1 for w in words if w in context_text)
            if overlap / len(words) > 0.3:
                supported += 1
        return supported / len(answer_sentences)

    @staticmethod
    def _answer_relevance_heuristic(question: str, answer: str) -> float:
        import re
        q_words = set(re.findall(r'\b[a-z0-9]+\b', question.lower()))
        a_words = set(re.findall(r'\b[a-z0-9]+\b', answer.lower()))
        if not q_words:
            return 0.5
        overlap = q_words & a_words
        return len(overlap) / len(q_words) if q_words else 0.5

    @staticmethod
    def _context_relevance_heuristic(question: str, contexts: list[str]) -> float:
        import re
        if not contexts:
            return 0.0
        q_words = set(re.findall(r'\b[a-z0-9]+\b', question.lower()))
        if not q_words:
            return 0.5
        combined_context = " ".join(contexts).lower()
        overlap = sum(1 for w in q_words if w in combined_context)
        return overlap / len(q_words)


class Evaluator:
    def __init__(self):
        self.retrieval = RetrievalEval()
        self.generation = GenerationEval()

    def evaluate_retrieval(
        self,
        retrieved_lists: list[list[str]],
        relevant_lists: list[set[str]],
        ks: list[int] | None = None,
    ) -> RetrievalMetrics:
        return self.retrieval.evaluate(retrieved_lists, relevant_lists, ks)

    def evaluate_generation(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
    ) -> GenerationMetrics:
        return self.generation.evaluate(questions, answers, contexts)
