"""
RAG Pipeline - Example Usage

Demonstrates: ingestion, hybrid search, reranking, generation, and evaluation.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline


def main():
    # 1. Initialize pipeline (uses ./config.yaml by default)
    pipeline = RAGPipeline()

    # 2. Ingest documents - create a sample doc
    sample_dir = Path("sample_docs")
    sample_dir.mkdir(exist_ok=True)

    docs = {
        "attention.txt": (
            "The Transformer architecture introduced by Vaswani et al. in 2017 "
            "revolutionized NLP. It uses self-attention mechanisms to process sequences in parallel. "
            "The key innovation is the scaled dot-product attention: Attention(Q,K,V) = softmax(QK^T/√d)V. "
            "Multi-head attention runs multiple attention layers in parallel."
        ),
        "bert.txt": (
            "BERT (Bidirectional Encoder Representations from Transformers) was introduced by Devlin et al. "
            "in 2018. It pre-trains deep bidirectional representations by masking random tokens and predicting them. "
            "BERT set new benchmarks on 11 NLP tasks and sparked the pre-train then fine-tune paradigm."
        ),
        "gpt.txt": (
            "GPT (Generative Pre-trained Transformer) by OpenAI is a decoder-only Transformer. "
            "GPT-2 showed that language models can learn tasks zero-shot. GPT-3 with 175B parameters "
            "demonstrated few-shot and zero-shot learning across diverse tasks without fine-tuning."
        ),
        "rag.txt": (
            "Retrieval-Augmented Generation (RAG) combines a retrieval system with a generative model. "
            "Instead of relying solely on parametric knowledge, RAG retrieves relevant documents from a corpus "
            "and feeds them as context to the LLM. This reduces hallucinations and allows updating knowledge without retraining."
        ),
    }

    for name, content in docs.items():
        (sample_dir / name).write_text(content, encoding="utf-8")

    print("=" * 60)
    print("RAG PIPELINE DEMO")
    print("=" * 60)

    # 3. Index documents
    num_chunks = pipeline.ingest(sample_dir)
    print(f"\n[Ingest] Indexed {num_chunks} chunks from {len(docs)} documents.\n")

    # 4. Hybrid retrieval
    query = "How does the Transformer attention mechanism work?"
    results = pipeline.retrieve(query, top_k=5)
    print(f"[Retrieval] Query: {query}")
    for r in results:
        print(f"  [{r['retriever']}] Score={r['score']:.4f} | {r['content'][:80]}...")
    print()

    # 5. Rerank
    reranked = pipeline.rerank(query, results)
    print(f"[Reranking] Top-3 after cross-encoder reranking:")
    for r in reranked[:3]:
        print(f"  Rerank Score={r['rerank_score']:.4f} | {r['content'][:80]}...")
    print()

    # 6. Full RAG answer (requires OPENAI_API_KEY or other LLM provider)
    try:
        output = pipeline.answer(query)
        print(f"[Generation] Answer:\n{output['answer']}\n")
        if output.get("usage"):
            print(f"  Usage: {output['usage']}\n")
    except (ImportError, Exception) as e:
        print(f"[Generation] Skipped (requires LLM provider setup): {e}\n")

    # 7. Evaluation - retrieval metrics with synthetic relevance judgments
    print("-" * 60)
    print("EVALUATION")
    print("-" * 60)

    eval_queries = [
        "What is self-attention?",
        "What is BERT?",
        "What does RAG stand for?",
    ]

    all_chunks = {
        doc_id: pipeline.retriever.sparse.documents[idx]
        for idx, doc_id in enumerate(pipeline.retriever.sparse.doc_ids)
    }

    relevant_sets = []
    for q in eval_queries:
        q_lower = q.lower()
        relevant_sets.append({
            doc_id for doc_id, content in all_chunks.items()
            if any(word in content.lower() for word in q_lower.split())
        })

    retrieval_metrics = pipeline.evaluate_retrieval(
        eval_queries, [list(s) for s in relevant_sets], ks=[1, 3, 5]
    )
    print("\n[Retrieval Metrics]")
    for key, val in retrieval_metrics.dict().items():
        print(f"  {key}: {val}")

    # 8. Generation metrics (heuristic fallback, no API call)
    gen_queries = ["What is attention?", "What is BERT?"]
    gen_answers = [
        "Attention is a mechanism that computes weighted sums of values based on query-key similarities.",
        "BERT is a bidirectional Transformer pre-trained on masked language modeling.",
    ]
    gen_metrics = pipeline.evaluate_generation(gen_queries, gen_answers, top_k=3)
    print("\n[Generation Metrics]")
    for key, val in gen_metrics.dict().items():
        print(f"  {key}: {val:.4f}")

    # Cleanup
    import shutil
    shutil.rmtree(sample_dir, ignore_errors=True)
    print("\nDone.")


if __name__ == "__main__":
    main()
