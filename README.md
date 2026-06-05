# RAG Pipeline

Production-grade Retrieval-Augmented Generation pipeline with hybrid search, cross-encoder reranking, and evaluation metrics.

## Features

- **Hybrid Search** — Dense (sentence-transformers + FAISS) + Sparse (BM25) fused via Reciprocal Rank Fusion (RRF)
- **Reranking** — Cross-encoder model for precision re-scoring of top candidates
- **Generation** — Pluggable LLM providers: OpenAI, Anthropic, Ollama
- **Evaluation** — MRR, Recall@k, Precision@k, NDCG@k, MAP, Hit Rate + faithfulness/answer relevance/context relevance
- **Document Ingestion** — Loads `.txt`, `.md`, `.pdf`, `.json`, `.csv` with sentence-aware chunking
- **Config-driven** — All settings in `config.yaml`, overridable at runtime

## Quick Start

```bash
pip install sentence-transformers faiss-cpu rank-bm25 numpy pydantic pydantic-settings pyyaml tiktoken
```

```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.ingest("path/to/documents")
result = pipeline.answer("What is attention?")
print(result["answer"])
```

## Configuration

Edit `config.yaml`:

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `embedding` | `model_name` | `all-MiniLM-L6-v2` | Dense encoder |
| `sparse` | `k1`, `b` | `1.5`, `0.75` | BM25 parameters |
| `hybrid` | `rrf_k` | `60` | RRF constant |
| `hybrid` | `dense_weight` | `0.5` | Dense fusion weight |
| `hybrid` | `sparse_weight` | `0.5` | Sparse fusion weight |
| `reranking` | `model_name` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder |
| `chunking` | `chunk_size` | `512` | Chunk size (chars) |
| `chunking` | `chunk_overlap` | `64` | Overlap between chunks |
| `generation` | `provider` | `openai` | LLM provider |

## Usage

### Ingest documents

```python
pipeline.ingest("docs/")         # directory
pipeline.ingest("doc.txt")       # single file
```

### Retrieve + Rerank

```python
results = pipeline.retrieve("query", top_k=20)
reranked = pipeline.rerank("query", results)
```

### Full RAG answer

```python
output = pipeline.answer("query")
# output["answer"], output["documents"], output["usage"]
```

### Evaluation

```python
# Retrieval metrics
metrics = pipeline.evaluate_retrieval(
    queries=["q1", "q2"],
    relevant_docs=[["doc_id_1"], ["doc_id_2"]],
    ks=[1, 3, 5],
)
print(metrics.dict())

# Generation metrics (heuristic fallback, uses ragas if installed)
metrics = pipeline.evaluate_generation(
    queries=["q1", "q2"],
    answers=["a1", "a2"],
    top_k=5,
)
```

## Project Structure

```
src/
├── ingestion/          # Document loading and chunking
│   ├── loader.py       # Multi-format document loader
│   └── chunker.py      # Sentence-aware text chunker
├── retrieval/          # Search backends
│   ├── dense.py        # Sentence-transformers + FAISS
│   ├── sparse.py       # BM25 implementation
│   └── hybrid.py       # RRF fusion
├── reranking/          # Cross-encoder reranker
│   └── cross_encoder.py
├── generation/         # LLM generation
│   └── llm.py          # OpenAI / Anthropic / Ollama
├── evaluation/         # Metrics
│   └── metrics.py      # MRR, NDCG, MAP, recall, precision, faithfulness, etc.
└── pipeline.py         # RAGPipeline orchestrator
```

## Dependencies

| Package | Purpose |
|---------|---------|
| `sentence-transformers` | Dense embeddings & cross-encoder |
| `faiss-cpu` | Vector similarity search |
| `rank-bm25` | BM25 sparse retrieval |
| `openai` (optional) | OpenAI LLM |
| `anthropic` (optional) | Anthropic LLM |
| `ragas` (optional) | LLM-based eval metrics |
