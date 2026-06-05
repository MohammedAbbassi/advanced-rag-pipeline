import numpy as np
from typing import Optional

from sentence_transformers import SentenceTransformer
import faiss


class DenseRetriever:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        normalize: bool = True,
    ):
        self.model = SentenceTransformer(model_name, device=device)
        self.device = device
        self.normalize = normalize
        self.index: Optional[faiss.Index] = None
        self.documents: list[str] = []
        self.doc_ids: list[str] = []
        self.metadata: list[dict] = []
        self.embedding_dim: int = self.model.get_embedding_dimension()

    def build_index(self, texts: list[str], doc_ids: list[str], metadata: list[dict] | None = None):
        self.documents = texts
        self.doc_ids = doc_ids
        self.metadata = metadata or [{} for _ in texts]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=self.normalize,
        )

        if self.normalize:
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        else:
            self.index = faiss.IndexFlatL2(self.embedding_dim)

        self.index.add(embeddings.astype(np.float32))

    def retrieve(self, query: str, k: int = 10) -> list[dict]:
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        ).astype(np.float32)

        scores, indices = self.index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            results.append({
                "id": self.doc_ids[idx],
                "content": self.documents[idx],
                "metadata": self.metadata[idx],
                "score": float(score),
                "retriever": "dense",
            })

        return results

    def save(self, path: str):
        import pickle
        faiss.write_index(self.index, f"{path}.faiss")
        with open(f"{path}.meta.pkl", "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "doc_ids": self.doc_ids,
                "metadata": self.metadata,
            }, f)

    def load(self, path: str):
        import pickle
        self.index = faiss.read_index(f"{path}.faiss")
        with open(f"{path}.meta.pkl", "rb") as f:
            data = pickle.load(f)
        self.documents = data["documents"]
        self.doc_ids = data["doc_ids"]
        self.metadata = data["metadata"]
