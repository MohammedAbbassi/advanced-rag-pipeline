import uuid
from dataclasses import dataclass, field

from .loader import Document


@dataclass
class Chunk:
    id: str
    content: str
    doc_id: str
    metadata: dict = field(default_factory=dict)
    chunk_index: int = 0


class Chunker:
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separator: str = "\n\n",
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator

    def chunk(self, documents: list[Document]) -> list[Chunk]:
        chunks = []
        for doc in documents:
            chunks.extend(self._chunk_document(doc))
        return chunks

    def _chunk_document(self, document: Document) -> list[Chunk]:
        text = document.content
        if not text.strip():
            return []

        chunks = []
        sentences = self._split_sentences(text)

        current_chunk: list[str] = []
        current_length = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            if current_length + sentence_len <= self.chunk_size:
                current_chunk.append(sentence)
                current_length += sentence_len
            else:
                if current_chunk:
                    chunks.append(self._build_chunk(document, current_chunk, len(chunks)))

                overlap_sentences = self._get_overlap(current_chunk, current_length)
                current_chunk = list(overlap_sentences)
                current_length = sum(len(s) for s in current_chunk)
                current_chunk.append(sentence)
                current_length += sentence_len

        if current_chunk:
            chunks.append(self._build_chunk(document, current_chunk, len(chunks)))

        return chunks

    def _split_sentences(self, text: str) -> list[str]:
        import re
        if self.separator:
            paragraphs = text.split(self.separator)
            segments = []
            for para in paragraphs:
                if not para.strip():
                    continue
                sentences = re.split(r'(?<=[.!?])\s+', para.strip())
                segments.extend(s for s in sentences if s.strip())
            return segments
        return [text]

    def _get_overlap(self, chunk: list[str], chunk_length: int) -> list[str]:
        overlap = []
        overlap_len = 0
        for sentence in reversed(chunk):
            sentence_len = len(sentence)
            if overlap_len + sentence_len <= self.chunk_overlap:
                overlap.insert(0, sentence)
                overlap_len += sentence_len
            else:
                break
        return overlap

    def _build_chunk(self, document: Document, sentences: list[str], index: int) -> Chunk:
        content = self.separator.join(sentences)
        return Chunk(
            id=str(uuid.uuid4()),
            content=content,
            doc_id=document.id,
            metadata={**document.metadata, "chunk_index": index},
            chunk_index=index,
        )
