from pathlib import Path
from typing import Iterator, Optional
from dataclasses import dataclass, field

from pydantic import BaseModel


class Document(BaseModel):
    id: str = ""
    content: str
    metadata: dict = field(default_factory=dict)


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".json", ".csv", ".html"}

    def load(self, source: str | Path) -> list[Document]:
        source = Path(source)
        if source.is_dir():
            return self._load_directory(source)
        return self._load_file(source)

    def load_iter(self, source: str | Path) -> Iterator[Document]:
        source = Path(source)
        if source.is_dir():
            for path in source.rglob("*"):
                if path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                    yield from self._load_file(path)
        else:
            yield from self._load_file(source)

    def _load_directory(self, directory: Path) -> list[Document]:
        docs = []
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                docs.extend(self._load_file(path))
        return docs

    def _load_file(self, path: Path) -> list[Document]:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        extension = path.suffix.lower()
        if extension == ".txt":
            return self._load_text(path)
        elif extension == ".md":
            return self._load_text(path)
        elif extension == ".pdf":
            return self._load_pdf(path)
        elif extension == ".json":
            return self._load_json(path)
        elif extension == ".csv":
            return self._load_csv(path)
        else:
            return self._load_text(path)

    def _load_text(self, path: Path) -> list[Document]:
        content = path.read_text(encoding="utf-8")
        return [
            Document(
                id=f"{path.stem}",
                content=content,
                metadata={"source": str(path), "file_type": path.suffix},
            )
        ]

    def _load_pdf(self, path: Path) -> list[Document]:
        try:
            import pdfplumber
        except ImportError:
            raise ImportError("Install pdfplumber: pip install pdfplumber")
        docs = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(
                        Document(
                            id=f"{path.stem}_p{i+1}",
                            content=text.strip(),
                            metadata={
                                "source": str(path),
                                "page": i + 1,
                                "file_type": ".pdf",
                            },
                        )
                    )
        return docs

    def _load_json(self, path: Path) -> list[Document]:
        import json
        data = json.loads(path.read_text(encoding="utf-8"))
        docs = []
        if isinstance(data, list):
            for i, item in enumerate(data):
                content = item.get("content") or item.get("text") or str(item)
                docs.append(
                    Document(
                        id=item.get("id", f"{path.stem}_{i}"),
                        content=str(content),
                        metadata={
                            "source": str(path),
                            "index": i,
                            **{k: v for k, v in item.items() if k not in ("content", "text", "id")},
                        },
                    )
                )
        elif isinstance(data, dict):
            for key, value in data.items():
                docs.append(
                    Document(
                        id=key,
                        content=str(value),
                        metadata={"source": str(path)},
                    )
                )
        return docs

    def _load_csv(self, path: Path) -> list[Document]:
        import csv
        import io
        docs = []
        text = path.read_text(encoding="utf-8")
        reader = csv.DictReader(io.StringIO(text))
        for i, row in enumerate(reader):
            content = row.get("content") or row.get("text") or str(row)
            doc_id = row.get("id", f"{path.stem}_{i}")
            metadata = {
                "source": str(path),
                "row": i,
                **{k: v for k, v in row.items() if k not in ("content", "text", "id")},
            }
            docs.append(Document(id=doc_id, content=str(content), metadata=metadata))
        return docs
