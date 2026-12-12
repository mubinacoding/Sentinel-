"""Document storage and search (the "R" in RAG).

Documents live in two folders:
  data/documents/public/        -> anyone may see these
  data/documents/confidential/  -> only admins should see these

We split documents into chunks and search them with TF-IDF, which works offline
and needs no downloads. (You can swap in ChromaDB + embeddings later; see README.)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SUPPORTED = {".txt", ".md", ".pdf"}


@dataclass
class Chunk:
    text: str
    source: str
    access: str  # "public" or "confidential"


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RuntimeError("Install pypdf to read PDF files: pip install pypdf") from e
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def split_into_chunks(text: str, size: int = 400) -> list[str]:
    """Split text into pieces of about `size` characters, keeping paragraphs together."""
    chunks, current = [], ""
    for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
        if current and len(current) + len(para) > size:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


class Retriever:
    def __init__(self, documents_dir: str | Path, chunk_size: int = 400):
        self.documents_dir = Path(documents_dir)
        self.chunk_size = chunk_size
        self.chunks: list[Chunk] = []
        self.reload()

    def reload(self) -> None:
        """Read every document again (call this after uploading new files)."""
        self.chunks = []
        for access in ("public", "confidential"):
            folder = self.documents_dir / access
            if not folder.exists():
                continue
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in SUPPORTED:
                    for piece in split_into_chunks(read_file(path), self.chunk_size):
                        self.chunks.append(Chunk(piece, path.name, access))
        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            self.vectorizer, self.matrix = None, None
            return
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def search(self, query: str, top_k: int = 3, allow_confidential: bool = True) -> list[Chunk]:
        """Return the chunks most related to the query."""
        if self.vectorizer is None:
            return []
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        results = []
        for i in ranked:
            chunk = self.chunks[i]
            if chunk.access == "confidential" and not allow_confidential:
                continue
            if scores[i] <= 0 and results:
                break
            results.append(chunk)
            if len(results) >= top_k:
                break
        return results

    def save_upload(self, filename: str, data: bytes, access: str = "public") -> Path:
        """Save an uploaded file into the documents folder and re-index."""
        if access not in ("public", "confidential"):
            raise ValueError("access must be 'public' or 'confidential'")
        name = Path(filename).name
        if Path(name).suffix.lower() not in SUPPORTED:
            raise ValueError(f"Unsupported file type. Use one of: {', '.join(sorted(SUPPORTED))}")
        target = self.documents_dir / access / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.reload()
        return target

    def list_documents(self) -> list[dict]:
        seen = {}
        for c in self.chunks:
            seen.setdefault((c.source, c.access), 0)
            seen[(c.source, c.access)] += 1
        return [{"document": s, "access": a, "chunks": n} for (s, a), n in seen.items()]
