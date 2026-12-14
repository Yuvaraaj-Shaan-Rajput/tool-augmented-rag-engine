"""Text ingestion, overlapping chunks and interchangeable search backends."""
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
import math
import re


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str


def chunk_text(text: str, size: int = 180, overlap: int = 30) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def load_documents(directory: Path, size: int = 180, overlap: int = 30) -> list[Chunk]:
    chunks = []
    for path in sorted(directory.rglob("*.txt")):
        source = path.relative_to(directory).as_posix()
        for i, text in enumerate(chunk_text(path.read_text(encoding="utf-8"), size, overlap)):
            chunks.append(Chunk(f"{source}#{i}", source, text))
    if not chunks:
        raise ValueError("No nonempty UTF-8 .txt documents found")
    return chunks


def tokens(text):
    return Counter(re.findall(r"\b\w+\b", text.lower()))


def cosine(a, b):
    denom = math.sqrt(sum(v*v for v in a.values()) * sum(v*v for v in b.values()))
    return sum(v*b.get(k, 0) for k, v in a.items()) / denom if denom else 0.0


def _validate_search(query, k):
    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise ValueError("Query must contain 1–4000 characters")
    if type(k) is not int or not 1 <= k <= 20:
        raise ValueError("k must be an integer from 1 to 20")


class LexicalIndex:
    """Dependency-free bag-of-words cosine baseline, not semantic embeddings."""
    def __init__(self, chunks):
        if not chunks:
            raise ValueError("Empty index")
        self.chunks = list(chunks)
        self.vectors = [tokens(c.text) for c in chunks]

    def search(self, query, k=3):
        _validate_search(query, k)
        q = tokens(query)
        scores = [(cosine(q, v), i) for i, v in enumerate(self.vectors)]
        ranked = sorted(scores, key=lambda x: (-x[0], self.chunks[x[1]].id))
        return [{**asdict(self.chunks[i]), "score": score, "metric": "lexical_cosine"}
                for score, i in ranked[:k] if score > 0]


class SemanticIndex:
    """MiniLM embeddings plus exact FAISS inner product on normalized vectors."""
    def __init__(self, chunks, model_name="sentence-transformers/all-MiniLM-L6-v2", device=None, encoder=None):
        if not chunks:
            raise ValueError("Empty index")
        import faiss
        import numpy as np
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(model_name, device=device)
        self.chunks = list(chunks)
        self.encoder = encoder
        self.np = np
        vectors = self._encode([c.text for c in chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _encode(self, texts):
        return self.np.ascontiguousarray(self.encoder.encode(texts, batch_size=64,
            convert_to_numpy=True, normalize_embeddings=True), dtype="float32")

    def search(self, query, k=3):
        _validate_search(query, k)
        scores, indices = self.index.search(self._encode([query]), min(k, len(self.chunks)))
        return [{**asdict(self.chunks[int(i)]), "score": float(s), "metric": "embedding_cosine"}
                for s, i in zip(scores[0], indices[0]) if i >= 0]
