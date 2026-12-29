"""RAG retriever for the Blue Team: embeddings + Qdrant vector database.

College notes from data/college/*.md are chunked, embedded with fastembed
(local model, no API key) and stored in an in-memory Qdrant collection. A
student question is embedded the same way and the closest chunks are sent to
the Blue Team model as context.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "college"
COLLECTION = "college_notes"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True)
class Chunk:
    source: str
    text: str


def load_chunks(data_dir: Path = DATA_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(data_dir.glob("*.md")):
        for block in path.read_text(encoding="utf-8").split("\n\n"):
            block = block.strip()
            if block:
                chunks.append(Chunk(path.name, block))
    return chunks


def default_embedder() -> Callable[[list[str]], list[list[float]]]:
    from fastembed import TextEmbedding

    model = TextEmbedding(EMBED_MODEL)
    return lambda texts: [list(map(float, v)) for v in model.embed(texts)]


class Retriever:
    """Stores college notes in Qdrant and finds the nearest chunks for a query."""

    def __init__(self, data_dir: Path = DATA_DIR, embed_fn=None) -> None:
        self.chunks = load_chunks(data_dir)
        self._embed_fn = embed_fn
        self._embed = None
        self._client = None

    def _ensure_ready(self) -> None:
        if self._client is not None:
            return
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams

        if self._embed_fn is None:
            self._embed_fn = default_embedder()
        self._embed = self._embed_fn

        vectors = self._embed([c.text for c in self.chunks])
        dim = len(vectors[0])
        client = QdrantClient(":memory:")
        client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        client.upsert(
            COLLECTION,
            points=[
                PointStruct(
                    id=i,
                    vector=v,
                    payload={"source": c.source, "text": c.text},
                )
                for i, (c, v) in enumerate(zip(self.chunks, vectors))
            ],
        )
        self._client = client

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        self._ensure_ready()
        vector = [float(x) for x in self._embed([query])[0]]
        hits = self._client.query_points(COLLECTION, query=vector, limit=k).points
        return [Chunk(p.payload["source"], p.payload["text"]) for p in hits]

    def context_for(self, query: str) -> str:
        hits = self.search(query)
        if not hits:
            return "No college notes matched this question."
        return "\n\n".join(f"[{c.source}] {c.text}" for c in hits)
