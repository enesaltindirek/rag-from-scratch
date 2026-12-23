"""Ortak `BaseVectorStore` arayüzü, vektör deposu fabrikası ve kademeli indeksleme ihracı."""

from __future__ import annotations

from pathlib import Path

from src.core.config import Settings
from src.stores.base import BaseVectorStore, SearchHit, l2_normalize
from src.stores.chroma_store import ChromaVectorStore
from src.stores.faiss_store import FaissVectorStore
from src.stores.indexer import (
    AddDocumentResult,
    DocumentRecord,
    IndexManager,
    RemoveDocumentResult,
    SparseIndexHook,
)
from src.stores.numpy_store import NumpyVectorStore, cosine_similarity_scores
from src.stores.pgvector_store import PgVectorStore, PgVectorUnavailableError, is_pgvector_available


def create_vector_store(
    store_type: str | None = None,
    *,
    index_root: str | Path | None = None,
    pgvector_dsn: str | None = None,
    dimension: int = 1024,
) -> BaseVectorStore:
    """`VECTOR_STORE` (`numpy` | `chroma` | `faiss` | `pgvector`) ayarına göre ilgili adaptörü oluşturur."""
    settings = Settings.from_env()
    chosen = (store_type or settings.vector_store).strip().lower()
    base_dir = Path(index_root) if index_root is not None else settings.index_dir

    if chosen == "numpy":
        return NumpyVectorStore(base_dir / "numpy")
    if chosen == "chroma":
        return ChromaVectorStore(base_dir / "chroma")
    if chosen == "faiss":
        return FaissVectorStore(base_dir / "faiss")
    if chosen == "pgvector":
        return PgVectorStore(dsn=pgvector_dsn or settings.pgvector_dsn, dimension=dimension)

    raise ValueError(
        f"Desteklenmeyen VECTOR_STORE değeri: {chosen!r}. "
        "Geçerli seçenekler: 'numpy', 'chroma', 'faiss', 'pgvector'."
    )


__all__ = [
    "AddDocumentResult",
    "BaseVectorStore",
    "ChromaVectorStore",
    "DocumentRecord",
    "FaissVectorStore",
    "IndexManager",
    "NumpyVectorStore",
    "PgVectorStore",
    "PgVectorUnavailableError",
    "RemoveDocumentResult",
    "SearchHit",
    "SparseIndexHook",
    "cosine_similarity_scores",
    "create_vector_store",
    "is_pgvector_available",
    "l2_normalize",
]
