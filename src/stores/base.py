"""Ortak `BaseVectorStore` soyut arayüzü, `SearchHit` veri modeli ve L2 normalizasyon yardımcıları."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from src.core.chunker import Chunk


@dataclass(slots=True)
class SearchHit:
    """Vektör aramasından dönen tek bir eşleşme sonucu.

    `score` tüm adaptörlerde (NumPy, ChromaDB, FAISS, pgvector) **kosinüs benzerliğini**
    (`[-1.0, 1.0]`, 1.0'a yaklaştıkça daha benzer) temsil edecek şekilde standartlaştırılmıştır.
    """

    chunk: Chunk
    score: float
    rank: int


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Vektör veya matris satırlarını birim uzunluğa (`||v||_2 = 1`) normalize eder.

    Sıfır vektörlerinde sıfıra bölünmeyi (`NaN`) önlemek için payda `max(||v||_2, eps)` ile korunur.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.maximum(norms, eps)
    return (arr / safe_norms).astype(np.float32, copy=False)


def chunk_to_dict(chunk: Chunk) -> dict[str, object]:
    """`Chunk` nesnesini JSON/veritabanı saklamasına uygun sözlüğe dönüştürür."""
    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "source": chunk.source,
        "page": int(chunk.page),
        "doc_hash": chunk.doc_hash,
        "chunk_index": int(chunk.chunk_index),
        "strategy": chunk.strategy,
        "section_heading": chunk.section_heading,
        "contextual_prefix": chunk.contextual_prefix,
    }


def dict_to_chunk(data: dict[str, object]) -> Chunk:
    """Saklanan sözlükten `Chunk` nesnesini geri oluşturur."""
    return Chunk(
        chunk_id=str(data["chunk_id"]),
        text=str(data["text"]),
        source=str(data["source"]),
        page=int(data["page"]),
        doc_hash=str(data["doc_hash"]),
        chunk_index=int(data.get("chunk_index", 0)),
        strategy=str(data.get("strategy", "structural")),
        section_heading=str(data.get("section_heading", "")),
        contextual_prefix=str(data.get("contextual_prefix", "")),
    )


class BaseVectorStore(ABC):
    """Tüm vektör veritabanı adaptörlerinin (NumPy, Chroma, FAISS, pgvector) uyguladığı sözleşme."""

    @property
    @abstractmethod
    def store_name(self) -> str:
        """Aktif depo tanımlayıcısı ('numpy', 'chroma', 'faiss', 'pgvector')."""

    @abstractmethod
    def upsert_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        """Parçaları ve `(N, D)` boyutlu embedding matrisini ekler/günceller; yazılan adedi döndürür."""

    @abstractmethod
    def delete_by_doc_hash(self, doc_hash: str) -> int:
        """Belirtilen `doc_hash` değerine ait tüm parçaları siler; silinen parça sayısını döndürür."""

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchHit]:
        """En yüksek kosinüs benzerliğine sahip ilk `top_k` parçayı azalan sırada döndürür."""

    @abstractmethod
    def get_all_chunks(self) -> list[Chunk]:
        """Depodaki tüm aktif `Chunk` nesnelerini döndürür (BM25 senkronizasyonu ve denetim için)."""

    @abstractmethod
    def count(self) -> int:
        """Depodaki toplam parça (vektör) sayısını döndürür."""

    @abstractmethod
    def clear(self) -> None:
        """Depodaki tüm vektör ve metaverileri sıfırlar."""
