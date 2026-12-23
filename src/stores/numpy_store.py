"""Saf NumPy tabanlı Vektör Deposu ve Sıfırdan Kosinüs Benzerliği (Cosine Similarity).

Matematiksel Temel:
İki vektör $\\mathbf{q}, \\mathbf{d} \\in \\mathbb{R}^D$ arasındaki kosinüs benzerliği:

    cos(q, d) = (d · q) / (||d||_2 * ||q||_2)

Her satırı önceden L2-normalize edilmiş doküman matrisi $\\hat{D} \\in \\mathbb{R}^{N \\times D}$
($||\\hat{d}_i||_2 = 1$) ve normalize sorgu vektörü $\\hat{q} \\in \\mathbb{R}^D$ ($||\\hat{q}||_2 = 1$)
için tüm korpus üzerindeki benzerlik hesabı tek bir matris-vektör iç çarpımına indirgenir:

    scores = D_hat @ q_hat    # Boyut: (N,)

Ardından `np.argsort(-scores)[:top_k]` ile en yakın komşular tam (exact) olarak bulunur.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.core.chunker import Chunk
from src.stores.base import BaseVectorStore, SearchHit, chunk_to_dict, dict_to_chunk, l2_normalize


def cosine_similarity_scores(doc_matrix: np.ndarray, query_vector: np.ndarray) -> np.ndarray:
    """Saf NumPy ile `(N, D)` doküman matrisi ve `(D,)` sorgu vektörü arasındaki kosinüs benzerliğini hesaplar."""
    if doc_matrix.size == 0:
        return np.empty((0,), dtype=np.float32)

    d_norm = l2_normalize(doc_matrix)
    q_norm = l2_normalize(query_vector.reshape(-1))
    if d_norm.shape[1] != q_norm.shape[0]:
        raise ValueError(
            f"Boyut uyuşmazlığı: doküman matrisi {d_norm.shape}, sorgu vektörü {q_norm.shape}"
        )
    return (d_norm @ q_norm).astype(np.float32, copy=False)


class NumpyVectorStore(BaseVectorStore):
    """Öğrenme odaklı, şeffaf ve diske kalıcı (`vectors.npy` + `chunks.json`) saf NumPy vektör deposu."""

    def __init__(self, persist_dir: str | Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._vectors_path = self.persist_dir / "vectors.npy"
        self._chunks_path = self.persist_dir / "chunks.json"

        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._load()

    @property
    def store_name(self) -> str:
        return "numpy"

    def _load(self) -> None:
        if not self._chunks_path.exists() or not self._vectors_path.exists():
            return
        raw_items = json.loads(self._chunks_path.read_text(encoding="utf-8"))
        chunks = [dict_to_chunk(item) for item in raw_items]
        vectors = np.load(self._vectors_path).astype(np.float32, copy=False)
        if len(chunks) == vectors.shape[0]:
            self._chunks = chunks
            self._vectors = l2_normalize(vectors) if len(chunks) > 0 else np.empty((0, 0), dtype=np.float32)

    def _save(self) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        tmp_json = self._chunks_path.with_suffix(".tmp")
        payload = [chunk_to_dict(c) for c in self._chunks]
        tmp_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_json.replace(self._chunks_path)
        np.save(self._vectors_path, self._vectors)

    def upsert_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        if not chunks:
            return 0
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(chunks):
            raise ValueError(
                f"Chunk sayısı ({len(chunks)}) ile embedding şekli ({emb.shape}) uyuşmuyor."
            )
        norm_emb = l2_normalize(emb)

        if self._vectors.size > 0 and self._vectors.shape[1] != norm_emb.shape[1]:
            raise ValueError(
                f"Mevcut indeks boyutu ({self._vectors.shape[1]}) != yeni vektör boyutu ({norm_emb.shape[1]})."
            )

        # Var olan chunk_id varsa üzerine yaz, yenileri sona ekle
        id_to_pos = {c.chunk_id: idx for idx, c in enumerate(self._chunks)}
        new_chunks: list[Chunk] = []
        new_vecs: list[np.ndarray] = []

        for chunk, vec in zip(chunks, norm_emb, strict=True):
            existing_pos = id_to_pos.get(chunk.chunk_id)
            if existing_pos is not None:
                self._chunks[existing_pos] = chunk
                self._vectors[existing_pos] = vec
            else:
                id_to_pos[chunk.chunk_id] = len(self._chunks) + len(new_chunks)
                new_chunks.append(chunk)
                new_vecs.append(vec)

        if new_chunks:
            new_mat = np.vstack(new_vecs).astype(np.float32, copy=False)
            self._vectors = (
                new_mat if self._vectors.size == 0 else np.vstack([self._vectors, new_mat])
            )
            self._chunks.extend(new_chunks)

        self._save()
        return len(chunks)

    def delete_by_doc_hash(self, doc_hash: str) -> int:
        if not self._chunks:
            return 0
        keep_indices = [i for i, c in enumerate(self._chunks) if c.doc_hash != doc_hash]
        deleted_count = len(self._chunks) - len(keep_indices)
        if deleted_count == 0:
            return 0

        if keep_indices:
            self._chunks = [self._chunks[i] for i in keep_indices]
            self._vectors = self._vectors[keep_indices]
        else:
            self._chunks = []
            self._vectors = np.empty((0, 0), dtype=np.float32)

        self._save()
        return deleted_count

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchHit]:
        if not self._chunks or self._vectors.size == 0 or top_k <= 0:
            return []

        # self._vectors zaten L2-normalize; yalnızca sorguyu normalize edip iç çarpım yapıyoruz
        q_norm = l2_normalize(np.asarray(query_embedding, dtype=np.float32).reshape(-1))
        scores = (self._vectors @ q_norm).astype(np.float32, copy=False)

        k = min(top_k, len(self._chunks))
        top_indices = np.argsort(-scores)[:k]

        return [
            SearchHit(
                chunk=self._chunks[int(idx)],
                score=float(scores[int(idx)]),
                rank=rank,
            )
            for rank, idx in enumerate(top_indices, start=1)
        ]

    def get_all_chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks = []
        self._vectors = np.empty((0, 0), dtype=np.float32)
        for p in (self._vectors_path, self._chunks_path):
            if p.exists():
                p.unlink()
