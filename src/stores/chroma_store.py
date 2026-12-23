"""ChromaDB kalıcı yerel vektör deposu adaptörü (`PersistentClient` + Cosine Space).

Teknik Detay:
ChromaDB'de `metadata={"hnsw:space": "cosine"}` seçildiğinde sorgu sonucunda dönen `distance`
değeri **kosinüs uzaklığıdır** (`distance = 1.0 - cosine_similarity`).
Diğer tüm depolarla (NumPy, FAISS, pgvector) birebir aynı ölçeği üretmek için
benzerlik skoru `score = 1.0 - distance` olarak dönüştürülür.
"""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
import numpy as np

from src.core.chunker import Chunk
from src.stores.base import BaseVectorStore, SearchHit, l2_normalize

_CHROMA_BATCH_LIMIT: int = 500


class ChromaVectorStore(BaseVectorStore):
    """Yerel diske kalıcı (`PersistentClient`) ChromaDB adaptörü."""

    def __init__(
        self,
        persist_dir: str | Path,
        *,
        collection_name: str = "rag_chunks",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._get_or_create_collection()

    @property
    def store_name(self) -> str:
        return "chroma"

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        if not chunks:
            return 0
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(chunks):
            raise ValueError(
                f"Chunk sayısı ({len(chunks)}) ile embedding şekli ({emb.shape}) uyuşmuyor."
            )
        norm_emb = l2_normalize(emb)

        for start in range(0, len(chunks), _CHROMA_BATCH_LIMIT):
            batch_chunks = chunks[start : start + _CHROMA_BATCH_LIMIT]
            batch_vecs = norm_emb[start : start + _CHROMA_BATCH_LIMIT].tolist()
            ids = [c.chunk_id for c in batch_chunks]
            docs = [c.text for c in batch_chunks]
            metas = [
                {
                    "source": c.source,
                    "page": int(c.page),
                    "doc_hash": c.doc_hash,
                    "chunk_index": int(c.chunk_index),
                    "strategy": c.strategy,
                    "section_heading": c.section_heading,
                    "contextual_prefix": c.contextual_prefix,
                }
                for c in batch_chunks
            ]
            self._collection.upsert(
                ids=ids,
                embeddings=batch_vecs,
                documents=docs,
                metadatas=metas,
            )

        return len(chunks)

    def delete_by_doc_hash(self, doc_hash: str) -> int:
        existing = self._collection.get(where={"doc_hash": doc_hash}, include=[])
        matched_ids = list(existing.get("ids") or [])
        if not matched_ids:
            return 0
        self._collection.delete(ids=matched_ids)
        return len(matched_ids)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchHit]:
        total = self._collection.count()
        if total == 0 or top_k <= 0:
            return []

        k = min(top_k, total)
        q_norm = l2_normalize(np.asarray(query_embedding, dtype=np.float32).reshape(-1)).tolist()
        res = self._collection.query(
            query_embeddings=[q_norm],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (res.get("ids") or [[]])[0]
        docs_list = (res.get("documents") or [[]])[0]
        metas_list = (res.get("metadatas") or [[]])[0]
        dists_list = (res.get("distances") or [[]])[0]

        hits: list[SearchHit] = []
        for rank, (cid, doc_text, meta, dist) in enumerate(
            zip(ids_list, docs_list, metas_list, dists_list, strict=True), start=1
        ):
            meta_dict = meta or {}
            chunk = Chunk(
                chunk_id=str(cid),
                text=str(doc_text or ""),
                source=str(meta_dict.get("source", "")),
                page=int(meta_dict.get("page", 1)),
                doc_hash=str(meta_dict.get("doc_hash", "")),
                chunk_index=int(meta_dict.get("chunk_index", 0)),
                strategy=str(meta_dict.get("strategy", "structural")),
                section_heading=str(meta_dict.get("section_heading", "")),
                contextual_prefix=str(meta_dict.get("contextual_prefix", "")),
            )
            hits.append(SearchHit(chunk=chunk, score=float(1.0 - float(dist)), rank=rank))
        return hits

    def get_all_chunks(self) -> list[Chunk]:
        if self._collection.count() == 0:
            return []
        res = self._collection.get(include=["documents", "metadatas"])
        ids_list = res.get("ids") or []
        docs_list = res.get("documents") or []
        metas_list = res.get("metadatas") or []

        chunks: list[Chunk] = []
        for cid, doc_text, meta in zip(ids_list, docs_list, metas_list, strict=True):
            meta_dict = meta or {}
            chunks.append(
                Chunk(
                    chunk_id=str(cid),
                    text=str(doc_text or ""),
                    source=str(meta_dict.get("source", "")),
                    page=int(meta_dict.get("page", 1)),
                    doc_hash=str(meta_dict.get("doc_hash", "")),
                    chunk_index=int(meta_dict.get("chunk_index", 0)),
                    strategy=str(meta_dict.get("strategy", "structural")),
                    section_heading=str(meta_dict.get("section_heading", "")),
                    contextual_prefix=str(meta_dict.get("contextual_prefix", "")),
                )
            )
        return chunks

    def count(self) -> int:
        return int(self._collection.count())

    def clear(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._get_or_create_collection()
