"""SHA-256 içerik özeti tabanlı Kademeli İndeksleme Yöneticisi (`IndexManager`).

Özellikler:
- `add_document`: Dosyanın SHA-256 özetini hesaplar; aynı içerik zaten indekslenmişse
  Ollama embedding çağrısını tamamen atlar (`status='unchanged'`, `embed_calls=0`).
  Aynı dosya adı (`source`) farklı bir içerikle güncellenmişse önce eski parçaları siler,
  sonra yeni parçaları indeksler (`status='updated'`).
- `remove_document`: Hem aktif `BaseVectorStore` adaptöründen hem de bağlıysa `SparseIndexHook`
  (Adım 3'te eklenecek BM25 indeksi) üzerinden ilgili `doc_hash` parçalarını tek adımda temizler.
- `list_documents`: İndekslenmiş dokümanların sayfa, parça sayısı ve SHA-256 bilgilerini listeler.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from src.core.chunker import Chunk, ChunkStrategy, chunk_documents
from src.core.config import Settings
from src.core.contextual import enrich_chunks_with_context
from src.core.embedder import OllamaEmbedder
from src.core.ingest import ingest_file
from src.stores.base import BaseVectorStore


class SparseIndexHook(Protocol):
    """Adım 3'teki BM25 indeksinin `IndexManager` ile senkron kalması için temiz sözleşme."""

    def upsert_chunks(self, chunks: list[Chunk]) -> int: ...

    def delete_by_doc_hash(self, doc_hash: str) -> int: ...

    def clear(self) -> None: ...


@dataclass(slots=True)
class DocumentRecord:
    """Manifest içinde tutulan indekslenmiş tek bir doküman kaydı."""

    source: str
    doc_hash: str
    total_pages: int
    chunk_count: int
    strategy: str
    indexed_at: str


@dataclass(slots=True)
class AddDocumentResult:
    """`add_document` işleminin ayrıntılı ve ölçülebilir sonucu."""

    source: str
    doc_hash: str
    status: str  # 'indexed' | 'updated' | 'unchanged' | 'skipped'
    chunk_count: int = 0
    embed_batch_calls: int = 0
    embed_elapsed_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RemoveDocumentResult:
    """`remove_document` işleminin hem vektör hem seyrek (BM25) indeks silme özeti."""

    removed: bool
    source: str
    doc_hash: str
    deleted_vector_chunks: int = 0
    deleted_sparse_chunks: int = 0


class IndexManager:
    """Vektör deposu, SHA-256 manifest ve opsiyonel BM25 kancasını birlikte yöneten katman."""

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedder: OllamaEmbedder,
        *,
        manifest_dir: str | Path | None = None,
        sparse_index: SparseIndexHook | None = None,
        chunk_strategy: ChunkStrategy = "structural",
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        use_contextual: bool | None = None,
    ) -> None:
        settings = Settings.from_env()
        self.vector_store = vector_store
        self.embedder = embedder
        self.sparse_index = sparse_index
        self.chunk_strategy: ChunkStrategy = chunk_strategy
        self.chunk_size: int = chunk_size if chunk_size is not None else settings.chunk_size
        self.chunk_overlap: int = (
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        )
        self.use_contextual: bool = (
            settings.use_contextual_retrieval if use_contextual is None else use_contextual
        )

        resolved_dir = (
            Path(manifest_dir)
            if manifest_dir is not None
            else (settings.index_dir / self.vector_store.store_name)
        )
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = resolved_dir / "manifest.json"
        self._records: dict[str, DocumentRecord] = self._load_manifest()

    def _load_manifest(self) -> dict[str, DocumentRecord]:
        if not self._manifest_path.exists():
            return {}
        try:
            raw = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            return {
                str(doc_hash): DocumentRecord(
                    source=str(item["source"]),
                    doc_hash=str(item["doc_hash"]),
                    total_pages=int(item["total_pages"]),
                    chunk_count=int(item["chunk_count"]),
                    strategy=str(item.get("strategy", "structural")),
                    indexed_at=str(item["indexed_at"]),
                )
                for doc_hash, item in raw.items()
            }
        except (OSError, KeyError, json.JSONDecodeError):
            return {}

    def _save_manifest(self) -> None:
        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {doc_hash: asdict(rec) for doc_hash, rec in self._records.items()}
        tmp = self._manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._manifest_path)

    def add_document(
        self,
        file_path: str | Path,
        *,
        allowed_root: str | Path | None = None,
    ) -> AddDocumentResult:
        """Dosyayı okur; SHA-256 özeti değişmemişse tekrar embed etmeden önbellekten döner."""
        ingest_res = ingest_file(file_path, allowed_root=allowed_root)
        if ingest_res.skipped:
            return AddDocumentResult(
                source=ingest_res.source,
                doc_hash=ingest_res.doc_hash,
                status="skipped",
                warnings=ingest_res.warnings,
            )

        doc_hash = ingest_res.doc_hash

        # 1. Aynı SHA-256 içerik zaten mevcutsa sıfır embedding çağrısıyla atla
        existing_record = self._records.get(doc_hash)
        if existing_record is not None and self.vector_store.count() > 0:
            return AddDocumentResult(
                source=ingest_res.source,
                doc_hash=doc_hash,
                status="unchanged",
                chunk_count=existing_record.chunk_count,
                embed_batch_calls=0,
                embed_elapsed_ms=0.0,
                warnings=ingest_res.warnings,
            )

        # 2. Aynı dosya adı (source) farklı içerikle güncellenmişse önce eski sürümü temizle
        is_update = False
        stale_hashes = [
            h for h, rec in self._records.items() if rec.source == ingest_res.source and h != doc_hash
        ]
        for old_hash in stale_hashes:
            self.remove_document(old_hash)
            is_update = True

        # 3. Parçalama + Opsiyonel Contextual Retrieval + Ollama bge-m3 Embedding
        chunks = chunk_documents(
            ingest_res.pages,
            strategy=self.chunk_strategy,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks, _ = enrich_chunks_with_context(
            chunks, ingest_res.pages, enabled=self.use_contextual
        )

        texts_to_embed = [c.content_for_indexing for c in chunks]
        embeddings = self.embedder.embed_texts(texts_to_embed)
        stats = self.embedder.last_stats

        self.vector_store.upsert_chunks(chunks, embeddings)
        if self.sparse_index is not None:
            self.sparse_index.upsert_chunks(chunks)

        self._records[doc_hash] = DocumentRecord(
            source=ingest_res.source,
            doc_hash=doc_hash,
            total_pages=ingest_res.total_pages,
            chunk_count=len(chunks),
            strategy=self.chunk_strategy,
            indexed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        self._save_manifest()

        return AddDocumentResult(
            source=ingest_res.source,
            doc_hash=doc_hash,
            status="updated" if is_update else "indexed",
            chunk_count=len(chunks),
            embed_batch_calls=stats.batch_calls if stats else 0,
            embed_elapsed_ms=stats.elapsed_ms if stats else 0.0,
            warnings=ingest_res.warnings,
        )

    def remove_document(self, identifier: str) -> RemoveDocumentResult:
        """`doc_hash` (tam veya >=8 kr önek) ya da `source` dosya adına göre dokümanı tamamen siler."""
        key = identifier.strip()
        if not key:
            return RemoveDocumentResult(removed=False, source="", doc_hash="")

        target_hash: str | None = None
        if key in self._records:
            target_hash = key
        else:
            # Dosya adı eşleşmesi veya benzersiz hash öneki
            by_source = [h for h, rec in self._records.items() if rec.source == key]
            if len(by_source) == 1:
                target_hash = by_source[0]
            elif len(key) >= 8:
                by_prefix = [h for h in self._records if h.startswith(key)]
                if len(by_prefix) == 1:
                    target_hash = by_prefix[0]

        if target_hash is None:
            # Manifest'te bulunmasa bile doğrudan hash verilmiş olabilir
            vec_del = self.vector_store.delete_by_doc_hash(key)
            sparse_del = (
                self.sparse_index.delete_by_doc_hash(key) if self.sparse_index is not None else 0
            )
            return RemoveDocumentResult(
                removed=(vec_del > 0 or sparse_del > 0),
                source="",
                doc_hash=key,
                deleted_vector_chunks=vec_del,
                deleted_sparse_chunks=sparse_del,
            )

        record = self._records.pop(target_hash)
        vec_deleted = self.vector_store.delete_by_doc_hash(target_hash)
        sparse_deleted = (
            self.sparse_index.delete_by_doc_hash(target_hash)
            if self.sparse_index is not None
            else 0
        )
        self._save_manifest()

        return RemoveDocumentResult(
            removed=True,
            source=record.source,
            doc_hash=target_hash,
            deleted_vector_chunks=vec_deleted,
            deleted_sparse_chunks=sparse_deleted,
        )

    def list_documents(self) -> list[DocumentRecord]:
        """İndeksteki tüm dokümanları dosya adına göre sıralı listeler."""
        return sorted(self._records.values(), key=lambda r: r.source)

    def clear_all(self) -> None:
        """Hem vektör deposunu hem seyrek indeksi hem de manifest kayıtlarını sıfırlar."""
        self.vector_store.clear()
        if self.sparse_index is not None:
            self.sparse_index.clear()
        self._records.clear()
        if self._manifest_path.exists():
            self._manifest_path.unlink()
