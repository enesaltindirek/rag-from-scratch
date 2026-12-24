"""Üst Seviye RAG Orkestrasyon Arayüzü (`RAGPipeline`).

`PLAN.md` standardına uygun olarak tüm çekirdek yetenekleri tek sınıfta toplar:
- `load`            : Dosya veya klasörden hata toleranslı metin okuma
- `chunk`           : Sabit (`fixed`) veya yapısal (`structural`) parçalama
- `build_index`     : Klasördeki tüm dokümanları kademeli (SHA-256) indeksleme
- `add_document`    : Tekil doküman ekleme / güncelleme (Vector DB + BM25 senkron)
- `remove_document` : Tekil doküman silme (Vector DB + BM25 senkron)
- `list_documents`  : İndeksli dokümanları listeleme
- `search`          : Opsiyonel Query Rewrite + Dense/BM25/Hybrid + Opsiyonel Re-ranking
- `answer`          : İki katmanlı Refusal + `[dosya, s.X]` doğrulanmış kaynaklı cevap üretimi
- `evaluate`        : Adım 5'teki değerlendirme (Hit@K, MRR, Ragas) koşucusuna giriş noktası
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from src.core.chunker import Chunk, ChunkStrategy, chunk_documents
from src.core.config import PROJECT_ROOT, Settings
from src.core.embedder import OllamaEmbedder
from src.core.generator import AnswerResult, BaseLLMBackend, RAGGenerator, create_llm_backend
from src.core.ingest import IngestResult, PageDocument, ingest_directory, ingest_file
from src.core.query_rewrite import QueryRewriteResult, rewrite_query
from src.core.reranker import BaseReranker, RerankStats, create_reranker
from src.core.retriever import BM25Index, HybridRetriever, RetrievedChunk, SearchMode
from src.core.tables import tables_in
from src.stores import (
    AddDocumentResult,
    BaseVectorStore,
    DocumentRecord,
    IndexManager,
    RemoveDocumentResult,
    create_vector_store,
)

# Bulunan tabloların kalan satırlarından bir soruya en fazla bu kadarı eklenir; önce dolan sınır geçerlidir
MAX_TABLE_CHUNKS = 12
MAX_TABLE_CHARS = 6000


class RAGPipeline:
    """Çekirdek RAG hattının (CLI, Eval, Agent ve FastAPI tarafından paylaşılan) ana cephesi."""

    def __init__(
        self,
        *,
        store_type: str | None = None,
        index_root: str | Path | None = None,
        reranker_provider: str | None = None,
        llm_provider: str | None = None,
        chunk_strategy: ChunkStrategy = "structural",
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        use_contextual: bool | None = None,
        embedder: OllamaEmbedder | None = None,
        vector_store: BaseVectorStore | None = None,
        bm25_index: BM25Index | None = None,
        llm_backend: BaseLLMBackend | None = None,
    ) -> None:
        self.settings = Settings.from_env()
        resolved_index_root = (
            Path(index_root) if index_root is not None else self.settings.index_dir
        )

        self._owns_embedder = embedder is None
        self.embedder = embedder or OllamaEmbedder()

        self.vector_store = vector_store or create_vector_store(
            store_type or self.settings.vector_store,
            index_root=resolved_index_root,
        )
        # BM25 indeksini aktif vektör deposuna paralel veya ortak dizinde tut
        self.bm25_index = bm25_index or BM25Index(resolved_index_root / "bm25")

        self.index_manager = IndexManager(
            self.vector_store,
            self.embedder,
            manifest_dir=resolved_index_root / self.vector_store.store_name,
            sparse_index=self.bm25_index,
            chunk_strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            use_contextual=use_contextual,
        )

        # Vektör deposu dolu ancak BM25 senkron değilse otomatik eşitle
        if self.vector_store.count() > 0 and self.bm25_index.count() != self.vector_store.count():
            self.bm25_index.sync_from_vector_store(self.vector_store)

        self.retriever = HybridRetriever(
            self.vector_store,
            self.bm25_index,
            self.embedder,
        )

        self._default_reranker_provider = (
            reranker_provider or self.settings.reranker_provider
        ).strip().lower()
        self._rerankers: dict[str, BaseReranker] = {}

        self._default_llm_provider = (
            llm_provider or self.settings.llm_provider
        ).strip().lower()
        self._custom_llm_backend = llm_backend

        self.last_rewrite_result: QueryRewriteResult | None = None
        self.last_rerank_stats: RerankStats | None = None

    def close(self) -> None:
        if self._owns_embedder:
            self.embedder.close()

    def __enter__(self) -> RAGPipeline:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get_reranker(self, provider: str | None = None) -> BaseReranker:
        chosen = (provider or self._default_reranker_provider).strip().lower()
        if chosen not in self._rerankers:
            self._rerankers[chosen] = create_reranker(chosen)
        return self._rerankers[chosen]

    def _get_generator(self, llm_provider: str | None = None) -> RAGGenerator:
        if self._custom_llm_backend is not None and llm_provider is None:
            return RAGGenerator(self._custom_llm_backend)
        chosen = (llm_provider or self._default_llm_provider).strip().lower()
        return RAGGenerator(create_llm_backend(chosen))

    # --- 1. Okuma & Parçalama ---

    def load(
        self,
        target_path: str | Path,
        *,
        allowed_root: str | Path | None = None,
    ) -> list[IngestResult]:
        """Tek bir dosyayı veya bir klasördeki tüm desteklenen dokümanları okur."""
        path = Path(target_path)
        if path.is_dir():
            return ingest_directory(path)
        return [ingest_file(path, allowed_root=allowed_root)]

    def chunk(
        self,
        pages: list[PageDocument],
        *,
        strategy: ChunkStrategy | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> list[Chunk]:
        """Okunan sayfaları seçilen stratejiye (`structural` veya `fixed`) göre parçalar."""
        return chunk_documents(
            pages,
            strategy=strategy or self.index_manager.chunk_strategy,
            chunk_size=chunk_size or self.index_manager.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else self.index_manager.chunk_overlap,
        )

    # --- 2. İndeks Yönetimi (SHA-256 Kademeli) ---

    def build_index(
        self,
        docs_dir: str | Path | None = None,
        *,
        force_rebuild: bool = False,
    ) -> list[AddDocumentResult]:
        """Hedef klasördeki (`varsayılan: data/docs/`) tüm dosyaları kademeli olarak indeksler."""
        target_dir = Path(docs_dir) if docs_dir is not None else (PROJECT_ROOT / "data" / "docs")
        resolved_dir = target_dir.resolve()
        if force_rebuild:
            self.index_manager.clear_all()

        if not resolved_dir.exists() or not resolved_dir.is_dir():
            return []

        results: list[AddDocumentResult] = []
        for entry in sorted(resolved_dir.iterdir()):
            if entry.is_file() and entry.name != ".gitkeep":
                results.append(
                    self.index_manager.add_document(entry, allowed_root=resolved_dir)
                )
        return results

    def add_document(
        self,
        file_path: str | Path,
        *,
        allowed_root: str | Path | None = None,
    ) -> AddDocumentResult:
        """Tek bir dokümanı SHA-256 kontrolüyle aktif Vector DB ve BM25 indeksine ekler."""
        return self.index_manager.add_document(file_path, allowed_root=allowed_root)

    def remove_document(self, identifier: str) -> RemoveDocumentResult:
        """`source` dosya adına veya `doc_hash` değerine göre dokümanı tüm indekslerden siler."""
        return self.index_manager.remove_document(identifier)

    def list_documents(self) -> list[DocumentRecord]:
        """İndeksteki mevcut dokümanların kayıtlarını döndürür."""
        return self.index_manager.list_documents()

    # --- 3. Arama & Kaynaklı Cevap ---

    def _by_position(self) -> dict[tuple[str, int], Chunk]:
        return {(c.doc_hash, c.chunk_index): c for c in self.vector_store.get_all_chunks()}

    @staticmethod
    def _table_parts(
        chunk: Chunk, table: str, by_position: dict[tuple[str, int], Chunk]
    ) -> dict[int, Chunk]:
        """Tablonun, verilen parçanın önünde ve arkasında kesintisiz süren parçaları (kendisi hariç)."""
        parts: dict[int, Chunk] = {}
        for step in (-1, 1):
            index = chunk.chunk_index + step
            while (other := by_position.get((chunk.doc_hash, index))) and table in tables_in(other.text):
                parts[index] = other
                index += step
        return parts

    def _rest_of_tables(self, chunk: Chunk, by_position: dict[tuple[str, int], Chunk]) -> list[Chunk]:
        """Parçadaki tabloların kalan parçaları; bulunan satıra en yakın olan önce gelir."""
        rest: dict[int, Chunk] = {}
        for table in sorted(tables_in(chunk.text)):
            rest |= self._table_parts(chunk, table, by_position)
        return [rest[i] for i in sorted(rest, key=lambda i: (abs(i - chunk.chunk_index), i))]

    def neighbors(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        """Her parçanın belgedeki önceki ve sonraki parçasını, sonra tablosunun kalanını döndürür."""
        by_position = self._by_position()
        positions = [(c.doc_hash, c.chunk_index + step) for c in chunks for step in (-1, 1)]
        adjacent = [by_position[p] for p in positions if p in by_position]
        return adjacent + [r for c in chunks for r in self._rest_of_tables(c, by_position)]

    def complete_tables(self, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Bir satırı bulunan tablonun kalan parçalarını, skorsuz olarak o sonucun ardına ekler.

        Arama sonuçları ve sıraları değişmez; ret kapısı yalnızca aramanın verdiği skorlara bakar.
        """
        by_position = self._by_position() if any(tables_in(h.chunk.text) for h in hits) else {}
        seen = {h.chunk.chunk_id for h in hits}
        room, chars = MAX_TABLE_CHUNKS, MAX_TABLE_CHARS
        completed: list[RetrievedChunk] = []
        for hit in hits:
            added: list[Chunk] = []
            for chunk in self._rest_of_tables(hit.chunk, by_position):
                if chunk.chunk_id in seen:
                    continue
                if not room or len(chunk.text) > chars:
                    break
                seen.add(chunk.chunk_id)
                added.append(chunk)
                room -= 1
                chars -= len(chunk.text)
            completed.append(hit)
            completed += [
                RetrievedChunk(chunk=c, rank=0, score=0.0, mode=hit.mode)
                for c in sorted(added, key=lambda c: c.chunk_index)
            ]
        return self.mark_cut_tables(completed)

    def mark_cut_tables(self, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Aramanın bulduğu ama tamamı verilmeyen tablolara, modelin göreceği bir uyarı ekler.

        Sonradan eklenen parçaların (`rank=0`) ucunda görünen başka tablolar için uyarı verilmez.
        """
        if not any(tables_in(h.chunk.text) for h in hits):
            return hits
        by_position = self._by_position()
        given = {(h.chunk.doc_hash, h.chunk.chunk_index) for h in hits}
        checked: set[tuple[str, str, int]] = set()
        marked: list[RetrievedChunk] = []
        for hit in hits:
            notes = []
            for table in sorted(tables_in(hit.chunk.text)) if hit.rank else ():
                parts = {*self._table_parts(hit.chunk, table, by_position), hit.chunk.chunk_index}
                key = (hit.chunk.doc_hash, table, min(parts))
                if key in checked:
                    continue
                checked.add(key)
                present = sum((hit.chunk.doc_hash, i) in given for i in parts)
                if present < len(parts):
                    notes.append(
                        f"UYARI: {table.capitalize()} bu bağlamda EKSİK; {len(parts)} parçasından {present} tanesi "
                        "verildi. Bütün satırları gerektiren bir sonucu (en yüksek, en düşük, toplam, sıralama) "
                        "kesin yazma; yalnızca görülen satırlara dayandığını belirt."
                    )
            marked.append(replace(hit, note=" ".join(notes)))
        return marked

    def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int | None = None,
        candidate_k: int | None = None,
        reranker_provider: str | None = None,
        use_rewrite: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Opsiyonel Query Rewriting + Dense/BM25/Hybrid Arama + Opsiyonel Re-ranking çalıştırır."""
        resolved_top_k = top_k if top_k is not None else self.settings.top_k
        chosen_rr = (reranker_provider or self._default_reranker_provider).strip().lower()
        rerank_active = chosen_rr not in {"none", "off", "false", ""}

        rw_res = rewrite_query(query, enabled=use_rewrite)
        self.last_rewrite_result = rw_res
        active_query = rw_res.search_query

        if rerank_active:
            first_stage_k = (
                candidate_k
                if candidate_k is not None
                else max(self.settings.rerank_candidate_k, resolved_top_k)
            )
            candidates = self.retriever.search(
                active_query,
                mode=mode,
                top_k=first_stage_k,
                candidate_k=max(first_stage_k * 2, 30),
            )
            reranker = self._get_reranker(chosen_rr)
            reranked, rr_stats = reranker.rerank(active_query, candidates, top_k=resolved_top_k)
            self.last_rerank_stats = rr_stats
            return reranked

        results = self.retriever.search(active_query, mode=mode, top_k=resolved_top_k)
        self.last_rerank_stats = RerankStats(
            provider="none",
            model="passthrough",
            input_candidates=len(results),
            output_top_k=len(results),
            elapsed_ms=0.0,
            applied=False,
            fallback_reason="disabled",
        )
        return results

    def answer(
        self,
        query: str,
        *,
        cite: bool = True,
        mode: SearchMode = "hybrid",
        top_k: int | None = None,
        reranker_provider: str | None = None,
        use_rewrite: bool | None = None,
        thinking_mode: str | None = None,
        llm_provider: str | None = None,
    ) -> AnswerResult:
        """Arama sonuçlarına dayanarak kaynak atıflı (`[dosya, s.X]`) cevap veya güvenli refusal üretir."""
        retrieved = self.search(
            query,
            mode=mode,
            top_k=top_k,
            reranker_provider=reranker_provider,
            use_rewrite=use_rewrite,
        )
        generator = self._get_generator(llm_provider)
        return generator.generate_answer(
            query,
            self.complete_tables(retrieved),
            cite=cite,
            thinking_mode=thinking_mode,
        )

    # --- 4. Değerlendirme Kancası (Adım 5) ---

    def evaluate(self, dataset_path: str | Path | None = None, **kwargs: object) -> dict[str, object]:
        """Adım 5'te eklenecek `eval.run_eval` modülüne üst seviye köprü."""
        try:
            from eval.run_eval import run_evaluation  # type: ignore[import-not-found]
        except ImportError as exc:
            raise NotImplementedError(
                "Değerlendirme koşucusu (eval/run_eval.py) Adım 5'te eklenecektir."
            ) from exc
        return run_evaluation(pipeline=self, dataset_path=dataset_path, **kwargs)
