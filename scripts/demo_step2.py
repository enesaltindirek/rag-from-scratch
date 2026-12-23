"""Adım 2 canlı doğrulama betiği:
1. Ollama `/api/embed` (`bge-m3`) sağlık ve boyut kontrolü.
2. Gerçek arXiv PDF'leri üzerinde SHA-256 kademeli indeksleme (`indexed` -> ikinci çağrıda `unchanged`, 0 API çağrısı).
3. Aktif tüm vektör depolarında (`numpy`, `chroma`, `faiss` ve açıksa `pgvector`) aynı sorguda `top_k=5` tutarlılık testi.
4. FAISS `IndexIDMap2` + `SparseIndexHook` üzerinde aradan doküman silme (`remove_document`) sonrası
   `int64` ID, `reconstruct` vektör eşlemesi ve arama bütünlüğü doğrulaması.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.chunker import Chunk  # noqa: E402
from src.core.embedder import OllamaEmbedder  # noqa: E402
from src.stores import (  # noqa: E402
    ChromaVectorStore,
    FaissVectorStore,
    IndexManager,
    NumpyVectorStore,
    PgVectorStore,
    is_pgvector_available,
)


class _MockSparseBM25Index:
    """Adım 3'te eklenecek gerçek BM25 indeksinin `SparseIndexHook` silme sözleşmesini doğrular."""

    def __init__(self) -> None:
        self.chunks_by_id: dict[str, Chunk] = {}

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        for ch in chunks:
            self.chunks_by_id[ch.chunk_id] = ch
        return len(chunks)

    def delete_by_doc_hash(self, doc_hash: str) -> int:
        to_del = [cid for cid, ch in self.chunks_by_id.items() if ch.doc_hash == doc_hash]
        for cid in to_del:
            del self.chunks_by_id[cid]
        return len(to_del)

    def clear(self) -> None:
        self.chunks_by_id.clear()


def _verify_faiss_id_safe_deletion(embedder: OllamaEmbedder) -> None:
    print("=== 4. FAISS IndexIDMap2 & Sparse Hook Güvenli Silme (remove_document) Testi ===")
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        docs_dir = tmp_dir / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)

        doc_a = docs_dir / "doc_A_transformer.txt"
        doc_b = docs_dir / "doc_B_to_delete.txt"
        doc_c = docs_dir / "doc_C_rag.txt"

        doc_a.write_text(
            "Multi-head self-attention allows the Transformer to jointly attend to information "
            "from different representation subspaces at different positions.",
            encoding="utf-8",
        )
        doc_b.write_text(
            "This temporary middle document discusses unrelated database sharding and will be deleted "
            "to verify FAISS IndexIDMap2 does not shift remaining vector IDs.",
            encoding="utf-8",
        )
        doc_c.write_text(
            "Retrieval-Augmented Generation combines a pre-trained seq2seq generator with a dense "
            "vector index of Wikipedia accessed via Maximum Inner Product Search.",
            encoding="utf-8",
        )

        faiss_store = FaissVectorStore(tmp_dir / "faiss_test")
        sparse_hook = _MockSparseBM25Index()
        mgr = IndexManager(
            faiss_store,
            embedder,
            manifest_dir=tmp_dir / "faiss_test",
            sparse_index=sparse_hook,
        )

        for p in (doc_a, doc_b, doc_c):
            mgr.add_document(p, allowed_root=docs_dir)

        # Silme öncesi doc_A ve doc_C'nin int64 ID ve orijinal vektörlerini kaydet
        before_ids = dict(faiss_store._chunk_id_to_int_id)
        assert faiss_store._index is not None
        vec_a_before = faiss_store._index.reconstruct(
            next(i for cid, i in before_ids.items() if faiss_store._id_to_chunk[i].source == doc_a.name)
        ).copy()
        int_id_c_before = next(
            i for cid, i in before_ids.items() if faiss_store._id_to_chunk[i].source == doc_c.name
        )
        vec_c_before = faiss_store._index.reconstruct(int_id_c_before).copy()

        q_vec_c = embedder.embed_query("How does Retrieval-Augmented Generation use a dense vector index?")
        hit_c_before = faiss_store.search(q_vec_c, top_k=1)[0]

        # Ortadaki doc_B dokümanını sil!
        rem_res = mgr.remove_document("doc_B_to_delete.txt")
        integrity = faiss_store.verify_integrity()

        # Silme sonrası int64 ID ve vektörlerin kaymadığını doğrula
        int_id_c_after = faiss_store._chunk_id_to_int_id[hit_c_before.chunk.chunk_id]
        vec_c_after = faiss_store._index.reconstruct(int_id_c_after)
        vec_a_after = faiss_store._index.reconstruct(
            next(
                i
                for i, ch in faiss_store._id_to_chunk.items()
                if ch.source == doc_a.name
            )
        )
        hit_c_after = faiss_store.search(q_vec_c, top_k=1)[0]

        assert rem_res.removed is True
        assert rem_res.deleted_vector_chunks == 1 and rem_res.deleted_sparse_chunks == 1
        assert integrity["ok"] is True
        assert int_id_c_before == int_id_c_after, "FAISS int64 ID kayması tespit edildi!"
        assert np.allclose(vec_a_before, vec_a_after, atol=1e-7), "doc_A vektörü bozuldu!"
        assert np.allclose(vec_c_before, vec_c_after, atol=1e-7), "doc_C vektörü bozuldu!"
        assert hit_c_after.chunk.source == "doc_C_rag.txt"
        assert abs(hit_c_before.score - hit_c_after.score) < 1e-6
        assert len(sparse_hook.chunks_by_id) == 2

        print(
            f"  [Silme Özeti] Silinen='{rem_res.source}' | "
            f"Vektör silinen={rem_res.deleted_vector_chunks}, Sparse(BM25) silinen={rem_res.deleted_sparse_chunks}"
        )
        print(
            f"  [FAISS Bütünlük] {integrity} | "
            f"doc_C int64 ID korundu ({int_id_c_before} -> {int_id_c_after}), "
            f"skor farkı={abs(hit_c_before.score - hit_c_after.score):.8f}"
        )


def main() -> None:
    docs_dir = PROJECT_ROOT / "data" / "docs"
    index_root = PROJECT_ROOT / "data" / "index"

    with OllamaEmbedder() as embedder:
        print("=== 1. Ollama & bge-m3 Sağlık Doğrulaması ===")
        health = embedder.check_health()
        sample_vec = embedder.embed_query("Scaled Dot-Product Attention")
        print(
            f"  [OK] Ollama ({health['base_url']}) | Model: {embedder.model} | "
            f"Vektör Boyutu: {sample_vec.shape[0]} (dtype={sample_vec.dtype})\n"
        )

        print("=== 2. SHA-256 Kademeli İndeksleme (NumPy Store) ===")
        numpy_store = NumpyVectorStore(index_root / "numpy")
        numpy_store.clear()
        numpy_mgr = IndexManager(numpy_store, embedder, manifest_dir=index_root / "numpy")
        numpy_mgr.clear_all()

        pdf_files = sorted(docs_dir.glob("*.pdf"))
        for pdf in pdf_files:
            r1 = numpy_mgr.add_document(pdf, allowed_root=docs_dir)
            print(
                f"  [1. Yükleme] {r1.source:<42} -> status={r1.status:<9} | "
                f"chunks={r1.chunk_count:3d} | embed_batches={r1.embed_batch_calls:2d} | "
                f"süre={r1.embed_elapsed_ms:7.1f} ms"
            )

        # Aynı dosyayı tekrar yükleyerek SHA-256 önbellek atlamasını doğrula
        r2 = numpy_mgr.add_document(pdf_files[0], allowed_root=docs_dir)
        print(
            f"  [2. Yükleme] {r2.source:<42} -> status={r2.status:<9} | "
            f"chunks={r2.chunk_count:3d} | embed_batches={r2.embed_batch_calls:2d} | "
            f"süre={r2.embed_elapsed_ms:7.1f} ms"
        )
        assert r2.status == "unchanged" and r2.embed_batch_calls == 0

        docs_listed = numpy_mgr.list_documents()
        print(f"  Toplam İndeksli Doküman: {len(docs_listed)}, Toplam Vektör: {numpy_store.count()}\n")

        print("=== 3. Aktif Vektör Depoları top_k=5 Tutarlılık Testi ===")
        # Aynı chunk ve normalize vektörleri Chroma ve FAISS depolarına da yükle
        all_chunks = numpy_store.get_all_chunks()
        cached_vectors = numpy_store._vectors.copy()

        chroma_store = ChromaVectorStore(index_root / "chroma")
        chroma_store.clear()
        chroma_store.upsert_chunks(all_chunks, cached_vectors)

        faiss_store = FaissVectorStore(index_root / "faiss")
        faiss_store.clear()
        faiss_store.upsert_chunks(all_chunks, cached_vectors)

        active_stores = [numpy_store, chroma_store, faiss_store]

        pg_ok, pg_msg = is_pgvector_available()
        if pg_ok:
            pg_store = PgVectorStore(dimension=int(cached_vectors.shape[1]))
            pg_store.clear()
            pg_store.upsert_chunks(all_chunks, cached_vectors)
            active_stores.append(pg_store)
            print(f"  [pgvector] AKTİF ({pg_msg})")
        else:
            print(f"  [pgvector] ATLANDI — {pg_msg}")

        query = "Why do we scale the dot products by 1/sqrt(d_k) in Scaled Dot-Product Attention?"
        q_emb = embedder.embed_query(query)
        print(f"  Sorgu: \"{query}\"\n")

        results_by_store: dict[str, list] = {}
        for st in active_stores:
            hits = st.search(q_emb, top_k=5)
            results_by_store[st.store_name] = hits
            top_summary = ", ".join(
                f"#{h.rank}:{h.chunk.source[:12]}..s.{h.chunk.page}({h.score:.4f})" for h in hits
            )
            print(f"  [{st.store_name:<8}] {top_summary}")

        # Tüm aktif depoların aynı top_k=5 chunk_id kümesini ve çok yakın skorları döndürdüğünü doğrula
        ref_ids = [h.chunk.chunk_id for h in results_by_store["numpy"]]
        ref_scores = np.array([h.score for h in results_by_store["numpy"]], dtype=np.float32)
        for name, hits in results_by_store.items():
            cur_ids = [h.chunk.chunk_id for h in hits]
            cur_scores = np.array([h.score for h in hits], dtype=np.float32)
            assert set(cur_ids) == set(ref_ids), f"{name} farklı top-5 parça döndürdü: {cur_ids} vs {ref_ids}"
            assert np.allclose(cur_scores, ref_scores, atol=1e-3), (
                f"{name} kosinüs skorları sapma gösterdi: {cur_scores} vs {ref_scores}"
            )
        print("  -> Doğrulama OK: Tüm aktif depolar aynı top_k=5 parçaları ve eşleşen kosinüs skorlarını döndürdü!\n")

        _verify_faiss_id_safe_deletion(embedder)


if __name__ == "__main__":
    main()
