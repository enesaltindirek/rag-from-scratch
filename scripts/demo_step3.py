"""Adım 3 canlı doğrulama ve karşılaştırma betiği:

1. Tokenizer doğrulaması (İngilizce formül/terimler: `1/sqrt(d_k)`, `BLEU`, `DPR`, `RAG-Sequence` + Türkçe `İ/ı/ş/ğ/ç/ö/ü`).
2. `FaissVectorStore` süreç yeniden başlatma (`_next_int_id` çakışmasızlık) kontrolü.
3. Gerçek `BM25Index` + `IndexManager` (`SparseIndexHook`) bağlantısı ve `remove_document` ile
   hem Vector Store hem BM25 indeksinden eşzamanlı silme doğrulaması.
4. Gerçek arXiv makaleleri üzerinde `Dense-only` vs `BM25-only` vs `Hybrid (Dense + BM25 + RRF)`
   terminal karşılaştırma tabloları (tam teknik terim/formül, hiperparametre, kavramsal İngilizce ve Türkçe sorular).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.embedder import OllamaEmbedder  # noqa: E402
from src.core.retriever import BM25Index, HybridRetriever, RetrievedChunk, tokenize_for_bm25  # noqa: E402
from src.stores import FaissVectorStore, IndexManager, NumpyVectorStore  # noqa: E402


def _verify_tokenizer_and_faiss_restart(embedder: OllamaEmbedder) -> None:
    print("=== 1. Teknik & Türkçe Duyarlı BM25 Tokenizer Kontrolü ===")
    sample_en = "Why scale by 1/sqrt(d_k) in RAG-Sequence with 28.4 BLEU and DPR?"
    sample_tr = "İndeksleme ve Işık hızında Çok Başlı Öz-Dikkat (bge-m3) ölçekleme!"
    tok_en = tokenize_for_bm25(sample_en)
    tok_tr = tokenize_for_bm25(sample_tr)
    print(f"  EN Girdi : {sample_en}")
    print(f"  EN Token : {tok_en}")
    print(f"  TR Girdi : {sample_tr}")
    print(f"  TR Token : {tok_tr}")

    assert "1/sqrt(d_k)" in tok_en and "1/sqrt" in tok_en and "d_k" in tok_en
    assert "bleu" in tok_en and "dpr" in tok_en and "rag-sequence" in tok_en and "28.4" in tok_en
    assert "indeksleme" in tok_tr and "ışık" in tok_tr and "öz-dikkat" in tok_tr and "bge-m3" in tok_tr
    print("  -> Tokenizer doğrulaması OK!\n")

    print("=== 2. FAISS Yeniden Başlatma (_next_int_id) & Gerçek BM25 Senkron Silme Testi ===")
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        docs_dir = tmp_dir / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)

        f1 = docs_dir / "doc1.txt"
        f2 = docs_dir / "doc2_temp.txt"
        f3 = docs_dir / "doc3_after_restart.txt"
        f1.write_text("Scaled Dot-Product Attention divides by sqrt(d_k) before softmax.", encoding="utf-8")
        f2.write_text("Temporary document with unique keyword ZYZZX-42 to test BM25 removal.", encoding="utf-8")
        f3.write_text("RAG-Sequence marginalizes over top-K documents retrieved via DPR.", encoding="utf-8")

        # 1. Süreç: doc1 ve doc2 ekle, doc2'yi sil (next_int_id=3 diskte saklanmalı)
        faiss_1 = FaissVectorStore(tmp_dir / "faiss")
        bm25_1 = BM25Index(tmp_dir / "bm25")
        mgr_1 = IndexManager(faiss_1, embedder, manifest_dir=tmp_dir / "faiss", sparse_index=bm25_1)
        mgr_1.add_document(f1, allowed_root=docs_dir)
        mgr_1.add_document(f2, allowed_root=docs_dir)
        assert len(bm25_1.search("ZYZZX-42", top_k=5)) == 1

        rem = mgr_1.remove_document("doc2_temp.txt")
        assert rem.deleted_vector_chunks == 1 and rem.deleted_sparse_chunks == 1
        assert len(bm25_1.search("ZYZZX-42", top_k=5)) == 0

        # 2. Süreç (Yeniden başlatma simülasyonu): Diskten geri yükle ve doc3 ekle
        faiss_2 = FaissVectorStore(tmp_dir / "faiss")
        bm25_2 = BM25Index(tmp_dir / "bm25")
        assert faiss_2._next_int_id >= 3, f"Beklenen _next_int_id >= 3, gelen: {faiss_2._next_int_id}"
        mgr_2 = IndexManager(faiss_2, embedder, manifest_dir=tmp_dir / "faiss", sparse_index=bm25_2)
        mgr_2.add_document(f3, allowed_root=docs_dir)

        integrity = faiss_2.verify_integrity()
        assert integrity["ok"] is True and faiss_2.count() == 2 and bm25_2.count() == 2
        print(
            f"  [OK] Yeniden başlatma sonrası _next_int_id={faiss_2._next_int_id} (çakışma yok) | "
            f"FAISS={faiss_2.count()} chunk, BM25={bm25_2.count()} chunk, "
            f"silinen 'ZYZZX-42' BM25 sonucu={len(bm25_2.search('ZYZZX-42'))}\n"
        )


def _short_source(source: str) -> str:
    if source.startswith("attention_is_all_you_need"):
        return "attention_1706"
    if source.startswith("rag_lewis_et_al"):
        return "rag_2005"
    return source[:16]


def _format_hit_cell(hit: RetrievedChunk | None) -> str:
    if hit is None:
        return "— (eşleşme yok)"
    src = _short_source(hit.chunk.source)
    pg = hit.chunk.page
    cid_tail = hit.chunk.chunk_id.split("_")[-1]
    if hit.mode == "dense":
        return f"{src} s.{pg:<2} ({cid_tail:<4}) cos={hit.score:.4f}"
    if hit.mode == "bm25":
        return f"{src} s.{pg:<2} ({cid_tail:<4}) bm25={hit.score:5.2f}"
    # hybrid
    d_r = f"D#{hit.dense_rank}" if hit.dense_rank else "D:—"
    b_r = f"B#{hit.bm25_rank}" if hit.bm25_rank else "B:—"
    return f"{src} s.{pg:<2} ({cid_tail:<4}) rrf={hit.score:.4f} [{d_r},{b_r}]"


def _print_comparison_table(title: str, query: str, comp: dict[str, list[RetrievedChunk]], top_k: int = 5) -> None:
    print(f"--- {title} ---")
    print(f"Sorgu: \"{query}\"")
    col_w = 43
    sep = "+" + "-" * 6 + "+" + "-" * (col_w + 2) + "+" + "-" * (col_w + 2) + "+" + "-" * (col_w + 9) + "+"
    print(sep)
    print(
        f"| {'Rank':<4} | {'Dense-Only (bge-m3 cosine)':<{col_w}} | "
        f"{'BM25-Only (Lexical Okapi)':<{col_w}} | {'Hybrid (Dense + BM25 + RRF, k=60)':<{col_w + 7}} |"
    )
    print(sep)
    for idx in range(top_k):
        d_hit = comp["dense"][idx] if idx < len(comp["dense"]) else None
        b_hit = comp["bm25"][idx] if idx < len(comp["bm25"]) else None
        h_hit = comp["hybrid"][idx] if idx < len(comp["hybrid"]) else None
        print(
            f"| #{idx + 1:<3} | {_format_hit_cell(d_hit):<{col_w}} | "
            f"{_format_hit_cell(b_hit):<{col_w}} | {_format_hit_cell(h_hit):<{col_w + 7}} |"
        )
    print(sep)

    if comp["hybrid"]:
        top1 = comp["hybrid"][0]
        snippet = top1.chunk.text.replace("\n", " ")[:155]
        print(f"  Hybrid #1 Önizleme ({_short_source(top1.chunk.source)}, s.{top1.chunk.page}): \"{snippet}...\"\n")


def main() -> None:
    docs_dir = PROJECT_ROOT / "data" / "docs"
    index_root = PROJECT_ROOT / "data" / "index"

    with OllamaEmbedder() as embedder:
        _verify_tokenizer_and_faiss_restart(embedder)

        # Ana korpus: NumPy Vector Store + Kalıcı BM25Index + IndexManager entegrasyonu
        numpy_store = NumpyVectorStore(index_root / "numpy")
        bm25_index = BM25Index(index_root / "bm25")
        manager = IndexManager(
            numpy_store,
            embedder,
            manifest_dir=index_root / "numpy",
            sparse_index=bm25_index,
        )

        for pdf in sorted(docs_dir.glob("*.pdf")):
            manager.add_document(pdf, allowed_root=docs_dir)

        # Eğer Adım 2'den kalan vektör deposu dolu ama BM25 henüz ilk kez oluşturuluyorsa senkronize et
        if bm25_index.count() != numpy_store.count():
            bm25_index.sync_from_vector_store(numpy_store)

        print(
            f"=== 3. Dense vs BM25 vs Hybrid+RRF Karşılaştırması "
            f"(Aktif Korpus: Vector={numpy_store.count()} chunk, BM25={bm25_index.count()} chunk) ===\n"
        )

        retriever = HybridRetriever(numpy_store, bm25_index, embedder, rrf_k=60)

        queries = [
            (
                "Sorgu 1 [Tam Teknik Terim & Hiperparametre]",
                "Adam optimizer beta_1=0.9 beta_2=0.98 epsilon=10^-9 warmup_steps=4000",
            ),
            (
                "Sorgu 2 [Spesifik Parametre & Sembol — epsilon_ls=0.1 / 1/sqrt(d_k)]",
                "What value of epsilon_ls is used during training and how does 1/sqrt(d_k) prevent small gradients?",
            ),
            (
                "Sorgu 3 [Kavramsal İngilizce — Tam Terim Kullanmadan]",
                "How does the model inject information about the order of tokens without recurrence or convolution?",
            ),
            (
                "Sorgu 4 [Saf Türkçe Çapraz-Dil (TR Sorgu -> EN Makale)]",
                "Özyineleme ve evrişim kullanmadan dizideki kelimelerin sırası modele nasıl öğretilir?",
            ),
            (
                "Sorgu 5 [Türkçe + Teknik Terim Karma Sorgu]",
                "Transformer modelinde WMT 2014 İngilizce-Almanca çeviri görevinde kaç BLEU skoru elde edilmiştir?",
            ),
        ]

        for title, q in queries:
            comp = retriever.compare_modes(q, top_k=5)
            _print_comparison_table(title, q, comp, top_k=5)


if __name__ == "__main__":
    main()
