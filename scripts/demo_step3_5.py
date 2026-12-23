"""Adım 3.5 canlı doğrulama ve karşılaştırma betiği:

1. API anahtarı olmadan (`GEMINI_API_KEY=your_api_key_here`) `rewrite_query` ve
   `GeminiListwiseReranker` güvenli fallback davranışını çökmeden doğrular.
2. `A1` lokal saf ONNX Cross-Encoder (`jinaai/jina-reranker-v2-base-multilingual`, `model_int8.onnx`)
   modelini yükler (0 MB PyTorch, 0 MB GPU VRAM).
3. Gerçek arXiv korpusunda `Hybrid RRF (top_k=5)` ile `Hybrid RRF (top_k=15) -> ONNX Rerank (top_k=5)`
   sonuçlarını yan yana karşılaştırır:
   - Sorgu 4: Saf Türkçe Positional Encoding (RRF'te #2 kalan doğru parçanın #1'e yükselişi)
   - Sorgu 1: Adam optimizer hiperparametreleri (RRF'in #2-#3'e soktuğu zayıf eşleşmelerin temizlenmesi)
   - Sorgu 2: İki parçalı `epsilon_ls` + `1/sqrt(d_k)` sorusu
   - Sorgu 5: Türkçe + teknik terim karma BLEU sorusu
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.embedder import OllamaEmbedder  # noqa: E402
from src.core.query_rewrite import rewrite_query  # noqa: E402
from src.core.reranker import GeminiListwiseReranker, OnnxCrossEncoderReranker  # noqa: E402
from src.core.retriever import BM25Index, HybridRetriever, RetrievedChunk  # noqa: E402
from src.stores import NumpyVectorStore  # noqa: E402


def _short_source(source: str) -> str:
    if source.startswith("attention_is_all_you_need"):
        return "attention_1706"
    if source.startswith("rag_lewis_et_al"):
        return "rag_2005"
    return source[:16]


def _verify_safe_fallbacks(sample_candidates: list[RetrievedChunk]) -> None:
    print("=== 1. API Anahtarsız Güvenli Fallback Kontrolleri (Query Rewrite & Gemini Rerank) ===")
    q_sample = "Özyineleme olmadan kelime sırası nasıl modellenir?"

    qrw_off = rewrite_query(q_sample, enabled=False)
    print(
        f"  [QueryRewrite enabled=False] rewritten={qrw_off.rewritten} | "
        f"reason={qrw_off.fallback_reason} | süre={qrw_off.elapsed_ms:.2f} ms"
    )

    qrw_on = rewrite_query(q_sample, enabled=True)
    print(
        f"  [QueryRewrite enabled=True ] rewritten={qrw_on.rewritten} | "
        f"reason={qrw_on.fallback_reason} | query='{qrw_on.search_query[:48]}...'"
    )

    gem_rr = GeminiListwiseReranker()
    gem_hits, gem_stats = gem_rr.rerank(q_sample, sample_candidates, top_k=5)
    print(
        f"  [GeminiReranker fallback   ] applied={gem_stats.applied} | "
        f"reason={gem_stats.fallback_reason} | korunan_sonuç={len(gem_hits)}\n"
    )
    assert len(gem_hits) == min(5, len(sample_candidates))


def _fmt_rrf_cell(hit: RetrievedChunk | None) -> str:
    if hit is None:
        return "—"
    src = _short_source(hit.chunk.source)
    cid_tail = hit.chunk.chunk_id.split("_")[-1]
    d_r = f"D#{hit.dense_rank}" if hit.dense_rank else "D:—"
    b_r = f"B#{hit.bm25_rank}" if hit.bm25_rank else "B:—"
    return f"{src} s.{hit.chunk.page:<2} ({cid_tail:<4}) rrf={hit.score:.4f} [{d_r},{b_r}]"


def _fmt_rerank_cell(hit: RetrievedChunk | None, orig_rrf_rank_by_id: dict[str, int]) -> str:
    if hit is None:
        return "—"
    src = _short_source(hit.chunk.source)
    cid_tail = hit.chunk.chunk_id.split("_")[-1]
    prev_rank = orig_rrf_rank_by_id.get(hit.chunk.chunk_id, 0)
    delta = prev_rank - hit.rank
    if delta > 0:
        move = f"↑+{delta:<2} (RRF#{prev_rank})"
    elif delta < 0:
        move = f"↓{delta:<3} (RRF#{prev_rank})"
    else:
        move = f" =   (RRF#{prev_rank})"
    prob = hit.rerank_score if hit.rerank_score is not None else hit.score
    return f"{src} s.{hit.chunk.page:<2} ({cid_tail:<4}) p={prob:.4f} {move}"


def _print_rerank_table(
    title: str,
    query: str,
    rrf_candidates_15: list[RetrievedChunk],
    reranked_top5: list[RetrievedChunk],
    elapsed_ms: float,
) -> None:
    orig_rank_map = {h.chunk.chunk_id: h.rank for h in rrf_candidates_15}
    rrf_top5 = rrf_candidates_15[:5]

    print(f"--- {title} (ONNX Rerank top_k=15 -> 5 gecikme: {elapsed_ms:.1f} ms) ---")
    print(f"Sorgu: \"{query}\"")
    w_left = 48
    w_right = 53
    sep = "+" + "-" * 6 + "+" + "-" * (w_left + 2) + "+" + "-" * (w_right + 2) + "+"
    print(sep)
    print(
        f"| {'Rank':<4} | {'Hybrid RRF Only (top_k=5)':<{w_left}} | "
        f"{'Hybrid RRF (15) -> Jina v2 ONNX Rerank (5)':<{w_right}} |"
    )
    print(sep)
    for i in range(5):
        left = rrf_top5[i] if i < len(rrf_top5) else None
        right = reranked_top5[i] if i < len(reranked_top5) else None
        print(
            f"| #{i + 1:<3} | {_fmt_rrf_cell(left):<{w_left}} | "
            f"{_fmt_rerank_cell(right, orig_rank_map):<{w_right}} |"
        )
    print(sep)
    if reranked_top5:
        top1 = reranked_top5[0]
        preview = top1.chunk.text.replace("\n", " ")[:155]
        print(
            f"  Rerank #1 Önizleme ({_short_source(top1.chunk.source)}, s.{top1.chunk.page}, "
            f"p={top1.rerank_score:.4f}): \"{preview}...\"\n"
        )


def main() -> None:
    index_root = PROJECT_ROOT / "data" / "index"
    numpy_store = NumpyVectorStore(index_root / "numpy")
    bm25_index = BM25Index(index_root / "bm25")

    if numpy_store.count() == 0:
        raise RuntimeError("Önce Adım 2/3 indeksini oluşturun (scripts/demo_step3.py).")
    if bm25_index.count() != numpy_store.count():
        bm25_index.sync_from_vector_store(numpy_store)

    with OllamaEmbedder() as embedder:
        retriever = HybridRetriever(numpy_store, bm25_index, embedder, rrf_k=60)

        # Fallback testi için örnek 15 aday
        sample_cands = retriever.search(
            "Scaled Dot-Product Attention", mode="hybrid", top_k=15, candidate_k=30
        )
        _verify_safe_fallbacks(sample_cands)

        print("=== 2. A1 Saf ONNX Cross-Encoder Yükleme (jina-reranker-v2-base-multilingual INT8) ===")
        reranker = OnnxCrossEncoderReranker()
        t_load = time.perf_counter()
        reranker.warmup()
        load_ms = (time.perf_counter() - t_load) * 1000.0
        print(
            f"  [OK] Model hazır: {reranker.repo_id} ({reranker.onnx_file}) | "
            f"Yükleme/Warmup süresi: {load_ms:.1f} ms | GPU VRAM kullanımı: 0 MB (CPU ONNX)\n"
        )

        print("=== 3. Hybrid RRF (top-5) vs Hybrid RRF (top-15) + ONNX Cross-Encoder Rerank (top-5) ===\n")
        diagnostic_queries = [
            (
                "Sorgu 4 [Saf Türkçe Çapraz-Dil — Positional Encoding]",
                "Özyineleme ve evrişim kullanmadan dizideki kelimelerin sırası modele nasıl öğretilir?",
            ),
            (
                "Sorgu 1 [Adam Optimizer — RRF Gürültü Temizliği]",
                "Adam optimizer beta_1=0.9 beta_2=0.98 epsilon=10^-9 warmup_steps=4000",
            ),
            (
                "Sorgu 2 [İki Parçalı Teknik Soru — epsilon_ls & 1/sqrt(d_k)]",
                "What value of epsilon_ls is used during training and how does 1/sqrt(d_k) prevent small gradients?",
            ),
            (
                "Sorgu 5 [Türkçe + Teknik Terim Karma BLEU Sorusu]",
                "Transformer modelinde WMT 2014 İngilizce-Almanca çeviri görevinde kaç BLEU skoru elde edilmiştir?",
            ),
        ]

        for title, q in diagnostic_queries:
            q_rw = rewrite_query(q)  # Varsayılan kapalı veya API anahtarı yoksa güvenli passthrough
            # İlk aşama: geniş aday havuzundan top_k=15 RRF adayı çek
            candidates_15 = retriever.search(
                q_rw.search_query, mode="hybrid", top_k=15, candidate_k=30
            )
            # İkinci aşama: Cross-Encoder ile top_k=15 -> top_k=5 yeniden sırala
            reranked_5, stats = reranker.rerank(q_rw.search_query, candidates_15, top_k=5)
            _print_rerank_table(title, q, candidates_15, reranked_5, stats.elapsed_ms)


if __name__ == "__main__":
    main()
