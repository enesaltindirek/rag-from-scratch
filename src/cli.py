"""`rag-from-scratch` Sade Komut Satırı Arayüzü (CLI).

Örnek Kullanımlar:
  python -m src.cli build
  python -m src.cli list
  python -m src.cli search "1/sqrt(d_k) scaling" --mode hybrid --reranker onnx
  python -m src.cli ask "Scaled Dot-Product Attention neden 1/sqrt(d_k) ile ölçeklenir?"
  python -m src.cli ask "Sourdough ekmek tarifi nedir?"
"""

from __future__ import annotations

import argparse
import sys

from src.pipeline import RAGPipeline


def _configure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-cli",
        description="Sıfırdan Modüler RAG Komut Satırı Arayüzü (bge-m3 + Hybrid RRF + ONNX Rerank + Gemini)",
    )
    parser.add_argument(
        "--store",
        choices=["numpy", "chroma", "faiss", "pgvector"],
        default=None,
        help="Vektör veritabanı seçimi (varsayılan: .env VECTOR_STORE)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # build
    p_build = sub.add_parser("build", help="Klasördeki tüm dokümanları kademeli indeksle")
    p_build.add_argument("--dir", default=None, help="Doküman klasörü (varsayılan: data/docs)")
    p_build.add_argument("--force", action="store_true", help="Mevcut indeksi sıfırlayıp baştan kur")

    # list
    sub.add_parser("list", help="İndekslenmiş dokümanları listele")

    # add
    p_add = sub.add_parser("add", help="Tek bir dosyayı indekse ekle veya güncelle")
    p_add.add_argument("path", help="Eklenecek dosyanın yolu")

    # remove
    p_rem = sub.add_parser("remove", help="Dosya adı veya SHA-256 özetine göre dokümanı sil")
    p_rem.add_argument("identifier", help="Dosya adı (source) veya doc_hash öneki")

    # search
    p_search = sub.add_parser("search", help="LLM çağırmadan getirilen parçaları ve skorları incele")
    p_search.add_argument("query", help="Arama sorgusu")
    p_search.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p_search.add_argument("--reranker", choices=["onnx", "gemini", "none"], default=None)
    p_search.add_argument("--top-k", type=int, default=None)
    p_search.add_argument("--rewrite", action="store_true", help="Gemini Query Rewriting etkinleştir")

    # ask
    p_ask = sub.add_parser("ask", help="Kaynak atıflı ([dosya, s.X]) RAG cevabı üret")
    p_ask.add_argument("query", help="Kullanıcı sorusu")
    p_ask.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p_ask.add_argument("--reranker", choices=["onnx", "gemini", "none"], default=None)
    p_ask.add_argument("--thinking", choices=["off", "low", "default"], default=None)
    p_ask.add_argument("--llm", choices=["gemini", "openai_compat"], default=None)
    p_ask.add_argument("--top-k", type=int, default=None)
    p_ask.add_argument("--rewrite", action="store_true", help="Gemini Query Rewriting etkinleştir")
    p_ask.add_argument("--no-cite", action="store_true", help="Kaynak listesi ve atıfları gizle")

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    args = _build_parser().parse_args(argv)

    with RAGPipeline(store_type=args.store) as pipe:
        cmd = args.command

        if cmd == "build":
            results = pipe.build_index(docs_dir=args.dir, force_rebuild=args.force)
            for r in results:
                print(
                    f"[{r.status.upper():<9}] {r.source} | chunks={r.chunk_count} | "
                    f"embed_ms={r.embed_elapsed_ms:.1f}"
                )
                for w in r.warnings:
                    print(f"  Uyarı: {w}")
            return 0

        if cmd == "list":
            docs = pipe.list_documents()
            print(f"Aktif Depo: {pipe.vector_store.store_name} | Toplam Doküman: {len(docs)} | Toplam Chunk: {pipe.vector_store.count()}")
            for d in docs:
                print(
                    f"  - {d.source:<42} | sayfa={d.total_pages:2d} | chunk={d.chunk_count:3d} | "
                    f"sha256={d.doc_hash[:12]}... | tarih={d.indexed_at}"
                )
            return 0

        if cmd == "add":
            r = pipe.add_document(args.path)
            print(f"[{r.status.upper()}] {r.source} (chunks={r.chunk_count}, sha256={r.doc_hash[:12]}...)")
            for w in r.warnings:
                print(f"  Uyarı: {w}")
            return 0 if r.status != "skipped" else 1

        if cmd == "remove":
            rem = pipe.remove_document(args.identifier)
            if rem.removed:
                print(
                    f"[SİLİNDİ] {rem.source or rem.doc_hash} | "
                    f"vector_silinen={rem.deleted_vector_chunks}, bm25_silinen={rem.deleted_sparse_chunks}"
                )
                return 0
            print(f"[BULUNAMADI] '{args.identifier}' indeks içinde yer almıyor.")
            return 1

        if cmd == "search":
            use_rw = True if args.rewrite else None
            hits = pipe.search(
                args.query,
                mode=args.mode,
                top_k=args.top_k,
                reranker_provider=args.reranker,
                use_rewrite=use_rw,
            )
            if pipe.last_rewrite_result and pipe.last_rewrite_result.rewritten:
                print(f"Yeniden Yazılan Sorgu: {pipe.last_rewrite_result.search_query}")
            rr_info = pipe.last_rerank_stats
            if rr_info:
                print(
                    f"Arama Özeti: mode={args.mode} | reranker={rr_info.provider} "
                    f"(applied={rr_info.applied}, {rr_info.elapsed_ms:.1f} ms) | sonuç={len(hits)}"
                )
            for h in hits:
                snippet = h.chunk.text.replace("\n", " ")[:120]
                print(
                    f"  #{h.rank} [{h.chunk.source}, s.{h.chunk.page}] score={h.score:.4f} "
                    f"(dense={h.dense_score if h.dense_score is not None else -1:.4f}, "
                    f"bm25={h.bm25_score if h.bm25_score is not None else 0:.2f}, "
                    f"rrf={h.rrf_score if h.rrf_score is not None else 0:.4f}, "
                    f"rerank={h.rerank_score if h.rerank_score is not None else -1:.4f})"
                )
                print(f"     \"{snippet}...\"")
            return 0

        if cmd == "ask":
            use_rw = True if args.rewrite else None
            res = pipe.answer(
                args.query,
                cite=not args.no_cite,
                mode=args.mode,
                top_k=args.top_k,
                reranker_provider=args.reranker,
                use_rewrite=use_rw,
                thinking_mode=args.thinking,
                llm_provider=args.llm,
            )
            print(f"\nSoru: {res.query}\n")
            print(res.formatted_answer)
            print("\n--- Gözlemlenebilirlik (Telemetry) ---")
            if res.stats:
                st = res.stats
                print(
                    f"LLM: {st.provider}/{st.model} | thinking={st.thinking_mode} ({st.thinking_config_applied})\n"
                    f"Gecikme: {st.latency_ms:.1f} ms | Tokenlar: prompt={st.prompt_tokens}, "
                    f"cevap={st.output_tokens}, thinking={st.thinking_tokens}, toplam={st.total_tokens}"
                )
            print(
                f"Refusal: {res.refused}"
                + (f" ({res.refusal_reason})" if res.refusal_reason else "")
                + f" | Doğrulanmış Atıf: {len(res.citations)} | Elenen Uydurma Atıf: {len(res.unverified_citations)}"
            )
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
