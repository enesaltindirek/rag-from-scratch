"""Adım 1 canlı doğrulama ve karşılaştırma betiği.

1. `data/docs/` altındaki gerçek arXiv PDF'lerini + geçici `.docx`, `.md`, `.txt`, `.csv` örneklerini okur.
2. Güvenlik ve hata toleransı senaryolarını (path traversal, desteklenmeyen uzantı,
   boyut aşımı, boş/taranmış metinsiz PDF) çökmeden test eder.
3. Sabit (`fixed`) vs Yapısal (`structural`, size=512, overlap=64) chunking farkını gösterir.
4. Contextual Retrieval kapalı vs açık (soğuk ve sıcak önbellek) maliyet/hız tablosunu hesaplar.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf  # noqa: E402
from docx import Document  # noqa: E402

from src.core.chunker import chunk_documents  # noqa: E402
from src.core.contextual import enrich_chunks_with_context, estimate_contextual_cost  # noqa: E402
from src.core.ingest import ingest_directory, ingest_file  # noqa: E402


def _run_multiformat_and_edge_checks() -> None:
    docs_dir = PROJECT_ROOT / "data" / "docs"

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        # Çoklu format doğrulaması (.docx, .md, .txt, .csv)
        print("=== 2. Ek Format Doğrulaması (.docx, .md, .txt, .csv) ===")
        docx_path = tmp_dir / "sample_notes.docx"
        doc = Document()
        doc.add_heading("RAG Mimari Özeti", level=1)
        doc.add_paragraph("Hybrid search hem yoğun (dense) hem seyrek (BM25) aramayı RRF ile birleştirir.")
        doc.save(str(docx_path))

        md_path = tmp_dir / "readme_test.md"
        md_path.write_text("# Başlık\n\nBu bir Markdown doğrulama paragrafıdır.", encoding="utf-8")

        txt_path = tmp_dir / "plain_note.txt"
        txt_path.write_text("Saf metin dosyası Türkçe karakter testi: ğüşıöç ĞÜŞİÖÇ.", encoding="utf-8")

        csv_path = tmp_dir / "metrics.csv"
        csv_path.write_text("model,hit_at_5,mrr\nbge-m3,0.92,0.84\n", encoding="utf-8")

        for sample_file in (docx_path, md_path, txt_path, csv_path):
            r = ingest_file(sample_file, allowed_root=tmp_dir)
            assert not r.skipped and r.pages, f"Okuma başarısız: {sample_file}"
            preview = r.pages[0].text.replace("\n", " | ")[:75]
            print(f"  [OK] {r.source:<18} -> {r.total_chars:3d} kr | Önizleme: {preview}")
        print()

        print("=== 3. Güvenlik & Hata Toleransı Kontrolleri (Çökmeden Uyarı Testi) ===")
        # (a) Path traversal denemesi
        traversal_res = ingest_file(docs_dir / ".." / ".env", allowed_root=docs_dir)
        print(f"  [Path Traversal]  skipped={traversal_res.skipped}, code={traversal_res.error_code}")
        print(f"                    uyarı={traversal_res.warnings[0]}")

        # (b) Desteklenmeyen format (.exe)
        bad_ext = tmp_dir / "malware.exe"
        bad_ext.write_bytes(b"MZ-fake")
        ext_res = ingest_file(bad_ext, allowed_root=tmp_dir)
        print(f"  [Geçersiz Format] skipped={ext_res.skipped}, code={ext_res.error_code}")
        print(f"                    uyarı={ext_res.warnings[0]}")

        # (c) Boyut sınırı aşımı (0.002 MB limit ile 5 KB dosya testi)
        big_txt = tmp_dir / "oversized.txt"
        big_txt.write_text("A" * 5120, encoding="utf-8")
        size_res = ingest_file(big_txt, allowed_root=tmp_dir, max_file_size_mb=0.002)
        print(f"  [Boyut Aşımı]     skipped={size_res.skipped}, code={size_res.error_code}")
        print(f"                    uyarı={size_res.warnings[0]}")

        # (d) Taranmış / metin katmanı olmayan 2 sayfalık boş PDF
        scanned_pdf = tmp_dir / "scanned_no_ocr.pdf"
        with pymupdf.open() as blank_doc:
            blank_doc.new_page()
            blank_doc.new_page()
            blank_doc.save(scanned_pdf)
        scan_res = ingest_file(scanned_pdf, allowed_root=tmp_dir)
        print(f"  [Metinsiz PDF]    skipped={scan_res.skipped}, code={scan_res.error_code}")
        print(f"                    uyarı={scan_res.warnings[0]}\n")


def main() -> None:
    docs_dir = PROJECT_ROOT / "data" / "docs"
    print("=== 1. data/docs/ Gerçek arXiv PDF Okuma (Ingest) ===")
    results = ingest_directory(docs_dir)
    all_pages = []
    for res in results:
        status = "ATLANDI" if res.skipped else "OK"
        print(
            f"  [{status}] {res.source}\n"
            f"       Sayfa: {len(res.pages)}/{res.total_pages} | "
            f"Karakter: {res.total_chars:,} | SHA-256: {res.doc_hash[:16]}..."
        )
        for w in res.warnings:
            print(f"       Uyarı: {w}")
        all_pages.extend(res.pages)
    print()

    _run_multiformat_and_edge_checks()

    print("=== 4. Chunking Karşılaştırması (size=512, overlap=64) ===")
    fixed_chunks = chunk_documents(all_pages, strategy="fixed", chunk_size=512, chunk_overlap=64)
    struct_chunks = chunk_documents(
        all_pages, strategy="structural", chunk_size=512, chunk_overlap=64
    )

    def _clean_sentence_end_ratio(chunks_list: list) -> float:
        if not chunks_list:
            return 0.0
        clean = sum(1 for c in chunks_list if c.text and c.text[-1] in ".!?:)]\"'")
        return (clean / len(chunks_list)) * 100.0

    print(
        f"  Fixed      -> Parça: {len(fixed_chunks):3d} | "
        f"Ort. uzunluk: {sum(len(c.text) for c in fixed_chunks) // max(len(fixed_chunks), 1):3d} kr | "
        f"Tam cümle/blok sonu oranı: %{_clean_sentence_end_ratio(fixed_chunks):.1f}"
    )
    print(
        f"  Structural -> Parça: {len(struct_chunks):3d} | "
        f"Ort. uzunluk: {sum(len(c.text) for c in struct_chunks) // max(len(struct_chunks), 1):3d} kr | "
        f"Tam cümle/blok sonu oranı: %{_clean_sentence_end_ratio(struct_chunks):.1f}"
    )

    if struct_chunks:
        sample = next((c for c in struct_chunks if c.section_heading), struct_chunks[1])
        print(f"\n  Örnek Structural Chunk Metadata:\n    {sample.metadata}")
        preview = sample.text.replace("\n", " ")[:190]
        print(f"  Örnek Metin Özeti:\n    \"{preview}...\"\n")

    print("=== 5. Contextual Retrieval Maliyet & Hız Karşılaştırması ===")
    _, stats = enrich_chunks_with_context(struct_chunks, all_pages)
    est = estimate_contextual_cost(struct_chunks, all_pages)
    print(
        f"  Aktif Ayar (USE_CONTEXTUAL_RETRIEVAL={stats.enabled}): "
        f"API çağrısı={stats.api_calls}, Süre={stats.elapsed_ms:.2f} ms"
    )
    print(
        f"  Açılırsa (Soğuk Cache) : {est.uncached_chunks} Gemini çağrısı | "
        f"~{est.estimated_input_tokens:,} giriş + ~{est.estimated_output_tokens:,} çıkış token | "
        f"~{est.estimated_cold_seconds_at_60rpm} sn (@60 RPM)"
    )
    print(
        f"  Açılırsa (Sıcak Cache) : 0 Gemini çağrısı | 0 token | "
        f"~{est.estimated_warm_seconds} sn (.eval_cache/contextual_cache.json üzerinden)"
    )


if __name__ == "__main__":
    main()
