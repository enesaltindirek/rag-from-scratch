"""Adım 5 — Yerel arama değerlendirmesi (Deney 1 ve Deney 2, 0 LLM/API çağrısı).

- Deney 1: Parça boyutu (256 / 512 / 1024 karakter, %12.5 overlap).
- Deney 2: Dense vs BM25 vs Hybrid (RRF) vs Hybrid + ONNX Rerank (15 -> 5).

Metrikler sayfa düzeyindedir ve yalnızca cevaplanabilir sorularda hesaplanır:
- Hit@K    : İlk K parçadan en az biri `expected_pages` içindeyse 1.
- MRR@K    : İlk doğru parçanın sırasının tersi (ilk K içinde yoksa 0).
- Recall@K : `evidence_groups` içindeki grupların ilk K parçayla karşılanan oranı. Grup içindeki
             sayfalar birbirinin alternatifidir, grupların ise hepsi gereklidir.

Her parça boyutu `.eval_cache/indices/` altında kendi vektör deposunu ve BM25 indeksini kullanır;
`data/index/` klasörüne dokunulmaz.

Kullanım:
  python -m eval.run_eval
  python -m eval.run_eval --chunk-sizes 512 --out-dir .eval_cache/tmp
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.core import config as core_config
from src.core.config import PROJECT_ROOT, Settings
from src.core.embedder import OllamaEmbedder
from src.core.reranker import OnnxCrossEncoderReranker
from src.pipeline import RAGPipeline

DEFAULT_DATASET = PROJECT_ROOT / "eval" / "golden_dataset.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "eval" / "results"
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
CHUNK_SIZES: tuple[int, ...] = (256, 512, 1024)
OVERLAP_RATIO = 0.125
BASE_CHUNK_SIZE = 512
TOP_K = 5

# ad -> (arama modu, reranker sağlayıcısı)
MODES: dict[str, tuple[str, str]] = {
    "dense": ("dense", "none"),
    "bm25": ("bm25", "none"),
    "hybrid": ("hybrid", "none"),
    "hybrid+onnx": ("hybrid", "onnx"),
}


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class CachedQueryEmbedder(OllamaEmbedder):
    """Aynı soruyu her mod için yeniden embed etmemek üzere sorgu vektörlerini bellekte tutar."""

    def __init__(self) -> None:
        super().__init__()
        self._query_cache: dict[str, np.ndarray] = {}

    def embed_query(self, query: str) -> np.ndarray:
        if query not in self._query_cache:
            self._query_cache[query] = super().embed_query(query)
        return self._query_cache[query]


class CachedOnnxReranker(OnnxCrossEncoderReranker):
    """Cross-encoder skorlarını diskte saklar.

    Anahtar model, ayarlar, soru ve aday metinlerin **sırasını** içerir; metin veya sıra
    değişirse eski skor kullanılmaz.
    """

    def __init__(self, cache_dir: Path) -> None:
        super().__init__()
        self.cache_dir = cache_dir

    def score_pairs(self, query: str, texts: list[str]) -> np.ndarray:
        key_payload = [self.repo_id, self.onnx_file, self.max_length, self.batch_size, query, texts]
        key = hashlib.sha256(json.dumps(key_payload, ensure_ascii=False).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if len(cached) == len(texts):
                    return np.asarray(cached, dtype=np.float32)
            except (OSError, json.JSONDecodeError):
                pass  # Bozuk önbellek kaydı: yeniden hesapla
        scores = super().score_pairs(query, texts)
        _write_atomic(path, json.dumps([float(s) for s in scores]))
        return scores


def load_dataset(path: str | Path | None = None) -> dict[str, Any]:
    dataset_path = Path(path) if path is not None else DEFAULT_DATASET
    return json.loads(dataset_path.read_text(encoding="utf-8"))


def score_question(question: dict[str, Any], hits: list[tuple[str, int]]) -> dict[str, Any]:
    """`hits`: sıralı `(source, page)` listesi. Tek sorunun sırasını, hit, RR ve recall değerini döndürür."""
    source = question["expected_source"]
    pages_found = {page for src, page in hits if src == source}
    relevant = set(question["expected_pages"])
    rank = next(
        (i for i, (src, page) in enumerate(hits, start=1) if src == source and page in relevant),
        None,
    )
    groups = question["evidence_groups"]
    covered = sum(1 for group in groups if pages_found & set(group))
    return {
        "rank": rank,
        "hit": int(rank is not None),
        "rr": 1.0 / rank if rank else 0.0,
        "recall": covered / len(groups),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        raise ValueError("Özetlenecek soru yok.")
    return {
        "n": n,
        "hits": sum(r["hit"] for r in rows),
        "hit_at_k": sum(r["hit"] for r in rows) / n,
        "mrr_at_k": sum(r["rr"] for r in rows) / n,
        "recall_at_k": sum(r["recall"] for r in rows) / n,
        "avg_context_chars": sum(r["context_chars"] for r in rows) / n,
    }


def evaluate_retrieval(
    pipeline: RAGPipeline,
    questions: list[dict[str, Any]],
    *,
    label: str,
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """Cevaplanabilir soruları `MODES` içindeki her yöntemle arar; soru başına satır döndürür."""
    rows: list[dict[str, Any]] = []
    for question in (q for q in questions if not q["is_trap"]):
        for mode_name, (mode, reranker) in MODES.items():
            hits = pipeline.search(
                question["question"],
                mode=mode,  # type: ignore[arg-type]
                top_k=top_k,
                reranker_provider=reranker,
                use_rewrite=False,
            )
            if reranker != "none" and not (
                pipeline.last_rerank_stats and pipeline.last_rerank_stats.applied
            ):
                raise RuntimeError(f"Reranker uygulanmadı: {pipeline.last_rerank_stats}")
            located = [(h.chunk.source, h.chunk.page) for h in hits]
            rows.append(
                {
                    "config": label,
                    "mode": mode_name,
                    "id": question["id"],
                    "category": question["category"],
                    "language": question["language"],
                    **score_question(question, located),
                    "context_chars": sum(len(h.chunk.text) for h in hits),
                    "chunk_ids": [h.chunk.chunk_id for h in hits],
                }
            )
    return rows


def _index_fingerprint(chunk_size: int, overlap: int, embedding_model: str) -> str:
    """Dosya hash'i değişmese de okuma/parçalama kodu değişince indeksin yeniden kurulmasını sağlar."""
    digest = hashlib.sha256(f"{chunk_size}|{overlap}|structural|{embedding_model}".encode())
    files = [PROJECT_ROOT / "src" / "core" / name for name in ("ingest.py", "chunker.py")]
    files += sorted(p for p in DOCS_DIR.iterdir() if p.is_file() and p.name != ".gitkeep")
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _open_isolated_pipeline(
    chunk_size: int, embedder: CachedQueryEmbedder, cache_root: Path
) -> RAGPipeline:
    overlap = int(chunk_size * OVERLAP_RATIO)
    index_root = cache_root / "indices" / f"structural_cs{chunk_size}_ov{overlap}"
    pipeline = RAGPipeline(
        store_type="numpy",
        index_root=index_root,
        reranker_provider="none",
        chunk_strategy="structural",
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        use_contextual=False,
        embedder=embedder,
    )
    marker = index_root / "fingerprint.txt"
    fingerprint = _index_fingerprint(chunk_size, overlap, embedder.model)
    current = marker.read_text(encoding="utf-8") if marker.exists() else ""
    if current != fingerprint or pipeline.vector_store.count() == 0:
        marker.unlink(missing_ok=True)
        results = pipeline.build_index(DOCS_DIR, force_rebuild=True)
        skipped = [r.source for r in results if r.status == "skipped"]
        if skipped or not results:
            raise RuntimeError(f"İndeks kurulamadı, atlanan dosyalar: {skipped}")
        _write_atomic(marker, fingerprint)
    if pipeline.vector_store.count() != pipeline.bm25_index.count():
        raise RuntimeError("Vektör deposu ile BM25 parça sayısı farklı.")
    # Pipeline'ın kendi arama akışını değiştirmeden yalnızca skor hesabını önbellekli yap
    pipeline._rerankers["onnx"] = CachedOnnxReranker(cache_root / "rerank_scores")
    return pipeline


def _markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def render_markdown(report: dict[str, Any]) -> str:
    def cells(s: dict[str, Any]) -> list[str]:
        return [
            f"{s['hits']}/{s['n']}",
            f"{s['mrr_at_k']:.3f}",
            f"{s['recall_at_k']:.3f}",
            f"{s['avg_context_chars']:.0f}",
        ]

    k = report["top_k"]
    metric_header = [f"Hit@{k}", f"MRR@{k}", f"Recall@{k}", "Ort. bağlam (karakter)"]
    parts = [
        "# Arama Değerlendirmesi (yerel, 0 LLM çağrısı)",
        f"Veri seti v{report['dataset_version']}, {report['answerable']} cevaplanabilir soru. "
        f"Metrikler sayfa düzeyindedir; bir soru {100 / report['answerable']:.1f} puana denk gelir.",
    ]
    configs = report["configs"]
    if len(configs) > 1:
        parts += [
            "## Deney 1: Parça boyutu",
            _markdown_table(
                ["Parça boyutu", "Parça sayısı", "Yöntem", *metric_header],
                [
                    [label, str(cfg["chunks"]), mode, *cells(summary)]
                    for label, cfg in configs.items()
                    for mode, summary in cfg["summary"].items()
                ],
            ),
            "Sabit K'da büyük parçalar modele daha fazla metin verir; satırlar eşit bağlam "
            "bütçesiyle karşılaştırılmış değildir.",
        ]
    base = configs.get(str(BASE_CHUNK_SIZE)) or (next(iter(configs.values())) if len(configs) == 1 else None)
    if base is not None:
        parts += [
            "## Deney 2: Arama yöntemi",
            _markdown_table(
                ["Yöntem", *metric_header], [[m, *cells(s)] for m, s in base["summary"].items()]
            ),
            "### Soru türüne göre Recall / MRR",
            _markdown_table(
                ["Yöntem", *next(iter(base["by_category"].values()))],
                [
                    [m, *(f"{s['recall_at_k']:.2f} / {s['mrr_at_k']:.2f}" for s in cats.values())]
                    for m, cats in base["by_category"].items()
                ],
            ),
        ]
    return "\n\n".join(parts) + "\n"


def _summarize(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    summary: dict[str, Any] = {}
    by_category: dict[str, Any] = {}
    for mode in MODES:
        mode_rows = [r for r in rows if r["mode"] == mode]
        summary[mode] = aggregate(mode_rows)
        by_category[mode] = {
            cat: aggregate([r for r in mode_rows if r["category"] == cat])
            for cat in sorted({r["category"] for r in mode_rows})
        }
    return summary, by_category


def _save_report(report: dict[str, Any], rows: list[dict[str, Any]], out_dir: Path) -> None:
    _write_atomic(out_dir / "retrieval.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    _write_atomic(out_dir / "retrieval.md", render_markdown(report))
    csv_path = out_dir / "retrieval_per_question.csv"
    fields = ["config", "mode", "id", "category", "language", "rank", "hit", "rr", "recall", "context_chars"]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation(
    pipeline: RAGPipeline | None = None,
    dataset_path: str | Path | None = None,
    *,
    chunk_sizes: tuple[int, ...] = CHUNK_SIZES,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Yerel deneyleri çalıştırır.

    `pipeline` verilirse (`RAGPipeline.evaluate`) yalnızca onun mevcut indeksi ölçülür ve sonuç
    diske yazılmaz (`out_dir` verilmedikçe). Verilmezse her parça boyutu için izole indeks kurulur.
    """
    dataset = load_dataset(dataset_path)
    questions = dataset["questions"]
    all_rows: list[dict[str, Any]] = []
    configs: dict[str, Any] = {}

    def _measure(pipe: RAGPipeline, label: str, chunk_size: int, overlap: int) -> None:
        rows = evaluate_retrieval(pipe, questions, label=label)
        summary, by_category = _summarize(rows)
        configs[label] = {
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
            "chunks": pipe.vector_store.count(),
            "summary": summary,
            "by_category": by_category,
        }
        all_rows.extend(rows)

    settings = Settings.from_env()
    if pipeline is not None:
        manager = pipeline.index_manager
        _measure(pipeline, str(manager.chunk_size), manager.chunk_size, manager.chunk_overlap)
        embedding_model = pipeline.embedder.model
    else:
        with CachedQueryEmbedder() as embedder:
            embedder.check_health()
            embedding_model = embedder.model
            for size in chunk_sizes:
                pipe = _open_isolated_pipeline(size, embedder, settings.eval_cache_dir)
                _measure(pipe, str(size), size, int(size * OVERLAP_RATIO))

    # Yerel deneylerin gerçekten API istemcisi açmadığını doğrula
    if core_config._GEMINI_CLIENT_CACHE:
        raise RuntimeError("Yerel değerlendirme sırasında Gemini istemcisi oluşturuldu.")

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_version": dataset["version"],
        "answerable": sum(not q["is_trap"] for q in questions),
        "top_k": TOP_K,
        "embedding_model": embedding_model,
        "reranker": f"{settings.reranker_onnx_repo} ({settings.reranker_onnx_file})",
        "configs": configs,
    }
    target = Path(out_dir) if out_dir is not None else (DEFAULT_OUT_DIR if pipeline is None else None)
    if target is not None:
        _save_report(report, all_rows, target)
    return report


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Yerel arama deneyleri (0 API çağrısı)")
    parser.add_argument("--dataset", default=None, help="Veri seti (varsayılan: eval/golden_dataset.json)")
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=list(CHUNK_SIZES))
    parser.add_argument("--out-dir", default=None, help="Çıktı klasörü (varsayılan: eval/results)")
    args = parser.parse_args(argv)
    report = run_evaluation(
        dataset_path=args.dataset, chunk_sizes=tuple(args.chunk_sizes), out_dir=args.out_dir
    )
    print(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
