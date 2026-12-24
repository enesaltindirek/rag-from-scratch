"""Çok parçalı ve tablo soruları için yerel arama ölçümü (0 LLM/API çağrısı).

`run_eval` doğru sayfanın gelip gelmediğini ölçer. Bu betik, cevap için gereken satır ve
değerlerin gerçekten getirilen parçalarda olup olmadığını ölçer:
- Kanıt      : Gerekli değerleri tek parçada bir arada getirilen kanıtların oranı.
- Etiketli   : Tablo kanıtlarında, aynı parçada tablonun numarası da (ör. "Table 2") varsa sayılır.
- Tam soru   : Bütün kanıtları getirilen soru sayısı.

"top5" yalnızca arama sonuçları, "RAG" bunlara tabloların kalan satırları eklenince modelin gördüğü,
"agent" komşu parçalar da eklenince agent'ın ilk aramada gördüğü parçalardır.

Kullanım:
  python -m eval.run_multipart
  python -m eval.run_multipart --split dev --out .eval_cache/multipart_dev.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.core.config import PROJECT_ROOT, Settings
from src.core.ingest import ingest_file
from src.core.tables import CELL_SEPARATOR

from eval.run_eval import (
    BASE_CHUNK_SIZE,
    DOCS_DIR,
    TOP_K,
    CachedQueryEmbedder,
    _markdown_table,
    _open_isolated_pipeline,
    _write_atomic,
)

DATASET = PROJECT_ROOT / "eval" / "multipart_dataset.json"


def _plain(text: str) -> str:
    """Tablo satırlarındaki sütun adlarını atar; böylece düz metin ve sütunlu çıkarım aynı ölçütle ölçülür."""
    lines = []
    for line in text.split("\n"):
        if CELL_SEPARATOR in line:
            line = " ".join(cell.split(": ", 1)[-1] for cell in line.split(CELL_SEPARATOR))
        lines.append(line)
    return " ".join(" ".join(lines).split())


def covered(evidence: dict[str, Any], texts: list[str], *, labelled: bool = False) -> bool:
    needed = list(evidence["values"])
    if labelled and evidence["table"]:
        needed.append(evidence["table"])
    return any(all(value in text for value in needed) for text in map(_plain, texts))


def check_dataset(questions: list[dict[str, Any]]) -> None:
    """Her kanıtın belirtilen sayfada harfi harfine geçtiğini doğrular."""
    pages: dict[tuple[str, int], str] = {}
    for source in {q["expected_source"] for q in questions}:
        for page in ingest_file(DOCS_DIR / source).pages:
            pages[source, page.page] = page.text
    for question in questions:
        for evidence in question["evidence"]:
            if not covered(evidence, [pages[question["expected_source"], evidence["page"]]], labelled=True):
                raise ValueError(f"{question['id']}: kanıt sayfada yok: {evidence}")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(r["evidence"] for r in rows)
    return {
        "questions": len(rows),
        "evidence": total,
        "found": sum(r["found"] for r in rows),
        "labelled": sum(r["labelled"] for r in rows),
        "complete": sum(r["found"] == r["evidence"] for r in rows),
        "avg_context_chars": sum(r["context_chars"] for r in rows) / len(rows),
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if callable(reconfigure := getattr(stream, "reconfigure", None)):
            reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Çok parçalı soru arama ölçümü (0 API çağrısı)")
    parser.add_argument("--split", choices=("dev", "heldout", "heldout2", "all"), default="all")
    parser.add_argument("--out", default=None, help="Ayrıntılı JSON çıktısı")
    args = parser.parse_args(argv)

    questions = json.loads(DATASET.read_text(encoding="utf-8"))["questions"]
    check_dataset(questions)
    if args.split != "all":
        questions = [q for q in questions if q["split"] == args.split]

    rows: list[dict[str, Any]] = []
    with CachedQueryEmbedder() as embedder:
        embedder.check_health()
        pipeline = _open_isolated_pipeline(BASE_CHUNK_SIZE, embedder, Settings.from_env().eval_cache_dir)
        for question in questions:
            hits = pipeline.search(
                question["question"], mode="hybrid", top_k=TOP_K, reranker_provider="onnx", use_rewrite=False
            )
            top = [hit.chunk for hit in hits]
            views = (
                ("top5", top),
                ("RAG", [hit.chunk for hit in pipeline.complete_tables(hits)]),
                ("agent", list({c.chunk_id: c for c in top + pipeline.neighbors(top)}.values())),
            )
            for view, chunks in views:
                texts = [c.text for c in chunks]
                rows.append(
                    {
                        "id": question["id"],
                        "split": question["split"],
                        "view": view,
                        "evidence": len(question["evidence"]),
                        "found": sum(covered(e, texts) for e in question["evidence"]),
                        "labelled": sum(covered(e, texts, labelled=True) for e in question["evidence"]),
                        "context_chars": sum(map(len, texts)),
                        "chunk_ids": [c.chunk_id for c in chunks],
                    }
                )
        chunk_count = pipeline.vector_store.count()

    summary = {
        f"{split} / {view}": summarize([r for r in rows if r["split"] == split and r["view"] == view])
        for split in dict.fromkeys(q["split"] for q in questions)
        for view in ("top5", "RAG", "agent")
    }
    print(f"{chunk_count} parça\n")
    print(
        _markdown_table(
            ["Sorular / görünüm", "Kanıt", "Etiketli", "Tam soru", "Ort. bağlam (karakter)"],
            [
                [
                    name,
                    f"{s['found']}/{s['evidence']}",
                    f"{s['labelled']}/{s['evidence']}",
                    f"{s['complete']}/{s['questions']}",
                    f"{s['avg_context_chars']:.0f}",
                ]
                for name, s in summary.items()
            ],
        )
    )
    if args.out:
        report = {"chunks": chunk_count, "summary": summary, "rows": rows}
        _write_atomic(Path(args.out), json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
