"""Konuma dayalı tablo okuma testleri. PDF'ler PyMuPDF ile bellekte üretilir."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from src.core.chunker import Chunk, chunk_structural
from src.core.generator import build_augmented_prompt
from src.core.ingest import ingest_file
from src.core.retriever import RetrievedChunk
from src.pipeline import MAX_TABLE_CHARS, MAX_TABLE_CHUNKS, RAGPipeline

FILLER = "This paragraph is ordinary body text that must stay in the document exactly once."


def _write(page: pymupdf.Page, y: float, cells: list[tuple[float, str]]) -> None:
    for x, text in cells:
        page.insert_text((x, y), text, fontsize=9)


def _rules(page: pymupdf.Page, x0: float, x1: float, ys: list[float]) -> None:
    for y in ys:
        page.draw_line((x0, y), (x1, y), width=0.5)


def _text(doc: pymupdf.Document, tmp_path: Path) -> list[str]:
    path = tmp_path / "t.pdf"
    doc.save(path)
    return [page.text for page in ingest_file(path).pages]


def _paper_page(doc: pymupdf.Document, caption: str = "Table 2: Test scores.") -> pymupdf.Page:
    """İki katlı başlık, sütunları kapsayan hücre ve iki satırın ortak değeri olan makale tablosu."""
    page = doc.new_page()
    page.insert_text((72, 60), FILLER, fontsize=9)
    page.insert_text((72, 100), caption, fontsize=9)
    _rules(page, 72, 420, [110, 140, 200])
    _write(page, 122, [(165, "Jeopardy task"), (268, "Cost of run"), (360, "FVR")])
    _write(page, 135, [(75, "Model"), (160, "B-1"), (210, "QB-1"), (260, "DE"), (310, "FR"), (360, "Acc")])
    _write(page, 154, [(75, "BART"), (160, "15.1"), (210, "19.7"), (260, "1.8"), (310, "1.1"), (360, "64.0")])
    _write(page, 172, [(75, "RAG-Tok"), (160, "17.3"), (210, "22.2"), (260, "2.0")])
    _write(page, 181, [(360, "72.5")])
    _write(page, 190, [(75, "RAG-Seq"), (160, "14.7"), (210, "21.4"), (264, "shared 3.3 value")])
    page.insert_text((72, 230), FILLER.replace("ordinary", "closing"), fontsize=9)
    return page


def test_ruled_table_keeps_column_names_next_to_values(tmp_path):
    doc = pymupdf.open()
    _paper_page(doc)
    (text,) = _text(doc, tmp_path)
    paragraphs = text.split("\n\n")
    names = "Cost of run DE", "Cost of run FR"
    assert f"Model: BART | Jeopardy task B-1: 15.1 | Jeopardy task QB-1: 19.7 | {names[0]}: 1.8 | {names[1]}: 1.1 | FVR Acc: 64.0" in paragraphs
    # İki satırın ortasındaki değer ikisine de, iki sütuna yayılan değer iki sütuna da ait
    assert f"Model: RAG-Tok | Jeopardy task B-1: 17.3 | Jeopardy task QB-1: 22.2 | {names[0]}: 2.0 | FVR Acc: 72.5" in paragraphs
    assert f"Model: RAG-Seq | Jeopardy task B-1: 14.7 | Jeopardy task QB-1: 21.4 | {names[0]} / {names[1]}: shared 3.3 value | FVR Acc: 72.5" in paragraphs
    assert text.count("15.1") == text.count("body text that must stay") - 1 == 1


def test_table_without_caption_stays_plain_text(tmp_path):
    doc = pymupdf.open()
    _paper_page(doc, caption="Table 2 shows the test scores.")
    (text,) = _text(doc, tmp_path)
    assert " | " not in text and "15.1" in text


def test_grid_table_continues_on_the_next_page(tmp_path):
    doc = pymupdf.open()
    doc.new_page(), doc.new_page()
    first, second = doc[0], doc[1]
    first.insert_text((72, 700), "Tablo 3. Olcumler", fontsize=9)
    for page, ys, rows in (
        (first, [710, 730, 760], [("Nokta", "Isik (lx)"), ("N1", "420")]),
        (second, [72, 100, 130], [("N2", "465"), ("N3", "210")]),
    ):
        _rules(page, 72, 300, ys)
        for x in (72, 150, 300):
            page.draw_line((x, ys[0]), (x, ys[-1]), width=0.5)
        for top, row in zip(ys, rows, strict=False):
            _write(page, top + 14, [(80, row[0]), (160, row[1])])
    page_1, page_2 = _text(doc, tmp_path)
    assert page_1.endswith("Nokta: N1 | Isik (lx): 420")
    assert page_2 == "Nokta: N2 | Isik (lx): 465\n\nNokta: N3 | Isik (lx): 210"


def test_table_reader_failure_falls_back_to_plain_text(tmp_path, monkeypatch):
    def broken(*_args):
        raise ValueError("bozuk")

    monkeypatch.setattr("src.core.ingest.find_page_tables", broken)
    doc = pymupdf.open()
    _paper_page(doc)
    path = tmp_path / "t.pdf"
    doc.save(path)
    result = ingest_file(path)
    assert "15.1" in result.pages[0].text and any("tablo okunamadı" in w for w in result.warnings)


@pytest.mark.parametrize("size", [200, 300])
def test_table_rows_are_never_cut_into_the_next_chunk(tmp_path, size):
    doc = pymupdf.open()
    _paper_page(doc)
    path = tmp_path / "t.pdf"
    doc.save(path)
    chunks = chunk_structural(ingest_file(path).pages, chunk_size=size, chunk_overlap=40)
    rows = [line for c in chunks for line in c.text.split("\n") if " | " in line]
    assert len(rows) == 3 and all(row.startswith("Model: ") for row in rows)
    assert all("Table 2: Test scores." in c.text for c in chunks if " | " in c.text)


class _Store:
    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks

    def get_all_chunks(self) -> list[Chunk]:
        return self._chunks


def _pipeline(texts: list[str]) -> tuple[RAGPipeline, list[Chunk]]:
    chunks = [
        Chunk(chunk_id=f"c{i}", text=t, source="a.pdf", page=1, doc_hash="h", chunk_index=i)
        for i, t in enumerate(texts)
    ]
    pipeline = RAGPipeline.__new__(RAGPipeline)  # indeks ve model açmadan yalnızca bu mantık denenir
    pipeline.vector_store = _Store(chunks)
    return pipeline, chunks


def test_answer_context_gets_the_rest_of_a_found_table():
    row = "[Table 6: Ablations.]\n\nModel: X | NQ: 1"
    pipeline, chunks = _pipeline(
        ["[Table 5: Other.]\n\nA | B: 1", "Table 6: Ablations.\n\nModel: W | NQ: 0", row, row, "Table 6 shows text."]
    )
    hits = [RetrievedChunk(chunks[i], rank=r, score=0.5, mode="hybrid", rerank_score=0.5) for r, i in ((1, 2), (2, 4))]
    completed = pipeline.complete_tables(hits)
    assert [c.chunk.chunk_id for c in completed] == ["c2", "c1", "c3", "c4"]
    assert [c.rerank_score for c in completed] == [0.5, None, None, 0.5]
    assert [c.chunk_id for c in pipeline.neighbors([chunks[2]])] == ["c1", "c3", "c1", "c3"]


def _big_table(size: int, row: str = "A | B: 1") -> tuple[RAGPipeline, list[Chunk]]:
    return _pipeline([f"[Table 1: Big.]\n\n{row}"] * size)


def test_huge_table_keeps_the_rows_nearest_to_the_hit_and_warns():
    pipeline, chunks = _big_table(40)
    hit = RetrievedChunk(chunks[30], rank=1, score=0.5, mode="hybrid", rerank_score=0.5)
    completed = pipeline.complete_tables([hit])
    assert completed[0].chunk is chunks[30]
    assert [c.chunk.chunk_index for c in completed[1:]] == [*range(24, 30), *range(31, 37)]
    assert len(completed) == 1 + MAX_TABLE_CHUNKS
    assert "Table 1 bu bağlamda EKSİK; 40 parçasından 13 tanesi" in completed[0].note
    assert not any(c.note for c in completed[1:])
    prompt = build_augmented_prompt("soru", completed)
    assert prompt.count("EKSİK") == 1


def test_table_context_has_a_character_limit():
    pipeline, chunks = _big_table(9, "A | B: " + "1" * 1900)
    completed = pipeline.complete_tables([RetrievedChunk(chunks[4], rank=1, score=0.5, mode="hybrid")])
    assert [c.chunk.chunk_index for c in completed] == [4, 2, 3, 5]
    assert sum(len(c.chunk.text) for c in completed[1:]) <= MAX_TABLE_CHARS


def test_complete_tables_and_plain_text_get_no_warning():
    pipeline, chunks = _big_table(5)
    completed = pipeline.complete_tables([RetrievedChunk(chunks[2], rank=1, score=0.5, mode="hybrid")])
    assert len(completed) == 5 and not any(c.note for c in completed)
    pipeline, chunks = _pipeline(["Table 1 shows text.", "other"])
    hits = [RetrievedChunk(chunks[0], rank=1, score=0.5, mode="hybrid")]
    assert pipeline.complete_tables(hits) == hits


def test_other_tables_at_the_edge_of_added_chunks_get_no_warning():
    first, second = "[Table 1: A.]\n\nX | Y: 1", "[Table 2: B.]\n\nX | Y: 2"
    pipeline, chunks = _pipeline([first, f"{first}\n\nTable 2: B.\n\nX | Y: 0", second, second])
    completed = pipeline.complete_tables([RetrievedChunk(chunks[0], rank=1, score=0.5, mode="hybrid")])
    assert [c.chunk.chunk_index for c in completed] == [0, 1] and not any(c.note for c in completed)
