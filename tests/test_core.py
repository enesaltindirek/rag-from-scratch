"""Çekirdek birim testleri: ağ, GPU, LLM ve gerçek indeks kullanılmaz."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest
from src.core.chunker import Chunk, chunk_fixed, chunk_structural
from src.core.embedder import EmbedStats
from src.core.generator import evaluate_retrieval_gate, verify_and_extract_citations
from src.core.ingest import (
    PageDocument,
    UnsafeFilePathError,
    ingest_file,
    sanitize_filename,
    validate_safe_path,
)
from src.core.retriever import (
    BM25Index,
    RetrievedChunk,
    reciprocal_rank_fusion,
    tokenize_for_bm25,
)
from src.pipeline import RAGPipeline
from src.stores import IndexManager, SearchHit, cosine_similarity_scores, create_vector_store


def _chunk(chunk_id: str, text: str = "metin", *, doc: str = "h1", page: int = 1) -> Chunk:
    return Chunk(chunk_id=chunk_id, text=text, source="a.pdf", page=page, doc_hash=doc, chunk_index=0)


def _page(text: str, page: int = 1) -> PageDocument:
    return PageDocument(text=text, source="a.pdf", page=page, doc_hash="0123456789abcdef")


# --- Parçalama ---


def test_fixed_chunks_overlap_exactly():
    text = "".join(chr(97 + i % 26) for i in range(100))
    chunks = [c.text for c in chunk_fixed([_page(text)], chunk_size=40, chunk_overlap=10)]
    assert chunks == [text[0:40], text[30:70], text[60:100]]


def test_structural_chunks_respect_size_words_and_pages():
    words = [f"kelime{i}" for i in range(200)]
    pages = [_page(" ".join(words[:120]), 1), _page(" ".join(words[120:]), 2)]
    chunks = chunk_structural(pages, chunk_size=200, chunk_overlap=40)
    assert max(len(c.text) for c in chunks) <= 200
    for page, expected in ((1, words[:120]), (2, words[120:])):
        tokens = [t for c in chunks if c.page == page for t in c.text.split()]
        assert set(tokens) == set(expected)  # kelime bölünmez, kaybolmaz, sayfa karışmaz
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_structural_heading_stays_with_its_body():
    text = "3.5 Positional Encoding\n\nSince our model contains no recurrence, we add encodings."
    (chunk,) = chunk_structural([_page(text)])
    assert chunk.section_heading == "3.5 Positional Encoding"
    assert "Positional Encoding" in chunk.text and "no recurrence" in chunk.text


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, -1), (100, 100)])
def test_invalid_chunk_parameters_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        chunk_structural([_page("x")], chunk_size=size, chunk_overlap=overlap)


# --- Dosya güvenliği ve okuma ---


@pytest.mark.parametrize(
    "name", ["", "  ", "..", "../a.txt", "..\\a.txt", "C:a.txt", "a%2fb.txt", "a\x00.txt", "nul.txt", "a.txt.", "a|b.txt"]
)
def test_unsafe_filenames_are_rejected(name):
    with pytest.raises(UnsafeFilePathError):
        sanitize_filename(name)


def test_turkish_filename_is_accepted():
    assert sanitize_filename("Çalışma Özeti (v2).pdf") == "Çalışma Özeti (v2).pdf"


def test_path_outside_allowed_root_is_rejected(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("gizli", encoding="utf-8")
    with pytest.raises(UnsafeFilePathError):
        validate_safe_path(tmp_path / "secret.txt", allowed_root=root)
    assert ingest_file(tmp_path / "secret.txt", allowed_root=root).error_code == "UNSAFE_PATH"


def test_ingest_expands_ligatures_and_reads_turkish_ansi(tmp_path):
    (tmp_path / "a.txt").write_text("classi\ufb01cation x\u00b2", encoding="utf-8")
    assert ingest_file(tmp_path / "a.txt").pages[0].text == "classification x\u00b2"
    (tmp_path / "b.txt").write_bytes("şğı İstanbul".encode("cp1254"))
    assert ingest_file(tmp_path / "b.txt").pages[0].text == "şğı İstanbul"


# --- BM25, kosinüs ve RRF ---


def test_tokenizer_keeps_technical_terms_and_turkish_letters():
    tokens = tokenize_for_bm25("RAG-Sequence 1/sqrt(d_k) IŞIK İstanbul MIPS ve the")
    assert {"rag-sequence", "rag", "sequence", "1/sqrt(d_k)", "d_k", "ışık", "istanbul", "mips"} <= set(tokens)
    assert not {"ve", "the"} & set(tokens)


def test_bm25_ranks_match_first_omits_non_matches_and_persists(tmp_path):
    index = BM25Index(tmp_path)
    index.upsert_chunks([_chunk("a", "adam optimizer warmup"), _chunk("b", "optimizer"), _chunk("c", "wikipedia")])
    assert [h.chunk.chunk_id for h in index.search("adam optimizer")] == ["a", "b"]
    assert index.search("sourdough") == []
    assert [h.chunk.chunk_id for h in BM25Index(tmp_path).search("wikipedia")] == ["c"]


def test_cosine_similarity_ignores_length_and_handles_zero_vectors():
    docs = np.array([[2, 0], [0, 5], [-3, 0], [0, 0]], dtype=np.float32)
    assert cosine_similarity_scores(docs, np.array([10, 0])).tolist() == [1.0, 0.0, -1.0, 0.0]


def test_rrf_sums_reciprocal_ranks():
    a, b, c = _chunk("a"), _chunk("b"), _chunk("c")
    dense = [SearchHit(a, 0.9, 1), SearchHit(b, 0.8, 2)]
    bm25 = [SearchHit(b, 7.0, 1), SearchHit(c, 5.0, 2)]
    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60)
    assert [r.chunk.chunk_id for r in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert (fused[1].bm25_score, fused[2].dense_score) == (None, None)


# --- Vektör depoları ve kademeli indeks ---


@pytest.mark.parametrize("store_type", ["numpy", "chroma", "faiss"])
def test_vector_stores_share_one_contract(tmp_path, store_type):
    store = create_vector_store(store_type, index_root=tmp_path)
    chunks = [_chunk("a"), _chunk("b"), _chunk("c", doc="h2")]
    store.upsert_chunks(chunks, np.array([[2, 0], [1, 1], [0, 3]], dtype=np.float32))
    store.upsert_chunks([chunks[0]], np.array([[2, 0]], dtype=np.float32))  # güncelleme, kopya değil
    hits = store.search(np.array([1, 0], dtype=np.float32), top_k=3)
    assert [h.chunk.chunk_id for h in hits] == ["a", "b", "c"]
    assert [h.score for h in hits] == pytest.approx([1.0, 0.7071, 0.0], abs=1e-3)
    assert store.delete_by_doc_hash("h1") == 2
    assert [c.chunk_id for c in store.get_all_chunks()] == ["c"]


class CountingEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed_texts(self, texts):
        self.calls += 1
        self.last_stats = EmbedStats("fake", len(texts), 1, 2, 0.0)
        return np.ones((len(texts), 2), dtype=np.float32)


def test_index_skips_unchanged_replaces_updated_and_removes(tmp_path):
    embedder, bm25 = CountingEmbedder(), BM25Index(tmp_path / "bm25")
    store = create_vector_store("numpy", index_root=tmp_path)
    manager = IndexManager(
        store, embedder, manifest_dir=tmp_path / "m", sparse_index=bm25, use_contextual=False
    )
    path = tmp_path / "not.txt"
    path.write_bytes(b"first version")

    first = manager.add_document(path)
    assert (first.status, first.doc_hash) == ("indexed", hashlib.sha256(b"first version").hexdigest())
    assert (manager.add_document(path).status, embedder.calls) == ("unchanged", 1)

    path.write_bytes(b"second version")
    assert (manager.add_document(path).status, embedder.calls) == ("updated", 2)
    assert [c.text for c in store.get_all_chunks()] == ["second version"]
    assert bm25.search("first") == []

    assert manager.remove_document("not.txt").removed
    assert (store.count(), bm25.count(), manager.list_documents()) == (0, 0, [])


def test_pipeline_neighbors_stay_inside_the_document(tmp_path):
    pipeline = RAGPipeline(
        store_type="numpy", index_root=tmp_path, embedder=CountingEmbedder(), use_contextual=False
    )
    parts = [replace(_chunk(f"{d}{i}", doc=d), chunk_index=i) for d in ("h1", "h2") for i in range(3)]
    pipeline.vector_store.upsert_chunks(parts, np.ones((6, 2), dtype=np.float32))
    assert [c.chunk_id for c in pipeline.neighbors([parts[1]])] == ["h10", "h12"]
    assert [c.chunk_id for c in pipeline.neighbors([parts[2], parts[3]])] == ["h11", "h21"]


# --- 1. katman reddi ve atıflar ---


def _hit(*, rerank=None, dense=None, bm25=None, page=1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=_chunk("a", page=page),
        rank=1,
        score=0.5,
        mode="hybrid",
        rerank_score=rerank,
        dense_score=dense,
        bm25_score=bm25,
    )


@pytest.mark.parametrize(
    ("hits", "passes"),
    [
        ([], False),
        ([_hit(rerank=0.149, dense=0.9)], False),  # re-ranker varsa yalnızca onun skoru sayılır
        ([_hit(rerank=0.05), _hit(rerank=0.15)], True),
        ([_hit(dense=0.39, bm25=8.9)], False),
        ([_hit(dense=0.39, bm25=9.0)], True),  # güçlü kelime eşleşmesi düşük dense skorunu telafi eder
        ([_hit(dense=0.40)], True),
        ([_hit(bm25=2.9)], False),
        ([_hit(bm25=3.0)], True),
    ],
)
def test_retrieval_gate_thresholds(hits, passes):
    thresholds = {"min_rerank_score": 0.15, "min_dense_score": 0.40, "min_bm25_score": 3.0}
    assert evaluate_retrieval_gate(hits, **thresholds)[0] is passes


def test_citations_are_normalized_and_invented_ones_removed():
    text = "Doğru [A.PDF, p.4]. Uydurma [a.pdf, s.9] ve [b.pdf, s.4]."
    cleaned, verified, unverified = verify_and_extract_citations(text, [_hit(page=4)])
    assert "[a.pdf, s.4]" in cleaned and "s.9" not in cleaned and "b.pdf" not in cleaned
    assert [(c.source, c.page) for c in verified] == [("a.pdf", 4)]
    assert unverified == ["[a.pdf, s.9]", "[b.pdf, s.4]"]


@pytest.mark.parametrize(
    ("raw", "kept", "removed"),
    [
        ("[a.pdf, s. 4, 8]", [4], ["[a.pdf, s.8]"]),
        ("[a.pdf, s.4-5]", [4, 5], []),
        ("[a.pdf, s.4 ve s.5]", [4, 5], []),
        ("[a.pdf, pages 4]", [], []),  # tanınmayan biçim atıf sayılmaz
        ("[a.pdf, s.1-900]", [], ["[a.pdf, s.1]", "[a.pdf, s.900]"]),
    ],
)
def test_every_page_of_a_multi_page_citation_is_verified(raw, kept, removed):
    text, verified, unverified = verify_and_extract_citations(raw, [_hit(page=4), _hit(page=5)])
    assert ([c.page for c in verified], unverified) == (kept, removed)
    assert all(f"s.{page}]" in text for page in kept) and "s.8" not in text


def _table_page(rows: int, tail: str = "") -> str:
    lines = "\n\n".join(f"Model-{i} [{i}] {i}1.5 {i}2.5" for i in range(1, rows + 1))
    return f"Table 2: Scores on the test set. Higher is better.\n\nSystem BLEU F1\n\n{lines}{tail}"


def test_split_table_chunks_keep_caption_and_columns():
    chunks = chunk_structural([_page(_table_page(20))], chunk_size=200, chunk_overlap=30)
    label = "[Table 2: Scores on the test set. | System BLEU F1]"
    assert len(chunks) > 2 and chunks[0].text.startswith("Table 2:")
    assert all(c.text.startswith(label) for c in chunks[1:])
    assert all(len(c.text) <= 200 for c in chunks)


def test_table_label_stops_at_prose_and_ignores_mentions():
    prose = "\n\n" + "the model reaches this score because its attention layers see all of the input at once " * 6
    chunks = chunk_structural([_page(_table_page(3, prose))], chunk_size=200, chunk_overlap=0)
    assert not any(c.text.startswith("[Table") for c in chunks)
    mention = chunk_structural([_page("Table 2 shows the scores.\n\n" + "A 1 2\n\n" * 60)], chunk_size=100, chunk_overlap=0)
    assert not any("[Table" in c.text for c in mention)
