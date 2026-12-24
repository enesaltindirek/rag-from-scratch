"""Seyrek Arama (BM25), Yoğun Arama (Dense) ve Reciprocal Rank Fusion (RRF) Hybrid Search.

Matematiksel Temel (Reciprocal Rank Fusion — Cormack et al., 2009):
Kosinüs benzerliği [-1, 1] aralığındayken BM25 skorları [0, +inf) aralığında ve sorgu
uzunluğuna bağlıdır. Doğrusal skor toplama (alpha * dense + (1-alpha) * bm25) ölçek farkından
dolayı kırılgan olduğundan, sıralama (rank) tabanlı RRF kullanılır:

    RRF(d) = sum_{m in {dense, bm25}} 1 / (k_rrf + rank_m(d)),    k_rrf = 60

Hem yoğun (anlamsal/çapraz-dil) hem seyrek (tam teknik terim/formül) listede üst sırada yer alan
parçalar ödüllendirilirken, yalnızca tek bir kanalda güçlü eşleşen parçalar da korunur.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from src.core.chunker import Chunk
from src.core.embedder import OllamaEmbedder
from src.stores.base import BaseVectorStore, SearchHit, chunk_to_dict, dict_to_chunk

SearchMode = Literal["dense", "bm25", "hybrid"]

# Türkçe karakter kümesi (büyük 'I' harfinin Türkçe mi İngilizce mi olduğunu ayırt etmek için)
_TR_SPECIFIC_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")

# Gürültülü sahte kelime eşleşmelerini (ör. Türkçe "de"/"in" ile kaynakça kısaltmaları) önleyen kompakt stopword kümesi
_STOPWORDS: frozenset[str] = frozenset(
    {
        # İngilizce
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        # Türkçe
        "acaba",
        "ama",
        "ancak",
        "bir",
        "bu",
        "da",
        "daha",
        "de",
        "en",
        "gibi",
        "hangi",
        "hem",
        "için",
        "ile",
        "ise",
        "kadar",
        "mi",
        "mı",
        "mu",
        "mü",
        "nasıl",
        "ne",
        "neden",
        "nedir",
        "niçin",
        "olarak",
        "ve",
        "veya",
        "ya",
    }
)

# Fonksiyon/formül ifadeleri: ör. 1/sqrt(d_k), sqrt(d_k), softmax(qk^t)
_FORMULA_TOKEN_RE = re.compile(r"(?:\d+/)?sqrt\([a-z0-9_]+\)", re.IGNORECASE)

# Bileşik teknik terimler ve standart kelimeler (Türkçe harfler dahil)
_RAW_TOKEN_RE = re.compile(
    r"[a-z0-9çğıöşü]+(?:[._/\-\^][a-z0-9çğıöşü]+)*",
    re.IGNORECASE,
)


def _smart_lowercase(text: str) -> str:
    """Türkçe `İ -> i` ve Türkçe kelimelerdeki `I -> ı` dönüşümünü İngilizce kısaltmaları (`MIPS`, `BLEU`) bozmadan yapar."""
    norm = unicodedata.normalize("NFC", text)
    # Unicode karekök sembolünü (√) ASCII 'sqrt ' ile eşle ki PDF formülleriyle ASCII sorgular eşleşebilsin
    norm = norm.replace("\u221a", "sqrt ")
    # Türkçe noktalı büyük İ her zaman tek karakterli 'i' olmalıdır (Python'un 'i\u0307' tuzağını önler)
    norm = norm.replace("İ", "i")

    out_words: list[str] = []
    for raw_word in norm.split():
        if "I" in raw_word and any(ch in _TR_SPECIFIC_CHARS for ch in raw_word):
            raw_word = raw_word.replace("I", "ı")
        out_words.append(raw_word.lower().replace("\u0307", ""))
    return " ".join(out_words)


def tokenize_for_bm25(text: str) -> list[str]:
    """İngilizce teknik terimleri (`1/sqrt(d_k)`, `RAG-Sequence`, `28.4`, `DPR`) ve Türkçe karakterleri koruyan tokenizer.

    Bileşik teknik ifadeleri (`rag-sequence`, `1/sqrt`, `bge-m3`) hem tam biçimiyle hem de
    alt bileşenleriyle (`rag`, `sequence`, `sqrt`) üreterek hem tam eşleşme hem kısmi terim
    yakalama yeteneği sağlar.
    """
    if not text or not text.strip():
        return []

    lowered = _smart_lowercase(text)
    tokens: list[str] = []

    # 1. Parantezli matematiksel ifadeleri (ör. '1/sqrt(d_k)', 'sqrt(d_k)') tam formül tokenı olarak ekle
    for match in _FORMULA_TOKEN_RE.finditer(lowered):
        formula_tok = match.group(0)
        tokens.append(formula_tok)

    # 2. Genel bileşik teknik terimleri ve kelimeleri çıkar
    for match in _RAW_TOKEN_RE.finditer(lowered):
        tok = match.group(0).strip("._/-^")
        if not tok:
            continue

        is_compound = any(sep in tok for sep in (".", "_", "/", "-", "^"))
        if is_compound:
            tokens.append(tok)
            # Tire, kesir veya üs ayırıcılarından alt terimleri de ekle (ör. 'rag-sequence' -> 'rag', 'sequence'; '1/sqrt' -> 'sqrt')
            # Alt çizgili matematik değişkenlerini ('d_k', 'beta_1') bütün olarak da korur
            for sub in re.split(r"[/\-\^]+", tok):
                sub_clean = sub.strip("._")
                if sub_clean and sub_clean != tok and len(sub_clean) >= 2 and sub_clean not in _STOPWORDS:
                    tokens.append(sub_clean)
        else:
            if (len(tok) >= 2 or tok.isdigit()) and tok not in _STOPWORDS:
                tokens.append(tok)

    return tokens


@dataclass(slots=True)
class RetrievedChunk:
    """Arama katmanından dönen, tüm alt kanal skorlarını şeffafça taşıyan sonuç nesnesi."""

    chunk: Chunk
    rank: int
    score: float
    mode: SearchMode
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    note: str = ""  # modele parçayla birlikte iletilen uyarı (ör. eksik tablo)

    @property
    def prompt_text(self) -> str:
        return f"{self.note}\n{self.chunk.text}" if self.note else self.chunk.text


class _LuceneBM25(BM25Okapi):
    """`BM25Okapi` için Lucene/Elasticsearch standardı negatif olmayan IDF düzeltmesi.

    Klasik Robertson IDF formülü `ln((N - df + 0.5) / (df + 0.5))`, küçük korpuslarda
    (ör. N=1 veya N=2 parça yüklendiğinde df=1 için `ln(1.5/1.5) = 0.0`) sıfır veya negatif
    IDF üreterek eşleşen dokümanı yutar. `ln(1 + (N - df + 0.5) / (df + 0.5))` formülü ise
    büyük korpuslarda aynı sıralamayı korurken N>=1 her boyutta pozitif IDF garanti eder;
    eşleşmeyen dokümanların skoru ise frekans 0 olduğu için yine tam `0.0` kalır.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        self.idf = {
            word: math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            for word, freq in nd.items()
        }


class BM25Index:
    """Diske kalıcı (`bm25_chunks.json`), `IndexManager.SparseIndexHook` uyumlu BM25 indeksi."""

    def __init__(self, persist_dir: str | Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._chunks_path = self.persist_dir / "bm25_chunks.json"

        self._chunks: list[Chunk] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    def _rebuild_bm25(self) -> None:
        if not self._chunks:
            self._tokenized_corpus = []
            self._bm25 = None
            return
        self._tokenized_corpus = [
            tokenize_for_bm25(c.content_for_indexing) for c in self._chunks
        ]
        # Tüm dokümanlar boş token üretirse BM25Okapi sıfıra bölme hatası vermesin diye koruma
        if any(self._tokenized_corpus):
            self._bm25 = _LuceneBM25(self._tokenized_corpus)
        else:
            self._bm25 = None

    def _load(self) -> None:
        if not self._chunks_path.exists():
            return
        try:
            raw_items = json.loads(self._chunks_path.read_text(encoding="utf-8"))
            self._chunks = [dict_to_chunk(item) for item in raw_items]
            self._rebuild_bm25()
        except (OSError, KeyError, json.JSONDecodeError):
            self._chunks = []
            self._rebuild_bm25()

    def _save(self) -> None:
        """`bm25_chunks.json` dosyasını aynı dizinde geçici dosya + `fsync` + `os.replace` ile atomik yazar."""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        payload_text = json.dumps(
            [chunk_to_dict(c) for c in self._chunks], ensure_ascii=False, indent=2
        )
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.persist_dir), prefix=".bm25_chunks_", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload_text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self._chunks_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        """Parçaları ekler veya `chunk_id` eşleşirse günceller (`SparseIndexHook` uyumlu)."""
        if not chunks:
            return 0
        id_to_pos = {c.chunk_id: idx for idx, c in enumerate(self._chunks)}
        for ch in chunks:
            pos = id_to_pos.get(ch.chunk_id)
            if pos is not None:
                self._chunks[pos] = ch
            else:
                id_to_pos[ch.chunk_id] = len(self._chunks)
                self._chunks.append(ch)

        self._rebuild_bm25()
        self._save()
        return len(chunks)

    def delete_by_doc_hash(self, doc_hash: str) -> int:
        """Belirtilen `doc_hash` değerine ait parçaları BM25 korpusundan siler (`SparseIndexHook` uyumlu)."""
        if not self._chunks:
            return 0
        remaining = [c for c in self._chunks if c.doc_hash != doc_hash]
        deleted = len(self._chunks) - len(remaining)
        if deleted == 0:
            return 0
        self._chunks = remaining
        self._rebuild_bm25()
        self._save()
        return deleted

    def sync_from_vector_store(self, vector_store: BaseVectorStore) -> int:
        """Mevcut bir vektör deposundaki aktif parçalarla BM25 indeksini senkronize eder."""
        store_chunks = vector_store.get_all_chunks()
        self._chunks = list(store_chunks)
        self._rebuild_bm25()
        self._save()
        return len(self._chunks)

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Pozitif BM25 eşleşmesi (`score > 0`) olan ilk `top_k` parçayı döndürür.

        Kelime örtüşmesi hiç yoksa (ör. İngilizce korpusta saf Türkçe sorgu) sahte 0.0 skorlu
        parçalar döndürmek yerine boş liste döndürür; böylece RRF sıralamasını kirletmez.
        """
        if self._bm25 is None or not self._chunks or top_k <= 0:
            return []

        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        positive_indices = np.flatnonzero(scores > 0.0)
        if positive_indices.size == 0:
            return []

        sorted_pos = positive_indices[np.argsort(-scores[positive_indices])][:top_k]
        return [
            SearchHit(
                chunk=self._chunks[int(idx)],
                score=float(scores[int(idx)]),
                rank=rank,
            )
            for rank, idx in enumerate(sorted_pos, start=1)
        ]

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks = []
        self._tokenized_corpus = []
        self._bm25 = None
        if self._chunks_path.exists():
            self._chunks_path.unlink()


def reciprocal_rank_fusion(
    dense_hits: list[SearchHit],
    bm25_hits: list[SearchHit],
    *,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Dense ve BM25 sıralamalarını `1 / (rrf_k + rank)` formülüyle birleştirir."""
    if rrf_k <= 0:
        raise ValueError(f"rrf_k pozitif olmalıdır (verilen: {rrf_k}).")
    if top_k <= 0:
        return []

    by_id: dict[str, Chunk] = {}
    dense_map: dict[str, tuple[int, float]] = {}
    bm25_map: dict[str, tuple[int, float]] = {}

    for hit in dense_hits:
        cid = hit.chunk.chunk_id
        by_id[cid] = hit.chunk
        dense_map[cid] = (hit.rank, hit.score)

    for hit in bm25_hits:
        cid = hit.chunk.chunk_id
        by_id[cid] = hit.chunk
        bm25_map[cid] = (hit.rank, hit.score)

    fused_entries: list[tuple[float, float, float, str]] = []
    for cid in by_id:
        rrf_val = 0.0
        d_info = dense_map.get(cid)
        b_info = bm25_map.get(cid)

        if d_info is not None:
            rrf_val += 1.0 / (rrf_k + d_info[0])
        if b_info is not None:
            rrf_val += 1.0 / (rrf_k + b_info[0])

        d_tie = d_info[1] if d_info is not None else -1.0
        b_tie = b_info[1] if b_info is not None else -1.0
        fused_entries.append((rrf_val, d_tie, b_tie, cid))

    # Önce RRF skoru, eşitlikte Dense kosinüs skoru, sonra BM25 skoru ile deterministik sıralama
    fused_entries.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))

    results: list[RetrievedChunk] = []
    for rank, (rrf_val, _, _, cid) in enumerate(fused_entries[:top_k], start=1):
        d_info = dense_map.get(cid)
        b_info = bm25_map.get(cid)
        results.append(
            RetrievedChunk(
                chunk=by_id[cid],
                rank=rank,
                score=float(rrf_val),
                mode="hybrid",
                dense_score=d_info[1] if d_info is not None else None,
                dense_rank=d_info[0] if d_info is not None else None,
                bm25_score=b_info[1] if b_info is not None else None,
                bm25_rank=b_info[0] if b_info is not None else None,
                rrf_score=float(rrf_val),
            )
        )
    return results


class HybridRetriever:
    """`dense`, `bm25` ve `hybrid` (Dense + BM25 + RRF) modlarını tek arayüzde sunan arama motoru."""

    def __init__(
        self,
        vector_store: BaseVectorStore,
        bm25_index: BM25Index,
        embedder: OllamaEmbedder,
        *,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int = 5,
        candidate_k: int | None = None,
        query_embedding: np.ndarray | None = None,
    ) -> list[RetrievedChunk]:
        """Seçilen arama moduna göre en alakalı `top_k` parçayı döndürür."""
        if top_k <= 0:
            return []

        if mode == "bm25":
            bm25_hits = self.bm25_index.search(query, top_k=top_k)
            return [
                RetrievedChunk(
                    chunk=h.chunk,
                    rank=h.rank,
                    score=h.score,
                    mode="bm25",
                    bm25_score=h.score,
                    bm25_rank=h.rank,
                )
                for h in bm25_hits
            ]

        q_vec = query_embedding if query_embedding is not None else self.embedder.embed_query(query)

        if mode == "dense":
            dense_hits = self.vector_store.search(q_vec, top_k=top_k)
            return [
                RetrievedChunk(
                    chunk=h.chunk,
                    rank=h.rank,
                    score=h.score,
                    mode="dense",
                    dense_score=h.score,
                    dense_rank=h.rank,
                )
                for h in dense_hits
            ]

        if mode == "hybrid":
            # RRF birleştirmesi için her iki kanaldan daha geniş aday havuzu (varsayılan max(top_k*4, 20)) çekilir
            pool_k = candidate_k if candidate_k is not None else max(top_k * 4, 20)
            dense_candidates = self.vector_store.search(q_vec, top_k=pool_k)
            bm25_candidates = self.bm25_index.search(query, top_k=pool_k)
            return reciprocal_rank_fusion(
                dense_candidates,
                bm25_candidates,
                rrf_k=self.rrf_k,
                top_k=top_k,
            )

        raise ValueError(
            f"Geçersiz arama modu: {mode!r}. Geçerli seçenekler: 'dense', 'bm25', 'hybrid'."
        )

    def compare_modes(
        self,
        query: str,
        *,
        top_k: int = 5,
    ) -> dict[SearchMode, list[RetrievedChunk]]:
        """Aynı sorguyu tek bir embedding çağrısıyla `dense`, `bm25` ve `hybrid` modlarında karşılaştırır."""
        q_vec = self.embedder.embed_query(query)
        return {
            "dense": self.search(query, mode="dense", top_k=top_k, query_embedding=q_vec),
            "bm25": self.search(query, mode="bm25", top_k=top_k),
            "hybrid": self.search(query, mode="hybrid", top_k=top_k, query_embedding=q_vec),
        }
