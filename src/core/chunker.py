"""Doküman parçalama (Chunking) stratejileri: Sabit (Fixed) vs Yapısal (Heading/Paragraph-Aware).

Her üretilen `Chunk` nesnesi:
- `source`   : Kaynak dosya adı
- `page`     : 1-tabanlı sayfa numarası
- `doc_hash` : Kaynak dosyanın SHA-256 özeti (kademeli indeksleme ve silme için)
bilgilerini eksiksiz taşır.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from src.core.ingest import PageDocument

ChunkStrategy = Literal["fixed", "structural"]

# Markdown başlıkları (# Başlık) veya akademik makale bölüm başlıkları (ör. "3.2.1 Scaled Dot-Product Attention", "Abstract")
_HEADING_LINE_RE = re.compile(
    r"^(?:"
    r"#{1,6}\s+\S.*"
    r"|(?:Abstract|Introduction|Background|Conclusion|Conclusions|References|Acknowledgments|Appendix)\b.*"
    r"|\d+(?:\.\d+){0,3}\s+[A-Z][A-Za-z0-9\-:, ()]{2,80}"
    r")$"
)

# Cümle sonu bölme deseni (kısaltmaları mümkün olduğunca koruyarak . ! ? sonrası boşluk)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9\"'(\[])")


@dataclass(slots=True)
class Chunk:
    """Vektör ve BM25 indekslemesine hazır tek bir metin parçası."""

    chunk_id: str
    text: str
    source: str
    page: int
    doc_hash: str
    chunk_index: int
    strategy: str = "structural"
    section_heading: str = ""
    contextual_prefix: str = ""

    @property
    def content_for_indexing(self) -> str:
        """Contextual Retrieval aktifse bağlam eklenmiş metni, değilse ham metni döndürür."""
        if self.contextual_prefix:
            return f"{self.contextual_prefix.strip()}\n\n{self.text}"
        return self.text

    @property
    def metadata(self) -> dict[str, str | int]:
        """Vektör veritabanlarına kaydedilecek standart metadata sözlüğü."""
        meta: dict[str, str | int] = {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "page": self.page,
            "doc_hash": self.doc_hash,
            "chunk_index": self.chunk_index,
            "strategy": self.strategy,
        }
        if self.section_heading:
            meta["section_heading"] = self.section_heading
        return meta


def _validate_params(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size pozitif bir tam sayı olmalıdır (verilen: {chunk_size}).")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap negatif olamaz (verilen: {chunk_overlap}).")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}), chunk_size ({chunk_size}) değerinden küçük olmalıdır."
        )


def _make_chunk_id(doc_hash: str, page: int, chunk_index: int, strategy: str) -> str:
    short_hash = doc_hash[:12] if doc_hash else "nohash"
    return f"{short_hash}_{strategy[:3]}_p{page}_c{chunk_index}"


def chunk_fixed(
    pages: list[PageDocument],
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Sabit karakter pencereli bölme (Fixed-size sliding window).

    Öğretici karşılaştırma için referans yöntemdir: çok hızlıdır ancak başlık, paragraf,
    cümle ve hatta kelime sınırlarını dikkate almadan karakter sayısına göre keser.
    """
    _validate_params(chunk_size, chunk_overlap)
    step = chunk_size - chunk_overlap
    chunks: list[Chunk] = []
    global_idx = 0

    for page_doc in pages:
        text = page_doc.text.strip()
        if not text:
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            window = text[start : start + chunk_size].strip()
            if window:
                chunks.append(
                    Chunk(
                        chunk_id=_make_chunk_id(page_doc.doc_hash, page_doc.page, global_idx, "fixed"),
                        text=window,
                        source=page_doc.source,
                        page=page_doc.page,
                        doc_hash=page_doc.doc_hash,
                        chunk_index=global_idx,
                        strategy="fixed",
                    )
                )
                global_idx += 1

            if start + chunk_size >= text_len:
                break
            start += step

    return chunks


def _split_oversized_unit(unit: str, chunk_size: int) -> list[str]:
    """Tek başına `chunk_size` sınırını aşan bir paragrafı önce cümle, sonra kelime sınırlarından böler."""
    if len(unit) <= chunk_size:
        return [unit]

    # 1. Tekil satır sonlarına göre bölmeyi dene
    if "\n" in unit:
        sub_parts: list[str] = []
        for line in unit.split("\n"):
            line = line.strip()
            if not line:
                continue
            if len(line) <= chunk_size:
                sub_parts.append(line)
            else:
                sub_parts.extend(_split_by_sentences_or_words(line, chunk_size))
        return sub_parts

    return _split_by_sentences_or_words(unit, chunk_size)


def _split_by_sentences_or_words(text: str, chunk_size: int) -> list[str]:
    """Cümle sınırlarını koruyarak, cümle de sığmıyorsa kelime sınırlarından böler."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) > 1:
        packed: list[str] = []
        for sent in sentences:
            if len(sent) <= chunk_size:
                packed.append(sent)
            else:
                packed.extend(_split_by_words(sent, chunk_size))
        return packed
    return _split_by_words(text, chunk_size)


def _split_by_words(text: str, chunk_size: int) -> list[str]:
    """Kelimeleri ortadan bölmeden `chunk_size` içine sığdırır; tek kelime dahi aşarsa karakter böler."""
    words = text.split()
    if not words:
        return []

    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        if len(word) > chunk_size:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_len = 0
            for i in range(0, len(word), chunk_size):
                pieces.append(word[i : i + chunk_size])
            continue

        add_len = len(word) if not current else len(word) + 1
        if current_len + add_len <= chunk_size:
            current.append(word)
            current_len += add_len
        else:
            pieces.append(" ".join(current))
            current = [word]
            current_len = len(word)

    if current:
        pieces.append(" ".join(current))
    return pieces


def _extract_semantic_units(page_text: str, chunk_size: int) -> list[tuple[str, str]]:
    """Sayfa metnini (birim_metni, aktif_başlık) çiftlerine ayırır.

    Başlık satırlarının tek başına 20 karakterlik yetim chunk olmasını önlemek için
    başlığı takip eden ilk anlamlı birimle birleştirir veya aktif başlık olarak izler.
    """
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page_text) if p.strip()]
    units: list[tuple[str, str]] = []
    active_heading = ""
    pending_heading = ""

    for para in raw_paragraphs:
        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        if not lines:
            continue

        # Tek satırlık başlık paragrafı
        if len(lines) == 1 and _HEADING_LINE_RE.match(lines[0]):
            active_heading = lines[0].lstrip("#").strip()
            pending_heading = lines[0]
            continue

        # Paragrafın ilk satırı başlık, devamı gövde ise
        if len(lines) > 1 and _HEADING_LINE_RE.match(lines[0]):
            active_heading = lines[0].lstrip("#").strip()

        if pending_heading:
            combined = f"{pending_heading}\n{para}"
            pending_heading = ""
        else:
            combined = para

        for piece in _split_oversized_unit(combined, chunk_size):
            units.append((piece, active_heading))

    if pending_heading:
        units.append((pending_heading, active_heading))

    return units


def _build_word_safe_overlap(text: str, chunk_overlap: int) -> str:
    """Önceki parçanın sonundan kelime ortasını kesmeden en fazla `chunk_overlap` karakterlik kuyruk alır."""
    if chunk_overlap <= 0 or not text:
        return ""
    if len(text) <= chunk_overlap:
        return text

    tail = text[-chunk_overlap:]
    # İlk boşluktan sonrasını alarak yarım kalmış kelimeyi temizle
    first_space = tail.find(" ")
    if 0 <= first_space < len(tail) - 1:
        return tail[first_space + 1 :].strip()
    return tail.strip()


def chunk_structural(
    pages: list[PageDocument],
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Başlık, paragraf ve cümle sınırlarına duyarlı + kelime güvenli overlap'li bölme."""
    _validate_params(chunk_size, chunk_overlap)
    chunks: list[Chunk] = []
    global_idx = 0
    carry_heading = ""

    for page_doc in pages:
        text = page_doc.text.strip()
        if not text:
            continue

        units = _extract_semantic_units(text, chunk_size)
        current_parts: list[str] = []
        current_len = 0
        chunk_heading = carry_heading

        for unit_text, unit_heading in units:
            if unit_heading:
                carry_heading = unit_heading
                if not current_parts:
                    chunk_heading = unit_heading

            # Yeni bir ana başlık geldiğinde ve mevcut tampondaki içerik yeterince anlamlıysa yeni chunk başlat
            is_new_heading_block = bool(
                unit_heading
                and current_parts
                and unit_text.startswith(("#", unit_heading))
                and current_len >= max(128, chunk_size // 3)
            )

            sep_len = 2 if current_parts else 0
            would_exceed = (current_len + sep_len + len(unit_text)) > chunk_size

            if current_parts and (would_exceed or is_new_heading_block):
                assembled = "\n\n".join(current_parts).strip()
                chunks.append(
                    Chunk(
                        chunk_id=_make_chunk_id(
                            page_doc.doc_hash, page_doc.page, global_idx, "structural"
                        ),
                        text=assembled,
                        source=page_doc.source,
                        page=page_doc.page,
                        doc_hash=page_doc.doc_hash,
                        chunk_index=global_idx,
                        strategy="structural",
                        section_heading=chunk_heading,
                    )
                )
                global_idx += 1

                # Yeni başlık geçişi değilse, bağlam sürekliliği için kelime güvenli overlap taşı
                overlap_tail = "" if is_new_heading_block else _build_word_safe_overlap(assembled, chunk_overlap)
                if overlap_tail and (len(overlap_tail) + 2 + len(unit_text) <= chunk_size):
                    current_parts = [overlap_tail, unit_text]
                    current_len = len(overlap_tail) + 2 + len(unit_text)
                else:
                    current_parts = [unit_text]
                    current_len = len(unit_text)
                chunk_heading = carry_heading
            else:
                current_parts.append(unit_text)
                current_len += sep_len + len(unit_text)

        if current_parts:
            assembled = "\n\n".join(current_parts).strip()
            if assembled:
                chunks.append(
                    Chunk(
                        chunk_id=_make_chunk_id(
                            page_doc.doc_hash, page_doc.page, global_idx, "structural"
                        ),
                        text=assembled,
                        source=page_doc.source,
                        page=page_doc.page,
                        doc_hash=page_doc.doc_hash,
                        chunk_index=global_idx,
                        strategy="structural",
                        section_heading=chunk_heading,
                    )
                )
                global_idx += 1

    return chunks


def chunk_documents(
    pages: list[PageDocument],
    *,
    strategy: ChunkStrategy = "structural",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Seçilen stratejiye (`structural` veya `fixed`) göre doküman sayfalarını parçalar."""
    if strategy == "fixed":
        return chunk_fixed(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if strategy == "structural":
        return chunk_structural(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    raise ValueError(f"Bilinmeyen chunking stratejisi: {strategy!r}. ('structural' veya 'fixed' kullanın).")
