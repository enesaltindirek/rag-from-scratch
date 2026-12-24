"""Çoklu format doküman okuma, güvenlik doğrulaması ve hata toleranslı metin çıkarımı.

Desteklenen formatlar:
- .pdf  (pymupdf — sayfa bazlı metin çıkarımı + taranmış/metinsiz PDF tespiti)
- .docx (python-docx — başlık, paragraf ve tablo çıkarımı)
- .txt  (standart kütüphane — UTF-8 / Türkçe kodlama yedekli)
- .md   (standart kütüphane — Markdown başlık yapısını koruyarak okuma)
- .csv  (opsiyonel — standart kütüphane ile satır bazlı okunabilir metin dönüşümü)
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.core.tables import PageTable, find_page_tables, table_block_numbers

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".md", ".docx", ".csv"})
DEFAULT_MAX_FILE_SIZE_MB: float = 25.0
MIN_PDF_TEXT_CHARS: int = 25

# PDF fontlarının tek karaktere birleştirdiği Latin harfler (ör. "\ufb01" -> "fi"). Ayrılmazsa BM25
# "classi\ufb01cation" kelimesini "classi" + "cation" olarak böler. Tam NFKC bilinçli olarak kullanılmaz:
# matematik sembollerini de dönüştürür (ör. "\u03f5" -> "\u03b5", "\u00b2" -> "2").
_LIGATURE_MAP: dict[int, str] = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)

# Windows ayrılmış cihaz adları (uzantılı veya uzantısız tehlikeli dosya adları)
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class UnsafeFilePathError(ValueError):
    """Path traversal veya geçersiz/tehlikeli dosya adı tespit edildiğinde fırlatılır."""


@dataclass(slots=True)
class PageDocument:
    """Tek bir doküman sayfasını (veya tek sayfalık metin belgesini) temsil eder."""

    text: str
    source: str
    page: int
    doc_hash: str


@dataclass(slots=True)
class IngestResult:
    """Bir dosyayı okuma işleminin çökmeden döndürdüğü yapılandırılmış sonuç."""

    source: str
    file_path: str
    doc_hash: str = ""
    pages: list[PageDocument] = field(default_factory=list)
    total_pages: int = 0
    total_chars: int = 0
    skipped: bool = False
    error_code: str | None = None
    warnings: list[str] = field(default_factory=list)


def sanitize_filename(filename: str) -> str:
    """Dışarıdan (ör. web arayüzünden veya CLI'dan) gelen dosya adını doğrular.

    Path traversal (`..`, `/`, `\\`, sürücü harfi `:`), null byte ve Windows ayrılmış
    cihaz adlarını engeller. Güvenli değilse `UnsafeFilePathError` fırlatır.
    """
    if not filename or not filename.strip():
        raise UnsafeFilePathError("Dosya adı boş olamaz.")

    if "\x00" in filename or any(ord(ch) < 32 for ch in filename):
        raise UnsafeFilePathError("Dosya adında geçersiz kontrol karakteri tespit edildi.")

    normalized_lower = filename.lower()
    if "%2e%2e" in normalized_lower or "%2f" in normalized_lower or "%5c" in normalized_lower:
        raise UnsafeFilePathError(f"URL kodlu path traversal girişimi engellendi: {filename!r}")

    if "/" in filename or "\\" in filename or ":" in filename:
        raise UnsafeFilePathError(
            f"Dosya adı dizin ayırıcı veya sürücü öneki içeremez (path traversal engeli): {filename!r}"
        )

    cleaned = filename.strip()
    if cleaned in {".", ".."} or ".." in Path(cleaned).parts:
        raise UnsafeFilePathError(f"Üst dizine geçiş ('..') engellendi: {filename!r}")

    if cleaned.endswith(".") or cleaned.endswith(" "):
        raise UnsafeFilePathError(f"Windows için geçersiz dosya adı sonu: {filename!r}")

    stem_upper = Path(cleaned).stem.upper()
    if stem_upper in _WINDOWS_RESERVED_NAMES:
        raise UnsafeFilePathError(f"Windows ayrılmış cihaz adı kullanılamaz: {filename!r}")

    if not re.fullmatch(r"[\w\-. ()\[\]çğıöşüÇĞİÖŞÜ]+", cleaned):
        raise UnsafeFilePathError(f"Dosya adında izin verilmeyen özel karakterler var: {filename!r}")

    return cleaned


def validate_safe_path(file_path: str | Path, allowed_root: str | Path | None = None) -> Path:
    """Dosya yolunu path traversal saldırılarına karşı doğrular ve çözümlenmiş `Path` döndürür.

    - Ham yolda `..` bileşeni veya null byte varsa doğrudan `UnsafeFilePathError` fırlatır.
    - `allowed_root` verilmişse, sembolik linkler çözümlendikten sonra bile hedef dosyanın
      izin verilen kök dizin içinde kaldığını (`is_relative_to`) garanti eder.
    """
    raw_str = str(file_path)
    if not raw_str or "\x00" in raw_str:
        raise UnsafeFilePathError("Geçersiz veya boş dosya yolu.")

    raw_path = Path(raw_str)
    if ".." in raw_path.parts:
        raise UnsafeFilePathError(f"Path traversal ('..') girişimi engellendi: {raw_str!r}")

    resolved = raw_path.resolve()

    if allowed_root is not None:
        root_resolved = Path(allowed_root).resolve()
        if not resolved.is_relative_to(root_resolved):
            raise UnsafeFilePathError(
                f"Dosya izin verilen kök dizinin ({root_resolved}) dışına çıkıyor: {resolved}"
            )

    # Dosya adının kendisini de Windows ve karakter kurallarına göre doğrula
    sanitize_filename(resolved.name)
    return resolved


def compute_sha256(file_path: Path) -> str:
    """Dosya içeriğinin deterministik SHA-256 özetini (hex) hesaplar."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _normalize_page_text(text: str) -> str:
    """PDF/belge metinlerindeki bozuk satır sonlarını ve aşırı boşlukları temizler."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = text.translate(_LIGATURE_MAP)
    # Satır içi aşırı boşlukları daralt, ancak paragraf ayrımlarını (\n\n) koru
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _read_text_with_fallback(file_path: Path) -> tuple[str, list[str]]:
    """UTF-8 öncelikli, Türkçe Windows (cp1254) yedekli güvenli düz metin okuyucu."""
    warnings: list[str] = []
    raw_bytes = file_path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
        try:
            decoded = raw_bytes.decode(encoding)
            if encoding not in ("utf-8-sig", "utf-8"):
                warnings.append(
                    f"'{file_path.name}' UTF-8 değil; '{encoding}' karakter kodlamasıyla okundu."
                )
            return decoded, warnings
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace"), [
        f"'{file_path.name}' içinde çözümlenemeyen karakterler değiştirilerek okundu."
    ]


def _extract_pdf(file_path: Path, source: str, doc_hash: str) -> tuple[list[PageDocument], int, list[str]]:
    """PyMuPDF (`import pymupdf`) blok tabanlı sayfa çıkarımı.

    `get_text("blocks")` kullanarak PDF içindeki görsel satır kırılmalarını (line-wrap)
    ve tireli satır sonlarını (`trans-\\nformer`) aynı paragraf içinde birleştirir;
    gerçek paragraf ve başlık bloklarını ise `\\n\\n` ile korur.
    """
    import pymupdf

    warnings: list[str] = []
    pages: list[PageDocument] = []

    with pymupdf.open(file_path) as pdf_doc:
        total_pages = len(pdf_doc)
        if total_pages == 0:
            return [], 0, [f"'{source}' hiçbir sayfa içermiyor (0 sayfa)."]

        empty_page_numbers: list[int] = []
        last_table: PageTable | None = None
        for idx in range(total_pages):
            page_num = idx + 1
            raw_blocks = pdf_doc[idx].get_text("blocks") or []
            try:
                tables = find_page_tables(pdf_doc[idx], [b for b in raw_blocks if b[6] == 0], last_table)
            except Exception as exc:  # Tablo okunamazsa doküman yine düz metniyle indekslenir
                tables = []
                warnings.append(f"'{source}' s.{page_num}: tablo okunamadı, düz metin kullanıldı ({exc}).")
            last_table = tables[-1] if tables else None
            words = pdf_doc[idx].get_text("words") if tables else []
            table_blocks = {n: t for t in tables for n in table_block_numbers(t, words)}
            written: list[PageTable] = []
            paragraph_blocks: list[str] = []

            for blk in raw_blocks:
                # blk: (x0, y0, x1, y1, text, block_no, block_type); block_type == 0 metin bloğudur
                if len(blk) >= 7 and blk[6] != 0:
                    continue
                if table := table_blocks.get(blk[5]):
                    if not any(table is t for t in written):
                        written.append(table)
                        paragraph_blocks += [row.translate(_LIGATURE_MAP) for row in table.rows]
                    continue
                blk_text = str(blk[4] or "").replace("\r\n", "\n").replace("\r", "\n").strip()
                if not blk_text:
                    continue
                # Tire birleştirmeden önce ayır ki "\ufb01" ile başlayan/biten satırlar da eşleşsin
                blk_text = blk_text.translate(_LIGATURE_MAP)
                # Satır sonu tirelemelerini birleştir (ör. "atten-\ntion" -> "attention")
                blk_text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", blk_text)
                # Aynı paragraf bloğu içindeki görsel satır sonlarını tek boşluğa çevir
                unwrapped = " ".join(
                    line.strip() for line in blk_text.split("\n") if line.strip()
                )
                if unwrapped:
                    paragraph_blocks.append(unwrapped)

            cleaned = _normalize_page_text("\n\n".join(paragraph_blocks))
            if cleaned:
                pages.append(
                    PageDocument(
                        text=cleaned,
                        source=source,
                        page=page_num,
                        doc_hash=doc_hash,
                    )
                )
            else:
                empty_page_numbers.append(page_num)

    total_extracted_chars = sum(len(p.text) for p in pages)
    if total_extracted_chars < MIN_PDF_TEXT_CHARS:
        return (
            [],
            total_pages,
            [
                f"'{source}' boş veya taranmış (OCR / metin katmanı bulunmayan) bir PDF. "
                f"({total_pages} sayfadan yalnızca {total_extracted_chars} karakter çıkarılabildi)."
            ],
        )

    if empty_page_numbers:
        warnings.append(
            f"'{source}' içinde metin bulunmayan {len(empty_page_numbers)} sayfa atlandı: {empty_page_numbers}"
        )

    return pages, total_pages, warnings


def _extract_docx(file_path: Path, source: str, doc_hash: str) -> tuple[list[PageDocument], int, list[str]]:
    """python-docx ile başlık hiyerarşisini ve tabloları koruyarak DOCX okuma."""
    from docx import Document

    doc = Document(str(file_path))
    blocks: list[str] = []

    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        style_name = (para.style.name if para.style else "").lower()
        if style_name.startswith("heading"):
            digits = "".join(ch for ch in style_name if ch.isdigit())
            level = min(max(int(digits), 1), 6) if digits else 2
            blocks.append(f"{'#' * level} {txt}")
        else:
            blocks.append(txt)

    for table in doc.tables:
        table_lines: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                table_lines.append(" | ".join(cells))
        if table_lines:
            blocks.append("\n".join(table_lines))

    combined = _normalize_page_text("\n\n".join(blocks))
    if not combined:
        return [], 1, [f"'{source}' DOCX belgesinde okunabilir metin bulunamadı."]

    return [PageDocument(text=combined, source=source, page=1, doc_hash=doc_hash)], 1, []


def _extract_csv(file_path: Path, source: str, doc_hash: str) -> tuple[list[PageDocument], int, list[str]]:
    """CSV satırlarını RAG aramasına uygun 'Sütun: Değer' metnine dönüştürür."""
    raw_text, warnings = _read_text_with_fallback(file_path)
    lines = [line for line in raw_text.splitlines() if line.strip()]
    if not lines:
        return [], 1, [*warnings, f"'{source}' CSV dosyası boş."]

    reader = csv.reader(lines)
    rows = list(reader)
    if not rows:
        return [], 1, [*warnings, f"'{source}' CSV dosyasında satır bulunamadı."]

    headers = [h.strip() or f"col_{i + 1}" for i, h in enumerate(rows[0])]
    formatted_rows: list[str] = []
    for row_idx, row in enumerate(rows[1:], start=1):
        pairs = [
            f"{headers[i] if i < len(headers) else f'col_{i + 1}'}: {val.strip()}"
            for i, val in enumerate(row)
            if val.strip()
        ]
        if pairs:
            formatted_rows.append(f"Satır {row_idx} — " + " | ".join(pairs))

    # Yalnızca tek satırlık başlıksız/tek kayıtlı CSV ise ilk satırı da koru
    if not formatted_rows and any(cell.strip() for cell in rows[0]):
        formatted_rows.append(" | ".join(cell.strip() for cell in rows[0] if cell.strip()))

    combined = _normalize_page_text("\n\n".join(formatted_rows))
    if not combined:
        return [], 1, [*warnings, f"'{source}' CSV dosyasında anlamlı veri bulunamadı."]

    return [PageDocument(text=combined, source=source, page=1, doc_hash=doc_hash)], 1, warnings


def ingest_file(
    file_path: str | Path,
    *,
    allowed_root: str | Path | None = None,
    max_file_size_mb: float | None = None,
) -> IngestResult:
    """Tek bir dosyayı güvenli biçimde okur; hatalarda çökmeden `IngestResult` döndürür."""
    raw_str = str(file_path)
    fallback_name = Path(raw_str).name or raw_str

    if max_file_size_mb is None:
        max_file_size_mb = float(os.getenv("MAX_FILE_SIZE_MB", str(DEFAULT_MAX_FILE_SIZE_MB)))

    # 1. Güvenlik & Path Traversal Kontrolü
    try:
        safe_path = validate_safe_path(file_path, allowed_root=allowed_root)
    except UnsafeFilePathError as exc:
        return IngestResult(
            source=fallback_name,
            file_path=raw_str,
            skipped=True,
            error_code="UNSAFE_PATH",
            warnings=[f"Güvenlik engeli: {exc}"],
        )

    source = safe_path.name

    # 2. Dosya Varlığı Kontrolü
    if not safe_path.exists() or not safe_path.is_file():
        return IngestResult(
            source=source,
            file_path=str(safe_path),
            skipped=True,
            error_code="FILE_NOT_FOUND",
            warnings=[f"Dosya bulunamadı: '{safe_path}'"],
        )

    # 3. Uzantı Kontrolü
    ext = safe_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported_str = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return IngestResult(
            source=source,
            file_path=str(safe_path),
            skipped=True,
            error_code="UNSUPPORTED_FORMAT",
            warnings=[
                f"Desteklenmeyen dosya formatı: '{ext or '(uzantısız)'}' ({source}). "
                f"Desteklenen formatlar: {supported_str}"
            ],
        )

    # 4. Dosya Boyutu Kontrolü (Boş dosya veya limit aşımı)
    size_bytes = safe_path.stat().st_size
    if size_bytes == 0:
        return IngestResult(
            source=source,
            file_path=str(safe_path),
            skipped=True,
            error_code="EMPTY_FILE",
            warnings=[f"'{source}' dosyası tamamen boş (0 bayt)."],
        )

    size_mb = size_bytes / (1024 * 1024)
    if size_mb > max_file_size_mb:
        fmt = ".3f" if max_file_size_mb < 0.1 else ".2f"
        return IngestResult(
            source=source,
            file_path=str(safe_path),
            skipped=True,
            error_code="FILE_TOO_LARGE",
            warnings=[
                f"Dosya boyutu sınırını aşıyor: '{source}' "
                f"({size_mb:{fmt}} MB > limit {max_file_size_mb:{fmt}} MB)."
            ],
        )

    # 5. SHA-256 İçerik Özeti (Kademeli indeksleme için)
    doc_hash = compute_sha256(safe_path)

    # 6. Uzantıya Göre Hata Toleranslı Metin Çıkarımı
    try:
        if ext == ".pdf":
            pages, total_pages, warnings = _extract_pdf(safe_path, source, doc_hash)
            if not pages:
                return IngestResult(
                    source=source,
                    file_path=str(safe_path),
                    doc_hash=doc_hash,
                    total_pages=total_pages,
                    skipped=True,
                    error_code="EMPTY_OR_SCANNED_PDF",
                    warnings=warnings,
                )
        elif ext == ".docx":
            pages, total_pages, warnings = _extract_docx(safe_path, source, doc_hash)
            if not pages:
                return IngestResult(
                    source=source,
                    file_path=str(safe_path),
                    doc_hash=doc_hash,
                    total_pages=total_pages,
                    skipped=True,
                    error_code="EMPTY_CONTENT",
                    warnings=warnings,
                )
        elif ext == ".csv":
            pages, total_pages, warnings = _extract_csv(safe_path, source, doc_hash)
            if not pages:
                return IngestResult(
                    source=source,
                    file_path=str(safe_path),
                    doc_hash=doc_hash,
                    total_pages=total_pages,
                    skipped=True,
                    error_code="EMPTY_CONTENT",
                    warnings=warnings,
                )
        else:  # .txt veya .md
            raw_text, warnings = _read_text_with_fallback(safe_path)
            cleaned = _normalize_page_text(raw_text)
            if not cleaned:
                return IngestResult(
                    source=source,
                    file_path=str(safe_path),
                    doc_hash=doc_hash,
                    total_pages=1,
                    skipped=True,
                    error_code="EMPTY_CONTENT",
                    warnings=[*warnings, f"'{source}' dosyası yalnızca boşluk içeriyor."],
                )
            pages = [PageDocument(text=cleaned, source=source, page=1, doc_hash=doc_hash)]
            total_pages = 1
    except Exception as exc:
        return IngestResult(
            source=source,
            file_path=str(safe_path),
            doc_hash=doc_hash,
            skipped=True,
            error_code="CORRUPTED_OR_READ_ERROR",
            warnings=[f"'{source}' okunurken beklenmeyen biçim hatası oluştu: {exc}"],
        )

    total_chars = sum(len(p.text) for p in pages)
    return IngestResult(
        source=source,
        file_path=str(safe_path),
        doc_hash=doc_hash,
        pages=pages,
        total_pages=total_pages,
        total_chars=total_chars,
        skipped=False,
        warnings=warnings,
    )


def ingest_directory(
    dir_path: str | Path,
    *,
    max_file_size_mb: float | None = None,
) -> list[IngestResult]:
    """Bir klasördeki dosyaları (`.gitkeep` hariç) alfabetik sırayla okur."""
    root = Path(dir_path).resolve()
    if not root.exists() or not root.is_dir():
        return []

    results: list[IngestResult] = []
    for entry in sorted(root.iterdir()):
        if entry.is_file() and entry.name != ".gitkeep":
            results.append(
                ingest_file(entry, allowed_root=root, max_file_size_mb=max_file_size_mb)
            )
    return results
