"""Anthropic Contextual Retrieval yaklaşımı (Opsiyonel + Disk Önbellekli + Maliyet Analizli).

Neden Contextual Retrieval?
Standart parçalamada tek bir chunk ("Model WMT 2014 EN-DE görevinde 28.4 BLEU elde etti")
tek başına hangi modelden veya makalenin hangi bölümünden bahsettiğini kaybedebilir.
Contextual Retrieval, indeksleme öncesinde her parçanın başına belgenin bütününden türetilen
1–2 cümlelik kısa bir konumlandırıcı açıklama ekler (`chunk.contextual_prefix`).

Neden Varsayılan Kapalı (`USE_CONTEXTUAL_RETRIEVAL=false`) ve Disk Cache'li?
- N parçalı bir korpusta ilk indekslemede N adet LLM çağrısı gerekir (maliyet + rate-limit gecikmesi).
- Disk önbelleği (`.eval_cache/contextual_cache.json`), aynı `(model, doc_hash, chunk_metni)`
  için üretilen bağlamı saklar; böylece farklı vektör depolarını (`numpy`, `chroma`, `faiss`, `pgvector`)
  denerken tekrar API çağrısı ve token harcaması yapılmaz.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from google.genai import types

from src.core.chunker import Chunk
from src.core.config import (
    PROJECT_ROOT,
    Settings,
    build_thinking_config,
    call_with_retry,
    get_gemini_client,
)
from src.core.ingest import PageDocument

# Bağlam üretiminde tüm dokümanı tekrar tekrar devasa boyutta göndermemek için makul özet penceresi
MAX_DOC_CONTEXT_CHARS: int = 12_000

_CONTEXT_PROMPT_TEMPLATE = """Aşağıda '{source}' başlıklı dokümanın genel özeti/başlangıç bölümü ve bu dokümandan alınmış tek bir metin parçası (chunk) verilmiştir.

<document_overview>
{doc_overview}
</document_overview>

<chunk>
{chunk_text}
</chunk>

Görev: Bu parçayı arama indeksinde (BM25 ve vektör arama) daha iyi bulabilmek için, parçanın dokümanın neresine ve hangi konuya ait olduğunu belirten KISA (en fazla 1-2 cümlelik) bir bağlam açıklaması yaz. Parçayı tekrar etme, yorum katma ve yalnızca bağlam cümlesini döndür."""


@dataclass(slots=True)
class ContextualCostEstimate:
    """Contextual Retrieval açık vs kapalı olduğunda beklenen çağrı, token ve süre analizi."""

    total_chunks: int
    cached_chunks: int
    uncached_chunks: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cold_seconds_at_60rpm: float
    estimated_warm_seconds: float


@dataclass(slots=True)
class ContextualRunStats:
    """`enrich_chunks_with_context` çalışmasının ölçülebilir özeti."""

    enabled: bool
    total_chunks: int
    api_calls: int
    cache_hits: int
    elapsed_ms: float


def _make_cache_key(model_name: str, doc_hash: str, chunk_text: str) -> str:
    raw = f"{model_name}::{doc_hash}::{chunk_text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_cache(cache_file: Path) -> dict[str, str]:
    if not cache_file.exists():
        return {}
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_cache(cache_file: Path, cache_data: dict[str, str]) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_suffix(".tmp")
    tmp_file.write_text(json.dumps(cache_data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_file.replace(cache_file)


def _build_doc_overviews(pages: list[PageDocument]) -> dict[str, str]:
    """Her `doc_hash` için dokümanın başından `MAX_DOC_CONTEXT_CHARS` karakterlik genel bakış derler."""
    grouped: dict[str, list[str]] = {}
    current_lens: dict[str, int] = {}

    for page in pages:
        h = page.doc_hash
        used = current_lens.get(h, 0)
        if used >= MAX_DOC_CONTEXT_CHARS:
            continue
        remaining = MAX_DOC_CONTEXT_CHARS - used
        snippet = page.text[:remaining]
        grouped.setdefault(h, []).append(f"[Sayfa {page.page}]\n{snippet}")
        current_lens[h] = used + len(snippet)

    return {h: "\n\n".join(parts) for h, parts in grouped.items()}


def estimate_contextual_cost(
    chunks: list[Chunk],
    pages: list[PageDocument],
    *,
    model_name: str | None = None,
    cache_dir: Path | None = None,
    assumed_rpm: int = 60,
) -> ContextualCostEstimate:
    """API anahtarı gerektirmeden gerçek chunk'lar üzerinden maliyet ve süre farkını hesaplar."""
    settings = Settings.from_env()
    resolved_model = model_name or settings.gemini_model
    resolved_cache_dir = cache_dir or settings.eval_cache_dir
    cache_data = _load_cache(resolved_cache_dir / "contextual_cache.json")
    overviews = _build_doc_overviews(pages)

    cached = 0
    uncached = 0
    est_in_tokens = 0
    est_out_tokens = 0

    for ch in chunks:
        key = _make_cache_key(resolved_model, ch.doc_hash, ch.text)
        if key in cache_data:
            cached += 1
        else:
            uncached += 1
            overview_chars = len(overviews.get(ch.doc_hash, ""))
            # Yaklaşık 1 token ≈ 4 karakter kuralı + şablon yükü (~90 token)
            est_in_tokens += (overview_chars + len(ch.text)) // 4 + 90
            est_out_tokens += 55

    cold_seconds = round((uncached / max(assumed_rpm, 1)) * 60.0, 1) if uncached else 0.0
    return ContextualCostEstimate(
        total_chunks=len(chunks),
        cached_chunks=cached,
        uncached_chunks=uncached,
        estimated_input_tokens=est_in_tokens,
        estimated_output_tokens=est_out_tokens,
        estimated_cold_seconds_at_60rpm=cold_seconds,
        estimated_warm_seconds=0.01,
    )


def enrich_chunks_with_context(
    chunks: list[Chunk],
    pages: list[PageDocument],
    *,
    enabled: bool | None = None,
    model_name: str | None = None,
    cache_dir: Path | None = None,
) -> tuple[list[Chunk], ContextualRunStats]:
    """`enabled=True` (veya `.env` içinde `USE_CONTEXTUAL_RETRIEVAL=true`) ise her parçaya bağlam ekler.

    `enabled=False` iken sıfır API çağrısıyla parçaları olduğu gibi döndürür.
    """
    t0 = time.perf_counter()
    settings = Settings.from_env()
    is_enabled = settings.use_contextual_retrieval if enabled is None else enabled

    if not is_enabled or not chunks:
        elapsed = (time.perf_counter() - t0) * 1000
        return chunks, ContextualRunStats(
            enabled=False,
            total_chunks=len(chunks),
            api_calls=0,
            cache_hits=0,
            elapsed_ms=round(elapsed, 2),
        )

    resolved_model = model_name or settings.gemini_model
    resolved_cache_dir = cache_dir or (PROJECT_ROOT / ".eval_cache")
    cache_file = resolved_cache_dir / "contextual_cache.json"
    cache_data = _load_cache(cache_file)
    overviews = _build_doc_overviews(pages)

    api_calls = 0
    cache_hits = 0
    client = None
    # Kısa bağlam üretiminde düşünme bütçesini 'off' (MINIMAL) tutarak hız ve token tasarrufu sağlıyoruz
    thinking_cfg = build_thinking_config("off", resolved_model)

    for chunk in chunks:
        key = _make_cache_key(resolved_model, chunk.doc_hash, chunk.text)
        if key in cache_data:
            chunk.contextual_prefix = cache_data[key]
            cache_hits += 1
            continue

        if client is None:
            client = get_gemini_client()

        prompt = _CONTEXT_PROMPT_TEMPLATE.format(
            source=chunk.source,
            doc_overview=overviews.get(chunk.doc_hash, chunk.text),
            chunk_text=chunk.text,
        )

        def _generate() -> str:
            assert client is not None
            resp = client.models.generate_content(
                model=resolved_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=120,
                    thinking_config=thinking_cfg,
                ),
            )
            return (resp.text or "").strip()

        prefix_text = call_with_retry(_generate)
        if prefix_text:
            formatted_prefix = f"[Bağlam — {chunk.source}, s.{chunk.page}]: {prefix_text}"
            chunk.contextual_prefix = formatted_prefix
            cache_data[key] = formatted_prefix
            _save_cache(cache_file, cache_data)
        api_calls += 1

    elapsed = (time.perf_counter() - t0) * 1000
    return chunks, ContextualRunStats(
        enabled=True,
        total_chunks=len(chunks),
        api_calls=api_calls,
        cache_hits=cache_hits,
        elapsed_ms=round(elapsed, 2),
    )
