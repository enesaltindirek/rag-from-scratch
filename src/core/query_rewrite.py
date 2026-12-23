"""Opsiyonel Gemini API tabanlı Sorgu Yeniden Yazma (Query Rewriting) + Disk Cache + Güvenli Fallback.

Amaç:
Kullanıcının konuşma dilindeki, çok parçalı veya çapraz-dilli (ör. Türkçe sorulup İngilizce
teknik makalelerde aranan) sorusunu, anlamını bozmadan ve asla cevap uydurmadan hem BM25
(anahtar kelime) hem Dense (vektör) aramaya uygun tek bir arama sorgusuna dönüştürür.

Güvenli Fallback Davranışı:
- `USE_QUERY_REWRITE=false` (varsayılan) iken 0 API çağrısı ve ~0.0 ms ile orijinal sorguyu döndürür.
- `USE_QUERY_REWRITE=true` yapıldığında dahi `.env` içinde geçerli `GEMINI_API_KEY` yoksa
  veya ağ hatası oluşursa çökmez; `rewritten=False` ve `fallback_reason` bilgisiyle orijinal
  sorgu üzerinden aramanın kesintisiz devam etmesini sağlar.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from google.genai import types

from src.core.config import (
    PROJECT_ROOT,
    Settings,
    build_thinking_config,
    call_with_retry,
    get_gemini_client,
    has_valid_gemini_key,
)

_REWRITE_SYSTEM_INSTRUCTION = (
    "Sen teknik bir RAG arama motoru için sorgu iyileştirme (Query Rewriting) uzmanısın. "
    "Görevin soruyu CEVAPLAMAK DEĞİL, vektör (dense) ve BM25 (anahtar kelime) aramasında "
    "en yüksek isabeti sağlayacak tek satırlık zenginleştirilmiş bir arama sorgusu üretmektir.\n"
    "Kurallar:\n"
    "1. Sorudaki tüm sayısal değerleri, formülleri ve model/veri seti adlarını (ör. 1/sqrt(d_k), "
    "epsilon_ls=0.1, BLEU, WMT 2014, RAG-Sequence) birebir koru.\n"
    "2. Soru Türkçe ise hem Türkçe anlamsal ifadeyi koru hem de parantez içinde karşılık gelen "
    "standart İngilizce akademik terimleri (ör. Positional Encoding, Multi-Head Attention, "
    "non-parametric memory) ekle ki İngilizce dokümanlarda BM25 de eşleşebilsin.\n"
    "3. Yalnızca yeniden yazılmış tek satırlık arama sorgusunu döndür; açıklama veya tırnak ekleme."
)


@dataclass(slots=True)
class QueryRewriteResult:
    """Sorgu yeniden yazma çıktısı ve gözlemlenebilirlik metrikleri."""

    original_query: str
    search_query: str
    rewritten: bool
    cache_hit: bool = False
    elapsed_ms: float = 0.0
    fallback_reason: str | None = None


def _make_cache_key(model_name: str, query: str) -> str:
    raw = f"qrw::{model_name}::{query.strip()}".encode("utf-8")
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


def _atomic_save_cache(cache_file: Path, cache_data: dict[str, str]) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(cache_data, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(cache_file.parent), prefix=".qrw_cache_", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, cache_file)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def rewrite_query(
    query: str,
    *,
    enabled: bool | None = None,
    model_name: str | None = None,
    cache_dir: Path | None = None,
) -> QueryRewriteResult:
    """Opsiyonel olarak kullanıcı sorusunu aramaya uygun hâle getirir; hata/anahtar eksikliğinde çökmez."""
    t0 = time.perf_counter()
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Sorgu boş olamaz.")

    settings = Settings.from_env()
    is_enabled = settings.use_query_rewrite if enabled is None else enabled

    if not is_enabled:
        return QueryRewriteResult(
            original_query=cleaned,
            search_query=cleaned,
            rewritten=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            fallback_reason="disabled",
        )

    resolved_model = model_name or settings.gemini_model
    resolved_cache_dir = cache_dir or settings.eval_cache_dir or (PROJECT_ROOT / ".eval_cache")
    cache_file = resolved_cache_dir / "query_rewrite_cache.json"
    cache_data = _load_cache(cache_file)
    key = _make_cache_key(resolved_model, cleaned)

    if key in cache_data:
        cached_q = cache_data[key].strip()
        return QueryRewriteResult(
            original_query=cleaned,
            search_query=cached_q or cleaned,
            rewritten=bool(cached_q and cached_q != cleaned),
            cache_hit=True,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    if not has_valid_gemini_key(settings.gemini_api_key):
        return QueryRewriteResult(
            original_query=cleaned,
            search_query=cleaned,
            rewritten=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            fallback_reason="missing_api_key",
        )

    try:
        client = get_gemini_client(settings.gemini_api_key)
        thinking_cfg = build_thinking_config("off", resolved_model)

        def _call() -> str:
            resp = client.models.generate_content(
                model=resolved_model,
                contents=f"Kullanıcı sorusu: {cleaned}",
                config=types.GenerateContentConfig(
                    system_instruction=_REWRITE_SYSTEM_INSTRUCTION,
                    temperature=0.0,
                    max_output_tokens=150,
                    thinking_config=thinking_cfg,
                ),
            )
            return (resp.text or "").strip()

        rewritten_text = call_with_retry(_call)
        # Çok satırlı yanıt gelirse ilk anlamlı satırı al
        single_line = " ".join(line.strip() for line in rewritten_text.splitlines() if line.strip())
        if not single_line:
            return QueryRewriteResult(
                original_query=cleaned,
                search_query=cleaned,
                rewritten=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                fallback_reason="empty_response",
            )

        cache_data[key] = single_line
        _atomic_save_cache(cache_file, cache_data)

        return QueryRewriteResult(
            original_query=cleaned,
            search_query=single_line,
            rewritten=(single_line != cleaned),
            cache_hit=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except Exception as exc:
        return QueryRewriteResult(
            original_query=cleaned,
            search_query=cleaned,
            rewritten=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            fallback_reason=f"api_error: {exc}",
        )
