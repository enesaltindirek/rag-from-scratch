"""Merkezi ortam yapılandırması, Gemini API Singleton istemcisi ve retry yardımcıları.

Mimari Notlar:
- `get_gemini_client()` aynı süreç içinde tek bir `genai.Client` örneğini önbellekte tutar
  (TCP/TLS bağlantı havuzunu yeniden kullanarak API gecikmesini düşürür).
- `build_thinking_config()` kurulu `google-genai` (3.12+) SDK'sındaki `types.ThinkingConfig`
  ve `types.ThinkingLevel` alanlarını kullanarak `.env` içindeki `GEMINI_THINKING=off|low|default`
  ayarını modele uygun biçimde yapılandırır (`thinking_level` ve `thinking_budget` aynı anda gönderilmez).
"""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

T = TypeVar("T")

_PLACEHOLDER_KEYS: frozenset[str] = frozenset({"", "your_api_key_here", "YOUR_API_KEY_HERE"})
_GEMINI_CLIENT_CACHE: dict[str, genai.Client] = {}


class MissingAPIKeyError(RuntimeError):
    """Geçerli bir `GEMINI_API_KEY` tanımlanmadan Gemini API çağrısı yapıldığında fırlatılır."""


@dataclass(slots=True)
class Settings:
    """`.env` dosyasından okunan çalışma zamanı ayarları."""

    embedding_provider: str = "ollama"
    embedding_model: str = "bge-m3"
    ollama_base_url: str = "http://localhost:11434"

    llm_provider: str = "gemini"  # gemini | openai_compat
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    gemini_thinking: str = "off"  # off | low | default

    openai_compat_base_url: str = "http://localhost:11434/v1"
    openai_compat_api_key: str = "local"
    openai_compat_model: str = "qwen2.5:7b"

    refusal_min_rerank_score: float = 0.15
    refusal_min_dense_score: float = 0.40
    refusal_min_bm25_score: float = 3.0

    vector_store: str = "numpy"  # numpy | chroma | faiss | pgvector
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    pgvector_dsn: str = "postgresql://raguser:ragpass@localhost:5432/ragdb"

    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    rerank_candidate_k: int = 15
    max_file_size_mb: float = 25.0

    reranker_provider: str = "onnx"  # onnx | gemini | none
    reranker_onnx_repo: str = "jinaai/jina-reranker-v2-base-multilingual"
    reranker_onnx_file: str = "onnx/model_int8.onnx"

    use_query_rewrite: bool = False
    use_contextual_retrieval: bool = False
    eval_cache_dir: Path = PROJECT_ROOT / ".eval_cache"

    @classmethod
    def from_env(cls) -> Settings:
        # Süreç çalışırken .env kaydedildiyse yer tutucu anahtarın güncellenebilmesi için yeniden yükle
        if os.getenv("GEMINI_API_KEY", "").strip() in _PLACEHOLDER_KEYS:
            load_dotenv(PROJECT_ROOT / ".env", override=True, encoding="utf-8-sig")

        raw_ctx = os.getenv("USE_CONTEXTUAL_RETRIEVAL", "false").strip().lower()
        use_ctx = raw_ctx in {"1", "true", "yes", "on"}

        raw_qrw = os.getenv("USE_QUERY_REWRITE", "false").strip().lower()
        use_qrw = raw_qrw in {"1", "true", "yes", "on"}

        index_rel = os.getenv("INDEX_DIR", "data/index").strip()
        cache_rel = os.getenv("EVAL_CACHE_DIR", ".eval_cache").strip()

        index_path = Path(index_rel) if Path(index_rel).is_absolute() else PROJECT_ROOT / index_rel
        cache_path = Path(cache_rel) if Path(cache_rel).is_absolute() else PROJECT_ROOT / cache_rel

        resolved_gemini_key = (
            os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
        )

        return cls(
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "ollama").strip().lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "bge-m3").strip(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/"),
            llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
            gemini_api_key=resolved_gemini_key,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip(),
            gemini_thinking=os.getenv("GEMINI_THINKING", "off").strip().lower(),
            openai_compat_base_url=os.getenv(
                "OPENAI_COMPAT_BASE_URL", "http://localhost:11434/v1"
            ).strip().rstrip("/"),
            openai_compat_api_key=os.getenv("OPENAI_COMPAT_API_KEY", "local").strip(),
            openai_compat_model=os.getenv("OPENAI_COMPAT_MODEL", "qwen2.5:7b").strip(),
            refusal_min_rerank_score=float(os.getenv("REFUSAL_MIN_RERANK_SCORE", "0.15")),
            refusal_min_dense_score=float(os.getenv("REFUSAL_MIN_DENSE_SCORE", "0.40")),
            refusal_min_bm25_score=float(os.getenv("REFUSAL_MIN_BM25_SCORE", "3.0")),
            vector_store=os.getenv("VECTOR_STORE", "numpy").strip().lower(),
            index_dir=index_path,
            pgvector_dsn=os.getenv(
                "PGVECTOR_DSN", "postgresql://raguser:ragpass@localhost:5432/ragdb"
            ).strip(),
            chunk_size=int(os.getenv("CHUNK_SIZE", "512")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "64")),
            top_k=int(os.getenv("TOP_K", "5")),
            rerank_candidate_k=int(os.getenv("RERANK_CANDIDATE_K", "15")),
            max_file_size_mb=float(os.getenv("MAX_FILE_SIZE_MB", "25.0")),
            reranker_provider=os.getenv("RERANKER_PROVIDER", "onnx").strip().lower(),
            reranker_onnx_repo=os.getenv(
                "RERANKER_ONNX_REPO", "jinaai/jina-reranker-v2-base-multilingual"
            ).strip(),
            reranker_onnx_file=os.getenv("RERANKER_ONNX_FILE", "onnx/model_int8.onnx").strip(),
            use_query_rewrite=use_qrw,
            use_contextual_retrieval=use_ctx,
            eval_cache_dir=cache_path,
        )


def has_valid_gemini_key(api_key: str | None = None) -> bool:
    """Tanımlı ve yer tutucu olmayan bir Gemini API anahtarı olup olmadığını kontrol eder."""
    if api_key is not None:
        return api_key.strip() not in _PLACEHOLDER_KEYS
    key = Settings.from_env().gemini_api_key
    return key not in _PLACEHOLDER_KEYS


def get_gemini_client(api_key: str | None = None) -> genai.Client:
    """Singleton `genai.Client` döndürür; anahtar eksikse anlaşılır hata fırlatır."""
    resolved_key = (api_key.strip() if api_key is not None else Settings.from_env().gemini_api_key)
    if not has_valid_gemini_key(resolved_key):
        raise MissingAPIKeyError(
            "Geçerli bir GEMINI_API_KEY bulunamadı (.env içinde hâlâ boş veya 'your_api_key_here'). "
            "Not: Adım 0–3 arasında USE_CONTEXTUAL_RETRIEVAL=false iken API anahtarı gerekmez; "
            "Gemini çağrısı gerektiren özellikler için .env dosyasına gerçek anahtarınızı ekleyin."
        )

    if resolved_key not in _GEMINI_CLIENT_CACHE:
        _GEMINI_CLIENT_CACHE[resolved_key] = genai.Client(api_key=resolved_key)
    return _GEMINI_CLIENT_CACHE[resolved_key]


def build_thinking_config(
    thinking_mode: str | None = None,
    model_name: str | None = None,
) -> types.ThinkingConfig | None:
    """`GEMINI_THINKING` (`off` | `low` | `default`) ayarını `types.ThinkingConfig` nesnesine çevirir.

    Kurulu `google-genai` 3.12+ SDK doğrulamasına göre:
    - `thinking_level` ve `thinking_budget` aynı istekte birlikte gönderilemez.
    - Gemini 3.x modellerinde (`gemini-3*`) `ThinkingLevel.MINIMAL` (`off`) ve `ThinkingLevel.LOW` (`low`) kullanılır.
    - Gemini 2.5 modellerinde `thinking_budget=0` (`off`) ve `thinking_budget=1024` (`low`) kullanılır.
    - `default` seçildiğinde `None` döndürülerek modelin kendi varsayılan düşünme ayarı korunur.
    """
    mode = (thinking_mode or os.getenv("GEMINI_THINKING", "off")).strip().lower()
    model = (model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash")).strip().lower()

    if mode == "default":
        return None
    if mode not in {"off", "low"}:
        raise ValueError(
            f"Geçersiz GEMINI_THINKING değeri: {mode!r}. Geçerli seçenekler: 'off', 'low', 'default'."
        )

    is_gemini_3_or_newer = not model.startswith(("gemini-2.5", "gemini-2.0", "gemini-1."))
    has_level_enum = hasattr(types, "ThinkingLevel") and "thinking_level" in types.ThinkingConfig.model_fields

    if is_gemini_3_or_newer and has_level_enum:
        level = types.ThinkingLevel.MINIMAL if mode == "off" else types.ThinkingLevel.LOW
        return types.ThinkingConfig(thinking_level=level)

    budget = 0 if mode == "off" else 1024
    return types.ThinkingConfig(thinking_budget=budget)


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int = 4,
    base_delay: float = 1.5,
) -> T:
    """Rate-limit (429 / RESOURCE_EXHAUSTED) ve geçici ağ hatalarına karşı üstel backoff uygular."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc).upper()
            retryable = any(
                token in msg
                for token in ("429", "RESOURCE_EXHAUSTED", "RATE", "503", "500", "UNAVAILABLE", "TIMEOUT")
            )
            if not retryable or attempt == max_retries:
                raise
            sleep_s = base_delay * (2**attempt) + random.uniform(0.05, 0.35)
            time.sleep(sleep_s)

    assert last_exc is not None
    raise last_exc
