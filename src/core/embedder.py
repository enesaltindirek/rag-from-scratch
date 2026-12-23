"""Lokal Ollama `/api/embed` uç noktası üzerinden toplu (batch) `bge-m3` embedding üretimi.

Teknik Tercihler:
- Eski tekil `/api/embeddings` yerine toplu liste (`input: list[str]`) kabul eden güncel
  `/api/embed` uç noktası kullanılır; 300+ parçalık indekslemede HTTP yükünü ~15 kat azaltır.
- RTX 4050 (6 GB VRAM) için varsayılan `batch_size=32` seçilmiştir: GPU'yu verimli doldururken
  uzun metinlerde VRAM taşmasını önler.
- Kalıcı `httpx.Client` bağlantı havuzu kullanılarak yerel soket el sıkışma maliyeti sıfırlanır.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
import numpy as np

from src.core.config import Settings


class OllamaEmbedError(RuntimeError):
    """Ollama servisine ulaşılamadığında veya model eksik olduğunda fırlatılır."""


@dataclass(slots=True)
class EmbedStats:
    """Son embedding çağrısına veya toplu işleme ait ölçüm özeti."""

    model: str
    text_count: int
    batch_calls: int
    dimension: int
    elapsed_ms: float


class OllamaEmbedder:
    """Ollama `/api/embed` istemcisi (`bge-m3` varsayılanlı)."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        *,
        batch_size: int = 32,
        timeout_seconds: float = 120.0,
    ) -> None:
        settings = Settings.from_env()
        self.model: str = model or settings.embedding_model
        self.base_url: str = (base_url or settings.ollama_base_url).rstrip("/")
        self.batch_size: int = max(1, batch_size)
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=10.0),
        )
        self.last_stats: EmbedStats | None = None

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OllamaEmbedder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def check_health(self) -> dict[str, object]:
        """Ollama servisinin açık olduğunu ve hedef modelin indirildiğini doğrular."""
        try:
            resp = self._client.get("/api/tags")
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError as exc:
            raise OllamaEmbedError(
                f"Ollama servisine bağlanılamadı ({self.base_url}). "
                f"Lütfen Ollama'nın açık olduğundan emin olun. Detay: {exc}"
            ) from exc

        models = [str(m.get("name", "")) for m in payload.get("models", [])]
        target_base = self.model.split(":")[0]
        found = any(m == self.model or m.split(":")[0] == target_base for m in models)
        if not found:
            raise OllamaEmbedError(
                f"Ollama açık ancak '{self.model}' modeli kurulu değil (Mevcut: {models}). "
                f"Kurmak için: ollama pull {self.model}"
            )
        return {"ok": True, "base_url": self.base_url, "model": self.model, "installed_models": models}

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Metin listesini `(N, D)` boyutlu `float32` NumPy matrisine dönüştürür."""
        if not texts:
            self.last_stats = EmbedStats(
                model=self.model, text_count=0, batch_calls=0, dimension=0, elapsed_ms=0.0
            )
            return np.empty((0, 0), dtype=np.float32)

        t0 = time.perf_counter()
        all_vectors: list[list[float]] = []
        batch_calls = 0

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            try:
                resp = self._client.post(
                    "/api/embed",
                    json={"model": self.model, "input": batch},
                )
            except httpx.HTTPError as exc:
                raise OllamaEmbedError(
                    f"Ollama /api/embed çağrısı başarısız ({self.base_url}): {exc}"
                ) from exc

            if resp.status_code == 404:
                raise OllamaEmbedError(
                    f"Ollama '{self.model}' modelini veya /api/embed uç noktasını bulamadı (HTTP 404). "
                    f"Komut: ollama pull {self.model}"
                )
            if resp.status_code >= 400:
                raise OllamaEmbedError(
                    f"Ollama /api/embed HTTP {resp.status_code} hatası döndürdü: {resp.text[:300]}"
                )

            data = resp.json()
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise OllamaEmbedError(
                    f"Ollama beklenen {len(batch)} vektör yerine geçersiz yanıt döndürdü."
                )

            all_vectors.extend(embeddings)
            batch_calls += 1

        matrix = np.asarray(all_vectors, dtype=np.float32)
        dim = int(matrix.shape[1]) if matrix.ndim == 2 and matrix.shape[0] > 0 else 0
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_stats = EmbedStats(
            model=self.model,
            text_count=len(texts),
            batch_calls=batch_calls,
            dimension=dim,
            elapsed_ms=elapsed_ms,
        )
        return matrix

    def embed_query(self, query: str) -> np.ndarray:
        """Tek bir arama sorgusunu `(D,)` boyutlu `float32` vektöre dönüştürür."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Arama sorgusu boş olamaz.")
        mat = self.embed_texts([cleaned])
        return mat[0]
