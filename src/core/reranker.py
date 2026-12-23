"""İki Aşamalı Arama için Yeniden Sıralama (Re-ranking): Saf ONNX Cross-Encoder + Opsiyonel Gemini API.

Bi-Encoder (`bge-m3`) vs Cross-Encoder (`jina-reranker-v2-base-multilingual`) Farkı:
- İlk aşamada Bi-Encoder, sorgu ve dokümanı **ayrı ayrı** tek bir 1024-boyutlu vektöre sıkıştırır.
  Bu sayede binlerce parça milisaniyede taranıp `top_k=15` aday seçilir; ancak sorgu kelimeleriyle
  doküman kelimeleri arasında doğrudan token-seviyesi çapraz dikkat (cross-attention) kurulmaz.
- İkinci aşamada Cross-Encoder, `<s> sorgu </s></s> doküman </s>` dizisini **tek bir girişte**
  birleştirerek tüm Transformer katmanlarında tam cross-attention çalıştırır ve kalibre bir alaka
  olasılığı (`sigmoid(logit) in (0, 1)`) üretir. Yalnızca `top_k=15` aday üzerinde CPU INT8 ONNX ile
  çalıştığı için GPU VRAM (0 MB) tüketmeden `top_k=5` hassasiyetini keskinleştirir.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

# Windows ortamında HuggingFace önbellek symlink uyarısını bastır
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from google.genai import types
from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from src.core.config import (
    PROJECT_ROOT,
    Settings,
    build_thinking_config,
    call_with_retry,
    get_gemini_client,
    has_valid_gemini_key,
)
from src.core.retriever import RetrievedChunk

# Aynı süreçte derlenmiş tokenizer, pad_id, eos_id ve ONNX oturumunu tek sefer yüklemek için önbellek
_ONNX_SESSION_CACHE: dict[tuple[str, str], tuple[Any, int, int | None, ort.InferenceSession]] = {}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Sayısal taşmaya dayanıklı (numerically stable) sigmoid aktivasyonu."""
    clipped = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(slots=True)
class RerankStats:
    """Re-ranking adımının gecikme, sağlayıcı ve fallback metrikleri."""

    provider: str
    model: str
    input_candidates: int
    output_top_k: int
    elapsed_ms: float
    applied: bool
    fallback_reason: str | None = None


class BaseReranker(ABC):
    """Tüm re-ranker sağlayıcılarının (`onnx`, `gemini`, `none`) ortak arayüzü."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Sağlayıcı adı ('onnx', 'gemini', 'none')."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> tuple[list[RetrievedChunk], RerankStats]:
        """`candidates` listesini yeniden sıralayıp ilk `top_k` parçayı ve ölçüm özetini döndürür."""


class NoOpReranker(BaseReranker):
    """Re-ranking kapalıyken (`RERANKER_PROVIDER=none`) mevcut sıralamayı ilk `top_k`'ye keser."""

    @property
    def provider_name(self) -> str:
        return "none"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> tuple[list[RetrievedChunk], RerankStats]:
        sliced = [replace(item, rank=idx) for idx, item in enumerate(candidates[:top_k], start=1)]
        return sliced, RerankStats(
            provider="none",
            model="passthrough",
            input_candidates=len(candidates),
            output_top_k=len(sliced),
            elapsed_ms=0.0,
            applied=False,
            fallback_reason="disabled",
        )


class OnnxCrossEncoderReranker(BaseReranker):
    """PyTorch gerektirmeyen, CPU INT8 ONNX Runtime tabanlı çok dilli (TR/EN) Cross-Encoder.

    Varsayılan model: `jinaai/jina-reranker-v2-base-multilingual` (`onnx/model_int8.onnx`).
    `CPUExecutionProvider` kullandığı için RTX 4050 (6 GB VRAM) üzerinde 0 MB VRAM harcar.
    """

    def __init__(
        self,
        repo_id: str | None = None,
        onnx_file: str | None = None,
        *,
        max_length: int = 512,
        batch_size: int = 4,
    ) -> None:
        settings = Settings.from_env()
        self.repo_id = repo_id or settings.reranker_onnx_repo
        self.onnx_file = onnx_file or settings.reranker_onnx_file
        self.max_length = max_length
        self.batch_size = max(1, batch_size)

    @property
    def provider_name(self) -> str:
        return "onnx"

    def _get_or_load_session(self) -> tuple[Any, int, int | None, ort.InferenceSession]:
        cache_key = (self.repo_id, self.onnx_file)
        if cache_key in _ONNX_SESSION_CACHE:
            return _ONNX_SESSION_CACHE[cache_key]

        tokenizer_path = hf_hub_download(repo_id=self.repo_id, filename="tokenizer.json")
        model_path = hf_hub_download(repo_id=self.repo_id, filename=self.onnx_file)

        raw_tok = Tokenizer.from_file(tokenizer_path)
        # tokenizers >= 1.0 sürümlerinde çalışma zamanı kodlayıcısı .compile() ile üretilir
        compiled_tok = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok

        pad_id = compiled_tok.token_to_id("<pad>")
        if pad_id is None:
            pad_id = compiled_tok.token_to_id("[PAD]")
        resolved_pad_id = int(pad_id) if pad_id is not None else 1

        eos_id = compiled_tok.token_to_id("</s>")
        if eos_id is None:
            eos_id = compiled_tok.token_to_id("[SEP]")
        resolved_eos_id = int(eos_id) if eos_id is not None else None

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_count = os.cpu_count() or 4
        sess_opts.intra_op_num_threads = max(2, cpu_count - 2)
        sess_opts.inter_op_num_threads = 1

        session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        entry = (compiled_tok, resolved_pad_id, resolved_eos_id, session)
        _ONNX_SESSION_CACHE[cache_key] = entry
        return entry

    def warmup(self) -> None:
        """Modeli diskten/HF önbelleğinden belleğe yükleyerek ilk sorgu gecikmesini ayırır."""
        self._get_or_load_session()

    def _build_batch_tensors(
        self,
        encodings: list[Any],
        pad_id: int,
        eos_id: int | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Saf NumPy ile dinamik batch padding (`pad_id`) ve güvenli `max_length` kırpma (truncation) uygular."""
        batch_size = len(encodings)
        clipped_ids: list[list[int]] = []
        clipped_types: list[list[int]] = []

        for enc in encodings:
            ids = list(enc.ids)
            types_arr = list(enc.type_ids) if getattr(enc, "type_ids", None) else [0] * len(ids)
            if len(ids) > self.max_length:
                ids = ids[: self.max_length]
                types_arr = types_arr[: self.max_length]
                if eos_id is not None:
                    ids[-1] = eos_id
            clipped_ids.append(ids)
            clipped_types.append(types_arr)

        max_seq_len = max((len(seq) for seq in clipped_ids), default=1)
        input_ids = np.full((batch_size, max_seq_len), pad_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_seq_len), dtype=np.int64)
        token_type_ids = np.zeros((batch_size, max_seq_len), dtype=np.int64)

        for row_idx, (ids, t_ids) in enumerate(zip(clipped_ids, clipped_types, strict=True)):
            seq_len = len(ids)
            if seq_len > 0:
                input_ids[row_idx, :seq_len] = ids
                attention_mask[row_idx, :seq_len] = 1
                token_type_ids[row_idx, :seq_len] = t_ids

        return input_ids, attention_mask, token_type_ids

    def score_pairs(self, query: str, texts: list[str]) -> np.ndarray:
        """`(query, text)` çiftlerini uzunluk sıralı mini-batch'lerle skorlayıp `(N,)` olasılık dizisi döndürür.

        Neden uzunluk sıralı (length-bucketing) mini-batch?
        Tek bir 15'lik pakette en uzun parça 280 token ise kısa (90 token) tüm parçalar da 280'e
        pad edilir ve O(L^2) dikkat hesabı gereksiz şişer. Parçaları uzunluğa göre gruplayıp
        küçük paketlerle çalıştırmak pad israfını önleyerek CPU gecikmesini ~2 kat düşürür.
        """
        if not texts:
            return np.empty((0,), dtype=np.float32)

        tokenizer, pad_id, eos_id, session = self._get_or_load_session()
        input_names = {inp.name for inp in session.get_inputs()}

        all_pairs = [(query, doc) for doc in texts]
        all_encodings = tokenizer.encode_batch(all_pairs)

        # Uzunluğa göre sırala ki her mini-batch kendi içindeki en kısa tavana pad edilsin
        sorted_indices = sorted(range(len(texts)), key=lambda i: len(all_encodings[i].ids))
        scores_out = np.zeros((len(texts),), dtype=np.float32)

        for start in range(0, len(sorted_indices), self.batch_size):
            batch_orig_idx = sorted_indices[start : start + self.batch_size]
            batch_encodings = [all_encodings[i] for i in batch_orig_idx]
            input_ids, attention_mask, token_type_ids = self._build_batch_tensors(
                batch_encodings, pad_id, eos_id
            )

            feeds: dict[str, np.ndarray] = {"input_ids": input_ids}
            if "attention_mask" in input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = token_type_ids

            outputs = session.run(None, feeds)
            logits = np.asarray(outputs[0], dtype=np.float32)

            if logits.ndim == 2 and logits.shape[1] == 1:
                raw = logits[:, 0]
            elif logits.ndim == 2 and logits.shape[1] >= 2:
                raw = logits[:, 1]
            else:
                raw = logits.reshape(-1)

            probs = _sigmoid(raw).astype(np.float32)
            for local_pos, orig_i in enumerate(batch_orig_idx):
                scores_out[orig_i] = probs[local_pos]

        return scores_out

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> tuple[list[RetrievedChunk], RerankStats]:
        t0 = time.perf_counter()
        if not candidates or top_k <= 0:
            return [], RerankStats(
                provider="onnx",
                model=self.repo_id,
                input_candidates=len(candidates),
                output_top_k=0,
                elapsed_ms=0.0,
                applied=False,
            )

        texts = [c.chunk.content_for_indexing for c in candidates]
        probs = self.score_pairs(query.strip(), texts)

        # Eşitlik durumunda önceki RRF/Dense sırasını koruyarak azalan rerank skoruna göre sırala
        order = sorted(
            range(len(candidates)),
            key=lambda idx: (-float(probs[idx]), candidates[idx].rank),
        )[:top_k]

        reranked: list[RetrievedChunk] = []
        for new_rank, orig_idx in enumerate(order, start=1):
            orig = candidates[orig_idx]
            rr_score = float(probs[orig_idx])
            reranked.append(
                replace(
                    orig,
                    rank=new_rank,
                    score=rr_score,
                    rerank_score=rr_score,
                )
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return reranked, RerankStats(
            provider="onnx",
            model=f"{self.repo_id} ({self.onnx_file})",
            input_candidates=len(candidates),
            output_top_k=len(reranked),
            elapsed_ms=elapsed_ms,
            applied=True,
        )


class GeminiListwiseReranker(BaseReranker):
    """Opsiyonel Gemini API tabanlı Listwise Re-ranker (Disk Cache + Güvenli Fallback).

    `.env` içinde geçerli `GEMINI_API_KEY` henüz tanımlanmamışsa çökmez; `applied=False` ve
    `fallback_reason='missing_api_key'` döndürerek mevcut RRF sıralamasının ilk `top_k` sonucunu korur.
    """

    def __init__(
        self,
        model_name: str | None = None,
        *,
        cache_dir: Path | None = None,
    ) -> None:
        settings = Settings.from_env()
        self.model_name = model_name or settings.gemini_model
        self.cache_dir = cache_dir or settings.eval_cache_dir or (PROJECT_ROOT / ".eval_cache")

    @property
    def provider_name(self) -> str:
        return "gemini"

    def _cache_file(self) -> Path:
        return self.cache_dir / "gemini_rerank_cache.json"

    def _load_cache(self) -> dict[str, list[dict[str, float | int]]]:
        cf = self._cache_file()
        if not cf.exists():
            return {}
        try:
            data = json.loads(cf.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _save_cache(self, data: dict[str, list[dict[str, float | int]]]) -> None:
        cf = self._cache_file()
        cf.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(data, ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(cf.parent), prefix=".gemini_rr_", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, cf)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> tuple[list[RetrievedChunk], RerankStats]:
        t0 = time.perf_counter()
        if not candidates or top_k <= 0:
            return [], RerankStats(
                provider="gemini",
                model=self.model_name,
                input_candidates=len(candidates),
                output_top_k=0,
                elapsed_ms=0.0,
                applied=False,
            )

        if not has_valid_gemini_key():
            fallback = [
                replace(item, rank=idx) for idx, item in enumerate(candidates[:top_k], start=1)
            ]
            return fallback, RerankStats(
                provider="gemini",
                model=self.model_name,
                input_candidates=len(candidates),
                output_top_k=len(fallback),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                applied=False,
                fallback_reason="missing_api_key",
            )

        sig_raw = (
            f"{self.model_name}::{query.strip()}::"
            + "|".join(c.chunk.chunk_id for c in candidates)
        ).encode("utf-8")
        cache_key = hashlib.sha256(sig_raw).hexdigest()
        cache = self._load_cache()

        ranked_items: list[dict[str, float | int]] | None = cache.get(cache_key)
        if ranked_items is None:
            numbered_blocks = "\n\n".join(
                f"[{idx}] ({c.chunk.source}, s.{c.chunk.page})\n{c.chunk.text[:600]}"
                for idx, c in enumerate(candidates)
            )
            prompt = (
                f"Sorgu: {query.strip()}\n\n"
                f"Aday Parçalar:\n{numbered_blocks}\n\n"
                "Aday parçaları sorguya doğrudan cevap verme derecesine göre en alakalıdan en az "
                "alakalıya doğru sırala ve YALNIZCA şu JSON biçiminde döndür:\n"
                '[{"index": 0, "score": 0.95}, {"index": 3, "score": 0.82}]'
            )

            try:
                client = get_gemini_client()
                thinking_cfg = build_thinking_config("off", self.model_name)

                def _call() -> str:
                    resp = client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.0,
                            response_mime_type="application/json",
                            thinking_config=thinking_cfg,
                        ),
                    )
                    return (resp.text or "").strip()

                raw_json = call_with_retry(_call)
                parsed = json.loads(raw_json)
                if not isinstance(parsed, list):
                    raise ValueError("Gemini listwise rerank JSON listesi döndürmedi.")
                ranked_items = [
                    {"index": int(item["index"]), "score": float(item.get("score", 0.0))}
                    for item in parsed
                    if isinstance(item, dict) and "index" in item
                ]
                cache[cache_key] = ranked_items
                self._save_cache(cache)
            except Exception as exc:
                fallback = [
                    replace(item, rank=idx) for idx, item in enumerate(candidates[:top_k], start=1)
                ]
                return fallback, RerankStats(
                    provider="gemini",
                    model=self.model_name,
                    input_candidates=len(candidates),
                    output_top_k=len(fallback),
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    applied=False,
                    fallback_reason=f"api_error: {exc}",
                )

        seen: set[int] = set()
        reranked: list[RetrievedChunk] = []
        for entry in ranked_items:
            idx = int(entry["index"])
            if 0 <= idx < len(candidates) and idx not in seen:
                seen.add(idx)
                sc = float(entry["score"])
                reranked.append(
                    replace(
                        candidates[idx],
                        rank=len(reranked) + 1,
                        score=sc,
                        rerank_score=sc,
                    )
                )
                if len(reranked) >= top_k:
                    break

        # Eksik indeks kaldıysa RRF sırasından tamamla
        if len(reranked) < min(top_k, len(candidates)):
            for idx, cand in enumerate(candidates):
                if idx not in seen:
                    seen.add(idx)
                    reranked.append(replace(cand, rank=len(reranked) + 1))
                    if len(reranked) >= top_k:
                        break

        return reranked, RerankStats(
            provider="gemini",
            model=self.model_name,
            input_candidates=len(candidates),
            output_top_k=len(reranked),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            applied=True,
        )


def create_reranker(provider: str | None = None) -> BaseReranker:
    """`RERANKER_PROVIDER` (`onnx` | `gemini` | `none`) ayarına göre re-ranker örneği oluşturur."""
    chosen = (provider or Settings.from_env().reranker_provider).strip().lower()
    if chosen == "onnx":
        return OnnxCrossEncoderReranker()
    if chosen == "gemini":
        return GeminiListwiseReranker()
    if chosen in {"none", "off", "false", ""}:
        return NoOpReranker()
    raise ValueError(
        f"Geçersiz RERANKER_PROVIDER: {chosen!r}. Geçerli seçenekler: 'onnx', 'gemini', 'none'."
    )
