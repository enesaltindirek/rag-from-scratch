"""Değerlendirme için tek Gemini çıkış kapısı: hız sınırı, disk önbelleği, günlük bütçe, çağrı kaydı.

Cevap üretimi ve Ragas judge çağrılarının tamamı buradan geçer; böylece raporlanan çağrı sayısı
API'ye gerçekten gönderilen istek sayısıdır (tekrar denemeler dahil).

- Model veya `thinking` ayarı reddedilirse başka ayara geçilmez, hata olduğu gibi yükseltilir.
- 429 (dakikalık) ve geçici 5xx/ağ hataları sınırlı sayıda yeniden denenir; her deneme sayılır.
- Günlük kota dolduysa beklemek işe yaramaz: `DailyQuotaError` ile durulur, önbellek korunur.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from google.genai import errors, types

from src.core.config import build_thinking_config
from src.core.generator import BaseLLMBackend, GenerationStats, RawLLMResponse

_DAY_SECONDS = 24 * 3600
_TRANSIENT_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})


class DailyQuotaError(RuntimeError):
    """Günlük istek kotası veya yerel günlük bütçe doldu; aynı gün yeniden denemek anlamsız."""


class OfflineCacheMiss(RuntimeError):
    """Çevrimdışı modda önbellekte olmayan bir cevap istendi; API'ye istek gönderilmez."""


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class CallContext:
    """Önbellek anahtarına giren arama bağlamı. `chunk_ids` sırası anlamlıdır."""

    question_id: str
    purpose: str
    chunk_ids: tuple[str, ...]
    chunk_size: int


@dataclass(slots=True)
class GatewayResponse:
    text: str
    prompt_tokens: int
    output_tokens: int
    thinking_tokens: int
    latency_ms: float
    cached: bool


def _retry_delay_seconds(message: str) -> float | None:
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?([\d.]+)s", message) or re.search(
        r"retry in ([\d.]+)\s*s", message, re.IGNORECASE
    )
    return float(match.group(1)) if match else None


def _is_daily_quota(message: str) -> bool:
    return bool(re.search(r"per\s*_?day|\blimit:\s*0\b", message, re.IGNORECASE))


class GeminiGateway:
    def __init__(
        self,
        client: Any,
        *,
        model: str,
        thinking: str,
        cache_dir: Path,
        min_interval_s: float,
        daily_budget: int,
        max_attempts: int = 4,
        offline: bool = False,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ) -> None:
        self.client = client
        self.model = model
        self.thinking = thinking
        self.thinking_config = build_thinking_config(thinking, model)
        self.cache_dir = cache_dir / "llm_responses"
        self.attempt_log = cache_dir / "gemini_attempts.jsonl"
        self.min_interval_s = min_interval_s
        self.daily_budget = daily_budget
        self.max_attempts = max_attempts
        self.offline = offline
        self._clock, self._sleep, self._log = clock, sleep, log
        self.attempts: list[dict[str, Any]] = []  # yalnızca bu süreçte gönderilen istekler
        self.cache_hits = 0
        self._history = self._load_history()

    def _load_history(self) -> list[float]:
        if not self.attempt_log.exists():
            return []
        stamps: list[float] = []
        for line in self.attempt_log.read_text(encoding="utf-8").splitlines():
            try:
                stamps.append(float(json.loads(line)["ts"]))
            except (ValueError, KeyError, TypeError):
                continue  # Yarım kalmış satır
        return stamps

    def used_last_24h(self) -> int:
        cutoff = self._clock() - _DAY_SECONDS
        return sum(ts > cutoff for ts in self._history)

    def cache_key(
        self,
        prompt: str,
        *,
        system: str | None,
        temperature: float,
        max_output_tokens: int,
        json_output: bool,
        sample_index: int,
        context: CallContext,
    ) -> str:
        payload = {
            "model": self.model,
            "thinking": self.thinking,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "json_output": json_output,
            "sample_index": sample_index,
            "purpose": context.purpose,
            "chunk_size": context.chunk_size,
            "chunk_ids": list(context.chunk_ids),
            "system": system,
            "prompt": prompt,
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def generate(
        self,
        prompt: str,
        *,
        context: CallContext,
        system: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        json_output: bool = False,
        sample_index: int = 0,
    ) -> GatewayResponse:
        key = self.cache_key(
            prompt,
            system=system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            json_output=json_output,
            sample_index=sample_index,
            context=context,
        )
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                response = GatewayResponse(**saved["response"], cached=True)
                self.cache_hits += 1
                return response
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Bozuk kayıt: yeniden iste

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_config=self.thinking_config,
            response_mime_type="application/json" if json_output else None,
        )
        raw, latency_ms = self._send(prompt, config, context)
        finish = _finish_reason(raw)
        text = (raw.text or "").strip()
        if finish != "STOP" or not text:
            # Kesilmiş cevap önbelleğe yazılmaz ve puanlanmaz
            raise RuntimeError(
                f"Gemini cevabı tamamlanmadı: finish_reason={finish}, {context.question_id}/{context.purpose}"
            )
        usage = raw.usage_metadata
        fields = {
            "text": text,
            "prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
            "thinking_tokens": int(getattr(usage, "thoughts_token_count", 0) or 0),
            "latency_ms": latency_ms,
        }
        self.attempts[-1].update({k: v for k, v in fields.items() if k != "text"})
        meta = {
            "model": self.model,
            "thinking": self.thinking,
            "question_id": context.question_id,
            "purpose": context.purpose,
            "chunk_size": context.chunk_size,
            "chunk_ids": list(context.chunk_ids),
        }
        write_atomic(
            path, json.dumps({"meta": meta, "response": fields}, ensure_ascii=False, indent=1)
        )
        return GatewayResponse(**fields, cached=False)

    def _send(
        self, prompt: str, config: types.GenerateContentConfig, context: CallContext
    ) -> tuple[Any, float]:
        if self.offline:
            raise OfflineCacheMiss(f"{context.question_id}/{context.purpose}")
        for attempt in range(1, self.max_attempts + 1):
            self._wait_for_slot()
            started = self._clock()
            error: Exception | None = None
            raw: Any = None
            try:
                raw = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
                status: int | str = 200
            except errors.APIError as exc:
                error, status = exc, int(exc.code or 0)
            except (httpx.TransportError, OSError, TimeoutError) as exc:
                error, status = exc, type(exc).__name__
            latency_ms = round((self._clock() - started) * 1000.0, 1)
            self._record(started, status, latency_ms, attempt, context)
            if error is None:
                return raw, latency_ms

            message = str(error)
            if status == 429 and _is_daily_quota(message):
                raise DailyQuotaError(f"Günlük Gemini kotası doldu: {message[:600]}") from error
            retryable = not isinstance(status, int) or status in _TRANSIENT_CODES
            if not retryable or attempt == self.max_attempts:
                raise error
            delay = max(_retry_delay_seconds(message) or 0.0, 5.0 * 2 ** (attempt - 1))
            self._log(
                f"  [{status}] {context.question_id}/{context.purpose}: "
                f"{delay:.0f} sn bekleyip yeniden denenecek ({attempt}/{self.max_attempts}) {message[:160]}"
            )
            self._sleep(delay)
        raise AssertionError("ulaşılamaz")

    def _wait_for_slot(self) -> None:
        used = self.used_last_24h()
        if used >= self.daily_budget:
            raise DailyQuotaError(
                f"Yerel günlük bütçe doldu: son 24 saatte {used}/{self.daily_budget} istek."
            )
        if self._history:
            wait = self.min_interval_s - (self._clock() - self._history[-1])
            if wait > 0:
                self._sleep(min(wait, self.min_interval_s))

    def _record(
        self, started: float, status: int | str, latency_ms: float, attempt: int, ctx: CallContext
    ) -> None:
        entry = {
            "ts": started,
            "status": status,
            "latency_ms": latency_ms,
            "attempt": attempt,
            "question_id": ctx.question_id,
            "purpose": ctx.purpose,
            "model": self.model,
        }
        self.attempts.append(entry)
        self._history.append(started)
        self.attempt_log.parent.mkdir(parents=True, exist_ok=True)
        with self.attempt_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _finish_reason(raw: Any) -> str:
    candidates = getattr(raw, "candidates", None) or []
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    return str(getattr(reason, "name", None) or reason or "NO_CANDIDATE")


class GatewayGeneratorBackend(BaseLLMBackend):
    """Üretimdeki `RAGGenerator` akışını değiştirmeden LLM çağrısını kapıdan geçirir."""

    def __init__(self, gateway: GeminiGateway, context: CallContext) -> None:
        self.gateway = gateway
        self.context = context

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        thinking_mode: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> RawLLMResponse:
        if thinking_mode is not None and thinking_mode != self.gateway.thinking:
            raise ValueError(f"thinking uyuşmuyor: {thinking_mode!r} != {self.gateway.thinking!r}")
        res = self.gateway.generate(
            user_prompt,
            system=system_prompt,
            context=self.context,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        return RawLLMResponse(
            text=res.text,
            stats=GenerationStats(
                provider="gemini",
                model=self.gateway.model,
                thinking_mode=self.gateway.thinking,
                thinking_config_applied=repr(self.gateway.thinking_config),
                latency_ms=res.latency_ms,
                prompt_tokens=res.prompt_tokens,
                output_tokens=res.output_tokens,
                thinking_tokens=res.thinking_tokens,
                total_tokens=res.prompt_tokens + res.output_tokens + res.thinking_tokens,
            ),
        )
