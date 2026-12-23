"""Değerlendirme kapısının (önbellek, hız sınırı, kota) ve sınıflandırmanın API'siz testleri."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors

from eval.gemini_gateway import CallContext, DailyQuotaError, GeminiGateway, OfflineCacheMiss
from eval.run_eval import score_question
from eval.run_ragas import classify_answerable, classify_trap, nominal_calls

CTX = CallContext("Q01", "onnx:answer", ("a", "b"), 512)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _ok(text: str = "cevap", finish: str = "STOP") -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish))],
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=2, thoughts_token_count=0
        ),
    )


def _api_error(code: int, message: str) -> errors.APIError:
    return errors.APIError(code, {"error": {"code": code, "message": message, "status": "X"}})


def _gateway(tmp_path, script, *, model="gemini-3.5-flash", thinking="off", budget=100):
    clock = FakeClock()
    starts: list[float] = []

    def generate_content(**_):
        starts.append(clock.now)
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    gateway = GeminiGateway(
        client,
        model=model,
        thinking=thinking,
        cache_dir=tmp_path,
        min_interval_s=6.2,
        daily_budget=budget,
        clock=clock,
        sleep=clock.sleep,
        log=lambda _: None,
    )
    return gateway, starts


def test_second_identical_call_is_served_from_disk(tmp_path):
    first, _ = _gateway(tmp_path, [_ok()])
    first.generate("p", context=CTX)
    second, starts = _gateway(tmp_path, [])
    assert second.generate("p", context=CTX).cached is True
    assert starts == []


@pytest.mark.parametrize(
    "changes",
    [
        {"ctx": CallContext("Q01", "onnx:answer", ("b", "a"), 512)},
        {"ctx": CallContext("Q01", "onnx:answer", ("a", "b"), 256)},
        {"model": "gemini-x"},
        {"thinking": "low"},
    ],
)
def test_cache_misses_when_order_chunk_size_model_or_thinking_changes(tmp_path, changes):
    ctx = changes.pop("ctx", CTX)
    _gateway(tmp_path, [_ok()])[0].generate("p", context=CTX)
    other, starts = _gateway(tmp_path, [_ok("yeni")], **changes)
    assert other.generate("p", context=ctx).text == "yeni"
    assert len(starts) == 1


def test_minimum_interval_between_requests(tmp_path):
    gateway, starts = _gateway(tmp_path, [_ok(), _ok(), _ok()])
    for i in range(3):
        gateway.generate(f"p{i}", context=CTX)
    assert all(b - a >= 6.2 - 1e-6 for a, b in zip(starts, starts[1:], strict=False))


def test_minute_limit_honours_server_delay_and_counts_every_attempt(tmp_path):
    limited = _api_error(429, "Quota exceeded PerMinute. Please retry in 31.5s.")
    gateway, starts = _gateway(tmp_path, [limited, _ok()])
    gateway.generate("p", context=CTX)
    assert starts[1] - starts[0] >= 31.5
    assert [a["status"] for a in gateway.attempts] == [429, 200]
    assert gateway.used_last_24h() == 2


@pytest.mark.parametrize(
    "message", ["GenerateRequestsPerDayPerProjectPerModel-FreeTier", "Quota exceeded, limit: 0, model"]
)
def test_daily_quota_stops_without_retry(tmp_path, message):
    gateway, starts = _gateway(tmp_path, [_api_error(429, message)])
    with pytest.raises(DailyQuotaError):
        gateway.generate("p", context=CTX)
    assert len(starts) == 1


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_permanent_errors_are_raised_without_fallback(tmp_path, code):
    gateway, starts = _gateway(tmp_path, [_api_error(code, "thinking MINIMAL not supported")])
    with pytest.raises(errors.APIError):
        gateway.generate("p", context=CTX)
    assert len(starts) == 1


def test_local_daily_budget_survives_restart(tmp_path):
    _gateway(tmp_path, [_ok()], budget=1)[0].generate("p", context=CTX)
    restarted, starts = _gateway(tmp_path, [_ok()], budget=1)
    with pytest.raises(DailyQuotaError):
        restarted.generate("baska", context=CTX)
    assert starts == []


def test_truncated_response_is_not_cached(tmp_path):
    gateway, starts = _gateway(tmp_path, [_ok(finish="MAX_TOKENS"), _ok()])
    with pytest.raises(RuntimeError):
        gateway.generate("p", context=CTX)
    assert gateway.generate("p", context=CTX).cached is False
    assert len(starts) == 2


def test_offline_mode_reads_cache_but_never_sends(tmp_path):
    _gateway(tmp_path, [_ok()])[0].generate("p", context=CTX)
    gateway, starts = _gateway(tmp_path, [_ok()])
    gateway.offline = True
    assert gateway.generate("p", context=CTX).cached is True
    with pytest.raises(OfflineCacheMiss):
        gateway.generate("yeni", context=CTX)
    assert starts == [] and gateway.used_last_24h() == 1


def test_error_source_classification():
    assert classify_answerable(True, 1.0, None) == "false_refusal"
    assert classify_answerable(True, 0.5, None) == "retrieval_miss"
    assert classify_answerable(False, 0.0, 1.0) == "retrieval_miss"
    assert classify_answerable(False, 1.0, 0.5) == "faithfulness_error"
    assert classify_answerable(False, 0.5, 1.0) == "partial_retrieval"
    assert classify_answerable(False, 1.0, 1.0) == "no_error_detected"
    assert classify_trap("retrieval_gate:low", True) == "layer1"
    assert classify_trap("insufficient_context_llm", True) == "layer2"
    assert classify_trap(None, False) == "answered"


def test_nominal_call_count():
    assert nominal_calls({"is_trap": False}, True, 5, 1) == 10
    assert nominal_calls({"is_trap": False}, False, 5, 1) == 6
    assert nominal_calls({"is_trap": True}, True, 5, 1) == 1
    assert nominal_calls({"is_trap": True}, False, 5, 1) == 0


def test_page_recall_uses_evidence_groups():
    q = {"expected_source": "a", "expected_pages": [1, 2, 3], "evidence_groups": [[1, 2], [3]]}
    assert score_question(q, [("b", 1), ("a", 9), ("a", 2)]) == {"rank": 3, "hit": 1, "rr": 1 / 3, "recall": 0.5}
    assert score_question(q, [("a", 3), ("a", 1)])["recall"] == 1.0
