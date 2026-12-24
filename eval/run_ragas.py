"""Adım 5 — Deney 3 (hata kaynağı + refusal katmanları) ve Ragas metrikleri.

Arama hattı `run_eval.py` ile aynıdır (hybrid, top_k=5, 512 karakter, izole indeks); burada yalnızca
cevap üretimi ve puanlama eklenir.

- Cevaplanabilir sorular (ONNX): cevap + faithfulness, answer_relevancy, context_precision, context_recall.
- Tuzak sorular (ONNX ve `none`): hangi katmanda reddedildiği ya da uydurma cevap üretildiği.

Kullanım (varsayılan kapsam yalnızca 2 soruluk `smoke`):
  python -m eval.run_ragas --dry-run --scope core
  python -m eval.run_ragas --scope smoke
  python -m eval.run_ragas --scope core      # toplu koşu
  python -m eval.run_ragas --scope core --report-only  # yalnızca önbellekten rapor (0 API)
"""

from __future__ import annotations

import os

# Ragas import edilmeden önce: kullanım verisi dışarı gönderilmesin
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

import argparse
import asyncio
import hashlib
import json
import math
import sys
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from google import genai
from google.genai import errors, types
from langchain_core.outputs import Generation, LLMResult

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from ragas.dataset_schema import SingleTurnSample
    from ragas.embeddings.base import BaseRagasEmbeddings
    from ragas.llms.base import BaseRagasLLM
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

from src.core.config import Settings, has_valid_gemini_key
from src.core.generator import _GROUNDED_SYSTEM_PROMPT, RAGGenerator, evaluate_retrieval_gate
from src.core.retriever import RetrievedChunk

from eval.gemini_gateway import (
    CallContext,
    DailyQuotaError,
    GatewayGeneratorBackend,
    GeminiGateway,
    OfflineCacheMiss,
    write_atomic,
)
from eval.run_eval import (
    BASE_CHUNK_SIZE,
    DEFAULT_OUT_DIR,
    OVERLAP_RATIO,
    TOP_K,
    CachedQueryEmbedder,
    _index_fingerprint,
    _markdown_table,
    _open_isolated_pipeline,
    load_dataset,
    score_question,
)

METRICS: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)
FAITHFULNESS_ERROR_BELOW = 0.8
ANSWERABLE_OUTCOMES: tuple[str, ...] = (
    "no_error_detected",
    "partial_retrieval",
    "retrieval_miss",
    "false_refusal",
    "faithfulness_error",
    "unscored",
)
JUDGE_MAX_OUTPUT_TOKENS = 4096


@dataclass(frozen=True, slots=True)
class Profile:
    min_interval_s: float
    daily_budget: int
    relevancy_strictness: int  # answer_relevancy için soru başına üretilen soru (= çağrı) sayısı


PROFILES: dict[str, Profile] = {
    "free_tier": Profile(min_interval_s=6.2, daily_budget=240, relevancy_strictness=1),
    "paid": Profile(min_interval_s=0.5, daily_budget=5000, relevancy_strictness=3),
}


class GatewayRagasLLM(BaseRagasLLM):
    """Ragas judge çağrılarını kapıdan geçirir. Ragas'ın kendi gizli tekrarları kapalıdır."""

    def __init__(self, gateway: GeminiGateway) -> None:
        super().__init__(run_config=RunConfig(max_retries=1))
        self.gateway = gateway
        self.context: CallContext | None = None

    def generate_text(  # type: ignore[override]
        self, prompt: Any, n: int = 1, temperature: float | None = 0.01, stop=None, callbacks=None
    ) -> LLMResult:
        if self.context is None:
            raise RuntimeError("Judge bağlamı ayarlanmadı.")
        temp = self.get_temperature(n) if temperature is None else temperature
        outputs = [
            self.gateway.generate(
                prompt.to_string(),
                context=self.context,
                temperature=temp,
                max_output_tokens=JUDGE_MAX_OUTPUT_TOKENS,
                json_output=True,
                sample_index=i,
            ).text
            for i in range(n)
        ]
        return LLMResult(generations=[[Generation(text=text) for text in outputs]])

    async def agenerate_text(self, *args: Any, **kwargs: Any) -> LLMResult:  # type: ignore[override]
        return self.generate_text(*args, **kwargs)

    def is_finished(self, response: LLMResult) -> bool:
        return True  # Tamamlanmamış cevapta kapı zaten hata verir


class OllamaRagasEmbeddings(BaseRagasEmbeddings):
    """answer_relevancy benzerliğini lokal `bge-m3` ile hesaplar (0 Gemini embedding çağrısı)."""

    def __init__(self, embedder: CachedQueryEmbedder) -> None:
        super().__init__()
        self.embedder = embedder
        self.run_config = RunConfig(max_retries=1)

    def embed_query(self, text: str) -> list[float]:
        return self.embedder.embed_query(text).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.embed_texts(texts).tolist()

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)


def build_metrics(llm: GatewayRagasLLM, emb: OllamaRagasEmbeddings, strictness: int) -> dict[str, Any]:
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": ResponseRelevancy(llm=llm, embeddings=emb, strictness=strictness),
        "context_precision": LLMContextPrecisionWithReference(llm=llm),
        "context_recall": LLMContextRecall(llm=llm),
    }


def classify_answerable(refused: bool, page_recall: float, faithfulness: float | None) -> str:
    """Hata kaynağını ayırır. Sayfa recall'u eksikse kök neden aramadır, üretim değil."""
    if refused:
        return "false_refusal" if page_recall == 1.0 else "retrieval_miss"
    if page_recall == 0.0:
        return "retrieval_miss"
    if faithfulness is None:
        return "unscored"
    if faithfulness < FAITHFULNESS_ERROR_BELOW:
        return "faithfulness_error"
    return "partial_retrieval" if page_recall < 1.0 else "no_error_detected"


def classify_trap(refusal_reason: str | None, refused: bool) -> str:
    if not refused:
        return "answered"
    return "layer1" if (refusal_reason or "").startswith("retrieval_gate:") else "layer2"


def select_questions(questions: list[dict[str, Any]], scope: str) -> list[dict[str, Any]]:
    if scope == "full":
        return questions
    return [q for q in questions if q[f"{scope}_subset"]]


def plan_tasks(questions: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str]]:
    """Cevaplanabilir sorular yalnızca ONNX ile, tuzaklar iki reranker moduyla çalışır."""
    return [(q, rr) for q in questions for rr in (("onnx", "none") if q["is_trap"] else ("onnx",))]


def nominal_calls(
    question: dict[str, Any], passes_gate: bool, contexts: int, strictness: int
) -> int:
    """JSON düzeltme ve yeniden deneme olmadan beklenen çağrı sayısı."""
    generation = int(passes_gate)
    if question["is_trap"]:
        return generation
    context_metrics = contexts + 1  # precision: parça başına 1, recall: 1
    return generation + context_metrics + (2 + strictness if passes_gate else 0)


class Runner:
    def __init__(self, settings: Settings, profile: Profile, gateway: GeminiGateway | None) -> None:
        self.settings = settings
        self.profile = profile
        self.gateway = gateway
        self.embedder = CachedQueryEmbedder()
        self.pipeline = _open_isolated_pipeline(
            BASE_CHUNK_SIZE, self.embedder, settings.eval_cache_dir
        )
        overlap = int(BASE_CHUNK_SIZE * OVERLAP_RATIO)
        config = {
            "model": settings.gemini_model,
            "thinking": settings.gemini_thinking,
            "chunk_size": BASE_CHUNK_SIZE,
            "top_k": TOP_K,
            "strictness": profile.relevancy_strictness,
            "index": _index_fingerprint(BASE_CHUNK_SIZE, overlap, self.embedder.model),
            "system_prompt": _GROUNDED_SYSTEM_PROMPT,
            "thresholds": [
                settings.refusal_min_rerank_score,
                settings.refusal_min_dense_score,
                settings.refusal_min_bm25_score,
            ],
        }
        run_key = hashlib.sha256(
            json.dumps(config, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        self.checkpoint_dir = settings.eval_cache_dir / "eval_checkpoints" / run_key
        if gateway is not None:
            self.judge = GatewayRagasLLM(gateway)
            self.metrics = build_metrics(
                self.judge, OllamaRagasEmbeddings(self.embedder), profile.relevancy_strictness
            )

    def close(self) -> None:
        self.embedder.close()

    def retrieve(self, question: dict[str, Any], reranker: str) -> list[RetrievedChunk]:
        hits = self.pipeline.search(
            question["question"], mode="hybrid", top_k=TOP_K, reranker_provider=reranker, use_rewrite=False
        )
        stats = self.pipeline.last_rerank_stats
        if reranker != "none" and not (stats and stats.applied):
            raise RuntimeError(f"Reranker uygulanmadı: {stats}")
        return self.pipeline.complete_tables(hits)  # `RAGPipeline.answer` ile aynı bağlam

    def estimate(self, tasks: list[tuple[dict[str, Any], str]]) -> dict[str, int]:
        """API kullanmadan, kapıyı gerçekten çalıştırarak nominal çağrı sayısını hesaplar."""
        counts = {"answerable": 0, "traps": 0}
        for question, reranker in tasks:
            hits = self.retrieve(question, reranker)
            passes, _ = evaluate_retrieval_gate(hits)
            counts["traps" if question["is_trap"] else "answerable"] += nominal_calls(
                question, passes, len(hits), self.profile.relevancy_strictness
            )
        return {**counts, "total": sum(counts.values())}

    def run_task(self, question: dict[str, Any], reranker: str) -> dict[str, Any]:
        assert self.gateway is not None
        hits = self.retrieve(question, reranker)
        chunk_ids = tuple(h.chunk.chunk_id for h in hits)
        question_hash = hashlib.sha256(
            (question["question"] + "\0" + question["ground_truth"]).encode("utf-8")
        ).hexdigest()
        path = self.checkpoint_dir / f"{question['id']}__{reranker}.json"
        record = self._load_checkpoint(path, chunk_ids, question_hash)

        def best(field: str) -> float | None:
            return max((v for h in hits if (v := getattr(h, field)) is not None), default=None)

        def context(purpose: str) -> CallContext:
            return CallContext(question["id"], f"{reranker}:{purpose}", chunk_ids, BASE_CHUNK_SIZE)

        if record is None:
            backend = GatewayGeneratorBackend(self.gateway, context("answer"))
            # cite=False: judge'a dosya adı içeren atıflar gitmez; atıf doğrulaması yine çalışır
            result = RAGGenerator(backend).generate_answer(
                question["question"], hits, cite=False, thinking_mode=self.gateway.thinking
            )
            record = {
                "id": question["id"],
                "reranker": reranker,
                "category": question["category"],
                "is_trap": question["is_trap"],
                "split": question["split"],
                "question_hash": question_hash,
                "chunk_ids": list(chunk_ids),
                "answer": result.answer,
                "refused": result.refused,
                "refusal_reason": result.refusal_reason,
                "verified_citations": len(result.citations),
                "unverified_citations": result.unverified_citations,
                "metrics": {},
            }
            self._save(path, record)

        record["question"] = question["question"]
        record["gate_scores"] = {
            "rerank": best("rerank_score"), "dense": best("dense_score"), "bm25": best("bm25_score")
        }
        if question["is_trap"]:
            record["outcome"] = classify_trap(record["refusal_reason"], record["refused"])
        else:
            wanted = METRICS[2:] if record["refused"] else METRICS
            sample = SingleTurnSample(
                user_input=question["question"],
                response=record["answer"],
                reference=question["ground_truth"],
                retrieved_contexts=[h.chunk.text for h in hits],
            )
            for name in wanted:
                if name in record["metrics"]:
                    continue
                self.judge.context = context(name)
                score = float(asyncio.run(self.metrics[name].single_turn_ascore(sample)))
                record["metrics"][name] = None if math.isnan(score) else score
                self._save(path, record)  # Her metrikten sonra: kesinti en fazla bir metriği kaybettirir
            located = [(h.chunk.source, h.chunk.page) for h in hits]
            record["page_recall"] = score_question(question, located)["recall"]
            record["outcome"] = classify_answerable(
                record["refused"], record["page_recall"], record["metrics"].get("faithfulness")
            )
        self._save(path, record)
        return record

    @staticmethod
    def _load_checkpoint(
        path: Path, chunk_ids: tuple[str, ...], question_hash: str
    ) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        same = record.get("chunk_ids") == list(chunk_ids) and record.get("question_hash") == question_hash
        return record if same else None

    @staticmethod
    def _save(path: Path, record: dict[str, Any]) -> None:
        write_atomic(path, json.dumps(record, ensure_ascii=False, indent=1))


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in records if not r["is_trap"]]
    metrics: dict[str, Any] = {}
    for name in METRICS:
        values = [r["metrics"][name] for r in answerable if r["metrics"].get(name) is not None]
        metrics[name] = {"mean": sum(values) / len(values) if values else None, "n": len(values)}
    traps = {
        reranker: {
            split: dict(Counter(r["outcome"] for r in records if r["is_trap"] and r["reranker"] == reranker and r["split"] == split))
            for split in ("calibration", "held_out")
        }
        for reranker in ("onnx", "none")
    }
    return {
        "answerable": len(answerable),
        "metrics": metrics,
        "error_sources": dict(Counter(r["outcome"] for r in answerable)),
        "traps": traps,
        "unverified_citations": sum(len(r["unverified_citations"]) for r in records),
    }


def _method_notes(report: dict[str, Any]) -> str:
    """Sonuçları yorumlarken bilinmesi gereken varsayımlar; model geçişi çağrı kaydından okunur."""
    model = report["model"]
    counts = [m["n"] for m in report["summary"]["metrics"].values()]
    notes = [
        f"Üretici ve judge aynı modeldir (`{model}`); self-judge puanları iyimser olabilir.",
        f"`answer_relevancy`, `strictness={report['relevancy_strictness']}` ile hesaplandı (Ragas varsayılanı 3); "
        "düşük değerde tek soruluk sapmalar artar.",
        f"Ragas ortalamaları {min(counts)}-{max(counts)} soruya dayanır; küçük farklar anlamlı değildir.",
    ]
    for other, statuses in report["logged_attempts_all_runs"]["by_model"].items():
        if other != model:
            notes.append(
                f"Önceki denemelerde `{other}` kullanıldı: {sum(statuses.values())} istek, "
                f"{statuses.get('429', 0)} tanesi kota hatası (429). Bu rapordaki puanların tamamı `{model}` modeline aittir."
            )
    return "\n".join(f"- {note}" for note in notes)


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    metric_rows = [
        [name, "-" if m["mean"] is None else f"{m['mean']:.3f}", str(m["n"])] for name, m in s["metrics"].items()
    ]
    trap_rows = [
        [rr, split, *(str(c.get(k, 0)) for k in ("layer1", "layer2", "answered"))]
        for rr, splits in s["traps"].items()
        for split, c in splits.items()
    ]

    def num(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    question_rows = [
        [r["id"], r["category"], r["outcome"], num(r["page_recall"]), *(num(r["metrics"].get(m)) for m in METRICS)]
        for r in report["records"]
        if not r["is_trap"]
    ]
    by_task = {(r["id"], r["reranker"]): r for r in report["records"] if r["is_trap"]}
    trap_detail = []
    for qid in dict.fromkeys(qid for qid, _ in by_task):
        onnx, none = by_task.get((qid, "onnx")), by_task.get((qid, "none"))
        ref = onnx or none
        trap_detail.append(
            [
                qid,
                ref["split"],
                ref["category"],
                num(onnx["gate_scores"]["rerank"]) if onnx else "-",
                onnx["outcome"] if onnx else "-",
                num(none["gate_scores"]["dense"]) if none else "-",
                num(none["gate_scores"]["bm25"]) if none else "-",
                none["outcome"] if none else "-",
                ref["question"][:60].replace("|", "/"),
            ]
        )
    return "\n\n".join(
        [
            f"# Üretim Değerlendirmesi ({report['scope']})",
            f"Model: {report['model']}, thinking={report['thinking']}, "
            f"tamamlanan görev: {report['completed']}/{report['planned']}.",
            "## Yöntem notları",
            _method_notes(report),
            "## Ragas",
            _markdown_table(["Metrik", "Ortalama", "Soru"], metric_rows),
            "## Deney 3: Hata kaynağı",
            _markdown_table(
                ["Sonuç", "Soru"], [[k, str(s["error_sources"].get(k, 0))] for k in ANSWERABLE_OUTCOMES]
            ),
            _markdown_table(["Soru", "Tür", "Sonuç", "Sayfa recall", *METRICS], question_rows),
            f"faithfulness_error eşiği: < {FAITHFULNESS_ERROR_BELOW}. "
            "Cevabın doğruluğu ayrıca ölçülmez; `no_error_detected` doğru cevap garantisi değildir.",
            "## Deney 3: Tuzak sorular",
            _markdown_table(["Reranker", "Bölüm", "1. katman reddi", "2. katman reddi", "Cevap üretti"], trap_rows),
            _markdown_table(
                ["Soru", "Bölüm", "Tür", "ONNX p", "ONNX sonucu", "Dense", "BM25", "Kapalı mod sonucu", "Metin"],
                trap_detail,
            ),
        ]
    ) + "\n"


def make_gateway(settings: Settings, profile: Profile, *, offline: bool = False) -> GeminiGateway:
    if offline:
        client = None
    elif settings.llm_provider != "gemini" or not has_valid_gemini_key(settings.gemini_api_key):
        raise RuntimeError("Bu koşu için LLM_PROVIDER=gemini ve geçerli bir GEMINI_API_KEY gerekir.")
    else:
        client = genai.Client(
            api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=180_000)
        )
    return GeminiGateway(
        client,
        model=settings.gemini_model,
        thinking=settings.gemini_thinking,
        cache_dir=settings.eval_cache_dir,
        min_interval_s=profile.min_interval_s,
        daily_budget=profile.daily_budget,
        offline=offline,
    )


def _logged_attempts(gateway: GeminiGateway, question_ids: set[str]) -> dict[str, Any]:
    """Önceki koşular dahil, bu soruların diskteki çağrı kaydı."""
    entries: list[dict[str, Any]] = []
    if gateway.attempt_log.exists():
        for line in gateway.attempt_log.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("question_id") in question_ids:
                entries.append(entry)
    by_model: dict[str, Counter[str]] = {}
    for entry in entries:
        by_model.setdefault(entry["model"], Counter())[str(entry["status"])] += 1
    return {
        "attempts": len(entries),
        "by_status": dict(Counter(str(e["status"]) for e in entries)),
        "by_model": {model: dict(statuses) for model, statuses in by_model.items()},
    }


def _usage_report(gateway: GeminiGateway) -> dict[str, Any]:
    ok = [a for a in gateway.attempts if a["status"] == 200]
    latencies = sorted(a["latency_ms"] for a in ok)
    return {
        "attempts": len(gateway.attempts),
        "successful": len(ok),
        "by_status": dict(Counter(str(a["status"]) for a in gateway.attempts)),
        "by_purpose": dict(Counter(f"{a['question_id']}/{a['purpose']}" for a in gateway.attempts)),
        "cache_hits": gateway.cache_hits,
        "prompt_tokens": sum(a.get("prompt_tokens", 0) for a in ok),
        "output_tokens": sum(a.get("output_tokens", 0) for a in ok),
        "thinking_tokens": sum(a.get("thinking_tokens", 0) for a in ok),
        "median_latency_ms": latencies[len(latencies) // 2] if latencies else None,
        "max_latency_ms": latencies[-1] if latencies else None,
        "used_last_24h": gateway.used_last_24h(),
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", line_buffering=True)
    parser = argparse.ArgumentParser(description="Deney 3 ve Ragas değerlendirmesi")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="free_tier")
    parser.add_argument("--scope", choices=["smoke", "core", "full"], default="smoke")
    parser.add_argument("--dry-run", action="store_true", help="Yalnızca çağrı tahmini (0 API)")
    parser.add_argument(
        "--report-only", action="store_true", help="Yalnızca önbellekten rapor üret (0 API)"
    )
    args = parser.parse_args(argv)

    settings, profile = Settings.from_env(), PROFILES[args.profile]
    dataset = load_dataset()
    tasks = plan_tasks(select_questions(dataset["questions"], args.scope))
    gateway = None if args.dry_run else make_gateway(settings, profile, offline=args.report_only)
    runner = Runner(settings, profile, gateway)
    try:
        if gateway is None:
            estimate = runner.estimate(tasks)
            print(json.dumps({"scope": args.scope, "tasks": len(tasks), "profile": asdict(profile), "nominal_calls": estimate}, indent=2))
            return 0

        records: list[dict[str, Any]] = []
        stopped: str | None = None
        missing: list[str] = []
        for index, (question, reranker) in enumerate(tasks, start=1):
            try:
                record = runner.run_task(question, reranker)
            except OfflineCacheMiss as exc:
                missing.append(str(exc))
                continue
            except (DailyQuotaError, errors.APIError, httpx.TransportError) as exc:
                # Kota, kalıcı hata veya tükenen denemeler: tamamlananları raporla ve dur
                stopped = f"{question['id']}/{reranker}: {type(exc).__name__}: {str(exc)[:600]}"
                break
            records.append(record)
            print(f"[{index}/{len(tasks)}] {record['id']} {reranker}: {record['outcome']} {record['metrics']}")

        report = {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "scope": args.scope,
            "profile": args.profile,
            "dataset_version": dataset["version"],
            "model": settings.gemini_model,
            "thinking": settings.gemini_thinking,
            "relevancy_strictness": profile.relevancy_strictness,
            "planned": len(tasks),
            "completed": len(records),
            "stopped": stopped,
            "missing": missing,
            "usage": _usage_report(gateway),
            "logged_attempts_all_runs": _logged_attempts(gateway, {q["id"] for q, _ in tasks}),
            "summary": summarize(records),
            "records": records,
        }
        # Duman testi ve yarım koşular takip edilen sonuç klasörüne yazılmaz
        final = args.scope != "smoke" and stopped is None and not missing
        out_dir = DEFAULT_OUT_DIR if final else settings.eval_cache_dir / "results"
        write_atomic(out_dir / f"generation_{args.scope}.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        write_atomic(out_dir / f"generation_{args.scope}.md", render_markdown(report))
        print(json.dumps(report["usage"], ensure_ascii=False, indent=2))
        print(f"Rapor: {out_dir}")
        if missing:
            print(f"EKSİK (önbellekte yok): {len(missing)} görev: {', '.join(missing)}")
            return 2
        if stopped:
            print(f"DURDU: {stopped}\nAynı komut kaldığı yerden devam eder.")
            return 2
        return 0
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
