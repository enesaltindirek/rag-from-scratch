"""API testleri: sahte LLM, sahte embedder, geçici indeks (ağ, GPU ve gerçek indeks kullanılmaz)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from google.genai import errors

import src.core.generator as generator
from src.api import _UI_DIR, _default_llm, create_app
from src.core.config import MissingAPIKeyError, Settings
from src.core.embedder import EmbedStats, OllamaEmbedError
from src.core.generator import REFUSAL_MESSAGE, BaseLLMBackend, GenerationStats, RawLLMResponse
from src.core.reranker import RerankStats
from src.core.retriever import tokenize_for_bm25
from src.pipeline import RAGPipeline

NOTE = b"The Transformer model was trained with the Adam optimizer and warmup steps."
QUESTION = "Which optimizer trained the Transformer model?"


class FakeEmbedder:
    down = False

    def embed_texts(self, texts):
        if self.down:
            raise OllamaEmbedError("kapalı")
        self.last_stats = EmbedStats("fake", len(texts), 1, 8, 0.0)
        return np.array([self.embed_query(t) for t in texts], dtype=np.float32)

    def embed_query(self, text):
        return np.array([1.0 + (len(text) >> i & 1) for i in range(8)], dtype=np.float32)

    def check_health(self):
        if self.down:
            raise OllamaEmbedError("kapalı")


class OverlapReranker:
    """Soruyla ortak kelimesi olan parçaya yüksek, olmayana düşük olasılık verir."""

    def rerank(self, query, candidates, *, top_k=5):
        words = set(tokenize_for_bm25(query))
        scored = [
            replace(c, rerank_score=p, score=p)
            for c in candidates
            for p in [0.9 if words & set(tokenize_for_bm25(c.chunk.text)) else 0.05]
        ]
        return scored[:top_k], RerankStats("onnx", "fake", len(candidates), top_k, 0.0, True)


class FakeLLM(BaseLLMBackend):
    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.thinking: list[str | None] = []

    def generate(self, system_prompt, user_prompt, *, thinking_mode=None, **_):
        self.thinking.append(thinking_mode)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return RawLLMResponse(reply, GenerationStats("fake", "fake-model", "off", "", 5.0, 10, 2))


@contextmanager
def _client(tmp_path, *replies):
    embedder = FakeEmbedder()
    pipeline = RAGPipeline(
        store_type="numpy", index_root=tmp_path / "index", embedder=embedder, use_contextual=False
    )
    pipeline._rerankers["onnx"] = OverlapReranker()
    llm = FakeLLM(*replies)
    app = create_app(
        pipeline=pipeline,
        llm_for=lambda *_: llm,
        uploads_dir=tmp_path / "uploads",
        eval_dir=tmp_path / "eval",
    )
    with TestClient(app, base_url="http://localhost") as client:
        client.llm, client.embedder, client.pipeline = llm, embedder, pipeline
        yield client


def _upload(client, name="note.txt", content=NOTE):
    return client.post("/api/documents/upload", files={"file": (name, content)})


def _leftovers(tmp_path):
    return sorted(p.name for p in (tmp_path / "uploads").iterdir())


# --- Sohbet ---


def test_chat_returns_verified_sources_scores_and_usage(tmp_path):
    with _client(tmp_path, "Adam [note.txt, s.1]. Uydurma [note.txt, s.9].") as client:
        _upload(client)
        body = client.post("/api/chat", json={"question": QUESTION, "thinking": "low"}).json()
        assert (body["refused"], body["refusal_layer"], body["agent"]) == (False, None, None)
        assert [(c["source"], c["page"]) for c in body["citations"]] == [("note.txt", 1)]
        assert body["unverified_citations"] == ["[note.txt, s.9]"]
        assert body["chunks"][0]["rerank_score"] == 0.9 and body["chunks"][0]["bm25_score"] is not None
        assert (body["usage"]["llm_calls"], body["usage"]["prompt_tokens"]) == (1, 10)
        assert client.llm.thinking == ["low"]


@pytest.mark.parametrize("agentic", [False, True])
def test_out_of_corpus_question_is_refused_without_llm(tmp_path, agentic):
    with _client(tmp_path) as client:
        _upload(client)
        body = client.post(
            "/api/chat", json={"question": "sourdough bread recipe", "agentic": agentic}
        ).json()
        assert (body["answer"], body["refusal_layer"]) == (REFUSAL_MESSAGE, 1)
        assert body["usage"]["llm_calls"] == 0


def test_agentic_chat_exposes_trace_and_counts_all_calls(tmp_path):
    grade = json.dumps({"sufficient": False, "missing": "warmup", "queries": ["warmup steps"]})
    with _client(tmp_path, grade, "Adam [note.txt, s.1].") as client:
        _upload(client)
        body = client.post(
            "/api/chat", json={"question": QUESTION, "agentic": True, "thinking": "low"}
        ).json()
        assert body["answer"] == "Adam [note.txt, s.1]."
        assert body["agent"]["searched_queries"] == [QUESTION, "warmup steps"]
        assert [t["node"] for t in body["agent"]["trace"]] == ["retrieve", "grade", "retrieve", "generate"]
        assert (body["usage"]["llm_calls"], body["usage"]["output_tokens"]) == (2, 4)
        assert client.llm.thinking == ["low", "low"]


def test_llm_errors_map_to_http_status(tmp_path):
    def api_error(code):
        return errors.APIError(code, {"error": {"code": code, "message": "gizli ayrıntı", "status": "X"}})

    model_missing = RuntimeError("model yok")
    model_missing.__cause__ = api_error(404)
    cases = [(api_error(429), 429), (api_error(500), 502), (MissingAPIKeyError("x"), 503), (model_missing, 502)]
    with _client(tmp_path, *(exc for exc, _ in cases)) as client:
        _upload(client)
        for _, expected in cases:
            response = client.post("/api/chat", json={"question": QUESTION})
            assert response.status_code == expected
            assert "gizli" not in response.text


def test_invalid_chat_requests_are_rejected(tmp_path):
    with _client(tmp_path) as client:
        for bad in ({"question": "   "}, {"question": "x", "top_k": 0}, {"question": "x", "reranker": "gemini"}):
            assert client.post("/api/chat", json=bad).status_code == 422


# --- Dokümanlar ---


def test_document_lifecycle(tmp_path):
    with _client(tmp_path) as client:
        first = _upload(client)
        assert (first.status_code, first.json()["status"]) == (200, "indexed")
        assert _leftovers(tmp_path) == ["note.txt"]
        assert _upload(client).json()["status"] == "unchanged"
        # Aynı içerik başka adla: ikinci kopya tutulmaz, mevcut kayıt döner
        assert _upload(client, "copy.txt").json()["document"]["source"] == "note.txt"
        assert _leftovers(tmp_path) == ["note.txt"]

        documents = client.get("/api/documents").json()
        assert [(d["source"], d["uploaded"]) for d in documents] == [("note.txt", True)]
        deleted = client.delete(f"/api/documents/{documents[0]['id']}")
        assert deleted.json()["deleted_chunks"] == 1
        assert client.get("/api/documents").json() == [] and _leftovers(tmp_path) == []
        assert client.pipeline.bm25_index.count() == 0
        assert client.delete(f"/api/documents/{documents[0]['id']}").status_code == 404
        assert client.delete("/api/documents/note.txt").status_code == 422


def test_same_name_with_other_content_does_not_replace_document(tmp_path):
    with _client(tmp_path) as client:
        _upload(client)
        assert _upload(client, "NOTE.txt", b"Completely different content here.").status_code == 409
        assert (tmp_path / "uploads" / "note.txt").read_bytes() == NOTE
        assert len(client.get("/api/documents").json()) == 1


def test_unsafe_or_unreadable_uploads_leave_nothing_behind(tmp_path):
    with _client(tmp_path) as client:
        (tmp_path / "uploads").mkdir()
        cases = [
            ("../evil.txt", NOTE, 400),
            ("..\\evil.txt", NOTE, 400),
            ("CON.txt", NOTE, 400),
            ("a" * 200 + ".txt", NOTE, 400),
            ("run.exe", NOTE, 415),
            ("empty.txt", b"", 422),
            ("broken.pdf", b"not a pdf", 422),
        ]
        for name, content, expected in cases:
            assert _upload(client, name, content).status_code == expected, name
        assert _leftovers(tmp_path) == [] and not (tmp_path / "evil.txt").exists()
        assert client.get("/api/documents").json() == []


def test_embedder_outage_returns_503_and_keeps_index_clean(tmp_path):
    with _client(tmp_path) as client:
        client.embedder.down = True
        assert _upload(client).status_code == 503
        assert _leftovers(tmp_path) == [] and client.get("/api/documents").json() == []
        assert client.get("/api/health").json()["status"] == "degraded"


def test_oversized_upload_is_rejected_before_reading(tmp_path):
    with _client(tmp_path) as client:
        headers = {"content-length": str(10**9), "content-type": "multipart/form-data; boundary=x"}
        assert client.post("/api/documents/upload", headers=headers, content=b"").status_code == 413


# --- Güvenlik, ölçüm ve sağlık ---


def test_foreign_origin_and_host_are_rejected(tmp_path):
    with _client(tmp_path) as client:
        evil = {"origin": "https://evil.example"}
        assert client.post("/api/chat", json={"question": "x"}, headers=evil).status_code == 403
        assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400
        same = {"origin": "http://localhost"}
        assert client.post("/api/documents/upload", files={"file": ("n.txt", NOTE)}, headers=same).status_code == 200


def test_eval_latest_picks_newest_and_tolerates_missing(tmp_path):
    with _client(tmp_path) as client:
        assert client.get("/api/eval/latest").json() == {"retrieval": None, "generation": None}
        (tmp_path / "eval").mkdir()
        for scope, day in (("core", "2026-12-23"), ("full", "2026-12-24")):
            (tmp_path / "eval" / f"generation_{scope}.json").write_text(
                json.dumps({"scope": scope, "generated_at": day}), encoding="utf-8"
            )
        (tmp_path / "eval" / "retrieval.json").write_text("{bozuk", encoding="utf-8")
        body = client.get("/api/eval/latest").json()
        assert (body["generation"]["scope"], body["retrieval"]) == ("full", None)


def test_health_reports_index_without_secrets(tmp_path):
    with _client(tmp_path) as client:
        _upload(client)
        body = client.get("/api/health").json()
        assert body["index"] == {"vector_store": "numpy", "documents": 1, "chunks": 1}
        assert set(body["llm"]) == {"provider", "model", "configured"}


# --- Arayüz ---


def test_ui_is_served_locally_with_strict_csp(tmp_path):
    with _client(tmp_path) as client:
        for path, kind in (("/", "text/html"), ("/app.js", "text/javascript"), ("/styles.css", "text/css")):
            response = client.get(path)
            assert response.status_code == 200 and response.headers["content-type"].startswith(kind)
            assert "script-src 'self'" in response.headers["content-security-policy"]
        assert client.get("/api/nope").status_code == 404


def test_ui_has_no_external_assets_or_html_injection_sinks():
    for name in ("index.html", "app.js", "styles.css"):
        text = (_UI_DIR / name).read_text(encoding="utf-8")
        for forbidden in ("http://", "https://", "innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
            assert forbidden not in text, (name, forbidden)


@pytest.mark.parametrize("code", [400, 429, 503])
def test_default_gemini_client_never_resends(code):
    if Settings.from_env().llm_provider != "gemini":
        return
    sent = []

    def generate_content(**kwargs):
        sent.append(kwargs)
        raise errors.APIError(code, {"error": {"code": code, "message": "thinking", "status": "X"}})

    original = generator.get_gemini_client
    generator.get_gemini_client = lambda _: SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    )
    try:
        with pytest.raises(errors.APIError):
            _default_llm("answer", []).generate("s", "u", thinking_mode="off")
    finally:
        generator.get_gemini_client = original
    assert len(sent) == 1
