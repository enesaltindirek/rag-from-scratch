"""FastAPI REST uç noktaları ve web arayüzü (`uvicorn src.api:app`).

- İndeks bellekte tutulur ve tek kilitle korunur; bu yüzden tek worker ile çalıştırılmalıdır.
  Kilit yalnızca arama ve indeks değişikliği sırasında tutulur, LLM cevabı beklenirken değil.
- Vektör deposu sunucu genelindedir (`VECTOR_STORE`): BM25 indeksi depolar arasında ortak
  olduğundan istek bazında depo değiştirmek ikisini uyumsuz bırakırdı.
- Kimlik doğrulama yoktur. Yerel kullanım varsayılır: yalnızca `API_ALLOWED_HOSTS` adresleri
  kabul edilir ve başka bir web sitesinden gelen değiştirici istekler reddedilir.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import shutil
import tempfile
import threading
import time
import unicodedata
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from google.genai import errors
from pydantic import BaseModel, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.agents.graph import AgenticRAG, LLMFactory
from src.core.chunker import Chunk
from src.core.config import PROJECT_ROOT, MissingAPIKeyError, Settings, has_valid_gemini_key
from src.core.embedder import OllamaEmbedError
from src.core.generator import (
    BaseLLMBackend,
    GeminiLLMBackend,
    GenerationStats,
    RAGGenerator,
    RawLLMResponse,
    create_llm_backend,
)
from src.core.ingest import (
    SUPPORTED_EXTENSIONS,
    UnsafeFilePathError,
    compute_sha256,
    sanitize_filename,
)
from src.core.retriever import RetrievedChunk, SearchMode
from src.pipeline import RAGPipeline
from src.stores import DocumentRecord

logger = logging.getLogger(__name__)

_MULTIPART_OVERHEAD = 64 * 1024  # sınır satırları ve başlıklar için pay
_MAX_FILENAME_CHARS = 150
_UI_DIR = Path(__file__).resolve().parent / "ui"
_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src data:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
# Windows kayıt defteri .js için text/plain verebilir; `nosniff` ile betik yüklenmezdi
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


# --- Şemalar ---


class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    agentic: bool = False
    mode: SearchMode = "hybrid"
    reranker: Literal["onnx", "none"] = "onnx"
    top_k: int | None = Field(default=None, ge=1, le=15)
    thinking: Literal["off", "low", "default"] | None = None


class CitationOut(BaseModel):
    source: str
    page: int
    score: float
    chunk_id: str


class ChunkOut(BaseModel):
    chunk_id: str
    source: str
    page: int
    section: str
    text: str
    score: float
    dense_score: float | None
    bm25_score: float | None
    rrf_score: float | None
    rerank_score: float | None


class Usage(BaseModel):
    llm_calls: int
    model: str | None
    thinking: str | None
    prompt_tokens: int
    output_tokens: int
    thinking_tokens: int
    llm_latency_ms: float
    total_ms: float


class AgentRun(BaseModel):
    searched_queries: list[str]
    stop_reason: str | None
    trace: list[dict[str, Any]]


class ChatResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    refusal_layer: Literal[1, 2] | None
    refusal_reason: str | None
    citations: list[CitationOut]
    unverified_citations: list[str]
    chunks: list[ChunkOut]
    usage: Usage
    agent: AgentRun | None


class DocumentOut(BaseModel):
    id: str
    source: str
    pages: int
    chunks: int
    indexed_at: str
    uploaded: bool  # dosya `data/uploads/` içinde; silinince dosya da gider


class UploadResponse(BaseModel):
    status: Literal["indexed", "unchanged"]
    document: DocumentOut
    warnings: list[str]


class DeleteResponse(BaseModel):
    id: str
    source: str
    deleted_chunks: int


# --- Yardımcılar ---


class _RequestSearch:
    """Aramayı kilit altında ve isteğin `mode`/`top_k` ayarlarıyla yapar (`Searcher` uyumlu)."""

    def __init__(self, pipeline: RAGPipeline, lock: threading.Lock, request: ChatRequest) -> None:
        self._pipeline, self._lock, self._request = pipeline, lock, request

    def search(self, query: str, **kwargs: Any) -> list[RetrievedChunk]:
        with self._lock:
            return self._pipeline.search(
                query, mode=self._request.mode, top_k=self._request.top_k, **kwargs
            )

    def neighbors(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        with self._lock:
            return self._pipeline.neighbors(chunks)

    def complete_tables(self, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        with self._lock:
            return self._pipeline.complete_tables(hits)

    def mark_cut_tables(self, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        with self._lock:
            return self._pipeline.mark_cut_tables(hits)


class _RecordingLLM(BaseLLMBackend):
    """İsteğin LLM kullanımını toplar ve sağlayıcı hatalarını HTTP hatasına çevirir."""

    def __init__(self, llm: BaseLLMBackend, calls: list[GenerationStats]) -> None:
        self._llm, self._calls = llm, calls

    def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> RawLLMResponse:
        try:
            response = self._llm.generate(system_prompt, user_prompt, **kwargs)
        except MissingAPIKeyError as exc:
            raise HTTPException(503, "GEMINI_API_KEY tanımlı değil.") from exc
        except Exception as exc:
            logger.exception("LLM çağrısı başarısız")
            source = exc if isinstance(exc, errors.APIError) else exc.__cause__
            code = source.code if isinstance(source, errors.APIError) else None
            if code == 429:
                raise HTTPException(429, "LLM kotası veya hız sınırı doldu.") from exc
            if code == 404:
                raise HTTPException(502, "LLM modeli bulunamadı; GEMINI_MODEL ayarını kontrol edin.") from exc
            raise HTTPException(502, "LLM çağrısı başarısız oldu; ayrıntı sunucu kaydında.") from exc
        self._calls.append(response.stats)
        return response


def _usage(calls: list[GenerationStats], started: float) -> Usage:
    return Usage(
        llm_calls=len(calls),
        model=calls[-1].model if calls else None,
        thinking=calls[-1].thinking_mode if calls else None,
        prompt_tokens=sum(c.prompt_tokens for c in calls),
        output_tokens=sum(c.output_tokens for c in calls),
        thinking_tokens=sum(c.thinking_tokens for c in calls),
        llm_latency_ms=round(sum(c.latency_ms for c in calls), 1),
        total_ms=round((time.perf_counter() - started) * 1000.0, 1),
    )


def _chunk_out(item: RetrievedChunk) -> ChunkOut:
    return ChunkOut(
        chunk_id=item.chunk.chunk_id,
        source=item.chunk.source,
        page=item.chunk.page,
        section=item.chunk.section_heading,
        text=item.chunk.text,
        score=item.score,
        dense_score=item.dense_score,
        bm25_score=item.bm25_score,
        rrf_score=item.rrf_score,
        rerank_score=item.rerank_score,
    )


def _document_out(record: DocumentRecord, uploads_dir: Path) -> DocumentOut:
    return DocumentOut(
        id=record.doc_hash,
        source=record.source,
        pages=record.total_pages,
        chunks=record.chunk_count,
        indexed_at=record.indexed_at,
        uploaded=(uploads_dir / record.source).is_file(),
    )


def _validated_filename(raw: str | None) -> str:
    name = unicodedata.normalize("NFC", raw or "")
    try:
        name = sanitize_filename(name)
    except UnsafeFilePathError as exc:
        raise HTTPException(400, str(exc)) from exc
    if len(name) > _MAX_FILENAME_CHARS:
        raise HTTPException(400, f"Dosya adı en fazla {_MAX_FILENAME_CHARS} karakter olabilir.")
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            415, f"Desteklenen dosya türleri: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return name


def _default_llm(_purpose: str, _chunks: Sequence[RetrievedChunk]) -> BaseLLMBackend:
    """Her soru en fazla görünen sayıda istek göndersin diye sessiz tekrar ve yedek ayar kapalıdır."""
    if Settings.from_env().llm_provider == "gemini":
        return GeminiLLMBackend(max_retries=0, thinking_fallback=False)
    return create_llm_backend()


def _read_report(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def create_app(
    *,
    pipeline: RAGPipeline | None = None,
    llm_for: LLMFactory | None = None,
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads",
    eval_dir: Path = PROJECT_ROOT / "eval" / "results",
) -> FastAPI:
    """`pipeline` ve `llm_for` verilmezse `.env` ayarlarıyla oluşturulur."""
    settings = Settings.from_env()
    max_upload_bytes = int(settings.max_file_size_mb * 1024 * 1024)
    lock = threading.Lock()
    make_llm: LLMFactory = llm_for or _default_llm

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pipeline = pipeline or RAGPipeline()
        yield
        if pipeline is None:
            app.state.pipeline.close()

    app = FastAPI(title="rag-from-scratch", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def guard_requests(request: Request, call_next: Any) -> Any:
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin is not None and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "Başka bir siteden gelen istek reddedildi."}, 403)
        if request.method == "POST" and request.url.path == "/api/documents/upload":
            # Gövde diske yazılmadan önce denetle; uvicorn Content-Length'ten fazlasını okumaz
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                return JSONResponse({"detail": "Content-Length gerekli."}, 411)
            if int(length) > max_upload_bytes + _MULTIPART_OVERHEAD:
                return JSONResponse(
                    {"detail": f"Dosya {settings.max_file_size_mb:g} MB sınırını aşıyor."}, 413
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path not in {"/docs", "/redoc"}:  # Swagger sayfaları kendi betiklerini yükler
            response.headers["Content-Security-Policy"] = _CSP
            response.headers["Cache-Control"] = "no-cache"
        return response

    hosts = os.getenv("API_ALLOWED_HOSTS", "localhost,127.0.0.1")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=[h.strip() for h in hosts.split(",") if h.strip()]
    )

    @app.exception_handler(OllamaEmbedError)
    async def embedder_unavailable(_: Request, exc: OllamaEmbedError) -> JSONResponse:
        logger.error("Embedding hatası: %s", exc)
        return JSONResponse({"detail": "Embedding servisine (Ollama) ulaşılamadı."}, 503)

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request) -> ChatResponse:
        started = time.perf_counter()
        searcher = _RequestSearch(request.app.state.pipeline, lock, body)
        calls: list[GenerationStats] = []

        def recorded(purpose: str, chunks: Sequence[RetrievedChunk]) -> BaseLLMBackend:
            return _RecordingLLM(make_llm(purpose, chunks), calls)

        if body.agentic:
            state = AgenticRAG(
                searcher, recorded, reranker_provider=body.reranker, thinking_mode=body.thinking
            ).run(body.question)
            chunks, citations = state["chunks"], state["citations"]
            answer, unverified = state["answer"], state["unverified_citations"]
            layer, reason = state["refusal_layer"], state["refusal_reason"]
            agent = AgentRun(
                searched_queries=state["searched_queries"],
                stop_reason=state["stop_reason"],
                trace=state["trace"],
            )
        else:
            # `RAGPipeline.answer` ile aynı adımlar; ayrı çağrılır ki LLM beklerken kilit tutulmasın
            chunks = searcher.complete_tables(
                searcher.search(body.question, reranker_provider=body.reranker, use_rewrite=False)
            )
            result = RAGGenerator(recorded("answer", chunks)).generate_answer(
                body.question, chunks, thinking_mode=body.thinking
            )
            answer, citations = result.answer, result.citations
            unverified, reason = result.unverified_citations, result.refusal_reason
            layer = (1 if (reason or "").startswith("retrieval_gate") else 2) if result.refused else None
            agent = None

        return ChatResponse(
            question=body.question,
            answer=answer,
            refused=layer is not None,
            refusal_layer=layer,
            refusal_reason=reason,
            citations=[
                CitationOut(source=c.source, page=c.page, score=c.score, chunk_id=c.chunk_id)
                for c in citations
            ],
            unverified_citations=unverified,
            chunks=[_chunk_out(c) for c in chunks],
            usage=_usage(calls, started),
            agent=agent,
        )

    @app.get("/api/documents")
    def list_documents(request: Request) -> list[DocumentOut]:
        with lock:
            return [
                _document_out(r, uploads_dir)
                for r in request.app.state.pipeline.list_documents()
            ]

    @app.post("/api/documents/upload")
    def upload_document(file: UploadFile, request: Request) -> UploadResponse:
        rag: RAGPipeline = request.app.state.pipeline
        name = _validated_filename(file.filename)
        if file.size is not None and file.size > max_upload_bytes:
            raise HTTPException(413, f"Dosya {settings.max_file_size_mb:g} MB sınırını aşıyor.")

        uploads_dir.mkdir(parents=True, exist_ok=True)
        # Dosya adı kaynak atfına girdiği için geçici klasörde de asıl adıyla durur
        with tempfile.TemporaryDirectory(prefix=".incoming_", dir=uploads_dir) as tmp:
            staged = Path(tmp) / name
            with staged.open("wb") as fh:
                shutil.copyfileobj(file.file, fh)
            digest = compute_sha256(staged)

            with lock:
                for record in rag.list_documents():
                    if record.source.casefold() == name.casefold() and record.doc_hash != digest:
                        raise HTTPException(
                            409, f"'{record.source}' adıyla farklı içerikte bir doküman var; önce onu silin."
                        )
                result = rag.add_document(staged, allowed_root=tmp)
                if result.status == "skipped":
                    raise HTTPException(422, " ".join(result.warnings) or "Dosya okunamadı.")
                if result.status == "indexed":
                    os.replace(staged, uploads_dir / name)
                record = next(r for r in rag.list_documents() if r.doc_hash == digest)
        return UploadResponse(
            status="unchanged" if result.status == "unchanged" else "indexed",
            document=_document_out(record, uploads_dir),
            warnings=result.warnings,
        )

    @app.delete("/api/documents/{doc_id}")
    def delete_document(
        doc_id: Annotated[str, PathParam(pattern="^[0-9a-f]{64}$")], request: Request
    ) -> DeleteResponse:
        """Dokümanı indeksten siler. Dosyanın kendisi yalnızca `data/uploads/` içindeyse silinir."""
        rag: RAGPipeline = request.app.state.pipeline
        with lock:
            if all(r.doc_hash != doc_id for r in rag.list_documents()):
                raise HTTPException(404, "Doküman bulunamadı.")
            removed = rag.remove_document(doc_id)
            uploaded = uploads_dir / removed.source
            if uploaded.is_file() and compute_sha256(uploaded) == doc_id:
                uploaded.unlink()
        return DeleteResponse(
            id=doc_id, source=removed.source, deleted_chunks=removed.deleted_vector_chunks
        )

    @app.get("/api/eval/latest")
    def latest_eval() -> dict[str, Any]:
        """`eval/results` içindeki son arama ve üretim raporları; yoksa `null`."""
        generation = [r for p in eval_dir.glob("generation_*.json") if (r := _read_report(p))]
        return {
            "retrieval": _read_report(eval_dir / "retrieval.json"),
            "generation": max(generation, key=lambda r: str(r.get("generated_at", "")), default=None),
        }

    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        rag: RAGPipeline = request.app.state.pipeline
        try:
            rag.embedder.check_health()
            embedder_ok = True
        except OllamaEmbedError:
            embedder_ok = False
        gemini = settings.llm_provider == "gemini"
        llm_ok = has_valid_gemini_key(settings.gemini_api_key) if gemini else True
        with lock:
            documents, chunks = len(rag.list_documents()), rag.vector_store.count()
        return {
            "status": "ok" if embedder_ok and llm_ok else "degraded",
            "embedder": {"model": settings.embedding_model, "reachable": embedder_ok},
            "llm": {
                "provider": settings.llm_provider,
                "model": settings.gemini_model if gemini else settings.openai_compat_model,
                "configured": llm_ok,  # anahtarın varlığı; geçerliliği sınanmaz
            },
            "index": {
                "vector_store": rag.vector_store.store_name,
                "documents": documents,
                "chunks": chunks,
            },
            "upload": {
                "max_mb": settings.max_file_size_mb,
                "extensions": sorted(SUPPORTED_EXTENSIONS),
            },
        }

    # En sonda: `/api/*` ve `/docs` yolları önce eşleşir
    app.mount("/", StaticFiles(directory=_UI_DIR, html=True), name="ui")
    return app


app = create_app()
