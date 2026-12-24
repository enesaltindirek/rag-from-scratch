"""Prompt Augmentation, Kaynaklı Cevap (`[dosya, s.X]`) ve İki Katmanlı Refusal ("Bilmiyorum") Üretici.

İki Katmanlı Refusal (Halüsinasyon Önleme) Mimarisi:
1. Katman (Retrieval Güven Kapısı — Pre-LLM):
   Aktif sıralayıcıya göre kalibre edilmiş alt eşik kontrolü yapar:
   - Re-ranker aktifse (`onnx` veya `gemini`): `top1.rerank_score < REFUSAL_MIN_RERANK_SCORE` (varsayılan `0.15`).
     *Neden 0.15?* 42 soruluk golden dataset'te korpus dışı sorular en fazla `p = 0.121` (held-out: `0.070`),
     cevaplanabilir 32 soru ise en az `p = 0.254` üretmektedir (en düşüğü Türkçe->İngilizce çapraz-dil);
     `0.50` gibi yüksek sabit bir eşik geçerli TR->EN soruları
     yanlışlıkla reddederdi.
   - Re-ranker kapalıysa (`none`): Dense kosinüs `< 0.40` (ve güçlü BM25 eşleşmesi yoksa) veya BM25-only `< 3.0`.
   1. Katmanda elenen sorular için **0 LLM token** harcanır ve doğrudan `REFUSAL_MESSAGE` döndürülür.

2. Katman (Prompt-Tabanlı Bağlam İçi Doğrulama + Atıf Tutarlılık Denetimi — Post-LLM):
   "Transformer eğitiminde kaç dolar bulut bütçesi harcandı?" gibi dokümanla aynı kelimeleri paylaşıp
   yüksek retrieval skoru (ölçümde `p = 0.24-0.50`) alan ancak cevabı metinde bulunmayan tuzak soruları yakalar.
   Ayrıca modelin ürettiği tüm `[dosya, s.X]` atıflarını gerçekten gönderilen `RetrievedChunk` listesiyle
   karşılaştırarak uydurma sayfa/kaynak atıflarını doğrular.
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import httpx
from google.genai import types

from src.core.config import (
    Settings,
    build_thinking_config,
    call_with_retry,
    get_gemini_client,
)
from src.core.language import detect_language
from src.core.retriever import RetrievedChunk

REFUSAL_MESSAGE: str = "Verilen dokümanlarda bu bilgi bulunmuyor."
REFUSAL_MESSAGE_EN: str = "The provided documents do not contain this information."


def refusal_message(query: str) -> str:
    return REFUSAL_MESSAGE_EN if detect_language(query) == "en" else REFUSAL_MESSAGE


# Metin içi [dosya_adı.pdf, s.4] veya [dosya_adı.pdf, p.4] kalıplarını yakalayan desen
_CITATION_RE = re.compile(
    r"\[([^\[\],]+?),\s*(?:s|p|sayfa|page)\.?\s*(\d+)\]",
    re.IGNORECASE,
)

# Tek köşeli parantezde birden çok sayfa: [dosya.pdf, s.4, 8], [dosya.pdf, s.7-8], [dosya.pdf, s.4 ve s.8]
_PAGE = r"(?:(?:s|p|sayfa|page)\.?\s*)?\d+"
_MULTI_CITATION_RE = re.compile(
    rf"\[([^\[\],]+?),\s*((?:s|p|sayfa|page)\.?\s*\d+(?:\s*(?:,|;|&|-|–|ve|and)\s*{_PAGE})+)\]",
    re.IGNORECASE,
)

_GROUNDED_SYSTEM_PROMPT = """Sen yalnızca verilen doküman parçalarına (<context>) dayanarak yanıt veren titiz bir teknik RAG asistanısın.

KESİN KURALLAR:
1. YALNIZCA BAĞLAMA DAYAN: Yalnızca <context> etiketleri arasındaki açık bilgileri kullan. Kendi ön eğitim bilgini kullanarak boşluk doldurma veya metinde yazmayan sayı, tarih, bütçe ya da detay uydurma.
2. DİL UYUMU: Cevabın TAMAMINI sorunun dilinde yaz (Türkçe veya İngilizce); kullanıcı mesajının sonunda dil belirtilmişse ona uy. Bu talimatların Türkçe olması cevap dilini etkilemez. Teknik terimleri koru.
3. ZORUNLU METİN İÇİ ATIF: Kullandığın her bilginin veya cümlenin sonuna, ilgili parçanın başlığındaki TAM dosya adını ve sayfa numarasını tam olarak `[dosya_adı, s.X]` biçiminde ekle (örnek: `[attention_is_all_you_need_1706.03762.pdf, s.4]`). Asla <context> içinde verilmeyen bir dosya adı veya sayfa numarası yazma. Kaynak listesini cevabın altına ayrıca ekleme (sistem otomatik ekleyecektir). Her atıfta tek sayfa olsun: `[dosya, s.4] [dosya, s.5]`.
4. KISMİ CEVAP: Soru birden çok bilgi istiyor ve parçalar bunların yalnızca bir kısmını içeriyorsa bulunan kısımları atıflarıyla cevapla, sonra `Dokümanlarda bulunamayan:` (İngilizce cevapta `Not found in the documents:`) ile başlayan tek bir satırda eksik kısımları yaz. Bir bilginin bulunmadığını yazmadan önce bütün parçalarda ara.
5. HESAPLAMA: Soru fark, oran, sıralama veya en iyi / en yakın olanı istiyorsa ve gereken sayılar parçalarda varsa sonucu kendin çıkar, işlemi düz metinle göster (LaTeX kullanma). Sonucun metinde hazır yazmaması eksik bilgi sayılmaz.
6. TABLOLAR: `Sütun: değer | Sütun: değer` biçimindeki her satır tek bir tablo satırıdır. Değeri yalnızca kendi sütun adıyla ve satır adıyla birlikte oku; `A / B: değer` her iki sütun için ortaktır.
7. BİLMİYORUM (REFUSAL) KURALI: İstenen bilgilerin HİÇBİRİ <context> içindeki parçalarda açıkça yoksa, özür veya ek açıklama yazmadan YALNIZCA kullanıcı mesajının sonunda verilen ret cümlesini tam olarak döndür."""


@dataclass(slots=True)
class Citation:
    """Doğrulanmış tek bir kaynak atıfı."""

    source: str
    page: int
    score: float
    chunk_id: str


@dataclass(slots=True)
class GenerationStats:
    """LLM çağrısına ait gecikme, token ve düşünme (thinking) gözlemlenebilirlik kaydı."""

    provider: str
    model: str
    thinking_mode: str
    thinking_config_applied: str
    latency_ms: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    llm_called: bool = True


@dataclass(slots=True)
class AnswerResult:
    """`generator` ve `pipeline.answer()` tarafından döndürülen uçtan uca kaynaklı cevap nesnesi."""

    query: str
    answer: str
    formatted_answer: str
    refused: bool
    refusal_reason: str | None
    citations: list[Citation] = field(default_factory=list)
    unverified_citations: list[str] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    stats: GenerationStats | None = None


@dataclass(slots=True)
class RawLLMResponse:
    """Alt LLM sağlayıcılarının (`gemini` veya `openai_compat`) döndürdüğü ortak ham yanıt."""

    text: str
    stats: GenerationStats


class BaseLLMBackend(ABC):
    """LLM sağlayıcı soyutlaması (`LLM_PROVIDER=gemini|openai_compat`)."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        thinking_mode: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> RawLLMResponse:
        """Sistem + kullanıcı istemine göre ham metin ve token/gecikme istatistiklerini üretir."""


class GeminiLLMBackend(BaseLLMBackend):
    """Singleton `genai.Client` ve `GEMINI_THINKING` destekli ana Gemini API sağlayıcısı."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        default_thinking: str | None = None,
        api_key: str | None = None,
        max_retries: int = 4,
        thinking_fallback: bool = True,
    ) -> None:
        settings = Settings.from_env()
        self._max_retries = max_retries
        self._thinking_fallback = thinking_fallback
        self.model_name = model_name or settings.gemini_model
        self.default_thinking = default_thinking or settings.gemini_thinking
        self._api_key = api_key

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        thinking_mode: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> RawLLMResponse:
        resolved_thinking = (thinking_mode or self.default_thinking).strip().lower()
        client = get_gemini_client(self._api_key)
        thinking_cfg = build_thinking_config(resolved_thinking, self.model_name)
        applied_desc = repr(thinking_cfg) if thinking_cfg is not None else "None (model default)"

        t0 = time.perf_counter()

        def _invoke(cfg: types.ThinkingConfig | None):
            return client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    thinking_config=cfg,
                ),
            )

        try:
            resp = call_with_retry(lambda: _invoke(thinking_cfg), max_retries=self._max_retries)
        except Exception as exc:
            err_upper = str(exc).upper()
            # Belirli bir model varyantı MINIMAL seviyesini 400 ile reddederse güvenli budget=0 yedeklemesi
            if (
                self._thinking_fallback
                and thinking_cfg is not None
                and "400" in err_upper
                and ("THINKING" in err_upper or "MINIMAL" in err_upper)
            ):
                fallback_cfg = types.ThinkingConfig(thinking_budget=0)
                applied_desc = f"fallback:{fallback_cfg!r}"
                resp = call_with_retry(
                    lambda: _invoke(fallback_cfg), max_retries=self._max_retries
                )
            elif "404" in err_upper or "NOT_FOUND" in err_upper:
                available_flash: list[str] = []
                try:
                    for m in client.models.list():
                        m_name = str(getattr(m, "name", "")).removeprefix("models/")
                        if "flash" in m_name.lower():
                            available_flash.append(m_name)
                except Exception:
                    pass
                hint = (
                    f" Hesabınızda erişilebilir Flash modelleri: {available_flash[:8]}"
                    if available_flash
                    else ""
                )
                raise RuntimeError(
                    f"GEMINI_MODEL='{self.model_name}' API üzerinde bulunamadı (HTTP 404). "
                    f".env dosyasındaki GEMINI_MODEL değerini kontrol edin.{hint}"
                ) from exc
            else:
                raise

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        usage = getattr(resp, "usage_metadata", None)
        prompt_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        thought_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
        total_tok = int(getattr(usage, "total_token_count", 0) or (prompt_tok + output_tok + thought_tok))

        return RawLLMResponse(
            text=(resp.text or "").strip(),
            stats=GenerationStats(
                provider="gemini",
                model=self.model_name,
                thinking_mode=resolved_thinking,
                thinking_config_applied=applied_desc,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tok,
                output_tokens=output_tok,
                thinking_tokens=thought_tok,
                total_tokens=total_tok,
                llm_called=True,
            ),
        )


class OpenAICompatLLMBackend(BaseLLMBackend):
    """İleride tek ayarla (`LLM_PROVIDER=openai_compat`) Ollama `/v1`, vLLM veya LM Studio'ya geçiş sağlayan istemci."""

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
        *,
        timeout_seconds: float = 120.0,
    ) -> None:
        settings = Settings.from_env()
        self.base_url = (base_url or settings.openai_compat_base_url).rstrip("/")
        self.model_name = model_name or settings.openai_compat_model
        self.api_key = api_key or settings.openai_compat_api_key
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        thinking_mode: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> RawLLMResponse:
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        choices = data.get("choices") or []
        content = ""
        if choices:
            content = str((choices[0].get("message") or {}).get("content") or "").strip()

        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0) or 0)
        c_tok = int(usage.get("completion_tokens", 0) or 0)
        t_tok = int(usage.get("total_tokens", 0) or (p_tok + c_tok))

        return RawLLMResponse(
            text=content,
            stats=GenerationStats(
                provider="openai_compat",
                model=self.model_name,
                thinking_mode=thinking_mode or "n/a",
                thinking_config_applied="n/a (openai_compat)",
                latency_ms=latency_ms,
                prompt_tokens=p_tok,
                output_tokens=c_tok,
                thinking_tokens=0,
                total_tokens=t_tok,
                llm_called=True,
            ),
        )


def create_llm_backend(provider: str | None = None) -> BaseLLMBackend:
    """`LLM_PROVIDER` (`gemini` | `openai_compat`) ayarına göre ilgili LLM istemcisini döndürür."""
    chosen = (provider or Settings.from_env().llm_provider).strip().lower()
    if chosen == "gemini":
        return GeminiLLMBackend()
    if chosen == "openai_compat":
        return OpenAICompatLLMBackend()
    raise ValueError(
        f"Desteklenmeyen LLM_PROVIDER: {chosen!r}. Geçerli seçenekler: 'gemini', 'openai_compat'."
    )


def evaluate_retrieval_gate(
    retrieved: list[RetrievedChunk],
    *,
    min_rerank_score: float | None = None,
    min_dense_score: float | None = None,
    min_bm25_score: float | None = None,
) -> tuple[bool, str | None]:
    """1. Katman Refusal Kapısı: Getirilen parçaların güven skorunu aktif moda göre denetler.

    Dönüş: `(passes_gate, refusal_reason)`
    """
    if not retrieved:
        return False, "no_retrieved_chunks"

    settings = Settings.from_env()
    rr_thresh = (
        settings.refusal_min_rerank_score if min_rerank_score is None else min_rerank_score
    )
    dense_thresh = (
        settings.refusal_min_dense_score if min_dense_score is None else min_dense_score
    )
    bm25_thresh = settings.refusal_min_bm25_score if min_bm25_score is None else min_bm25_score

    # 1. Re-ranker aktifse kalibre olasılık skoruna (p in (0, 1)) bak
    rerank_scores = [c.rerank_score for c in retrieved if c.rerank_score is not None]
    if rerank_scores:
        best_rr = max(rerank_scores)
        if best_rr < rr_thresh:
            return False, f"low_rerank_score ({best_rr:.4f} < {rr_thresh:.2f})"
        return True, None

    # 2. Re-ranker kapalıysa ('none') aktif arama kanalının skoruna bak
    dense_scores = [c.dense_score for c in retrieved if c.dense_score is not None]
    bm25_scores = [c.bm25_score for c in retrieved if c.bm25_score is not None]

    best_dense = max(dense_scores) if dense_scores else None
    best_bm25 = max(bm25_scores) if bm25_scores else None

    if best_dense is not None:
        # Güçlü bir tam kelime BM25 eşleşmesi (>= 3 * bm25_thresh) varsa düşük dense skorunu telafi edebilir
        has_strong_lexical = best_bm25 is not None and best_bm25 >= (bm25_thresh * 3.0)
        if best_dense < dense_thresh and not has_strong_lexical:
            return False, f"low_dense_score ({best_dense:.4f} < {dense_thresh:.2f})"
        return True, None

    if best_bm25 is not None and best_bm25 < bm25_thresh:
        return False, f"low_bm25_score ({best_bm25:.2f} < {bm25_thresh:.2f})"

    return True, None


def build_augmented_prompt(query: str, retrieved: list[RetrievedChunk]) -> str:
    """Getirilen parçaları kaynak ve sayfa üstbilgileriyle `<context>` bloğuna yerleştirir."""
    blocks: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        ch = item.chunk
        heading_note = f" | Bölüm: {ch.section_heading}" if ch.section_heading else ""
        blocks.append(
            f"[Parça {idx}] Kaynak: {ch.source} | Sayfa: {ch.page}{heading_note}\n{item.prompt_text}"
        )
    context_str = "\n\n---\n\n".join(blocks)
    language = detect_language(query)
    if language == "en":
        # Talimat dili cevap dilini çektiği için son talimat da İngilizce verilir
        return (
            f"<context>\n{context_str}\n</context>\n\n"
            f"Question: {query.strip()}\n\n"
            "Answer entirely in English, based only on the <context> above, with inline citations in the form "
            f"`[file_name, s.X]` (if none of the information is there, write only `{REFUSAL_MESSAGE_EN}`):"
        )
    return (
        f"<context>\n{context_str}\n</context>\n\n"
        f"Soru: {query.strip()}\n\n"
        f"{'Cevabın tamamını Türkçe yaz. ' if language == 'tr' else 'Cevabı sorunun dilinde yaz. '}"
        "Yukarıdaki <context> parçalarına dayanarak ve `[dosya_adı, s.X]` biçiminde metin içi "
        "atıf vererek yanıtla (bilgi yoksa yalnızca `Verilen dokümanlarda bu bilgi bulunmuyor.` yaz):"
    )


def _is_llm_refusal(text: str) -> bool:
    norm = text.strip().lower()
    if not norm:
        return True
    refusal_phrases = (
        "verilen dokümanlarda bu bilgi bulunmuyor",
        "verilen dokumanlarda bu bilgi bulunmuyor",
        "dokümanlarda bu bilgi yer almıyor",
        "bağlamda bu bilgi bulunmuyor",
        "the provided documents do not contain this information",
    )
    # Kısa bir yanıt doğrudan refusal cümlesini içeriyorsa refusal kabul et
    return any(phrase in norm for phrase in refusal_phrases) and len(norm) < 220


def _split_multi_page(match: re.Match[str]) -> str:
    """Çok sayfalı atıfı tek sayfalılara böler; yoksa sayfaların hiçbiri doğrulanmazdı."""
    pages: list[int] = []
    for start, end in re.findall(r"(\d+)(?:\s*[-–]\s*\D{0,6}(\d+))?", match.group(2)):
        first, last = int(start), int(end or start)
        # Ters veya aşırı geniş aralıkta yalnızca yazılan iki sayfa denetlenir
        pages += range(first, last + 1) if first <= last <= first + 20 else [first, last]
    return " ".join(f"[{match.group(1)}, s.{page}]" for page in dict.fromkeys(pages))


def verify_and_extract_citations(
    answer_text: str,
    retrieved: list[RetrievedChunk],
) -> tuple[str, list[Citation], list[str]]:
    """Cevap içindeki `[dosya, s.X]` atıflarını gerçekten getirilen parçalarla doğrular.

    - `[dosya, p.4]` veya `[dosya, sayfa 4]` gibi varyasyonları standart `[dosya, s.4]` biçimine normalize eder.
    - `[dosya, s.4, 8]` ve `[dosya, s.7-8]` gibi çok sayfalı atıfları tek sayfalılara böler.
    - Getirilen `retrieved` listesinde bulunmayan `(dosya, sayfa)` çiftlerini `unverified_citations` olarak
      ayırır ve metinden temizler; böylece uydurma sayfa atıfları asla kullanıcıya doğrulanmış gibi sunulmaz.
    """
    # Geçerli (source, page) -> en yüksek skorlu RetrievedChunk eşlemesi
    valid_lookup: dict[tuple[str, int], RetrievedChunk] = {}
    by_basename_lower: dict[tuple[str, int], RetrievedChunk] = {}

    for item in retrieved:
        key = (item.chunk.source, int(item.chunk.page))
        if key not in valid_lookup:
            valid_lookup[key] = item
        lower_key = (item.chunk.source.lower(), int(item.chunk.page))
        if lower_key not in by_basename_lower:
            by_basename_lower[lower_key] = item

    verified: list[Citation] = []
    seen_verified: set[tuple[str, int]] = set()
    unverified: list[str] = []

    def _replace_match(match: re.Match[str]) -> str:
        raw_src = match.group(1).strip().strip("'\"`")
        page_num = int(match.group(2))
        matched_item = valid_lookup.get((raw_src, page_num)) or by_basename_lower.get(
            (raw_src.lower(), page_num)
        )

        if matched_item is not None:
            canonical_src = matched_item.chunk.source
            v_key = (canonical_src, page_num)
            if v_key not in seen_verified:
                seen_verified.add(v_key)
                verified.append(
                    Citation(
                        source=canonical_src,
                        page=page_num,
                        score=float(matched_item.score),
                        chunk_id=matched_item.chunk.chunk_id,
                    )
                )
            return f"[{canonical_src}, s.{page_num}]"

        unverified.append(match.group(0))
        return ""

    single_page = _MULTI_CITATION_RE.sub(_split_multi_page, answer_text)
    cleaned_answer = _CITATION_RE.sub(_replace_match, single_page)
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()
    return cleaned_answer, verified, unverified


def format_answer_with_sources(
    answer_text: str,
    citations: list[Citation],
    *,
    cite: bool = True,
    refused: bool = False,
) -> str:
    """Metin içi atıflı cevabın altına temiz ve tekilleştirilmiş `Kaynaklar:` listesi ekler."""
    if not cite or refused or not citations:
        return answer_text

    source_lines = [
        f"- {c.source} (Sayfa {c.page}, Skor: {c.score:.4f})" for c in citations
    ]
    return f"{answer_text}\n\nKaynaklar:\n" + "\n".join(source_lines)


class RAGGenerator:
    """Retrieval sonuçlarını alıp iki katmanlı refusal ve doğrulanmış atıflarla cevap üreten sınıf."""

    def __init__(self, llm_backend: BaseLLMBackend | None = None) -> None:
        self.llm = llm_backend or create_llm_backend()

    def generate_answer(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        *,
        cite: bool = True,
        thinking_mode: str | None = None,
        max_output_tokens: int = 2048,  # çok parçalı cevaplar 1024 sınırına sığmayabilir
    ) -> AnswerResult:
        settings = Settings.from_env()
        resolved_thinking = (thinking_mode or settings.gemini_thinking).strip().lower()

        # 1. Katman: Pre-LLM Retrieval Güven Kapısı (0 token harcayarak korpus dışı soruları reddeder)
        passes_gate, gate_reason = evaluate_retrieval_gate(retrieved)
        if not passes_gate:
            return AnswerResult(
                query=query,
                answer=refusal_message(query),
                formatted_answer=refusal_message(query),
                refused=True,
                refusal_reason=f"retrieval_gate:{gate_reason}",
                citations=[],
                unverified_citations=[],
                retrieved_chunks=retrieved,
                stats=GenerationStats(
                    provider=settings.llm_provider,
                    model=settings.gemini_model
                    if settings.llm_provider == "gemini"
                    else settings.openai_compat_model,
                    thinking_mode=resolved_thinking,
                    thinking_config_applied="skipped (pre-LLM refusal gate)",
                    latency_ms=0.0,
                    llm_called=False,
                ),
            )

        # 2. Katman: Grounded Prompt + LLM Çağrısı + Atıf Doğrulama
        user_prompt = build_augmented_prompt(query, retrieved)
        raw_resp = self.llm.generate(
            _GROUNDED_SYSTEM_PROMPT,
            user_prompt,
            thinking_mode=resolved_thinking,
            temperature=0.0,
            max_output_tokens=max_output_tokens,
        )

        if _is_llm_refusal(raw_resp.text):
            return AnswerResult(
                query=query,
                answer=refusal_message(query),
                formatted_answer=refusal_message(query),
                refused=True,
                refusal_reason="insufficient_context_llm",
                citations=[],
                unverified_citations=[],
                retrieved_chunks=retrieved,
                stats=raw_resp.stats,
            )

        cleaned_text, verified_cites, unverified_cites = verify_and_extract_citations(
            raw_resp.text, retrieved
        )

        if not cite:
            # cite=False istendiyse metin içi köşeli parantez atıflarını da sadeleştir
            plain_text = _CITATION_RE.sub("", cleaned_text)
            plain_text = re.sub(r"[ \t]{2,}", " ", plain_text).strip()
            return AnswerResult(
                query=query,
                answer=plain_text,
                formatted_answer=plain_text,
                refused=False,
                refusal_reason=None,
                citations=verified_cites,
                unverified_citations=unverified_cites,
                retrieved_chunks=retrieved,
                stats=raw_resp.stats,
            )

        formatted = format_answer_with_sources(
            cleaned_text,
            verified_cites,
            cite=True,
            refused=False,
        )
        return AnswerResult(
            query=query,
            answer=cleaned_text,
            formatted_answer=formatted,
            refused=False,
            refusal_reason=None,
            citations=verified_cites,
            unverified_citations=unverified_cites,
            retrieved_chunks=retrieved,
            stats=raw_resp.stats,
        )
