"""Adım 4 canlı doğrulama betiği (`generator.py`, `pipeline.py` ve İki Katmanlı Refusal):

Test Senaryoları:
1. Geçerli İngilizce Teknik Soru (`1/sqrt(d_k)` ölçekleme) -> `[dosya, s.4]` atıf tutarlılığı ve
   `ThinkingLevel.MINIMAL` (`GEMINI_THINKING=off`) telemetrisi.
2. Geçerli Saf Türkçe Çapraz-Dil Sorusu (Positional Encoding, Jina ONNX `p=0.3094`) ->
   Kalibre eşik (`0.15`) sayesinde reddedilmeden Türkçe kaynaklı cevap (`[attention..., s.6]`) üretimi.
3. `RERANKER_PROVIDER=none` durumunda da geçerli sorunun ve 1. Katman korpus dışı refusal'ın çalışması.
4. 1. Katman (Pre-LLM) Korpus Dışı Tuzak Soru ("Sourdough ekmek tarifi / İstanbul 2026 nüfusu") ->
   0 LLM token harcayarak anında `"Verilen dokümanlarda bu bilgi bulunmuyor."` dönüşü.
5. 2. Katman (Prompt-Tabanlı) Alan-İçi Cevapsız Tuzak Soru ("Transformer eğitiminde kaç dolar bulut bütçesi harcandı?") ->
   Retrieval'dan geçse bile (`p ~ 0.40`) LLM'in uydurmadan `"Verilen dokümanlarda bu bilgi bulunmuyor."` döndürmesi.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import has_valid_gemini_key  # noqa: E402
from src.core.generator import REFUSAL_MESSAGE  # noqa: E402
from src.pipeline import RAGPipeline  # noqa: E402


def _print_result(label: str, res) -> None:
    print(f"=== {label} ===")
    print(f"Soru: {res.query}")
    print(f"Refused: {res.refused} (reason={res.refusal_reason})")
    if res.stats:
        st = res.stats
        print(
            f"Telemetry: {st.provider}/{st.model} | thinking={st.thinking_config_applied} | "
            f"llm_called={st.llm_called} | latency={st.latency_ms:.1f} ms | "
            f"tokens(in={st.prompt_tokens}, out={st.output_tokens}, thought={st.thinking_tokens}, total={st.total_tokens})"
        )
    print(
        f"Atıf Doğrulaması: doğrulanmış={len(res.citations)}, uydurma_elenen={len(res.unverified_citations)}"
    )
    print("Çıktı:")
    for line in res.formatted_answer.splitlines():
        print(f"  {line}")
    print()


def main() -> None:
    with RAGPipeline() as pipe:
        # İndeks boşsa otomatik oluştur
        if pipe.vector_store.count() == 0:
            pipe.build_index()

        # 1. Katman (Pre-LLM) Refusal testleri API anahtarı gerektirmeden de çalışır
        trap_out_tr = "İstanbul'un 2026 yılı resmi nüfusu ve ilçe sayısı kaçtır?"
        res_trap_1 = pipe.answer(trap_out_tr, reranker_provider="onnx")
        _print_result("Senaryo 1 [1. Katman Pre-LLM Refusal — ONNX Reranker Aktif]", res_trap_1)
        assert res_trap_1.refused is True and res_trap_1.answer == REFUSAL_MESSAGE
        assert res_trap_1.stats is not None and res_trap_1.stats.llm_called is False

        trap_out_none = "How do you bake crispy sourdough bread in a Dutch oven at home?"
        res_trap_none = pipe.answer(trap_out_none, reranker_provider="none")
        _print_result("Senaryo 2 [1. Katman Pre-LLM Refusal — RERANKER_PROVIDER=none]", res_trap_none)
        assert res_trap_none.refused is True and res_trap_none.answer == REFUSAL_MESSAGE
        assert res_trap_none.stats is not None and res_trap_none.stats.llm_called is False

        if not has_valid_gemini_key():
            print(
                "[UYARI] Diskteki .env dosyasında GEMINI_API_KEY hâlâ 'your_api_key_here' olarak görünüyor!\n"
                "Lütfen açık editör sekmesinde .env dosyasını kaydettiğinizden (Ctrl+S) emin olup\n"
                "bu betiği tekrar çalıştırın: .\\venv\\Scripts\\python.exe scripts\\demo_step4.py"
            )
            return

        # Gerçek Gemini API Çağrıları (Senaryo 3, 4 ve 5)
        q_en = "Why does Scaled Dot-Product Attention scale the dot products by 1/sqrt(d_k)?"
        res_en = pipe.answer(q_en, reranker_provider="onnx", thinking_mode="off")
        _print_result("Senaryo 3 [İngilizce Teknik Soru + ThinkingLevel.MINIMAL + Atıf Kontrolü]", res_en)
        assert res_en.refused is False, "Geçerli İngilizce teknik soru yanlışlıkla reddedildi!"
        assert len(res_en.citations) >= 1, "Metin içi doğrulanmış [dosya, s.X] atıfı üretilmedi!"
        assert len(res_en.unverified_citations) == 0, f"Uydurma atıf tespit edildi: {res_en.unverified_citations}"

        q_tr = "Özyineleme ve evrişim kullanmadan dizideki kelimelerin sırası modele nasıl öğretilir?"
        res_tr = pipe.answer(q_tr, reranker_provider="onnx", thinking_mode="off")
        _print_result("Senaryo 4 [Saf Türkçe Çapraz-Dil Sorusu (p=0.3094 >= 0.15) -> Türkçe Kaynaklı Cevap]", res_tr)
        assert res_tr.refused is False, "Geçerli TR->EN çapraz-dil sorusu yanlışlıkla reddedildi!"
        assert len(res_tr.citations) >= 1, "Türkçe cevapta doğrulanmış [dosya, s.X] atıfı eksik!"
        assert len(res_tr.unverified_citations) == 0

        q_adjacent_trap = (
            "Vaswani ve arkadaşları Transformer modelini eğitmek için kaç ABD doları bulut bütçesi harcamıştır?"
        )
        res_adj = pipe.answer(q_adjacent_trap, reranker_provider="onnx", thinking_mode="off")
        _print_result("Senaryo 5 [2. Katman Prompt-Tabanlı Refusal — Alan-İçi Cevapsız Tuzak Soru]", res_adj)
        assert res_adj.refused is True and res_adj.answer == REFUSAL_MESSAGE, (
            f"Alan-içi cevapsız tuzak soruda model uydurdu veya reddetmedi: {res_adj.answer}"
        )

        print("-> TÜM ADIM 4 DOĞRULAMALARI (ThinkingLevel.MINIMAL, [dosya, s.X] tutarlılığı ve 2 katmanlı Refusal) BAŞARILI!")


if __name__ == "__main__":
    main()
