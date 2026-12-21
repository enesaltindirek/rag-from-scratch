# rag-from-scratch

Sıfırdan, ölçülebilir ve modüler **Retrieval-Augmented Generation (RAG)** sistemi.

Bu proje; hazır çatıların (LangChain / LlamaIndex) arkasına gizlenen RAG mekanizmalarını önce **saf Python** ile sıfırdan inşa etmek, ardından aynı çekirdeği **4 farklı vektör deposu**, **Hybrid Search (Dense + BM25 + RRF)**, **Ragas değerlendirme deneyleri**, **LangChain / LangGraph Agentic RAG** katmanı ve **FastAPI + saf HTML/CSS/JS** arayüzü ile üretim standartlarında sunmak amacıyla geliştirilmektedir.

> **Durum:** 🚧 Adım 0 tamamlandı (Repo iskeleti, ortam yapılandırması ve örnek arXiv veri seti). Adım adım geliştirme devam ediyor.

---

## Mimari Genel Bakış

```mermaid
flowchart LR
    subgraph Ingest["1. Doküman İşleme & İndeksleme"]
        DOCS["PDF / DOCX / MD / TXT"] --> ING["Ingest & Güvenlik Kontrolü"]
        ING --> CHK["Chunker (Sabit / Yapısal + Overlap)"]
        CHK -. "Opsiyonel (Gemini + Cache)" .-> CTX["Contextual Retrieval"]
        CHK --> HASH["SHA-256 Kademeli İndeksleme"]
        CTX --> HASH
        HASH --> EMB["Ollama bge-m3 Embedder"]
        EMB --> VS["BaseVectorStore (NumPy | Chroma | FAISS | pgvector)"]
        HASH --> BM25["BM25 Seyrek İndeks"]
    end

    subgraph Query["2. Arama & Üretim Hattı"]
        Q["Kullanıcı Sorusu"] -. "Opsiyonel" .-> QR["Query Rewriting (Gemini)"]
        Q --> RET["Hybrid Retriever"]
        QR --> RET
        VS --> RET
        BM25 --> RET
        RET --> RRF["Reciprocal Rank Fusion (RRF)"]
        RRF -. "Opsiyonel (top_k=15 -> 5)" .-> RR["Re-ranker"]
        RRF --> GEN["Generator (Gemini 3.5 Flash)"]
        RR --> GEN
        GEN --> ANS["Kaynaklı Cevap [dosya, s.X] veya Refusal"]
    end

    subgraph Surface["3. Sunum, Agent & Ölçüm"]
        RET <--> AG["LangChain & LangGraph Agentic RAG"]
        ANS --> UI["FastAPI + Özel Koyu Tema Web UI"]
        ANS --> EVAL["Hit@K, MRR & Ragas Deneyleri"]
    end
```

---

## Temel Tasarım Kararları

| Katman | Seçim | Gerekçe |
| :--- | :--- | :--- |
| **Çekirdek RAG (`src/core/`)** | Saf Python (Framework'süz) | Chunking, cosine similarity, BM25, RRF ve prompt sınırlarını soyutlama katmanı olmadan şeffafça görmek ve ölçmek. |
| **Embedding** | Lokal Ollama — `bge-m3` | Çok dilli (TR/EN), yüksek bağlam kapasiteli ve API maliyeti olmadan RTX 4050 (6 GB VRAM) üzerinde hızlı çalışan güçlü yoğun temsil. |
| **LLM & Judge** | Google Gemini API (`gemini-3.5-flash`) | Düşük gecikme, singleton `genai.Client`, `.env` üzerinden yönetilen `GEMINI_THINKING=off\|low\|default` bütçesi ve yüksek doğruluklu atıf üretimi. |
| **Vektör Depoları (`src/stores/`)** | `numpy`, `chroma`, `faiss`, `pgvector` | Ortak `BaseVectorStore` soyutlaması sayesinde eğitim amaçlı saf matris çarpımından Docker tabanlı PostgreSQL'e tek ortam değişkeniyle geçiş. |
| **Agent Katmanı (`src/agents/`)** | LangChain & LangGraph | Çekirdek tamamlandıktan sonra aynı retriever'ı araç (tool) ve döngülü durum grafiği (yeniden yazma / doğrulama) içinde sarmalamak. |
| **Arayüz (`src/api.py` + `src/ui/`)** | FastAPI + Saf HTML/CSS/JS | Ek Node/bundler karmaşası olmadan tek `uvicorn` komutuyla hem REST API hem etkileşimli kaynak/skor inceleyici web arayüzü sunmak. |

---

## Klasör Yapısı

```text
rag-from-scratch/
├── .github/workflows/       # Ruff lint + Pytest CI iş akışları (Adım 7)
├── data/
│   ├── docs/                # Telifsiz örnek teknik PDF'ler (arXiv makaleleri)
│   ├── uploads/             # Kullanıcı yüklemeleri (.gitignore ile hariç tutulur)
│   └── index/               # Yerel vektör/BM25 indeksleri (.gitignore ile hariç tutulur)
├── docs/                    # Ek mimari notlar ve ekran görüntüleri
├── eval/                    # 40 soruluk golden dataset ve Ragas / Hit@K değerlendirme betikleri
├── scripts/                 # Yardımcı kurulum ve veri indirme araçları
├── src/
│   ├── core/                # Saf Python: ingest, chunker, contextual, embedder, retriever, reranker, generator
│   ├── stores/              # BaseVectorStore + NumPy, ChromaDB, FAISS, pgvector adaptörleri
│   ├── agents/              # LangChain RAG Agent ve LangGraph Agentic RAG
│   ├── ui/                  # Koyu temalı saf HTML/CSS/JS web arayüzü
│   ├── pipeline.py          # Üst seviye RAG orkestrasyon arayüzü
│   ├── cli.py               # Komut satırı arayüzü
│   └── api.py               # FastAPI REST uç noktaları + statik UI sunucusu
├── tests/                   # Ağ/GPU gerektirmeyen birim testleri
├── .env.example             # Ortam değişkenleri şablonu
├── Dockerfile               # FastAPI konteyner imajı
├── docker-compose.yml       # Opsiyonel pgvector ve API servis profilleri
├── pyproject.toml           # Paket, pytest ve ruff yapılandırması
├── requirements.txt         # Çekirdek bağımlılıklar
└── requirements-optional.txt# Opsiyonel pgvector, agent, ragas ve dev bağımlılıkları
```

---

## Hızlı Kurulum (Windows PowerShell)

```powershell
# 1. Proje dizinine geçin ve sanal ortamı etkinleştirin
cd rag-from-scratch
.\venv\Scripts\Activate.ps1

# 2. Ortam değişkenleri şablonunu kopyalayın
Copy-Item .env.example .env

# 3. Ollama servisinin çalıştığından ve bge-m3 modelinin indirildiğinden emin olun
ollama pull bge-m3

# 4. Çekirdek bağımlılıkları kurun (Adım 1'de etkinleştirilecektir)
pip install -r requirements.txt
```

> **Opsiyonel `pgvector` servisi (Adım 2+):**
> ```powershell
> docker compose --profile pgvector up -d
> ```

---

## Ekran Görüntüsü & Demo *(Adım 6'da eklenecek)*

> _FastAPI + Koyu Tema Web Arayüzü (canlı skor inceleyici, sürükle-bırak doküman yönetimi ve değerlendirme sekmesi) Adım 6 tamamlandığında bu bölümde yer alacaktır._

---

## Kontrollü Deneyler ve Değerlendirme Tabloları *(Adım 5'te doldurulacak)*

40 soruluk `eval/golden_dataset.json` (doküman içi teknik sorular + doküman dışı tuzak sorular) üzerinde ölçülecek metrikler:

### Deney 1: Chunk Boyutu Etkisi (`overlap` sabit oranlı)
| Chunk Size | Hit@5 | MRR | Context Precision | Context Recall | Faithfulness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `256` | — | — | — | — | — |
| `512` *(varsayılan)* | — | — | — | — | — |
| `1024` | — | — | — | — | — |

### Deney 2: Arama Stratejisi Karşılaştırması
| Strateji | Hit@5 | MRR | Answer Relevancy | Faithfulness | Ort. Gecikme (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense Only (`bge-m3`) | — | — | — | — | — |
| BM25 Only | — | — | — | — | — |
| Hybrid (`Dense + BM25 + RRF`) | — | — | — | — | — |
| Hybrid + Re-ranking | — | — | — | — | — |

### Deney 3: Tuzak Sorularda Reddetme (Refusal) Doğruluğu
| Senaryo | Beklenen Davranış | Başarı Oranı |
| :--- | :--- | :---: |
| Doküman dışı tuzak sorular (~5 soru) | `"Verilen dokümanlarda bu bilgi bulunmuyor"` | — |

---

## Örnek Kaynaklı Çıktı *(Hedef Format — Adım 4)*

```text
Soru: Transformer mimarisinde Scaled Dot-Product Attention neden 1/sqrt(d_k) ile ölçeklenir?

Cevap:
Büyük d_k değerlerinde nokta çarpım (dot product) büyüklük olarak çok genişler ve softmax
fonksiyonunu gradyanların son derece küçüldüğü bölgelere iter; bu etkiyi dengelemek için
çarpım sonucu 1/sqrt(d_k) ile ölçeklenir [attention_is_all_you_need_1706.03762.pdf, s.4].

Kaynaklar:
- attention_is_all_you_need_1706.03762.pdf (Sayfa 4, RRF Skoru: 0.0328)
```

---

## Bilinen Sınırlar

- Taranmış (salt görüntü içeren, OCR uygulanmamış) PDF dosyalarında metin katmanı bulunmadığından sistem çökmez ancak açık uyarı döndürerek indekslemeyi atlar.
- Çok karmaşık çok-sütunlu PDF tablolarında düz metin çıkarımı satır sırasını bozabilir.
- `USE_CONTEXTUAL_RETRIEVAL=true` ayarı büyük dokümanlarda her parça için LLM çağrısı gerektirdiğinden varsayılan olarak kapalıdır ve disk önbelleği ile korunur.

---

## Kaynaklar ve İlham

- Vaswani et al. (2017) — *Attention Is All You Need* ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762))
- Lewis et al. (2020) — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* ([arXiv:2005.11401](https://arxiv.org/abs/2005.11401))
- Anthropic Engineering (2024) — *Introducing Contextual Retrieval*
- Cormack, Clarke & Buettcher (2009) — *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*
- Ragas Documentation & LangGraph Agentic RAG Patterns

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
