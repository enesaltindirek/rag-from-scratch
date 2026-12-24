# rag-from-scratch

Sıfırdan, ölçülebilir ve modüler **Retrieval-Augmented Generation (RAG)** sistemi.

Bu proje; hazır çatıların (LangChain / LlamaIndex) arkasına gizlenen RAG mekanizmalarını önce **saf Python** ile sıfırdan inşa etmek, ardından aynı çekirdeği **4 farklı vektör deposu**, **Hybrid Search (Dense + BM25 + RRF)**, **Ragas değerlendirme deneyleri**, **LangChain / LangGraph Agentic RAG** katmanı ve **FastAPI + saf HTML/CSS/JS** arayüzü ile sunmak amacıyla geliştirildi.

> **Durum:** Çekirdek RAG, 4 vektör deposu, hybrid arama, re-ranking, değerlendirme deneyleri, LangGraph agent, FastAPI ve web arayüzü tamamlandı.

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
├── .github/workflows/       # Ruff lint + Pytest CI iş akışı
├── data/
│   ├── docs/                # Örnek arXiv makaleleri (betikle indirilir, depoda yoktur)
│   ├── uploads/             # Kullanıcı yüklemeleri (.gitignore ile hariç tutulur)
│   └── index/               # Yerel vektör/BM25 indeksleri (.gitignore ile hariç tutulur)
├── docs/                    # Ek mimari notlar ve ekran görüntüleri
├── eval/                    # 42 + 16 soruluk veri setleri ve Ragas / Hit@K değerlendirme betikleri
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

Gerekenler: Python 3.12, çalışan bir [Ollama](https://ollama.com) ve cevap üretimi için bir Gemini API anahtarı. Arama, anahtar olmadan da çalışır.

```powershell
# 1. Sanal ortam ve bağımlılıklar
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Ayarlar: .env dosyasındaki GEMINI_API_KEY değerini doldurun
Copy-Item .env.example .env

# 3. Embedding modeli
ollama pull bge-m3

# 4. Örnek makaleleri arXiv'den data/docs/ altına indirip indeksleyin
python scripts/download_sample_docs.py
python -m src.cli build
```

Makaleler depoya dahil değildir; arXiv lisansları yeniden dağıtım izni vermiyor.

`requirements-optional.txt` yalnızca pgvector, Ragas ölçümleri, LangChain örneği ve testler için gerekir. pgvector sunucusu: `docker compose --profile pgvector up -d`.

---

## Kullanım

### Web arayüzü ve API

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Arayüz `http://localhost:8000` adresinde açılır.

![Web arayüzünde LangGraph agent cevabı: atıf rozetleri, token ve süre bilgisi, agent adımları](docs/ui-chat.png)

_Görüntüdeki cevap `gemini-3.5-flash-lite` ile yapılan canlı bir denemeden kaydedildi ve arayüzde yeniden oynatıldı; arama gerçektir._

| Uç nokta | İşlev |
| :--- | :--- |
| `POST /api/chat` | Soru sorar (`agentic: true` ile LangGraph agent); cevap, atıflar, parçalar ve token kullanımı döner |
| `GET /api/documents` | İndeksteki dokümanları listeler |
| `POST /api/documents/upload` | Dosya yükler; aynı adda farklı içerik varsa 409 döner |
| `DELETE /api/documents/{doc_id}` | Dokümanı indeksten çıkarır; `data/docs/` dosyalarını silmez |
| `GET /api/eval/latest` | Son ölçüm raporları |
| `GET /api/health` | Ollama, model ve indeks durumu |

API'de kimlik doğrulama yoktur; yalnızca yerel kullanım içindir. Gemini hatalarında istek kendiliğinden tekrarlanmaz, hata kullanıcıya gösterilir.

### Docker

Ollama bilgisayarda çalışır, uygulama konteynerde. `.env` ve örnek makaleler hazırken:

```powershell
docker compose --profile api run --rm api python -m src.cli build   # ilk indeksleme
docker compose --profile api up -d                                  # http://localhost:8000
```

Re-ranker modeli ilk soruda indirilir ve bir Docker biriminde saklanır. İndeks, API çalışırken komut satırından değiştirilirse API yeniden başlatılmalıdır.

### Komut satırı

```powershell
python -m src.cli search "RAG-Token nedir?"       # yalnızca arama, LLM çağrısı yok
python -m src.cli ask "Transformer neden sqrt(d_k) ile ölçekler?"
python -m src.cli add C:\belgeler\not.pdf
python -m src.cli list
```

---

## Agentic RAG (LangGraph)

[`src/agents/graph.py`](src/agents/graph.py), aynı retriever ve generator'ı bir durum grafiğine bağlar:

```mermaid
flowchart LR
    S(["Soru"]) --> R["retrieve"]
    R -- "1. katman reddi" --> X["refuse"]
    R --> G["grade: bağlam yetiyor mu?"]
    G -- "eksik var: yeni sorgu" --> R
    G -- "yeterli" --> A["generate"]
    R -- "arama hakkı bitti" --> A
```

Eksik her alt soru ayrı aranır; soru başına en fazla 6 arama ve 3 LLM çağrısı yapılır. Bulunan parçaların belgedeki komşuları da bağlama eklenir, böylece bölünmüş tabloların satırları kaybolmaz. Bilginin yalnızca bir kısmı bulunursa normal RAG gibi agent da bulduğunu cevaplar ve eksiği yazar.

Bu özellikler eklenmeden önce canlı olarak iki soru denendi:
- **Q28:** Normal RAG bu soruyu reddetmişti (Deney 3). Agent eksik kısmı yeniden aradı ve iki sayfaya (s.3 ve s.6) atıf vererek cevapladı.
- **Q36 (tuzak):** Agent da reddetti.

İki soru genel bir iyileşme kanıtı değildir; agent 42 soruluk setin tamamında ölçülmedi. Aynı retriever'ı araç olarak kullanan kısa bir LangChain örneği de var: [`langchain_example.py`](src/agents/langchain_example.py).

---

## Kontrollü Deneyler ve Değerlendirme Tabloları

Ölçümler 42 soruluk [`eval/golden_dataset.json`](eval/golden_dataset.json) üzerinde yapıldı: kanıt sayfaları PDF'lerden doğrulanmış 32 cevaplanabilir soru ve 10 tuzak soru. Arama metrikleri sayfa düzeyindedir. Korpus iki makaleden oluşur; sonuçlar başka dokümanlara doğrudan genellenemez.

### Deney 1: Parça Boyutu (Hybrid + ONNX re-ranker, 32 soru)
| Parça boyutu | Parça sayısı | Hit@5 | MRR@5 | Recall@5 |
| :--- | :---: | :---: | :---: | :---: |
| `256` | 673 | 32/32 | 0.927 | 0.953 |
| `512` *(varsayılan)* | 323 | 32/32 | 0.901 | 0.969 |
| `1024` | 164 | 32/32 | 0.881 | 0.969 |

Bu veri setinde üç boyut arasında anlamlı bir fark yok.

### Deney 2: Arama Stratejisi (`512`, 32 soru)
| Strateji | Hit@5 | MRR@5 | Recall@5 |
| :--- | :---: | :---: | :---: |
| Dense (`bge-m3`) | 30/32 | 0.815 | 0.891 |
| BM25 | 24/32 | 0.661 | 0.703 |
| Hybrid (`Dense + BM25 + RRF`) | 31/32 | 0.823 | 0.953 |
| Hybrid + ONNX re-ranker | 32/32 | 0.901 | 0.969 |

- BM25, İngilizce makalelere sorulan 8 Türkçe sorunun yalnızca birinde doğru sayfayı buldu; bu açığı dense arama kapatıyor.
- Re-ranker ilk doğru sayfayı yukarı taşıyor (MRR@5 0.823 → 0.901). İki sayfa gerektiren 6 sentez sorusunda recall'u değiştirmiyor (0.92). Sütunlu tablo çıkarımından önce bu sorularda 0.92'den 0.75'e düşürüyordu; fark iki sorudan geliyor (Q28 ve Q30).

### Tablolar ve Çok Parçalı Sorular

Düz metin çıkarımı tabloları `BART 15.1 19.7 38.2` gibi satırlara çevirir; hangi sayının hangi sütuna ait olduğu kaybolur. 12 yeni soruyla yapılan canlı bir denemede (ara sürüm, `gemini-3.5-flash-lite`) 6 cevap tam doğru, 3'ü eksik, 3'ü yanlıştı. Yanlışların ikisinde model başka bir sütunu okumuştu. Bunun üzerine:

- [`tables.py`](src/core/tables.py) tabloyu PDF'teki kelime ve çizgi konumlarından okur ve sütun adını değerin yanına yazar: `Model: BART | Jeopardy B-1: 15.1 | Jeopardy QB-1: 19.7 | ...`
- Aramada bir tablonun tek parçası bulunursa kalan satırları da modele verilir (bulunan satıra en yakın olanlar önce; en fazla 12 ek parça veya 6.000 karakter). Tablo yine de eksik kalırsa model bu konuda uyarılır. Arama sırası ve ret kapısı değişmez.

Etkisi, gereken satır ve değerlerin modele giden metinde bulunup bulunmadığıyla ölçüldü ([`multipart_dataset.json`](eval/multipart_dataset.json), 16 soru):

| Hybrid + ONNX, top 5 | Düz metin | Sütunlu, yalnızca arama | Sütunlu + tablo tamamlama |
| :--- | :---: | :---: | :---: |
| Geliştirme (6 soru): gelen değerler | 13/15 | 12/15 | 15/15 |
| Saklı 1 (6 soru) | 16/19 | 16/19 | 16/19 |
| Saklı 2 (4 soru, son sürüm için eklendi) | ölçülmedi | 7/8 | 8/8 |
| Modele giden metin (karakter, geliştirme) | 1967 | 2044 | 2791 |

- Saklı 1'deki kayıp tek sorudan geliyor (M12: Türkçe soru, eğitim donanımı ve süresi); gereken sayfa ilk 5'e girmiyor.
- Bu ölçüm yalnızca doğru metnin modele ulaştığını gösterir. Ham sonuçlar: [`multipart.json`](eval/results/multipart.json).

Aynı sorular normal RAG ile canlı olarak da soruldu (`gemini-3.5-flash-lite`, soru başına tek çalıştırma, cevaplar doğru cevaplarla elle karşılaştırıldı):

| Canlı cevaplar | Doğru | Eksik | Yanlış |
| :--- | :---: | :---: | :---: |
| Önce (düz metin), M01-M12 | 6 | 3 | 3 |
| Sonra (sütunlu + tablo tamamlama), M01-M12 | 10 | 1 | 1 |
| Sonra, M13-M16 | 4 | 0 | 0 |

- Düzeltmeler M01-M12'nin ilk cevapları görüldükten sonra yapıldı; M13-M16 sonradan eklendi. Örnek küçük olduğu için bu sayılar genel bir başarı oranı değildir.
- **M03 (yanlış):** Model, FEVER tablosunda komşu gruptaki 93.3 değerini seçti; doğrusu 92.1. **M12 (eksik):** Gereken sayfa getirilmediği için adım süresi bulunamadı.
- Bedeli: aynı 12 soruda ortalama girdi 1.619'dan 2.169 token'a çıktı.

Bu koşuda 9 İngilizce sorunun 6'sı Türkçe cevaplandı. Cevap dili artık sorudan belirlenip modele açıkça iletiliyor. Bu değişiklikten sonra yalnızca 8 soru yeniden soruldu:
- O 6 sorunun tamamı İngilizce cevaplandı; iki tuzak soru (Q36, Q37) reddedildi.
- M05, M10, M14 ve M15 yine doğruydu. **M01 geriledi:** doğru farkın (0.64) yanında yanlış bir değer (41.6) ve fark (0.2) de yazdı, sayfa atıfları geçersiz olduğu için elendi.
- **Q28** artık reddedilmiyor ama eksik: RAG-Token kısmı doğru, RAG-Sequence tanımını içeren parça getirilmediği için o kısım "bulunamadı" diye yazıldı.

### Deney 3: Üretim Kalitesi ve Reddetme

> Bu koşu sütunlu tablo çıkarımından ve kısmi cevap kuralından önce yapıldı; yeni sürümle tekrarlanmadı.

Cevaplanabilir 32 sorunun 8'i (her kategoriden 2) ve 10 tuzak sorunun tamamı çalıştırıldı. Üretici ve judge aynı modeldir (`gemini-3.5-flash-lite`), bu yüzden Ragas puanları iyimser olabilir. `answer_relevancy`, `strictness=1` ile hesaplandı. Koşu `gemini-3.5-flash` ile başladı ve ücretsiz katmanın kota hatası (429) üzerine model değiştirildi; aşağıdaki sonuçların tamamı `flash-lite` modeline aittir.

> **Kota notu:** Ücretsiz katmandaki 429 hatasının terminal çıktısında `limit: 20, model: gemini-3.6-flash` yazıyordu; istek günlüğümüzde ise model `gemini-3.5-flash` olarak kayıtlı. (Kaynak: kendi terminal çıktımız, resmî kota belgesi değil.)

| Ragas metriği | Ortalama | Soru |
| :--- | :---: | :---: |
| Faithfulness | 1.000 | 7 |
| Answer relevancy | 0.727 | 7 |
| Context precision | 0.562 | 8 |
| Context recall | 0.812 | 8 |

| Tuzak sorular (10) | 1. katman reddi (LLM'siz) | 2. katman reddi (LLM) | Uydurma cevap |
| :--- | :---: | :---: | :---: |
| ONNX re-ranker açık | 5 | 5 | 0 |
| Re-ranker kapalı | 3 | 7 | 0 |

Ortalamaların arkasındaki tekil durumlar:
- **Q28 (yanlış ret):** Gereken iki sayfadan biri 15 adayın içindeydi, ancak re-ranker onu 6. sıraya koydu (0.708; 5. sıradaki 0.713). Model yarım cevap vermek yerine soruyu reddetti.
- **Q17 ve Q21 (eksik cevap):** Doğru sayfa geldi, fakat sinüs/kosinüs (Q17) ile BART-large ve DPR (Q21) ayrıntılarını içeren parçalar gelmedi. Sayfa düzeyindeki metrikler bu eksiği göstermez.
- **Q25 (`context_precision` = 0):** Arama doğru çalıştı. Judge her parçayı tek başına değerlendirdiği için sorunun yarısını cevaplayan iki parçayı da yetersiz saydı.

Ayrıntılı raporlar: [`retrieval.md`](eval/results/retrieval.md), [`generation_core.md`](eval/results/generation_core.md).

```powershell
.\venv\Scripts\python.exe -m eval.run_eval                              # Deney 1-2: yerel, LLM çağrısı yok
.\venv\Scripts\python.exe -m eval.run_multipart                         # Tablo soruları: yerel, LLM çağrısı yok
.\venv\Scripts\python.exe -m eval.run_ragas --scope core --dry-run      # Deney 3: yalnızca çağrı tahmini
.\venv\Scripts\python.exe -m eval.run_ragas --scope core                # Deney 3: yaklaşık 90-100 Gemini çağrısı
```

---

## Testler ve CI

```powershell
pip install -r requirements-optional.txt
python -m ruff check .
python -m pytest
```

Testler sahte LLM ve embedder kullanır; ağ, API anahtarı, Ollama veya GPU gerekmez. [`ci.yml`](.github/workflows/ci.yml) aynı iki kontrolü her push ve pull request'te çalıştırır.

---

## Bilinen Sınırlar

- Taranmış (salt görüntü içeren, OCR uygulanmamış) PDF dosyalarında metin katmanı bulunmadığından sistem çökmez ancak açık uyarı döndürerek indekslemeyi atlar.
- Sütunlu tablo çıkarımı, tablonun üstünde `Table 2:` / `Tablo 2.` biçiminde bir başlık ve çizgiler gerektirir. Diğer tablolar ve hücreleri uzun metinden oluşan makale tabloları (ör. RAG makalesi Tablo 3) düz metin kalır.
- Atıf denetimi, belirtilen sayfanın getirildiğini doğrular; değerin o sayfada doğru okunduğunu doğrulamaz.
- Parçalama kodu değişince mevcut indeks kendiliğinden yenilenmez; `python -m src.cli build --force` gerekir. Bu komut yalnızca `data/docs/` klasörünü indeksler; arayüzden yüklenen dosyalar yeniden yüklenmelidir.
- `USE_CONTEXTUAL_RETRIEVAL=true` ayarı büyük dokümanlarda her parça için LLM çağrısı gerektirdiğinden varsayılan olarak kapalıdır ve disk önbelleği ile korunur.
- Cevap dili basit bir sözcük sayımıyla belirlenir ve yalnızca Türkçe ile İngilizceyi ayırır. Deney 3 bu düzeltmeden önce yapıldı; oradaki 6 İngilizce sorudan ikisi (Q01, Q25) Türkçe cevaplanmıştı.
- Model aynı soruya farklı sürümlerde farklı cevap verebiliyor ve tabloda komşu grupları karıştırabiliyor (M01, M03). Önemli sayılar kaynak sayfadan kontrol edilmelidir.
- `/docs` (Swagger) sayfası kendi betiklerini dış bir CDN'den yükler; web arayüzü dış kaynak kullanmaz.
- Kısmi cevap kuralı yalnızca birkaç canlı soruda denendi; model, getirilen parçalarda geçen bir bilgiyi bazen "bulunamadı" diye yazabiliyor.

---

## Kaynaklar ve İlham

- Vaswani et al. (2017) — *Attention Is All You Need* ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762))
- Lewis et al. (2020) — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* ([arXiv:2005.11401](https://arxiv.org/abs/2005.11401))
- Anthropic Engineering (2024) — *Introducing Contextual Retrieval*
- Cormack, Clarke & Buettcher (2009) — *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*
- [Ragas](https://docs.ragas.io) ve [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) dokümantasyonu
- DeepLearning.AI — *Retrieval Augmented Generation (RAG)* kursu

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
