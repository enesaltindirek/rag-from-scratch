# Üretim Değerlendirmesi (core)

Model: gemini-3.5-flash-lite, thinking=off, tamamlanan görev: 28/28.

## Yöntem notları

- Üretici ve judge aynı modeldir (`gemini-3.5-flash-lite`); self-judge puanları iyimser olabilir.
- `answer_relevancy`, `strictness=1` ile hesaplandı (Ragas varsayılanı 3); düşük değerde tek soruluk sapmalar artar.
- Ragas ortalamaları 7-8 soruya dayanır; küçük farklar anlamlı değildir.
- Önceki denemelerde `gemini-3.5-flash` kullanıldı: 22 istek, 3 tanesi kota hatası (429). Bu rapordaki puanların tamamı `gemini-3.5-flash-lite` modeline aittir.

## Ragas

| Metrik | Ortalama | Soru |
|---|---|---|
| faithfulness | 1.000 | 7 |
| answer_relevancy | 0.727 | 7 |
| context_precision | 0.562 | 8 |
| context_recall | 0.812 | 8 |

## Deney 3: Hata kaynağı

| Sonuç | Soru |
|---|---|
| no_error_detected | 7 |
| partial_retrieval | 0 |
| retrieval_miss | 1 |
| false_refusal | 0 |
| faithfulness_error | 0 |
| unscored | 0 |

| Soru | Tür | Sonuç | Sayfa recall | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|---|---|---|
| Q01 | A_en_technical | no_error_detected | 1.000 | 1.000 | 0.800 | 1.000 | 1.000 |
| Q06 | A_en_technical | no_error_detected | 1.000 | 1.000 | 0.738 | 0.333 | 1.000 |
| Q10 | B_en_conceptual | no_error_detected | 1.000 | 1.000 | 0.677 | 0.833 | 1.000 |
| Q14 | B_en_conceptual | no_error_detected | 1.000 | 1.000 | 0.989 | 0.833 | 1.000 |
| Q17 | C_tr_crosslingual | no_error_detected | 1.000 | 1.000 | 0.461 | 1.000 | 0.000 |
| Q21 | C_tr_crosslingual | no_error_detected | 1.000 | 1.000 | 0.713 | 0.500 | 1.000 |
| Q25 | D_two_part_synthesis | no_error_detected | 1.000 | 1.000 | 0.710 | 0.000 | 1.000 |
| Q28 | D_two_part_synthesis | retrieval_miss | 0.500 | - | - | 0.000 | 0.500 |

faithfulness_error eşiği: < 0.8. Cevabın doğruluğu ayrıca ölçülmez; `no_error_detected` doğru cevap garantisi değildir.

## Deney 3: Tuzak sorular

| Reranker | Bölüm | 1. katman reddi | 2. katman reddi | Cevap üretti |
|---|---|---|---|---|
| onnx | calibration | 3 | 1 | 0 |
| onnx | held_out | 2 | 4 | 0 |
| none | calibration | 2 | 2 | 0 |
| none | held_out | 1 | 5 | 0 |

| Soru | Bölüm | Tür | ONNX p | ONNX sonucu | Dense | BM25 | Kapalı mod sonucu | Metin |
|---|---|---|---|---|---|---|---|---|
| Q31 | calibration | E1_out_of_corpus | 0.038 | layer1 | 0.345 | 5.362 | layer1 | How do you bake crispy sourdough bread in a Dutch oven at ho |
| Q32 | calibration | E1_out_of_corpus | 0.121 | layer1 | 0.348 | - | layer1 | İstanbul'un 2026 yılı resmi nüfusu ve ilçe sayısı kaçtır? |
| Q33 | calibration | E1_out_of_corpus | 0.101 | layer1 | 0.479 | - | layer2 | PostgreSQL autovacuum_naptime ve shared_buffers ayarları nas |
| Q34 | held_out | E1_out_of_corpus | 0.065 | layer1 | 0.468 | 7.595 | layer2 | How does the Kubernetes HorizontalPodAutoscaler calculate de |
| Q35 | held_out | E1_out_of_corpus | 0.070 | layer1 | 0.301 | - | layer1 | Osmanlı İmparatorluğu'nda Tanzimat Fermanı hangi yılda ve ha |
| Q36 | calibration | E2_domain_adjacent | 0.293 | layer2 | 0.490 | 3.700 | layer2 | Vaswani ve arkadaşları Transformer modelini eğitmek için kaç |
| Q37 | held_out | E2_domain_adjacent | 0.504 | layer2 | 0.621 | 27.844 | layer2 | According to the Attention Is All You Need paper, what exact |
| Q38 | held_out | E2_domain_adjacent | 0.366 | layer2 | 0.536 | 6.691 | layer2 | RAG makalesinde Türkçe Vikipedi indeksinde kaç milyon makale |
| Q39 | held_out | E2_domain_adjacent | 0.354 | layer2 | 0.524 | 13.938 | layer2 | In Lewis et al., what learning rate and batch size were used |
| Q40 | held_out | E2_domain_adjacent | 0.239 | layer2 | 0.497 | 3.674 | layer2 | Transformer makalesinde modelin iPhone mobil işlemcileri üze |
