# Arama Değerlendirmesi (yerel, 0 LLM çağrısı)

Veri seti v1.2.0, 32 cevaplanabilir soru. Metrikler sayfa düzeyindedir; bir soru 3.1 puana denk gelir.

## Deney 1: Parça boyutu

| Parça boyutu | Parça sayısı | Yöntem | Hit@5 | MRR@5 | Recall@5 | Ort. bağlam (karakter) |
|---|---|---|---|---|---|---|
| 256 | 673 | dense | 30/32 | 0.768 | 0.891 | 1024 |
| 256 | 673 | bm25 | 24/32 | 0.626 | 0.672 | 773 |
| 256 | 673 | hybrid | 30/32 | 0.760 | 0.891 | 1007 |
| 256 | 673 | hybrid+onnx | 32/32 | 0.927 | 0.953 | 1048 |
| 512 | 323 | dense | 30/32 | 0.815 | 0.891 | 2084 |
| 512 | 323 | bm25 | 24/32 | 0.661 | 0.703 | 1563 |
| 512 | 323 | hybrid | 31/32 | 0.823 | 0.953 | 2069 |
| 512 | 323 | hybrid+onnx | 32/32 | 0.901 | 0.969 | 2080 |
| 1024 | 164 | dense | 31/32 | 0.806 | 0.938 | 4168 |
| 1024 | 164 | bm25 | 25/32 | 0.729 | 0.734 | 3108 |
| 1024 | 164 | hybrid | 31/32 | 0.814 | 0.938 | 4083 |
| 1024 | 164 | hybrid+onnx | 32/32 | 0.881 | 0.969 | 4034 |

Sabit K'da büyük parçalar modele daha fazla metin verir; satırlar eşit bağlam bütçesiyle karşılaştırılmış değildir.

## Deney 2: Arama yöntemi

| Yöntem | Hit@5 | MRR@5 | Recall@5 | Ort. bağlam (karakter) |
|---|---|---|---|---|
| dense | 30/32 | 0.815 | 0.891 | 2084 |
| bm25 | 24/32 | 0.661 | 0.703 | 1563 |
| hybrid | 31/32 | 0.823 | 0.953 | 2069 |
| hybrid+onnx | 32/32 | 0.901 | 0.969 | 2080 |

### Soru türüne göre Recall / MRR

| Yöntem | A_en_technical | B_en_conceptual | C_tr_crosslingual | D_two_part_synthesis |
|---|---|---|---|---|
| dense | 0.80 / 0.80 | 0.88 / 0.88 | 1.00 / 0.70 | 0.92 / 0.92 |
| bm25 | 0.90 / 0.83 | 0.94 / 0.94 | 0.12 / 0.06 | 0.83 / 0.81 |
| hybrid | 0.90 / 0.82 | 1.00 / 0.88 | 1.00 / 0.70 | 0.92 / 0.92 |
| hybrid+onnx | 1.00 / 0.95 | 0.94 / 1.00 | 1.00 / 0.73 | 0.92 / 0.92 |
