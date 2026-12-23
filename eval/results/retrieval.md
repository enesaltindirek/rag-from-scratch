# Arama Değerlendirmesi (yerel, 0 LLM çağrısı)

Veri seti v1.2.0, 32 cevaplanabilir soru. Metrikler sayfa düzeyindedir; bir soru 3.1 puana denk gelir.

## Deney 1: Parça boyutu

| Parça boyutu | Parça sayısı | Yöntem | Hit@5 | MRR@5 | Recall@5 | Ort. bağlam (karakter) |
|---|---|---|---|---|---|---|
| 256 | 640 | dense | 31/32 | 0.780 | 0.938 | 1024 |
| 256 | 640 | bm25 | 24/32 | 0.605 | 0.688 | 765 |
| 256 | 640 | hybrid | 31/32 | 0.758 | 0.938 | 998 |
| 256 | 640 | hybrid+onnx | 32/32 | 0.906 | 0.969 | 1043 |
| 512 | 313 | dense | 30/32 | 0.792 | 0.891 | 2090 |
| 512 | 313 | bm25 | 24/32 | 0.652 | 0.719 | 1529 |
| 512 | 313 | hybrid | 31/32 | 0.799 | 0.953 | 2053 |
| 512 | 313 | hybrid+onnx | 32/32 | 0.932 | 0.953 | 2052 |
| 1024 | 162 | dense | 31/32 | 0.812 | 0.938 | 4062 |
| 1024 | 162 | bm25 | 24/32 | 0.694 | 0.703 | 2986 |
| 1024 | 162 | hybrid | 32/32 | 0.810 | 0.969 | 3988 |
| 1024 | 162 | hybrid+onnx | 32/32 | 0.928 | 0.969 | 3893 |

Sabit K'da büyük parçalar modele daha fazla metin verir; satırlar eşit bağlam bütçesiyle karşılaştırılmış değildir.

## Deney 2: Arama yöntemi

| Yöntem | Hit@5 | MRR@5 | Recall@5 | Ort. bağlam (karakter) |
|---|---|---|---|---|
| dense | 30/32 | 0.792 | 0.891 | 2090 |
| bm25 | 24/32 | 0.652 | 0.719 | 1529 |
| hybrid | 31/32 | 0.799 | 0.953 | 2053 |
| hybrid+onnx | 32/32 | 0.932 | 0.953 | 2052 |

### Soru türüne göre Recall / MRR

| Yöntem | A_en_technical | B_en_conceptual | C_tr_crosslingual | D_two_part_synthesis |
|---|---|---|---|---|
| dense | 0.80 / 0.80 | 0.88 / 0.88 | 1.00 / 0.54 | 0.92 / 1.00 |
| bm25 | 1.00 / 0.85 | 1.00 / 0.94 | 0.00 / 0.00 | 0.83 / 0.81 |
| hybrid | 0.90 / 0.82 | 1.00 / 0.88 | 1.00 / 0.54 | 0.92 / 1.00 |
| hybrid+onnx | 1.00 / 0.95 | 1.00 / 1.00 | 1.00 / 0.79 | 0.75 / 1.00 |
