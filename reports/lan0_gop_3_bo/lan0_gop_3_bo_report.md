# Kết quả Baseline PhoBERT Gốc (`lan0_gop_3_bo`) trên Tập Dữ liệu Gộp 3 Bộ (`data/gop_3_bo/`)

- **Mô hình nền tảng:** `vinai/phobert-base-v2` (chưa fine-tune, classification head khởi tạo ngẫu nhiên với `seed=42`)
- **Checkpoint độc lập:** `artifacts\cross_encoder\lan0_gop_3_bo\best` (Fingerprint: `c54c32c3c87f8cb906c20dfab093e170f75f72d233aaf430c7a0171f520a3e34`)
- **Cấu hình suy luận:** `stage=0`, `max_length=256`, `truncation=longest_first`, `symmetry_mode=bidirectional_avg`, `T=1.0000`, `threshold=0.5000`
- **Thiết bị / Thời gian đánh giá:** `cuda` (`fp16=False`) / `59.84s`

## 1. Tổng hợp trên `dev` và 5 mặt cắt `test`

| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | 1986 | 49.70% | 45.51% | 48.36% | 46.89% | 0.5006 | 0.4636 | 0.0405 | 441 / 528 / 546 / 471 |
| `test` | 2328 | 50.30% | 47.04% | 47.25% | 47.14% | 0.5023 | 0.4857 | 0.0308 | 516 / 581 / 655 / 576 |
| `test_viepaws` | 1096 | 49.73% | 49.52% | 47.44% | 48.46% | 0.4884 | 0.5052 | 0.0178 | 259 / 264 / 286 / 287 |
| `test_viqp` | 1000 | 49.80% | 49.78% | 46.20% | 47.93% | 0.5199 | 0.5318 | 0.0146 | 231 / 233 / 267 / 269 |
| `test_vianli` | 160 | 55.62% | 4.48% | 30.00% | 7.79% | 0.4420 | 0.1585 | 0.4370 | 3 / 64 / 86 / 7 |
| `test_double_neg` | 72 | 54.17% | 53.49% | 63.89% | 58.23% | 0.5023 | 0.5129 | 0.0293 | 23 / 20 / 16 / 13 |

## 2. Phân rã theo `type` trên `test` tổng hợp

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score | Median score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ai__double_neg_neg` | `0` | 16/36 | 44.44% | 0.5047 | 0.5029 |
| `ai__double_neg_pos` | `1` | 23/36 | 63.89% | 0.5036 | 0.5051 |
| `np__action_permutation` | `0` | 94/179 | 52.51% | 0.4992 | 0.4989 |
| `np__context_permutation` | `0` | 99/179 | 55.31% | 0.4998 | 0.4988 |
| `np__role_permutation` | `0` | 93/192 | 48.44% | 0.4987 | 0.5004 |
| `p` | `1` | 259/546 | 47.44% | 0.5012 | 0.4981 |
| `vianli__contra_neg` | `0` | 49/82 | 59.76% | 0.4984 | 0.4965 |
| `vianli__contra_other` | `0` | 37/68 | 54.41% | 0.5008 | 0.4993 |
| `vianli__equiv` | `1` | 3/10 | 30.00% | 0.4991 | 0.4909 |
| `viqp__hard_neg` | `0` | 267/500 | 53.40% | 0.4986 | 0.4987 |
| `viqp__pos` | `1` | 187/427 | 43.79% | 0.4990 | 0.4975 |
| `viqp__pos_neg` | `1` | 44/73 | 60.27% | 0.5052 | 0.5060 |

## 3. Phân rã theo `source` và `seen` / `unseen` trên `test`

| Phân nhóm | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nguồn: `AI_DoubleNeg` | 72 | 54.17% | 53.49% | 63.89% | 58.23% | 0.5023 | 0.5129 |
| Nguồn: `ViANLI` | 160 | 55.62% | 4.48% | 30.00% | 7.79% | 0.4420 | 0.1585 |
| Nguồn: `ViQP` | 1000 | 49.80% | 49.78% | 46.20% | 47.93% | 0.5199 | 0.5318 |
| Nguồn: `ViePAWS` | 1096 | 49.73% | 49.52% | 47.44% | 48.46% | 0.4884 | 0.5052 |
| Tập `seen` | 509 | 48.33% | - | - | 49.52% | 0.4785 | - |
| Tập `unseen` | 1819 | 50.85% | - | - | 46.40% | 0.5089 | - |

## 4. Phân rã `type_breakdown` trên `test_viepaws`

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score |
| :--- | :---: | :---: | :---: | :---: |
| `np__action_permutation` | `0` | 94/179 | 52.51% | 0.4992 |
| `np__context_permutation` | `0` | 99/179 | 55.31% | 0.4998 |
| `np__role_permutation` | `0` | 93/192 | 48.44% | 0.4987 |
| `p` | `1` | 259/546 | 47.44% | 0.5012 |

## 5. Phân rã `type_breakdown` trên `test_viqp`

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score |
| :--- | :---: | :---: | :---: | :---: |
| `viqp__hard_neg` | `0` | 267/500 | 53.40% | 0.4986 |
| `viqp__pos` | `1` | 187/427 | 43.79% | 0.4990 |
| `viqp__pos_neg` | `1` | 44/73 | 60.27% | 0.5052 |

## 6. Phân rã `type_breakdown` trên `test_vianli`

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score |
| :--- | :---: | :---: | :---: | :---: |
| `vianli__contra_neg` | `0` | 49/82 | 59.76% | 0.4984 |
| `vianli__contra_other` | `0` | 37/68 | 54.41% | 0.5008 |
| `vianli__equiv` | `1` | 3/10 | 30.00% | 0.4991 |

## 7. Phân rã `type_breakdown` trên `test_double_neg`

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score |
| :--- | :---: | :---: | :---: | :---: |
| `ai__double_neg_neg` | `0` | 16/36 | 44.44% | 0.5047 |
| `ai__double_neg_pos` | `1` | 23/36 | 63.89% | 0.5036 |
