# Kết quả Chạy thử Baseline `lan0_v2` trên Bộ Test Mới (`data/gop_3_bo/`)

- **Mô hình (`lan0_v2`):** `bkai-foundation-models/vietnamese-bi-encoder` (Bi-Encoder chưa fine-tune, cosine chuẩn hóa `[0, 1]`)
- **Ngưỡng:** `0.5000` | **Thiết bị:** `cuda` | **Thời gian:** `71.33s`

## 1. Tổng hợp trên 5 mặt cắt Test

| Mặt cắt Test | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test` | `2328` | `66.37%` | `58.28%` | `99.63%` | `73.54%` | `0.7659` | `0.6635` | `1088 / 779 / 457 / 4` |
| `test_viepaws` | `1096` | `49.91%` | `49.86%` | `100.00%` | `66.54%` | `0.7322` | `0.6558` | `546 / 549 / 1 / 0` |
| `test_viqp` | `1000` | `92.70%` | `87.79%` | `99.20%` | `93.15%` | `0.9905` | `0.9891` | `496 / 69 / 431 / 4` |
| `test_vianli` | `160` | `21.88%` | `7.41%` | `100.00%` | `13.79%` | `0.8567` | `0.2481` | `10 / 125 / 25 / 0` |
| `test_double_neg` | `72` | `50.00%` | `50.00%` | `100.00%` | `66.67%` | `0.4676` | `0.5984` | `36 / 36 / 0 / 0` |

## 2. Phân rã `type_breakdown` trên `test` tổng hợp

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score |
| :--- | :---: | :---: | :---: | :---: |
| `ai__double_neg_neg` | `0` | `0/36` | `0.00%` | `0.9386` |
| `ai__double_neg_pos` | `1` | `36/36` | `100.00%` | `0.9246` |
| `np__action_permutation` | `0` | `0/179` | `0.00%` | `0.9169` |
| `np__context_permutation` | `0` | `0/179` | `0.00%` | `0.9557` |
| `np__role_permutation` | `0` | `1/192` | `0.52%` | `0.8990` |
| `p` | `1` | `546/546` | `100.00%` | `0.9732` |
| `vianli__contra_neg` | `0` | `21/82` | `25.61%` | `0.6215` |
| `vianli__contra_other` | `0` | `4/68` | `5.88%` | `0.7381` |
| `vianli__equiv` | `1` | `10/10` | `100.00%` | `0.8782` |
| `viqp__hard_neg` | `0` | `431/500` | `86.20%` | `0.2896` |
| `viqp__pos` | `1` | `425/427` | `99.53%` | `0.8867` |
| `viqp__pos_neg` | `1` | `71/73` | `97.26%` | `0.8197` |

## 3. Phân rã `type_breakdown` trên `test_viepaws`

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score |
| :--- | :---: | :---: | :---: | :---: |
| `np__action_permutation` | `0` | `0/179` | `0.00%` | `0.9169` |
| `np__context_permutation` | `0` | `0/179` | `0.00%` | `0.9557` |
| `np__role_permutation` | `0` | `1/192` | `0.52%` | `0.8990` |
| `p` | `1` | `546/546` | `100.00%` | `0.9732` |

## 4. Phân rã `type_breakdown` trên `test_viqp`

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score |
| :--- | :---: | :---: | :---: | :---: |
| `viqp__hard_neg` | `0` | `431/500` | `86.20%` | `0.2896` |
| `viqp__pos` | `1` | `425/427` | `99.53%` | `0.8867` |
| `viqp__pos_neg` | `1` | `71/73` | `97.26%` | `0.8197` |

## 5. Phân rã `type_breakdown` trên `test_vianli`

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score |
| :--- | :---: | :---: | :---: | :---: |
| `vianli__contra_neg` | `0` | `21/82` | `25.61%` | `0.6215` |
| `vianli__contra_other` | `0` | `4/68` | `5.88%` | `0.7381` |
| `vianli__equiv` | `1` | `10/10` | `100.00%` | `0.8782` |

## 6. Phân rã `type_breakdown` trên `test_double_neg`

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score |
| :--- | :---: | :---: | :---: | :---: |
| `ai__double_neg_neg` | `0` | `0/36` | `0.00%` | `0.9386` |
| `ai__double_neg_pos` | `1` | `36/36` | `100.00%` | `0.9246` |
