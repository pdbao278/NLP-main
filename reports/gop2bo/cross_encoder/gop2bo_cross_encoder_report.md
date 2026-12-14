# Báo cáo Huấn luyện & Hiệu chuẩn PhoBERT Cross-Encoder trên Tập Gộp 2 Bộ (`data/gop2bo/` — 65:35)

> **Mô hình nền tảng:** `vinai/phobert-base-v2` (`max_length = 256`, `truncation = longest_first`, `symmetry_mode = bidirectional_avg`, tách từ `pyvi`)
> **Checkpoint độc lập:** `artifacts/gop2bo/cross_encoder/best` (`fingerprint`: `162d98f0e765668925f8b5c2579fd92b04482cebe41983efab17c82910f5b53f`)
> **Cấu hình:** `configs/gop2bo/cross_encoder.yaml` · **Script:** `src/train_cross_encoder_gop2bo.py`
> **Best checkpoint:** `ep4_step3414` (`dev ROC-AUC = 0.9893`) · **Thời gian huấn luyện:** `2541.67s`
> **Hiệu chuẩn trên `dev`:** `T = 1.1559`, `threshold = 0.4029` (miền `[0.35, 0.65]`, `dev F1 = 95.70%`)

---

## 1. Diễn biến Huấn luyện qua các Mốc Đánh giá trên `dev`

| Mốc đánh giá | Epoch | Train Loss | Dev ROC-AUC | Dev F1 (`τ=0.5`) | Dev Precision | Dev Recall | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ep1_step3414` | 0.5 | `0.4993` | `0.9787` | `0.9217` | `0.9165` | `0.9269` | — |
| `ep1_step6827` | 1.0 | `0.3784` | `0.9868` | `0.9419` | `0.9597` | `0.9247` | — |
| `ep2_step3414` | 1.5 | `0.1971` | `0.9874` | `0.9466` | `0.9324` | `0.9612` | — |
| `ep2_step6827` | 2.0 | `0.1892` | `0.9877` | `0.9508` | `0.9428` | `0.9589` | — |
| `ep3_step3414` | 2.5 | `0.1495` | `0.9890` | `0.9522` | `0.9500` | `0.9543` | — |
| `ep3_step6827` | 3.0 | `0.1455` | `0.9881` | `0.9524` | `0.9573` | `0.9475` | — |
| `ep4_step3414` | 3.5 | `0.1285` | `0.9893` | `0.9538` | `0.9522` | `0.9555` | **Best Checkpoint (`ROC-AUC`)** |
| `ep4_step6827` | 4.0 | `0.1283` | `0.9884` | `0.9537` | `0.9553` | `0.9521` | — |

---

## 2. Kết quả Đánh giá trên `dev` và 3 Mặt cắt `test` (`T = 1.1559`, `thr = 0.4029`)

| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE (sau TS) | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | 1,776 | 95.72% | 94.94% | 96.46% | 95.70% | 0.9893 | 0.9877 | 0.0105 | 845 / 45 / 855 / 31 |
| `test` | 2,096 | 96.09% | 95.22% | 97.04% | 96.12% | 0.9889 | 0.9814 | 0.0085 | 1015 / 51 / 999 / 31 |
| `test_viepaws` | 1,096 | 94.53% | 93.55% | 95.60% | 94.57% | 0.9816 | 0.9697 | 0.0155 | 522 / 36 / 514 / 24 |
| `test_viqp` | 1,000 | 97.80% | 97.05% | 98.60% | 97.82% | 0.9930 | 0.9830 | 0.0196 | 493 / 15 / 485 / 7 |

### Đối chiếu ngưỡng tối ưu từ `dev` vs ngưỡng chuẩn `0.5000` trên `test` tổng

| Ngưỡng | Accuracy | Precision | Recall | F1 | TP / FP / TN / FN | Tổng lỗi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`thr = 0.4029`** *(chọn từ `dev`)* | **96.09%** | 95.22% | 97.04% | **96.12%** | 1015 / 51 / 999 / 31 | 82 |
| `thr = 0.5000` *(mốc chuẩn)* | 95.90% | 95.45% | 96.37% | 95.91% | 1008 / 48 / 1002 / 38 | 86 |

---

## 3. Phân rã theo từng nhóm `type` trên `test` tổng (`2,096` mẫu)

| Nhóm (`type`) | Nhãn thật | Tổng | Đúng | Sai | Accuracy | Mean score | Median score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `np__action_permutation` | `0` | 179 | 170 | 9 | 94.97% | `0.0720` | `0.0319` |
| `np__context_permutation` | `0` | 179 | 172 | 7 | 96.09% | `0.0610` | `0.0316` |
| `np__role_permutation` | `0` | 192 | 172 | 20 | 89.58% | `0.1291` | `0.0323` |
| `p` | `1` | 546 | 522 | 24 | 95.60% | `0.9175` | `0.9660` |
| `viqp__hard_neg` | `0` | 500 | 485 | 15 | 97.00% | `0.0587` | `0.0319` |
| `viqp__pos` | `1` | 427 | 423 | 4 | 99.06% | `0.9567` | `0.9684` |
| `viqp__pos_neg` | `1` | 73 | 70 | 3 | 95.89% | `0.9296` | `0.9684` |

## 4. Kiểm tra Tổng quát hóa (`seen` vs `unseen` trên `test`)

| Phân nhóm | Số mẫu | Accuracy | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| `unseen` | 1597 | 96.56% | 96.53% | 0.9902 |
| `seen` | 499 | 94.59% | 94.90% | 0.9821 |
