# Báo cáo Huấn luyện & Đánh giá Bi-Encoder Fine-tuned trên Tập Gộp 2 Bộ (`data/gop2bo/` — 65:35)

> **Mô hình nền tảng:** `bkai-foundation-models/vietnamese-bi-encoder` (`max_length = 256`, tách từ `pyvi`, `lowercase = False`)
> **Checkpoint độc lập:** `artifacts\gop2bo\bi_encoder\best` (`fingerprint`: `874c2b9a08ebef095ea6032a98394e2152ce3cafa1f656de65fff794f346fc5b`)
> **Cấu hình:** `configs/gop2bo/bi_encoder.yaml` · **Script:** `src/train_bi_encoder_gop2bo.py`
> **Siêu tham số:** `seed=42`, `epochs=4`, `batch=8×4` (`eff=32`), `lr=2e-05`, `loss=cosine_contrastive_loss` (`margin=0.5`), `fp16=True`, `device=cuda`
> **Best checkpoint:** `ep3_step854` (`dev ROC-AUC = 0.9538`) · **Thời gian huấn luyện:** `1052.45s` · **Ngưỡng tối ưu F1 trên `dev`:** `0.8609` (`dev F1 = 89.63%`)

---

## 1. Tiến trình Huấn luyện qua các Mốc Đánh giá trên `dev`

| Mốc | Epoch | Train Loss | Dev ROC-AUC | Dev PR-AUC | Dev Ngưỡng tối ưu | Dev Acc | Dev F1 | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ep1_step854` | 0.5 | `0.0219` | `0.9026` | `0.8634` | `0.8605` | 84.57% | 85.28% | Best tạm |
| `ep1_step1708` | 1.0 | `0.0149` | `0.9423` | `0.9285` | `0.8490` | 87.84% | 88.22% | Best tạm |
| `ep2_step854` | 1.5 | `0.0109` | `0.9484` | `0.9361` | `0.8685` | 88.68% | 88.81% | Best tạm |
| `ep2_step1708` | 2.0 | `0.0106` | `0.9519` | `0.9423` | `0.8619` | 89.19% | 89.33% | Best tạm |
| `ep3_step854` | 2.5 | `0.0082` | `0.9538` | `0.9447` | `0.8609` | 89.47% | 89.63% | **Checkpoint tốt nhất (`ROC-AUC`)** |
| `ep3_step1708` | 3.0 | `0.0078` | `0.9524` | `0.9426` | `0.8576` | 89.47% | 89.57% | — |
| `ep4_step854` | 3.5 | `0.0068` | `0.9525` | `0.9428` | `0.8517` | 89.53% | 89.68% | — |
| `ep4_step1708` | 4.0 | `0.0066` | `0.9523` | `0.9426` | `0.8492` | 89.47% | 89.63% | — |

---

## 2. Tổng hợp Kết quả trên `dev` và 3 Mặt cắt `test` (tại ngưỡng `dev = 0.8609`)

| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP / FP / TN / FN | Tổng lỗi | Tốc độ (`ms/cặp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | 1,776 | 89.47% | 87.16% | 92.24% | 89.63% | 0.9538 | 0.9447 | 808 / 119 / 781 / 68 | 187 | 3.5062 |
| `test` | 2,096 | 89.36% | 88.07% | 91.01% | 89.52% | 0.9556 | 0.9409 | 952 / 129 / 921 / 94 | 223 | 3.2848 |
| `test_viepaws` | 1,096 | 85.13% | 80.25% | 93.04% | 86.17% | 0.9390 | 0.9269 | 508 / 125 / 425 / 38 | 163 | 4.2224 |
| `test_viqp` | 1,000 | 94.00% | 99.11% | 88.80% | 93.67% | 0.9935 | 0.9921 | 444 / 4 / 496 / 56 | 60 | 1.9790 |

### Đối chiếu thêm ở ngưỡng mặc định `0.5000`

| Tập dữ liệu | Accuracy (`@0.50`) | F1 (`@0.50`) | Accuracy (`@dev_thr`) | F1 (`@dev_thr`) |
| :--- | :---: | :---: | :---: | :---: |
| `dev` | 70.83% | 77.18% | 89.47% | 89.63% |
| `test` | 70.85% | 77.40% | 89.36% | 89.52% |
| `test_viepaws` | 62.04% | 72.41% | 85.13% | 86.17% |
| `test_viqp` | 80.50% | 83.68% | 94.00% | 93.67% |

---

## 3. Phân rã theo 7 Nhóm `type` trên `test` Tổng hợp (`2,096` mẫu)

| Nhóm (`type`) | Nhãn thật | Tổng | Đúng | Sai | Accuracy | Mean score | Median score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `np__action_permutation` | `0` | 179 | 142 | 37 | 79.33% | `0.6175` | `0.6340` |
| `np__context_permutation` | `0` | 179 | 130 | 49 | 72.63% | `0.6544` | `0.6699` |
| `np__role_permutation` | `0` | 192 | 153 | 39 | 79.69% | `0.6906` | `0.7023` |
| `p` | `1` | 546 | 508 | 38 | 93.04% | `0.9581` | `0.9785` |
| `viqp__hard_neg` | `0` | 500 | 496 | 4 | 99.20% | `0.4537` | `0.4395` |
| `viqp__pos` | `1` | 427 | 393 | 34 | 92.04% | `0.9404` | `0.9580` |
| `viqp__pos_neg` | `1` | 73 | 51 | 22 | 69.86% | `0.8881` | `0.9171` |

## 4. Phân rã theo `source` và `seen` vs `unseen` trên `test`

| Phân nhóm | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nguồn: `ViQP` | 1000 | 94.00% | 99.11% | 88.80% | 93.67% | 0.9935 | 0.9921 |
| Nguồn: `ViePAWS` | 1096 | 85.13% | 80.25% | 93.04% | 86.17% | 0.9390 | 0.9269 |
| Tập `seen` | 499 | 83.77% | 78.78% | 94.23% | 85.81% | 0.9354 | 0.9241 |
| Tập `unseen` | 1597 | 91.11% | 91.82% | 89.95% | 90.87% | 0.9667 | 0.9536 |
