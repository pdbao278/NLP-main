# Báo cáo Huấn luyện & Đánh giá Bi-Encoder Fine-tuned trên Tập Gộp 3 Bộ (`data/gop_3_bo/`)

> **Mô hình nền tảng:** `bkai-foundation-models/vietnamese-bi-encoder` (`max_length = 256`, tách từ `pyvi`, `lowercase = False`)
> **Checkpoint độc lập:** `artifacts\bi_encoder\gop_3_bo\best` (`fingerprint`: `874c2b9a08ebef095ea6032a98394e2152ce3cafa1f656de65fff794f346fc5b`)
> **Cấu hình:** `configs/bi_encoder_gop_3_bo_config.yaml` · **Script:** `src/train_bi_encoder_gop_3_bo.py`
> **Siêu tham số:** `seed=42`, `epochs=4`, `batch=8×4` (`eff=32`), `lr=2e-05`, `loss=cosine_contrastive_loss` (`margin=0.5`), `fp16=True`, `device=cuda`
> **Best checkpoint:** `ep3_step1894` (`dev ROC-AUC = 0.9577`) · **Thời gian huấn luyện:** `1123.19s` · **Ngưỡng tối ưu F1 trên `dev`:** `0.8562` (`dev F1 = 88.96%`)

---

## 1. Tiến trình Huấn luyện qua các Mốc Đánh giá trên `dev`

| Mốc | Epoch | Train Loss | Dev ROC-AUC | Dev PR-AUC | Dev Ngưỡng tối ưu | Dev Acc | Dev F1 | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ep1_step947` | 0.5 | `0.0214` | `0.9016` | `0.8535` | `0.8611` | 83.38% | 83.40% | Best tạm |
| `ep1_step1894` | 1.0 | `0.0154` | `0.9446` | `0.9262` | `0.8506` | 88.07% | 87.48% | Best tạm |
| `ep2_step947` | 1.5 | `0.0111` | `0.9491` | `0.9336` | `0.8643` | 89.12% | 88.41% | Best tạm |
| `ep2_step1894` | 2.0 | `0.0111` | `0.9558` | `0.9439` | `0.8595` | 89.12% | 88.44% | Best tạm |
| `ep3_step947` | 2.5 | `0.0083` | `0.9562` | `0.9431` | `0.8563` | 89.02% | 88.30% | Best tạm |
| `ep3_step1894` | 3.0 | `0.0082` | `0.9577` | `0.9458` | `0.8562` | 89.58% | 88.96% | **Checkpoint tốt nhất (`ROC-AUC`)** |
| `ep4_step947` | 3.5 | `0.0071` | `0.9562` | `0.9432` | `0.8773` | 89.53% | 88.62% | — |
| `ep4_step1894` | 4.0 | `0.0068` | `0.9565` | `0.9437` | `0.8650` | 89.43% | 88.64% | — |

---

## 2. Tổng hợp Kết quả trên `dev` và 5 Mặt cắt `test` (tại ngưỡng `dev = 0.8562`)

| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP / FP / TN / FN | Tổng lỗi | Tốc độ (`ms/cặp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | 1,986 | 89.58% | 86.60% | 91.45% | 88.96% | 0.9577 | 0.9458 | 834 / 129 / 945 / 78 | 207 | 3.5104 |
| `test` | 2,328 | 89.91% | 87.82% | 91.12% | 89.44% | 0.9587 | 0.9424 | 995 / 138 / 1098 / 97 | 235 | 3.3056 |
| `test_viepaws` | 1,096 | 85.31% | 80.31% | 93.41% | 86.37% | 0.9407 | 0.9327 | 510 / 125 / 425 / 36 | 161 | 4.2424 |
| `test_viqp` | 1,000 | 94.20% | 98.89% | 89.40% | 93.91% | 0.9941 | 0.9929 | 447 / 5 / 495 / 53 | 58 | 1.9940 |
| `test_vianli` | 160 | 91.25% | 33.33% | 40.00% | 36.36% | 0.7147 | 0.1964 | 4 / 8 / 142 / 6 | 14 | 3.8174 |
| `test_double_neg` | 72 | 97.22% | 100.00% | 94.44% | 97.14% | 0.9985 | 0.9985 | 34 / 0 / 36 / 2 | 2 | 3.3300 |

### Đối chiếu thêm ở ngưỡng mặc định `0.5000`

| Tập dữ liệu | Accuracy (`@0.50`) | F1 (`@0.50`) | Accuracy (`@dev_thr`) | F1 (`@dev_thr`) |
| :--- | :---: | :---: | :---: | :---: |
| `dev` | 68.48% | 74.41% | 89.58% | 88.96% |
| `test` | 70.66% | 76.13% | 89.91% | 89.44% |
| `test_viepaws` | 63.41% | 73.14% | 85.31% | 86.37% |
| `test_viqp` | 80.70% | 83.82% | 94.20% | 93.91% |
| `test_vianli` | 51.25% | 15.22% | 91.25% | 36.36% |
| `test_double_neg` | 84.72% | 86.75% | 97.22% | 97.14% |

---

## 3. Phân rã theo 12 Nhóm `type` trên `test` Tổng hợp (`2.328` mẫu)

| Nhóm (`type`) | Nhãn thật | Tổng | Đúng | Sai | Accuracy | Mean score | Median score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ai__double_neg_neg` | `0` | 36 | 36 | 0 | 100.00% | `0.3966` | `0.3568` |
| `ai__double_neg_pos` | `1` | 36 | 34 | 2 | 94.44% | `0.9400` | `0.9518` |
| `np__action_permutation` | `0` | 179 | 142 | 37 | 79.33% | `0.6125` | `0.6343` |
| `np__context_permutation` | `0` | 179 | 130 | 49 | 72.63% | `0.6536` | `0.7073` |
| `np__role_permutation` | `0` | 192 | 153 | 39 | 79.69% | `0.6856` | `0.7175` |
| `p` | `1` | 546 | 510 | 36 | 93.41% | `0.9563` | `0.9758` |
| `vianli__contra_neg` | `0` | 82 | 80 | 2 | 97.56% | `0.4059` | `0.3799` |
| `vianli__contra_other` | `0` | 68 | 62 | 6 | 91.18% | `0.6030` | `0.6114` |
| `vianli__equiv` | `1` | 10 | 4 | 6 | 40.00% | `0.6860` | `0.6903` |
| `viqp__hard_neg` | `0` | 500 | 495 | 5 | 99.00% | `0.4630` | `0.4546` |
| `viqp__pos` | `1` | 427 | 394 | 33 | 92.27% | `0.9431` | `0.9600` |
| `viqp__pos_neg` | `1` | 73 | 53 | 20 | 72.60% | `0.8935` | `0.9156` |

## 4. Phân rã theo `source` và `seen` vs `unseen` trên `test`

| Phân nhóm | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nguồn: `AI_DoubleNeg` | 72 | 97.22% | 100.00% | 94.44% | 97.14% | 0.9985 | 0.9985 |
| Nguồn: `ViANLI` | 160 | 91.25% | 33.33% | 40.00% | 36.36% | 0.7147 | 0.1964 |
| Nguồn: `ViQP` | 1000 | 94.20% | 98.89% | 89.40% | 93.91% | 0.9941 | 0.9929 |
| Nguồn: `ViePAWS` | 1096 | 85.31% | 80.31% | 93.41% | 86.37% | 0.9407 | 0.9327 |
| Tập `seen` | 509 | 83.50% | 78.91% | 93.21% | 85.47% | 0.9246 | 0.9237 |
| Tập `unseen` | 1819 | 91.70% | 91.22% | 90.45% | 90.83% | 0.9699 | 0.9535 |
