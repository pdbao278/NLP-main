# Báo cáo Mô hình TF-IDF + Cosine Similarity trên Tập Gộp 2 Bộ (`data/gop2bo/` — 65:35)

> **Cấu hình:** `configs/gop2bo/tfidf.yaml` · **Script:** `src/tfidf_gop2bo.py`
> **Thư mục mô hình:** `artifacts\gop2bo\tfidf` · **Báo cáo:** `reports\gop2bo\tfidf`
> **Tiền xử lý:** `pyvi` (`use_word_segmentation=True`, `lowercase=False`) · **TF-IDF:** `ngram_range=[1, 2]`, `sublinear_tf=True`, `lowercase=True`
> **Từ vựng (`vocab_size`):** `136,711` n-gram (fit duy nhất trên `20,840` câu thuộc `train.json`)
> **Thời gian fit:** `0.7835s` · **Ngưỡng tối ưu F1 chọn trên `dev`:** `0.3774` (Dev F1 = `72.98%`)

---

## 1. Tổng hợp Kết quả trên `dev` và 3 Mặt cắt `test` (tại ngưỡng `dev = 0.3774`)

| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP / FP / TN / FN | Tổng lỗi | Tốc độ (`ms/cặp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | 1,776 | 64.47% | 58.40% | 97.26% | 72.98% | 0.6071 | 0.5739 | 852 / 607 / 293 / 24 | 631 | 0.0406 |
| `test` | 2,096 | 67.99% | 61.57% | 95.41% | 74.84% | 0.6326 | 0.6091 | 998 / 623 / 427 / 48 | 671 | 0.0378 |
| `test_viepaws` | 1,096 | 49.82% | 49.82% | 100.00% | 66.50% | 0.5998 | 0.6328 | 546 / 550 / 0 / 0 | 550 | 0.0485 |
| `test_viqp` | 1,000 | 87.90% | 86.10% | 90.40% | 88.20% | 0.9367 | 0.9387 | 452 / 73 / 427 / 48 | 121 | 0.0236 |

### Đối chiếu thêm ở ngưỡng mặc định `0.5000`

| Tập dữ liệu | Accuracy (`@0.50`) | F1 (`@0.50`) | Accuracy (`@dev_thr`) | F1 (`@dev_thr`) |
| :--- | :---: | :---: | :---: | :---: |
| `dev` | 63.80% | 71.51% | 64.47% | 72.98% |
| `test` | 65.98% | 71.81% | 67.99% | 74.84% |
| `test_viepaws` | 49.82% | 66.50% | 49.82% | 66.50% |
| `test_viqp` | 83.70% | 81.62% | 87.90% | 88.20% |

---

## 2. Phân rã theo từng nhóm `type` trên `test` tổng hợp

| Nhóm (`type`) | Nhãn thật | Tổng | Đúng | Sai | Accuracy | Mean score | Median score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `np__action_permutation` | `0` | 179 | 0 | 179 | 0.00% | 0.8772 | 0.8950 |
| `np__context_permutation` | `0` | 179 | 0 | 179 | 0.00% | 0.8732 | 0.8959 |
| `np__role_permutation` | `0` | 192 | 0 | 192 | 0.00% | 0.8916 | 0.9020 |
| `p` | `1` | 546 | 546 | 0 | 100.00% | 0.9037 | 0.9156 |
| `viqp__hard_neg` | `0` | 500 | 427 | 73 | 85.40% | 0.2444 | 0.2226 |
| `viqp__pos` | `1` | 427 | 394 | 33 | 92.27% | 0.5870 | 0.5964 |
| `viqp__pos_neg` | `1` | 73 | 58 | 15 | 79.45% | 0.5233 | 0.5611 |

## 3. Phân rã theo `source` và kiểm tra `seen` vs `unseen` trên `test`

| Phân nhóm | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nguồn: `ViQP` | 1000 | 87.90% | 86.10% | 90.40% | 88.20% | 0.9367 | 0.9387 |
| Nguồn: `ViePAWS` | 1096 | 49.82% | 49.82% | 100.00% | 66.50% | 0.5998 | 0.6328 |
| Tập `seen` | 499 | 52.10% | 52.10% | 100.00% | 68.51% | 0.5711 | 0.6415 |
| Tập `unseen` | 1597 | 72.95% | 65.78% | 93.89% | 77.36% | 0.6861 | 0.6192 |
