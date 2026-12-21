# Báo cáo Tổng hợp 4 Mô hình trên Tập ViePAWS (`data/lan1`)

> **Tập kiểm thử:** `data/lan1/test.json` (`1.096` cặp: `546` nhãn `1`, `550` nhãn `0`) · **Thiết bị kiểm chứng:** `cuda`
> **Nguồn model:** Toàn bộ 4 model được nạp trực tiếp từ thư mục `artifacts/lan1_viepaws/` (`tfidf`, `phobert_goc`, `bi_encoder`, `cross_encoder_v2`).

---

## 1. Bảng Tổng hợp Kết quả (1.096 cặp test)

| Mô hình | Đường dẫn Artifact | Ngưỡng | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP / FP / TN / FN | Lỗi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Cosine** | `artifacts/lan1_viepaws/tfidf` | `0.7130` | `50.09%` | `49.95%` | `97.99%` | `66.17%` | `0.5965` | `0.6189` | `535 / 536 / 14 / 11` | `547` |
| **PhoBERT gốc (chưa FT)** | `artifacts/lan1_viepaws/phobert_goc/best` | `0.5000` | `49.73%` | `49.52%` | `47.44%` | `48.46%` | `0.4884` | `0.5052` | `259 / 264 / 286 / 287` | `551` |
| **Bi-Encoder (đã FT)** | `artifacts/lan1_viepaws/bi_encoder/best` | `0.8923` | `86.95%` | `84.21%` | `90.84%` | `87.40%` | `0.9430` | `0.9313` | `496 / 93 / 457 / 50` | `143` |
| **Cross-Encoder (đã FT)** | `artifacts/lan1_viepaws/cross_encoder_v2/best` | `0.4269` | `93.89%` | `91.80%` | `96.34%` | `94.01%` | `0.9813` | `0.9808` | `526 / 47 / 503 / 20` | `67` |

![So sánh hiệu năng tổng thể 4 mô hình](charts/01_tong_quan_chi_so.png)

---

## 2. Phân rã Accuracy theo 4 Nhóm Đối kháng ViePAWS (`type`)

| Nhóm `type` | Nhãn | Số mẫu | TF-IDF + Cosine | PhoBERT gốc (`lan0`) | Bi-Encoder (FT) | Cross-Encoder (FT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `p` (Đồng nghĩa (p)) | `1` | 546 | `97.99%` (535/546) | `47.44%` (259/546) | `90.84%` (496/546) | `96.34%` (526/546) |
| `np__role_permutation` (Đảo vai trò) | `0` | 192 | `1.56%` (3/192) | `48.44%` (93/192) | `85.42%` (164/192) | `86.98%` (167/192) |
| `np__action_permutation` (Đổi hành động) | `0` | 179 | `2.23%` (4/179) | `52.51%` (94/179) | `87.71%` (157/179) | `92.74%` (166/179) |
| `np__context_permutation` (Đổi ngữ cảnh) | `0` | 179 | `3.91%` (7/179) | `55.31%` (99/179) | `75.98%` (136/179) | `94.97%` (170/179) |

![Đường cong ROC và PR](charts/02_roc_pr_curves.png)

![Ma trận nhầm lẫn 4 mô hình](charts/03_ma_tran_nham_lan.png)

![Phân rã nhóm đối kháng và tổng số lỗi](charts/04_phan_ra_nhom_va_loi.png)
