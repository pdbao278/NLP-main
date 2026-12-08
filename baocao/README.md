# Mục lục Tổng hợp Kết quả & Tài liệu Báo cáo

Thư mục `baocao/` tổng hợp và sắp xếp lại toàn bộ số liệu, biểu đồ và báo cáo thực nghiệm đang phân tán trong dự án (từ `reports/`, `data/`, `artifacts/` và thư mục gốc) để tiện tra cứu, đối chiếu và làm slide/báo cáo đồ án.

---

## 1. Các Tài liệu Tổng hợp Chính (Nên đọc trước)

| Tài liệu | Nội dung chính | Dùng khi nào |
| :--- | :--- | :--- |
| **[ketqua.md](file:///e:/NLP-main/baocao/ketqua.md)** | **Tổng hợp toàn bộ kết quả huấn luyện & đánh giá** của cả 2 giai đoạn (`data/lan1` và `data/gop_3_bo`), bao gồm đầy đủ **6 mô hình** trên bộ gộp (`lan0_gop_3_bo`, `tfidf_gop_3_bo`, `lan0_v2`, `lan1_v2`, `bi_encoder_gop_3_bo`, `gop_3_bo`) và đối chiếu bài báo *ViePAWS (MAPR 2026)*. | Cần nhìn toàn cảnh các con số chính xác, bảng so sánh tổng hợp để đưa vào báo cáo/slide. |
| **[ketqua_chi_tiet.md](file:///e:/NLP-main/baocao/ketqua_chi_tiet.md)** | **Bảng đối chiếu sâu theo từng nhóm `type_breakdown`** (12 nhóm trên `data/gop_3_bo` cho đủ **6 mô hình**, 4 nhóm trên `data/lan1`), `seen/unseen`, ma trận nhầm lẫn, tốc độ suy luận (`ms/cặp`), tổng hợp `hard_pairs.json` và danh mục toàn bộ biểu đồ `.png`. | Cần phân tích sâu từng nhóm câu, so sánh lỗi giữa các kiến trúc hoặc tìm biểu đồ. |
| **[slide.md](file:///e:/NLP-main/baocao/slide.md)** | **Nội dung 18 Slide thuyết trình đầy đủ** (bài toán, dataset + ví dụ thật, chọn mô hình, phương pháp, kết quả 6 mô hình + ví dụ đối chiếu, demo, stress test `hard_pairs` và tài liệu tham khảo). | Cần trình chiếu / thiết kế PowerPoint, Canva hoặc Google Slides. |
| **[dataset.md](file:///e:/NLP-main/baocao/dataset.md)** | **Tóm tắt Dữ liệu & Phương pháp Gộp** trình bày sẵn theo bố cục 8 slide kèm gợi ý ảnh biểu đồ trong `baocao/bieudo/dataset/`. | Cần soạn slide về dữ liệu (`ViePAWS`, `ViQP`, `ViANLI`, `AI_DoubleNeg`). |
| **[du_lieu_va_phuong_phap_gop.md](file:///e:/NLP-main/du_lieu_va_phuong_phap_gop.md)** | Báo cáo kỹ thuật đầy đủ về khảo sát 3 bộ gốc, nguyên tắc cân bằng 4 chiều, quy trình xử lý/lọc, minh bạch nguồn gốc (`98,42%` gốc + `1,58%` phủ định kép) và **13 bài báo khoa học** trích dẫn. | Cần trích dẫn lý thuyết, giải thích chi tiết thuật toán lọc và trả lời phản biện. |
| **[slides_noi_dung.md](file:///e:/NLP-main/slides_noi_dung.md)** | Nội dung slide về bài toán, phạm vi, kiến trúc hệ thống (FastAPI + Streamlit), tiền xử lý `pyvi` và pipeline Giai đoạn 1 (`lan1_v2`). | Cần soạn slide phần kiến trúc, tiền xử lý và demo hệ thống. |

---

## 2. Bản đồ Toàn bộ File Kết quả Gốc trong `reports/`

> Các thư mục trong `reports/` được giữ nguyên vị trí để tương thích với cấu hình trong `configs/*.yaml` và script trong `src/`.

### 2.1. Giai đoạn 1 — Trên Bộ `ViePAWS` đơn lẻ (`data/lan1`: `8.860` train / `1.106` dev / `1.096` test)

| Thư mục | Mô hình / Nội dung | File Báo cáo (`.md`) | Số liệu JSON (`.json`) | Biểu đồ (`.png`) |
| :--- | :--- | :--- | :--- | :--- |
| `reports/lan0/` | PhoBERT gốc chưa fine-tune (`seed=42`, `thr=0.5`) | [lan0_report.md](file:///e:/NLP-main/reports/lan0/lan0_report.md) | [lan0_eval_results.json](file:///e:/NLP-main/reports/lan0/lan0_eval_results.json) | [charts/](file:///e:/NLP-main/reports/lan0/charts) (3 ảnh) |
| `reports/lan0_v2/` | Bi-Encoder chưa fine-tune (`thr=0.5`) | [lan0_v2_report.md](file:///e:/NLP-main/reports/lan0_v2/lan0_v2_report.md) | [lan0_v2_eval_results.json](file:///e:/NLP-main/reports/lan0_v2/lan0_v2_eval_results.json) | — |
| `reports/lan1_v2/` | PhoBERT Cross-Encoder Fine-tuned v2 (`T=1.2691`, `thr=0.4269`) | [viepaws_v2_cross_encoder_report.md](file:///e:/NLP-main/reports/lan1_v2/viepaws_v2_cross_encoder_report.md) | [viepaws_v2_eval_results.json](file:///e:/NLP-main/reports/lan1_v2/viepaws_v2_eval_results.json) · [train_summary.json](file:///e:/NLP-main/reports/lan1_v2/train_summary.json) | [charts/](file:///e:/NLP-main/reports/lan1_v2/charts) (5 ảnh) |
| `reports/lan1_v2/` | Phân tích 34/138 lỗi trên `data/hard_pairs.json` | [diemyeu.md](file:///e:/NLP-main/reports/lan1_v2/diemyeu.md) | — | — |
| `reports/compare_lan1/` | So sánh 4 mô hình (TF-IDF, Bi-Enc Zero-shot, Bi-Enc FT, Cross-Enc FT) | [comparison_report.md](file:///e:/NLP-main/reports/compare_lan1/comparison_report.md) | [comparison_results.json](file:///e:/NLP-main/reports/compare_lan1/comparison_results.json) | [charts/](file:///e:/NLP-main/reports/compare_lan1/charts) (4 ảnh) |

### 2.2. Giai đoạn 2 — Trên Bộ Dữ liệu Gộp Đa nguồn (`data/gop_3_bo`: `15.150` train / `1.986` dev / `2.328` test trên 5 mặt cắt)

| Thư mục | Mô hình / Nội dung | File Báo cáo (`.md`) | Số liệu JSON (`.json`) | Ghi chú |
| :--- | :--- | :--- | :--- | :--- |
| `reports/lan0_gop_3_bo/` | PhoBERT gốc chưa fine-tune (`seed=42`, `thr=0.5`) | [lan0_gop_3_bo_report.md](file:///e:/NLP-main/reports/lan0_gop_3_bo/lan0_gop_3_bo_report.md) | [lan0_gop_3_bo_eval_results.json](file:///e:/NLP-main/reports/lan0_gop_3_bo/lan0_gop_3_bo_eval_results.json) | Baseline chưa học trọng số |
| `reports/tfidf_gop_3_bo/` | TF-IDF (1–2 gram, `159.012` vocab) + Cosine (`thr=0.4475`) | [tfidf_gop_3_bo_report.md](file:///e:/NLP-main/reports/tfidf_gop_3_bo/tfidf_gop_3_bo_report.md) | [tfidf_gop_3_bo_eval_results.json](file:///e:/NLP-main/reports/tfidf_gop_3_bo/tfidf_gop_3_bo_eval_results.json) | Baseline từ vựng siêu nhanh (`0.038 ms/cặp`) |
| `reports/gop_3_bo/` | Bi-Encoder chưa fine-tune (`lan0_v2`, `thr=0.5`) trên 5 mặt cắt mới | [lan0_v2_on_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/lan0_v2_on_gop_3_bo_report.md) | [lan0_v2_on_gop_3_bo_results.json](file:///e:/NLP-main/reports/gop_3_bo/lan0_v2_on_gop_3_bo_results.json) | Baseline semantic zero-shot |
| `reports/bi_encoder_gop_3_bo/` | **Bi-Encoder Fine-tuned (`bi_encoder_gop_3_bo`)** (`ep3_step1894`, `thr=0.8562`) | [bi_encoder_gop_3_bo_report.md](file:///e:/NLP-main/reports/bi_encoder_gop_3_bo/bi_encoder_gop_3_bo_report.md) | [bi_encoder_gop_3_bo_eval_results.json](file:///e:/NLP-main/reports/bi_encoder_gop_3_bo/bi_encoder_gop_3_bo_eval_results.json) · [train_summary.json](file:///e:/NLP-main/reports/bi_encoder_gop_3_bo/train_summary.json) | Bi-Encoder fine-tune trên 3 bộ gộp (`3.31 ms/cặp`) |
| `reports/gop_3_bo/` | Đối chiếu trực tiếp `lan1_v2` (cũ) vs `gop_3_bo` (mới) | [so_sanh_lan1_v2_vs_gop_3_bo.md](file:///e:/NLP-main/reports/gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo.md) | [so_sanh_lan1_v2_vs_gop_3_bo.json](file:///e:/NLP-main/reports/gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo.json) | So sánh 2 Cross-Encoder |
| `reports/gop_3_bo/` | **PhoBERT Cross-Encoder Mới (`gop_3_bo`)** (`T=1.0839`, `thr=0.4083`) | [gop_3_bo_cross_encoder_report.md](file:///e:/NLP-main/reports/gop_3_bo/gop_3_bo_cross_encoder_report.md) | [gop_3_bo_eval_results.json](file:///e:/NLP-main/reports/gop_3_bo/gop_3_bo_eval_results.json) · [train_summary.json](file:///e:/NLP-main/reports/gop_3_bo/train_summary.json) | Mô hình chính đạt hiệu năng cao nhất |

---

## 3. Biểu đồ, Thống kê Dữ liệu & Checkpoint Liên quan

- **Biểu đồ dữ liệu (7 ảnh):** Thư mục [baocao/bieudo/dataset/](file:///e:/NLP-main/baocao/bieudo/dataset) (sinh bởi [ve_bieu_do_bao_cao.py](file:///e:/NLP-main/baocao/bieudo/dataset/ve_bieu_do_bao_cao.py)).
- **Thống kê dữ liệu gộp:** [data/gop_3_bo/thong_ke_gop.json](file:///e:/NLP-main/data/gop_3_bo/thong_ke_gop.json) · [data/raw/AI_DoubleNeg/thong_ke_phu_dinh_kep.json](file:///e:/NLP-main/data/raw/AI_DoubleNeg/thong_ke_phu_dinh_kep.json).
- **Logs huấn luyện:** `gop_3_bo` Cross-Encoder: [reports/gop_3_bo/logs/](file:///e:/NLP-main/reports/gop_3_bo/logs) · `bi_encoder_gop_3_bo`: [train_bi_encoder_gop_3_bo.log](file:///e:/NLP-main/reports/bi_encoder_gop_3_bo/logs/train_bi_encoder_gop_3_bo.log) · `lan1_v2`: [reports/lan1_v2/log](file:///e:/NLP-main/reports/lan1_v2/log).
- **Checkpoints mô hình:**
  - Cross-Encoder mới nhất (`gop_3_bo`): [artifacts/cross_encoder/gop_3_bo/best](file:///e:/NLP-main/artifacts/cross_encoder/gop_3_bo/best)
  - Bi-Encoder Fine-tuned mới (`bi_encoder_gop_3_bo`): [artifacts/bi_encoder/gop_3_bo/best](file:///e:/NLP-main/artifacts/bi_encoder/gop_3_bo/best)
  - Cross-Encoder cũ (`lan1_v2`): [artifacts/cross_encoder/lan1_v2/best](file:///e:/NLP-main/artifacts/cross_encoder/lan1_v2/best)
  - Bi-Encoder Fine-tuned (`lan1_v2`): [artifacts/bi_encoder/lan1_v2/best](file:///e:/NLP-main/artifacts/bi_encoder/lan1_v2/best)
  - TF-IDF (`gop_3_bo`): [artifacts/tfidf_gop_3_bo/metadata.json](file:///e:/NLP-main/artifacts/tfidf_gop_3_bo/metadata.json)
  - PhoBERT gốc (`lan0_gop_3_bo`): [artifacts/cross_encoder/lan0_gop_3_bo/best](file:///e:/NLP-main/artifacts/cross_encoder/lan0_gop_3_bo/best)
