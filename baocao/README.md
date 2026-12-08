# Mục lục Tổng hợp Kết quả & Tài liệu Báo cáo

Thư mục `baocao/` tổng hợp và sắp xếp lại toàn bộ số liệu, biểu đồ và báo cáo thực nghiệm theo đúng **2 bộ dữ liệu (`lan1_viepaws` và `gop_3_bo`)** và **từng kiến trúc mô hình** để tiện tra cứu, đối chiếu và làm slide/báo cáo đồ án.

---

## 1. Các Tài liệu Tổng hợp Chính (Nên đọc trước)

| Tài liệu | Nội dung chính | Dùng khi nào |
| :--- | :--- | :--- |
| **[ketqua.md](file:///e:/NLP-main/baocao/ketqua.md)** | **Tổng hợp toàn bộ kết quả huấn luyện & đánh giá** của cả 2 giai đoạn (`data/lan1` và `data/gop_3_bo`), bao gồm đầy đủ **6 mô hình** trên bộ gộp (`phobert_goc`, `tfidf`, `bi_encoder_goc`, `lan1_v2`, `bi_encoder_ft`, `cross_encoder gop_3_bo`) và đối chiếu bài báo *ViePAWS (MAPR 2026)*. | Cần nhìn toàn cảnh các con số chính xác, bảng so sánh tổng hợp để đưa vào báo cáo/slide. |
| **[ketqua_chi_tiet.md](file:///e:/NLP-main/baocao/ketqua_chi_tiet.md)** | **Bảng đối chiếu sâu theo từng nhóm `type_breakdown`** (12 nhóm trên `data/gop_3_bo` cho đủ **6 mô hình**, 4 nhóm trên `data/lan1`), `seen/unseen`, tổng hợp `hard_pairs.json` và danh mục toàn bộ biểu đồ `.png`. | Cần phân tích sâu từng nhóm câu, so sánh lỗi giữa các kiến trúc hoặc tìm biểu đồ. |
| **[slide.md](file:///e:/NLP-main/baocao/slide.md)** | **Nội dung 18 Slide thuyết trình đầy đủ** (bài toán, dataset + ví dụ thật, chọn mô hình, phương pháp, kết quả 6 mô hình + ví dụ đối chiếu, demo, stress test `hard_pairs` và tài liệu tham khảo). | Cần trình chiếu / thiết kế PowerPoint, Canva hoặc Google Slides. |
| **[dataset.md](file:///e:/NLP-main/baocao/dataset.md)** | **Tóm tắt Dữ liệu & Phương pháp Gộp** trình bày sẵn theo bố cục 8 slide kèm gợi ý ảnh biểu đồ trong `baocao/bieudo/dataset/`. | Cần soạn slide về dữ liệu (`ViePAWS`, `ViQP`, `ViANLI`, `AI_DoubleNeg`). |
| **[du_lieu_va_phuong_phap_gop.md](file:///e:/NLP-main/du_lieu_va_phuong_phap_gop.md)** | Báo cáo kỹ thuật đầy đủ về khảo sát 3 bộ gốc, nguyên tắc cân bằng 4 chiều, quy trình xử lý/lọc, minh bạch nguồn gốc (`98,42%` gốc + `1,58%` phủ định kép) và **13 bài báo khoa học** trích dẫn. | Cần trích dẫn lý thuyết, giải thích chi tiết thuật toán lọc và trả lời phản biện. |

---

## 2. Bản đồ Toàn bộ Cấu hình, Checkpoint & Báo cáo theo Data và Model

### 2.1. Tập Dữ liệu 1 — `lan1_viepaws` (`data/lan1/`: `8.860` train / `1.106` dev / `1.096` test)

| Model | Cấu hình (`configs/`) | Checkpoint (`artifacts/`) | Báo cáo & Số liệu (`reports/`) |
| :--- | :--- | :--- | :--- |
| **PhoBERT gốc** (`lan0`, chưa fine-tune) | — | — | [lan0_report.md](file:///e:/NLP-main/reports/lan1_viepaws/phobert_goc/lan0_report.md) · [JSON](file:///e:/NLP-main/reports/lan1_viepaws/phobert_goc/lan0_eval_results.json) · [charts/](file:///e:/NLP-main/reports/lan1_viepaws/phobert_goc/charts) |
| **Bi-Encoder gốc** (`lan0_v2`, Zero-shot) | — | — | [lan0_v2_report.md](file:///e:/NLP-main/reports/lan1_viepaws/bi_encoder_goc/lan0_v2_report.md) · [JSON](file:///e:/NLP-main/reports/lan1_viepaws/bi_encoder_goc/lan0_v2_eval_results.json) |
| **Bi-Encoder Fine-tuned** | — | [bi_encoder/best](file:///e:/NLP-main/artifacts/lan1_viepaws/bi_encoder/best) | Xem bảng tổng hợp trong `so_sanh_4_mo_hinh/` |
| **Cross-Encoder v1** (`canonical_sort`) | [cross_encoder_v1.yaml](file:///e:/NLP-main/configs/lan1_viepaws/cross_encoder_v1.yaml) | [cross_encoder_v1/best](file:///e:/NLP-main/artifacts/lan1_viepaws/cross_encoder_v1/best) | Đối chiếu trong `cross_encoder_v2` |
| **Cross-Encoder v2** (`lan1_v2`, `bidirectional_avg`) | [cross_encoder_v2.yaml](file:///e:/NLP-main/configs/lan1_viepaws/cross_encoder_v2.yaml) | [cross_encoder_v2/best](file:///e:/NLP-main/artifacts/lan1_viepaws/cross_encoder_v2/best) | [viepaws_v2_cross_encoder_report.md](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/viepaws_v2_cross_encoder_report.md) · [diemyeu.md](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/diemyeu.md) · [JSON](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/viepaws_v2_eval_results.json) · [charts/](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/charts) |
| **So sánh 4 kiến trúc trên ViePAWS** | — | — | [comparison_report.md](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/comparison_report.md) · [JSON](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/comparison_results.json) · [charts/](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/charts) |

### 2.2. Tập Dữ liệu 2 — `gop_3_bo` (`data/gop_3_bo/`: `15.150` train / `1.986` dev / `2.328` test trên 5 mặt cắt)

| Model | Cấu hình (`configs/`) | Checkpoint (`artifacts/`) | Báo cáo & Số liệu (`reports/`) |
| :--- | :--- | :--- | :--- |
| **PhoBERT gốc** (`lan0_gop_3_bo`) | [phobert_goc.yaml](file:///e:/NLP-main/configs/gop_3_bo/phobert_goc.yaml) | [phobert_goc/best](file:///e:/NLP-main/artifacts/gop_3_bo/phobert_goc/best) | [lan0_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/phobert_goc/lan0_gop_3_bo_report.md) · [JSON](file:///e:/NLP-main/reports/gop_3_bo/phobert_goc/lan0_gop_3_bo_eval_results.json) |
| **TF-IDF + Cosine** | [tfidf.yaml](file:///e:/NLP-main/configs/gop_3_bo/tfidf.yaml) | [tfidf/metadata.json](file:///e:/NLP-main/artifacts/gop_3_bo/tfidf/metadata.json) | [tfidf_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/tfidf/tfidf_gop_3_bo_report.md) · [JSON](file:///e:/NLP-main/reports/gop_3_bo/tfidf/tfidf_gop_3_bo_eval_results.json) |
| **Bi-Encoder gốc** (`lan0_v2`, Zero-shot) | — | — | [lan0_v2_on_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/bi_encoder_goc/lan0_v2_on_gop_3_bo_report.md) · [JSON](file:///e:/NLP-main/reports/gop_3_bo/bi_encoder_goc/lan0_v2_on_gop_3_bo_results.json) |
| **Bi-Encoder Fine-tuned** | [bi_encoder.yaml](file:///e:/NLP-main/configs/gop_3_bo/bi_encoder.yaml) | [bi_encoder/best](file:///e:/NLP-main/artifacts/gop_3_bo/bi_encoder/best) | [bi_encoder_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/bi_encoder_ft/bi_encoder_gop_3_bo_report.md) · [JSON](file:///e:/NLP-main/reports/gop_3_bo/bi_encoder_ft/bi_encoder_gop_3_bo_eval_results.json) · [Log](file:///e:/NLP-main/reports/gop_3_bo/bi_encoder_ft/logs/train_bi_encoder_gop_3_bo.log) |
| **Cross-Encoder (`gop_3_bo` — Mô hình chính)** | [cross_encoder.yaml](file:///e:/NLP-main/configs/gop_3_bo/cross_encoder.yaml) | [cross_encoder/best](file:///e:/NLP-main/artifacts/gop_3_bo/cross_encoder/best) | [gop_3_bo_cross_encoder_report.md](file:///e:/NLP-main/reports/gop_3_bo/cross_encoder/gop_3_bo_cross_encoder_report.md) · [JSON](file:///e:/NLP-main/reports/gop_3_bo/cross_encoder/gop_3_bo_eval_results.json) · [logs/](file:///e:/NLP-main/reports/gop_3_bo/cross_encoder/logs) |
| **So sánh `lan1_v2` vs `gop_3_bo`** | — | — | [so_sanh_lan1_v2_vs_gop_3_bo.md](file:///e:/NLP-main/reports/gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo.md) · [JSON](file:///e:/NLP-main/reports/gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo.json) |

---

## 3. Biểu đồ & Thống kê Dữ liệu

- **Biểu đồ dữ liệu (7 ảnh):** Thư mục [baocao/bieudo/dataset/](file:///e:/NLP-main/baocao/bieudo/dataset) (sinh bởi [ve_bieu_do_bao_cao.py](file:///e:/NLP-main/baocao/bieudo/dataset/ve_bieu_do_bao_cao.py)).
- **Thống kê dữ liệu gộp:** [data/gop_3_bo/thong_ke_gop.json](file:///e:/NLP-main/data/gop_3_bo/thong_ke_gop.json) · [data/raw/AI_DoubleNeg/thong_ke_phu_dinh_kep.json](file:///e:/NLP-main/data/raw/AI_DoubleNeg/thong_ke_phu_dinh_kep.json) · [data/hard_pairs.json](file:///e:/NLP-main/data/hard_pairs.json) *(stress test ngoài miền)*.
