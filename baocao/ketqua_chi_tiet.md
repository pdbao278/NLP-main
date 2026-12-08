# Đối chiếu Chi tiết Kết quả theo Nhóm Câu (`type`), Tổng quát hóa & Biểu đồ

> **Tài liệu liên quan:** [baocao/README.md](file:///e:/NLP-main/baocao/README.md) · [baocao/ketqua.md](file:///e:/NLP-main/baocao/ketqua.md) · [baocao/dataset.md](file:///e:/NLP-main/baocao/dataset.md)

---

## 1. Giai đoạn 2 (`data/gop_3_bo/`): Đối chiếu 12 Nhóm `type_breakdown` của 6 Mô hình (`test` tổng `2.328` mẫu)

Bảng dưới đây đối chiếu trực tiếp độ chính xác (`Đúng / Tổng`, `%`) của toàn bộ **6 mô hình** đã chạy trên cùng tập `data/gop_3_bo/test.json`:

| Nguồn | Nhóm (`type`) | Nhãn | Tổng | `lan0_gop_3_bo` (PhoBERT gốc) | `tfidf_gop_3_bo` (TF-IDF) | `lan0_v2` (Bi-Enc gốc) | `lan1_v2` (CE 1 bộ) | `bi_encoder_gop_3_bo` (Bi-Enc FT 3 bộ) | **`gop_3_bo` (CE 3 bộ)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ViePAWS` | `p` (Paraphrase) | `1` | `546` | `259/546` (`47.44%`) | **`546/546` (`100.00%`)** | **`546/546` (`100.00%`)** | `526/546` (`96.34%`) | `510/546` (`93.41%`) | `522/546` (`95.60%`) |
| `ViePAWS` | `np__action_permutation` | `0` | `179` | `94/179` (`52.51%`) | `0/179` (`0.00%`) | `0/179` (`0.00%`) | `166/179` (`92.74%`) | `142/179` (`79.33%`) | **`176/179` (`98.32%`)** |
| `ViePAWS` | `np__context_permutation` | `0` | `179` | `99/179` (`55.31%`) | `0/179` (`0.00%`) | `0/179` (`0.00%`) | `170/179` (`94.97%`) | `130/179` (`72.63%`) | **`171/179` (`95.53%`)** |
| `ViePAWS` | `np__role_permutation` | `0` | `192` | `93/192` (`48.44%`) | `0/192` (`0.00%`) | `1/192` (`0.52%`) | `167/192` (`86.98%`) | `153/192` (`79.69%`) | **`177/192` (`92.19%`)** |
| `ViQP` | `viqp__pos` | `1` | `427` | `187/427` (`43.79%`) | `356/427` (`83.37%`) | **`425/427` (`99.53%`)** | `337/427` (`78.92%`) | `394/427` (`92.27%`) | `421/427` (`98.59%`) |
| `ViQP` | `viqp__pos_neg` | `1` | `73` | `44/73` (`60.27%`) | `52/73` (`71.23%`) | **`71/73` (`97.26%`)** | `48/73` (`65.75%`) | `53/73` (`72.60%`) | `64/73` (`87.67%`) |
| `ViQP` | `viqp__hard_neg` | `0` | `500` | `267/500` (`53.40%`) | `465/500` (`93.00%`) | `431/500` (`86.20%`) | `387/500` (`77.40%`) | **`495/500` (`99.00%`)** | `487/500` (`97.40%`) |
| `ViANLI` | `vianli__contra_neg` | `0` | `82` | `49/82` (`59.76%`) | `64/82` (`78.05%`) | `21/82` (`25.61%`) | `37/82` (`45.12%`) | `80/82` (`97.56%`) | **`81/82` (`98.78%`)** |
| `ViANLI` | `vianli__contra_other` | `0` | `68` | `37/68` (`54.41%`) | `5/68` (`7.35%`) | `4/68` (`5.88%`) | `30/68` (`44.12%`) | `62/68` (`91.18%`) | **`66/68` (`97.06%`)** |
| `ViANLI` | `vianli__equiv` | `1` | `10` | `3/10` (`30.00%`) | `9/10` (`90.00%`) | **`10/10` (`100.00%`)** | `5/10` (`50.00%`) | `4/10` (`40.00%`) | `3/10` (`30.00%`) |
| `AI_DoubleNeg` | `ai__double_neg_pos` | `1` | `36` | `23/36` (`63.89%`) | **`36/36` (`100.00%`)** | **`36/36` (`100.00%`)** | `21/36` (`58.33%`) | `34/36` (`94.44%`) | `32/36` (`88.89%`) |
| `AI_DoubleNeg` | `ai__double_neg_neg` | `0` | `36` | `16/36` (`44.44%`) | `0/36` (`0.00%`) | `0/36` (`0.00%`) | `7/36` (`19.44%`) | **`36/36` (`100.00%`)** | **`36/36` (`100.00%`)** |
| **Tổng cộng** | **Toàn bộ `test.json`** | **0 / 1** | **2.328** | **50.30%** | **65.85%** | **66.37%** | **81.66%** | **89.91%** | **`96.05%`** |

### Diễn giải nhanh từ bảng 12 nhóm
- **`TF-IDF` (`tfidf_gop_3_bo`) và `Bi-Encoder Zero-shot` (`lan0_v2`) đạt `100%` ở nhóm dương trùng từ (`p`, `ai__double_neg_pos`) là do thiên kiến dự đoán thiên về `1`:** Bằng chứng là cả hai đạt **`0/550` (`0%`) hoặc `1/550` (`0.18%`)** trên 3 nhóm đảo từ `ViePAWS` và **`0/36` (`0.00%`)** trên `ai__double_neg_neg`.
- **`lan1_v2` (Cross-Encoder chỉ học `ViePAWS`):** Giỏi đảo trật tự từ trên `ViePAWS`, nhưng rớt mạnh ở câu hỏi `ViQP` (`65.75%–78.92%`), mâu thuẫn `ViANLI` (`44%–45%`) và phủ định kép (`19.44%` trên `ai__double_neg_neg`).
- **`bi_encoder_gop_3_bo` (Bi-Encoder Fine-tuned trên 3 bộ gộp):** Nhảy vọt lên `89.91%` tổng, cực mạnh ở `viqp__hard_neg` (**`99.00%`**), `vianli__contra_neg` (`97.56%`) và `AI_DoubleNeg` (**`97.22%`**), nhưng vẫn chạm trần kiến trúc trên 3 nhóm đảo từ `ViePAWS` (`72.63%–79.69%`, thấp hơn Cross-Encoder `gop_3_bo` tới `12.5%–22.9%`).
- **`gop_3_bo` (Cross-Encoder 3 bộ gộp):** Cân bằng và dẫn đầu tổng thể trên cả nhóm dương lẫn nhóm âm đối kháng, đặc biệt nâng `np__role_permutation` lên `92.19%`, `np__action_permutation` lên `98.32%`, `np__context_permutation` lên `95.53%`, `vianli__contra_neg` lên `98.78%` và `ai__double_neg_neg` lên `100.00%`.

---

## 2. Tổng quát hóa (`seen` vs `unseen`) & Độ tin cậy (`Calibration`) trên `data/gop_3_bo/test.json`

| Mô hình | `seen` (`n = 509`) Acc / F1 / AUC | `unseen` (`n = 1.819`) Acc / F1 / AUC | ECE (sau TS) | Tổng lỗi (`2.328` mẫu) |
| :--- | :---: | :---: | :---: | :---: |
| `lan0_gop_3_bo` (PhoBERT gốc) | `48.33%` / `49.52%` / `0.4785` | `50.85%` / `46.40%` / `0.5089` | `0.0308` | `1.157` (`581 FP + 576 FN`) |
| `tfidf_gop_3_bo` (TF-IDF) | `52.65%` / `68.74%` / `0.5662` | `69.54%` / `72.60%` / `0.6832` | — | `795` (`702 FP + 93 FN`) |
| `lan1_v2` (CE 1 bộ cũ) | `91.94%` / `92.50%` / `0.9821` | `78.78%` / `77.99%` / `0.8678` | `0.0794` | `427` (`272 FP + 155 FN`) |
| `bi_encoder_gop_3_bo` (Bi-Enc FT 3 bộ) | `83.50%` / `85.47%` / `0.9246` | `91.70%` / `90.83%` / `0.9699` | — | `235` (`138 FP + 97 FN`) |
| **`gop_3_bo` (CE 3 bộ mới)** | **`95.09%` / `95.27%` / `0.9890`** | **`96.32%` / `95.93%` / `0.9919`** | **`0.0090`** | **`92` (`42 FP + 50 FN`)** |

> **Nhận xét:** `lan1_v2` bị tụt `13.16%` Accuracy khi chuyển từ `seen` (`91.94%`) sang `unseen` (`78.78%`) vì đa số mẫu `unseen` nằm ngoài miền `ViePAWS`. Ngược lại, `gop_3_bo` đạt `unseen` (`96.32%`) cao hơn cả `seen` (`95.09%`), chứng minh năng lực tổng quát hóa đa miền rất tốt.

---

## 3. Giai đoạn 1 (`data/lan1` — `ViePAWS` `1.096` mẫu & `hard_pairs.json`)

### 3.1. Phân rã 4 nhóm `type` trên `data/lan1/test.json` (`1.096` mẫu)

> Nguồn: [comparison_report.md](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/comparison_report.md) · [lan0_report.md](file:///e:/NLP-main/reports/lan1_viepaws/phobert_goc/lan0_report.md)

| Nhóm `type` | Nhãn | Tổng | `lan0` (PhoBERT gốc) | `TF-IDF + Cosine` | `Bi-Encoder (Zero-shot)` | `Bi-Encoder (Fine-tuned)` | **`Cross-Encoder (lan1_v2)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p` (Trùng nghĩa) | `1` | `546` | `47.44%` (`259/546`) | **`97.99%`** (`535/546`) | `91.39%` (`499/546`) | `90.84%` (`496/546`) | `96.34%` (`526/546`) |
| `np__role_permutation` | `0` | `192` | `48.44%` (`93/192`) | `1.56%` (`3/192`) | `58.85%` (`113/192`) | `85.42%` (`164/192`) | **`86.98%`** (`167/192`) |
| `np__action_permutation` | `0` | `179` | `52.51%` (`94/179`) | `2.23%` (`4/179`) | `44.13%` (`79/179`) | `87.71%` (`157/179`) | **`92.74%`** (`166/179`) |
| `np__context_permutation` | `0` | `179` | `55.31%` (`99/179`) | `3.91%` (`7/179`) | `23.46%` (`42/179`) | `75.98%` (`136/179`) | **`94.97%`** (`170/179`) |

- **Giao thoa lỗi trên `ViePAWS test` (`compare_lan1`):** cả 4 mô hình (`TF-IDF`, `Bi-Enc ZS`, `Bi-Enc FT`, `Cross-Enc lan1_v2`) cùng đúng `460/1.096` cặp, cùng sai `24/1.096` cặp; có **`68` cặp** `Cross-Encoder` đúng nhưng cả `TF-IDF` và `Bi-Encoder FT` đều sai (ngược lại `28` cặp).

### 3.2. Kiểm thử Điểm yếu Ngoài miền `lan1_v2` trên `data/hard_pairs.json` (`138` cặp)

> Nguồn: [diemyeu.md](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/diemyeu.md)

| Nhóm bẫy (`category`) | Tổng cặp | Đúng (`@0.4269`) | Số lỗi | Đúng (`@0.5000`) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `time` | `32` | `21/32` (`65.62%`) | `11` | `21/32` (`65.62%`) | Yếu quy đổi mốc thời gian (*"trước ngày 8"* ↔ *"hết ngày 7"*) |
| `negation` | `44` | `31/44` (`70.45%`) | `13` | `30/44` (`68.18%`) | Bị lừa bởi phủ định kép/đơn và quy đổi cấm ↔ không được |
| `quantity` | `22` | `18/22` (`81.82%`) | `4` | `17/22` (`77.27%`) | Chữ số ↔ chữ viết (*"5 kg"* ↔ *"năm ki-lô-gam"*) |
| `condition` | `20` | `17/20` (`85.00%`) | `3` | `18/20` (`90.00%`) | Sót cụm nhượng bộ (*"ngay cả khi mất hóa đơn"*) |
| `scope` | `20` | `17/20` (`85.00%`) | `3` | `17/20` (`85.00%`) | Nhầm hỏi thời gian vs chi phí |
| **Tổng cộng** | **`138`** | **`104/138` (`75.36%`)** | **`34`** | **`103/138` (`74.64%`)** | — |

---

## 4. Danh mục Toàn bộ 19 Biểu đồ Trực quan Hiện có

### 4.1. Biểu đồ Phân tích Dữ liệu (`baocao/bieudo/dataset/` — 7 ảnh)
1. [01_bieu_do_viepaws.png](file:///e:/NLP-main/baocao/bieudo/dataset/01_bieu_do_viepaws.png) — Phân bố nguồn `ViePAWS`
2. [02_bieu_do_viqp.png](file:///e:/NLP-main/baocao/bieudo/dataset/02_bieu_do_viqp.png) — Phân bố nguồn `ViQP`
3. [03_bieu_do_vianli.png](file:///e:/NLP-main/baocao/bieudo/dataset/03_bieu_do_vianli.png) — Phân bố nguồn `ViANLI`
4. [04_truoc_ca_3_bo.png](file:///e:/NLP-main/baocao/bieudo/dataset/04_truoc_ca_3_bo.png) — Dữ liệu trước khi gộp (`data/lan1`)
5. [05_sau_ca_3_bo.png](file:///e:/NLP-main/baocao/bieudo/dataset/05_sau_ca_3_bo.png) — Dữ liệu sau khi gộp (`data/gop_3_bo/`)
6. [06_so_sanh_truoc_sau.png](file:///e:/NLP-main/baocao/bieudo/dataset/06_so_sanh_truoc_sau.png) — So sánh Trước vs Sau gộp
7. [07_bieu_do_ai_double_neg.png](file:///e:/NLP-main/baocao/bieudo/dataset/07_bieu_do_ai_double_neg.png) — Phân bố 3 chiều bộ `AI_DoubleNeg`

### 4.2. Biểu đồ So sánh 4 Kiến trúc trên `ViePAWS` (`reports/lan1_viepaws/so_sanh_4_mo_hinh/charts/` — 4 ảnh)
1. [01_overall_metrics_comparison.png](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/charts/01_overall_metrics_comparison.png) — So sánh các chỉ số tổng thể
2. [02_roc_pr_curves.png](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/charts/02_roc_pr_curves.png) — Đường cong ROC & Precision-Recall
3. [03_type_breakdown_and_latency.png](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/charts/03_type_breakdown_and_latency.png) — Phân rã theo nhóm `type` và độ trễ
4. [04_confusion_matrices.png](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/charts/04_confusion_matrices.png) — Ma trận nhầm lẫn 4 mô hình

### 4.3. Biểu đồ Quá trình Train & Đánh giá `lan1_v2` (`reports/lan1_viepaws/cross_encoder_v2/charts/` — 5 ảnh)
1. [01_training_curves.png](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/charts/01_training_curves.png) — Diễn biến loss & dev metrics
2. [02_eval_confusion_calibration.png](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/charts/02_eval_confusion_calibration.png) — Ma trận nhầm lẫn & hiệu chuẩn TS
3. [03_type_breakdown_and_errors.png](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/charts/03_type_breakdown_and_errors.png) — Phân rã `type` & cơ cấu lỗi
4. [04_v1_vs_v2_comparison.png](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/charts/04_v1_vs_v2_comparison.png) — So sánh Cross-Encoder v1 vs v2
5. [so_sanh_truoc_va_sau_tinh_chinh.png](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/charts/so_sanh_truoc_va_sau_tinh_chinh.png) — So sánh trước và sau tinh chỉnh

### 4.4. Biểu đồ Baseline `lan0` (`reports/lan1_viepaws/phobert_goc/charts/` — 3 ảnh)
1. [01_eval_confusion_and_metrics.png](file:///e:/NLP-main/reports/lan1_viepaws/phobert_goc/charts/01_eval_confusion_and_metrics.png) — Ma trận nhầm lẫn & chỉ số `lan0`
2. [02_type_breakdown_and_errors.png](file:///e:/NLP-main/reports/lan1_viepaws/phobert_goc/charts/02_type_breakdown_and_errors.png) — Phân rã `type` của `lan0`
3. [03_lan0_vs_lan1_v2_comparison.png](file:///e:/NLP-main/reports/lan1_viepaws/phobert_goc/charts/03_lan0_vs_lan1_v2_comparison.png) — So sánh `lan0` vs `lan1_v2`
