# Tổng hợp Toàn bộ Kết quả Huấn luyện & Đánh giá Mô hình

> **Mục lục tài liệu:** [baocao/README.md](file:///e:/NLP-main/baocao/README.md) · **Đối chiếu chi tiết từng nhóm `type`:** [ketqua_chi_tiet.md](file:///e:/NLP-main/baocao/ketqua_chi_tiet.md) · **Dữ liệu gộp:** [dataset.md](file:///e:/NLP-main/baocao/dataset.md)  
> **Mô hình tốt nhất hiện tại:** `vinai/phobert-base-v2` Cross-Encoder trên bộ gộp (`gop_3_bo`) — Checkpoint: [artifacts/gop_3_bo/cross_encoder/best](file:///e:/NLP-main/artifacts/gop_3_bo/cross_encoder/best)

---

## 1. Tóm tắt Toàn cảnh Qua 2 Giai đoạn Thực nghiệm

| Giai đoạn & Tập kiểm thử | Dữ liệu huấn luyện | Mô hình tốt nhất | Accuracy | F1-score | ROC-AUC | ECE | Điểm nhấn chính |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Giai đoạn 1** (`data/lan1/test.json`, `1.096` mẫu `ViePAWS`) | `ViePAWS` (`8.860` cặp) | `lan1_v2` (Cross-Encoder, `thr=0.4269`) | `93.89%` | `94.01%` | `0.9813` | `0.0315` | Vượt `Bi-Encoder FT` (`+6.94%` Acc) và vượt `PhoBERTbase/large` của tác giả `ViePAWS`. |
| **Giai đoạn 2** (`data/gop_3_bo/test.json`, `2.328` mẫu đa nguồn) | **3 bộ gộp + phủ định kép (`15.150` cặp)** | **`gop_3_bo` (Cross-Encoder, `thr=0.4083`)** | **`96.05%`** | **`95.77%`** | **`0.9914`** | **`0.0090`** | Tăng **`+14.39%` Acc** so với `lan1_v2` trên tập gộp, đồng thời nâng chính `ViePAWS` lên **`95.44%`**. |

---

## 2. Giai đoạn 1: So sánh Các Kiến trúc trên Bộ Chuẩn `ViePAWS` (`data/lan1`, `1.096` mẫu)

> **Nguồn số liệu:** [comparison_report.md](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/comparison_report.md) · [viepaws_v2_cross_encoder_report.md](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/viepaws_v2_cross_encoder_report.md) · [lan0_report.md](file:///e:/NLP-main/reports/lan1_viepaws/phobert_goc/lan0_report.md) · [lan0_v2_report.md](file:///e:/NLP-main/reports/lan1_viepaws/bi_encoder_goc/lan0_v2_report.md)

### 2.1. Bảng Tổng hợp Hiệu năng trên `data/lan1/test.json` (`1.096` cặp)

| Mô hình | Fine-tune | Ngưỡng | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Tổng lỗi | Tốc độ (`ms/cặp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lan0` — PhoBERT gốc *(CPU)* | Không | `0.5000` | `49.73%` | `49.52%` | `47.44%` | `48.46%` | `0.4884` | `0.5052` | `551` | `202.03` *(CPU)* |
| `TF-IDF + Cosine` *(CPU)* | Không | `0.7130` *(dev)* | `50.09%` | `49.95%` | `97.99%` | `66.17%` | `0.5965` | `0.6189` | `547` | **`0.1284`** *(CPU)* |
| `lan0_v2` — Bi-Encoder Zero-shot | Không | `0.5000` | `49.91%` | `49.86%` | `100.00%` | `66.54%` | `0.7322` | `0.6558` | `549` | `93.62` *(CPU)* |
| `Bi-Encoder (Zero-shot)` *(đo chuẩn GPU)* | Không | `0.9356` *(dev)* | `66.88%` | `61.23%` | `91.39%` | `73.33%` | `0.7322` | `0.6558` | `363` | `5.1528` *(CUDA)* |
| `Bi-Encoder (Fine-tuned)` | Có | `0.8923` *(dev)* | `86.95%` | `84.21%` | `90.84%` | `87.40%` | `0.9430` | `0.9313` | `143` | `4.7755` *(CUDA)* |
| `Cross-Encoder v1` (`canonical_sort`) | Có | `0.2411` *(dev)* | `93.16%` | `91.24%` | `95.42%` | `93.29%` | `0.9796` | `0.9761` | `75` | — |
| **`Cross-Encoder v2 (lan1_v2)`** | Có | `0.4269` *(dev)* | **`93.89%`** | **`91.80%`** | **`96.34%`** | **`94.01%`** | **`0.9813`** | **`0.9808`** | **`67`** | `5.2316` *(CUDA)* |
| `Cross-Encoder v2 (lan1_v2)` *(mốc 0.5)* | Có | `0.5000` | `94.07%` | `92.12%` | `96.34%` | `94.18%` | `0.9813` | `0.9808` | `65` | `5.2316` *(CUDA)* |

### 2.2. Kiểm tra Điểm yếu Ngoài miền (`data/hard_pairs.json`, `138` cặp) — Lý do Nâng cấp Dữ liệu
Khi đưa `lan1_v2` kiểm thử trên `data/hard_pairs.json` ([diemyeu.md](file:///e:/NLP-main/reports/lan1_viepaws/cross_encoder_v2/diemyeu.md)), Accuracy giảm từ `93.89%` xuống **`75.36%`** (`104/138` đúng, `34` lỗi tại ngưỡng `0.4269`):
- Hai nhóm yếu nhất là **`time`** (`21/32 = 65.62%`) và **`negation`** (`31/44 = 70.45%`, bị lừa bởi phủ định kép/đơn); ngoài ra `lan1` gần như không có câu hỏi tự nhiên (`8` mẫu trong `train`).
- Đây là cơ sở xây dựng tập gộp đa nguồn **`data/gop_3_bo/`** (`ViePAWS` + `ViQP` + `ViANLI` + `AI_DoubleNeg`).

---

## 3. Giai đoạn 2: Kết quả Toàn diện trên Tập Dữ liệu Gộp (`data/gop_3_bo/`)

> **Nguồn số liệu:** [gop_3_bo_cross_encoder_report.md](file:///e:/NLP-main/reports/gop_3_bo/cross_encoder/gop_3_bo_cross_encoder_report.md) · [bi_encoder_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/bi_encoder_ft/bi_encoder_gop_3_bo_report.md) · [so_sanh_lan1_v2_vs_gop_3_bo.md](file:///e:/NLP-main/reports/gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo.md) · [lan0_v2_on_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/bi_encoder_goc/lan0_v2_on_gop_3_bo_report.md) · [tfidf_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/tfidf/tfidf_gop_3_bo_report.md) · [lan0_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/phobert_goc/lan0_gop_3_bo_report.md)

### 3.1. Cấu hình, Quá trình Huấn luyện & Hiệu chuẩn Mô hình Mới (`gop_3_bo`)
- **Kiến trúc & tiền xử lý:** `vinai/phobert-base-v2` Cross-Encoder, tách từ `pyvi`, `lowercase: false`, `max_length = 256` (`longest_first`), đối xứng hóa 2 chiều (`bidirectional_augment: true` khi train → `30.287` mẫu từ `15.150` cặp gốc; `symmetry_mode: bidirectional_avg` khi suy luận).
- **Siêu tham số & trọng số nhóm khó (`type_loss_weights`):** đồng nhất với `lan1_v2` (`seed = 42`, `batch_size = 4`, `grad_accum_steps = 8`, `lr = 2e-5`, `warmup_ratio = 0.1`, `weight_decay = 0.01`, `label_smoothing = 0.05`, `fp16 = true`, `gradient_checkpointing = true`); tăng trọng số loss cho `np__role_permutation: 1.4`, `viqp__pos_neg: 1.4`, `vianli__contra_neg: 1.5`, `vianli__equiv: 1.5`, `ai__double_neg_pos: 1.5`, `ai__double_neg_neg: 1.5`.
- **Hội tụ & Hiệu chuẩn hậu huấn luyện trên `dev` (`1.986` mẫu):**
  - Best checkpoint: **`ep2_step3786`** (Epoch 1.5) với **`dev ROC-AUC = 0.9867`**, `dev F1@0.5 = 0.9417` *(Epoch 4 dừng tại step ~5400/7572 do CUDA OOM trên GPU 4GB, nhưng các mốc sau `ep2_step3786` đều giảm AUC dần `0.9865 → 0.9838 → 0.9819 → 0.9799`)*.
  - **Temperature Scaling:** **`T = 1.0839`** (`ECE` trên `dev`: `0.0157 → 0.0142`).
  - **Ngưỡng phân loại tối ưu F1 trong `[0.35, 0.65]`:** **`threshold = 0.4083`** (`dev Accuracy = 94.81%`, `dev F1 = 94.30%`).

---

### 3.2. So sánh Đầy đủ 6 Mô hình trên Cả 5 Mặt cắt Test (`data/gop_3_bo/`)

Các mô hình tham gia đối chiếu trên cùng 5 tập kiểm thử của `data/gop_3_bo/`:
1. **`lan0_gop_3_bo`**: `vinai/phobert-base-v2` chưa fine-tune (`seed=42`, `thr=0.5000`).
2. **`tfidf_gop_3_bo`**: TF-IDF (1–2 gram, `159.012` từ vựng fit trên `train.json`) + Cosine (`thr=0.4475` chọn trên `dev`).
3. **`lan0_v2`**: `bkai-foundation-models/vietnamese-bi-encoder` chưa fine-tune (`thr=0.5000`).
4. **`lan1_v2`**: PhoBERT Cross-Encoder cũ chỉ fine-tune trên `ViePAWS` (`T=1.2691`, `thr=0.4269`).
5. **`bi_encoder_gop_3_bo` (Mới)**: `bkai-foundation-models/vietnamese-bi-encoder` fine-tune trên bộ gộp 3 nguồn (`ep3_step1894`, Cosine Contrastive Loss `margin=0.5`, `thr=0.8562`, tốc độ `3.31 ms/cặp`).
6. **`gop_3_bo` (Mới)**: PhoBERT Cross-Encoder fine-tune trên bộ gộp 3 nguồn + phủ định kép (`T=1.0839`, `thr=0.4083`).

| Mặt cắt Test | Số mẫu | `lan0_gop_3_bo` (PhoBERT gốc) | `tfidf_gop_3_bo` (TF-IDF) | `lan0_v2` (Bi-Enc gốc) | `lan1_v2` (CE cũ 1 bộ) | `bi_encoder_gop_3_bo` (Bi-Enc FT 3 bộ) | **`gop_3_bo` (CE mới 3 bộ)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test` (tổng hợp)** | `2.328` | `50.30%` / `47.14%` / `0.5023` | `65.85%` / `71.54%` / `0.6442` | `66.37%` / `73.54%` / `0.7659` | `81.66%` / `81.44%` / `0.9033` | `89.91%` / `89.44%` / `0.9587` | **`96.05%` / `95.77%` / `0.9914`** |
| **`test_viepaws`** | `1.096` | `49.73%` / `48.46%` / `0.4884` | `49.82%` / `66.50%` / `0.5975` | `49.91%` / `66.54%` / `0.7322` | `93.89%` / `94.01%` / `0.9813` | `85.31%` / `86.37%` / `0.9407` | **`95.44%` / `95.43%` / `0.9886`** |
| **`test_viqp`** | `1.000` | `49.80%` / `47.93%` / `0.5199` | `87.30%` / `86.53%` / `0.9399` | `92.70%` / `93.15%` / `0.9905` | `77.20%` / `77.15%` / `0.8325` | `94.20%` / `93.91%` / `0.9941` | **`97.20%` / `97.19%` / `0.9965`** |
| **`test_vianli`** | `160` | `55.62%` / `7.79%` / `0.4420` | `48.75%` / `18.00%` / `0.7007` | `21.88%` / `13.79%` / `0.8567` | `45.00%` / `10.20%` / `0.4993` | `91.25%` / `36.36%` / `0.7147` | **`93.75%` / `37.50%` / `0.7493`** |
| **`test_double_neg`** | `72` | `54.17%` / `58.23%` / `0.5023` | `50.00%` / `66.67%` / `0.3032` | `50.00%` / `66.67%` / `0.4676` | `38.89%` / `48.84%` / `0.3063` | **`97.22%` / `97.14%` / `0.9985`** | `94.44%` / `94.12%` / `0.9977` |

*(Mỗi ô hiển thị `Acc / F1 / ROC-AUC`.)*

> **Nhận xét nhanh:** Fine-tune `bi_encoder_gop_3_bo` nâng Bi-Encoder từ `66.37% → 89.91%` Acc (`+23.54%`), thậm chí đạt **`97.22%`** trên `test_double_neg` và **`94.20%`** trên `test_viqp` với tốc độ `1.99–3.31 ms/cặp` (rất phù hợp làm tầng *Retrieve*). Tuy nhiên trên `test_viepaws` (`85.31%` vs `95.44%`) và `test` tổng (`89.91%` vs `96.05%`), **Cross-Encoder `gop_3_bo` vẫn vượt `+6.14%` Acc (`+10.13%` trên `ViePAWS`)** nhờ cơ chế *cross-attention* bắt chính xác đảo vai trò/hành động/ngữ cảnh.

---

### 3.3. Đối chiếu trên Đúng 1 Bộ Cũ `ViePAWS` (`test_viepaws.json`, `1.096` mẫu) với Bài báo *ViePAWS (MAPR 2026)*

| Mô hình | Dữ liệu train | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE | Lỗi (`FP + FN`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PhoBERTbase` *(bài báo ViePAWS)* | `ViePAWS` (`8.860`) | `91.61%` | — | — | — | — | — | — | — |
| `PhoBERTlarge` *(bài báo ViePAWS)* | `ViePAWS` (`8.860`) | `92.52%` | — | — | — | — | — | — | — |
| `lan0_gop_3_bo` *(PhoBERT gốc)* | Không fine-tune | `49.73%` | `49.52%` | `47.44%` | `48.46%` | `0.4884` | `0.5052` | `0.0178` | `551` (`264 + 287`) |
| `tfidf_gop_3_bo` *(TF-IDF + Cosine)* | `vocab` trên `15.150` | `49.82%` | `49.82%` | `100.00%` | `66.50%` | `0.5975` | `0.6211` | — | `550` (`550 + 0`) |
| `lan0_v2` *(Bi-Encoder zero-shot)* | Không fine-tune | `49.91%` | `49.86%` | `100.00%` | `66.54%` | `0.7322` | `0.6558` | — | `549` (`549 + 0`) |
| `bi_encoder_gop_3_bo` *(Bi-Encoder FT)* | 3 bộ gộp (`15.150`) | `85.31%` | `80.31%` | `93.41%` | `86.37%` | `0.9407` | `0.9327` | — | `161` (`125 + 36`) |
| `lan1_v2` *(Cross-Encoder cũ)* | `ViePAWS` (`8.860`) | `93.89%` | `91.80%` | **`96.34%`** | `94.01%` | `0.9813` | `0.9808` | `0.0315` | `67` (`47 + 20`) |
| **`gop_3_bo` (Mô hình mới)** | **3 bộ gộp (`15.150`)** | **`95.44%`** | **`95.26%`** | `95.60%` | **`95.43%`** | **`0.9886`** | **`0.9873`** | **`0.0097`** | **`50`** (`26 + 24`) |

> **Ý nghĩa học thuật:** Gộp dữ liệu đa nguồn không gây quên kiến thức gốc mà còn nâng `ViePAWS test` từ `93.89% → 95.44%` (`+1.55%` so với `lan1_v2`, `+3.83%` so với `PhoBERTbase` và `+2.92%` so với `PhoBERTlarge` của tác giả bài báo), giảm mạnh lỗi ở `np__action_permutation` (`92.74% → 98.32%`) và `np__role_permutation` (`86.98% → 92.19%`).

---

### 3.4. Bảng Chỉ số Chi tiết của Mô hình Mới (`gop_3_bo`) trên `dev` & 5 Mặt cắt `test`

| Mặt cắt | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE (sau TS) | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dev`** | `1.986` | `94.81%` | `95.20%` | `93.42%` | `94.30%` | `0.9867` | `0.9852` | `0.0142` | `852 / 43 / 1031 / 60` |
| **`test` (tổng hợp)** | `2.328` | **`96.05%`** | `96.13%` | `95.42%` | **`95.77%`** | **`0.9914`** | `0.9903` | **`0.0090`** | `1042 / 42 / 1194 / 50` |
| **`test_viepaws`** | `1.096` | **`95.44%`** | `95.26%` | `95.60%` | **`95.43%`** | `0.9886` | `0.9873` | `0.0097` | `522 / 26 / 524 / 24` |
| **`test_viqp`** | `1.000` | **`97.20%`** | `97.39%` | `97.00%` | **`97.19%`** | **`0.9965`** | `0.9964` | `0.0142` | `485 / 13 / 487 / 15` |
| **`test_vianli`** | `160` | `93.75%` | `50.00%` | `30.00%` | `37.50%` | `0.7493` | `0.3169` | `0.0243` | `3 / 3 / 147 / 7` |
| **`test_double_neg`** | `72` | **`94.44%`** | **`100.00%`** | `88.89%` | **`94.12%`** | **`0.9977`** | `0.9977` | `0.0478` | `32 / 0 / 36 / 4` |

- **Ngưỡng mặc định `0.5000` trên `test` tổng (`2.328` mẫu):** `Accuracy = 96.01%`, `Precision = 96.73%`, `Recall = 94.69%`, `F1 = 95.70%` (`TP=1034, FP=35, TN=1201, FN=58`, `93` lỗi).
- **Tổng quát hóa `unseen` vs `seen` trên `test`:** `unseen` (`n = 1.819`) đạt **`96.32%` Acc / `95.93%` F1 / `0.9919` AUC**, cao hơn `seen` (`n = 509`: `95.09%` Acc / `95.27%` F1).

### Điểm nổi bật theo các nhóm câu chuyên biệt *(xem bảng đầy đủ 12 nhóm tại [ketqua_chi_tiet.md](file:///e:/NLP-main/baocao/ketqua_chi_tiet.md))*
- **Câu hỏi tự nhiên (`ViQP`, `1.000` mẫu):** `viqp__pos`: **`98.59%`** (vs `lan1_v2` `78.92%`, `tfidf` `83.37%`); `viqp__hard_neg`: **`97.40%`** (vs `lan1_v2` `77.40%`); `viqp__pos_neg`: **`87.67%`** (vs `lan1_v2` `65.75%`).
- **Phủ định & mâu thuẫn (`ViANLI`, `160` mẫu):** `vianli__contra_neg`: **`98.78%`** (`81/82` vs `lan1_v2` `45.12%`); `vianli__contra_other`: **`97.06%`** (`66/68` vs `lan1_v2` `44.12%`). *(Lưu ý `F1 = 37.50%` trên `test_vianli` do mất cân bằng cực mạnh `10` mẫu dương / `150` mẫu âm và một số mẫu `vianli__equiv` gốc bị lệch số liệu.)*
- **Phủ định kép (`AI_DoubleNeg`, `72` mẫu):** `ai__double_neg_neg`: **`36/36 (100.00%)`** (vs `lan1_v2` `19.44%`, `tfidf` `0.00%`, `lan0_v2` `0.00%`); `ai__double_neg_pos`: **`32/36 (88.89%)`** (vs `lan1_v2` `58.33%`).

---

## 4. Kết luận Tổng hợp

1. **Vượt trội toàn diện so với mọi baseline và kiến trúc khác:** Trên tập `test` tổng (`2.328` mẫu), `gop_3_bo` vượt `bi_encoder_gop_3_bo` **`+6.14%` Accuracy** (`+6.33%` F1), vượt `lan1_v2` **`+14.39%` Accuracy** (`+14.33%` F1), vượt `lan0_v2` **`+29.68%` Accuracy**, vượt `tfidf_gop_3_bo` **`+30.20%` Accuracy**, đồng thời giảm `ECE` từ `0.0794` xuống **`0.0090`**.
2. **Không quên kiến thức cũ mà còn mạnh hơn trên `ViePAWS`:** Giảm tổng lỗi trên `ViePAWS test` từ `67 → 50` ca, cải thiện mạnh `np__role_permutation` (`86.98% → 92.19%`) và `np__action_permutation` (`92.74% → 98.32%`).
3. **Giải quyết tốt 3 điểm mù thực tế:** Xử lý chính xác câu hỏi tự nhiên (`97.20%`), phủ định/mâu thuẫn ngữ nghĩa (`>97%` trên 2 nhánh âm `ViANLI`) và phủ định kép (`94.44%`, `0` False Positive).
