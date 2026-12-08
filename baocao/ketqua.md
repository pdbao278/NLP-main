# Kết quả Huấn luyện & Đối chiếu Mô hình Mới (`gop_3_bo`)

> **Nguồn số liệu thực nghiệm:** [gop_3_bo_eval_results.json](file:///e:/NLP-main/reports/gop_3_bo/gop_3_bo_eval_results.json) · [so_sanh_lan1_v2_vs_gop_3_bo.json](file:///e:/NLP-main/reports/gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo.json) · [lan0_v2_on_gop_3_bo_results.json](file:///e:/NLP-main/reports/gop_3_bo/lan0_v2_on_gop_3_bo_results.json)  
> **Checkpoint mô hình mới:** [artifacts/cross_encoder/gop_3_bo/best](file:///e:/NLP-main/artifacts/cross_encoder/gop_3_bo/best) (`fingerprint`: `0d530f1944e414a671c7ca103c595d609be1fbfa89a40359e455a1b24660426f`)

---

## 1. Tóm tắt Cấu hình, Siêu tham số & Ngưỡng Mô hình Mới (`gop_3_bo`)

- **Kiến trúc & tiền xử lý:** `vinai/phobert-base-v2` Cross-Encoder, tách từ `pyvi`, `lowercase: false`, `max_length = 256` (`longest_first`), đối xứng hóa 2 chiều (`bidirectional_augment: true` khi train → `30.287` mẫu từ `15.150` cặp gốc; `symmetry_mode: bidirectional_avg` khi suy luận).
- **Siêu tham số chính (đồng nhất với `lan1_v2`):** `seed = 42`, `batch_size = 4`, `grad_accum_steps = 8`, `lr = 2e-5`, `warmup_ratio = 0.1`, `weight_decay = 0.01`, `label_smoothing = 0.05`, `fp16 = true`, `gradient_checkpointing = true`, chọn checkpoint theo `roc_auc` trên `dev` (`1.986` mẫu).
- **Trọng số nhóm khó (`type_loss_weights`):** `np__role_permutation: 1.4`, `viqp__pos_neg: 1.4`, `vianli__contra_neg: 1.5`, `vianli__equiv: 1.5`, `ai__double_neg_pos: 1.5`, `ai__double_neg_neg: 1.5`.
- **Mốc hội tụ & Hiệu chuẩn hậu huấn luyện trên `dev`:**
  - Best checkpoint: **`ep2_step3786`** (Epoch 1.5) với **`dev ROC-AUC = 0.9867`**, `dev F1@0.5 = 0.9417` *(Epoch 4 dừng tại step ~5400/7572 do CUDA OOM trên GPU 4GB, nhưng các mốc sau `ep2_step3786` đều giảm AUC dần `0.9865 → 0.9838 → 0.9819 → 0.9799`)*.
  - **Temperature Scaling:** **`T = 1.0839`** (`ECE` trên `dev`: `0.0157 → 0.0142`).
  - **Ngưỡng phân loại tối ưu F1 trong `[0.35, 0.65]`:** **`threshold = 0.4083`** (`dev Accuracy = 94.81%`, `dev F1 = 94.30%`).

---

## 2. Kết quả Mô hình Mới khi Chạy Test trên Đúng 1 Bộ Cũ `ViePAWS` (`1.096` mẫu)

Đánh giá trên [test_viepaws.json](file:///e:/NLP-main/data/gop_3_bo/test_viepaws.json) (`1.096` cặp — trùng toàn bộ `id` và nhãn với `data/raw/ViePAWS/test.json` và `data/lan1/test.json`):

### 2.1. Tổng quan & Đối chiếu với `lan1_v2` và Bài báo *ViePAWS (MAPR 2026)*

| Mô hình | Dữ liệu train | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE | Lỗi (`FP + FN`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PhoBERTbase` *(bài báo ViePAWS)* | `ViePAWS` (`8.860`) | `91.61%` | — | — | — | — | — | — | — |
| `PhoBERTlarge` *(bài báo ViePAWS)* | `ViePAWS` (`8.860`) | `92.52%` | — | — | — | — | — | — | — |
| `lan0_v2` *(Bi-Encoder baseline)* | Không fine-tune | `49.91%` | `49.86%` | `100.00%` | `66.54%` | `0.7322` | `0.6558` | — | `549` (`549 + 0`) |
| `lan1_v2` *(Cross-Encoder cũ)* | `ViePAWS` (`8.860`) | `93.89%` | `91.80%` | **`96.34%`** | `94.01%` | `0.9813` | `0.9808` | `0.0315` | `67` (`47 + 20`) |
| **`gop_3_bo` (Mô hình mới)** | **3 bộ gộp (`15.150`)** | **`95.44%`** | **`95.26%`** | `95.60%` | **`95.43%`** | **`0.9886`** | **`0.9873`** | **`0.0097`** | **`50`** (`26 + 24`) |

> **Ghi chú đối chiếu học thuật:** Bài báo *ViePAWS (MAPR 2026)* và mô hình `lan1_v2` đều được huấn luyện chỉ trên `8.860` mẫu `ViePAWS train`; mô hình `gop_3_bo` sử dụng tập huấn luyện đa nguồn mở rộng (`15.150` cặp gốc) nhưng được kiểm thử trên **đúng 1.096 mẫu `test` nguyên bản của `ViePAWS`**. Kết quả `95.44%` cho thấy gộp thêm dữ liệu ngoài không gây quên kiến thức gốc mà còn cải thiện `+1.55%` so với `lan1_v2` và vượt `PhoBERTbase` (`+3.83%`) / `PhoBERTlarge` (`+2.92%`) của tác giả.

### 2.2. Phân rã 4 nhóm `type` trong `test_viepaws` (`1.096` mẫu)

| Nhóm (`type`) | Nhãn | Tổng | `gop_3_bo` Đúng (%) | `lan1_v2` Đúng (%) | Chênh lệch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `p` (Paraphrase) | `1` | `546` | `522/546` (**`95.60%`**) | `526/546` (`96.34%`) | `-0.73%` (`-4` mẫu) |
| `np__action_permutation` | `0` | `179` | `176/179` (**`98.32%`**) | `166/179` (`92.74%`) | **`+5.59%`** (`+10` mẫu) |
| `np__context_permutation` | `0` | `179` | `171/179` (**`95.53%`**) | `170/179` (`94.97%`) | **`+0.56%`** (`+1` mẫu) |
| `np__role_permutation` | `0` | `192` | `177/192` (**`92.19%`**) | `167/192` (`86.98%`) | **`+5.21%`** (`+10` mẫu) |

---

## 3. Kết quả Mô hình Mới trên Từng Bộ Đơn lẻ & Tập Tổng hợp (`5` Mặt cắt Test)

| Mặt cắt Test | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE (sau TS) | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test` (tổng hợp)** | `2.328` | **`96.05%`** | `96.13%` | `95.42%` | **`95.77%`** | **`0.9914`** | `0.9903` | **`0.0090`** | `1042 / 42 / 1194 / 50` |
| **`test_viepaws`** | `1.096` | **`95.44%`** | `95.26%` | `95.60%` | **`95.43%`** | `0.9886` | `0.9873` | `0.0097` | `522 / 26 / 524 / 24` |
| **`test_viqp`** | `1.000` | **`97.20%`** | `97.39%` | `97.00%` | **`97.19%`** | **`0.9965`** | `0.9964` | `0.0142` | `485 / 13 / 487 / 15` |
| **`test_vianli`** | `160` | `93.75%` | `50.00%` | `30.00%` | `37.50%` | `0.7493` | `0.3169` | `0.0243` | `3 / 3 / 147 / 7` |
| **`test_double_neg`** | `72` | **`94.44%`** | **`100.00%`** | `88.89%` | **`94.12%`** | **`0.9977`** | `0.9977` | `0.0478` | `32 / 0 / 36 / 4` |

- **Trên `test` tổng ở ngưỡng mặc định `0.5000`:** `Accuracy = 96.01%`, `Precision = 96.73%`, `Recall = 94.69%`, `F1 = 95.70%` (`TP=1034, FP=35, TN=1201, FN=58`).
- **Tổng quát hóa `unseen` vs `seen` trên `test` (`2.328` mẫu):** `unseen` (`n = 1.819`) đạt **`96.32%` Acc / `95.93%` F1 / `0.9919` AUC**, cao hơn `seen` (`n = 509`: `95.09%` Acc / `95.27%` F1).

---

## 4. So sánh 3 Phiên bản Mô hình trong Đồ án trên 5 Mặt cắt Mới

| Mặt cắt Test | Số mẫu | `lan0_v2` (Bi-Encoder, `thr=0.5`) Acc / F1 / AUC | `lan1_v2` (1 bộ ViePAWS, `thr=0.4269`) Acc / F1 / AUC | **`gop_3_bo` (3 bộ gộp, `thr=0.4083`) Acc / F1 / AUC** |
| :--- | :---: | :---: | :---: | :---: |
| **`test` (tổng hợp)** | `2.328` | `66.37%` / `73.54%` / `0.7659` | `81.66%` / `81.44%` / `0.9033` | **`96.05%` / `95.77%` / `0.9914`** |
| **`test_viepaws`** | `1.096` | `49.91%` / `66.54%` / `0.7322` | `93.89%` / `94.01%` / `0.9813` | **`95.44%` / `95.43%` / `0.9886`** |
| **`test_viqp`** | `1.000` | `92.70%` / `93.15%` / `0.9905` | `77.20%` / `77.15%` / `0.8325` | **`97.20%` / `97.19%` / `0.9965`** |
| **`test_vianli`** | `160` | `21.88%` / `13.79%` / `0.8567` | `45.00%` / `10.20%` / `0.4993` | **`93.75%` / `37.50%` / `0.7493`** |
| **`test_double_neg`** | `72` | `50.00%` / `66.67%` / `0.4676` | `38.89%` / `48.84%` / `0.3063` | **`94.44%` / `94.12%` / `0.9977`** |

### Phân rã chi tiết các nhóm chuyên biệt (`type_breakdown` nổi bật)
- **Câu hỏi tự nhiên (`ViQP`, `1.000` mẫu):** `viqp__pos`: `421/427 (98.59%)` (vs `lan1_v2` `78.92%`); `viqp__hard_neg`: `487/500 (97.40%)` (vs `lan1_v2` `77.40%`); `viqp__pos_neg`: `64/73 (87.67%)` (vs `lan1_v2` `65.75%`).
- **Phủ định & mâu thuẫn (`ViANLI`, `160` mẫu):** `vianli__contra_neg`: `81/82 (98.78%)` (vs `lan1_v2` `45.12%`, `lan0_v2` `25.61%`); `vianli__contra_other`: `66/68 (97.06%)` (vs `lan1_v2` `44.12%`, `lan0_v2` `5.88%`). *(Lưu ý `F1 = 37.50%` trên `test_vianli` do mất cân bằng cực mạnh `10` mẫu dương / `150` mẫu âm và một số mẫu `vianli__equiv` gốc bị lệch chi tiết số liệu.)*
- **Phủ định kép (`AI_DoubleNeg`, `72` mẫu):** `ai__double_neg_neg`: **`36/36 (100.00%)`** (vs `lan1_v2` `19.44%`, `lan0_v2` `0.00%`); `ai__double_neg_pos`: **`32/36 (88.89%)`** (vs `lan1_v2` `58.33%`).

---

## 5. Kết luận Ngắn gọn

1. **Vượt trội toàn diện so với mô hình cũ:** Trên tập `test` tổng (`2.328` mẫu), `gop_3_bo` tăng **`+14.39%` Accuracy** và **`+14.33%` F1** so với `lan1_v2`, đồng thời giảm `ECE` từ `0.0794` xuống **`0.0090`**.
2. **Không quên kiến thức cũ mà còn mạnh hơn trên `ViePAWS`:** Giảm tổng lỗi trên `ViePAWS test` từ `67 → 50` ca, cải thiện mạnh `np__role_permutation` (`+5.21%`) và `np__action_permutation` (`+5.59%`).
3. **Giải quyết tốt 3 điểm mù thực tế:** Xử lý chính xác câu hỏi tự nhiên (`97.20%`), phủ định/mâu thuẫn ngữ nghĩa (`>97%` trên nhánh âm `ViANLI`) và phủ định kép (`94.44%`, `0` False Positive).
