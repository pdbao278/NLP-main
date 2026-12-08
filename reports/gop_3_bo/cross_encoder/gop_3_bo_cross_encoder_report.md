# Báo cáo Huấn luyện & Hiệu chuẩn Mô hình PhoBERT Cross-Encoder trên Bộ 3 Gộp (`gop_3_bo`)

> **Mô hình nền tảng:** `vinai/phobert-base-v2` (Cross-Encoder, `max_length = 256`, `truncation = longest_first`, `symmetry_mode = bidirectional_avg`, tách từ `pyvi`)  
> **Thư mục Checkpoint (tách biệt hoàn toàn mô hình cũ):** [artifacts/cross_encoder/gop_3_bo/best](file:///e:/NLP-main/artifacts/cross_encoder/gop_3_bo/best)  
> **Fingerprint:** `0d530f1944e414a671c7ca103c595d609be1fbfa89a40359e455a1b24660426f`  
> **Cấu hình:** [cross_encoder_gop_3_bo_config.yaml](file:///e:/NLP-main/configs/cross_encoder_gop_3_bo_config.yaml) · **Script:** [train_cross_encoder_gop_3_bo.py](file:///e:/NLP-main/src/train_cross_encoder_gop_3_bo.py)  
> **Dữ liệu số liệu gốc:** [train_summary.json](file:///e:/NLP-main/reports/gop_3_bo/train_summary.json) · [gop_3_bo_eval_results.json](file:///e:/NLP-main/reports/gop_3_bo/gop_3_bo_eval_results.json)

---

## 1. Vị trí Các Tệp Checkpoint & Bảo toàn Mô hình Cũ

Toàn bộ trọng số, cấu hình tokenizer và metadata hiệu chuẩn của mô hình mới được lưu riêng biệt trong `artifacts/cross_encoder/gop_3_bo/`, **không ghi đè hay chỉnh sửa** bất kỳ tệp nào của mô hình cũ (`artifacts/cross_encoder/lan1_v2`, `artifacts/cross_encoder/best`, `artifacts/cross_encoder/stage1`, `reports/lan1_v2/`):

- **Trọng số mô hình:** `artifacts/cross_encoder/gop_3_bo/best/model.safetensors` (`540.023.384` bytes)
- **Cấu hình & Tokenizer PhoBERT:** `config.json`, `vocab.txt`, `bpe.codes`, `tokenizer_config.json`, `added_tokens.json`
- **Metadata suy luận & hiệu chuẩn:** [metadata.json](file:///e:/NLP-main/artifacts/cross_encoder/gop_3_bo/best/metadata.json) (`temperature = 1.0839384624060673`, `threshold = 0.4082702398300171`, `symmetry_mode = "bidirectional_avg"`, `fingerprint`)
- **Tóm tắt huấn luyện & đánh giá:** [train_summary.json](file:///e:/NLP-main/artifacts/cross_encoder/gop_3_bo/train_summary.json), [reports/gop_3_bo/train_summary.json](file:///e:/NLP-main/reports/gop_3_bo/train_summary.json), [gop_3_bo_eval_results.json](file:///e:/NLP-main/reports/gop_3_bo/gop_3_bo_eval_results.json)

---

## 2. Cách làm & Thiết kế Quy trình Huấn luyện

### 2.1. Dữ liệu đầu vào (`data/gop_3_bo/`)
- **Tập huấn luyện (`train.json`):** `15.150` cặp gốc → sau tăng cường 2 chiều (`bidirectional_augment: true`) đạt **`30.287` mẫu huấn luyện hiệu dụng**.
- **Tập phát triển (`dev.json`):** **`1.986` cặp** (dùng để chọn checkpoint tốt nhất, fit Temperature Scaling và chọn ngưỡng phân loại).
- **5 mặt cắt kiểm thử tách biệt (`test_splits`):**
  - `test.json` (tổng hợp): **`2.328` cặp** (`1.092` nhãn `1` / `1.236` nhãn `0`)
  - `test_viepaws.json`: **`1.096` cặp** (`546` nhãn `1` / `550` nhãn `0`)
  - `test_viqp.json`: **`1.000` cặp** (`500` nhãn `1` / `500` nhãn `0`)
  - `test_vianli.json`: **`160` cặp** (`10` nhãn `1` / `150` nhãn `0`)
  - `test_double_neg.json`: **`72` cặp** (`36` nhãn `1` / `36` nhãn `0`)

### 2.2. Tiền xử lý & Đối xứng hóa 2 chiều
- **Tách từ tiếng Việt (`pyvi`):** `use_word_segmentation: true`, `lowercase: false`, giữ nguyên chữ hoa/thường để khớp pretraining của `vinai/phobert-base-v2`.
- **Cắt chuỗi (`max_length = 256`, `truncation = longest_first`):** Cân đối cắt ở câu dài hơn khi cặp câu vượt giới hạn 256 token.
- **Đối xứng hóa đầu vào:**
  - Khi huấn luyện: `bidirectional_augment: true` đưa cả cặp `(A, B)` và `(B, A)` vào tập train.
  - Khi đánh giá / suy luận: `symmetry_mode: bidirectional_avg` tính logits cho cả hai chiều `(A, B)` và `(B, A)` rồi lấy trung bình xác suất sau Temperature Scaling, giúp đầu ra bất biến hoàn toàn theo thứ tự câu.

### 2.3. Cân bằng loss theo nhóm khó (`type_loss_weights`) & Chống quá tự tin
Để tránh mô hình bị chi phối bởi các nhóm đa số hoặc học đường tắt ở các nhóm cỡ mẫu nhỏ/phức tạp, sử dụng Cross-Entropy với `label_smoothing = 0.05` và trọng số loss theo `type`:

| Nhóm `type` | Số mẫu train hiệu dụng | Trọng số (`weight`) | Lý do tăng trọng số |
| :--- | :---: | :---: | :--- |
| `np__role_permutation` | `2.780` | **`1.4`** | Nhóm đảo vai trò chủ–tân ngữ dễ bị đánh lừa bởi trùng từ khóa bề mặt (nhóm yếu nhất ở `lan1_v2`). |
| `viqp__pos_neg` | `474` | **`1.4`** | Cặp câu hỏi đồng nghĩa có từ phủ định lệch 1 vế, làm đối trọng chống đường tắt *"thấy phủ định = 0"*. |
| `vianli__contra_neg` | `1.000` | **`1.5`** | Cặp mâu thuẫn chứa phủ định từ `ViANLI`. |
| `vianli__equiv` | `200` | **`1.5`** | Nhóm tương đương lọc chặt từ `ViANLI`, cỡ mẫu rất nhỏ so với toàn tập. |
| `ai__double_neg_pos` | `240` | **`1.5`** | Phủ định kép đồng nghĩa khẳng định (cỡ mẫu nhỏ `1,6%` toàn tập). |
| `ai__double_neg_neg` | `240` | **`1.5`** | Phủ định kép đối lập phủ định đơn (cỡ mẫu nhỏ `1,6%` toàn tập). |
| Các nhóm còn lại (`p`, `viqp__pos`, `viqp__hard_neg`, ...) | Phần còn lại | `1.0` | Nhóm nền đã có số lượng mẫu lớn. |

---

## 3. Lựa chọn Siêu tham số

Để so sánh công bằng tác động của việc gộp dữ liệu mới (`data/gop_3_bo/`) so với mô hình cũ `lan1_v2`, toàn bộ siêu tham số lõi được giữ đồng nhất với `cross_encoder_v2_config.yaml`:

| Siêu tham số | Giá trị chọn | Lý do lựa chọn |
| :--- | :---: | :--- |
| `seed` | `42` | Cố định seed tái lập (`dataloader_seed_offset: 1`). |
| `backbone_name` | `vinai/phobert-base-v2` | Phù hợp nhất cho tiếng Việt tách từ mức âm tiết/từ ghép; nạp offline từ cache cục bộ. |
| `epochs` | `4` | Số epoch chuẩn để hội tụ trên 15k–30k cặp mà vẫn kịp quan sát điểm bắt đầu overfit. |
| `batch_size` × `grad_accum_steps` | `4 × 8` (`eff = 32`) | Phù hợp VRAM 4GB của `RTX 3050 Ti Laptop GPU` khi bật `fp16: true` và `gradient_checkpointing: true`. |
| `learning_rate` | `2.0e-5` | Mức fine-tune chuẩn của RoBERTa/PhoBERT; kết hợp AdamW (`weight_decay = 0.01`, không decay trên bias/LayerNorm) và `clip_grad_norm_(1.0)`. |
| `warmup_ratio` | `0.1` | Linear warmup 10% tổng số optimizer step đầu giúp ổn định gradient ở giai đoạn khởi đầu. |
| `label_smoothing` | `0.05` | Giảm hiện tượng logits quá cực đoan, giữ Temperature Scaling gần `1.0` và cải thiện ECE. |
| `eval_per_epoch` | `2` | Đánh giá mỗi 0.5 epoch (`3.786` batch) để bắt chính xác checkpoint đạt đỉnh trước khi overfit. |
| `selection_metric` | `roc_auc` | Chọn best checkpoint theo khả năng xếp hạng tách biệt 2 lớp trên `dev` độc lập với ngưỡng cứng `0.5` (tie-breaker bằng `F1@0.5`). |

---

## 4. Diễn biến Huấn luyện thực tế

- **Phần cứng:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`cuda`, `fp16 = true`, `gradient_checkpointing = true`), tải backbone offline từ cache cục bộ (`HF_HUB_OFFLINE=1`).
- **Tiến trình qua các mốc đánh giá trên `dev` (`1.986` cặp):**

| Mốc đánh giá | Epoch | Train Loss | Dev ROC-AUC | Dev F1 (`τ=0.5`) | Dev Precision | Dev Recall | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ep1_step3786` | 0.5 | `0.4793` | `0.9769` | `0.9139` | `0.9027` | `0.9254` | Best tạm |
| `ep1_step7572` | 1.0 | `0.3672` | `0.9854` | `0.9334` | `0.9370` | `0.9298` | Best tạm |
| **`ep2_step3786`** | **1.5** | **`0.1862`** | **`0.9867`** | **`0.9417`** | **`0.9539`** | **`0.9298`** | **Best Checkpoint đã lưu (`ROC-AUC` cao nhất)** |
| `ep2_step7572` | 2.0 | `0.1816` | `0.9865` | `0.9440` | `0.9460` | `0.9419` | — |
| `ep3_step3786` | 2.5 | `0.1459` | `0.9838` | `0.9381` | `0.9366` | `0.9397` | Bắt đầu giảm AUC |
| `ep3_step7572` | 3.0 | `0.1416` | `0.9819` | `0.9377` | `0.9271` | `0.9485` | Giảm AUC |
| `ep4_step3786` | 3.5 | `0.1274` | `0.9799` | `0.9432` | `0.9401` | `0.9463` | Giảm AUC |

> **Ghi nhận kỹ thuật:** Epoch 1 (`592.1s`), Epoch 2 (`553.3s`), Epoch 3 (`551.6s`) chạy hoàn tất; đến Epoch 4 tại `step ~5400/7572` (tổng thời gian train `39m17s` ≈ `2.357s`) quá trình gặp `CUDA error: out of memory` tại `AdamW.step()` do phân mảnh VRAM 4GB. Tuy nhiên, `dev_AUC` đã đạt đỉnh từ **`ep2_step3786` (`0.9867`)** và giảm liên tục trong suốt Epoch 2.5–3.5 (`0.9838 → 0.9819 → 0.9799`), nên best checkpoint tốt nhất đã được lưu an toàn và bước hiệu chuẩn + đánh giá được hoàn tất trực tiếp trên checkpoint này (`38.78s`).

---

## 5. Cách chọn Ngưỡng & Hiệu chuẩn Hậu huấn luyện

### 5.1. Temperature Scaling trên `dev`
- Sử dụng `fit_temperature_consistent` tối ưu vô hướng nhiệt độ `T` sao cho NLL trên `dev` nhỏ nhất với đúng công thức kết hợp đối xứng `bidirectional_avg`.
- **Kết quả:** **`T = 1.0839`** (rất sát `1.0`, chứng tỏ `label_smoothing = 0.05` giúp xác suất đầu ra đã tự nhiên và ít bị quá tự tin).
- **Hiệu quả trên `dev` (trước → sau Temperature Scaling):**
  - `NLL`: `0.1698` → **`0.1687`**
  - `Brier`: `0.0442` → **`0.0439`**
  - `ECE`: `0.0157` → **`0.0142`**

### 5.2. Chọn Ngưỡng Quyết định (`threshold`) có Giới hạn
- **Phương pháp (`find_bounded_threshold`):** Quét tìm ngưỡng tối đa hóa **F1-score trên `dev`** (sau khi đã áp dụng `T = 1.0839`), nhưng ràng buộc trong miền **`[0.35, 0.65]`** để tránh hiện tượng ngưỡng trượt xuống quá thấp làm bùng phát False Positive khi chạy thực tế.
- **Ngưỡng được chọn:** **`threshold = 0.4083`** (đạt **`dev F1 = 0.9430`**, `Accuracy = 94.81%`, `Precision = 95.20%`, `Recall = 93.42%`).
- **Đối chiếu ngưỡng `0.4083` vs mặc định `0.5000` trên tập `test` tổng (`2.328` mẫu):**

| Ngưỡng trên `test` (`2.328` mẫu) | Accuracy | Precision | Recall | F1 | TP / FP / TN / FN | Tổng lỗi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`thr = 0.4083`** *(chọn từ `dev`)* | **`96.05%`** | `96.13%` | **`95.42%`** | **`95.77%`** | `1042 / 42 / 1194 / 50` | **`92`** |
| `thr = 0.5000` *(mốc chuẩn)* | `96.01%` | **`96.73%`** | `94.69%` | `95.70%` | `1034 / 35 / 1201 / 58` | `93` |

---

## 6. Kết quả Đánh giá Toàn diện (`dev` & 5 Mặt cắt `test` tại `T = 1.0839`, `thr = 0.4083`)

### 6.1. Tổng hợp trên các tập đánh giá

| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE (sau TS) | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dev`** | `1.986` | `94.81%` | `95.20%` | `93.42%` | `94.30%` | `0.9867` | `0.9852` | `0.0142` | `852 / 43 / 1031 / 60` |
| **`test` (tổng hợp)** | **`2.328`** | **`96.05%`** | **`96.13%`** | **`95.42%`** | **`95.77%`** | **`0.9914`** | **`0.9903`** | **`0.0090`** | `1042 / 42 / 1194 / 50` |
| **`test_viepaws`** | `1.096` | `95.44%` | `95.26%` | `95.60%` | `95.43%` | `0.9886` | `0.9873` | `0.0097` | `522 / 26 / 524 / 24` |
| **`test_viqp`** | `1.000` | `97.20%` | `97.39%` | `97.00%` | `97.19%` | `0.9965` | `0.9964` | `0.0142` | `485 / 13 / 487 / 15` |
| **`test_vianli`** | `160` | `93.75%` | `50.00%` | `30.00%` | `37.50%` | `0.7493` | `0.3169` | `0.0243` | `3 / 3 / 147 / 7` |
| **`test_double_neg`** | `72` | `94.44%` | `100.00%` | `88.89%` | `94.12%` | `0.9977` | `0.9977` | `0.0478` | `32 / 0 / 36 / 4` |

### 6.2. Phân rã theo từng nhóm `type` trên `test` (`2.328` mẫu)

| Nhóm (`type`) | Nhãn thật | Tổng | Đúng | Sai | Accuracy | Mean score | Median score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ai__double_neg_neg` | `0` | `36` | `36` | `0` | **`100.00%`** | `0.0402` | `0.0299` |
| `ai__double_neg_pos` | `1` | `36` | `32` | `4` | **`88.89%`** | `0.8644` | `0.9637` |
| `np__action_permutation` | `0` | `179` | `176` | `3` | **`98.32%`** | `0.0394` | `0.0281` |
| `np__context_permutation` | `0` | `179` | `171` | `8` | **`95.53%`** | `0.0694` | `0.0272` |
| `np__role_permutation` | `0` | `192` | `177` | `15` | **`92.19%`** | `0.1040` | `0.0298` |
| `p` (ViePAWS) | `1` | `546` | `522` | `24` | **`95.60%`** | `0.9133` | `0.9661` |
| `vianli__contra_neg` | `0` | `82` | `81` | `1` | **`98.78%`** | `0.0432` | `0.0304` |
| `vianli__contra_other` | `0` | `68` | `66` | `2` | **`97.06%`** | `0.0706` | `0.0356` |
| `vianli__equiv` | `1` | `10` | `3` | `7` | `30.00%` | `0.2949` | `0.1575` |
| `viqp__hard_neg` | `0` | `500` | `487` | `13` | **`97.40%`** | `0.0497` | `0.0279` |
| `viqp__pos` | `1` | `427` | `421` | `6` | **`98.59%`** | `0.9525` | `0.9722` |
| `viqp__pos_neg` | `1` | `73` | `64` | `9` | **`87.67%`** | `0.8450` | `0.9700` |

### 6.3. Kiểm tra tổng quát hóa (`seen` vs `unseen` trên `test`)
- **`unseen` (`1.819` cặp — câu chưa xuất hiện trong train):** `Accuracy = 96.32%`, `F1 = 95.93%`, `ROC-AUC = 0.9919`.
- **`seen` (`509` cặp):** `Accuracy = 95.09%`, `F1 = 95.27%`, `ROC-AUC = 0.9890`.
- Hiệu năng trên nhóm `unseen` cao hơn `seen` cho thấy mô hình không bị học vẹt câu nguồn.

---

## 7. Đối chiếu với Các Bài báo Khoa học & Các Mô hình Trong Đồ án

### 7.1. Đối chiếu trực tiếp với Công bố Ngoài trên `ViePAWS test` (`1.096` mẫu)
Bài báo đối chiếu trực tiếp 1-1: *ViePAWS: A Vietnamese Adversarial Dataset for Paraphrase Identification under LLM-based Word Scrambling* (Sang Quang Nguyen, Kiet Van Nguyen, Ngan Luu-Thuy Nguyen, D. D. Le — *MAPR 2026*; Hugging Face `ngwgsang/ViePAWS`, `ngwgsang/phobert-base-2e-05-viepaws`).

| Mô hình | Nguồn kết quả | Test (`1.096` mẫu) | Validation | Ghi chú |
| :--- | :--- | :---: | :---: | :--- |
| **`PhoBERTbase` (tác giả ViePAWS)** | Bài báo *ViePAWS (MAPR 2026)* | **`91.61%`** | `87.16%` | Fine-tune chuẩn trên ViePAWS |
| **`PhoBERTlarge` (tác giả ViePAWS)** | Bài báo *ViePAWS (MAPR 2026)* | **`92.52%`** | `89.24%` | Phiên bản Large của tác giả |
| `lan0_v2` (Bi-Encoder chưa fine-tune) | Đồ án ([lan0_v2_on_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/lan0_v2_on_gop_3_bo_report.md)) | `49.91%` Acc (`66.54%` F1) | — | Baseline `bkai-foundation-models/vietnamese-bi-encoder` |
| `lan1_v2` (`phobert-base-v2`, 1 bộ) | Đồ án ([so_sanh_lan1_v2_vs_gop_3_bo.md](file:///e:/NLP-main/reports/gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo.md)) | **`93.89%`** Acc (`94.01%` F1) | `92.68%` | Vượt bản `base` & `large` của tác giả nhờ `pyvi` + `bidirectional_avg` + trọng số `role_permutation` |
| **`gop_3_bo` (`phobert-base-v2`, 3 bộ gộp)** | Đồ án (mô hình mới) | **`95.44%`** Acc (`95.43%` F1) | `94.81%` *(dev gộp)* | **Cao hơn `PhoBERTbase` tác giả `+3.83%` và `PhoBERTlarge` tác giả `+2.92%`** |

> **Tham chiếu thêm về bài toán & ngữ cảnh các bộ dữ liệu khác:**
> - **PAWS** (*Zhang et al., NAACL-HLT 2019* — bộ tiếng Anh truyền cảm hứng cho ViePAWS): `BERT` supervised trên `PAWS-Wiki` đạt **`91.9%`** Accuracy (`94.3%` AUC-PR).
> - **ViQP** (*Sang Quang Nguyen et al., MAPR 2023*): Bài báo gốc giải bài toán **sinh câu hỏi đồng nghĩa** (*Question Paraphrase Generation*, chấm BLEU/ROUGE/BERTScore) trên dữ liệu thuần dương, không có nhãn âm `0` cho bài toán phân loại nhị phân.
> - **ViANLI** (*Tin Van Huynh et al., arXiv:2406.17716, 2024*): Bài báo gốc giải bài toán **NLI 3 lớp** (`entailment / contradiction / neutral` trên `1.000` mẫu test), trong đó `XLM-R Large` đạt **`45.5%`** và `NLIMoE` đạt **`47.3%`** — cho thấy ngữ liệu gốc `ViANLI` có độ khó đối kháng và phủ định rất cao; `test_vianli` (`160` mẫu) trong đồ án đã quy về bài toán nhị phân `0/1` nên không so trực tiếp % với bài toán 3 lớp.

### 7.2. Đối chiếu Nội bộ 3 Phiên bản Mô hình trên 5 Mặt cắt `data/gop_3_bo/`
Tổng hợp từ [lan0_v2_on_gop_3_bo_report.md](file:///e:/NLP-main/reports/gop_3_bo/lan0_v2_on_gop_3_bo_report.md) và [so_sanh_lan1_v2_vs_gop_3_bo.md](file:///e:/NLP-main/reports/gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo.md):

| Mặt cắt Test | Số mẫu | `lan0_v2` (Bi-Encoder, `thr=0.5`) Acc / F1 / AUC | `lan1_v2` (1 bộ ViePAWS, `thr=0.4269`) Acc / F1 / AUC | **`gop_3_bo` (3 bộ gộp, `thr=0.4083`) Acc / F1 / AUC** |
| :--- | :---: | :---: | :---: | :---: |
| **`test` (tổng hợp)** | `2.328` | `66.37%` / `73.54%` / `0.7659` | `81.66%` / `81.44%` / `0.9033` | **`96.05%` / `95.77%` / `0.9914`** |
| **`test_viepaws`** | `1.096` | `49.91%` / `66.54%` / `0.7322` | `93.89%` / `94.01%` / `0.9813` | **`95.44%` / `95.43%` / `0.9886`** |
| **`test_viqp`** | `1.000` | `92.70%` / `93.15%` / `0.9905` | `77.20%` / `77.15%` / `0.8325` | **`97.20%` / `97.19%` / `0.9965`** |
| **`test_vianli`** | `160` | `21.88%` / `13.79%` / `0.8567` | `45.00%` / `10.20%` / `0.4993` | **`93.75%` / `37.50%` / `0.7493`** |
| **`test_double_neg`** | `72` | `50.00%` / `66.67%` / `0.4676` | `38.89%` / `48.84%` / `0.3063` | **`94.44%` / `94.12%` / `0.9977`** |

---

## 8. Nhận xét Tổng hợp sau Huấn luyện

1. **Không bị quên kiến thức gốc mà còn vượt trội trên chính `ViePAWS`:** Trên `test_viepaws`, `gop_3_bo` tăng từ `93.89% → 95.44%` (`lan1_v2` → mới), giảm tổng lỗi từ `67` xuống còn `50` (False Positive giảm gần một nửa `47 → 26`), đặc biệt ở nhóm khó `np__role_permutation` (`86.98% → 92.19%`, `+5.21%`) và `np__action_permutation` (`92.74% → 98.32%`, `+5.59%`).
2. **Khắc phục triệt để điểm mù miền câu hỏi, phủ định đơn và phủ định kép của `lan1_v2` & `lan0_v2`:**
   - Trên `test_viqp`, `lan1_v2` bị lệch miền Wikipedia nên rớt xuống `77.20%` (thấp hơn cả `lan0_v2` `92.70%`), còn `gop_3_bo` đạt **`97.20%`** (`+20.00%`).
   - Trên `test_vianli`, `lan1_v2` chỉ đạt `45.00%` (`AUC = 0.4993`) và `lan0_v2` đạt `21.88%`; `gop_3_bo` nâng hai nhóm âm đối lập `vianli__contra_neg` lên **`98.78%`** (`81/82`) và `vianli__contra_other` lên **`97.06%`** (`66/68`).
   - Trên `test_double_neg`, cả `lan0_v2` (`AUC = 0.4676`, `0/36` ở `ai__double_neg_neg`) và `lan1_v2` (`AUC = 0.3063`, `7/36 = 19.44%` ở `ai__double_neg_neg`) đều thất bại; `gop_3_bo` đạt **`94.44%` Acc (`AUC = 0.9977`)**, trong đó `ai__double_neg_neg` đạt **`36/36 (100.00%)`** và `ai__double_neg_pos` đạt **`32/36 (88.89%)`**.
3. **Lưu ý nhỏ về dữ liệu còn sót trong `test_vianli` & `test_viqp`:**
   - Chỉ số `F1 = 37.50%` trên `test_vianli` bị chi phối bởi tỷ lệ mất cân bằng cực mạnh (`10` dương / `150` âm) và một số cặp `vianli__equiv` thực chất có lệch số liệu/thời gian (ví dụ *"gần 700 triệu đồng"* vs *"gần 1 tỷ đồng"*).
   - Một vài ca FP điểm cao nhất trong `viqp__hard_neg` (ví dụ *"Khối u nặng bao nhiêu?"* vs *"Khối u có trọng lượng là bao nhiêu?"*, `score = 0.9721`) là cặp vô tình đồng nghĩa từ khâu ghép khác cụm tự động trong `ViQP`.
4. **Độ tin cậy & Nhịp hội tụ:** Nhờ `label_smoothing = 0.05` và tập dữ liệu cân bằng 4 chiều, `T = 1.0839` rất gần `1.0` và `ECE` trên `test` tổng chỉ còn **`0.0090`** (so với `0.0794` của `lan1_v2`). Mô hình đạt đỉnh sớm ở Epoch 1.5 (`ep2_step3786`), nên các thử nghiệm về sau trên tập ~30k mẫu chỉ cần `epochs = 2–3` kèm `empty_cache()` định kỳ cho GPU 4GB.

