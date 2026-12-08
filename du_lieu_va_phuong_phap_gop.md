# Phân tích 3 Bộ dữ liệu Tiếng Việt, Phương pháp Gộp Cân bằng & Các Bài báo Liên quan

Tài liệu này tổng hợp đầy đủ kết quả khảo sát thực tế **3 bộ dữ liệu tiếng Việt gốc công khai** (`ViePAWS`, `ViQP`, `ViANLI`), trình bày chi tiết **phương pháp gộp và cân bằng 3 bộ dữ liệu** *(không sử dụng `hard_pairs.json` trong huấn luyện)* để huấn luyện và so sánh với mô hình chỉ huấn luyện trên 1 bộ (`lan1_v2`) cho bài toán **Phát hiện Câu trùng lặp / Đồng nghĩa Tiếng Việt** (*Vietnamese Paraphrase / Duplicate Question Detection*), kèm danh mục **13 bài báo khoa học** cùng đề tài và phương pháp tương tự để trích dẫn trong báo cáo đồ án.

---

## Phần I. Khảo sát & Thống kê 3 Bộ dữ liệu Tiếng Việt Gốc

### 1. Vị trí 3 bộ dữ liệu gốc đã tải

| Bộ dữ liệu | Nguồn Hugging Face | Thư mục lưu cục bộ | Các tệp dữ liệu gốc |
| :--- | :--- | :--- | :--- |
| **ViePAWS** | `ngwgsang/ViePAWS` | `data/raw/ViePAWS/` | `train.json`, `dev .json`, `test.json` *(khớp 100% với `data/lan1/`)* |
| **ViQP** | `SCM-LAB/ViQP` | `data/raw/ViQP/` | `ViQP_train.jsonl`, `ViQP_test.jsonl`, `origin.zip` (`ViQP_train.json`, `ViQP_test.json`) |
| **ViANLI** | `uitnlp/ViANLI` | `data/raw/ViANLI/` | `vianli_train.jsonl`, `vianli_dev.jsonl`, `vianli_test.jsonl` |

---

### 2. Tổng quan Số lượng, Cấu trúc nhãn & Ưu/Nhược điểm

| Bộ dữ liệu | Vai trò chính | Số lượng gốc | Cấu trúc nhãn | Ưu điểm | Nhược điểm |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ViePAWS** | Đối kháng trùng mặt chữ (chống đảo vai trò, hành động, ngữ cảnh) | **11.062** cặp (`train`: 8.860, `dev`: 1.106, `test`: 1.096) | Nhị phân `0 / 1` cân bằng (~50/50) + cột `type` (`p`, `np__role/action/context_permutation`) | Chống rất tốt lỗi so khớp từ khóa bề mặt; có sẵn nhãn `0/1` chuẩn để dùng trực tiếp. | Văn phong Wikipedia cứng và dài; gần như không có câu hỏi (`0,1%`); thiếu biến đổi từ vựng tự nhiên và rất ít phủ định lệch 1 vế (`1,4%`). |
| **ViQP** | Câu hỏi đồng nghĩa tự nhiên (thuần nhãn `1`) | **56.068** dòng JSONL — thực chất là **2.907 cụm gốc** (`train`: 2.335 cụm, `test`: 572 cụm) | **Thuần nhãn `1`** (`source`, `target`) | 100% câu hỏi tiếng Việt đa miền, ngắn gọn, từ vựng biến đổi tự nhiên; sát bài toán *Duplicate Question Detection* và cải thiện nhóm `scope`. | **Không có nhãn `0`**; không có tập `dev` sẵn; file `.jsonl` đã bung tổ hợp 2 chiều `(A, B)` & `(B, A)` nên nếu dùng thẳng dễ gây lặp và lệch cụm. |
| **ViANLI** | Đối kháng phủ định & suy luận logic | **10.012** cặp (`train`: 8.012, `dev`: 1.000, `test`: 1.000) | 3 nhãn NLI: `entailment`, `contradiction`, `neutral` | Thiết kế đối kháng qua 5 vòng và 13 chủ đề tin tức; giàu bẫy phủ định, đối lập, so sánh; sạch thiên kiến từ khóa hơn NLI thường. | Không phải nhãn `0/1` gốc; `hypothesis` thường ngắn hơn `premise` (~55%) nên nhiều cặp `entailment` là suy diễn 1 chiều chứ không đồng nghĩa 2 chiều. |

---

### 3. Thống kê chi tiết Tỷ lệ nhóm câu từ dữ liệu gốc (tập `train`)

#### 3.1. `ViePAWS` (`train`: 8.860 cặp)
* **Tỷ lệ 4 nhóm `type`:**
  * `p` (nhãn `1`): **4.448** (`50,2%`)
  * `np__action_permutation` (nhãn `0`): **1.603** (`18,1%`)
  * `np__context_permutation` (nhãn `0`): **1.419** (`16,0%`)
  * `np__role_permutation` (nhãn `0`): **1.390** (`15,7%`)
* **Độ dài:** trung bình `27,7` từ/câu (`A+B` trung bình `55,4` từ; `99,9%` $\le 200$ từ).
* **Độ trùng mặt chữ (`Jaccard`):** rất cao, trung bình **`0,904`** (`1`: `0,917` · `0`: `0,891`).
* **Câu hỏi (`?`):** `0,1%` (8 cặp).
* **Phủ định:** `15,0%` có từ phủ định ở ít nhất 1 vế (`681` cặp nhãn `1`, `646` cặp nhãn `0`), nhưng `13,6%` là cả 2 vế cùng có; **phủ định lệch 1 vế (XOR)** chỉ `1,4%` (124 cặp); **phủ định kép** chỉ `1` cặp.

#### 3.2. `ViQP` (`ViQP_train.jsonl`: 34.506 dòng · `origin.zip/ViQP_train.json`: 2.335 cụm)
* **Cấu trúc cụm gốc trong `origin.zip`:**
  * `ViQP_train.json`: **2.335 cụm**, `7.306` cặp trực tiếp `source → target` (trung bình `3,13` biến thể/cụm, tối đa `10`; bung tổ hợp không thứ tự thành `17.225` cặp, 2 chiều thành `34.506` dòng).
  * `ViQP_test.json`: **572 cụm**, `3.198` cặp trực tiếp (trung bình `5,59` biến thể/cụm, tối đa `12`; bung 2 chiều thành `21.562` dòng).
  * **Rò rỉ `train`/`test`:** `0` câu nguồn trùng nhau; tuy nhiên trong `.jsonl` có `24` (train) + `12` (test) cặp giống hệt nhau (`source == target`) và `65` + `51` dòng trùng lặp.
* **Độ dài:** ngắn gọn, trung bình **`12,7` từ/câu** (`p95 = 19`, `max = 39`).
* **Dấu hỏi (`?`):** **`99,7%`** cả 2 câu đều có `?`.
* **Độ trùng mặt chữ (`Jaccard`):** trung bình **`0,709`** (`<0,4`: `6,0%`; `0,4–0,7`: `35,7%`; `0,7–0,9`: `44,1%`; $\ge 0,9$: `14,3%`).
* **Phủ định:** `1.598` cặp có từ phủ định ở `train` (`~5%`), trong đó có **`270` cặp nhãn `1` phủ định lệch 1 vế** (ví dụ: *"Chất nào nếu thiếu sẽ gây ra bệnh bướu cổ?"* ↔ *"Bệnh bướu cổ do không bổ sung chất nào gây nên?"*).
* **Phân bố nhóm từ để hỏi (trên `9.626` câu nguồn `train`):**
  * *Cái gì / nào*: `56,5%` · *Bao nhiêu / mấy*: `15,0%` · *Như thế nào / cách nào*: `9,6%` · *Tại sao / vì sao*: `5,1%` · *Khác (Yes/No)*: `4,0%` · *Ở đâu*: `3,7%` · *Khi nào / bao lâu*: `3,2%` · *Ai / người nào*: `2,9%`.

#### 3.3. `ViANLI` (`train`: 8.012 · `dev`: 1.000 · `test`: 1.000)
* **Phân bố 3 nhãn (`train`):** `entailment`: **2.615** (`32,6%`) · `contradiction`: **2.473** (`30,9%`) · `neutral`: **2.924** (`36,5%`). Trên `dev` và `test` chia đều `334 / 333 / 333`.
* **Độ dài:** `premise` trung bình `29,4` từ (`max = 106`), `hypothesis` trung bình `16,9` từ (`max = 69`), tổng `A+B` trung bình `46,4` từ (`0%` vượt `150` từ → không bị cắt cụt `max_length = 256`).
* **Độ trùng mặt chữ (`Jaccard`):** thấp, trung bình **`0,277`** (`contradiction`: `0,312`, `neutral`: `0,308`, `entailment`: `0,210`).
* **Phủ định theo nhãn (`train`):**
  * `contradiction` (2.473): **`720` cặp (`29,1%`)** có từ phủ định — gồm **`587` cặp phủ định lệch 1 vế** (`329` chỉ ở H, `258` chỉ ở P) và `133` cả 2 vế; phủ định kép chỉ `2` cặp.
  * `entailment` (2.615): **`655` cặp (`25,0%`)** có từ phủ định (`238` chỉ H, `271` chỉ P, `146` cả 2).
  * `neutral` (2.924): **`664` cặp (`22,7%`)** có từ phủ định.
  * *(Trên `dev`/`test`, `contradiction` có lần lượt `80` và `93` cặp phủ định.)*

---

## Phần II. Phương pháp Gộp & Cân bằng 3 Bộ dữ liệu (`ViePAWS` + `ViQP` + `ViANLI`)

### 1. Các rủi ro cần tránh & Nguyên tắc cân bằng 4 chiều

#### Các rủi ro khi gộp trực tiếp 3 bộ gốc
1. **Không dùng thẳng `ViQP_train.jsonl`:** File này đã bung đảo chiều 2 lần sẵn; khi kết hợp với `bidirectional_augment: true` trong pipeline sẽ lặp 4 lần, đồng thời cụm có 10 biến thể sẽ nặng gấp ~50 lần cụm 1 biến thể.
2. **Đường tắt dấu `?`:** `ViQP` có `99,7%` dấu `?` và 100% nhãn `1`, còn `ViePAWS`/`ViANLI` có `99,9%` dấu `.` → bắt buộc tạo cặp câu hỏi nhãn `0` đối ứng 1:1.
3. **Đường tắt từ phủ định (`không, chưa, chẳng, cấm...`):** Nếu `ViANLI` chỉ đóng góp nhãn `0` mà thiếu nhãn `1` chứa phủ định, mô hình sẽ học vẹt *"thấy từ phủ định = `0`"*.
4. **Suy diễn 1 chiều từ `ViANLI entailment`:** Không lấy đại toàn bộ `entailment` làm nhãn `1` vì phần lớn chỉ là suy diễn 1 chiều (tóm gọn 1 ý từ câu tin tức dài), làm sai bản chất tương đương 2 chiều của bài toán.

#### Nguyên tắc cân bằng 4 chiều
Thay vì chỉ cân bằng tổng nhãn `0 / 1`, phương pháp kiểm soát đồng thời 4 trục để ngăn mô hình học đường tắt (*shortcut learning*):
1. **Cân bằng nguồn dữ liệu:** Giữ `ViePAWS` làm nền chống đảo cấu trúc, bổ sung có kiểm soát `ViQP` và `ViANLI` để không nguồn nào áp đảo nguồn còn lại.
2. **Cân bằng nhãn `0 / 1` tổng thể:** Giữ tỷ lệ tổng trong khoảng `45% – 55%`.
3. **Cân bằng riêng nhóm câu hỏi (`?`):** Giữ tỷ lệ `1 : 0` xấp xỉ `50 / 50` trong nhóm câu có dấu `?` để triệt tiêu đường tắt *"thấy `?` = `1`"*.
4. **Cân bằng riêng nhóm câu có từ phủ định:** Bảo đảm cả nhãn `0` và nhãn `1` đều có lượng mẫu phủ định tương xứng để triệt tiêu đường tắt *"thấy từ phủ định = `0`"*.

---

### 2. Quy trình trích lọc từng bộ gốc (cố định `seed = 42`, không dùng `hard_pairs.json`)

#### 2.1. `ViePAWS` (`data/raw/ViePAWS/`) — Dữ liệu nền đối kháng
* Giữ nguyên 100% 3 tập gốc: `train` (**8.860**, gồm `1`: 4.448 / `0`: 4.412), `dev` (**1.106**), `test` (**1.096**) và 4 giá trị `type` gốc:
  * `p` (`label = 1`)
  * `np__role_permutation`, `np__action_permutation`, `np__context_permutation` (`label = 0`)
* Tận dụng sẵn **`681` cặp nhãn `1` có chứa từ phủ định** trong tập `train` làm phần đối trọng cho phủ định.

#### 2.2. `ViQP` (`data/raw/ViQP/origin.zip`) — Câu hỏi tự nhiên & Phạm vi hỏi
* **Đọc từ cấp độ cụm gốc trong `origin.zip`** (`ViQP_train.json`: `2.335` cụm; `ViQP_test.json`: `572` cụm) — tuyệt đối không dùng trực tiếp `.jsonl` và không tách `train / dev` theo dòng.
* **Tách tập theo cụm (0% rò rỉ dữ liệu):**
  * `train`: **2.000 cụm** từ `ViQP_train.json`
  * `dev`: **335 cụm** còn lại từ `ViQP_train.json`
  * `test`: **572 cụm** từ `ViQP_test.json`
* **Tạo nhánh dương (`label = 1`):**
  * Loại cặp `source == target` và cặp trùng lặp.
  * Mỗi cụm `train` chọn tối đa **1–2 cặp**, ưu tiên `Jaccard ∈ [0.35, 0.85]` để lấy đa dạng biến đổi từ vựng, đồng thời **ưu tiên giữ toàn bộ cặp câu hỏi có từ phủ định** (đặc biệt ~`270` cặp phủ định lệch 1 vế; tách `type = viqp__pos_neg`, phần còn lại gán `type = viqp__pos`).
  * Quy mô mục tiêu: `train = 2.400`, `dev = 335`, `test = 500`.
* **Tạo nhánh âm khó (`type = viqp__hard_neg`, `label = 0`) theo tỷ lệ 1:1:**
  * Chỉ ghép 2 câu hỏi thuộc **2 cụm khác nhau trong cùng một split** (`train` chỉ ghép trong `train`, tương tự cho `dev` và `test`).
  * Dùng TF-IDF (1–2 gram) hoặc `vietnamese-bi-encoder` chọn top cặp có độ tương đồng từ vựng cao nhưng **khác cụm gốc và ưu tiên khác nhóm từ để hỏi** (*bao lâu* ↔ *bao nhiêu tiền*, *ở đâu* ↔ *khi nào*, *ai* ↔ *cái gì*...) để tránh ghép nhầm câu trùng nghĩa.
  * Quy mô mục tiêu: `train = 2.400`, `dev = 335`, `test = 500`.

#### 2.3. `ViANLI` (`data/raw/ViANLI/`) — Phủ định & Mâu thuẫn ngữ nghĩa
* Giữ nguyên phân tách `train / dev / test` gốc; **loại bỏ hoàn toàn nhãn `neutral`**.
* **Nhánh âm phủ định (`type = vianli__contra_neg`, `label = 0`):** Lấy toàn bộ các cặp `contradiction` có chứa từ phủ định (`train = 720`, `dev = 80`, `test = 93`).
* **Nhánh âm đối lập khác (`type = vianli__contra_other`, `label = 0`):** Lấy thêm các cặp `contradiction` không có từ phủ định nhưng độ trùng từ cao (`Jaccard >= 0.40`: `train = 530`, `dev = 70`, `test = 57`) → tổng `contradiction` là **`1.250 / 150 / 150`**.
* **Nhánh dương lọc chặt (`type = vianli__equiv`, `label = 1`):** Chỉ giữ các cặp `entailment` có `Jaccard >= 0.45`, tỷ lệ độ dài `0.75 <= len(H)/len(P) <= 1.35` và tương đương 2 chiều, ưu tiên có từ phủ định (`train ≈ 150–200`, `dev ≈ 30`, `test ≈ 30`).
* **Kiểm chứng cân bằng phủ định 2 chiều:** Kết hợp **`681` cặp nhãn `1` có từ phủ định** từ `ViePAWS`, **`~270–400` cặp nhãn `1` có từ phủ định** từ `ViQP` và **`~150–200` cặp** `vianli__equiv` → tổng nhãn `1` chứa phủ định đạt khoảng **`1.100–1.250` cặp**, cân bằng trực tiếp với `1.250` cặp `vianli__contra` nhãn `0`.

---

### 3. Chuẩn hóa Schema, Kiểm chứng & Cơ cấu Tập dữ liệu tổng hợp
* **Schema thống nhất** khớp hoàn toàn với [src/train_cross_encoder_v2.py](file:///e:/NLP-main/src/train_cross_encoder_v2.py): `id`, `sentence1`, `sentence2`, `label` (`0`/`1`), `type`, `jac_score`, `bleu_score` (optional).
* **Quy ước `type`:** Mỗi `type` chỉ gắn với **đúng 1 nhãn duy nhất (`0` hoặc `1`)** để tương thích với `type_breakdown` trong [src/eval_cross_encoder.py](file:///e:/NLP-main/src/eval_cross_encoder.py).
* **Khử trùng & kiểm tra rò rỉ:** Khử cặp trùng không thứ tự `(A, B) ≡ (B, A)` sau chuẩn hóa Unicode/khoảng trắng và kiểm chứng **`0` cặp trùng** giữa `train / dev / test`.

| Nguồn & Nhóm (`type`) | `train` (cặp gốc) | `dev` | `test` | Nhãn | Tỷ trọng `train` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ViePAWS`** (4 `type` gốc) | **8.860** | **1.106** | **1.096** | `1`: 4.448 / `0`: 4.412 | **~58,6%** |
| **`ViQP` — dương** (`viqp__pos` + `viqp__pos_neg`) | **2.400** | **335** | **500** | `1` | **~15,9%** |
| **`ViQP` — âm khó** (`viqp__hard_neg`) | **2.400** | **335** | **500** | `0` | **~15,9%** |
| **`ViANLI` — phủ định/đối lập** (`vianli__contra_neg` + `vianli__contra_other`) | **1.250** | **150** | **150** | `0` | **~8,3%** |
| **`ViANLI` — tương đương lọc chặt** (`vianli__equiv`) | **~200** | **~30** | **~30** | `1` | **~1,3%** |
| **TỔNG CỘNG** | **~15.110** | **~1.956** | **~2.276** | **`1`: ~7.048 (~46,6%) / `0`: ~8.062 (~53,4%)** | **100%** |

---

## Phần III. Huấn luyện Cân bằng, Giao thức So sánh & Đánh giá Tác động

### 1. Cấu hình Huấn luyện & Hiệu chuẩn Hậu huấn luyện
* **Cố định kiến trúc & siêu tham số lõi** như [cross_encoder_v2_config.yaml](file:///e:/NLP-main/configs/cross_encoder_v2_config.yaml) (`vinai/phobert-base-v2`, `max_length = 256`, `lr = 2e-5`, `batch = 4`, `grad_accum = 8`, `fp16 = true`, `bidirectional_augment = true`, `label_smoothing = 0.05`, `epochs = 4`) để đảm bảo chỉ thay đổi dữ liệu và trọng số nhóm.
* **Tăng cường 2 chiều (`bidirectional_augment: true`):** Tổng mẫu huấn luyện thực tế khoảng **~30.000 mẫu** (an toàn vì `ViQP` lấy từ cụm gốc `origin.zip` không bị đảo sẵn và `ViANLI` đã loại suy diễn 1 chiều).
* **Cân bằng gradient qua `type_loss_weights`:** Giữ đủ dữ liệu `ViePAWS` và tăng nhẹ trọng số cho nhóm khó/ít mẫu (`np__role_permutation: 1.3–1.4`, `vianli__contra_neg: 1.5`, `vianli__equiv: 1.5`, `viqp__pos_neg: 1.4`) để chống lệch nhãn khi gặp phủ định hoặc đảo vai trò.
* **Hiệu chuẩn hậu huấn luyện:** Fit lại *Temperature Scaling* ($T$) và quét lại ngưỡng quyết định $\tau^* \in [0.35, 0.65]$ trên tập `dev` gộp (`~1.956` mẫu).

---

### 2. Giao thức So sánh 2 Mô hình (`lan1_v2` — 1 bộ vs Mô hình mới — 3 bộ)
Đánh giá song song 2 mô hình trên cùng **4 mặt cắt test**, báo cáo bảng tổng hợp và `type_breakdown` chi tiết với đầy đủ chỉ số (`Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, `PR-AUC`, `ECE`):
1. **`ViePAWS test` (`1.096` mẫu):** Đối chiếu trực tiếp với baseline `lan1_v2` (`93,89%`) để kiểm chứng độ giữ vững kiến thức gốc (chống *catastrophic forgetting*).
2. **`ViQP test` (`1.000` mẫu: 500 `pos` + 500 `hard_neg`):** Đo mức tăng trên câu hỏi tự nhiên và khả năng phân biệt phạm vi hỏi (`scope`).
3. **`ViANLI test` (`180` mẫu: 150 `contra` + 30 `equiv`):** Đo mức tăng trên phủ định và mâu thuẫn ngữ nghĩa.
4. **`Test gộp` (`2.276` mẫu):** Đánh giá năng lực tổng quát hóa đa miền và độ hiệu chuẩn xác suất tổng thể.

---

### 3. Đánh giá Tác động khi KHÔNG dùng `hard_pairs.json`

#### Ưu điểm cho bài đồ án
* **100% khách quan & tái lập được:** Toàn bộ dữ liệu huấn luyện và kiểm thử đều đến từ 3 bộ benchmark tiếng Việt công khai, tránh nghi vấn "tự soạn mẫu để tối ưu điểm số".
* **Bao phủ tốt 3 năng lực cốt lõi:** Đảo trật tự từ (`ViePAWS`), câu hỏi tự nhiên & phạm vi hỏi (`ViQP`), phủ định đơn & mâu thuẫn ngữ nghĩa (`ViANLI`).

#### Hạn chế cần nêu rõ trong báo cáo đồ án
1. **Phủ định kép (*"không thể không..."*):** Cực kỳ hiếm trong cả 3 bộ công khai (`ViePAWS`: 1 cặp, `ViANLI`: 3 cặp, `ViQP`: gần như không có), nên mô hình vẫn dễ sai khi gặp phủ định kép đời thường.
2. **Quy đổi số lượng, mốc thời gian và điều kiện ngắn đời thường** (ví dụ *"trước ngày 8"* ↔ *"hết ngày 7"*, *"5 kg"* ↔ *"năm ki-lô-gam"*, *"không bán mang về"* ↔ *"chỉ phục vụ tại chỗ"*): Cả 3 bộ gốc thiên về Wikipedia, câu hỏi kiến thức và tin tức nên gần như thiếu các phép suy luận lịch/số/quy định đời thường này.
3. **Gợi ý cách tận dụng (nếu muốn phân tích lỗi):** Không đưa `hard_pairs.json` vào `train`/`dev`, chỉ giữ như một **bài kiểm tra ngoài miền (*out-of-domain stress test*)** ở phần phân tích lỗi của báo cáo (hoặc bỏ hẳn nếu chỉ báo cáo thuần trên 3 benchmark công khai).

---

## Phần IV. Các Bài báo Khoa học Cùng Đề tài & Phương pháp Tương tự

### 1. Nhóm Bài báo Tiếng Việt trực tiếp liên quan đến Đề tài & 3 Bộ dữ liệu

1. **ViePAWS — Đối kháng nhận diện cặp câu đồng nghĩa tiếng Việt**
   * **Tên bài báo:** *ViePAWS: A Vietnamese Adversarial Dataset for Paraphrase Identification under LLM-based Word Scrambling*
   * **Tác giả / Nơi công bố:** Sang Quang Nguyen, Kiet Van Nguyen, Ngan Luu-Thuy Nguyen, D. D. Le — *MAPR 2026*.
   * **Liên hệ với đồ án:** Nguồn gốc bộ `ViePAWS` và phân tích lỗi trùng lặp từ vựng (*surface-form / lexical overlap bias*) của các mô hình tiền huấn luyện tiếng Việt.

2. **ViQP — Paraphrase câu hỏi tiếng Việt**
   * **Tên bài báo:** *ViQP: Dataset for Vietnamese Question Paraphrasing*
   * **Tác giả / Nơi công bố:** Sang Quang Nguyen et al. (Kiet Van Nguyen) — *MAPR 2023*.
   * **Liên hệ với đồ án:** Nguồn gốc bộ `ViQP` chuyên cho câu hỏi tiếng Việt đa miền, trực tiếp phục vụ bài toán phát hiện câu hỏi trùng lặp.

3. **ViANLI — Suy luận ngôn ngữ tự nhiên đối kháng tiếng Việt**
   * **Tên bài báo:** *A New Benchmark Dataset and Mixture-of-Experts Language Models for Adversarial Natural Language Inference in Vietnamese*
   * **Tác giả / Nơi công bố:** Tin Van Huynh, Kiet Van Nguyen, Ngan Luu-Thuy Nguyen — *Expert Systems with Applications* / arXiv:2406.17716 (2024).
   * **Liên hệ với đồ án:** Nguồn gốc bộ `ViANLI`; chỉ ra rõ **thiên kiến từ phủ định** trong dữ liệu NLI thông thường (`ViNLI`) và cách quy trình đối kháng 5 vòng khắc phục hiện tượng đoán vẹt theo từ khóa.

4. **Nhận diện câu đồng nghĩa tiếng Việt bằng mô hình tiền huấn luyện**
   * **Tên bài báo:** *Vietnamese Sentence Paraphrase Identification using Pre-trained Model and Linguistic Knowledge*
   * **Tác giả / Nơi công bố:** Dien Dinh, Nguyen Le Thanh — *International Journal of Advanced Computer Science and Applications (IJACSA)*, 2021.
   * **Liên hệ với đồ án:** Nghiên cứu cùng đề tài nhận diện paraphrase tiếng Việt sử dụng mô hình tiền huấn luyện kết hợp đặc trưng ngôn ngữ học.

5. **PhoBERT — Mô hình ngôn ngữ nền tảng**
   * **Tên bài báo:** *PhoBERT: Pre-trained language models for Vietnamese*
   * **Tác giả / Nơi công bố:** Dat Quoc Nguyen, Anh Tuan Nguyen — *Findings of EMNLP 2020*.
   * **Liên hệ với đồ án:** Kiến trúc lõi (`vinai/phobert-base-v2`) và lý do bắt buộc dùng tách từ tiếng Việt (*word segmentation*) trong bước tiền xử lý.

---

### 2. Nhóm Bài báo Quốc tế dùng Phương pháp Tương tự (Chống đường tắt, Hard Negatives, Phủ định, Đánh trọng số & Hiệu chuẩn)

6. **PAWS — Đối kháng đảo trật tự từ kết hợp câu hỏi (QQP + Wikipedia)**
   * **Tên bài báo:** *PAWS: Paraphrase Adversaries from Word Scrambling*
   * **Tác giả / Nơi công bố:** Yuan Zhang, Jason Baldridge, Luheng He — *NAACL-HLT 2019*.
   * **Liên hệ với đồ án:** Bài báo kinh điển đặt nền móng cho việc **kết hợp dữ liệu câu hỏi tự nhiên (QQP) với dữ liệu đối kháng trùng từ vựng (PAWS)** để buộc mô hình học cấu trúc cú pháp thay vì đếm từ trùng.

7. **PAWS-X — Mở rộng nhận diện paraphrase đối kháng đa ngôn ngữ**
   * **Tên bài báo:** *PAWS-X: A Cross-lingual Adversarial Dataset for Paraphrase Identification*
   * **Tác giả / Nơi công bố:** Yinfei Yang, Yuan Zhang, Chris Tar, Jason Baldridge — *EMNLP-IJCNLP 2019*.
   * **Liên hệ với đồ án:** Củng cố cơ sở học thuật cho đánh giá paraphrase đối kháng ngoài tiếng Anh.

8. **HANS — Chẩn đoán đường tắt cú pháp & trùng từ vựng (*Shortcut Learning*)**
   * **Tên bài báo:** *Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in Natural Language Inference*
   * **Tác giả / Nơi công bố:** R. Thomas McCoy, Ellie Pavlick, Tal Linzen — *ACL 2019*.
   * **Liên hệ với đồ án:** Cơ sở lý thuyết giải thích vì sao mô hình đạt điểm cao trên tập chuẩn vẫn sai nặng khi gặp đường tắt (*lexical overlap*, dấu câu, từ khóa), chứng minh sự cần thiết của nguyên tắc **cân bằng 4 chiều** trong phương pháp gộp.

9. **Phân tích phủ định trong suy luận cặp câu**
   * **Tên bài báo:** *An Analysis of Natural Language Inference Benchmarks through the Lens of Negation*
   * **Tác giả / Nơi công bố:** Md Mosharaf Hossain, Venelin Kovatchev, Pranoy Dutta, Tiffany Kao, Elizabeth Wei, Eduardo Blanco — *EMNLP 2020*.
   * **Liên hệ với đồ án:** Chứng minh phủ định bị thiếu hụt nghiêm trọng trong các bộ dữ liệu tiêu chuẩn và mô hình Transformer rất dễ thất bại nếu không bổ sung mẫu phủ định cân bằng cả hai chiều nhãn.

10. **Khử thiên kiến bằng đánh trọng số mẫu (*Example Reweighting / Debiasing*)**
    * **Tên bài báo:** *Towards Debiasing NLU Models from Unknown Biases*
    * **Tác giả / Nơi công bố:** Prasetya Ajie Utama, Nafise Sadat Moosavi, Iryna Gurevych — *EMNLP 2020*.
    * **Liên hệ với đồ án:** Cơ sở lý thuyết gần nhất cho kỹ thuật điều chỉnh trọng số hàm mất mát theo nhóm mẫu (`type_loss_weights`) nhằm giảm thiên kiến khi gộp dữ liệu mất cân bằng.

11. **Sentence-BERT — So sánh Cross-Encoder và Bi-Encoder**
    * **Tên bài báo:** *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*
    * **Tác giả / Nơi công bố:** Nils Reimers, Iryna Gurevych — *EMNLP-IJCNLP 2019*.
    * **Liên hệ với đồ án:** Cơ sở so sánh kiến trúc **Cross-Encoder** (chính xác cao nhờ cross-attention toàn cặp câu) với **Bi-Encoder** (nhanh hơn nhưng yếu hơn trên các cặp đối kháng) trong [src/benchmark_compare_models.py](file:///e:/NLP-main/src/benchmark_compare_models.py).

12. **Augmented SBERT — Khai thác Hard Negatives (BM25/Retrieval) kết hợp Cross-Encoder**
    * **Tên bài báo:** *Augmented SBERT: Data Augmentation Method for Improving Bi-Encoders for Pairwise Sentence Scoring Tasks*
    * **Tác giả / Nơi công bố:** Nandan Thakur, Nils Reimers, Johannes Daxenberger, Iryna Gurevych — *NAACL-HLT 2021*.
    * **Liên hệ với đồ án:** Cơ sở trực tiếp cho kỹ thuật dùng truy hồi từ vựng/embedding (TF-IDF / BM25 / Bi-Encoder) để khai thác **cặp âm khó (`viqp__hard_neg`)** từ kho câu hỏi chưa có nhãn `0`.

13. **Temperature Scaling — Hiệu chuẩn xác suất mạng nơ-ron**
    * **Tên bài báo:** *On Calibration of Modern Neural Networks*
    * **Tác giả / Nơi công bố:** Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger — *ICML 2017*.
    * **Liên hệ với đồ án:** Cơ sở cho bước hiệu chuẩn xác suất hậu huấn luyện (*Temperature Scaling* + chỉ số `ECE`) sau khi huấn luyện trên tập gộp.
