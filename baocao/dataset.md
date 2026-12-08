# Tóm tắt Dữ liệu & Phương pháp Gộp — Nội dung làm Slide Báo cáo

> Tài liệu này chắt lọc ngắn gọn, đầy đủ số liệu chuẩn từ `data/gop_3_bo/` và `du_lieu_va_phuong_phap_gop.md`, chia sẵn theo từng **Slide** kèm gợi ý ảnh biểu đồ trong `baocao/bieudo/dataset/`.

---

## Slide 1: Vấn đề của Dữ liệu Ban đầu (`lan1`) & Mục tiêu Nâng cấp

* **Dữ liệu trước đây (`data/lan1`):** Chỉ dùng 1 bộ **ViePAWS** (`8.860` train / `1.106` dev / `1.096` test).
* **3 điểm yếu lớn khi dùng thực tế:**
  1. **Gần như không có câu hỏi (`?`):** Chỉ có `8` mẫu trong `train` → mô hình kém khi gặp câu hỏi tự nhiên và dễ nhầm phạm vi hỏi (*hỏi ai / ở đâu / khi nào*).
  2. **Thiếu bẫy phủ định & mâu thuẫn:** Mạnh về đảo trật tự từ nhưng thiếu cặp phủ định lệch 1 vế và mâu thuẫn ngữ nghĩa.
  3. **Thiếu phủ định kép** (*"không thể không..."*, *"không ai không..."*) và chỉ có văn phong Wikipedia dài (`mean = 27,7` từ/câu).
* **Mục tiêu nâng cấp:** Gộp đa nguồn có kiểm soát theo **4 nguyên tắc**: chống rò rỉ dữ liệu (`0%`), cân bằng nhãn `0/1`, chống đường tắt (`?` và từ phủ định), và giữ minh bạch nguồn gốc.

* **Ảnh chèn slide:** `bieudo/dataset/04_truoc_ca_3_bo.png`

---

## Slide 2: Nguồn 1 — `ViePAWS` (Nền Đối kháng Đảo trật tự từ)

* **Vai trò:** Dữ liệu nền chống thiên kiến trùng lặp từ vựng (*lexical overlap bias*).
* **Cách xử lý:** Giữ nguyên **100%** 3 tập gốc, không can thiệp nhãn hay câu chữ.
* **Quy mô & cân bằng:**
  * `Train`: **8.860** (`4.448` nhãn `1` / `4.412` nhãn `0` — **50,2%**)
  * `Dev`: **1.106** (`541` / `565`) · `Test`: **1.096** (`546` / `550`)
  * Gồm 4 `type`: `p` (nhãn `1`) và 3 dạng đảo từ `np__action`, `np__context`, `np__role` (nhãn `0`).
* **Độ dài câu:** Trung bình **27,71 từ/câu** (`min = 9`, `max = 129`).

* **Ảnh chèn slide:** `bieudo/dataset/01_bieu_do_viepaws.png`

---

## Slide 3: Nguồn 2 — `ViQP` (Câu hỏi Tự nhiên & Cặp âm khó 1:1)

* **Vấn đề của bộ gốc (`.jsonl`):** `34.506` train + `21.562` test nhưng **100% nhãn `1`**, không có nhãn `0` và chưa có tập `dev`.
* **Giải pháp xử lý sạch:**
  1. Đọc từ cấp độ **cụm gốc (`origin.zip`)** và chia `train / dev / test` theo cụm (`2.000 / 335 / 572` cụm) → **0% rò rỉ câu hỏi**.
  2. Chọn nhánh dương (`viqp__pos` + `viqp__pos_neg`) và **tự động tạo cặp âm khó `1:1`** (`viqp__hard_neg`) bằng **TF-IDF (1–2 gram) + lọc 2 lớp**: ghép 2 câu hỏi khác cụm có từ vựng giống nhau nhưng **khác phạm vi hỏi** (VD: *"khám ở đâu?"* vs *"khám ngày nào?"*).
* **Quy mô sau lọc:** `Train`: **4.800** (`2.400 / 2.400`) · `Dev`: **670** (`335 / 335`) · `Test`: **1.000** (`500 / 500`) — **cân tuyệt đối 50/50**.
* **Độ dài câu:** Ngắn gọn tự nhiên, trung bình **12,50 từ/câu** (`min = 2`, `max = 39`).

* **Ảnh chèn slide:** `bieudo/dataset/02_bieu_do_viqp.png`

---

## Slide 4: Nguồn 3 — `ViANLI` (Phủ định đơn & Mâu thuẫn Ngữ nghĩa)

* **Vấn đề của bộ gốc:** Là bài toán **NLI 3 lớp** cân đều (`Entailment / Contradiction / Neutral` ≈ 33% mỗi lớp), **không phải** bài toán đồng nghĩa 2 chiều.
* **Giải pháp lọc & quy đổi:**
  * Loại bỏ hoàn toàn lớp `neutral`.
  * `contradiction → label = 0`: Giữ **1.150 / 150 / 150** mẫu sạch (`vianli__contra_neg`: `500 / 75 / 82` phủ định + `vianli__contra_other`: `650 / 75 / 68` đối lập trùng từ cao).
  * `entailment → label = 1`: Siết chặt điều kiện tương đương 2 chiều (`Jaccard ≥ 0,50` và tỷ lệ độ dài `0,78–1,28`) → chỉ giữ **`100 / 12 / 10`** mẫu sạch (`vianli__equiv`).
* **Giải thích nhanh khi hội đồng hỏi (*"Sao gốc cân mà sau lọc lại lệch 6%–8% nhãn 1?"*):**
  * `Contradiction` chắc chắn là không đồng nghĩa (`0`), còn ~96% `entailment` chỉ là **suy diễn/rút gọn 1 chiều** ($P \Rightarrow H$, mất thông tin) nên buộc phải loại để không làm bẩn nhãn `1`.
  * `ViANLI` đóng vai trò bổ sung nhãn `0` khó; cân bằng nhãn được giữ ở **tập gộp tổng thể**, còn khi báo cáo riêng `test_vianli.json` (`150` nhãn `0` vs `10` nhãn `1`) cần báo cáo kèm **`type_breakdown`**.

* **Ảnh chèn slide:** `bieudo/dataset/03_bieu_do_vianli.png`

---

## Slide 5: Nguồn 4 — `AI_DoubleNeg` (Tăng cường Phủ định kép Cân bằng 3 chiều)

* **Lý do bổ sung:** Cả 3 bộ công khai chỉ có `< 5` cặp phủ định kép (*"không thể không..."*, *"không phải không..."*, *"không ai không..."*).
* **Cơ chế Bộ 3 đối chứng (*Contrastive Triplet*):** Mỗi ngữ cảnh gồm 3 câu *(A: khẳng định, B: phủ định kép, C: phủ định đơn)* → sinh đúng **1 cặp nhãn `1` `(A, B)`** và **1 cặp nhãn `0` `(B, C)`** để triệt tiêu đường tắt *"thấy 2 từ `không` = `1`"*.
* **Cân bằng tuyệt đối 3 chiều** (`180` ngữ cảnh độc lập → `360` cặp, **0% rò rỉ câu đơn**):
  * **Nhãn (50/50):** `Train` `120 : 120` (`240`) · `Dev` `24 : 24` (`48`) · `Test` `36 : 36` (`72`).
  * **Thành phần (6 cấu trúc đều 16,7%):** `không thể không`, `không phải không`, `không ai không`, `không bao giờ không`, `không có gì không`, `từ vựng kép` (*không ngừng, không tránh khỏi, không thiếu...*) — mỗi nhóm đúng **60 cặp**.
  * **Độ dài (3 bậc `Ngắn / TB / Dài` = `1 : 1 : 1`):** Câu đơn `min = 12`, `mean = 27,76`, `max = 47` từ — khớp sát phân bố tự nhiên của tập gộp.
* **Tỷ trọng minh bạch:** Chỉ chiếm **`1,58%`** tập `train` và **tách riêng `test_double_neg.json`** để không trộn lẫn khi chấm 3 benchmark công khai.

* **Ảnh chèn slide:** `bieudo/dataset/07_bieu_do_ai_double_neg.png`

---

## Slide 6: Tổng quan Tập dữ liệu Sau khi Gộp (`data/gop_3_bo/`)

| Nguồn dữ liệu | `Train` | `Dev` | `Test` | Tỷ trọng `Train` | Vai trò chính |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ViePAWS`** | 8.860 | 1.106 | 1.096 | **58,5%** | Đảo trật tự từ (nền đối kháng) |
| **`ViQP`** | 4.800 | 670 | 1.000 | **31,7%** | Câu hỏi tự nhiên & phạm vi hỏi (`50/50`) |
| **`ViANLI`** | 1.250 | 162 | 160 | **8,3%** | Phủ định đơn & mâu thuẫn ngữ nghĩa |
| **`AI_DoubleNeg`** | 240 | 48 | 72 | **1,6%** | Phủ định kép đối chứng (`50/50`) |
| **TỔNG CỘNG** | **15.150** | **1.986** | **2.328** | **100%** | **Tổng 19.464 cặp (`77,8% / 10,2% / 12,0%`)** |

* **Kiểm chứng chất lượng 4 trục (`train / dev / test`):**
  * **Nhãn `1` tổng thể:** `46,65%` / `45,92%` / `46,91%` (cân bằng tốt để huấn luyện).
  * **Nhãn `1` câu hỏi (`?`):** `49,99%` / `49,93%` / `50,05%` (cân hoàn hảo).
  * **Nhãn `1` nhóm phủ định:** `42,57%` / `38,44%` / `45,78%` *(phủ định 2 vế `train`: `844 : 841`; phủ định XOR `test`: `88 : 89`)*.
  * **Rò rỉ chéo `train / dev / test` & lỗi đa nhãn `type`:** **`0 / 0 / 0`**.

* **Ảnh chèn slide:** `bieudo/dataset/05_sau_ca_3_bo.png`

---

## Slide 7: So sánh Trước (`lan1`) vs Sau (`gop_3_bo`) & Phân bố Độ dài

* **Bước nhảy vọt so với `data/lan1` (1 bộ):**
  * **Quy mô:** Train `8.860 → 15.150` (**+71,0%**); Test `1.096 → 2.328` (**+112,4%**).
  * **Độ phủ câu hỏi (`?`):** Train `8 → 4.811` mẫu (cân `50/50`).
  * **Độ phủ phủ định (đơn + kép):** Train `1.334 → 2.504` (**+87,7%**); Test `148 → 415` (**+180,4%**).
* **Phân bố độ dài từ (`min / mean / P95 / max`) — Cơ sở chọn `max_length = 256`:**

| Tập dữ liệu | Câu đơn (`min / mean / P95 / max`) | Cả cặp `s1 + s2` (`min / mean / P95 / max`) |
| :--- | :---: | :---: |
| **`gop_3_bo/train`** (`15.150`) | `2` / **22,61** / `49` / `129` | `5` / **45,22** / `96` / `251` |
| **`gop_3_bo/dev`** (`1.986`) | `3` / **22,30** / `49` / `100` | `7` / **44,59** / `97` / `200` |
| **`gop_3_bo/test`** (`2.328`) | `4` / **21,09** / `46` / `109` | `10` / **42,19** / `91` / `213` |

* **Nhận xét:** 95% cặp câu dài `≤ 97` từ (`>99,8%` nằm gọn trong `max_length = 256` của PhoBERT); dải độ dài phủ mượt từ câu hỏi ngắn (`ViQP`: `12,5` từ) đến câu trần thuật dài (`ViePAWS`: `27,7` từ).

* **Ảnh chèn slide:** `bieudo/dataset/06_so_sanh_truoc_sau.png`

---

## Slide 8: Minh bạch Nguồn gốc, Giao thức Đánh giá & Hạn chế

* **Minh bạch nguồn gốc tập `train` (`15.150` mẫu):**
  * **`98,42%` (`14.910` mẫu):** Câu chữ **nguyên bản 100%** từ 3 bộ benchmark công khai (`ViePAWS`, `ViQP`, `ViANLI`).
  * **`1,58%` (`240` mẫu):** Tăng cường phủ định kép (`AI_DoubleNeg`) sinh tái lập bằng script, cân bằng 3 chiều và tách riêng tệp kiểm thử.
* **Đánh giá công bằng trên 5 mặt cắt test:**
  1. `test_viepaws.json` (`1.096`) — kiểm chứng chống quên kiến thức gốc so với baseline `lan1_v2`.
  2. `test_viqp.json` (`1.000`) — đo năng lực câu hỏi & phạm vi hỏi.
  3. `test_vianli.json` (`160`) — đo phủ định đơn & mâu thuẫn *(báo cáo kèm `type_breakdown`)*.
  4. `test_double_neg.json` (`72`) — đo riêng 6 cấu trúc phủ định kép.
  5. `test.json` (`2.328`) — tổng quát hóa đa miền & hiệu chuẩn xác suất (`ECE`).
* **Hạn chế còn lại & hướng phát triển:** Chưa bao phủ sâu các phép **quy đổi số/thời gian/quy định đời thường** (*"trước ngày 8"* ↔ *"hết ngày 7"*) và **văn nói/chat/viết tắt** (*"ko"*, *"đc"*, không dấu) — là hướng mở rộng tiếp theo cho phiên bản sau.
