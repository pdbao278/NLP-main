# Nội dung Slide Báo cáo Đồ án: Phát hiện Câu trùng lặp / Đồng nghĩa Tiếng Việt

> **Tài liệu nguồn số liệu & biểu đồ:** [baocao/README.md](file:///e:/NLP-main/baocao/README.md) · [baocao/dataset.md](file:///e:/NLP-main/baocao/dataset.md) · [baocao/ketqua.md](file:///e:/NLP-main/baocao/ketqua.md) · [baocao/ketqua_chi_tiet.md](file:///e:/NLP-main/baocao/ketqua_chi_tiet.md) · [du_lieu_va_phuong_phap_gop.md](file:///e:/NLP-main/du_lieu_va_phuong_phap_gop.md)  
> **Cấu trúc:** 18 Slide hoàn chỉnh (gồm nội dung ngắn gọn để đưa lên slide + phần **Giải thích chi tiết / Ghi chú thuyết trình** cho các phần chọn mô hình, dataset, phương pháp và kết quả).

### Ghi chú Quy ước Ký hiệu Phiên bản (`lan0`, `lan1`, `gop_3_bo`)

| Ký hiệu | Ý nghĩa đầy đủ | Kiến trúc & Dữ liệu | Vai trò |
| :--- | :--- | :--- | :--- |
| **`lan0`** *(Lần 0)* | Baseline **chưa fine-tune** trên `ViePAWS` (`data/lan1`) | `vinai/phobert-base-v2` gốc (classification head khởi tạo ngẫu nhiên, `seed=42`, `thr=0.5`) | Mốc đối chứng trước khi huấn luyện trên `ViePAWS`. |
| **`lan0_v2`** *(Lần 0 v2)* | Baseline Bi-Encoder **chưa fine-tune** (*Zero-shot*) | `bkai-foundation-models/vietnamese-bi-encoder` (tính cosine similarity, chưa train lại) | Mốc đối chứng ngữ nghĩa Zero-shot (chạy trên cả `data/lan1` và `data/gop_3_bo`). |
| **`lan0_gop_3_bo`** | Baseline PhoBERT **chưa fine-tune** trên bộ 3 gộp | `vinai/phobert-base-v2` gốc (`stage=0`, `seed=42`, `thr=0.5`) chấm trên `data/gop_3_bo/` | Mốc đối chứng trước khi huấn luyện trên 5 mặt cắt bộ gộp. |
| **`lan1`** / **`data/lan1`** | **Giai đoạn 1** — Huấn luyện chỉ trên **1 bộ dữ liệu `ViePAWS`** | `ViePAWS` (`8.860` train / `1.106` dev / `1.096` test); bản `v1` dùng `canonical_sort`, `thr=0.2411` | Phiên bản tinh chỉnh đầu tiên (cơ sở để thấy rõ 3 điểm mù ngoài miền). |
| **`lan1_v2`** *(Lần 1 v2)* | Bản cải tiến của Giai đoạn 1 trên `ViePAWS` | `vinai/phobert-base-v2` Cross-Encoder + `bidirectional_avg` + `label_smoothing=0.05` + trọng số `role_permutation=1.4` (`T=1.2691`, `thr=0.4269`) | Mô hình Cross-Encoder cũ mạnh nhất trên 1 bộ `ViePAWS`, dùng để so sánh trực tiếp với `gop_3_bo`. |
| **`tfidf_gop_3_bo`** | Baseline từ vựng truyền thống trên bộ 3 gộp | `TF-IDF` (1–2 gram, `159.012` vocab) + `Cosine` (`thr=0.4475`) | Mốc đối chứng tốc độ cao (`0.038 ms/cặp`) và giới hạn *Bag-of-Words*. |
| **`bi_encoder_gop_3_bo`** *(Mới)* | **Giai đoạn 2** — Bi-Encoder fine-tune trên bộ 3 gộp | `bkai-foundation-models/vietnamese-bi-encoder` + Cosine Contrastive Loss (`margin=0.5`, `ep3_step1894`, `thr=0.8562`) | Đối chứng công bằng kiến trúc Bi-Encoder trên `data/gop_3_bo/` (`3.31 ms/cặp`, sẵn sàng làm tầng *Retrieve*). |
| **`gop_3_bo`** *(Mô hình mới)* | **Giai đoạn 2** — Cross-Encoder fine-tune trên **tập gộp đa nguồn** (`data/gop_3_bo/`) | `vinai/phobert-base-v2` Cross-Encoder huấn luyện trên `15.150` cặp (`ViePAWS` + `ViQP` + `ViANLI` + `AI_DoubleNeg`), `T=1.0839`, `thr=0.4083` | **Mô hình chính cuối cùng của đồ án** (đạt hiệu năng cao nhất trên `test` tổng `96.05%`). |

---

## Slide 1: Trang bìa

- **Tên đề tài:** Phát hiện Câu trùng lặp / Đồng nghĩa Tiếng Việt bằng **PhoBERT Cross-Encoder** trên Dữ liệu Đa nguồn Đối kháng
- **Phụ đề:** Thiết kế tập dữ liệu gộp cân bằng 4 chiều (`ViePAWS` + `ViQP` + `ViANLI` + `AI_DoubleNeg`), so sánh đa kiến trúc và triển khai hệ thống kiểm tra cặp câu (`FastAPI` + `Streamlit`)
- **Thông tin:** Sinh viên / Nhóm thực hiện · Giảng viên hướng dẫn · Môn học / Năm học

---

## Slide 2: Bài toán, Ứng dụng Thực tế & Thách thức

### Nội dung trên slide
- **Định nghĩa bài toán (*Vietnamese Paraphrase / Duplicate Question Detection*):**
  - Đầu vào: Cặp câu tiếng Việt `(Câu 1, Câu 2)`.
  - Đầu ra: Xác suất trùng ý $p \in [0, 1]$ và nhãn nhị phân (`1`: trùng ý / `0`: khác ý).
- **Ứng dụng thực tế:**
  1. **Gợi ý FAQ & chống trùng câu hỏi** trên diễn đàn, cổng hỏi–đáp, tổng đài CSKH.
  2. **Lọc trùng tin tức & phát hiện câu viết lại** mức câu trên văn bản chuẩn.
  3. **Tầng chấm lại (*Reranker*)** trong hệ thống Tìm kiếm / Chatbot / RAG.
- **3 thách thức đặc thù của tiếng Việt (khiến so khớp từ khóa thất bại):**
  1. **Đảo vai trò / cấu trúc:** Trùng 95–100% từ vựng nhưng trái nghĩa (*"Ông sai Công Cừu Xứng"* ≠ *"Công Cừu Xứng sai Ông"*).
  2. **Khác phạm vi hỏi:** Cùng chủ đề nhưng hỏi khác đối tượng (*"Khám ở đâu?"* ≠ *"Khám ngày nào?"*).
  3. **Phủ định đơn & phủ định kép:** *"không/chưa"* đảo ngược nghĩa, nhưng *"không thể không..."* lại đồng nghĩa khẳng định.

### Ghi chú thuyết trình
- Nhấn mạnh: các phương pháp đếm từ trùng (`TF-IDF`, `Jaccard`) hay nén câu thành vector độc lập (`Bi-Encoder`) thường chấm điểm `0.90–0.99` cho các cặp đảo chủ–tân ngữ hoặc phủ định kép vì mặt chữ gần như y hệt nhau.

---

## Slide 3: Mục tiêu & Phạm vi Đề tài

### Nội dung trên slide
- **Phạm vi triển khai:**
  - **Trong phạm vi:** Văn viết tiếng Việt chuẩn có dấu; giới hạn `max_length = 256` token/cặp; đầu ra bất biến theo thứ tự câu `(A, B) ≡ (B, A)` và có hiệu chuẩn xác suất tin cậy.
  - **Ngoài phạm vi phiên bản hiện tại:** Văn bản chat nhiều teencode, viết tắt, mất dấu; truy hồi toàn kho hàng triệu câu không có tầng lọc trước.
- **4 mục tiêu cốt lõi:**
  1. Xây dựng tập dữ liệu đa nguồn cân bằng, sạch rò rỉ dữ liệu (`0%`), khắc phục 3 điểm mù của dữ liệu đơn nguồn.
  2. So sánh công bằng 3 họ kiến trúc: **`TF-IDF`**, **`Bi-Encoder`** và **`Cross-Encoder`**.
  3. Huấn luyện mô hình **`gop_3_bo`** vượt các baseline nội bộ và công bố *ViePAWS (MAPR 2026)*.
  4. Đóng gói dịch vụ REST API (`FastAPI`) + giao diện thử nghiệm (`Streamlit`).

---

## Slide 4: Tập Dữ liệu — Điểm mù Ban đầu (`lan1`) & Khảo sát 3 Bộ Gốc Công khai

### Nội dung trên slide
- **Hạn chế khi chỉ dùng 1 bộ `ViePAWS` (`data/lan1`: `8.860` train / `1.106` dev / `1.096` test):**
  1. **Thiếu câu hỏi (`?`):** Chỉ có `8` mẫu câu hỏi trong `train` (`0,1%`) → mô hình yếu khi gặp câu hỏi tự nhiên.
  2. **Thiếu phủ định lệch 1 vế & mâu thuẫn ngữ nghĩa:** Chỉ `1,4%` phủ định XOR, thiên về văn phong Wikipedia dài (`mean = 27,7` từ/câu).
  3. **Thiếu phủ định kép:** Chỉ có `1` cặp trong toàn bộ `ViePAWS train`.

| Bộ gốc công khai | Quy mô gốc | Cấu trúc nhãn | Điểm mạnh | Nhược điểm cần xử lý |
| :--- | :--- | :--- | :--- | :--- |
| **`ViePAWS`** *(MAPR 2026)* | `11.062` cặp | Nhị phân `0/1` (~50/50) | Đối kháng đảo vai trò, hành động, ngữ cảnh. | Văn phong Wikipedia; gần như không có `?`. |
| **`ViQP`** *(MAPR 2023)* | `2.907` cụm (`56.068` dòng `.jsonl`) | **Thuần nhãn `1`** | 100% câu hỏi tự nhiên đa miền (`12,5` từ/câu). | **Không có nhãn `0`**, không có `dev`, `.jsonl` đã bung 2 chiều. |
| **`ViANLI`** *(2024)* | `10.012` cặp | **NLI 3 lớp** (`E / C / N`) | Đối kháng 5 vòng, giàu bẫy phủ định & mâu thuẫn. | Không phải đồng nghĩa 2 chiều (`entailment` phần lớn suy diễn 1 chiều). |

- **Ảnh chèn slide:** [04_truoc_ca_3_bo.png](file:///e:/NLP-main/baocao/bieudo/dataset/04_truoc_ca_3_bo.png)

---

## Slide 5: Hướng xử lý Dữ liệu — Quy trình Gộp & Cân bằng 4 Chiều

### Nội dung trên slide
- **4 nguyên tắc kiểm soát chống đường tắt (*shortcut learning*) & chống rò rỉ:**
  1. **Cân bằng nguồn dữ liệu** (không nguồn nào áp đảo tuyệt đối).
  2. **Cân bằng nhãn `0/1` tổng thể** (`45%–55%`).
  3. **Cân bằng riêng nhóm câu hỏi `?` (`50/50`)** → triệt tiêu đường tắt *"thấy `?` = `1`"*.
  4. **Cân bằng riêng nhóm phủ định** → triệt tiêu đường tắt *"thấy `không` = `0`"*.
- **Chi tiết xử lý từng nguồn (cố định `seed = 42`, script [src/gop_3_bo_du_lieu.py](file:///e:/NLP-main/src/gop_3_bo_du_lieu.py)):**
  - **`ViePAWS`:** Giữ nguyên **100%** 3 tập gốc (`8.860 / 1.106 / 1.096`), không sửa câu hay nhãn.
  - **`ViQP`:** Đọc trực tiếp cấp **cụm gốc** từ `origin.zip` (không dùng `.jsonl` đã bung tổ hợp), tách `train / dev / test` theo cụm (`2.000 / 335 / 572` cụm → `0%` rò rỉ câu hỏi). Giữ nhánh dương (`viqp__pos` + `viqp__pos_neg`) và **sinh cặp âm khó 1:1** (`viqp__hard_neg`) bằng **TF-IDF (1–2 gram) + lọc 2 lớp**: ghép 2 câu hỏi khác cụm trùng từ vựng cao nhưng khác phạm vi hỏi (`NUM / LOC / HUM / DESC / ENTY`) và chặn trần `Jaccard / cosine` để tránh ghép nhầm câu trùng nghĩa.
  - **`ViANLI`:** Loại bỏ hoàn toàn `neutral`. Quy đổi `contradiction → 0` (`1.150 / 150 / 150`, gồm `vianli__contra_neg` và `vianli__contra_other`). Với `entailment → 1`, siết chặt điều kiện tương đương 2 chiều (`Jaccard ≥ 0,50` và `0,78 ≤ len(H)/len(P) ≤ 1,28`) để loại ~96% cặp suy diễn 1 chiều mất thông tin → giữ `100 / 12 / 10` mẫu sạch (`vianli__equiv`).
  - **`AI_DoubleNeg` (`1,58%` train):** Xây dựng `180` ngữ cảnh độc lập theo **Bộ 3 đối chứng** *(A: khẳng định, B: phủ định kép, C: phủ định đơn)* → tạo đúng 1 cặp dương `(A, B)` và 1 cặp âm `(B, C)`, cân bằng tuyệt đối 3 chiều: **nhãn (50/50)**, **6 cấu trúc phủ định kép (16,7%/nhóm)**, **3 bậc độ dài (33,3%/bậc)**; tách riêng `test_double_neg.json`.
- **Ảnh chèn slide:** [02_bieu_do_viqp.png](file:///e:/NLP-main/baocao/bieudo/dataset/02_bieu_do_viqp.png) · [03_bieu_do_vianli.png](file:///e:/NLP-main/baocao/bieudo/dataset/03_bieu_do_vianli.png) · [07_bieu_do_ai_double_neg.png](file:///e:/NLP-main/baocao/bieudo/dataset/07_bieu_do_ai_double_neg.png)

### Ghi chú thuyết trình (Trả lời câu hỏi phản biện)
- *Vì sao `ViANLI` gốc cân 3 lớp mà sau lọc lại lệch `150` nhãn `0` vs `10` nhãn `1`?* Vì `contradiction` chắc chắn là không đồng nghĩa (`0`), còn phần lớn `entailment` trong NLI chỉ là suy diễn 1 chiều ($P \Rightarrow H$) lược bỏ thông tin từ $P$, nếu nới lọc sẽ làm bẩn nhãn `1`. Cân bằng nhãn được bảo đảm ở cấp **tập gộp tổng thể**, còn khi chấm riêng `test_vianli` cần đọc kèm `type_breakdown`.

---

## Slide 6: Tổng quan Bộ Dữ liệu Sau khi Gộp (`data/gop_3_bo/`)

### Nội dung trên slide
| Nguồn dữ liệu | `Train` | `Dev` | `Test` | Tỷ trọng `Train` | Vai trò chính |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ViePAWS`** | 8.860 | 1.106 | 1.096 | **58,5%** | Đảo trật tự từ (nền đối kháng) |
| **`ViQP`** | 4.800 | 670 | 1.000 | **31,7%** | Câu hỏi tự nhiên & phạm vi hỏi (`50/50`) |
| **`ViANLI`** | 1.250 | 162 | 160 | **8,3%** | Phủ định đơn & mâu thuẫn ngữ nghĩa |
| **`AI_DoubleNeg`** | 240 | 48 | 72 | **1,6%** | Phủ định kép đối chứng (`50/50`) |
| **TỔNG CỘNG** | **15.150** | **1.986** | **2.328** | **100%** | **`19.464` cặp (`77,8% / 10,2% / 12,0%`)** |

- **Minh bạch nguồn gốc & kiểm chứng 4 trục (`train / dev / test`):**
  - **`98,42%`** câu chữ tập train (`14.910 / 15.150`) là **nguyên bản 100%** từ 3 benchmark công khai; chỉ **`1,58%`** tăng cường phủ định kép (`AI_DoubleNeg`) và tách riêng tệp kiểm thử.
  - Tỷ lệ nhãn `1`: tổng thể `46,65% / 45,92% / 46,91%`; nhóm `?`: **`49,99% / 49,93% / 50,05%`**; nhóm phủ định: `42,57% / 38,44% / 45,78%`.
  - Rò rỉ chéo `train ↔ dev ↔ test`: **`0 / 0 / 0`**.
  - Độ dài cặp `s1 + s2` (`min / mean / P95 / max`): `train` `5 / 45,2 / 96 / 251` từ → **`>99,8%` nằm gọn trong `max_length = 256`**.
- **Ảnh chèn slide:** [05_sau_ca_3_bo.png](file:///e:/NLP-main/baocao/bieudo/dataset/05_sau_ca_3_bo.png) · [06_so_sanh_truoc_sau.png](file:///e:/NLP-main/baocao/bieudo/dataset/06_so_sanh_truoc_sau.png)

---

## Slide 7: Ví dụ Cụ thể các Mẫu dữ liệu Thực tế trong `data/gop_3_bo/`

### Nội dung trên slide
| Nguồn | Nhóm (`type`) | Nhãn | Câu 1 (`sentence1`) | Câu 2 (`sentence2`) |
| :--- | :--- | :---: | :--- | :--- |
| **`ViePAWS`** | `p` | `1` | Giữa buổi tiệc, thấy một cỗ quan tài được **chở vào**. | Giữa buổi tiệc, thấy một cỗ quan tài được **đưa vào**. |
| **`ViePAWS`** | `np__role_permutation` | `0` | **Ông** sai Trưởng sử **Công Cừu Xứng** đi đốc lương thảo. | **Công Cừu Xứng** sai **Ông** Trưởng sử đi đốc lương thảo. |
| **`ViePAWS`** | `np__action_permutation` | `0` | Khi tuyên thệ, ông Lâm **mặc** vest cùng cà vạt đỏ. | Khi tuyên thệ, ông Lâm **cầm** vest cùng cà vạt đỏ. |
| **`ViePAWS`** | `np__context_permutation` | `0` | Vòng bảng diễn ra vào **ngày 7** tháng 12 năm 2019. | Vòng bảng diễn ra vào **ngày 8** tháng 12 năm 2019. |
| **`ViQP`** | `viqp__pos` | `1` | Bệnh nhân quê ở đâu? | Bệnh nhân quê ở nơi nào? |
| **`ViQP`** | `viqp__pos_neg` | `1` | **Cần tránh** làm gì khi bị ong chích? | Khi bị ong đốt **không nên** làm gì? |
| **`ViQP`** | `viqp__hard_neg` | `0` | Nơi mà bệnh nhân **đến khám bệnh**? *(địa điểm)* | Bệnh nhân đến khám **ngày nào**? *(thời gian)* |
| **`ViANLI`** | `vianli__contra_neg` | `0` | "10 năm nữa ư, **chắc là không**", Tim Cook đáp. | Ông Cook cho rằng nó **sẽ diễn ra** sau 10 năm. |
| **`ViANLI`** | `vianli__contra_other` | `0` | Ban đầu, chúng tôi nghĩ mình đã đến **nhầm chỗ**. | Chúng tôi luôn chắc chắn rằng mình đã đến **đúng chỗ** từ đầu. |
| **`AI_DoubleNeg`** | `ai__double_neg_pos` | `1` | Đội bóng **buộc phải** giành chiến thắng ở lượt trận cuối để đi tiếp. | Đội bóng **không thể không** giành chiến thắng ở lượt trận cuối để đi tiếp. |
| **`AI_DoubleNeg`** | `ai__double_neg_neg` | `0` | **Không ai** từng ghé quán phở này **mà không** khen nước dùng đậm đà. | **Không ai** từng ghé quán phở này khen nước dùng đậm đà. |

---

## Slide 8: Lựa chọn Kiến trúc Mô hình — Vì sao chọn Cross-Encoder?

### Nội dung trên slide
| Tiêu chí | `TF-IDF + Cosine` | `Bi-Encoder` (`vietnamese-bi-encoder`) | **`Cross-Encoder` (`vinai/phobert-base-v2`)** |
| :--- | :--- | :--- | :--- |
| **Cách xử lý 2 câu** | Đếm tần suất n-gram (1–2 gram), tính cosine. | Mã hóa độc lập $u = f(s_1)$, $v = f(s_2)$ → $\cos(u, v)$. | Ghép `[<s> s1 </s></s> s2 </s>]` vào **1 chuỗi duy nhất**. |
| **Tương tác giữa 2 câu** | Không (túi từ *Bag-of-Words*). | Chỉ tương tác ở tầng cuối qua 1 tích vô hướng. | **Full Cross-Attention** giữa mọi cặp token qua 12 tầng Transformer. |
| **Bẫy đảo vai trò & phủ định** | **Thất bại** (2 câu đảo từ có vector gần như y hệt). | **Yếu / bị trần kiến trúc** (mất thông tin quan hệ chéo). | **Mạnh nhất** (so đối chiếu trực tiếp từng vị trí chủ–vị, phủ định). |
| **Tốc độ & Mở rộng** | Siêu nhanh (`~0,04–0,13 ms/cặp`), $O(N)$ cho kho lớn. | Nhanh (`~4,8 ms/cặp`), hỗ trợ FAISS $O(N)$. | Chậm hơn khi quét kho ($O(N^2)$), `~5,2 ms/cặp` GPU. |
| **Vai trò trong hệ thống** | Baseline từ vựng / tầng lọc nhanh Top-K. | Baseline ngữ nghĩa / tầng truy hồi Top-K. | **Mô hình phân loại chính / tầng Reranker.** |

### Ghi chú thuyết trình (Mô tả chi tiết lý do chọn mô hình)
- **Vì sao chọn `Cross-Encoder` cho bài toán trọng tâm:** Bài toán phát hiện trùng lặp tiếng Việt có các cặp đối kháng trùng 90–100% từ vựng (`ViePAWS`, `AI_DoubleNeg`). Với `Bi-Encoder`, khi nén toàn bộ câu dài 30–50 từ thành một vector 768 chiều độc lập, mô hình không thể đối chiếu chi tiết từng cặp token giữa câu A và câu B. `Cross-Encoder` giải quyết triệt để điểm này nhờ ma trận *self-attention* nối trực tiếp mọi token của câu 1 sang mọi token của câu 2.
- **Vì sao chọn backbone `vinai/phobert-base-v2` (135M tham số):**
  1. Được tiền huấn luyện chuyên sâu trên **145 GB văn bản tiếng Việt** (bản v2 mở rộng lớn hơn bản v1), biểu diễn cú pháp và từ ghép tiếng Việt vượt trội so với các mô hình đa ngôn ngữ cùng kích thước (`mBERT`, `XLM-R base`).
  2. Tận dụng **tách từ tiếng Việt (`pyvi`)** để gộp đúng từ ghép (*"học_sinh"*, *"không_thể"*), giảm độ dài chuỗi token và giảm nhiễu phân tách âm tiết.
  3. Cân bằng tốt giữa **độ chính xác và chi phí phần cứng**: huấn luyện ổn định trên GPU tầm trung **4 GB VRAM (`RTX 3050 Ti Laptop GPU`)** khi kết hợp `fp16` + `gradient_checkpointing` (trong khi `PhoBERT-large` nặng ~370M tham số khó triển khai nhẹ trên phần cứng phổ thông).

---

## Slide 9: Phương pháp — Tiền xử lý Tiếng Việt & Đối xứng hóa Đầu vào

### Nội dung trên slide
- **Pipeline tiền xử lý chuẩn (`src/preprocessing.py` — `TextPreprocessor`):**
  1. Chuẩn hóa bảng mã **Unicode `NFC`** (thống nhất dấu thanh tiếng Việt).
  2. Xóa ký tự ẩn (`\u200b`, `\ufeff`...) và chuẩn hóa khoảng trắng.
  3. **Giữ nguyên chữ hoa/thường (`lowercase: false`)**: bảo toàn tên riêng, tổ chức, địa danh — khớp pretraining `vinai/phobert-base-v2`.
  4. **Tách từ tiếng Việt bằng `pyvi`** (`ViTokenizer.tokenize`): nối từ ghép bằng dấu `_` (VD: *"đại học"* → *"đại_học"*).
  5. **Khóa tính nhất quán bằng `fingerprint` (SHA-256)** lưu trong `metadata.json` để đảm bảo tiền xử lý lúc serving khớp 100% lúc train.
- **Cắt chuỗi & Đối xứng hóa 2 chiều (cải tiến then chốt từ v1 → v2 & `gop_3_bo`):**
  - `max_length = 256`, `truncation = longest_first`: ưu tiên cắt bớt câu dài hơn khi cặp câu vượt 256 token.
  - **Lúc huấn luyện (`bidirectional_augment: true`):** Đưa cả `(A, B)` và `(B, A)` vào tập train (`15.150` cặp gốc → **`30.287` mẫu hiệu dụng**).
  - **Lúc suy luận (`symmetry_mode: bidirectional_avg`):** Chạy forward 2 chiều rồi lấy trung bình xác suất sau Temperature Scaling:
    $$P_{\text{sym}}(A, B) = \frac{1}{2}\Big[\sigma\big(z(A, B)/T\big) + \sigma\big(z(B, A)/T\big)\Big]$$
    → Đảm bảo kết quả **bất biến hoàn toàn theo thứ tự nhập Câu 1 – Câu 2**.

---

## Slide 10: Phương pháp — Huấn luyện, Cân bằng Loss & Hiệu chuẩn Xác suất

### Nội dung trên slide
- **Sơ đồ Pipeline Huấn luyện & Đánh giá (`src/train_cross_encoder_gop_3_bo.py`):**
  ```text
  [data/gop_3_bo/train.json (15.150)] → TextPreprocessor (pyvi) + bidirectional_augment (30.287)
         │
         ▼  Fine-tune vinai/phobert-base-v2 (Weighted CE + label_smoothing=0.05)
  [Eval mỗi 0.5 epoch trên dev (1.986)] → Lưu best checkpoint theo dev ROC-AUC (ep2_step3786)
         │
         ▼  Hiệu chuẩn hậu huấn luyện trên dev (không chạm vào test)
  [Temperature Scaling (T = 1.0839)] → [Quét ngưỡng F1 trong [0.35, 0.65] → τ* = 0.4083]
         │
         ▼
  [Đánh giá độc lập trên 5 mặt cắt test: test, viepaws, viqp, vianli, double_neg]
  ```
- **Siêu tham số chính (giữ đồng nhất với `lan1_v2` để cô lập đúng tác động của dữ liệu mới):**
  - `seed = 42`, `lr = 2e-5` (AdamW, `weight_decay = 0.01`, linear warmup `10%`, `clip_grad_norm = 1.0`).
  - `batch_size = 4`, `grad_accum_steps = 8` (effective batch = `32`), `fp16 = true`, `gradient_checkpointing = true`.
  - **`label_smoothing = 0.05`:** Giảm hiện tượng logits quá cực đoan, giữ xác suất đầu ra tự nhiên.
- **Trọng số hàm mất mát theo nhóm khó (`type_loss_weights`):**
  - **`1.4`**: `np__role_permutation` *(nhóm yếu nhất ở `lan1_v2`)*, `viqp__pos_neg` *(câu hỏi đồng nghĩa có phủ định)*.
  - **`1.5`**: `vianli__contra_neg`, `vianli__equiv`, `ai__double_neg_pos`, `ai__double_neg_neg` *(nhóm đối kháng khó & cỡ mẫu nhỏ)*.
- **Hiệu chuẩn hậu huấn luyện trên `dev`:**
  - **Temperature Scaling (`Guo et al., ICML 2017`):** Tối ưu vô hướng $T$ giảm NLL trên `dev` → **`T = 1.0839`** (`dev ECE`: `0.0157 → 0.0142`).
  - **Chọn ngưỡng có giới hạn (`[0.35, 0.65]`):** Tránh tụt ngưỡng quá thấp gây bùng phát FP (khắc phục lỗi `τ = 0.2411` ở v1) → **`τ* = 0.4083`** (`dev Acc = 94.81%`, `dev F1 = 94.30%`).

### Ghi chú thuyết trình
- Giải thích diễn biến huấn luyện thực tế: trên GPU `RTX 3050 Ti 4GB`, `dev ROC-AUC` tăng nhanh và đạt đỉnh ngay ở **Epoch 1.5 (`ep2_step3786`, `dev AUC = 0.9867`)**, sau đó giảm dần qua Epoch 2.0–3.5 (`0.9865 → 0.9838 → 0.9819 → 0.9799`) trước khi dừng vì OOM ở cuối Epoch 4. Best checkpoint đã được lưu tự động ngay tại đỉnh hội tụ.

---

## Slide 11: Kết quả Giai đoạn 1 — So sánh Các Kiến trúc trên `ViePAWS` (`1.096` mẫu)

### Nội dung trên slide
*Thực nghiệm công bằng trên cùng bộ chuẩn `data/lan1` (`8.860` train / `1.106` dev / `1.096` test), tất cả mô hình đều chọn ngưỡng tối ưu F1 trên `dev`:*

| Mô hình | Fine-tune | Ngưỡng (`dev`) | Accuracy | Precision | Recall | F1 | ROC-AUC | Lỗi | Độ trễ (`ms/cặp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lan0` (PhoBERT gốc) | Không | `0.5000` | `49.73%` | `49.52%` | `47.44%` | `48.46%` | `0.4884` | `551` | `202.03` *(CPU)* |
| `TF-IDF + Cosine` | Không | `0.7130` | `50.09%` | `49.95%` | `97.99%` | `66.17%` | `0.5965` | `547` | **`0.1284`** *(CPU)* |
| `Bi-Encoder (Zero-shot)` | Không | `0.9356` | `66.88%` | `61.23%` | `91.39%` | `73.33%` | `0.7322` | `363` | `5.1528` *(GPU)* |
| `Bi-Encoder (Fine-tuned)` | Có | `0.8923` | `86.95%` | `84.21%` | `90.84%` | `87.40%` | `0.9430` | `143` | `4.7755` *(GPU)* |
| `Cross-Encoder v1` (`canonical`) | Có | `0.2411` | `93.16%` | `91.24%` | `95.42%` | `93.29%` | `0.9796` | `75` | — |
| **`Cross-Encoder v2 (lan1_v2)`** | **Có** | `0.4269` | **`93.89%`** | **`91.80%`** | **`96.34%`** | **`94.01%`** | **`0.9813`** | **`67`** | `5.2316` *(GPU)* |

- **Ví dụ thực tế Cross-Encoder thắng cả TF-IDF và Bi-Encoder Fine-tuned (trích [comparison_report.md](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/comparison_report.md)):**
  - *Đảo vai trò (`y=0`):* *"Bolsonaro phủ nhận đã nói **phụ nữ** nên nhận ít lương hơn **đàn ông**"* ↔ *"…**đàn ông** nên nhận ít lương hơn **phụ nữ**"* → `TF-IDF: 0.945` ❌ · `Bi-Enc (FT): 0.965` ❌ · **`Cross-Enc: 0.050` ✅**
  - *Đổi bối cảnh (`y=0`):* *"Sân bay Hoàng Hoa Trường Sa là trung tâm **khu vực**…"* ↔ *"…trung tâm **quốc tế**…"* → `TF-IDF: 0.880` ❌ · `Bi-Enc (FT): 0.939` ❌ · **`Cross-Enc: 0.067` ✅**
- **Ghi chú ký hiệu trên slide:** `lan0` = PhoBERT gốc **chưa fine-tune** (mốc trước huấn luyện); `lan1` (`v1` / `lan1_v2`) = mô hình đã **fine-tune Giai đoạn 1 chỉ trên 1 bộ `ViePAWS`** (`v2` bổ sung `bidirectional_avg`, `label_smoothing`, trọng số `role_permutation`).
- **Ảnh chèn slide:** [01_overall_metrics_comparison.png](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/charts/01_overall_metrics_comparison.png) · [03_type_breakdown_and_latency.png](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/charts/03_type_breakdown_and_latency.png)

---

## Slide 12: Kết quả Giai đoạn 2 — So sánh 6 Mô hình trên 5 Mặt cắt `data/gop_3_bo/`

### Nội dung trên slide
| Mặt cắt Test | Số mẫu | `lan0_gop_3_bo` (PhoBERT gốc) | `tfidf_gop_3_bo` (TF-IDF) | `lan0_v2` (Bi-Enc gốc) | `lan1_v2` (CE cũ 1 bộ) | `bi_encoder_gop_3_bo` (Bi-Enc FT 3 bộ) | **`gop_3_bo` (CE mới 3 bộ)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test` (tổng hợp)** | `2.328` | `50.30%` / `47.14%` / `0.5023` | `65.85%` / `71.54%` / `0.6442` | `66.37%` / `73.54%` / `0.7659` | `81.66%` / `81.44%` / `0.9033` | `89.91%` / `89.44%` / `0.9587` | **`96.05%` / `95.77%` / `0.9914`** |
| **`test_viepaws`** | `1.096` | `49.73%` / `48.46%` / `0.4884` | `49.82%` / `66.50%` / `0.5975` | `49.91%` / `66.54%` / `0.7322` | `93.89%` / `94.01%` / `0.9813` | `85.31%` / `86.37%` / `0.9407` | **`95.44%` / `95.43%` / `0.9886`** |
| **`test_viqp`** | `1.000` | `49.80%` / `47.93%` / `0.5199` | `87.30%` / `86.53%` / `0.9399` | `92.70%` / `93.15%` / `0.9905` | `77.20%` / `77.15%` / `0.8325` | `94.20%` / `93.91%` / `0.9941` | **`97.20%` / `97.19%` / `0.9965`** |
| **`test_vianli`** | `160` | `55.62%` / `7.79%` / `0.4420` | `48.75%` / `18.00%` / `0.7007` | `21.88%` / `13.79%` / `0.8567` | `45.00%` / `10.20%` / `0.4993` | `91.25%` / `36.36%` / `0.7147` | **`93.75%` / `37.50%` / `0.7493`** |
| **`test_double_neg`** | `72` | `54.17%` / `58.23%` / `0.5023` | `50.00%` / `66.67%` / `0.3032` | `50.00%` / `66.67%` / `0.4676` | `38.89%` / `48.84%` / `0.3063` | **`97.22%` / `97.14%` / `0.9985`** | `94.44%` / `94.12%` / `0.9977` |

*(Mỗi ô hiển thị `Acc / F1 / ROC-AUC`.)*

- **Điểm nhấn rút ra:**
  - `gop_3_bo` (Cross-Encoder) đạt đỉnh tổng thể **`96.05%` Acc / `95.77%` F1**, vượt **`bi_encoder_gop_3_bo` (`+6.14%` Acc, đặc biệt `+10.13%` trên `ViePAWS`)** và vượt `lan1_v2` **`+14.39%` Acc** (giảm lỗi `427 → 235 → 92`).
  - `bi_encoder_gop_3_bo` nhảy vọt từ `66.37% → 89.91%` (mạnh trên `ViQP` `94.20%` và `AI_DoubleNeg` **`97.22%`** với tốc độ `1.99–3.31 ms/cặp`), nhưng vẫn gặp trần kiến trúc trên bẫy đảo từ `ViePAWS` (`85.31%`).
  - `lan1_v2` bộc lộ rõ **lệch miền (*domain shift*)** ngoài `ViePAWS`; `TF-IDF` và `Bi-Encoder Zero-shot` sụp đổ về `~50%` ở `ViePAWS` và `AI_DoubleNeg`.
- **Ghi chú ký hiệu trên slide:** `lan0_gop_3_bo` = PhoBERT gốc chưa fine-tune; `lan0_v2` = Bi-Encoder chưa fine-tune (Zero-shot); `lan1_v2` = Cross-Encoder fine-tune Giai đoạn 1 trên 1 bộ `ViePAWS`; `bi_encoder_gop_3_bo` = Bi-Encoder fine-tune Giai đoạn 2 trên 3 bộ gộp; `gop_3_bo` = Cross-Encoder fine-tune Giai đoạn 2 trên 3 bộ gộp.

---

## Slide 13: Đối chiếu Công bố Khoa học & Hiệu năng trên từng Nhóm Khó

### Nội dung trên slide
- **Đối chiếu trên đúng `1.096` mẫu `ViePAWS test` với bài báo *ViePAWS (MAPR 2026)*:**

| Mô hình | Dữ liệu huấn luyện | Accuracy | F1 | ROC-AUC | ECE | Lỗi (`FP + FN`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `PhoBERTbase` *(bài báo ViePAWS)* | `ViePAWS` (`8.860`) | `91.61%` | — | — | — | — |
| `PhoBERTlarge` *(bài báo ViePAWS)* | `ViePAWS` (`8.860`) | `92.52%` | — | — | — | — |
| `bi_encoder_gop_3_bo` *(đồ án, Bi-Enc FT)* | 3 bộ gộp (`15.150`) | `85.31%` | `86.37%` | `0.9407` | — | `161` (`125 + 36`) |
| `lan1_v2` *(đồ án, cùng tập train)* | `ViePAWS` (`8.860`) | `93.89%` | `94.01%` | `0.9813` | `0.0315` | `67` (`47 + 20`) |
| **`gop_3_bo` (đồ án, 3 bộ gộp)** | **3 bộ gộp (`15.150`)** | **`95.44%`** | **`95.43%`** | **`0.9886`** | **`0.0097`** | **`50`** (`26 + 24`) |

- **Cải thiện nổi bật theo nhóm `type` (`lan1_v2` → `gop_3_bo`):**
  - `np__role_permutation`: `86.98% → 92.19%` (**`+5.21%`**) · `np__action_permutation`: `92.74% → 98.32%` (**`+5.59%`**)
  - `viqp__pos`: `78.92% → 98.59%` (**`+19.67%`**) · `viqp__hard_neg`: `77.40% → 97.40%` (**`+20.00%`**) · `viqp__pos_neg`: `65.75% → 87.67%` (**`+21.92%`**)
  - `vianli__contra_neg`: `45.12% → 98.78%` (**`+53.66%`**) · `vianli__contra_other`: `44.12% → 97.06%` (**`+52.94%`**)
  - `ai__double_neg_neg`: `19.44% → 100.00%` (**`+80.56%`**, `0` FP) · `ai__double_neg_pos`: `58.33% → 88.89%` (**`+30.56%`**)
- **Kiểm chứng tổng quát hóa & hiệu chuẩn trên `test` tổng (`2.328` mẫu):**
  - **`unseen` (`1.819` mẫu):** **`96.32%`** Acc / `95.93%` F1 > **`seen` (`509` mẫu):** `95.09%` Acc (so với `lan1_v2` tụt `91.94% → 78.78%`).
  - **`ECE` sau TS:** **`0.0090`** (giảm gần 9 lần so với `0.0794` của `lan1_v2`); ngưỡng mặc định `0.5000` đạt `96.01%` Acc (rất ổn định).

---

## Slide 14: Ví dụ Đối chiếu Điểm số Thực tế Giữa 5 Mô hình (`data/gop_3_bo/test.json`)

### Nội dung trên slide
*Chấm trực tiếp trên 7 cặp câu thật thuộc cả 4 nguồn (`TF-IDF thr=0.448` · `Bi-Enc gốc thr=0.500` · `lan1_v2 thr=0.427` · `Bi-Enc FT thr=0.856` · **`gop_3_bo thr=0.408`**):*

| Nhóm (`type`) | Nhãn | Cặp câu kiểm thử thật | `TF-IDF` | `Bi-Enc gốc` | `lan1_v2` | `Bi-Enc FT` | **`gop_3_bo`** |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `np__role_permutation` | `0` | *"Nhiệm vụ thiết kế nhà thờ **được giao cho** kiến trúc sư Christopher Wren…"* ↔ *"Kiến trúc sư Christopher Wren **giao** nhiệm vụ thiết kế…"* | `0.930` ❌ | `0.982` ❌ | `0.939` ❌ | `0.932` ❌ | **`0.031` ✅** |
| `viqp__pos` | `1` | *"Người tên Elon Musk là ai?"* ↔ *"Elon Musk là người nào?"* | `0.612` ✅ | `0.923` ✅ | `0.070` ❌ | `0.986` ✅ | **`0.972` ✅** |
| `viqp__pos_neg` | `1` | *"Cần tránh làm gì khi bị ong chích?"* ↔ *"Khi bị ong đốt không nên làm gì?"* | `0.452` ✅ | `0.875` ✅ | `0.327` ❌ | `0.903` ✅ | **`0.967` ✅** |
| `viqp__hard_neg` | `0` | *"Tác dụng của vitamin K là gì?"* ↔ *"ART có tác dụng như thế nào?"* | `0.175` ✅ | `0.580` ❌ | `0.927` ❌ | `0.402` ✅ | **`0.032` ✅** |
| `vianli__contra_neg` | `0` | *""10 năm nữa ư, chắc là không", Tim Cook đáp."* ↔ *"Ông Cook cho rằng nó sẽ diễn ra sau 10 năm."* | `0.119` ✅ | `0.794` ❌ | `0.860` ❌ | `0.668` ✅ | **`0.032` ✅** |
| `ai__double_neg_pos` | `1` | *"Đội bóng **buộc phải** giành chiến thắng…"* ↔ *"Đội bóng **không thể không** giành chiến thắng…"* | `0.818` ✅ | `0.927` ✅ | `0.064` ❌ | `0.876` ✅ | **`0.966` ✅** |
| `ai__double_neg_neg` | `0` | *"**Không ai** từng ghé quán phở này **mà không** khen nước dùng…"* ↔ *"**Không ai** từng ghé quán phở này khen nước dùng…"* | `0.933` ❌ | `0.991` ❌ | `0.944` ❌ | `-0.004` ✅ | **`0.032` ✅** |

> **Nhận xét trực quan:** `Bi-Enc FT` (`bi_encoder_gop_3_bo`) khắc phục được 6/7 bẫy (kể cả phủ định kép `-0.004`), nhưng vẫn bị đánh lừa ở bẫy đảo chủ–bị động (`0.932` ❌); chỉ duy nhất **`gop_3_bo` Cross-Encoder** giải quyết trọn vẹn 7/7 (`0.031` ✅).

---

## Slide 15: Kiến trúc Hệ thống Triển khai & Demo Ứng dụng

### Nội dung trên slide
- **Kiến trúc ứng dụng (`run_web.py`):**
  ```text
  [Streamlit UI (app/demo.py)]  ◄── HTTP/JSON ──►  [FastAPI Backend (api/main.py)]
                                                         │  GET /health · /models
                                                         │  POST /api/v1/check-pair
                                                         ▼
                                    [TextPreprocessor (pyvi) + Fast-path giống hệt]
                                                         │
                                                         ▼
                                    [PhoBERT Cross-Encoder (bidirectional_avg, T, τ*)]
  ```
- **Tính năng giao diện Demo:** Nhập trực tiếp 2 câu tiếng Việt, chuyển đổi các phiên bản mô hình, tùy chỉnh ngưỡng quyết định `τ`, xem xác suất trùng ý và độ trễ (`ms`).
- **Kiến nghị kiến trúc triển khai thực tế quy mô lớn:**
  - Dùng mô hình **2 tầng (Retrieve & Rerank)**: lọc nhanh Top-K ứng viên bằng `TF-IDF` (`0,04 ms/cặp`) hoặc **`bi_encoder_gop_3_bo`** (`1,99–3,31 ms/cặp`, `94.20%` trên `ViQP`) + FAISS ($O(N)$), sau đó dùng **`gop_3_bo` Cross-Encoder** chấm điểm chính xác cuối cùng.

---

## Slide 16: Phân tích Lỗi & Kiểm thử Ngoài miền (*Out-of-domain Stress Test*)

### Nội dung trên slide
- **Giải thích 2 điểm cần lưu ý trên `data/gop_3_bo/test.json`:**
  1. `test_vianli` có `Accuracy = 93.75%` nhưng `F1 = 37.50%`: do mất cân bằng cực mạnh (`150` nhãn `0` vs `10` nhãn `1`) và một số cặp `vianli__equiv` gốc bị lệch số liệu (*"gần 700 triệu"* vs *"gần 1 tỷ"*).
  2. Một vài ca FP ở `viqp__hard_neg` vô tình đồng nghĩa do ghép khác cụm tự động (*"Khối u nặng bao nhiêu?"* vs *"Khối u có trọng lượng là bao nhiêu?"*).
- **Kiểm thử ngoài miền trên `hard_pairs` (`224` cặp câu ngắn đời thường — không dùng khi train):**
  - `gop_3_bo` (`62.50%`: **`13 FP` / `71 FN`**) vs `lan1_v2` (`73.21%`: `23 FP` / `37 FN`).
  - **Điểm mạnh:** Giảm gần một nửa báo trùng nhầm (**`FP: 23 → 13`**, đạt **`0 FP`** ở cả `negation` và `condition`).
  - **Nguyên nhân tăng FN (đo trực tiếp từ `gop_3_bo/train.json`):**
    - *Đường tắt 1:* Trong câu trần thuật có `Jaccard < 0.5`, tập train có **`687` nhãn `0` vs chỉ `1` nhãn `1` (`99.85%` nhãn `0`)** → mô hình quá khắt khe với câu ngắn paraphrase ít trùng từ (*"Phòng tập cho phép mang thú cưng"* ↔ *"Được đưa vật nuôi vào phòng tập"*: `0.046`).
    - *Đường tắt 2:* Trong câu hỏi có `Jaccard ≥ 0.7`, tập train có **`705` nhãn `1` vs chỉ `3` nhãn `0` (`99.58%` nhãn `1`)** → báo trùng nhầm câu hỏi đảo chiều (*"chuyển tiền từ ví sang thẻ?"* vs *"từ thẻ sang ví?"*: `0.974`).

---

## Slide 17: Kết luận & Hướng phát triển

### Nội dung trên slide
- **3 kết quả chính đạt được:**
  1. **Dữ liệu:** Xây dựng thành công bộ gộp đa nguồn `data/gop_3_bo/` (`19.464` cặp, `98,42%` văn bản gốc từ 3 benchmark công khai, `0%` rò rỉ, cân bằng 4 chiều).
  2. **Mô hình:** `PhoBERT Cross-Encoder` (`gop_3_bo`) đạt **`96.05%` Acc / `95.77%` F1 / `0.9914` AUC / `0.0090` ECE** trên tập test tổng, vượt mọi baseline và nâng mốc `ViePAWS` lên **`95.44%`** (vượt `PhoBERTbase/large` của *ViePAWS MAPR 2026*).
  3. **Hệ thống:** Đóng gói hoàn chỉnh REST API `FastAPI` + giao diện demo `Streamlit`.
- **Hướng phát triển tiếp theo:**
  1. **Vá 2 lát cắt lệch `Jaccard`:** Bổ sung cặp câu trần thuật đồng nghĩa ít trùng từ (`label = 1, Jaccard < 0.5`) và cặp câu hỏi đảo vai trò trùng nhiều từ (`label = 0, Jaccard ≥ 0.7`).
  2. **Mở rộng miền dữ liệu:** Chuẩn hóa văn bản teencode, viết tắt, mất dấu và các phép quy đổi lịch/số đời thường.
  3. **Triển khai 2 tầng hoàn chỉnh:** Tích hợp chỉ mục `FAISS` (`Bi-Encoder`) + tầng `Reranker` (`gop_3_bo`) cho kho FAQ thực tế.

---

## Slide 18: Tài liệu Tham khảo Chính

1. **ViePAWS:** Sang Quang Nguyen, Kiet Van Nguyen, Ngan Luu-Thuy Nguyen, D. D. Le — *ViePAWS: A Vietnamese Adversarial Dataset for Paraphrase Identification under LLM-based Word Scrambling*, **MAPR 2026**.
2. **ViQP:** Sang Quang Nguyen et al. — *ViQP: Dataset for Vietnamese Question Paraphrasing*, **MAPR 2023**.
3. **ViANLI:** Tin Van Huynh, Kiet Van Nguyen, Ngan Luu-Thuy Nguyen — *A New Benchmark Dataset and Mixture-of-Experts Language Models for Adversarial Natural Language Inference in Vietnamese*, **Expert Systems with Applications / arXiv:2406.17716**, 2024.
4. **PhoBERT:** Dat Quoc Nguyen, Anh Tuan Nguyen — *PhoBERT: Pre-trained language models for Vietnamese*, **Findings of EMNLP 2020**.
5. **PAWS:** Yuan Zhang, Jason Baldridge, Luheng He — *PAWS: Paraphrase Adversaries from Word Scrambling*, **NAACL-HLT 2019**.
6. **Sentence-BERT & Augmented SBERT:** Nils Reimers, Iryna Gurevych (**EMNLP 2019**); Nandan Thakur et al. (**NAACL-HLT 2021**).
7. **Shortcut Learning & Debiasing:** R. Thomas McCoy et al. (*HANS*, **ACL 2019**); Prasetya Ajie Utama et al. (**EMNLP 2020**); Md Mosharaf Hossain et al. (**EMNLP 2020**).
8. **Temperature Scaling:** Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger — *On Calibration of Modern Neural Networks*, **ICML 2017**.
