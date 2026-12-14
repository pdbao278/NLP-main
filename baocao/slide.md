# Nội dung Slide Báo cáo Đồ án: Phát hiện Câu trùng lặp / Đồng nghĩa Tiếng Việt

> **Nguồn số liệu & biểu đồ:** [README.md](file:///e:/NLP-main/baocao/README.md) · [dataset.md](file:///e:/NLP-main/baocao/dataset.md) · [ketqua.md](file:///e:/NLP-main/baocao/ketqua.md) · [ketqua_chi_tiet.md](file:///e:/NLP-main/baocao/ketqua_chi_tiet.md) · [du_lieu_va_phuong_phap_gop.md](file:///e:/NLP-main/du_lieu_va_phuong_phap_gop.md)  
> **Cấu trúc:** 17 Slide ngắn gọn (kèm ghi chú thuyết trình trọng tâm).

### Quy ước Ký hiệu Phiên bản

| Ký hiệu | Kiến trúc & Dữ liệu | Vai trò |
| :--- | :--- | :--- |
| **`lan0`** / **`lan0_gop_3_bo`** | `vinai/phobert-base-v2` gốc chưa fine-tune (`thr=0.5`) | Baseline trước huấn luyện trên `ViePAWS` / bộ 3 gộp |
| **`lan0_v2`** | `vietnamese-bi-encoder` gốc (*Zero-shot* cosine) | Baseline ngữ nghĩa chưa fine-tune |
| **`tfidf_gop_3_bo`** | `TF-IDF` (1–2 gram, `159.012` vocab) + Cosine (`thr=0.4475`) | Baseline từ vựng tốc độ cao (`0.038 ms/cặp`) |
| **`lan1`** (`v1` / **`lan1_v2`**) | PhoBERT Cross-Encoder fine-tune **1 bộ `ViePAWS`** (`v2`: `bidirectional_avg`, `T=1.2691`, `thr=0.4269`) | Giai đoạn 1 — mốc đối chứng lệch miền ngoài `ViePAWS` |
| **`bi_encoder_gop_3_bo`** | `vietnamese-bi-encoder` fine-tune **3 bộ gộp** (`margin=0.5`, `thr=0.8562`) | Đối chứng công bằng Bi-Encoder (`3.31 ms/cặp`, tầng *Retrieve*) |
| **`gop_3_bo`** *(Chính)* | PhoBERT Cross-Encoder fine-tune **3 bộ gộp** (`15.150` cặp, `T=1.0839`, `thr=0.4083`) | **Mô hình chính cuối cùng** (`96.05%` Acc trên `test` tổng) |

---

## Slide 1: Trang bìa

- **Đề tài:** Phát hiện Câu trùng lặp / Đồng nghĩa Tiếng Việt bằng **PhoBERT Cross-Encoder** trên Dữ liệu Đa nguồn Đối kháng
- **Thông tin:** Sinh viên / Nhóm thực hiện · Giảng viên hướng dẫn · Môn học / Năm học

---

## Slide 2: Bài toán, Ứng dụng & Thách thức

- **Bài toán:** Nhận cặp câu tiếng Việt `(Câu 1, Câu 2)` → dự đoán xác suất trùng ý $p \in [0, 1]$ và nhãn nhị phân (`1`: trùng ý / `0`: khác ý).
- **Ứng dụng:** Gợi ý FAQ & chống trùng câu hỏi · Lọc trùng tin tức/câu viết lại · Tầng chấm lại (*Reranker*) cho Tìm kiếm / Chatbot / RAG.
- **3 thách thức khiến so khớp từ khóa thất bại:**
  1. **Đảo vai trò:** Cùng từ nhưng đổi chủ thể – đối tượng (*"An giúp Bình"* ≠ *"Bình giúp An"*).
  2. **Khác mục đích hỏi:** Cùng chủ đề nhưng hỏi khác ý (*"Khám ở đâu?"* ≠ *"Khám ngày nào?"*).
  3. **Phủ định đơn & kép:** *"không/chưa"* đảo nghĩa, nhưng *"không thể không..."* lại tương đương khẳng định.

> **Ghi chú:** `TF-IDF` và `Bi-Encoder` thường chấm `0.90–0.99` cho cặp đảo chủ–tân ngữ hoặc phủ định kép vì mặt chữ gần như trùng khớp.

---

## Slide 3: Mục tiêu & Phạm vi Đề tài

- **Phạm vi:**
  - *Hỗ trợ:* Văn viết tiếng Việt chuẩn có dấu, `max_length = 256` token/cặp, bất biến thứ tự `(A, B) ≡ (B, A)`, xác suất đã hiệu chuẩn.
  - *Chưa xử lý:* Chat nhiều teencode/viết tắt/mất dấu; truy hồi trực tiếp kho triệu câu không qua tầng lọc.
- **3 mục tiêu cốt lõi:**
  1. Xây dựng tập dữ liệu đa nguồn cân bằng, `0%` rò rỉ, vá 3 điểm mù dữ liệu đơn nguồn.
  2. So sánh công bằng 3 kiến trúc: **`TF-IDF`**, **`Bi-Encoder`**, **`Cross-Encoder`**.
  3. Huấn luyện **`gop_3_bo`** vượt các baseline nội bộ và công bố *ViePAWS (MAPR 2026)*.

---

## Slide 4: Điểm mù Ban đầu (`lan1`) & Khảo sát 3 Bộ Gốc

- **3 điểm mù khi chỉ train trên `ViePAWS` (`8.860` train / `1.106` dev / `1.096` test):**
  1. **Thiếu câu hỏi:** Chỉ `8` mẫu có `?` (`0,1%`).
  2. **Thiếu phủ định lệch 1 vế:** Chỉ `1,4%` phủ định XOR; thiên về văn phong Wikipedia dài (`mean = 27,7` từ).
  3. **Thiếu phủ định kép:** Chỉ `1` cặp trong toàn bộ tập train.

| Bộ gốc | Quy mô | Nhãn gốc | Điểm mạnh | Điểm yếu |
| :--- | :---: | :---: | :--- | :--- |
| **`ViePAWS`** *(MAPR 2026)* | `11.062` cặp | Trùng / Khác ý (~50/50) | Giàu câu bẫy đảo vai trò, đổi hành động, ngữ cảnh | Chủ yếu văn Wikipedia, gần như không có câu hỏi |
| **`ViQP`** *(MAPR 2023)* | `2.907` nhóm câu hỏi | Chỉ có **Trùng ý** | 100% câu hỏi tự nhiên, ngắn gọn (`12,5` từ/câu) | Không có cặp khác ý, thiếu tập kiểm tra (`dev`), file gốc lặp nhiều |
| **`ViANLI`** *(2024)* | `10.012` cặp | 3 nhãn *(Suy diễn / Trái nghĩa / Trung lập)* | Nhiều câu phủ định và trái nghĩa khó | Chưa phải nhãn trùng/khác ý; nhiều cặp chỉ suy ra 1 chiều, chưa đồng nghĩa |

- **Ảnh chèn slide:** [04_truoc_ca_3_bo.png](file:///e:/NLP-main/baocao/bieudo/dataset/04_truoc_ca_3_bo.png)

---

## Slide 5: Cách Gộp & Cân bằng Dữ liệu

- **Mục tiêu:** Không để trùng câu giữa tập học và tập kiểm thử; cân bằng tỷ lệ **trùng ý / khác ý** chung, cũng như riêng cho **câu hỏi** và **câu phủ định**.
- **Xử lý từng nguồn:**
  - **`ViePAWS`:** Giữ nguyên hoàn toàn bộ gốc.
  - **`ViQP` (Câu hỏi):** Chia riêng theo từng nhóm câu hỏi; ghép thêm cặp **khác ý** từ các câu hỏi gần giống mặt chữ nhưng hỏi khác nội dung.
  - **`ViANLI` (Mâu thuẫn):** Bỏ các cặp trung lập; lấy cặp **trái nghĩa** làm nhãn `0` và lọc giữ cặp thật sự **đồng nghĩa** làm nhãn `1`.
  - **Phủ định kép (`AI_DoubleNeg`):** Bổ sung `180` tình huống *(khẳng định – phủ định kép – phủ định đơn)* để mô hình phân biệt đúng nghĩa.
- **Ảnh chèn slide:** [08_so_do_gop_3_bo.png](file:///e:/NLP-main/baocao/bieudo/dataset/08_so_do_gop_3_bo.png) · [02_bieu_do_viqp.png](file:///e:/NLP-main/baocao/bieudo/dataset/02_bieu_do_viqp.png) · [03_bieu_do_vianli.png](file:///e:/NLP-main/baocao/bieudo/dataset/03_bieu_do_vianli.png) · [07_bieu_do_ai_double_neg.png](file:///e:/NLP-main/baocao/bieudo/dataset/07_bieu_do_ai_double_neg.png)

---

## Slide 6: Tổng quan Bộ Dữ liệu Sau Gộp (`data/gop_3_bo/`)

| Nguồn | `Train` | `Dev` | `Test` | Tỷ trọng `Train` | Vai trò |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ViePAWS`** | 8.860 | 1.106 | 1.096 | **58,5%** | Đối kháng đảo trật tự từ |
| **`ViQP`** | 4.800 | 670 | 1.000 | **31,7%** | Câu hỏi tự nhiên & phạm vi hỏi (`50/50`) |
| **`ViANLI`** | 1.250 | 162 | 160 | **8,3%** | Phủ định đơn & mâu thuẫn ngữ nghĩa |
| **`AI_DoubleNeg`** | 240 | 48 | 72 | **1,6%** | Phủ định kép đối chứng (`50/50`) |
| **TỔNG** | **15.150** | **1.986** | **2.328** | **100%** | **`19.464` cặp (`77,8% / 10,2% / 12,0%`)** |

- **Kiểm chứng chất lượng:**
  - **`98,42%`** tập train là văn bản gốc từ 3 benchmark công khai; chỉ **`1,58%`** tăng cường phủ định kép.
  - Tỷ lệ nhãn `1` (`train/dev/test`): tổng `46,65% / 45,92% / 46,91%`; nhóm `?`: **`49,99% / 49,93% / 50,05%`**; nhóm phủ định: `42,57% / 38,44% / 45,78%`.
  - Rò rỉ chéo `train ↔ dev ↔ test`: **`0 / 0 / 0`** · Độ dài cặp `s1+s2` (`mean = 45,2`, `P95 = 96` từ) → **`>99,8%` gọn trong `256` token**.
- **Ảnh chèn slide:** [05_sau_ca_3_bo.png](file:///e:/NLP-main/baocao/bieudo/dataset/05_sau_ca_3_bo.png) · [06_so_sanh_truoc_sau.png](file:///e:/NLP-main/baocao/bieudo/dataset/06_so_sanh_truoc_sau.png)

---

## Slide 7: Ví dụ Mẫu Dữ liệu Thực tế trong `data/gop_3_bo/`

| Nguồn | Loại mẫu | Nhãn | Câu 1 | Câu 2 |
| :--- | :--- | :---: | :--- | :--- |
| **`ViePAWS`** | Đồng nghĩa | `1` | …cỗ quan tài được **chở vào**. | …cỗ quan tài được **đưa vào**. |
| **`ViePAWS`** | Đảo vai trò | `0` | Buổi tối **bà** thích chơi dương cầm cho **các con** nghe. | Buổi tối **các con** thích chơi dương cầm cho **bà** nghe. |
| **`ViePAWS`** | Đổi hành động / ngày | `0` | Ông Lâm **mặc** vest… / ngày **7** tháng 12 | Ông Lâm **cầm** vest… / ngày **8** tháng 12 |
| **`ViQP`** | Câu hỏi đồng nghĩa | `1` | Bệnh nhân quê ở đâu? | Bệnh nhân quê ở nơi nào? |
| **`ViQP`** | Câu hỏi có phủ định | `1` | **Cần tránh** làm gì khi bị ong chích? | Khi bị ong đốt **không nên** làm gì? |
| **`ViQP`** | Câu hỏi khác ý | `0` | Nơi bệnh nhân **đến khám bệnh**? *(địa điểm)* | Bệnh nhân đến khám **ngày nào**? *(thời gian)* |
| **`ViANLI`** | Trái nghĩa (phủ định) | `0` | "10 năm nữa ư, **chắc là không**", Tim Cook đáp. | Ông Cook cho rằng nó **sẽ diễn ra** sau 10 năm. |
| **`AI_DoubleNeg`** | Phủ định kép (đồng nghĩa) | `1` | Đội bóng **buộc phải** thắng ở lượt cuối… | Đội bóng **không thể không** thắng ở lượt cuối… |
| **`AI_DoubleNeg`** | Phủ định kép (trái nghĩa) | `0` | **Không ai** ghé quán **mà không** khen nước dùng. | **Không ai** ghé quán khen nước dùng. |

---

## Slide 8: Lựa chọn Kiến trúc — Vì sao chọn Cross-Encoder?

| Tiêu chí | `TF-IDF + Cosine` | `Bi-Encoder` | **`Cross-Encoder` (`phobert-base-v2`)** |
| :--- | :--- | :--- | :--- |
| **Cơ chế** | Đếm n-gram (1–2) → cosine | Mã hóa riêng $u=f(s_1), v=f(s_2)$ → $\cos(u,v)$ | Ghép `[<s> s1 </s></s> s2 </s>]` vào 1 chuỗi |
| **Tương tác 2 câu** | Không (*Bag-of-Words*) | Chỉ ở tầng cuối (1 tích vô hướng) | **Full Cross-Attention** mọi cặp token (12 tầng) |
| **Bẫy đảo từ & phủ định** | Thất bại | Bị trần kiến trúc | **Mạnh nhất** (đối chiếu trực tiếp từng vị trí) |
| **Tốc độ & Vai trò** | `~0,04 ms` · Lọc nhanh $O(N)$ | `~3,3–4,8 ms` · Truy hồi FAISS $O(N)$ | `~5,2 ms` (GPU) · **Phân loại chính / Reranker** |

> **Ghi chú chọn `vinai/phobert-base-v2` (135M tham số):**
>
> 1. Tiền huấn luyện chuyên sâu **145 GB** văn bản tiếng Việt, mạnh cú pháp & từ ghép hơn mô hình đa ngôn ngữ (`mBERT`/`XLM-R base`).
> 2. Kết hợp tách từ `pyvi` giảm nhiễu phân tách âm tiết.
> 3. Huấn luyện ổn định trên GPU **4 GB VRAM (`RTX 3050 Ti`)** nhờ `fp16` + `gradient_checkpointing`.

---

## Slide 9: Tiền xử lý Tiếng Việt & Đối xứng hóa 2 Chiều

- **Tiền xử lý nhất quán ([preprocessing.py](file:///e:/NLP-main/src/preprocessing.py)):**
  1. Chuẩn hóa **Unicode `NFC`**, xóa ký tự ẩn & khoảng trắng thừa.
  2. **Giữ chữ hoa/thường (`lowercase: false`)** để bảo toàn tên riêng (khớp PhoBERT v2).
  3. **Tách từ `pyvi`** (*"đại học"* → *"đại_học"*), khóa cấu hình bằng **SHA-256 `fingerprint`** trong `metadata.json`.
  4. Cắt chuỗi `max_length = 256` (`longest_first`).
- **Đối xứng hóa 2 chiều (cải tiến từ v1 → v2 & `gop_3_bo`):**
  - **Train (`bidirectional_augment`):** Đưa cả `(A, B)` và `(B, A)` (`15.150` → **`30.287` mẫu hiệu dụng**).
  - **Infer (`bidirectional_avg`):** Lấy trung bình xác suất 2 chiều sau Temperature Scaling → bất biến tuyệt đối theo thứ tự nhập:
    $$P_{\text{sym}}(A, B) = \frac{1}{2}\Big[\sigma\big(z(A, B)/T\big) + \sigma\big(z(B, A)/T\big)\Big]$$

---

## Slide 10: Huấn luyện, Cân bằng Loss & Hiệu chuẩn Xác suất

```text
[train.json (15.150)] → pyvi + bidirectional (30.287) → PhoBERT (Weighted CE + LS=0.05)
                                                               │ Eval mỗi 0.5 epoch trên dev (1.986)
[5 mặt cắt test] ◄── [TS: T=1.0839 → Quét ngưỡng τ*=0.4083] ◄── [Best ckpt theo dev AUC: ep2_step3786]
```

- **Siêu tham số chính (đồng nhất với `lan1_v2`):** `seed=42`, `lr=2e-5` (AdamW, warmup `10%`, `clip=1.0`), effective batch `32` (`4×8`), `fp16`, `gradient_checkpointing`, `label_smoothing=0.05`.
- **Tăng trọng số phạt cho các nhóm khó:**
  - **`1.4×`**: Đảo vai trò, câu hỏi đồng nghĩa có phủ định.
  - **`1.5×`**: Mâu thuẫn / tương đương (`ViANLI`), phủ định kép.
- **Hiệu chuẩn hậu huấn luyện trên `dev` (không chạm `test`):**
  - **Temperature Scaling:** **`T = 1.0839`** (`dev ECE: 0.0157 → 0.0142`).
  - **Ngưỡng giới hạn trong `[0.35, 0.65]`:** **`τ* = 0.4083`** (`dev Acc = 94.81%`, `dev F1 = 94.30%`), tránh tụt ngưỡng gây bùng FP như v1 (`0.2411`).

> **Ghi chú:** Trên `RTX 3050 Ti 4GB`, `dev AUC` đạt đỉnh ở **Epoch 1.5 (`0.9867`, `ep2_step3786`)** rồi giảm dần qua Epoch 2.0–3.5; best checkpoint được lưu tự động ngay tại đỉnh hội tụ.

---

## Slide 11: Kết quả Giai đoạn 1 — So sánh Kiến trúc trên `ViePAWS` (`1.096` mẫu)

| Mô hình | Fine-tune | Ngưỡng (`dev`) | Accuracy | F1 | ROC-AUC | Lỗi | Độ trễ (`ms/cặp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lan0` (PhoBERT gốc) | Không | `0.5000` | `49.73%` | `48.46%` | `0.4884` | `551` | `202.03` *(CPU)* |
| `TF-IDF + Cosine` | Không | `0.7130` | `50.09%` | `66.17%` | `0.5965` | `547` | **`0.13`** *(CPU)* |
| `Bi-Encoder (Zero-shot)` | Không | `0.9356` | `66.88%` | `73.33%` | `0.7322` | `363` | `5.15` *(GPU)* |
| `Bi-Encoder (Fine-tuned)` | Có | `0.8923` | `86.95%` | `87.40%` | `0.9430` | `143` | `4.78` *(GPU)* |
| `Cross-Encoder v1` (`canonical`) | Có | `0.2411` | `93.16%` | `93.29%` | `0.9796` | `75` | — |
| **`Cross-Encoder v2 (lan1_v2)`** | **Có** | `0.4269` | **`93.89%`** | **`94.01%`** | **`0.9813`** | **`67`** | `5.23` *(GPU)* |

- **Ví dụ thực tế Cross-Encoder thắng cả TF-IDF & Bi-Encoder FT ([comparison_report.md](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/comparison_report.md)):**
  - *Đảo vai trò (khác ý):* *"…**phụ nữ** nhận ít lương hơn **đàn ông**"* ↔ *"…**đàn ông** nhận ít lương hơn **phụ nữ**"* → `TF-IDF: 0.945` ❌ · `Bi-Enc FT: 0.965` ❌ · **`Cross-Enc: 0.050` ✅**
  - *Đổi bối cảnh (khác ý):* *"…trung tâm **khu vực**…"* ↔ *"…trung tâm **quốc tế**…"* → `TF-IDF: 0.880` ❌ · `Bi-Enc FT: 0.939` ❌ · **`Cross-Enc: 0.067` ✅**
- **Ảnh chèn slide:** [01_overall_metrics_comparison.png](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/charts/01_overall_metrics_comparison.png) · [03_type_breakdown_and_latency.png](file:///e:/NLP-main/reports/lan1_viepaws/so_sanh_4_mo_hinh/charts/03_type_breakdown_and_latency.png)

---

## Slide 12: Kết quả Giai đoạn 2 — 6 Mô hình trên 5 Mặt cắt `data/gop_3_bo/`

| Mặt cắt Test | Mẫu | `lan0_gop_3_bo` | `tfidf_gop_3_bo` | `lan0_v2` (Bi-Enc gốc) | `lan1_v2` (CE 1 bộ) | `bi_encoder_gop_3_bo` | **`gop_3_bo` (CE 3 bộ)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test` (tổng)** | `2.328` | `50.30 / 47.14 / .502` | `65.85 / 71.54 / .644` | `66.37 / 73.54 / .766` | `81.66 / 81.44 / .903` | `89.91 / 89.44 / .959` | **`96.05 / 95.77 / .991`** |
| **`test_viepaws`** | `1.096` | `49.73 / 48.46 / .488` | `49.82 / 66.50 / .598` | `49.91 / 66.54 / .732` | `93.89 / 94.01 / .981` | `85.31 / 86.37 / .941` | **`95.44 / 95.43 / .989`** |
| **`test_viqp`** | `1.000` | `49.80 / 47.93 / .520` | `87.30 / 86.53 / .940` | `92.70 / 93.15 / .991` | `77.20 / 77.15 / .833` | `94.20 / 93.91 / .994` | **`97.20 / 97.19 / .997`** |
| **`test_vianli`** | `160` | `55.62 / 7.79 / .442` | `48.75 / 18.00 / .701` | `21.88 / 13.79 / .857` | `45.00 / 10.20 / .499` | `91.25 / 36.36 / .715` | **`93.75 / 37.50 / .749`** |
| **`test_double_neg`** | `72` | `54.17 / 58.23 / .502` | `50.00 / 66.67 / .303` | `50.00 / 66.67 / .468` | `38.89 / 48.84 / .306` | **`97.22 / 97.14 / .999`** | `94.44 / 94.12 / .998` |

*(Mỗi ô: `Acc% / F1% / ROC-AUC`.)*

- **`gop_3_bo`** đạt đỉnh **`96.05%` Acc / `95.77%` F1**, vượt `bi_encoder_gop_3_bo` **`+6.14%`** (`+10.13%` trên `ViePAWS`) và vượt `lan1_v2` **`+14.39%`** (lỗi giảm `427 → 235 → 92`).
- **`bi_encoder_gop_3_bo`** mạnh ở `ViQP` (`94.20%`) và `AI_DoubleNeg` (**`97.22%`**) với tốc độ `1.99–3.31 ms/cặp`, nhưng gặp trần kiến trúc trên bẫy đảo từ `ViePAWS` (`85.31%`).
- **`lan1_v2`** lệch miền nặng ngoài `ViePAWS`; `TF-IDF` & `Bi-Enc Zero-shot` sụp về `~50%` trên `ViePAWS` và `AI_DoubleNeg`.

---

## Slide 13: Đối chiếu Công bố Khoa học & Cải thiện theo Nhóm Khó

- **Đối chiếu trên `1.096` mẫu `ViePAWS test` với *ViePAWS (MAPR 2026)*:**

| Mô hình | Dữ liệu train | Accuracy | F1 | ROC-AUC | ECE | Lỗi (`FP+FN`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `PhoBERTbase` *(MAPR 2026)* | `ViePAWS` (`8.860`) | `91.61%` | — | — | — | — |
| `PhoBERTlarge` *(MAPR 2026)* | `ViePAWS` (`8.860`) | `92.52%` | — | — | — | — |
| `bi_encoder_gop_3_bo` *(đồ án)* | 3 bộ gộp (`15.150`) | `85.31%` | `86.37%` | `0.9407` | — | `161` (`125+36`) |
| `lan1_v2` *(đồ án)* | `ViePAWS` (`8.860`) | `93.89%` | `94.01%` | `0.9813` | `0.0315` | `67` (`47+20`) |
| **`gop_3_bo` (đồ án)** | **3 bộ gộp (`15.150`)** | **`95.44%`** | **`95.43%`** | **`0.9886`** | **`0.0097`** | **`50`** (`26+24`) |

- **Mức cải thiện theo từng nhóm khó (`lan1_v2` → `gop_3_bo`):**
  - `ViePAWS`: Đảo vai trò `86.98% → 92.19%` (**`+5.21%`**) · Đổi hành động `92.74% → 98.32%` (**`+5.59%`**).
  - `ViQP`: Câu hỏi đồng nghĩa **`+19.67%`** (`98.59%`) · Câu hỏi khác ý **`+20.00%`** (`97.40%`) · Câu hỏi có phủ định **`+21.92%`** (`87.67%`).
  - `ViANLI` & Phủ định kép: Trái nghĩa phủ định **`+53.66%`** (`98.78%`) · Phủ định kép trái nghĩa **`+80.56%`** (**`100%`**, `0` FP) · Phủ định kép đồng nghĩa **`+30.56%`** (`88.89%`).
- **Tổng quát hóa & hiệu chuẩn (`test` tổng):** `unseen` (**`96.32%`**) > `seen` (`95.09%`); **`ECE = 0.0090`** (giảm ~9× so với `0.0794` của `lan1_v2`); ngưỡng mặc định `0.50` vẫn đạt `96.01%` Acc.

---

## Slide 14: Đối chiếu Điểm số Thực tế 5 Mô hình (`test.json`)

*(Ngưỡng: `TF-IDF 0.448` · `Bi-Enc gốc 0.500` · `lan1_v2 0.427` · `Bi-Enc FT 0.856` · **`gop_3_bo 0.408`**)*

| Loại mẫu | Nhãn | Cặp câu kiểm thử thật | `TF-IDF` | `Bi-Enc gốc` | `lan1_v2` | `Bi-Enc FT` | **`gop_3_bo`** |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Đảo vai trò | `0` | *"Nhiệm vụ **được giao cho** Christopher Wren…"* ↔ *"Christopher Wren **giao** nhiệm vụ…"* | `0.930` ❌ | `0.982` ❌ | `0.939` ❌ | `0.932` ❌ | **`0.031` ✅** |
| Hỏi đồng nghĩa | `1` | *"Người tên Elon Musk là ai?"* ↔ *"Elon Musk là người nào?"* | `0.612` ✅ | `0.923` ✅ | `0.070` ❌ | `0.986` ✅ | **`0.972` ✅** |
| Hỏi có phủ định | `1` | *"**Cần tránh** làm gì khi bị ong chích?"* ↔ *"Khi bị ong đốt **không nên** làm gì?"* | `0.452` ✅ | `0.875` ✅ | `0.327` ❌ | `0.903` ✅ | **`0.967` ✅** |
| Hỏi khác ý | `0` | *"Tác dụng của **vitamin K** là gì?"* ↔ *"**ART** có tác dụng như thế nào?"* | `0.175` ✅ | `0.580` ❌ | `0.927` ❌ | `0.402` ✅ | **`0.032` ✅** |
| Trái nghĩa | `0` | *"10 năm nữa ư, **chắc là không**", Tim Cook đáp* ↔ *"Ông Cook cho rằng nó **sẽ diễn ra**…"* | `0.119` ✅ | `0.794` ❌ | `0.860` ❌ | `0.668` ✅ | **`0.032` ✅** |
| Phủ định kép (1) | `1` | *"Đội bóng **buộc phải** thắng…"* ↔ *"Đội bóng **không thể không** thắng…"* | `0.818` ✅ | `0.927` ✅ | `0.064` ❌ | `0.876` ✅ | **`0.966` ✅** |
| Phủ định kép (0) | `0` | *"**Không ai** ghé quán **mà không** khen…"* ↔ *"**Không ai** ghé quán khen…"* | `0.933` ❌ | `0.991` ❌ | `0.944` ❌ | `-0.004` ✅ | **`0.032` ✅** |

> **Kết luận:** `Bi-Enc FT` vượt 6/7 bẫy nhưng vẫn trượt bẫy đảo vai trò (`0.932` ❌); chỉ **`gop_3_bo` Cross-Encoder** giải đúng trọn vẹn **7/7** (`0.031` ✅).

---

## Slide 15: Phân tích Lỗi & Kiểm thử Ngoài miền (*Stress Test*)

- **2 lưu ý trên `data/gop_3_bo/test.json`:**
  1. `test_vianli` đạt `93.75%` Acc nhưng `F1 = 37.50%` do mất cân bằng mạnh (`150` nhãn `0` vs `10` nhãn `1`) và vài cặp đồng nghĩa gốc lệch số liệu (*"gần 700 triệu"* vs *"gần 1 tỷ"*).
  2. Một vài ca báo trùng nhầm ở câu hỏi khác ý (`ViQP`) thực tế lại đồng nghĩa (*"Khối u nặng bao nhiêu?"* vs *"Khối u có trọng lượng là bao nhiêu?"*).
- **Stress test ngoài miền `hard_pairs` (`224` câu ngắn đời thường, không dùng khi train):**
  - `gop_3_bo`: `62.50%` (**`13 FP` / `71 FN`**) vs `lan1_v2`: `73.21%` (`23 FP` / `37 FN`) → **giảm gần một nửa FP** (`0 FP` ở nhóm phủ định & điều kiện).
  - **2 đường tắt gây tăng FN (đo trực tiếp trên `gop_3_bo/train.json`):**
    1. Câu trần thuật `Jaccard < 0.5`: **`99.85%` nhãn `0`** (`687` vs `1`) → bỏ sót câu ngắn paraphrase ít trùng từ (`0.046`).
    2. Câu hỏi `Jaccard ≥ 0.7`: **`99.58%` nhãn `1`** (`705` vs `3`) → báo trùng nhầm câu hỏi đảo chiều (*"ví sang thẻ?"* vs *"thẻ sang ví?"*: `0.974`).

---

## Slide 16: Kết luận & Hướng phát triển

- **2 kết quả đạt được:**
  1. **Dữ liệu:** Tập gộp `data/gop_3_bo/` (`19.464` cặp, `98,42%` văn bản gốc từ 3 benchmark công khai, `0%` rò rỉ, cân bằng 4 chiều).
  2. **Mô hình:** `gop_3_bo` đạt **`96.05%` Acc / `95.77%` F1 / `0.9914` AUC / `0.0090` ECE**; nâng mốc `ViePAWS` lên **`95.44%`** (vượt `PhoBERTbase/large` của *MAPR 2026*).
- **Hướng phát triển:**
  1. **Vá 2 lát cắt lệch `Jaccard`:** Bổ sung câu trần thuật đồng nghĩa ít trùng từ (`label=1, Jaccard<0.5`) và câu hỏi đảo chiều trùng nhiều từ (`label=0, Jaccard≥0.7`).
  2. **Mở rộng miền:** Xử lý teencode, viết tắt, mất dấu và quy đổi ngày/số đời thường.
  3. **Triển khai 2 tầng hoàn chỉnh:** Tích hợp `FAISS` (`Bi-Encoder`) + `Reranker` (`gop_3_bo`) cho kho FAQ thực tế.

---

## Slide 17: Tài liệu Tham khảo Chính

1. **ViePAWS:** S. Q. Nguyen et al. — *Vietnamese Adversarial Dataset for Paraphrase Identification*, **MAPR 2026**.
2. **ViQP:** S. Q. Nguyen et al. — *Dataset for Vietnamese Question Paraphrasing*, **MAPR 2023**.
3. **ViANLI:** T. V. Huynh et al. — *Adversarial Natural Language Inference in Vietnamese*, **ESWA / arXiv:2406.17716**, 2024.
4. **PhoBERT:** D. Q. Nguyen, A. T. Nguyen — *Pre-trained language models for Vietnamese*, **Findings of EMNLP 2020**.
5. **PAWS:** Y. Zhang, J. Baldridge, L. He — *Paraphrase Adversaries from Word Scrambling*, **NAACL-HLT 2019**.
6. **Sentence-BERT & Augmented SBERT:** N. Reimers, I. Gurevych (**EMNLP 2019**); N. Thakur et al. (**NAACL-HLT 2021**).
7. **Shortcut Learning & Debiasing:** R. T. McCoy et al. (*HANS*, **ACL 2019**); P. A. Utama et al. (**EMNLP 2020**); M. M. Hossain et al. (**EMNLP 2020**).
8. **Temperature Scaling:** C. Guo et al. — *On Calibration of Modern Neural Networks*, **ICML 2017**.
