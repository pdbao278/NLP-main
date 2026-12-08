# Báo cáo So sánh TF-IDF, Bi-Encoder và Cross-Encoder trên Tập Test ViePAWS (`data/lan1`)

> **Phạm vi thực nghiệm:** So sánh công bằng 3 họ kiến trúc trên **cùng 1 bộ dữ liệu chuẩn** `data/lan1` (`train`: `8,860` cặp · `dev`: `1,106` cặp · `test`: `1,096` cặp — **không sử dụng `hard_pairs.json`**).  
> **Tiền xử lý thống nhất:** Chuẩn hóa Unicode NFC + tách từ tiếng Việt `pyvi` (dùng chung `TextPreprocessor` của dự án).  
> **Phần cứng đo chuẩn:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (Bi-Encoder & Cross-Encoder chạy cùng `cuda`, `fp16` khi khả dụng; TF-IDF chạy trên `cpu`).  
> **Nguyên tắc hiệu chỉnh ngưỡng:** Tất cả mô hình đều chọn ngưỡng tối ưu `F1` trên `dev.json` rồi khóa ngưỡng đó đánh giá trên `test.json` (không rò rỉ dữ liệu).

---

## 1. Bảng Tổng hợp Kết quả trên Tập Test (`data/lan1/test.json`, 1.096 cặp)

| Mô hình | Fine-tune trên ViePAWS | Ngưỡng (`dev`) | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC | Tổng lỗi | Thời gian test (`1.096` cặp) | Độ trễ (`ms/cặp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Cosine | Không | `0.7130` | `50.09%` | `49.95%` | `97.99%` | `66.17%` | `0.5965` | `0.6189` | 547 | `0.141s` | `0.1284` |
| Bi-Encoder (Zero-shot) | Không | `0.9356` | `66.88%` | `61.23%` | `91.39%` | `73.33%` | `0.7322` | `0.6558` | 363 | `5.647s` | `5.1528` |
| Bi-Encoder (Fine-tuned) | Có | `0.8923` | `86.95%` | `84.21%` | `90.84%` | `87.40%` | `0.9430` | `0.9313` | 143 | `5.234s` | `4.7755` |
| **Cross-Encoder (Fine-tuned)** | Có | `0.4269` | **`93.89%`** | `91.80%` | `96.34%` | **`94.01%`** | **`0.9813`** | **`0.9808`** | **67** | `5.734s` | `5.2316` |

![So sánh hiệu năng tổng thể 4 mô hình](charts/01_overall_metrics_comparison.png)

### Đối chiếu thêm ở ngưỡng mặc định `0.5000` (cho thấy vai trò của hiệu chỉnh ngưỡng trên `dev`)

| Mô hình | Accuracy (`@0.50`) | F1 (`@0.50`) | Accuracy (`@dev_thr`) | F1 (`@dev_thr`) | Chênh lệch Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Cosine | `49.82%` | `66.50%` | `50.09%` | `66.17%` | `+0.27` điểm % |
| Bi-Encoder (Zero-shot) | `49.91%` | `66.54%` | `66.88%` | `73.33%` | `+16.97` điểm % |
| Bi-Encoder (Fine-tuned) | `61.04%` | `71.89%` | `86.95%` | `87.40%` | `+25.91` điểm % |
| Cross-Encoder (Fine-tuned) | `94.07%` | `94.18%` | `93.89%` | `94.01%` | `-0.18` điểm % |

---

## 2. Đường cong Xếp hạng (ROC & Precision–Recall) và Ma trận Nhầm lẫn

Các chỉ số **ROC-AUC** và **PR-AUC** không phụ thuộc ngưỡng quyết định, phản ánh năng lực tách biệt cặp trùng nghĩa vs. không trùng nghĩa thuần túy của từng kiến trúc.

![Đường cong ROC và PR](charts/02_roc_pr_curves.png)

![Ma trận nhầm lẫn 4 mô hình](charts/04_confusion_matrices.png)

| Mô hình | TP | FP | TN | FN | Điểm TB nhãn `1` | Điểm TB nhãn `0` | Khoảng tách (`mean_1 - mean_0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Cosine | 535 | 536 | 14 | 11 | `0.9040` | `0.8814` | `+0.0226` |
| Bi-Encoder (Zero-shot) | 499 | 316 | 234 | 47 | `0.9732` | `0.9233` | `+0.0500` |
| Bi-Encoder (Fine-tuned) | 496 | 93 | 457 | 50 | `0.9597` | `0.6661` | `+0.2936` |
| Cross-Encoder (Fine-tuned) | 526 | 47 | 503 | 20 | `0.9121` | `0.1239` | `+0.7882` |

---

## 3. Phân rã Accuracy theo Nhóm Cặp Câu ViePAWS (`type`) và Tốc độ Suy luận

Đây là bảng quan trọng nhất cho bài toán ViePAWS, nơi các cặp nhãn `0` được tạo ra bằng cách **hoán vị vai trò, hành động hoặc ngữ cảnh** (giữ độ trùng lắp từ vựng rất cao).

| Nhóm `type` | Số mẫu | TF-IDF + Cosine | Bi-Encoder (Zero-shot) | Bi-Encoder (Fine-tuned) | Cross-Encoder (Fine-tuned) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `p` (Trùng nghĩa (p)) | 546 | `97.99%` (535/546) | `91.39%` (499/546) | `90.84%` (496/546) | `96.34%` (526/546) |
| `np__role_permutation` (Hoán vị vai trò) | 192 | `1.56%` (3/192) | `58.85%` (113/192) | `85.42%` (164/192) | `86.98%` (167/192) |
| `np__action_permutation` (Hoán vị hành động) | 179 | `2.23%` (4/179) | `44.13%` (79/179) | `87.71%` (157/179) | `92.74%` (166/179) |
| `np__context_permutation` (Hoán vị ngữ cảnh) | 179 | `3.91%` (7/179) | `23.46%` (42/179) | `75.98%` (136/179) | `94.97%` (170/179) |

![Phân rã theo nhóm type và đánh đổi tốc độ](charts/03_type_breakdown_and_latency.png)

---

## 4. Quá trình Fine-tune Bi-Encoder trên `data/lan1/train.json`

- **Mô hình khởi tạo:** `bkai-foundation-models/vietnamese-bi-encoder` · **Loss:** Cosine Contrastive Loss (`margin = 0.5`) · **Thời gian huấn luyện:** `1661.6s` · **Checkpoint tốt nhất (theo `dev ROC-AUC`):** `ep2_step1108`.

| Mốc | Epoch | Train Loss | Dev ROC-AUC | Dev PR-AUC | Dev Ngưỡng tối ưu | Dev F1 | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ep1_step554` | 0.5 | `0.0282` | `0.8456` | `0.7979` | `0.8793` | `0.7930` | Best tạm |
| `ep1_step1108` | 1.0 | `0.0195` | `0.9194` | `0.9067` | `0.8940` | `0.8576` | Best tạm |
| `ep2_step554` | 1.5 | `0.0150` | `0.9262` | `0.9179` | `0.8770` | `0.8606` | Best tạm |
| `ep2_step1108` | 2.0 | `0.0140` | `0.9321` | `0.9254` | `0.8923` | `0.8665` | **Checkpoint tốt nhất (`ROC-AUC`)** |
| `ep3_step554` | 2.5 | `0.0110` | `0.9315` | `0.9257` | `0.9010` | `0.8663` | — |
| `ep3_step1108` | 3.0 | `0.0112` | `0.9317` | `0.9246` | `0.8986` | `0.8662` | — |
| `ep4_step554` | 3.5 | `0.0096` | `0.9299` | `0.9228` | `0.8853` | `0.8651` | — |
| `ep4_step1108` | 4.0 | `0.0093` | `0.9313` | `0.9246` | `0.8997` | `0.8631` | — |

---

## 5. Phân tích Giao thoa Lỗi & Nhận xét Kiến trúc

- Cả 4 mô hình cùng đoán đúng: **460/1096** cặp.
- Cả 4 mô hình cùng đoán sai: **24/1096** cặp.
- Số cặp **Cross-Encoder đúng nhưng cả TF-IDF và Bi-Encoder Fine-tuned đều sai**: **68** cặp.
- Số cặp Bi-Encoder Fine-tuned đúng nhưng Cross-Encoder sai: **28** cặp.

### Kết luận chính rút ra từ thực nghiệm

1. **TF-IDF + Cosine (`Accuracy = 50.09%`, `F1 = 66.17%`, `ROC-AUC = 0.5965`):** Nhanh vượt trội (nhanh gấp **41×** so với Cross-Encoder), nhưng vì biểu diễn theo túi từ/n-gram (`bag-of-words`) nên gần như **bất lực trước bẫy hoán vị từ vựng** của ViePAWS (hai câu đổi chủ ngữ–tân ngữ có vector gần như y hệt nhau).
2. **Bi-Encoder Zero-shot (`Accuracy = 66.88%`, `F1 = 73.33%`, `ROC-AUC = 0.7322`):** Khi hiệu chỉnh ngưỡng trên `dev` (`thr = 0.9356`), Accuracy cải thiện mạnh so với ngưỡng cố định `0.5` (`49.91%`), nhưng vẫn bị trần kiến trúc khi nén từng câu thành 1 vector cố định độc lập.
3. **Bi-Encoder Fine-tuned (`Accuracy = 86.95%`, `F1 = 87.40%`, `ROC-AUC = 0.9430`):** Fine-tune trực tiếp trên `data/lan1/train.json` giúp nâng `ROC-AUC` từ `0.7322` lên `0.9430` và `Accuracy` từ `66.88%` lên `86.95%`. Khi chấm độc lập từng cặp mới (pairwise), Bi-Encoder (`fp32`) nhanh hơn Cross-Encoder (`fp16`) khoảng **1.1×**, nhưng lợi thế lớn nhất của Bi-Encoder nằm ở khả năng **tiền tính toán vector và truy vấn FAISS** ở quy mô hàng trăm nghìn câu ($O(N)$ thay vì $O(N^2)$).
4. **Cross-Encoder Fine-tuned (`Accuracy = 93.89%`, `F1 = 94.01%`, `ROC-AUC = 0.9813`):** Vượt trội toàn diện so với Bi-Encoder Fine-tuned (`+6.93` điểm % Accuracy, `+6.61` điểm % F1, `+0.0383` ROC-AUC) nhờ cơ chế **cross-attention trực tiếp giữa mọi token của hai câu**, phát hiện chính xác các cặp hoán vị vai trò, hành động và ngữ cảnh.
5. **Gợi ý kiến trúc triển khai thực tế:** Nếu tìm câu trùng trong kho lớn (hàng trăm nghìn câu), nên kết hợp **2 tầng (Retrieve & Rerank)**: dùng **TF-IDF / Bi-Encoder** lọc nhanh top-K ứng viên, sau đó dùng **PhoBERT Cross-Encoder** chấm điểm chính xác cuối cùng.

### Ví dụ tiêu biểu Cross-Encoder phân biệt đúng nhưng TF-IDF & Bi-Encoder Fine-tuned đều nhầm

| Nhóm `type` | Nhãn | Câu 1 | Câu 2 | TF-IDF | Bi-Enc (FT) | Cross-Enc |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `np__context_permutation` | `0` | Sân bay quốc tế Hoàng Hoa Trường Sa là một trung tâm khu vực của China Southern Airlines. | Sân bay quốc tế Hoàng Hoa Trường Sa là một trung tâm quốc tế của China Southern Airlines. | `0.880` | `0.939` | **`0.067`** |
| `np__context_permutation` | `0` | Ocybadistes walkeri là một type of butterfly known as a Skipper found in eastern and southern Australia, with one subspecies found in the Northern Territory. | Ocybadistes walkeri là một type of butterfly known as a Skipper found in western and southern Australia, with one subspecies found in the Northern Territory. | `0.944` | `0.945` | **`0.168`** |
| `np__role_permutation` | `0` | Khi bào chữa cho mình, Bolsonaro phủ nhận, đã nói phụ nữ nên nhận được ít lương hơn đàn ông, ông tuyên bố đó là dữ liệu thống kê của IBGE. | Khi bào chữa cho mình, Bolsonaro phủ nhận, đã nói đàn ông nên nhận được ít lương hơn phụ nữ, ông tuyên bố đó là dữ liệu thống kê của IBGE. | `0.945` | `0.965` | **`0.050`** |
| `np__context_permutation` | `0` | Con trai là Lý Trọng Lược, tự Giản Chi, sử cũ có truyện. | Con trai là Lý Trọng Lược, tự Giản Chi, sử mới có truyện. | `0.813` | `0.909` | **`0.053`** |
| `np__role_permutation` | `0` | Ký sự này của Chu Đạt Quan là một sử liệu vô cùng quý giá vì nó là tư liệu duy nhất còn sót lại mà trong đó người ta ghi lại cuộc sống thường ngày ở Đế quốc Khmer. | Tư liệu này của Chu Đạt Quan là một ký sự vô cùng quý giá vì nó là sử liệu duy nhất còn sót lại mà trong đó người ta ghi lại cuộc sống thường ngày ở Đế quốc Khmer. | `0.931` | `0.974` | **`0.114`** |
