# Danh mục Các Mô hình Sử dụng trong Repository (`NLP-main`)

Tài liệu này tổng hợp đầy đủ 4 mô hình hiện có trong nhánh `lan1_viepaws`, bao gồm nguồn gốc (*backbone*), cách huấn luyện/tinh chỉnh, đường dẫn lưu trữ cục bộ, liên kết trực tuyến và vai trò trong hệ thống.

---

## 1. Bảng Tổng quan 4 Mô hình

| STT | Tên mô hình | Backbone / Phương pháp gốc | Trạng thái huấn luyện | Đường dẫn lưu trong repo | Vai trò |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **PhoBERT Cross-Encoder v2** (`lan1_v2`) | [`vinai/phobert-base-v2`](https://huggingface.co/vinai/phobert-base-v2) | Tự fine-tune trên `ViePAWS` | [artifacts/lan1_viepaws/cross_encoder_v2/best](file:///e:/NLP-main/artifacts/lan1_viepaws/cross_encoder_v2/best) | **Mô hình chính** (chạy API & Web Demo) |
| **2** | **Vietnamese Bi-Encoder** (`bi_encoder`) | [`bkai-foundation-models/vietnamese-bi-encoder`](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder) | Tự fine-tune trên `ViePAWS` | [artifacts/lan1_viepaws/bi_encoder/best](file:///e:/NLP-main/artifacts/lan1_viepaws/bi_encoder/best) | Mô hình đối chiếu (độ tương đồng vector độc lập) |
| **3** | **PhoBERT gốc** (`phobert_goc` / `lan0_viepaws`) | [`vinai/phobert-base-v2`](https://huggingface.co/vinai/phobert-base-v2) | Chưa fine-tune (`stage = 0`) | [artifacts/lan1_viepaws/phobert_goc/best](file:///e:/NLP-main/artifacts/lan1_viepaws/phobert_goc/best) | Baseline đối chiếu trước khi huấn luyện |
| **4** | **TF-IDF + Cosine** (`tfidf`) | `sklearn.TfidfVectorizer` (1–2 gram) | Fit trên từ vựng tập train | [artifacts/lan1_viepaws/tfidf](file:///e:/NLP-main/artifacts/lan1_viepaws/tfidf) | Baseline thống kê bề mặt từ vựng |

---

## 2. Chi tiết Từng Mô hình

### 2.1. PhoBERT Cross-Encoder v2 (`lan1_v2`) — Mô hình chính

- **Nguồn gốc (Backbone):** [`vinai/phobert-base-v2`](https://huggingface.co/vinai/phobert-base-v2) (VinAI Research), kiến trúc `RobertaForSequenceClassification` (`12` tầng Transformer, `12` attention heads, `hidden_size = 768`, `intermediate_size = 3072`, `vocab_size = 64.001`, `max_position_embeddings = 258`).
- **Tiền xử lý & đầu vào:** Chuẩn hóa Unicode `NFC`, giữ nguyên chữ hoa/thường (`lowercase: false`), tách từ tiếng Việt bằng `pyvi`, đóng gói cặp câu `(A, B)` và `(B, A)` với `max_length = 256`, `truncation = longest_first`.
- **Cơ chế suy luận đối xứng:** Chạy 2 chiều qua cùng 1 bộ trọng số (`symmetry_mode: bidirectional_avg`), lấy trung bình xác suất sau hiệu chuẩn $P_{\text{sym}} = \frac{1}{2}(p_{AB} + p_{BA})$.
- **Huấn luyện & hiệu chuẩn trong repo:**
  - Script: [src/train_cross_encoder_v2.py](file:///e:/NLP-main/src/train_cross_encoder_v2.py) · Cấu hình: [configs/lan1_viepaws/cross_encoder_v2.yaml](file:///e:/NLP-main/configs/lan1_viepaws/cross_encoder_v2.yaml).
  - Tập train tăng cường 2 chiều (`17.707` mẫu), `4` epochs, `lr = 2e-5`, `label_smoothing = 0.05`, trọng số loss nhóm hoán vị vai trò `np__role_permutation = 1.4`.
  - Best checkpoint: **`ep3_step4427`** (Epoch `3.0`, `dev ROC-AUC = 0.980907`).
  - Hiệu chuẩn hậu huấn luyện trên `dev`: **Temperature Scaling** `T* = 1.2691`, ngưỡng phân loại `τ* = 0.4269`.
- **Vị trí lưu & tích hợp:**
  - Cục bộ: [artifacts/lan1_viepaws/cross_encoder_v2/best](file:///e:/NLP-main/artifacts/lan1_viepaws/cross_encoder_v2/best) (`model.safetensors`, [config.json](file:///e:/NLP-main/artifacts/lan1_viepaws/cross_encoder_v2/best/config.json), [metadata.json](file:///e:/NLP-main/artifacts/lan1_viepaws/cross_encoder_v2/best/metadata.json), [train_summary.json](file:///e:/NLP-main/artifacts/lan1_viepaws/cross_encoder_v2/train_summary.json)).
  - GitHub (`lan1_viepaws`, Git LFS): https://github.com/pdbao278/NLP-main/tree/lan1_viepaws/artifacts/lan1_viepaws/cross_encoder_v2/best
  - Nạp mặc định tại [api/main.py](file:///e:/NLP-main/api/main.py) (`model_id = "lan1_v2"`) và [src/inference.py](file:///e:/NLP-main/src/inference.py).

---

### 2.2. Vietnamese Bi-Encoder (`bi_encoder`) — Mô hình đối chiếu

- **Nguồn gốc (Backbone):** [`bkai-foundation-models/vietnamese-bi-encoder`](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder), đóng gói theo chuẩn `SentenceTransformer` gồm 2 module ([modules.json](file:///e:/NLP-main/artifacts/lan1_viepaws/bi_encoder/best/modules.json)):
  1. `Transformer` (`RobertaModel`, `12` tầng, `hidden_size = 768`, `vocab_size = 64.001`).
  2. `Pooling` (`mean` pooling trên `768` chiều — [1_Pooling/config.json](file:///e:/NLP-main/artifacts/lan1_viepaws/bi_encoder/best/1_Pooling/config.json)).
- **Huấn luyện trong repo:**
  - Script: [src/benchmark_compare_models.py](file:///e:/NLP-main/src/benchmark_compare_models.py).
  - Fine-tune trên `data/lan1` (`epochs = 4`, `batch_size = 8`, `grad_accum_steps = 4`, `lr = 2e-5`) với hàm mất mát `cosine_contrastive_loss` (`margin = 0.5`).
  - Best checkpoint: **`ep2_step1108`** (Epoch `2.0`, `dev ROC-AUC = 0.932086`), ngưỡng tối ưu trên `dev`: `0.892346`.
- **Vị trí lưu:** [artifacts/lan1_viepaws/bi_encoder/best](file:///e:/NLP-main/artifacts/lan1_viepaws/bi_encoder/best) và [train_summary.json](file:///e:/NLP-main/artifacts/lan1_viepaws/bi_encoder/train_summary.json).

---

### 2.3. PhoBERT gốc chưa fine-tune (`phobert_goc`) — Baseline đối chiếu

- **Nguồn gốc (Backbone):** [`vinai/phobert-base-v2`](https://huggingface.co/vinai/phobert-base-v2) nạp qua `RobertaForSequenceClassification` với đầu phân loại 2 lớp khởi tạo ngẫu nhiên (`fine_tuned: false`, `stage: 0`).
- **Thiết lập suy luận:** Dùng chung pipeline tiền xử lý `pyvi` và chế độ đối xứng `bidirectional_avg`, `temperature = 1.0`, `threshold = 0.5` ([metadata.json](file:///e:/NLP-main/artifacts/lan1_viepaws/phobert_goc/best/metadata.json)).
- **Vị trí lưu:** [artifacts/lan1_viepaws/phobert_goc/best](file:///e:/NLP-main/artifacts/lan1_viepaws/phobert_goc/best) và [run_summary.json](file:///e:/NLP-main/artifacts/lan1_viepaws/phobert_goc/run_summary.json).

---

### 2.4. TF-IDF + Cosine (`tfidf`) — Baseline thống kê từ vựng

- **Phương pháp:** `TfidfVectorizer` của `scikit-learn` kết hợp độ đo tương đồng Cosine giữa vector câu A và câu B.
- **Tham số ([metadata.json](file:///e:/NLP-main/artifacts/lan1_viepaws/tfidf/metadata.json)):**
  - Tiền xử lý tách từ bằng `pyvi`, sau đó `lowercase: true`, `ngram_range = [1, 2]`, `sublinear_tf = true`, `token_pattern = "(?u)\\b\\w+\\b"`.
  - Fit trên `15.580` câu duy nhất trích từ `8.860` cặp train, kích thước từ vựng `vocab_size = 123.678`.
  - Ngưỡng tối ưu F1 trên `dev`: `0.713009`.
- **Vị trí lưu:** [artifacts/lan1_viepaws/tfidf/tfidf_vectorizer.joblib](file:///e:/NLP-main/artifacts/lan1_viepaws/tfidf/tfidf_vectorizer.joblib) và [metadata.json](file:///e:/NLP-main/artifacts/lan1_viepaws/tfidf/metadata.json).

---

## 3. Dữ liệu Huấn luyện & Đánh giá (`ViePAWS`)

- **Nguồn dữ liệu:** [`ngwgsang/ViePAWS`](https://huggingface.co/datasets/ngwgsang/ViePAWS) — lưu gốc tại [data/raw/ViePAWS/README.md](file:///e:/NLP-main/data/raw/ViePAWS/README.md) và bản chuẩn hóa cho thực nghiệm tại `data/lan1/`:
  - `train.json`: `8.860` cặp gốc (`17.707` mẫu khi bật `bidirectional_augment` cho Cross-Encoder v2).
  - `dev.json`: `1.106` cặp (`565` nhãn `0` / `541` nhãn `1`).
  - `test.json`: `1.096` cặp (`550` nhãn `0` / `546` nhãn `1`), chia theo 4 nhóm: `p` (`546`), `np__role_permutation` (`192`), `np__action_permutation` (`179`), `np__context_permutation` (`179`).
- **Tập kiểm thử ngoài miền:** [data/hard_pairs.json](file:///e:/NLP-main/data/hard_pairs.json) dùng cho script [src/eval_hard_pairs.py](file:///e:/NLP-main/src/eval_hard_pairs.py).

---

## 4. Kết quả Đối chiếu 4 Mô hình trên `data/lan1/test.json` (`1.096` cặp)

Nguồn số liệu: [ket_qua_4_mo_hinh.json](file:///e:/NLP-main/reports/lan1_viepaws/tong_hop_4_mo_hinh/ket_qua_4_mo_hinh.json) · [bao_cao_4_mo_hinh.md](file:///e:/NLP-main/reports/lan1_viepaws/tong_hop_4_mo_hinh/bao_cao_4_mo_hinh.md).

| Mô hình | Ngưỡng | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Tổng lỗi (`FP + FN`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Cosine** | `0.7130` | `50.09%` | `49.95%` | `97.99%` | `66.17%` | `0.5965` | `0.6189` | `547` (`536 + 11`) |
| **PhoBERT gốc (chưa FT)** | `0.5000` | `49.73%` | `49.52%` | `47.44%` | `48.46%` | `0.4884` | `0.5052` | `551` (`264 + 287`) |
| **Bi-Encoder (đã FT)** | `0.8923` | `86.95%` | `84.21%` | `90.84%` | `87.40%` | `0.9430` | `0.9313` | `143` (`93 + 50`) |
| **Cross-Encoder v2 (đã FT)** | `0.4269` | **`93.89%`** | **`91.80%`** | **`96.34%`** | **`94.01%`** | **`0.9813`** | **`0.9808`** | **`67` (`47 + 20`)** |
