# Hệ thống Phát hiện Câu hỏi Trùng lặp Tiếng Việt (PhoBERT Cross-Encoder)

Hệ thống phát hiện cặp câu trùng lặp / đồng nghĩa tiếng Việt sử dụng **PhoBERT Cross-Encoder** (`vinai/phobert-base-v2`), được sắp xếp tách biệt theo **2 tập dữ liệu (`lan1_viepaws` và `gop_3_bo`)** và **từng họ mô hình** (`TF-IDF`, `Bi-Encoder`, `Cross-Encoder`), cung cấp REST API bằng **FastAPI** và giao diện thử nghiệm **Streamlit**.

---

## 1. Cấu trúc Dự án (Sắp xếp theo Data & Model)

- `data/` — Dữ liệu thực nghiệm:
  - `data/lan1/` — Tập chuẩn `ViePAWS` đơn lẻ (`8.860` train / `1.106` dev / `1.096` test).
  - `data/gop_3_bo/` — Tập gộp đa nguồn cân bằng 4 chiều (`ViePAWS` + `ViQP` + `ViANLI` + `AI_DoubleNeg`: `15.150` train / `1.986` dev / `2.328` test trên 5 mặt cắt).
  - `data/raw/` — 3 bộ gốc công khai + tập phủ định kép `AI_DoubleNeg`.
  - `data/hard_pairs.json` — Tập câu ngắn bẫy suy luận logic (chỉ dùng cho *out-of-domain stress test*, không đưa vào train).
- `configs/` — Tệp cấu hình YAML chia theo 2 bộ dữ liệu:
  - `configs/lan1_viepaws/` — `cross_encoder_v1.yaml`, `cross_encoder_v2.yaml`.
  - `configs/gop_3_bo/` — `phobert_goc.yaml`, `tfidf.yaml`, `bi_encoder.yaml`, `cross_encoder.yaml` *(mô hình chính)*.
- `artifacts/` — Checkpoint và trọng số đã huấn luyện chia theo `lan1_viepaws/` và `gop_3_bo/`:
  - `artifacts/lan1_viepaws/` — `cross_encoder_v1/`, `cross_encoder_v2/`, `bi_encoder/`.
  - `artifacts/gop_3_bo/` — `phobert_goc/`, `tfidf/`, `bi_encoder/`, `cross_encoder/` *(mô hình mặc định của API/Demo)*.
- `reports/` — Báo cáo đánh giá chi tiết, JSON gốc, log và biểu đồ chia theo `lan1_viepaws/` và `gop_3_bo/`.
- `baocao/` — Tài liệu tổng hợp dễ đọc (`README.md`, `dataset.md`, `ketqua.md`, `ketqua_chi_tiet.md`, `slide.md`, `bieudo/dataset/`).
- `src/` — Mã nguồn xử lý dữ liệu, tiền xử lý `pyvi`, huấn luyện, đánh giá và suy luận.
- `api/` & `app/` — FastAPI backend (`api/main.py`) + Streamlit UI (`app/demo.py`).
- `run_web.py` — Script khởi chạy đồng thời cả FastAPI và Streamlit.
- `tests/` — Bộ unit test và integration test (`pytest`).

---

## 2. Cài đặt Môi trường

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

---

## 3. Huấn luyện & Đánh giá

```powershell
# Huấn luyện Cross-Encoder chính trên bộ gộp 3 bộ (`data/gop_3_bo/`)
.\.venv\Scripts\python.exe -m src.train_cross_encoder_gop_3_bo --config configs/gop_3_bo/cross_encoder.yaml

# Huấn luyện Bi-Encoder trên bộ gộp 3 bộ (`data/gop_3_bo/`)
.\.venv\Scripts\python.exe -m src.train_bi_encoder_gop_3_bo --config configs/gop_3_bo/bi_encoder.yaml

# Đánh giá TF-IDF & PhoBERT gốc trên `data/gop_3_bo/`
.\.venv\Scripts\python.exe -m src.tfidf_gop_3_bo --config configs/gop_3_bo/tfidf.yaml
.\.venv\Scripts\python.exe -m src.lan0_gop_3_bo --config configs/gop_3_bo/phobert_goc.yaml

# So sánh Cross-Encoder lan1_v2 vs gop_3_bo trên 5 mặt cắt
.\.venv\Scripts\python.exe -m src.eval_compare_gop_3_bo --config configs/gop_3_bo/cross_encoder.yaml
```

---

## 4. Khởi chạy FastAPI & Streamlit Demo

```powershell
# Chạy đồng thời Backend (port 8000) và Web UI (port 8501)
.\.venv\Scripts\python.exe run_web.py
```

Các mô hình mặc định được nạp trong `api/main.py`: `gop_3_bo` *(mặc định)*, `lan1_v2`, `lan1_v1`, `lan0_gop_3_bo`.

---

## 5. Kết quả Thực nghiệm Nổi bật

Trên tập kiểm thử tổng hợp `data/gop_3_bo/test.json` (`2.328` cặp, 5 mặt cắt):
- **Cross-Encoder (`gop_3_bo`):** `Accuracy = 96.05%`, `F1 = 95.77%`, `ROC-AUC = 0.9914`, `ECE = 0.0090` (`test_viepaws = 95.44%`, `test_viqp = 97.20%`, `test_vianli = 93.75%`, `test_double_neg = 94.44%`).
- **Bi-Encoder Fine-tuned (`bi_encoder_gop_3_bo`):** `Accuracy = 89.91%`, `F1 = 89.44%`, `ROC-AUC = 0.9587`.
- **Cross-Encoder 1 bộ cũ (`lan1_v2`):** `Accuracy = 81.66%`, `F1 = 81.44%`, `ROC-AUC = 0.9033`.
- **TF-IDF + Cosine (`tfidf_gop_3_bo`):** `Accuracy = 65.85%`, `F1 = 71.54%`.

Xem đầy đủ bảng tổng hợp và nội dung slide trong [baocao/README.md](baocao/README.md).

---

## 6. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v -m "not slow"
```
