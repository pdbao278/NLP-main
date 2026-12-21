# Hệ thống phát hiện tương đồng ngữ nghĩa cặp câu tiếng Việt với PhoBERT Cross-Encoder

Hệ thống phát hiện cặp câu trùng lặp / đồng nghĩa tiếng Việt sử dụng **PhoBERT Cross-Encoder** (`vinai/phobert-base-v2`) trên bộ dữ liệu đối kháng **ViePAWS** (`data/lan1/`), đối chiếu cùng các mô hình **TF-IDF**, **PhoBERT gốc** và **Bi-Encoder**, cung cấp REST API bằng **FastAPI** và giao diện thử nghiệm **Streamlit**.

---

## 1. Cấu trúc Dự án (`lan1_viepaws`)

- `data/` — Dữ liệu thực nghiệm:
  - `data/lan1/` — Tập chuẩn `ViePAWS` (`8.860` train / `1.106` dev / `1.096` test).
  - `data/raw/ViePAWS/` — Dữ liệu gốc `ViePAWS`.
  - `data/hard_pairs.json` — Tập câu ngắn bẫy suy luận logic dùng cho *stress test* ngoài miền (`eval_hard_pairs.py`).
- `configs/lan1_viepaws/` — `cross_encoder_v2.yaml` *(cấu hình huấn luyện & suy luận chính)*.
- `artifacts/lan1_viepaws/` — Checkpoint và trọng số đã huấn luyện:
  - `phobert_goc/`, `tfidf/`, `bi_encoder/`, `cross_encoder_v2/` *(mô hình mặc định của API/Demo)*.
- `reports/lan1_viepaws/` — Báo cáo đánh giá chi tiết, JSON gốc, log và biểu đồ (`cross_encoder_v2/`, `so_sanh_4_mo_hinh/`, `tong_hop_4_mo_hinh/`, `phan_tich_du_lieu/`, `phobert_goc/`, `bi_encoder_goc/`).
- `baocao/` — Tài liệu kiến trúc mô hình `lan1_viepaws` (`kien_truc_lan1_viepaws.md`, `kien_truc_lan1_viepaws.html`, `kien_truc_lan1_viepaws.png`).
- `slides_noi_dung.md` — Nội dung slide báo cáo `lan1_viepaws`.
- `src/` — Mã nguồn tiền xử lý `pyvi`, huấn luyện (`train_cross_encoder_v2.py`), đánh giá (`eval_cross_encoder.py`, `eval_hard_pairs.py`, `benchmark_compare_models.py`) và suy luận (`cross_encoder.py`, `inference.py`).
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

## 3. Huấn luyện & Đánh giá (`lan1_viepaws`)

```powershell
# Huấn luyện Cross-Encoder v2 trên ViePAWS (data/lan1/)
.\.venv\Scripts\python.exe -m src.train_cross_encoder_v2 --config configs/lan1_viepaws/cross_encoder_v2.yaml

# Đánh giá Cross-Encoder v2 trên dev & test
.\.venv\Scripts\python.exe -m src.eval_cross_encoder --config configs/lan1_viepaws/cross_encoder_v2.yaml

# So sánh 4 mô hình (TF-IDF, Bi-Encoder Zero-shot/FT, Cross-Encoder v2)
.\.venv\Scripts\python.exe -m src.benchmark_compare_models

# Stress test ngoài miền trên hard_pairs.json
.\.venv\Scripts\python.exe -m src.eval_hard_pairs --configs configs/lan1_viepaws/cross_encoder_v2.yaml
```

---

## 4. Khởi chạy FastAPI & Streamlit Demo

```powershell
# Chạy đồng thời Backend (port 8000) và Web UI (port 8501)
.\.venv\Scripts\python.exe run_web.py
```

Mô hình mặc định được nạp trong `api/main.py`: `lan1_v2` (`configs/lan1_viepaws/cross_encoder_v2.yaml`, ngưỡng `τ* = 0.4269`).

---

## 5. Kết quả Thực nghiệm (`data/lan1/test.json`, `1.096` cặp)

- **Cross-Encoder v2 (`lan1_v2`):** `Accuracy = 93.89%`, `F1 = 94.01%`, `ROC-AUC = 0.9813`, `PR-AUC = 0.9808` (`67` lỗi).
- **Bi-Encoder Fine-tuned (`bi_encoder`):** `Accuracy = 86.95%`, `F1 = 87.40%`, `ROC-AUC = 0.9430`, `PR-AUC = 0.9313` (`143` lỗi).
- **PhoBERT gốc (`phobert_goc`):** `Accuracy = 49.73%`, `F1 = 48.46%`, `ROC-AUC = 0.4884` (`551` lỗi).
- **TF-IDF + Cosine (`tfidf`):** `Accuracy = 50.09%`, `F1 = 66.17%`, `ROC-AUC = 0.5965` (`547` lỗi).

Xem chi tiết tại [reports/lan1_viepaws/tong_hop_4_mo_hinh/bao_cao_4_mo_hinh.md](reports/lan1_viepaws/tong_hop_4_mo_hinh/bao_cao_4_mo_hinh.md) và [baocao/kien_truc_lan1_viepaws.md](baocao/kien_truc_lan1_viepaws.md).

---

## 6. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v -m "not slow"
```
