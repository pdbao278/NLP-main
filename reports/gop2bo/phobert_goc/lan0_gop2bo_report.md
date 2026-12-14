# Báo cáo Baseline PhoBERT Gốc chưa Fine-tune (`lan0`) trên Tập Gộp 2 Bộ (`data/gop2bo/` — 65:35)

> **Mô hình nền tảng:** `vinai/phobert-base-v2` (chưa fine-tune, `stage = 0`, `seed = 42`)
> **Checkpoint độc lập:** `artifacts\gop2bo\phobert_goc\best` (`fingerprint`: `c54c32c3c87f8cb906c20dfab093e170f75f72d233aaf430c7a0171f520a3e34`)
> **Cấu hình:** `configs/gop2bo/phobert_goc.yaml` · **Script:** `src/lan0_gop2bo.py`
> **Thiết bị:** `cuda` (`fp16=False`) · **Thời gian đánh giá:** `58.64s`

---

## 1. Tổng hợp Kết quả trên `dev` và 3 Mặt cắt `test` (ngưỡng mặc định `0.5000`)

| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | 1,776 | 49.38% | 48.67% | 48.17% | 48.42% | 0.4998 | 0.4948 | 0.0200 | 422 / 445 / 455 / 454 |
| `test` | 2,096 | 49.76% | 49.65% | 46.85% | 48.20% | 0.5033 | 0.5170 | 0.0163 | 490 / 497 / 553 / 556 |
| `test_viepaws` | 1,096 | 49.73% | 49.52% | 47.44% | 48.46% | 0.4884 | 0.5052 | 0.0178 | 259 / 264 / 286 / 287 |
| `test_viqp` | 1,000 | 49.80% | 49.78% | 46.20% | 47.93% | 0.5199 | 0.5318 | 0.0146 | 231 / 233 / 267 / 269 |

---

## 2. Phân rã `type_breakdown` trên `test` tổng hợp

| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score | Median score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `np__action_permutation` | `0` | 94/179 | 52.51% | 0.4992 | 0.4989 |
| `np__context_permutation` | `0` | 99/179 | 55.31% | 0.4998 | 0.4988 |
| `np__role_permutation` | `0` | 93/192 | 48.44% | 0.4987 | 0.5004 |
| `p` | `1` | 259/546 | 47.44% | 0.5012 | 0.4981 |
| `viqp__hard_neg` | `0` | 267/500 | 53.40% | 0.4986 | 0.4987 |
| `viqp__pos` | `1` | 187/427 | 43.79% | 0.4990 | 0.4975 |
| `viqp__pos_neg` | `1` | 44/73 | 60.27% | 0.5052 | 0.5060 |

## 3. Phân rã theo `source` và `seen` / `unseen` trên `test`

| Phân nhóm | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nguồn: `ViQP` | 1000 | 49.80% | 49.78% | 46.20% | 47.93% | 0.5199 | 0.5318 |
| Nguồn: `ViePAWS` | 1096 | 49.73% | 49.52% | 47.44% | 48.46% | 0.4884 | 0.5052 |
| Tập `seen` | 499 | 48.10% | - | - | 49.51% | 0.4743 | - |
| Tập `unseen` | 1597 | 50.28% | - | - | 47.76% | 0.5121 | - |
