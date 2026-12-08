"""Huấn luyện và đánh giá Bi-Encoder (`bkai-foundation-models/vietnamese-bi-encoder`)
trên tập dữ liệu gộp 3 bộ (`data/gop_3_bo/`).

Tách biệt hoàn toàn với các mô hình và báo cáo cũ:
- Config: `configs/bi_encoder_gop_3_bo_config.yaml`
- Checkpoint: `artifacts/bi_encoder/gop_3_bo/best`
- Báo cáo & kết quả: `reports/bi_encoder_gop_3_bo/`
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from src.config import PreprocessingConfig
from src.preprocessing import TextPreprocessor


@dataclass(frozen=True)
class BiEncoderGop3BoConfig:
    """Cấu hình đầy đủ cho huấn luyện và đánh giá Bi-Encoder trên `data/gop_3_bo/`."""

    seed: int
    preprocessing: PreprocessingConfig
    backbone_name: str
    max_length: int
    local_files_only: bool
    output_dir: Path
    best_model_dir: Path
    data_dir: Path
    epochs: int
    batch_size: int
    grad_accum_steps: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    loss: str
    margin: float
    fp16: bool
    gradient_checkpointing: bool
    eval_per_epoch: int
    selection_metric: str
    dataloader_seed_offset: int
    eval_batch_size: int
    reports_dir: Path
    test_splits: tuple[str, ...]


@dataclass(frozen=True)
class PairRecord:
    """Một mẫu cặp câu từ `data/gop_3_bo/`."""

    sample_id: str
    raw_a: str
    raw_b: str
    text_a: str
    text_b: str
    label: int
    item_type: str
    source: str


class PairDataset(Dataset[PairRecord]):
    """Dataset PyTorch cho vòng lặp huấn luyện Bi-Encoder."""

    def __init__(self, items: list[PairRecord]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> PairRecord:
        return self.items[idx]


def load_config(path: str | Path) -> BiEncoderGop3BoConfig:
    """Đọc tệp YAML cấu hình Bi-Encoder trên `data/gop_3_bo/`."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    pre_raw = raw["preprocessing"]
    model_raw = raw["model"]
    data_raw = raw["data"]
    train_raw = raw["training"]
    eval_raw = raw["evaluation"]

    preprocessing = PreprocessingConfig(
        use_word_segmentation=bool(pre_raw["use_word_segmentation"]),
        lowercase=bool(pre_raw["lowercase"]),
        prefix=str(pre_raw.get("prefix", "")),
        tokenizer_backend=str(pre_raw.get("tokenizer_backend", "pyvi")),
    )
    return BiEncoderGop3BoConfig(
        seed=int(raw.get("seed", 42)),
        preprocessing=preprocessing,
        backbone_name=str(model_raw["backbone_name"]),
        max_length=int(model_raw.get("max_length", 256)),
        local_files_only=bool(model_raw.get("local_files_only", True)),
        output_dir=Path(model_raw["output_dir"]),
        best_model_dir=Path(model_raw["best_model_dir"]),
        data_dir=Path(data_raw["data_dir"]),
        epochs=int(train_raw.get("epochs", 4)),
        batch_size=int(train_raw.get("batch_size", 8)),
        grad_accum_steps=int(train_raw.get("grad_accum_steps", 4)),
        learning_rate=float(train_raw.get("learning_rate", 2e-5)),
        weight_decay=float(train_raw.get("weight_decay", 0.01)),
        warmup_ratio=float(train_raw.get("warmup_ratio", 0.1)),
        loss=str(train_raw.get("loss", "cosine_contrastive_loss")),
        margin=float(train_raw.get("margin", 0.5)),
        fp16=bool(train_raw.get("fp16", True)),
        gradient_checkpointing=bool(train_raw.get("gradient_checkpointing", True)),
        eval_per_epoch=int(train_raw.get("eval_per_epoch", 2)),
        selection_metric=str(train_raw.get("selection_metric", "roc_auc")),
        dataloader_seed_offset=int(train_raw.get("dataloader_seed_offset", 1)),
        eval_batch_size=int(eval_raw.get("batch_size", 32)),
        reports_dir=Path(eval_raw["reports_dir"]),
        test_splits=tuple(str(x) for x in eval_raw["test_splits"]),
    )


def set_seed(seed: int) -> None:
    """Cố định seed tái lập cho Python, NumPy và PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_fingerprint(cfg: BiEncoderGop3BoConfig) -> str:
    """Tạo SHA-256 fingerprint định danh cấu hình tiền xử lý & kiến trúc Bi-Encoder."""
    payload = {
        "architecture": "bi-encoder",
        "backbone_name": cfg.backbone_name,
        "max_length": cfg.max_length,
        "use_word_segmentation": cfg.preprocessing.use_word_segmentation,
        "lowercase": cfg.preprocessing.lowercase,
        "prefix": cfg.preprocessing.prefix,
        "tokenizer_backend": cfg.preprocessing.tokenizer_backend,
        "loss": cfg.loss,
        "margin": cfg.margin,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_split(path: Path, preprocessor: TextPreprocessor) -> list[PairRecord]:
    """Đọc và tiền xử lý một tập dữ liệu JSON trong `data/gop_3_bo/`."""
    raw_items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    out: list[PairRecord] = []
    for idx, row in enumerate(raw_items):
        raw_a = str(row["sentence1"])
        raw_b = str(row["sentence2"])
        out.append(
            PairRecord(
                sample_id=str(row.get("id", idx)),
                raw_a=raw_a,
                raw_b=raw_b,
                text_a=preprocessor.process(raw_a),
                text_b=preprocessor.process(raw_b),
                label=int(row["label"]),
                item_type=str(row.get("type", "unknown")),
                source=str(row.get("source", "unknown")),
            )
        )
    return out


def sync_device(device: str) -> None:
    """Đồng bộ GPU trước/sau khi đo thời gian suy luận."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def clear_cuda_cache(device: str) -> None:
    """Giải phóng bộ nhớ đệm CUDA để tránh phân mảnh VRAM trên GPU 4GB."""
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def find_optimal_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Quét tìm ngưỡng tối ưu F1 trên tập `dev` (giống chuẩn Bi-Encoder `lan1_v2`)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    lo = float(np.min(s))
    hi = float(np.max(s))
    grid = np.linspace(lo, hi, 401)
    candidates = np.unique(np.concatenate([grid, s]))

    best_f1 = -1.0
    best_thr = float(np.median(s))
    best_acc = -1.0
    for thr in candidates:
        preds = (s >= thr).astype(np.int64)
        f1 = float(f1_score(y, preds, zero_division=0))
        acc = float(accuracy_score(y, preds))
        if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and acc > best_acc + 1e-12):
            best_f1 = f1
            best_thr = float(thr)
            best_acc = acc
    return best_thr, best_f1


def score_bi_encoder(
    model: SentenceTransformer,
    items: list[PairRecord],
    *,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, float]:
    """Tính cosine similarity bằng Bi-Encoder và đo thời gian suy luận thuần."""
    sent_a = [it.text_a for it in items]
    sent_b = [it.text_b for it in items]

    sync_device(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        emb_a = model.encode(
            sent_a,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        emb_b = model.encode(
            sent_b,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    cos = np.sum(np.asarray(emb_a, dtype=np.float64) * np.asarray(emb_b, dtype=np.float64), axis=1)
    sync_device(device)
    elapsed = time.perf_counter() - t0
    return cos, elapsed


def _collate_pairs(batch: list[PairRecord]) -> tuple[list[str], list[str], torch.Tensor]:
    texts_a = [b.text_a for b in batch]
    texts_b = [b.text_b for b in batch]
    labels = torch.tensor([b.label for b in batch], dtype=torch.float32)
    return texts_a, texts_b, labels


def _encode_trainable(
    model: SentenceTransformer,
    texts: list[str],
    device: str,
) -> torch.Tensor:
    """Chạy forward có gradient qua đầy đủ pipeline SentenceTransformer."""
    features = model.preprocess(texts)
    features = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in features.items()
    }
    out = model(features)
    return out["sentence_embedding"]


def _compute_group_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Tính bộ chỉ số phân loại cơ bản cho một nhóm/mặt cắt."""
    preds = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(labels, preds, labels=[0, 1]).ravel()]
    has_both = len(np.unique(labels)) == 2
    return {
        "n_samples": int(len(labels)),
        "pos_count": int(np.sum(labels == 1)),
        "neg_count": int(np.sum(labels == 0)),
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(labels, preds)), 6),
        "precision": round(float(precision_score(labels, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(labels, preds, zero_division=0)), 6),
        "f1": round(float(f1_score(labels, preds, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 6) if has_both else None,
        "pr_auc": round(float(average_precision_score(labels, scores)), 6) if has_both else None,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "total_errors": int(fp + fn),
        "score_summary": {
            "min": round(float(np.min(scores)), 6),
            "max": round(float(np.max(scores)), 6),
            "mean_pos": round(float(np.mean(scores[labels == 1])), 6)
            if np.any(labels == 1)
            else None,
            "mean_neg": round(float(np.mean(scores[labels == 0])), 6)
            if np.any(labels == 0)
            else None,
            "std_pos": round(float(np.std(scores[labels == 1])), 6)
            if np.any(labels == 1)
            else None,
            "std_neg": round(float(np.std(scores[labels == 0])), 6)
            if np.any(labels == 0)
            else None,
        },
    }


def evaluate_split_records(
    items: list[PairRecord],
    scores: np.ndarray,
    infer_seconds: float,
    *,
    threshold: float,
    train_sentences: set[str],
) -> dict[str, Any]:
    """Đánh giá chi tiết 1 tập dữ liệu gồm tổng thể, @0.5, type, source, seen/unseen và mẫu lỗi."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.array([it.label for it in items], dtype=np.int64)
    preds = (s >= threshold).astype(np.int64)

    metrics = _compute_group_metrics(y, s, threshold)
    metrics_at_05 = _compute_group_metrics(y, s, 0.5)

    # Phân rã theo type
    grouped_type: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for it, pr, sc in zip(items, preds, s, strict=True):
        grouped_type[it.item_type].append((it.label, int(pr), float(sc)))

    type_breakdown: dict[str, dict[str, Any]] = {}
    for tk in sorted(grouped_type):
        rows = grouped_type[tk]
        total = len(rows)
        correct = sum(1 for lbl, pr, _ in rows if lbl == pr)
        sc_arr = np.array([sc for _, _, sc in rows], dtype=np.float64)
        lbl_set = sorted({lbl for lbl, _, _ in rows})
        type_breakdown[tk] = {
            "label": lbl_set[0] if len(lbl_set) == 1 else lbl_set,
            "total": total,
            "correct": correct,
            "errors": total - correct,
            "accuracy": round(correct / total, 6),
            "mean_score": round(float(np.mean(sc_arr)), 6),
            "median_score": round(float(np.median(sc_arr)), 6),
        }

    # Phân rã theo source
    grouped_source: dict[str, list[int]] = defaultdict(list)
    for idx, it in enumerate(items):
        grouped_source[it.source].append(idx)

    source_breakdown: dict[str, dict[str, Any]] = {}
    for src_name in sorted(grouped_source):
        idxs = np.array(grouped_source[src_name], dtype=np.int64)
        source_breakdown[src_name] = _compute_group_metrics(y[idxs], s[idxs], threshold)

    # Kiểm tra seen vs unseen so với tập câu trong train.json
    seen_idxs = [
        i
        for i, it in enumerate(items)
        if it.text_a in train_sentences or it.text_b in train_sentences
    ]
    unseen_idxs = [
        i
        for i, it in enumerate(items)
        if it.text_a not in train_sentences and it.text_b not in train_sentences
    ]
    seen_vs_unseen: dict[str, Any] = {}
    if seen_idxs:
        idx_arr = np.array(seen_idxs, dtype=np.int64)
        seen_vs_unseen["seen"] = _compute_group_metrics(y[idx_arr], s[idx_arr], threshold)
    if unseen_idxs:
        idx_arr = np.array(unseen_idxs, dtype=np.int64)
        seen_vs_unseen["unseen"] = _compute_group_metrics(y[idx_arr], s[idx_arr], threshold)

    # Thu thập top lỗi tự tin cao nhất
    fps: list[dict[str, Any]] = []
    fns: list[dict[str, Any]] = []
    for it, pr, sc in zip(items, preds, s, strict=True):
        if it.label == 0 and pr == 1:
            fps.append(
                {
                    "id": it.sample_id,
                    "source": it.source,
                    "type": it.item_type,
                    "label": 0,
                    "pred": 1,
                    "score": round(float(sc), 6),
                    "sentence1": it.raw_a,
                    "sentence2": it.raw_b,
                }
            )
        elif it.label == 1 and pr == 0:
            fns.append(
                {
                    "id": it.sample_id,
                    "source": it.source,
                    "type": it.item_type,
                    "label": 1,
                    "pred": 0,
                    "score": round(float(sc), 6),
                    "sentence1": it.raw_a,
                    "sentence2": it.raw_b,
                }
            )
    fps.sort(key=lambda r: r["score"], reverse=True)
    fns.sort(key=lambda r: r["score"])

    return {
        "n_samples": len(items),
        "infer_seconds": round(float(infer_seconds), 4),
        "ms_per_pair": round(float(infer_seconds * 1000.0 / max(1, len(items))), 4),
        "metrics": metrics,
        "metrics_at_05": metrics_at_05,
        "type_breakdown": type_breakdown,
        "source_breakdown": source_breakdown,
        "seen_vs_unseen": seen_vs_unseen,
        "false_positives_top20": fps[:20],
        "false_negatives_top20": fns[:20],
    }


def _fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{val * 100:.2f}%"


def _fmt_dec(val: float | None) -> str:
    return "-" if val is None else f"{val:.4f}"


def build_markdown_report(
    cfg: BiEncoderGop3BoConfig,
    summary: dict[str, Any],
    dev_report: dict[str, Any],
    test_reports: dict[str, dict[str, Any]],
) -> str:
    """Sinh báo cáo Markdown Tiếng Việt cho Bi-Encoder Fine-tuned trên `data/gop_3_bo/`."""
    thr = float(summary["dev_optimal_threshold"])
    lines: list[str] = [
        "# Báo cáo Huấn luyện & Đánh giá Bi-Encoder Fine-tuned trên Tập Gộp 3 Bộ (`data/gop_3_bo/`)",
        "",
        f"> **Mô hình nền tảng:** `{cfg.backbone_name}` (`max_length = {cfg.max_length}`, tách từ `pyvi`, `lowercase = {cfg.preprocessing.lowercase}`)",
        f"> **Checkpoint độc lập:** `{cfg.best_model_dir}` (`fingerprint`: `{summary['fingerprint']}`)",
        f"> **Cấu hình:** `configs/bi_encoder_gop_3_bo_config.yaml` · **Script:** `src/train_bi_encoder_gop_3_bo.py`",
        f"> **Siêu tham số:** `seed={cfg.seed}`, `epochs={cfg.epochs}`, `batch={cfg.batch_size}×{cfg.grad_accum_steps}` (`eff={cfg.batch_size * cfg.grad_accum_steps}`), `lr={cfg.learning_rate}`, `loss={cfg.loss}` (`margin={cfg.margin}`), `fp16={summary['fp16']}`, `device={summary['device']}`",
        f"> **Best checkpoint:** `{summary['best_checkpoint_tag']}` (`dev ROC-AUC = {summary['best_dev_roc_auc']:.4f}`) · **Thời gian huấn luyện:** `{summary['train_elapsed_seconds']:.2f}s` · **Ngưỡng tối ưu F1 trên `dev`:** `{thr:.4f}` (`dev F1 = {summary['dev_optimal_f1'] * 100:.2f}%`)",
        "",
        "---",
        "",
        "## 1. Tiến trình Huấn luyện qua các Mốc Đánh giá trên `dev`",
        "",
        "| Mốc | Epoch | Train Loss | Dev ROC-AUC | Dev PR-AUC | Dev Ngưỡng tối ưu | Dev Acc | Dev F1 | Ghi chú |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for h in summary.get("history", []):
        note = "**Checkpoint tốt nhất (`ROC-AUC`)**" if h["tag"] == summary["best_checkpoint_tag"] else ("Best tạm" if h["is_best"] else "—")
        lines.append(
            f"| `{h['tag']}` | {h['epoch_progress']:.1f} | `{h['train_loss']:.4f}` | "
            f"`{h['dev_roc_auc']:.4f}` | `{h['dev_pr_auc']:.4f}` | `{h['dev_best_thr']:.4f}` | "
            f"{_fmt_pct(h['dev_acc_at_best_thr'])} | {_fmt_pct(h['dev_f1_at_best_thr'])} | {note} |"
        )

    if summary.get("note"):
        lines.extend(["", f"> **Ghi nhận kỹ thuật:** {summary['note']}"])

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 2. Tổng hợp Kết quả trên `dev` và 5 Mặt cắt `test` (tại ngưỡng `dev = {thr:.4f}`)",
            "",
            "| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP / FP / TN / FN | Tổng lỗi | Tốc độ (`ms/cặp`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for split_name, rep in [("dev", dev_report), *test_reports.items()]:
        m = rep["metrics"]
        cm = m["confusion_matrix"]
        lines.append(
            f"| `{split_name}` | {rep['n_samples']:,} | {_fmt_pct(m['accuracy'])} | "
            f"{_fmt_pct(m['precision'])} | {_fmt_pct(m['recall'])} | {_fmt_pct(m['f1'])} | "
            f"{_fmt_dec(m['roc_auc'])} | {_fmt_dec(m['pr_auc'])} | "
            f"{cm['tp']} / {cm['fp']} / {cm['tn']} / {cm['fn']} | {m['total_errors']} | {rep['ms_per_pair']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Đối chiếu thêm ở ngưỡng mặc định `0.5000`",
            "",
            "| Tập dữ liệu | Accuracy (`@0.50`) | F1 (`@0.50`) | Accuracy (`@dev_thr`) | F1 (`@dev_thr`) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for split_name, rep in [("dev", dev_report), *test_reports.items()]:
        m = rep["metrics"]
        m05 = rep["metrics_at_05"]
        lines.append(
            f"| `{split_name}` | {_fmt_pct(m05['accuracy'])} | {_fmt_pct(m05['f1'])} | "
            f"{_fmt_pct(m['accuracy'])} | {_fmt_pct(m['f1'])} |"
        )

    test_main = test_reports["test"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Phân rã theo 12 Nhóm `type` trên `test` Tổng hợp (`2.328` mẫu)",
            "",
            "| Nhóm (`type`) | Nhãn thật | Tổng | Đúng | Sai | Accuracy | Mean score | Median score |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for tk, tv in test_main["type_breakdown"].items():
        lines.append(
            f"| `{tk}` | `{tv['label']}` | {tv['total']} | {tv['correct']} | {tv['errors']} | "
            f"{_fmt_pct(tv['accuracy'])} | `{tv['mean_score']:.4f}` | `{tv['median_score']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Phân rã theo `source` và `seen` vs `unseen` trên `test`",
            "",
            "| Phân nhóm | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for src_name, sm in test_main["source_breakdown"].items():
        lines.append(
            f"| Nguồn: `{src_name}` | {sm['n_samples']} | {_fmt_pct(sm['accuracy'])} | "
            f"{_fmt_pct(sm['precision'])} | {_fmt_pct(sm['recall'])} | {_fmt_pct(sm['f1'])} | "
            f"{_fmt_dec(sm['roc_auc'])} | {_fmt_dec(sm['pr_auc'])} |"
        )
    for key_label, key_name in [("Tập `seen`", "seen"), ("Tập `unseen`", "unseen")]:
        if key_name in test_main["seen_vs_unseen"]:
            sm = test_main["seen_vs_unseen"][key_name]
            lines.append(
                f"| {key_label} | {sm['n_samples']} | {_fmt_pct(sm['accuracy'])} | "
                f"{_fmt_pct(sm['precision'])} | {_fmt_pct(sm['recall'])} | {_fmt_pct(sm['f1'])} | "
                f"{_fmt_dec(sm['roc_auc'])} | {_fmt_dec(sm['pr_auc'])} |"
            )

    lines.append("")
    return "\n".join(lines)


def _save_train_summary(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_pipeline(
    cfg: BiEncoderGop3BoConfig,
    *,
    dry_run: bool = False,
    eval_only: bool = False,
) -> dict[str, Any]:
    """Chạy đầy đủ pipeline huấn luyện, lưu checkpoint và đánh giá 5 mặt cắt."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = bool(cfg.fp16 and device == "cuda")
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    fingerprint = compute_fingerprint(cfg)

    print(
        f"=== Bi-Encoder Fine-tuned trên `{cfg.data_dir}` ===\n"
        f"Backbone: {cfg.backbone_name} | device={device} | fp16={use_fp16} | "
        f"dry_run={dry_run} | eval_only={eval_only}",
        flush=True,
    )

    t_load0 = time.perf_counter()
    train_items = load_split(cfg.data_dir / "train.json", preprocessor)
    dev_items = load_split(cfg.data_dir / "dev.json", preprocessor)
    test_splits_items: dict[str, list[PairRecord]] = {}
    for split_file in cfg.test_splits:
        split_key = Path(split_file).stem
        test_splits_items[split_key] = load_split(cfg.data_dir / split_file, preprocessor)
    print(
        f"Đã nạp & tiền xử lý dữ liệu trong {time.perf_counter() - t_load0:.2f}s | "
        f"train={len(train_items):,}, dev={len(dev_items):,}, "
        f"test_splits={ {k: len(v) for k, v in test_splits_items.items()} }",
        flush=True,
    )

    train_sentences: set[str] = set()
    for it in train_items:
        train_sentences.add(it.text_a)
        train_sentences.add(it.text_b)

    if dry_run:
        train_items = train_items[:32]
        dev_items = dev_items[:32]
        print("Chế độ DRY-RUN: chỉ chạy thử 32 mẫu train / 32 mẫu dev (không ghi đè checkpoint).", flush=True)

    history: list[dict[str, Any]] = []
    best_dev_auc = -1.0
    best_tag = "none"
    train_elapsed = 0.0
    oom_note: str | None = None

    if eval_only:
        if not cfg.best_model_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy checkpoint để eval-only: {cfg.best_model_dir}")
        saved_summary_path = cfg.output_dir / "train_summary.json"
        if saved_summary_path.is_file():
            saved = json.loads(saved_summary_path.read_text(encoding="utf-8"))
            history = saved.get("history", [])
            best_dev_auc = float(saved.get("best_dev_roc_auc", -1.0))
            best_tag = str(saved.get("best_checkpoint_tag", "loaded_existing"))
            train_elapsed = float(saved.get("train_elapsed_seconds", 0.0))
            oom_note = saved.get("note")
        print(f"Chế độ eval-only: nạp checkpoint `{cfg.best_model_dir}` ({best_tag}).", flush=True)
    else:
        set_seed(cfg.seed)
        if not dry_run:
            cfg.output_dir.mkdir(parents=True, exist_ok=True)
            cfg.best_model_dir.mkdir(parents=True, exist_ok=True)

        model = SentenceTransformer(
            cfg.backbone_name,
            device=device,
            local_files_only=cfg.local_files_only,
        )
        model.max_seq_length = cfg.max_length
        first_module = model[0]
        if (
            cfg.gradient_checkpointing
            and hasattr(first_module, "auto_model")
            and hasattr(first_module.auto_model, "gradient_checkpointing_enable")
        ):
            first_module.auto_model.gradient_checkpointing_enable()

        generator = torch.Generator()
        generator.manual_seed(cfg.seed + cfg.dataloader_seed_offset)
        loader = DataLoader(
            PairDataset(train_items),
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=_collate_pairs,
            generator=generator,
        )

        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
        optimizer_grouped_parameters = [
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if p.requires_grad and not any(nd in n for nd in no_decay)
                ],
                "weight_decay": cfg.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if p.requires_grad and any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=cfg.learning_rate)
        run_epochs = 1 if dry_run else cfg.epochs
        steps_per_epoch = len(loader)
        optim_steps_per_epoch = (steps_per_epoch + cfg.grad_accum_steps - 1) // cfg.grad_accum_steps
        total_optim_steps = optim_steps_per_epoch * run_epochs
        warmup_steps = int(total_optim_steps * cfg.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_optim_steps,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

        if cfg.eval_per_epoch <= 1:
            eval_steps = [steps_per_epoch]
        else:
            eval_steps = sorted(
                {
                    max(1, round(steps_per_epoch * k / cfg.eval_per_epoch))
                    for k in range(1, cfg.eval_per_epoch + 1)
                }
            )
        dev_labels = np.array([it.label for it in dev_items], dtype=np.int64)

        print(
            f"Bắt đầu train: {len(train_items):,} mẫu | {run_epochs} epochs | "
            f"batch={cfg.batch_size}×{cfg.grad_accum_steps} (eff={cfg.batch_size * cfg.grad_accum_steps}) | "
            f"lr={cfg.learning_rate} | margin={cfg.margin} | steps/epoch={steps_per_epoch} | "
            f"eval_steps={eval_steps}",
            flush=True,
        )

        t_train0 = time.perf_counter()
        try:
            for epoch in range(1, run_epochs + 1):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                running_loss = 0.0
                n_batches_since_eval = 0
                t_ep0 = time.perf_counter()

                for step, (texts_a, texts_b, labels) in enumerate(loader, start=1):
                    labels = labels.to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                        emb_a = _encode_trainable(model, texts_a, device)
                        emb_b = _encode_trainable(model, texts_b, device)
                        cos_sim = F.cosine_similarity(emb_a, emb_b, dim=-1)
                        distances = 1.0 - cos_sim
                        pos_loss = labels * distances.pow(2)
                        neg_loss = (1.0 - labels) * F.relu(cfg.margin - distances).pow(2)
                        loss = 0.5 * torch.mean(pos_loss + neg_loss)
                        scaled_loss = loss / cfg.grad_accum_steps

                    scaler.scale(scaled_loss).backward()
                    running_loss += float(loss.detach().item())
                    n_batches_since_eval += 1

                    if step % cfg.grad_accum_steps == 0 or step == steps_per_epoch:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()

                    if step in eval_steps:
                        model.eval()
                        clear_cuda_cache(device)
                        avg_loss = running_loss / max(1, n_batches_since_eval)
                        running_loss = 0.0
                        n_batches_since_eval = 0

                        dev_scores, _ = score_bi_encoder(
                            model, dev_items, batch_size=cfg.eval_batch_size, device=device
                        )
                        dev_auc = float(roc_auc_score(dev_labels, dev_scores))
                        dev_pr = float(average_precision_score(dev_labels, dev_scores))
                        dev_thr, dev_f1 = find_optimal_f1_threshold(dev_scores, dev_labels)
                        dev_acc = float(
                            accuracy_score(dev_labels, (dev_scores >= dev_thr).astype(np.int64))
                        )

                        tag = f"ep{epoch}_step{step}"
                        ep_prog = round((epoch - 1) + step / steps_per_epoch, 2)
                        is_best = dev_auc > best_dev_auc
                        if is_best:
                            best_dev_auc = dev_auc
                            best_tag = tag
                            if not dry_run:
                                model.save(str(cfg.best_model_dir))

                        rec = {
                            "tag": tag,
                            "epoch": epoch,
                            "step_in_epoch": step,
                            "epoch_progress": ep_prog,
                            "train_loss": round(avg_loss, 6),
                            "dev_roc_auc": round(dev_auc, 6),
                            "dev_pr_auc": round(dev_pr, 6),
                            "dev_best_thr": round(dev_thr, 6),
                            "dev_f1_at_best_thr": round(dev_f1, 6),
                            "dev_acc_at_best_thr": round(dev_acc, 6),
                            "is_best": is_best,
                        }
                        history.append(rec)
                        mark = " *BEST*" if is_best else ""
                        print(
                            f"  [{tag}] loss={avg_loss:.4f} | dev ROC-AUC={dev_auc:.4f} | "
                            f"PR-AUC={dev_pr:.4f} | F1={dev_f1:.4f} (thr={dev_thr:.4f}){mark}",
                            flush=True,
                        )
                        if not dry_run:
                            _save_train_summary(
                                cfg.output_dir / "train_summary.json",
                                {
                                    "base_model": cfg.backbone_name,
                                    "data_dir": str(cfg.data_dir),
                                    "seed": cfg.seed,
                                    "epochs": cfg.epochs,
                                    "batch_size": cfg.batch_size,
                                    "grad_accum_steps": cfg.grad_accum_steps,
                                    "learning_rate": cfg.learning_rate,
                                    "weight_decay": cfg.weight_decay,
                                    "warmup_ratio": cfg.warmup_ratio,
                                    "loss": cfg.loss,
                                    "margin": cfg.margin,
                                    "fp16": use_fp16,
                                    "device": device,
                                    "selection_metric": cfg.selection_metric,
                                    "best_checkpoint_tag": best_tag,
                                    "best_dev_roc_auc": round(best_dev_auc, 6),
                                    "fingerprint": fingerprint,
                                    "train_elapsed_seconds": round(time.perf_counter() - t_train0, 2),
                                    "history": history,
                                },
                            )
                        clear_cuda_cache(device)
                        model.train()

                print(
                    f"  Hoàn tất Epoch {epoch}/{run_epochs} trong {time.perf_counter() - t_ep0:.1f}s",
                    flush=True,
                )
                clear_cuda_cache(device)
        except torch.cuda.OutOfMemoryError as exc:
            oom_note = (
                f"Dừng sớm do CUDA OutOfMemoryError ({exc}); best checkpoint `{best_tag}` "
                f"(dev ROC-AUC = {best_dev_auc:.4f}) đã được lưu an toàn và dùng để đánh giá."
            )
            print(f"CẢNH BÁO: {oom_note}", flush=True)
            if not cfg.best_model_dir.is_dir() or best_tag == "none":
                raise

        train_elapsed = time.perf_counter() - t_train0
        del model, optimizer, scheduler, scaler
        clear_cuda_cache(device)

    if dry_run:
        print("DRY-RUN thành công!", flush=True)
        return {"dry_run": True, "best_tag": best_tag, "best_dev_roc_auc": best_dev_auc}

    # Nạp best checkpoint để chọn ngưỡng trên dev & đánh giá 5 mặt cắt test
    print(f"\n=== Đánh giá Best Checkpoint `{cfg.best_model_dir}` ({best_tag}) ===", flush=True)
    t_eval0 = time.perf_counter()
    best_model = SentenceTransformer(str(cfg.best_model_dir), device=device)
    best_model.max_seq_length = cfg.max_length
    best_model.eval()

    # Warm-up GPU
    score_bi_encoder(best_model, dev_items[:16], batch_size=cfg.eval_batch_size, device=device)

    dev_scores, dev_infer_seconds = score_bi_encoder(
        best_model, dev_items, batch_size=cfg.eval_batch_size, device=device
    )
    dev_labels = np.array([it.label for it in dev_items], dtype=np.int64)
    best_thr, best_dev_f1 = find_optimal_f1_threshold(dev_scores, dev_labels)
    dev_report = evaluate_split_records(
        dev_items,
        dev_scores,
        dev_infer_seconds,
        threshold=best_thr,
        train_sentences=train_sentences,
    )

    test_reports: dict[str, dict[str, Any]] = {}
    for split_key, items in test_splits_items.items():
        scores, infer_sec = score_bi_encoder(
            best_model, items, batch_size=cfg.eval_batch_size, device=device
        )
        rep = evaluate_split_records(
            items,
            scores,
            infer_sec,
            threshold=best_thr,
            train_sentences=train_sentences,
        )
        test_reports[split_key] = rep
        m = rep["metrics"]
        print(
            f"  [{split_key:16s}] n={rep['n_samples']:4d} | Acc={m['accuracy']*100:6.2f}% | "
            f"F1={m['f1']*100:6.2f}% | AUC={m['roc_auc']:.4f} | "
            f"PR-AUC={m['pr_auc']:.4f} | {rep['ms_per_pair']:.4f} ms/cặp",
            flush=True,
        )

    eval_elapsed = time.perf_counter() - t_eval0
    del best_model
    clear_cuda_cache(device)

    # Lưu metadata.json vào checkpoint best
    metadata = {
        "architecture": "bi-encoder",
        "base_model": cfg.backbone_name,
        "data_dir": str(cfg.data_dir),
        "max_seq_length": cfg.max_length,
        "threshold": round(float(best_thr), 6),
        "best_checkpoint_tag": best_tag,
        "best_dev_roc_auc": round(float(dev_report["metrics"]["roc_auc"]), 6),
        "dev_optimal_f1": round(float(best_dev_f1), 6),
        "preprocessing": {
            "use_word_segmentation": cfg.preprocessing.use_word_segmentation,
            "lowercase": cfg.preprocessing.lowercase,
            "prefix": cfg.preprocessing.prefix,
            "tokenizer_backend": cfg.preprocessing.tokenizer_backend,
        },
        "fingerprint": fingerprint,
    }
    (cfg.best_model_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    final_summary = {
        "base_model": cfg.backbone_name,
        "data_dir": str(cfg.data_dir),
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "grad_accum_steps": cfg.grad_accum_steps,
        "learning_rate": cfg.learning_rate,
        "weight_decay": cfg.weight_decay,
        "warmup_ratio": cfg.warmup_ratio,
        "loss": cfg.loss,
        "margin": cfg.margin,
        "fp16": use_fp16,
        "device": device,
        "selection_metric": cfg.selection_metric,
        "best_checkpoint_tag": best_tag,
        "best_dev_roc_auc": round(float(dev_report["metrics"]["roc_auc"]), 6),
        "dev_optimal_threshold": round(float(best_thr), 6),
        "dev_optimal_f1": round(float(best_dev_f1), 6),
        "fingerprint": fingerprint,
        "train_elapsed_seconds": round(train_elapsed, 2),
        "eval_elapsed_seconds": round(eval_elapsed, 2),
        "note": oom_note,
        "history": history,
    }

    _save_train_summary(cfg.output_dir / "train_summary.json", final_summary)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    _save_train_summary(cfg.reports_dir / "train_summary.json", final_summary)

    eval_payload = {
        "model_name": cfg.backbone_name,
        "architecture": "bi-encoder",
        "fine_tuned": True,
        "checkpoint_dir": str(cfg.best_model_dir),
        "summary": final_summary,
        "dev": dev_report,
        "test_splits": test_reports,
    }
    (cfg.reports_dir / "bi_encoder_gop_3_bo_eval_results.json").write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report_md = build_markdown_report(cfg, final_summary, dev_report, test_reports)
    (cfg.reports_dir / "bi_encoder_gop_3_bo_report.md").write_text(report_md, encoding="utf-8")

    print(
        f"\nHoàn tất! Đã lưu checkpoint tại `{cfg.best_model_dir}` và báo cáo tại `{cfg.reports_dir}`.",
        flush=True,
    )
    return eval_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Huấn luyện và đánh giá Bi-Encoder trên tập dữ liệu gộp 3 bộ (data/gop_3_bo/)."
    )
    parser.add_argument(
        "--config",
        default="configs/bi_encoder_gop_3_bo_config.yaml",
        help="Đường dẫn tệp cấu hình YAML.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chạy kiểm tra nhanh trên 32 mẫu (không ghi đè checkpoint).",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Bỏ qua huấn luyện, chỉ nạp best checkpoint để đánh giá 5 mặt cắt.",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    run_pipeline(cfg, dry_run=args.dry_run, eval_only=args.eval_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
