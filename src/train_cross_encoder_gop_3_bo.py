"""Huấn luyện PhoBERT Cross-Encoder trên tập dữ liệu gộp mới (`data/gop_3_bo/`).

Tách biệt hoàn toàn với các tệp huấn luyện cũ (`train_cross_encoder.py`, `train_cross_encoder_v2.py`),
lưu checkpoint vào `artifacts/cross_encoder/gop_3_bo/` và báo cáo vào `reports/gop_3_bo/`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    logging as hf_logging,
)

from src.config import PreprocessingConfig, VALID_SYMMETRY_MODES, VALID_TRUNCATION_STRATEGIES
from src.cross_encoder import PhoBERTCrossEncoder
from src.preprocessing import TextPreprocessor
from src.train_cross_encoder_v2 import (
    V2Config,
    WeightedPairDataset,
    WeightedPairSample,
    build_eval_report,
    combine_probs,
    find_bounded_threshold,
    fit_temperature_consistent,
    forward_symmetric_logits,
    load_split,
    set_seed,
)

hf_logging.set_verbosity_error()
_MULTISPACE_RE = re.compile(r"\s+")

DEFAULT_TEST_SPLITS = (
    "test.json",
    "test_viepaws.json",
    "test_viqp.json",
    "test_vianli.json",
    "test_double_neg.json",
)


@dataclass(frozen=True)
class Gop3BoConfig:
    """Cấu hình huấn luyện & đánh giá đa mặt cắt cho tập dữ liệu `data/gop_3_bo/`."""

    base: V2Config
    test_splits: tuple[str, ...] = field(default_factory=lambda: DEFAULT_TEST_SPLITS)


def load_gop3_config(path: str | Path) -> Gop3BoConfig:
    """Đọc cấu hình YAML riêng cho mô hình tập mới `data/gop_3_bo/`."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    model_raw = raw["model"]
    train_raw = raw["training"]
    cal_raw = raw["calibration"]
    eval_raw = raw["evaluation"]

    truncation = str(model_raw["truncation"])
    symmetry = str(model_raw["symmetry_mode"])
    if truncation not in VALID_TRUNCATION_STRATEGIES:
        raise ValueError(f"truncation không hợp lệ: {truncation!r}")
    if symmetry not in VALID_SYMMETRY_MODES:
        raise ValueError(f"symmetry_mode không hợp lệ: {symmetry!r}")

    base_cfg = V2Config(
        seed=int(raw["seed"]),
        preprocessing=PreprocessingConfig(**raw["preprocessing"]),
        backbone_name=str(model_raw["backbone_name"]),
        max_length=int(model_raw["max_length"]),
        truncation=truncation,
        symmetry_mode=symmetry,
        output_dir=str(model_raw["output_dir"]),
        best_model_dir=str(model_raw["best_model_dir"]),
        data_dir=str(raw["data"]["data_dir"]),
        epochs=int(train_raw["epochs"]),
        batch_size=int(train_raw["batch_size"]),
        grad_accum_steps=int(train_raw["grad_accum_steps"]),
        learning_rate=float(train_raw["learning_rate"]),
        warmup_ratio=float(train_raw["warmup_ratio"]),
        weight_decay=float(train_raw["weight_decay"]),
        fp16=bool(train_raw["fp16"]),
        gradient_checkpointing=bool(train_raw["gradient_checkpointing"]),
        bidirectional_augment=bool(train_raw["bidirectional_augment"]),
        label_smoothing=float(train_raw["label_smoothing"]),
        eval_per_epoch=int(train_raw["eval_per_epoch"]),
        selection_metric=str(train_raw["selection_metric"]),
        dataloader_seed_offset=int(train_raw["dataloader_seed_offset"]),
        type_loss_weights={
            str(k): float(v) for k, v in (train_raw.get("type_loss_weights") or {}).items()
        },
        fit_temperature=bool(cal_raw["fit_temperature"]),
        threshold_min=float(cal_raw["threshold_min"]),
        threshold_max=float(cal_raw["threshold_max"]),
        eval_batch_size=int(eval_raw["batch_size"]),
        reports_dir=str(eval_raw["reports_dir"]),
    )
    raw_splits = eval_raw.get("test_splits") or list(DEFAULT_TEST_SPLITS)
    return Gop3BoConfig(base=base_cfg, test_splits=tuple(str(s) for s in raw_splits))


def build_source_breakdown(
    split_path: Path,
    samples: list[WeightedPairSample],
    probs: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Thống kê chỉ số hiệu năng tách riêng theo từng nguồn (`source`) trong tệp JSON."""
    raw_items: list[dict[str, Any]] = json.loads(split_path.read_text(encoding="utf-8"))
    source_by_id = {str(item.get("id", "")): str(item.get("source", "unknown")) for item in raw_items}
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)

    for sample, prob in zip(samples, probs.tolist(), strict=True):
        src = source_by_id.get(sample.sample_id, "unknown")
        grouped[src].append((sample.label, float(prob)))

    breakdown: dict[str, dict[str, Any]] = {}
    for src, pairs in sorted(grouped.items()):
        y_true = np.array([y for y, _ in pairs], dtype=np.int64)
        y_prob = np.array([p for _, p in pairs], dtype=np.float64)
        y_pred = (y_prob >= threshold).astype(np.int64)
        has_two_classes = np.unique(y_true).size > 1
        breakdown[src] = {
            "total": len(pairs),
            "pos_count": int(np.sum(y_true == 1)),
            "neg_count": int(np.sum(y_true == 0)),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6) if has_two_classes else None,
            "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6) if has_two_classes else None,
        }
    return breakdown


def evaluate_file_with_loaded_model(
    ce: PhoBERTCrossEncoder,
    preprocessor: TextPreprocessor,
    split_path: Path,
    base_cfg: V2Config,
    device: str,
    threshold: float,
    temperature: float,
    train_norm_sents: set[str],
) -> dict[str, Any]:
    """Đánh giá đầy đủ một tệp test (metrics, calibration, type_breakdown, source_breakdown)."""
    samples = load_split(split_path, preprocessor)
    logits_ab, logits_ba, id_mask = forward_symmetric_logits(
        ce.model, ce.tokenizer, preprocessor, samples, base_cfg, device
    )
    raw_probs = combine_probs(logits_ab, logits_ba, id_mask, base_cfg.symmetry_mode, temperature=1.0)
    cal_probs = combine_probs(
        logits_ab, logits_ba, id_mask, base_cfg.symmetry_mode, temperature=temperature
    )
    report = build_eval_report(
        samples, cal_probs, raw_probs, threshold, temperature, train_norm_sents
    )
    report["source_breakdown"] = build_source_breakdown(split_path, samples, cal_probs, threshold)
    return report


def run_dry_check(cfg: Gop3BoConfig) -> dict[str, Any]:
    """Kiểm tra nhanh cấu hình, tiền xử lý và toàn bộ các tệp train/dev/test mà không train."""
    base = cfg.base
    preprocessor = TextPreprocessor.from_config(base.preprocessing)
    data_dir = Path(base.data_dir)

    train_samples = load_split(
        data_dir / "train.json",
        preprocessor,
        bidirectional_augment=base.bidirectional_augment,
        type_loss_weights=base.type_loss_weights,
    )
    dev_samples = load_split(data_dir / "dev.json", preprocessor)

    test_summary: dict[str, Any] = {}
    for split_file in cfg.test_splits:
        p = data_dir / split_file
        if not p.is_file():
            raise FileNotFoundError(f"Thiếu tệp kiểm thử: {p}")
        samples = load_split(p, preprocessor)
        n_pos = sum(1 for s in samples if s.label == 1)
        test_summary[split_file] = {
            "n_samples": len(samples),
            "label_1": n_pos,
            "label_0": len(samples) - n_pos,
        }

    weighted_counts: dict[str, int] = defaultdict(int)
    for s in train_samples:
        if s.weight != 1.0:
            weighted_counts[f"{s.item_type} (w={s.weight})"] += 1

    info = {
        "config_data_dir": base.data_dir,
        "output_dir": base.output_dir,
        "best_model_dir": base.best_model_dir,
        "reports_dir": base.reports_dir,
        "train_samples_effective": len(train_samples),
        "dev_samples": len(dev_samples),
        "weighted_train_groups": dict(sorted(weighted_counts.items())),
        "test_splits": test_summary,
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return info


def train_and_evaluate_gop3(cfg: Gop3BoConfig) -> dict[str, Any]:
    """Huấn luyện PhoBERT Cross-Encoder trên `data/gop_3_bo/` và đánh giá đủ 5 mặt cắt test."""
    base = cfg.base
    t_start = time.perf_counter()
    set_seed(base.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = bool(base.fp16 and device == "cuda")

    preprocessor = TextPreprocessor.from_config(base.preprocessing)
    data_dir = Path(base.data_dir)
    train_samples = load_split(
        data_dir / "train.json",
        preprocessor,
        bidirectional_augment=base.bidirectional_augment,
        type_loss_weights=base.type_loss_weights,
    )
    dev_samples = load_split(data_dir / "dev.json", preprocessor)

    print(
        f"[GOP_3_BO] Thiết bị: {device} (fp16={use_fp16}, grad_ckpt={base.gradient_checkpointing}) | "
        f"Train={len(train_samples)} (bidirectional={base.bidirectional_augment}) | Dev={len(dev_samples)} | "
        f"label_smoothing={base.label_smoothing} | type_weights={base.type_loss_weights}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(base.backbone_name)
    model = AutoModelForSequenceClassification.from_pretrained(base.backbone_name, num_labels=2)
    if device == "cuda" and base.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)

    def _collate(batch: list[WeightedPairSample]) -> dict[str, torch.Tensor]:
        encoded = tokenizer(
            [s.text_a for s in batch],
            [s.text_b for s in batch],
            padding=True,
            truncation=base.truncation,
            max_length=base.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([s.label for s in batch], dtype=torch.long)
        encoded["weights"] = torch.tensor([s.weight for s in batch], dtype=torch.float32)
        return encoded

    loader_gen = torch.Generator()
    loader_gen.manual_seed(base.seed + base.dataloader_seed_offset)
    train_loader = DataLoader(
        WeightedPairDataset(train_samples),
        batch_size=base.batch_size,
        shuffle=True,
        generator=loader_gen,
        collate_fn=_collate,
    )

    grad_accum = base.grad_accum_steps
    total_optim_steps = math.ceil(len(train_loader) / grad_accum) * base.epochs
    warmup_steps = int(total_optim_steps * base.warmup_ratio)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": base.weight_decay,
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
    optimizer = torch.optim.AdamW(grouped_params, lr=base.learning_rate, foreach=False)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optim_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    dev_labels = np.array([s.label for s in dev_samples], dtype=np.int64)
    best_primary = -1.0
    best_tie_f1 = -1.0
    best_checkpoint_tag = ""
    best_saved = False
    best_dir = Path(base.best_model_dir)
    if best_dir.exists():
        shutil.rmtree(best_dir)
    history: list[dict[str, Any]] = []

    n_batches = len(train_loader)
    eval_points = sorted(
        {
            max(1, min(n_batches, round(n_batches * k / base.eval_per_epoch)))
            for k in range(1, base.eval_per_epoch + 1)
        }
    )

    def _run_dev_eval(epoch: int, step: int, avg_train_loss: float) -> None:
        nonlocal best_primary, best_tie_f1, best_checkpoint_tag, best_saved
        if device == "cuda":
            torch.cuda.empty_cache()
        lab, lba, id_mask = forward_symmetric_logits(
            model, tokenizer, preprocessor, dev_samples, base, device
        )
        probs = combine_probs(lab, lba, id_mask, base.symmetry_mode, temperature=1.0)
        preds_05 = (probs >= 0.5).astype(np.int64)
        dev_acc = float(accuracy_score(dev_labels, preds_05))
        dev_f1 = float(f1_score(dev_labels, preds_05, zero_division=0))
        dev_prec = float(precision_score(dev_labels, preds_05, zero_division=0))
        dev_rec = float(recall_score(dev_labels, preds_05, zero_division=0))
        dev_auc = float(roc_auc_score(dev_labels, probs))
        dev_prauc = float(average_precision_score(dev_labels, probs))
        dev_nll = float(log_loss(dev_labels, np.clip(probs, 1e-7, 1 - 1e-7)))

        tag = f"ep{epoch}_step{step}"
        history.append(
            {
                "tag": tag,
                "epoch": epoch,
                "step_in_epoch": step,
                "epoch_progress": round(epoch - 1 + step / n_batches, 3),
                "train_loss": round(avg_train_loss, 6),
                "dev_acc_05": round(dev_acc, 6),
                "dev_f1_05": round(dev_f1, 6),
                "dev_prec_05": round(dev_prec, 6),
                "dev_rec_05": round(dev_rec, 6),
                "dev_roc_auc": round(dev_auc, 6),
                "dev_pr_auc": round(dev_prauc, 6),
                "dev_nll_raw": round(dev_nll, 6),
            }
        )
        print(
            f"  [Eval {tag}] loss={avg_train_loss:.4f} | "
            f"dev_AUC={dev_auc:.4f} | dev_F1@0.5={dev_f1:.4f} (P={dev_prec:.4f}, R={dev_rec:.4f})",
            flush=True,
        )

        primary = dev_auc if base.selection_metric == "roc_auc" else dev_f1
        improved = (primary > best_primary + 1e-12) or (
            abs(primary - best_primary) <= 1e-12 and dev_f1 > best_tie_f1
        )
        if improved:
            best_primary = primary
            best_tie_f1 = dev_f1
            best_checkpoint_tag = tag
            ce_best_snap = PhoBERTCrossEncoder(
                model=model,
                tokenizer=tokenizer,
                preprocessor=preprocessor,
                max_length=base.max_length,
                truncation=base.truncation,
                symmetry_mode=base.symmetry_mode,
                temperature=1.0,
                threshold=0.5,
                stage=1,
                model_name=base.backbone_name,
                device=device,
                fp16=use_fp16,
            )
            ce_best_snap.save_artifacts(best_dir, model_name=base.backbone_name)
            best_saved = True
            print(
                f"    -> Best mới ({tag}: {base.selection_metric}={primary:.4f}, F1@0.5={dev_f1:.4f}) — lưu tại {best_dir}",
                flush=True,
            )
        if device == "cuda":
            torch.cuda.empty_cache()
        model.train()

    for epoch in range(1, base.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        ep_t0 = time.perf_counter()
        print(f"Bắt đầu Epoch {epoch}/{base.epochs} (batches={n_batches})...", flush=True)

        for step, batch in enumerate(train_loader, start=1):
            weights = batch.pop("weights").to(device)
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                logits = model(**inputs).logits
                per_sample = F.cross_entropy(
                    logits,
                    labels,
                    label_smoothing=base.label_smoothing,
                    reduction="none",
                )
                raw_loss = (per_sample * weights).sum() / weights.sum().clamp_min(1e-8)
                loss = raw_loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(raw_loss.item())

            if step % grad_accum == 0 or step == n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step % 200 == 0:
                print(
                    f"  [Epoch {epoch}/{base.epochs}] step={step}/{n_batches} "
                    f"train_loss={running_loss / step:.4f}",
                    flush=True,
                )

            if step in eval_points:
                _run_dev_eval(epoch, step, running_loss / step)

        print(f"Xong Epoch {epoch} trong {time.perf_counter() - ep_t0:.1f}s", flush=True)

    if not best_saved:
        raise RuntimeError("Không lưu được checkpoint nào sau khi huấn luyện.")

    train_elapsed = time.perf_counter() - t_start

    del optimizer, scheduler, scaler, model
    if device == "cuda":
        torch.cuda.empty_cache()

    # Nạp lại best checkpoint và hiệu chuẩn hậu huấn luyện trên dev.json
    ce_best = PhoBERTCrossEncoder.load(
        best_dir,
        preprocessor,
        expected_max_length=base.max_length,
        expected_truncation=base.truncation,
        expected_symmetry_mode=base.symmetry_mode,
        device=device,
        fp16=use_fp16,
    )

    t_eval_start = time.perf_counter()
    dev_ab, dev_ba, dev_id = forward_symmetric_logits(
        ce_best.model, ce_best.tokenizer, preprocessor, dev_samples, base, device
    )
    temperature = (
        fit_temperature_consistent(dev_ab, dev_ba, dev_id, dev_labels, base.symmetry_mode)
        if base.fit_temperature
        else 1.0
    )
    dev_raw = combine_probs(dev_ab, dev_ba, dev_id, base.symmetry_mode, temperature=1.0)
    dev_cal = combine_probs(dev_ab, dev_ba, dev_id, base.symmetry_mode, temperature=temperature)
    bounded_thr, bounded_dev_f1 = find_bounded_threshold(
        dev_cal, dev_labels, min_thr=base.threshold_min, max_thr=base.threshold_max
    )

    ce_best.temperature = float(temperature)
    ce_best.threshold = float(bounded_thr)
    metadata = ce_best.save_metadata(best_dir, model_name=base.backbone_name)

    train_norm_sents = {
        _MULTISPACE_RE.sub(" ", s.raw_a.strip().lower()) for s in train_samples
    } | {_MULTISPACE_RE.sub(" ", s.raw_b.strip().lower()) for s in train_samples}

    dev_eval_bounded = build_eval_report(
        dev_samples, dev_cal, dev_raw, bounded_thr, temperature, train_norm_sents
    )
    dev_eval_bounded["source_breakdown"] = build_source_breakdown(
        data_dir / "dev.json", dev_samples, dev_cal, bounded_thr
    )

    # Đánh giá trên toàn bộ 5 mặt cắt test
    test_reports: dict[str, Any] = {}
    for split_file in cfg.test_splits:
        split_path = data_dir / split_file
        if not split_path.is_file():
            continue
        split_key = Path(split_file).stem
        test_reports[split_key] = evaluate_file_with_loaded_model(
            ce_best,
            preprocessor,
            split_path,
            base,
            device,
            bounded_thr,
            temperature,
            train_norm_sents,
        )

    # Bổ sung mốc ngưỡng 0.5 trên tập test tổng để đối chiếu công bằng
    test_total_samples = load_split(data_dir / "test.json", preprocessor)
    t_ab, t_ba, t_id = forward_symmetric_logits(
        ce_best.model, ce_best.tokenizer, preprocessor, test_total_samples, base, device
    )
    t_raw = combine_probs(t_ab, t_ba, t_id, base.symmetry_mode, temperature=1.0)
    t_cal = combine_probs(t_ab, t_ba, t_id, base.symmetry_mode, temperature=temperature)
    test_at_05 = build_eval_report(
        test_total_samples, t_cal, t_raw, 0.5, temperature, train_norm_sents
    )

    eval_elapsed = time.perf_counter() - t_eval_start

    out_dir = Path(base.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(base.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "backbone_name": base.backbone_name,
        "data_dir": base.data_dir,
        "best_checkpoint_tag": best_checkpoint_tag,
        "selection_metric": base.selection_metric,
        "best_selection_score": round(best_primary, 6),
        "calibrated_temperature": float(temperature),
        "bounded_threshold": float(bounded_thr),
        "bounded_dev_f1": round(bounded_dev_f1, 6),
        "fingerprint": metadata.fingerprint,
        "train_elapsed_seconds": round(train_elapsed, 2),
        "eval_elapsed_seconds": round(eval_elapsed, 2),
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (reports_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    eval_payload = {
        "model_name": base.backbone_name,
        "checkpoint_dir": base.best_model_dir,
        "summary": summary,
        "dev": dev_eval_bounded,
        "test_splits": test_reports,
        "test_at_05": test_at_05,
    }
    (reports_dir / "gop_3_bo_eval_results.json").write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"\n=== HOÀN TẤT HUẤN LUYỆN GOP_3_BO (train={train_elapsed/60:.1f}m, eval={eval_elapsed:.1f}s) ==="
    )
    print(
        f"Best={best_checkpoint_tag} | T={temperature:.4f} | thr={bounded_thr:.4f} "
        f"(khoảng [{base.threshold_min}, {base.threshold_max}])"
    )
    for split_key, rep in test_reports.items():
        m = rep["metrics"]
        cm = m["confusion_matrix"]
        print(
            f"\n[{split_key}] (n={m['n_samples']}): "
            f"Acc={m['accuracy']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
            f"F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
            f"ECE={m['calibration_after_ts']['ece']:.4f} | TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']}"
        )
        if split_key in ("test_vianli", "test_double_neg", "test"):
            for t, info in rep["type_breakdown"].items():
                print(
                    f"  - {t} (nhãn {info['label']}): {info['correct']}/{info['total']} "
                    f"({info['accuracy']*100:.2f}%)"
                )
    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện PhoBERT Cross-Encoder tách biệt trên tập dữ liệu mới data/gop_3_bo/."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cross_encoder_gop_3_bo_config.yaml",
        help="Đường dẫn tới file YAML cấu hình tập mới.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ kiểm tra cấu hình và đọc dữ liệu đầu vào mà không tải model hoặc train.",
    )
    args = parser.parse_args()
    cfg = load_gop3_config(args.config)
    if args.dry_run:
        run_dry_check(cfg)
    else:
        train_and_evaluate_gop3(cfg)


if __name__ == "__main__":
    main()
