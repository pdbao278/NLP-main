"""Huấn luyện PhoBERT Cross-Encoder trên tập dữ liệu gộp 2 bộ (`data/gop2bo/` — ViePAWS 65% : ViQP 35%).

Tách biệt hoàn toàn với các tệp huấn luyện cũ (`train_cross_encoder_v2.py`, `train_cross_encoder_gop_3_bo.py`),
lưu checkpoint vào `artifacts/gop2bo/cross_encoder/` và báo cáo vào `reports/gop2bo/cross_encoder/`.
Có bổ sung dọn cache CUDA định kỳ và cơ chế phục hồi an toàn nếu gặp OOM trên GPU 4GB.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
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

from src.cross_encoder import PhoBERTCrossEncoder
from src.preprocessing import TextPreprocessor
from src.train_cross_encoder_gop_3_bo import (
    Gop3BoConfig,
    build_source_breakdown,
    evaluate_file_with_loaded_model,
    load_gop3_config,
    run_dry_check,
)
from src.train_cross_encoder_v2 import (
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


def _load_backbone(backbone_name: str) -> tuple[Any, Any]:
    """Ưu tiên nạp PhoBERT từ cache cục bộ để tránh lỗi mạng, fallback tải online nếu chưa có."""
    try:
        tok = AutoTokenizer.from_pretrained(backbone_name, local_files_only=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            backbone_name, num_labels=2, local_files_only=True
        )
        return tok, mdl
    except OSError:
        tok = AutoTokenizer.from_pretrained(backbone_name)
        mdl = AutoModelForSequenceClassification.from_pretrained(backbone_name, num_labels=2)
        return tok, mdl


def _render_cross_encoder_markdown(
    cfg: Gop3BoConfig,
    eval_payload: dict[str, Any],
) -> str:
    """Sinh báo cáo Markdown Tiếng Việt cho PhoBERT Cross-Encoder trên `data/gop2bo/`."""
    base = cfg.base
    summary = eval_payload["summary"]
    dev_rep = eval_payload["dev"]
    test_reports = eval_payload["test_splits"]
    test_at_05 = eval_payload["test_at_05"]
    temp = float(summary["calibrated_temperature"])
    thr = float(summary["bounded_threshold"])

    lines: list[str] = [
        "# Báo cáo Huấn luyện & Hiệu chuẩn PhoBERT Cross-Encoder trên Tập Gộp 2 Bộ (`data/gop2bo/` — 65:35)",
        "",
        f"> **Mô hình nền tảng:** `{base.backbone_name}` (`max_length = {base.max_length}`, `truncation = {base.truncation}`, `symmetry_mode = {base.symmetry_mode}`, tách từ `pyvi`)",
        f"> **Checkpoint độc lập:** `{base.best_model_dir}` (`fingerprint`: `{summary['fingerprint']}`)",
        "> **Cấu hình:** `configs/gop2bo/cross_encoder.yaml` · **Script:** `src/train_cross_encoder_gop2bo.py`",
        f"> **Best checkpoint:** `{summary['best_checkpoint_tag']}` (`dev ROC-AUC = {summary['best_selection_score']:.4f}`) · **Thời gian huấn luyện:** `{summary['train_elapsed_seconds']:.2f}s`",
        f"> **Hiệu chuẩn trên `dev`:** `T = {temp:.4f}`, `threshold = {thr:.4f}` (miền `[{base.threshold_min}, {base.threshold_max}]`, `dev F1 = {summary['bounded_dev_f1']*100:.2f}%`)",
        "",
        "---",
        "",
        "## 1. Diễn biến Huấn luyện qua các Mốc Đánh giá trên `dev`",
        "",
        "| Mốc đánh giá | Epoch | Train Loss | Dev ROC-AUC | Dev F1 (`τ=0.5`) | Dev Precision | Dev Recall | Ghi chú |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for h in summary.get("history", []):
        note = "**Best Checkpoint (`ROC-AUC`)**" if h["tag"] == summary["best_checkpoint_tag"] else "—"
        lines.append(
            f"| `{h['tag']}` | {h['epoch_progress']:.1f} | `{h['train_loss']:.4f}` | "
            f"`{h['dev_roc_auc']:.4f}` | `{h['dev_f1_05']:.4f}` | `{h['dev_prec_05']:.4f}` | `{h['dev_rec_05']:.4f}` | {note} |"
        )

    if summary.get("note"):
        lines.extend(["", f"> **Ghi nhận kỹ thuật:** {summary['note']}"])

    lines.extend([
        "",
        "---",
        "",
        f"## 2. Kết quả Đánh giá trên `dev` và {len(test_reports)} Mặt cắt `test` (`T = {temp:.4f}`, `thr = {thr:.4f}`)",
        "",
        "| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE (sau TS) | TP / FP / TN / FN |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name, rep in [("dev", dev_rep), *test_reports.items()]:
        m = rep["metrics"]
        cm = m["confusion_matrix"]
        ece = m["calibration_after_ts"]["ece"]
        lines.append(
            f"| `{name}` | {m['n_samples']:,} | {m['accuracy']*100:.2f}% | "
            f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1']*100:.2f}% | "
            f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {ece:.4f} | "
            f"{cm['tp']} / {cm['fp']} / {cm['tn']} / {cm['fn']} |"
        )

    m_thr = test_reports["test"]["metrics"]
    cm_thr = m_thr["confusion_matrix"]
    m_05 = test_at_05["metrics"]
    cm_05 = m_05["confusion_matrix"]
    lines.extend([
        "",
        "### Đối chiếu ngưỡng tối ưu từ `dev` vs ngưỡng chuẩn `0.5000` trên `test` tổng",
        "",
        "| Ngưỡng | Accuracy | Precision | Recall | F1 | TP / FP / TN / FN | Tổng lỗi |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **`thr = {thr:.4f}`** *(chọn từ `dev`)* | **{m_thr['accuracy']*100:.2f}%** | {m_thr['precision']*100:.2f}% | {m_thr['recall']*100:.2f}% | **{m_thr['f1']*100:.2f}%** | {cm_thr['tp']} / {cm_thr['fp']} / {cm_thr['tn']} / {cm_thr['fn']} | {cm_thr['fp'] + cm_thr['fn']} |",
        f"| `thr = 0.5000` *(mốc chuẩn)* | {m_05['accuracy']*100:.2f}% | {m_05['precision']*100:.2f}% | {m_05['recall']*100:.2f}% | {m_05['f1']*100:.2f}% | {cm_05['tp']} / {cm_05['fp']} / {cm_05['tn']} / {cm_05['fn']} | {cm_05['fp'] + cm_05['fn']} |",
    ])

    test_main = test_reports["test"]
    lines.extend([
        "",
        "---",
        "",
        f"## 3. Phân rã theo từng nhóm `type` trên `test` tổng (`{test_main['metrics']['n_samples']:,}` mẫu)",
        "",
        "| Nhóm (`type`) | Nhãn thật | Tổng | Đúng | Sai | Accuracy | Mean score | Median score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for t, info in test_main["type_breakdown"].items():
        wrong = info["total"] - info["correct"]
        lines.append(
            f"| `{t}` | `{info['label']}` | {info['total']} | {info['correct']} | {wrong} | "
            f"{info['accuracy']*100:.2f}% | `{info['mean_score']:.4f}` | `{info['median_score']:.4f}` |"
        )

    svu = test_main.get("seen_vs_unseen", {})
    if svu:
        lines.extend([
            "",
            "## 4. Kiểm tra Tổng quát hóa (`seen` vs `unseen` trên `test`)",
            "",
            "| Phân nhóm | Số mẫu | Accuracy | F1 | ROC-AUC |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for key in ("unseen", "seen"):
            if key in svu:
                sub = svu[key]
                auc_s = f"{sub['roc_auc']:.4f}" if sub.get("roc_auc") is not None else "N/A"
                lines.append(
                    f"| `{key}` | {sub['n_samples']} | {sub['accuracy']*100:.2f}% | "
                    f"{sub['f1']*100:.2f}% | {auc_s} |"
                )

    lines.append("")
    return "\n".join(lines)


def train_and_evaluate_gop2bo(cfg: Gop3BoConfig, *, eval_only: bool = False) -> dict[str, Any]:
    """Huấn luyện đầy đủ, hiệu chuẩn và đánh giá 3 mặt cắt test cho tập `data/gop2bo/`."""
    base = cfg.base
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
    best_dir = Path(base.best_model_dir)
    out_dir = Path(base.output_dir)

    history: list[dict[str, Any]] = []
    best_primary = -1.0
    best_checkpoint_tag = "loaded_existing"
    train_elapsed = 0.0
    oom_note: str | None = None

    if eval_only:
        if not best_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy checkpoint để eval-only: {best_dir}")
        saved_summary = out_dir / "train_summary.json"
        if saved_summary.is_file():
            prev = json.loads(saved_summary.read_text(encoding="utf-8"))
            history = prev.get("history", [])
            best_primary = float(prev.get("best_selection_score", -1.0))
            best_checkpoint_tag = str(prev.get("best_checkpoint_tag", "loaded_existing"))
            train_elapsed = float(prev.get("train_elapsed_seconds", 0.0))
            oom_note = prev.get("note")
    else:
        t_start = time.perf_counter()
        print(
            f"[GOP2BO] Thiết bị: {device} (fp16={use_fp16}, grad_ckpt={base.gradient_checkpointing}) | "
            f"Train={len(train_samples)} (bidirectional={base.bidirectional_augment}) | Dev={len(dev_samples)} | "
            f"label_smoothing={base.label_smoothing} | type_weights={base.type_loss_weights}",
            flush=True,
        )

        tokenizer, model = _load_backbone(base.backbone_name)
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
        best_tie_f1 = -1.0
        best_saved = False
        if best_dir.exists():
            shutil.rmtree(best_dir)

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

        try:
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

                    if step % 400 == 0:
                        if device == "cuda":
                            torch.cuda.empty_cache()
                        print(
                            f"  [Epoch {epoch}/{base.epochs}] step={step}/{n_batches} "
                            f"train_loss={running_loss / step:.4f}",
                            flush=True,
                        )

                    if step in eval_points:
                        _run_dev_eval(epoch, step, running_loss / step)

                print(f"Xong Epoch {epoch} trong {time.perf_counter() - ep_t0:.1f}s", flush=True)
        except torch.cuda.OutOfMemoryError:
            oom_note = (
                f"Dừng sớm do CUDA OOM sau khi đã lưu best checkpoint tại {best_checkpoint_tag} "
                f"({base.selection_metric}={best_primary:.4f}); chuyển sang bước hiệu chuẩn và đánh giá."
            )
            print(f"\n[CẢNH BÁO] {oom_note}", flush=True)
            if not best_saved:
                raise

        train_elapsed = time.perf_counter() - t_start
        del optimizer, scheduler, scaler, model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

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
    dev_labels = np.array([s.label for s in dev_samples], dtype=np.int64)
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
        "note": oom_note,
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
    (reports_dir / "gop2bo_eval_results.json").write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (reports_dir / "gop2bo_cross_encoder_report.md").write_text(
        _render_cross_encoder_markdown(cfg, eval_payload), encoding="utf-8"
    )

    print(
        f"\n=== HOÀN TẤT HUẤN LUYỆN GOP2BO (train={train_elapsed/60:.1f}m, eval={eval_elapsed:.1f}s) ==="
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
    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện PhoBERT Cross-Encoder tách biệt trên tập dữ liệu gộp 2 bộ data/gop2bo/."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gop2bo/cross_encoder.yaml",
        help="Đường dẫn tới file YAML cấu hình tập gop2bo.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ kiểm tra cấu hình và đọc dữ liệu đầu vào mà không tải model hoặc train.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Nạp best checkpoint đã lưu để hiệu chuẩn & đánh giá lại.",
    )
    args = parser.parse_args()
    cfg = load_gop3_config(args.config)
    if args.dry_run:
        run_dry_check(cfg)
    else:
        train_and_evaluate_gop2bo(cfg, eval_only=args.eval_only)


if __name__ == "__main__":
    main()
