"""Chạy mô hình PhoBERT gốc chưa fine-tune (`lan0`) trên tập dữ liệu gộp 3 bộ (`data/gop_3_bo/`).

Tách biệt hoàn toàn với các mô hình và báo cáo trước đó:
- Cấu hình: `configs/lan0_gop_3_bo_config.yaml`
- Checkpoint độc lập: `artifacts/cross_encoder/lan0_gop_3_bo/best/`
- Kết quả & báo cáo: `reports/lan0_gop_3_bo/`
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging as hf_logging

from src.config import PreprocessingConfig, VALID_SYMMETRY_MODES, VALID_TRUNCATION_STRATEGIES
from src.cross_encoder import PhoBERTCrossEncoder
from src.preprocessing import TextPreprocessor
from src.train_cross_encoder_gop_3_bo import (
    DEFAULT_TEST_SPLITS,
    evaluate_file_with_loaded_model,
)
from src.train_cross_encoder_v2 import V2Config, load_split, set_seed

hf_logging.set_verbosity_error()
_MULTISPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class Lan0Gop3Config:
    """Cấu hình chạy baseline PhoBERT gốc (`lan0`) có lưu checkpoint trên `data/gop_3_bo/`."""

    base: V2Config
    stage: int = 0
    temperature: float = 1.0
    threshold: float = 0.5
    local_files_only: bool = True
    test_splits: tuple[str, ...] = field(default_factory=lambda: DEFAULT_TEST_SPLITS)


def load_lan0_gop3_config(path: str | Path) -> Lan0Gop3Config:
    """Đọc và kiểm tra cấu hình YAML cho baseline PhoBERT gốc trên `data/gop_3_bo/`."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    model_raw = raw["model"]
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
        epochs=0,
        batch_size=int(eval_raw["batch_size"]),
        grad_accum_steps=1,
        learning_rate=0.0,
        warmup_ratio=0.0,
        weight_decay=0.0,
        fp16=bool(model_raw.get("fp16", False)),
        gradient_checkpointing=False,
        bidirectional_augment=False,
        label_smoothing=0.0,
        eval_per_epoch=1,
        selection_metric="roc_auc",
        dataloader_seed_offset=0,
        type_loss_weights={},
        fit_temperature=False,
        threshold_min=0.5,
        threshold_max=0.5,
        eval_batch_size=int(eval_raw["batch_size"]),
        reports_dir=str(eval_raw["reports_dir"]),
    )
    raw_splits = eval_raw.get("test_splits") or list(DEFAULT_TEST_SPLITS)
    return Lan0Gop3Config(
        base=base_cfg,
        stage=int(model_raw.get("stage", 0)),
        temperature=float(model_raw.get("temperature", 1.0)),
        threshold=float(model_raw.get("threshold", 0.5)),
        local_files_only=bool(model_raw.get("local_files_only", True)),
        test_splits=tuple(str(s) for s in raw_splits),
    )


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Đã yêu cầu chạy trên CUDA nhưng không phát hiện GPU khả dụng.")
    return requested


def _load_pretrained_backbone(backbone_name: str, local_files_only: bool) -> tuple[Any, Any]:
    """Nạp PhoBERT gốc; ưu tiên cache cục bộ để tránh lỗi mạng/xác thực khi không cần tải lại."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(backbone_name, local_files_only=local_files_only)
        model = AutoModelForSequenceClassification.from_pretrained(
            backbone_name, num_labels=2, local_files_only=local_files_only
        )
        return tokenizer, model
    except OSError:
        if not local_files_only:
            raise
        tokenizer = AutoTokenizer.from_pretrained(backbone_name, local_files_only=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            backbone_name, num_labels=2, local_files_only=False
        )
        return tokenizer, model


def _render_markdown(payload: dict[str, Any]) -> str:
    """Tạo báo cáo Markdown Tiếng Việt cho baseline PhoBERT gốc trên `data/gop_3_bo/`."""
    lines: list[str] = [
        "# Kết quả Baseline PhoBERT Gốc (`lan0_gop_3_bo`) trên Tập Dữ liệu Gộp 3 Bộ (`data/gop_3_bo/`)",
        "",
        f"- **Mô hình nền tảng:** `{payload['model_name']}` (chưa fine-tune, classification head khởi tạo ngẫu nhiên với `seed={payload['seed']}`)",
        f"- **Checkpoint độc lập:** `{payload['checkpoint_dir']}` (Fingerprint: `{payload['fingerprint']}`)",
        f"- **Cấu hình suy luận:** `stage={payload['stage']}`, `max_length={payload['max_length']}`, `truncation={payload['truncation']}`, `symmetry_mode={payload['symmetry_mode']}`, `T={payload['temperature']:.4f}`, `threshold={payload['threshold']:.4f}`",
        f"- **Thiết bị / Thời gian đánh giá:** `{payload['device']}` (`fp16={payload['fp16']}`) / `{payload['elapsed_seconds']:.2f}s`",
        "",
        "## 1. Tổng hợp trên `dev` và 5 mặt cắt `test`",
        "",
        "| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE | TP / FP / TN / FN |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _append_row(name: str, rep: dict[str, Any]) -> None:
        m = rep["metrics"]
        cm = m["confusion_matrix"]
        lines.append(
            f"| `{name}` | {m['n_samples']} | {m['accuracy']*100:.2f}% | "
            f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1']*100:.2f}% | "
            f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['calibration_after_ts']['ece']:.4f} | "
            f"{cm['tp']} / {cm['fp']} / {cm['tn']} / {cm['fn']} |"
        )

    _append_row("dev", payload["dev"])
    for split_key, rep in payload["test_splits"].items():
        _append_row(split_key, rep)

    test_rep = payload["test_splits"].get("test")
    if test_rep:
        lines.extend([
            "",
            "## 2. Phân rã theo `type` trên `test` tổng hợp",
            "",
            "| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score | Median score |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for t, info in test_rep["type_breakdown"].items():
            lines.append(
                f"| `{t}` | `{info['label']}` | {info['correct']}/{info['total']} | "
                f"{info['accuracy']*100:.2f}% | {info['mean_score']:.4f} | {info['median_score']:.4f} |"
            )

        if test_rep.get("source_breakdown"):
            lines.extend([
                "",
                "## 3. Phân rã theo `source` và `seen` / `unseen` trên `test`",
                "",
                "| Phân nhóm | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for src, info in test_rep["source_breakdown"].items():
                auc_s = f"{info['roc_auc']:.4f}" if info["roc_auc"] is not None else "N/A"
                pr_s = f"{info['pr_auc']:.4f}" if info["pr_auc"] is not None else "N/A"
                lines.append(
                    f"| Nguồn: `{src}` | {info['total']} | {info['accuracy']*100:.2f}% | "
                    f"{info['precision']*100:.2f}% | {info['recall']*100:.2f}% | {info['f1']*100:.2f}% | "
                    f"{auc_s} | {pr_s} |"
                )
            for key, label in [("seen", "Tập `seen`"), ("unseen", "Tập `unseen`")]:
                sub = test_rep.get("seen_vs_unseen", {}).get(key)
                if sub:
                    auc_s = f"{sub['roc_auc']:.4f}" if sub["roc_auc"] is not None else "N/A"
                    lines.append(
                        f"| {label} | {sub['n_samples']} | {sub['accuracy']*100:.2f}% | "
                        f"- | - | {sub['f1']*100:.2f}% | {auc_s} | - |"
                    )

    for split_key, section_idx, title in [
        ("test_viepaws", 4, "Phân rã `type_breakdown` trên `test_viepaws`"),
        ("test_viqp", 5, "Phân rã `type_breakdown` trên `test_viqp`"),
        ("test_vianli", 6, "Phân rã `type_breakdown` trên `test_vianli`"),
        ("test_double_neg", 7, "Phân rã `type_breakdown` trên `test_double_neg`"),
    ]:
        rep = payload["test_splits"].get(split_key)
        if not rep:
            continue
        lines.extend([
            "",
            f"## {section_idx}. {title}",
            "",
            "| `type` | Nhãn thật | Đúng / Tổng | Accuracy | Mean score |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for t, info in rep["type_breakdown"].items():
            lines.append(
                f"| `{t}` | `{info['label']}` | {info['correct']}/{info['total']} | "
                f"{info['accuracy']*100:.2f}% | {info['mean_score']:.4f} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_lan0_gop3(
    cfg: Lan0Gop3Config,
    *,
    device_arg: str = "auto",
    eval_only: bool = False,
) -> dict[str, Any]:
    """Khởi tạo (hoặc nạp) checkpoint PhoBERT gốc độc lập và đánh giá trên `data/gop_3_bo/`."""
    base = cfg.base
    device = _resolve_device(device_arg)
    use_fp16 = bool(base.fp16 and device == "cuda")
    preprocessor = TextPreprocessor.from_config(base.preprocessing)
    best_dir = Path(base.best_model_dir)

    if not eval_only:
        set_seed(base.seed)
        print(
            f"[LAN0_GOP_3_BO] Nạp PhoBERT gốc `{base.backbone_name}` (seed={base.seed}, device={device})...",
            flush=True,
        )
        tokenizer, model = _load_pretrained_backbone(base.backbone_name, cfg.local_files_only)
        ce_init = PhoBERTCrossEncoder(
            model=model,
            tokenizer=tokenizer,
            preprocessor=preprocessor,
            max_length=base.max_length,
            truncation=base.truncation,
            symmetry_mode=base.symmetry_mode,
            temperature=cfg.temperature,
            threshold=cfg.threshold,
            stage=cfg.stage,
            model_name=base.backbone_name,
            device=device,
            fp16=use_fp16,
        )
        metadata = ce_init.save_artifacts(best_dir, model_name=base.backbone_name)
        print(
            f"[LAN0_GOP_3_BO] Đã lưu checkpoint độc lập tại `{best_dir}` "
            f"(fingerprint={metadata.fingerprint})",
            flush=True,
        )
        del ce_init, model
        if device == "cuda":
            torch.cuda.empty_cache()

    if not best_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint tại `{best_dir}`. Hãy chạy không kèm --eval-only để tạo checkpoint."
        )

    ce = PhoBERTCrossEncoder.load(
        best_dir,
        preprocessor,
        expected_max_length=base.max_length,
        expected_truncation=base.truncation,
        expected_symmetry_mode=base.symmetry_mode,
        device=device,
        fp16=use_fp16,
    )
    meta_json = json.loads((best_dir / "metadata.json").read_text(encoding="utf-8"))

    data_dir = Path(base.data_dir)
    train_samples = load_split(data_dir / "train.json", preprocessor)
    train_norm_sents = {
        _MULTISPACE_RE.sub(" ", s.raw_a.strip().lower()) for s in train_samples
    } | {_MULTISPACE_RE.sub(" ", s.raw_b.strip().lower()) for s in train_samples}

    t_start = time.perf_counter()
    dev_eval = evaluate_file_with_loaded_model(
        ce,
        preprocessor,
        data_dir / "dev.json",
        base,
        device,
        ce.threshold,
        ce.temperature,
        train_norm_sents,
    )

    test_reports: dict[str, Any] = {}
    for split_file in cfg.test_splits:
        split_path = data_dir / split_file
        if not split_path.is_file():
            raise FileNotFoundError(f"Thiếu tệp kiểm thử: {split_path}")
        split_key = Path(split_file).stem
        test_reports[split_key] = evaluate_file_with_loaded_model(
            ce,
            preprocessor,
            split_path,
            base,
            device,
            ce.threshold,
            ce.temperature,
            train_norm_sents,
        )
    elapsed = time.perf_counter() - t_start

    out_dir = Path(base.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(base.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_name": base.backbone_name,
        "alias": "lan0_gop_3_bo",
        "fine_tuned": False,
        "stage": int(ce.stage),
        "seed": base.seed,
        "device": device,
        "fp16": use_fp16,
        "max_length": ce.max_length,
        "truncation": ce.truncation,
        "symmetry_mode": ce.symmetry_mode,
        "temperature": float(ce.temperature),
        "threshold": float(ce.threshold),
        "data_dir": base.data_dir,
        "checkpoint_dir": str(best_dir),
        "fingerprint": str(meta_json["fingerprint"]),
        "elapsed_seconds": round(elapsed, 2),
        "dev": dev_eval,
        "test_splits": test_reports,
    }

    summary = {
        k: payload[k]
        for k in (
            "model_name",
            "alias",
            "fine_tuned",
            "stage",
            "seed",
            "device",
            "fp16",
            "max_length",
            "truncation",
            "symmetry_mode",
            "temperature",
            "threshold",
            "data_dir",
            "checkpoint_dir",
            "fingerprint",
            "elapsed_seconds",
        )
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (reports_dir / "lan0_gop_3_bo_eval_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (reports_dir / "lan0_gop_3_bo_report.md").write_text(
        _render_markdown(payload), encoding="utf-8"
    )

    print(f"\n=== HOÀN TẤT LAN0_GOP_3_BO ({elapsed:.2f}s trên {device}) ===")
    for name, rep in [("dev", dev_eval), *test_reports.items()]:
        m = rep["metrics"]
        cm = m["confusion_matrix"]
        print(
            f"[{name}] (n={m['n_samples']}): "
            f"Acc={m['accuracy']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
            f"F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
            f"TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']}"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy PhoBERT gốc chưa fine-tune (lan0) có lưu checkpoint trên tập data/gop_3_bo/."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gop_3_bo/phobert_goc.yaml",
        help="Đường dẫn tới file cấu hình YAML.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Thiết bị chạy đánh giá (mặc định: auto).",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Nạp lại checkpoint đã lưu thay vì khởi tạo lại PhoBERT gốc.",
    )
    args = parser.parse_args()
    cfg = load_lan0_gop3_config(args.config)
    run_lan0_gop3(cfg, device_arg=args.device, eval_only=args.eval_only)


if __name__ == "__main__":
    main()
