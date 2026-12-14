"""Chạy mô hình PhoBERT gốc chưa fine-tune (`lan0`) trên tập dữ liệu gộp 2 bộ (`data/gop2bo/`).

Tách biệt hoàn toàn với các mô hình và báo cáo cũ:
- Cấu hình: `configs/gop2bo/phobert_goc.yaml`
- Checkpoint độc lập: `artifacts/gop2bo/phobert_goc/best/`
- Kết quả & báo cáo: `reports/gop2bo/phobert_goc/`
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch

from src.cross_encoder import PhoBERTCrossEncoder
from src.lan0_gop_3_bo import (
    Lan0Gop3Config,
    _load_pretrained_backbone,
    _resolve_device,
    load_lan0_gop3_config,
)
from src.preprocessing import TextPreprocessor
from src.train_cross_encoder_gop_3_bo import evaluate_file_with_loaded_model
from src.train_cross_encoder_v2 import load_split, set_seed

_MULTISPACE_RE = re.compile(r"\s+")


def _render_markdown(payload: dict[str, Any]) -> str:
    """Sinh báo cáo Markdown Tiếng Việt cho baseline PhoBERT gốc trên `data/gop2bo/`."""
    lines: list[str] = [
        "# Báo cáo Baseline PhoBERT Gốc chưa Fine-tune (`lan0`) trên Tập Gộp 2 Bộ (`data/gop2bo/` — 65:35)",
        "",
        f"> **Mô hình nền tảng:** `{payload['model_name']}` (chưa fine-tune, `stage = {payload['stage']}`, `seed = {payload['seed']}`)",
        f"> **Checkpoint độc lập:** `{payload['checkpoint_dir']}` (`fingerprint`: `{payload['fingerprint']}`)",
        f"> **Cấu hình:** `configs/gop2bo/phobert_goc.yaml` · **Script:** `src/lan0_gop2bo.py`",
        f"> **Thiết bị:** `{payload['device']}` (`fp16={payload['fp16']}`) · **Thời gian đánh giá:** `{payload['elapsed_seconds']:.2f}s`",
        "",
        "---",
        "",
        f"## 1. Tổng hợp Kết quả trên `dev` và {len(payload['test_splits'])} Mặt cắt `test` (ngưỡng mặc định `0.5000`)",
        "",
        "| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE | TP / FP / TN / FN |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for name, rep in [("dev", payload["dev"]), *payload["test_splits"].items()]:
        m = rep["metrics"]
        cm = m["confusion_matrix"]
        ece = m["calibration_after_ts"]["ece"]
        lines.append(
            f"| `{name}` | {m['n_samples']:,} | {m['accuracy']*100:.2f}% | "
            f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1']*100:.2f}% | "
            f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {ece:.4f} | "
            f"{cm['tp']} / {cm['fp']} / {cm['tn']} / {cm['fn']} |"
        )

    test_rep = payload["test_splits"].get("test")
    if test_rep:
        lines.extend([
            "",
            "---",
            "",
            "## 2. Phân rã `type_breakdown` trên `test` tổng hợp",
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

    lines.append("")
    return "\n".join(lines)


def run_lan0_gop2bo(
    cfg: Lan0Gop3Config,
    *,
    device_arg: str = "auto",
    eval_only: bool = False,
) -> dict[str, Any]:
    """Khởi tạo (hoặc nạp) checkpoint PhoBERT gốc độc lập và đánh giá trên `data/gop2bo/`."""
    base = cfg.base
    device = _resolve_device(device_arg)
    use_fp16 = bool(base.fp16 and device == "cuda")
    preprocessor = TextPreprocessor.from_config(base.preprocessing)
    best_dir = Path(base.best_model_dir)

    if not eval_only:
        set_seed(base.seed)
        print(
            f"[LAN0_GOP2BO] Nạp PhoBERT gốc `{base.backbone_name}` (seed={base.seed}, device={device})...",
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
            f"[LAN0_GOP2BO] Đã lưu checkpoint độc lập tại `{best_dir}` "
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
        "alias": "lan0_gop2bo",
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
    (reports_dir / "lan0_gop2bo_eval_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (reports_dir / "lan0_gop2bo_report.md").write_text(
        _render_markdown(payload), encoding="utf-8"
    )

    print(f"\n=== HOÀN TẤT LAN0_GOP2BO ({elapsed:.2f}s trên {device}) ===")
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
        description="Chạy PhoBERT gốc chưa fine-tune (lan0) có lưu checkpoint trên tập data/gop2bo/."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gop2bo/phobert_goc.yaml",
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
    run_lan0_gop2bo(cfg, device_arg=args.device, eval_only=args.eval_only)


if __name__ == "__main__":
    main()
