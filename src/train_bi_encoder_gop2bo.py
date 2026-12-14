"""Huấn luyện và đánh giá Bi-Encoder (`bkai-foundation-models/vietnamese-bi-encoder`)
trên tập dữ liệu gộp 2 bộ (`data/gop2bo/` — ViePAWS 65% : ViQP 35%).

Tách biệt hoàn toàn với các mô hình và báo cáo cũ:
- Config: `configs/gop2bo/bi_encoder.yaml`
- Checkpoint: `artifacts/gop2bo/bi_encoder/best`
- Báo cáo & kết quả: `reports/gop2bo/bi_encoder_ft/`
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from src.train_bi_encoder_gop_3_bo import (
    BiEncoderGop3BoConfig,
    _fmt_dec,
    _fmt_pct,
    load_config,
    run_pipeline,
)


def build_gop2bo_markdown_report(
    cfg: BiEncoderGop3BoConfig,
    summary: dict[str, Any],
    dev_report: dict[str, Any],
    test_reports: dict[str, dict[str, Any]],
) -> str:
    """Sinh báo cáo Markdown Tiếng Việt cho Bi-Encoder Fine-tuned trên `data/gop2bo/`."""
    thr = float(summary["dev_optimal_threshold"])
    n_splits = len(test_reports)
    test_main = test_reports["test"]
    n_types = len(test_main["type_breakdown"])
    lines: list[str] = [
        "# Báo cáo Huấn luyện & Đánh giá Bi-Encoder Fine-tuned trên Tập Gộp 2 Bộ (`data/gop2bo/` — 65:35)",
        "",
        f"> **Mô hình nền tảng:** `{cfg.backbone_name}` (`max_length = {cfg.max_length}`, tách từ `pyvi`, `lowercase = {cfg.preprocessing.lowercase}`)",
        f"> **Checkpoint độc lập:** `{cfg.best_model_dir}` (`fingerprint`: `{summary['fingerprint']}`)",
        "> **Cấu hình:** `configs/gop2bo/bi_encoder.yaml` · **Script:** `src/train_bi_encoder_gop2bo.py`",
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
        note = (
            "**Checkpoint tốt nhất (`ROC-AUC`)**"
            if h["tag"] == summary["best_checkpoint_tag"]
            else ("Best tạm" if h["is_best"] else "—")
        )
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
            f"## 2. Tổng hợp Kết quả trên `dev` và {n_splits} Mặt cắt `test` (tại ngưỡng `dev = {thr:.4f}`)",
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

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 3. Phân rã theo {n_types} Nhóm `type` trên `test` Tổng hợp (`{test_main['n_samples']:,}` mẫu)",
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Huấn luyện và đánh giá Bi-Encoder trên tập dữ liệu gộp 2 bộ (data/gop2bo/)."
    )
    parser.add_argument(
        "--config",
        default="configs/gop2bo/bi_encoder.yaml",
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
        help="Bỏ qua huấn luyện, chỉ nạp best checkpoint để đánh giá 3 mặt cắt.",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    payload = run_pipeline(cfg, dry_run=args.dry_run, eval_only=args.eval_only)

    if not args.dry_run:
        # Đổi tên tệp đầu ra sang quy ước `gop2bo` và xuất báo cáo chuẩn `gop2bo`
        old_json = cfg.reports_dir / "bi_encoder_gop_3_bo_eval_results.json"
        old_md = cfg.reports_dir / "bi_encoder_gop_3_bo_report.md"
        new_json = cfg.reports_dir / "bi_encoder_gop2bo_eval_results.json"
        new_md = cfg.reports_dir / "bi_encoder_gop2bo_report.md"

        new_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report_md = build_gop2bo_markdown_report(
            cfg, payload["summary"], payload["dev"], payload["test_splits"]
        )
        new_md.write_text(report_md, encoding="utf-8")
        if old_json.is_file():
            old_json.unlink()
        if old_md.is_file():
            old_md.unlink()
        print(f"- JSON gop2bo: {new_json}\n- Báo cáo gop2bo: {new_md}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
