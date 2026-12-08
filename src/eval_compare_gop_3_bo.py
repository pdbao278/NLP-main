"""Đánh giá & so sánh song song mô hình cũ (`lan1_v2`) vs mô hình mới (`gop_3_bo`).

Chạy trên cùng 5 mặt cắt test trong `data/gop_3_bo/`:
- test_viepaws.json, test_viqp.json, test_vianli.json, test_double_neg.json, test.json
Xuất báo cáo riêng ra `reports/gop_3_bo/so_sanh_lan1_v2_vs_gop_3_bo.{json,md}`,
hoàn toàn tách biệt và không ghi đè các tệp báo cáo cũ.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch

from src.cross_encoder import PhoBERTCrossEncoder
from src.preprocessing import TextPreprocessor
from src.train_cross_encoder_gop_3_bo import (
    DEFAULT_TEST_SPLITS,
    Gop3BoConfig,
    evaluate_file_with_loaded_model,
    load_gop3_config,
)
from src.train_cross_encoder_v2 import load_split

_MULTISPACE_RE = re.compile(r"\s+")


def _eval_checkpoint(
    ckpt_dir: Path,
    cfg: Gop3BoConfig,
    preprocessor: TextPreprocessor,
    train_norm_sents: set[str],
    device: str,
) -> dict[str, Any]:
    """Nạp 1 checkpoint đã lưu và đánh giá trên dev + 5 mặt cắt test của `data/gop_3_bo/`."""
    base = cfg.base
    use_fp16 = bool(base.fp16 and device == "cuda")
    ce = PhoBERTCrossEncoder.load(
        ckpt_dir,
        preprocessor,
        expected_max_length=base.max_length,
        expected_truncation=base.truncation,
        expected_symmetry_mode=base.symmetry_mode,
        device=device,
        fp16=use_fp16,
    )
    data_dir = Path(base.data_dir)
    results: dict[str, Any] = {
        "checkpoint_dir": str(ckpt_dir),
        "temperature": float(ce.temperature),
        "threshold": float(ce.threshold),
        "dev": evaluate_file_with_loaded_model(
            ce, preprocessor, data_dir / "dev.json", base, device, ce.threshold, ce.temperature, train_norm_sents
        ),
        "test_splits": {},
    }
    for split_file in cfg.test_splits:
        sp_path = data_dir / split_file
        if sp_path.is_file():
            results["test_splits"][Path(split_file).stem] = evaluate_file_with_loaded_model(
                ce, preprocessor, sp_path, base, device, ce.threshold, ce.temperature, train_norm_sents
            )
    return results


def _render_markdown(
    old_res: dict[str, Any],
    new_res: dict[str, Any],
    split_keys: list[str],
) -> str:
    """Tạo bảng so sánh Markdown bằng Tiếng Việt giữa `lan1_v2` và `gop_3_bo`."""
    lines: list[str] = [
        "# Báo cáo So sánh Mô hình PhoBERT Cross-Encoder: `lan1_v2` (1 bộ) vs `gop_3_bo` (Đa nguồn)",
        "",
        f"- **Mô hình cũ (`lan1_v2`):** `{old_res['checkpoint_dir']}` — `T = {old_res['temperature']:.4f}`, `threshold = {old_res['threshold']:.4f}`",
        f"- **Mô hình mới (`gop_3_bo`):** `{new_res['checkpoint_dir']}` — `T = {new_res['temperature']:.4f}`, `threshold = {new_res['threshold']:.4f}`",
        "",
        "## 1. Bảng tổng hợp trên 5 mặt cắt Test",
        "",
        "| Mặt cắt Test | Số mẫu | Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for sk in split_keys:
        om = old_res["test_splits"][sk]["metrics"]
        nm = new_res["test_splits"][sk]["metrics"]
        lines.append(
            f"| `{sk}` | {om['n_samples']} | `lan1_v2` (Cũ) | "
            f"{om['accuracy']*100:.2f}% | {om['precision']*100:.2f}% | {om['recall']*100:.2f}% | "
            f"{om['f1']*100:.2f}% | {om['roc_auc']:.4f} | {om['pr_auc']:.4f} | {om['calibration_after_ts']['ece']:.4f} |"
        )
        lines.append(
            f"| `{sk}` | {nm['n_samples']} | **`gop_3_bo` (Mới)** | "
            f"**{nm['accuracy']*100:.2f}%** | **{nm['precision']*100:.2f}%** | **{nm['recall']*100:.2f}%** | "
            f"**{nm['f1']*100:.2f}%** | **{nm['roc_auc']:.4f}** | **{nm['pr_auc']:.4f}** | **{nm['calibration_after_ts']['ece']:.4f}** |"
        )

    for focus_key, title in [
        ("test_vianli", "2. Phân rã `type_breakdown` trên `test_vianli` (150 nhãn 0 vs 10 nhãn 1)"),
        ("test_double_neg", "3. Phân rã `type_breakdown` trên `test_double_neg` (Phủ định kép 50/50)"),
        ("test", "4. Phân rã `type_breakdown` toàn bộ trên `test` tổng hợp"),
    ]:
        if focus_key not in old_res["test_splits"] or focus_key not in new_res["test_splits"]:
            continue
        lines.extend([
            "",
            f"## {title}",
            "",
            "| `type` | Nhãn | Tổng | Đúng (`lan1_v2`) | Đúng (`gop_3_bo`) | Chênh lệch |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        otb = old_res["test_splits"][focus_key]["type_breakdown"]
        ntb = new_res["test_splits"][focus_key]["type_breakdown"]
        for t in sorted(ntb.keys()):
            o_info = otb.get(t, {"correct": 0, "total": ntb[t]["total"], "accuracy": 0.0})
            n_info = ntb[t]
            diff = (n_info["accuracy"] - o_info["accuracy"]) * 100
            sign = "+" if diff >= 0 else ""
            lines.append(
                f"| `{t}` | `{n_info['label']}` | {n_info['total']} | "
                f"{o_info['correct']}/{o_info['total']} ({o_info['accuracy']*100:.2f}%) | "
                f"**{n_info['correct']}/{n_info['total']} ({n_info['accuracy']*100:.2f}%)** | "
                f"{sign}{diff:.2f}% |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="So sánh mô hình cũ `lan1_v2` và mô hình mới `gop_3_bo` trên 5 mặt cắt test."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gop_3_bo/cross_encoder.yaml",
        help="File YAML cấu hình của tập mới.",
    )
    parser.add_argument(
        "--old-model-dir",
        type=str,
        default="artifacts/lan1_viepaws/cross_encoder_v2/best",
        help="Thư mục checkpoint mô hình cũ (`lan1_v2`).",
    )
    parser.add_argument(
        "--new-model-dir",
        type=str,
        default="artifacts/gop_3_bo/cross_encoder/best",
        help="Thư mục checkpoint mô hình mới (`gop_3_bo`).",
    )
    args = parser.parse_args()

    cfg = load_gop3_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preprocessor = TextPreprocessor.from_config(cfg.base.preprocessing)
    data_dir = Path(cfg.base.data_dir)
    train_samples = load_split(data_dir / "train.json", preprocessor)
    train_norm_sents = {
        _MULTISPACE_RE.sub(" ", s.raw_a.strip().lower()) for s in train_samples
    } | {_MULTISPACE_RE.sub(" ", s.raw_b.strip().lower()) for s in train_samples}

    old_ckpt = Path(args.old_model_dir)
    new_ckpt = Path(args.new_model_dir)
    if not old_ckpt.is_dir():
        raise FileNotFoundError(f"Không tìm thấy mô hình cũ tại: {old_ckpt}")
    if not new_ckpt.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình mới tại: {new_ckpt}. Hãy chạy train trước bằng src/train_cross_encoder_gop_3_bo.py."
        )

    old_res = _eval_checkpoint(old_ckpt, cfg, preprocessor, train_norm_sents, device)
    new_res = _eval_checkpoint(new_ckpt, cfg, preprocessor, train_norm_sents, device)

    split_keys = [Path(s).stem for s in (cfg.test_splits or DEFAULT_TEST_SPLITS) if Path(s).stem in new_res["test_splits"]]
    reports_dir = Path(cfg.base.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    payload = {"old_model": old_res, "new_model": new_res}
    json_path = reports_dir / "so_sanh_lan1_v2_vs_gop_3_bo.json"
    md_path = reports_dir / "so_sanh_lan1_v2_vs_gop_3_bo.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(old_res, new_res, split_keys), encoding="utf-8")

    print(f"Đã xuất báo cáo so sánh:\n- {json_path}\n- {md_path}")


if __name__ == "__main__":
    main()
