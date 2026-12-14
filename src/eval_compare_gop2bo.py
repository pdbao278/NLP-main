"""Đánh giá & so sánh toàn diện cho thực nghiệm gộp 2 bộ (`data/gop2bo/` — ViePAWS 65% : ViQP 35%):

1. Tổng hợp 4 mô hình trên `data/gop2bo/` (`TF-IDF`, `PhoBERT gốc`, `Bi-Encoder FT`, `Cross-Encoder FT`).
2. So sánh trực tiếp 3 phiên bản PhoBERT Cross-Encoder trên cùng 3 mặt cắt `data/gop2bo/`:
   - `lan1_v2` (1 bộ ViePAWS)
   - `gop2bo` (2 bộ ViePAWS + ViQP, 65:35)
   - `gop_3_bo` (3 bộ + phủ định kép)
Xuất báo cáo riêng ra `reports/gop2bo/so_sanh_gop2bo/so_sanh_gop2bo.{json,md}`.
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
    Gop3BoConfig,
    evaluate_file_with_loaded_model,
    load_gop3_config,
)
from src.train_cross_encoder_v2 import load_split

_MULTISPACE_RE = re.compile(r"\s+")


def _eval_ce_checkpoint(
    ckpt_dir: Path,
    cfg: Gop3BoConfig,
    preprocessor: TextPreprocessor,
    train_norm_sents: set[str],
    device: str,
) -> dict[str, Any]:
    """Nạp 1 checkpoint Cross-Encoder và đánh giá trên dev + 3 mặt cắt test của `data/gop2bo/`."""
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
    del ce
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _render_markdown(
    models_4: list[tuple[str, dict[str, Any]]],
    ce_compare: dict[str, dict[str, Any]],
    split_keys: list[str],
) -> str:
    """Sinh báo cáo Markdown so sánh 4 mô hình `gop2bo` và đối chiếu 3 thế hệ Cross-Encoder."""
    lines: list[str] = [
        "# Báo cáo Tổng hợp & So sánh Thực nghiệm Tập Gộp 2 Bộ (`data/gop2bo/` — ViePAWS 65% : ViQP 35%)",
        "",
        "## 1. So sánh 4 Mô hình cùng chạy trên `data/gop2bo/`",
        "",
        "| Mặt cắt Test | Số mẫu | Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for sk in split_keys:
        for label, payload in models_4:
            rep = payload.get("test_splits", {}).get(sk)
            if not rep:
                continue
            m = rep["metrics"]
            n_s = rep.get("n_samples", m.get("n_samples", 0))
            roc_s = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "—"
            pr_s = f"{m['pr_auc']:.4f}" if m.get("pr_auc") is not None else "—"
            lines.append(
                f"| `{sk}` | {n_s} | {label} | "
                f"{m['accuracy']*100:.2f}% | {m['precision']*100:.2f}% | {m['recall']*100:.2f}% | "
                f"{m['f1']*100:.2f}% | {roc_s} | {pr_s} |"
            )

    lines.extend([
        "",
        "## 2. Đối chiếu PhoBERT Cross-Encoder: `lan1_v2` (1 bộ) vs `gop2bo` (2 bộ 65:35) vs `gop_3_bo` (3 bộ)",
        "",
        "| Mặt cắt Test | Số mẫu | Phiên bản Cross-Encoder | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | ECE |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    ce_order = [
        ("lan1_v2", "`lan1_v2` (1 bộ ViePAWS)"),
        ("gop2bo", "**`gop2bo` (2 bộ 65:35)**"),
        ("gop_3_bo", "`gop_3_bo` (3 bộ + phủ định kép)"),
    ]
    for sk in split_keys:
        for key, label in ce_order:
            if key not in ce_compare or sk not in ce_compare[key]["test_splits"]:
                continue
            m = ce_compare[key]["test_splits"][sk]["metrics"]
            ece = m["calibration_after_ts"]["ece"]
            lines.append(
                f"| `{sk}` | {m['n_samples']} | {label} | "
                f"{m['accuracy']*100:.2f}% | {m['precision']*100:.2f}% | {m['recall']*100:.2f}% | "
                f"{m['f1']*100:.2f}% | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {ece:.4f} |"
            )

    if "gop2bo" in ce_compare and "test" in ce_compare["gop2bo"]["test_splits"]:
        lines.extend([
            "",
            "## 3. Phân rã `type_breakdown` trên `test` tổng hợp (`2.096` mẫu)",
            "",
            "| Nhóm `type` | Nhãn | Tổng | `lan1_v2` | **`gop2bo` (2 bộ)** | `gop_3_bo` (3 bộ) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        tb_2 = ce_compare["gop2bo"]["test_splits"]["test"]["type_breakdown"]
        tb_1 = ce_compare.get("lan1_v2", {}).get("test_splits", {}).get("test", {}).get("type_breakdown", {})
        tb_3 = ce_compare.get("gop_3_bo", {}).get("test_splits", {}).get("test", {}).get("type_breakdown", {})
        for t in sorted(tb_2.keys()):
            i2 = tb_2[t]
            i1 = tb_1.get(t)
            i3 = tb_3.get(t)
            s1 = f"{i1['correct']}/{i1['total']} ({i1['accuracy']*100:.2f}%)" if i1 else "—"
            s2 = f"**{i2['correct']}/{i2['total']} ({i2['accuracy']*100:.2f}%)**"
            s3 = f"{i3['correct']}/{i3['total']} ({i3['accuracy']*100:.2f}%)" if i3 else "—"
            lines.append(f"| `{t}` | `{i2['label']}` | {i2['total']} | {s1} | {s2} | {s3} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tổng hợp 4 mô hình gop2bo và so sánh Cross-Encoder lan1_v2 vs gop2bo vs gop_3_bo."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gop2bo/cross_encoder.yaml",
        help="File YAML cấu hình Cross-Encoder của gop2bo.",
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

    # Đọc kết quả 4 mô hình gop2bo đã chạy
    models_4_candidates = [
        ("TF-IDF + Cosine", Path("reports/gop2bo/tfidf/tfidf_gop2bo_eval_results.json")),
        ("PhoBERT gốc (`lan0`)", Path("reports/gop2bo/phobert_goc/lan0_gop2bo_eval_results.json")),
        ("Bi-Encoder Fine-tuned", Path("reports/gop2bo/bi_encoder_ft/bi_encoder_gop2bo_eval_results.json")),
        ("**PhoBERT Cross-Encoder FT**", Path("reports/gop2bo/cross_encoder/gop2bo_eval_results.json")),
    ]
    models_4: list[tuple[str, dict[str, Any]]] = []
    for name, path in models_4_candidates:
        data = _load_optional_json(path)
        if data is not None:
            models_4.append((name, data))

    # Đánh giá đối chiếu 3 phiên bản Cross-Encoder trên cùng 3 mặt cắt `data/gop2bo/`
    ce_ckpts = {
        "lan1_v2": Path("artifacts/lan1_viepaws/cross_encoder_v2/best"),
        "gop2bo": Path("artifacts/gop2bo/cross_encoder/best"),
        "gop_3_bo": Path("artifacts/gop_3_bo/cross_encoder/best"),
    }
    ce_compare: dict[str, dict[str, Any]] = {}
    for key, ckpt_dir in ce_ckpts.items():
        if ckpt_dir.is_dir():
            print(f"[SO_SANH_GOP2BO] Đánh giá Cross-Encoder `{key}` tại `{ckpt_dir}`...", flush=True)
            ce_compare[key] = _eval_ce_checkpoint(ckpt_dir, cfg, preprocessor, train_norm_sents, device)

    split_keys = [Path(s).stem for s in cfg.test_splits]
    out_dir = Path("reports/gop2bo/so_sanh_gop2bo")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "so_sanh_gop2bo.json"
    md_path = out_dir / "so_sanh_gop2bo.md"

    payload = {
        "models_4_gop2bo": {name: data for name, data in models_4},
        "cross_encoder_compare": ce_compare,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(models_4, ce_compare, split_keys), encoding="utf-8")
    print(f"Đã xuất báo cáo so sánh:\n- {json_path}\n- {md_path}", flush=True)


if __name__ == "__main__":
    main()
