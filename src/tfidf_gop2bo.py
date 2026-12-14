"""Chạy mô hình TF-IDF + Cosine Similarity trên tập dữ liệu gộp 2 bộ (`data/gop2bo/` — ViePAWS 65% : ViQP 35%).

Tách biệt hoàn toàn với các tệp và thư mục cũ:
- Cấu hình: `configs/gop2bo/tfidf.yaml`
- Lưu mô hình: `artifacts/gop2bo/tfidf/`
- Lưu kết quả & báo cáo: `reports/gop2bo/tfidf/`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import TextPreprocessor
from src.tfidf_gop_3_bo import (
    TfidfGop3BoConfig,
    _norm_raw,
    evaluate_split,
    find_optimal_f1_threshold,
    load_split,
    load_tfidf_config,
    score_pairs_tfidf,
)


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Tạo báo cáo chi tiết bằng Tiếng Việt cho kết quả TF-IDF trên `data/gop2bo/`."""
    meta = payload["meta"]
    dev_res = payload["dev"]
    test_splits = payload["test_splits"]
    thr = meta["best_dev_threshold"]

    lines: list[str] = [
        "# Báo cáo Mô hình TF-IDF + Cosine Similarity trên Tập Gộp 2 Bộ (`data/gop2bo/` — 65:35)",
        "",
        f"> **Cấu hình:** `{meta['config_path']}` · **Script:** `src/tfidf_gop2bo.py`",
        f"> **Thư mục mô hình:** `{meta['artifacts_dir']}` · **Báo cáo:** `{meta['reports_dir']}`",
        f"> **Tiền xử lý:** `pyvi` (`use_word_segmentation={meta['preprocessing']['use_word_segmentation']}`, `lowercase={meta['preprocessing']['lowercase']}`) · **TF-IDF:** `ngram_range={meta['tfidf']['ngram_range']}`, `sublinear_tf={meta['tfidf']['sublinear_tf']}`, `lowercase={meta['tfidf']['lowercase']}`",
        f"> **Từ vựng (`vocab_size`):** `{meta['vocab_size']:,}` n-gram (fit duy nhất trên `{meta['n_train_unique_sentences']:,}` câu thuộc `train.json`)",
        f"> **Thời gian fit:** `{meta['fit_seconds']:.4f}s` · **Ngưỡng tối ưu F1 chọn trên `dev`:** `{thr:.4f}` (Dev F1 = `{meta['best_dev_f1']*100:.2f}%`)",
        "",
        "---",
        "",
        f"## 1. Tổng hợp Kết quả trên `dev` và {len(test_splits)} Mặt cắt `test` (tại ngưỡng `dev = {thr:.4f}`)",
        "",
        "| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP / FP / TN / FN | Tổng lỗi | Tốc độ (`ms/cặp`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    rows_to_show = [("dev", dev_res)] + [(k, test_splits[k]) for k in test_splits]
    for name, res in rows_to_show:
        m = res["metrics"]
        cm = m["confusion_matrix"]
        roc_s = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "—"
        pr_s = f"{m['pr_auc']:.4f}" if m["pr_auc"] is not None else "—"
        lines.append(
            f"| `{name}` | {res['n_samples']:,} | {m['accuracy']*100:.2f}% | "
            f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1']*100:.2f}% | "
            f"{roc_s} | {pr_s} | {cm['tp']} / {cm['fp']} / {cm['tn']} / {cm['fn']} | "
            f"{m['total_errors']} | {res['ms_per_pair']:.4f} |"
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
    for name, res in rows_to_show:
        m_thr = res["metrics"]
        m_05 = res["metrics_at_05"]
        lines.append(
            f"| `{name}` | {m_05['accuracy']*100:.2f}% | {m_05['f1']*100:.2f}% | "
            f"{m_thr['accuracy']*100:.2f}% | {m_thr['f1']*100:.2f}% |"
        )

    if "test" in test_splits:
        t_all = test_splits["test"]
        lines.extend(
            [
                "",
                "---",
                "",
                "## 2. Phân rã theo từng nhóm `type` trên `test` tổng hợp",
                "",
                "| Nhóm (`type`) | Nhãn thật | Tổng | Đúng | Sai | Accuracy | Mean score | Median score |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for t, info in t_all["type_breakdown"].items():
            lines.append(
                f"| `{t}` | `{info['label']}` | {info['total']} | {info['correct']} | "
                f"{info['wrong']} | {info['accuracy']*100:.2f}% | "
                f"{info['mean_score']:.4f} | {info['median_score']:.4f} |"
            )

        lines.extend(
            [
                "",
                "## 3. Phân rã theo `source` và kiểm tra `seen` vs `unseen` trên `test`",
                "",
                "| Phân nhóm | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for src, m in t_all["source_breakdown"].items():
            roc_s = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "—"
            pr_s = f"{m['pr_auc']:.4f}" if m["pr_auc"] is not None else "—"
            lines.append(
                f"| Nguồn: `{src}` | {m['n_samples']} | {m['accuracy']*100:.2f}% | "
                f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1']*100:.2f}% | "
                f"{roc_s} | {pr_s} |"
            )
        for tag, m in t_all["seen_vs_unseen"].items():
            roc_s = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "—"
            pr_s = f"{m['pr_auc']:.4f}" if m["pr_auc"] is not None else "—"
            lines.append(
                f"| Tập `{tag}` | {m['n_samples']} | {m['accuracy']*100:.2f}% | "
                f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1']*100:.2f}% | "
                f"{roc_s} | {pr_s} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_tfidf_gop2bo(cfg: TfidfGop3BoConfig, config_path: str) -> dict[str, Any]:
    """Fit TF-IDF trên `data/gop2bo/train.json`, chọn ngưỡng trên `dev.json` và đánh giá 3 mặt cắt `test`."""
    t_total0 = time.perf_counter()
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)

    print(f"[TF-IDF gop2bo] Đang đọc dữ liệu từ: {cfg.data_dir}", flush=True)
    train_items = load_split(cfg.data_dir / "train.json", preprocessor)
    dev_items = load_split(cfg.data_dir / "dev.json", preprocessor)

    unique_corpus: dict[str, None] = {}
    train_norm_sents: set[str] = set()
    for it in train_items:
        unique_corpus[it.text_a] = None
        unique_corpus[it.text_b] = None
        train_norm_sents.add(_norm_raw(it.raw_a))
        train_norm_sents.add(_norm_raw(it.raw_b))
    corpus = list(unique_corpus.keys())

    vectorizer = TfidfVectorizer(
        ngram_range=cfg.ngram_range,
        sublinear_tf=cfg.sublinear_tf,
        lowercase=cfg.tfidf_lowercase,
        token_pattern=cfg.token_pattern,
    )
    t_fit0 = time.perf_counter()
    vectorizer.fit(corpus)
    fit_seconds = time.perf_counter() - t_fit0
    vocab_size = int(len(vectorizer.vocabulary_))

    score_pairs_tfidf(vectorizer, dev_items[:16])

    dev_scores, _ = score_pairs_tfidf(vectorizer, dev_items)
    dev_labels = np.array([it.label for it in dev_items], dtype=np.int64)
    best_thr, best_dev_f1 = find_optimal_f1_threshold(dev_scores, dev_labels)
    dev_report = evaluate_split(vectorizer, dev_items, best_thr, train_norm_sents)

    test_splits_report: dict[str, Any] = {}
    for split_file in cfg.test_splits:
        sp_path = cfg.data_dir / split_file
        if not sp_path.is_file():
            raise FileNotFoundError(f"Thiếu tệp kiểm thử: {sp_path}")
        sp_items = load_split(sp_path, preprocessor)
        stem = Path(split_file).stem
        test_splits_report[stem] = evaluate_split(
            vectorizer,
            sp_items,
            best_thr,
            train_norm_sents,
            collect_errors=(stem == "test"),
        )

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    vec_path = cfg.artifacts_dir / "tfidf_vectorizer.joblib"
    joblib.dump(vectorizer, vec_path)

    meta = {
        "config_path": config_path,
        "data_dir": str(cfg.data_dir),
        "artifacts_dir": str(cfg.artifacts_dir),
        "reports_dir": str(cfg.reports_dir),
        "seed": cfg.seed,
        "preprocessing": {
            "use_word_segmentation": cfg.preprocessing.use_word_segmentation,
            "tokenizer_backend": cfg.preprocessing.tokenizer_backend,
            "lowercase": cfg.preprocessing.lowercase,
        },
        "tfidf": {
            "ngram_range": list(cfg.ngram_range),
            "sublinear_tf": cfg.sublinear_tf,
            "lowercase": cfg.tfidf_lowercase,
            "token_pattern": cfg.token_pattern,
        },
        "n_train_pairs": len(train_items),
        "n_train_unique_sentences": len(corpus),
        "n_dev_pairs": len(dev_items),
        "vocab_size": vocab_size,
        "fit_seconds": round(fit_seconds, 4),
        "best_dev_threshold": round(best_thr, 6),
        "best_dev_f1": round(best_dev_f1, 6),
        "total_runtime_seconds": round(time.perf_counter() - t_total0, 4),
    }
    (cfg.artifacts_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    payload = {
        "meta": meta,
        "dev": dev_report,
        "test_splits": test_splits_report,
    }

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = cfg.reports_dir / "tfidf_gop2bo_eval_results.json"
    md_path = cfg.reports_dir / "tfidf_gop2bo_report.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")

    print(
        f"[TF-IDF gop2bo] Hoàn tất! vocab={vocab_size:,} | dev_thr={best_thr:.4f} | "
        f"test Acc={test_splits_report['test']['metrics']['accuracy']*100:.2f}%, "
        f"F1={test_splits_report['test']['metrics']['f1']*100:.2f}%, "
        f"ROC-AUC={test_splits_report['test']['metrics']['roc_auc']:.4f}",
        flush=True,
    )
    print(f"- Artifact: {vec_path}\n- JSON: {json_path}\n- Báo cáo: {md_path}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy mô hình TF-IDF + Cosine trên tập dữ liệu gộp 2 bộ (data/gop2bo/)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gop2bo/tfidf.yaml",
        help="Đường dẫn tệp YAML cấu hình TF-IDF cho tập gop2bo.",
    )
    args = parser.parse_args()
    cfg = load_tfidf_config(args.config)
    run_tfidf_gop2bo(cfg, args.config)


if __name__ == "__main__":
    main()
