"""Chạy mô hình TF-IDF + Cosine Similarity trên tập dữ liệu mới (`data/gop_3_bo/`).

Tách biệt hoàn toàn với các tệp và thư mục cũ:
- Cấu hình: `configs/tfidf_gop_3_bo_config.yaml`
- Lưu mô hình: `artifacts/tfidf_gop_3_bo/`
- Lưu kết quả & báo cáo: `reports/tfidf_gop_3_bo/`
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import PreprocessingConfig
from src.preprocessing import TextPreprocessor

_MULTISPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PairItem:
    """Một mẫu cặp câu sau khi tiền xử lý từ tập dữ liệu gộp mới."""

    sample_id: str
    raw_a: str
    raw_b: str
    text_a: str
    text_b: str
    label: int
    item_type: str
    source: str


@dataclass(frozen=True)
class TfidfGop3BoConfig:
    """Cấu hình chạy mô hình TF-IDF trên `data/gop_3_bo/`."""

    seed: int
    preprocessing: PreprocessingConfig
    ngram_range: tuple[int, int]
    sublinear_tf: bool
    tfidf_lowercase: bool
    token_pattern: str
    data_dir: Path
    test_splits: tuple[str, ...]
    artifacts_dir: Path
    reports_dir: Path


def load_tfidf_config(path: str | Path) -> TfidfGop3BoConfig:
    """Đọc cấu hình YAML cho thực nghiệm TF-IDF trên tập dữ liệu mới."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    tfidf_raw = raw["tfidf"]
    data_raw = raw["data"]
    out_raw = raw["output"]
    ngram = tuple(int(v) for v in tfidf_raw["ngram_range"])
    if len(ngram) != 2:
        raise ValueError(f"ngram_range phải có đúng 2 phần tử, nhận được: {ngram}")
    return TfidfGop3BoConfig(
        seed=int(raw["seed"]),
        preprocessing=PreprocessingConfig(**raw["preprocessing"]),
        ngram_range=(ngram[0], ngram[1]),
        sublinear_tf=bool(tfidf_raw["sublinear_tf"]),
        tfidf_lowercase=bool(tfidf_raw["lowercase"]),
        token_pattern=str(tfidf_raw["token_pattern"]),
        data_dir=Path(data_raw["data_dir"]),
        test_splits=tuple(str(s) for s in data_raw["test_splits"]),
        artifacts_dir=Path(out_raw["artifacts_dir"]),
        reports_dir=Path(out_raw["reports_dir"]),
    )


def _norm_raw(text: str) -> str:
    """Chuẩn hóa nhẹ câu gốc để kiểm tra seen/unseen không phân biệt khoảng trắng thừa."""
    return _MULTISPACE_RE.sub(" ", text.strip().lower())


def load_split(path: Path, preprocessor: TextPreprocessor) -> list[PairItem]:
    """Đọc và tiền xử lý một tệp JSON của tập `data/gop_3_bo/`."""
    raw_items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    out: list[PairItem] = []
    for idx, row in enumerate(raw_items):
        raw_a = str(row["sentence1"])
        raw_b = str(row["sentence2"])
        out.append(
            PairItem(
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


def find_optimal_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Quét tìm ngưỡng tối ưu F1 trên tập dev (ưu tiên Accuracy nếu F1 bằng nhau)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    grid = np.linspace(float(np.min(s)), float(np.max(s)), 401)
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


def score_pairs_tfidf(
    vectorizer: TfidfVectorizer, items: list[PairItem]
) -> tuple[np.ndarray, float]:
    """Tính cosine similarity từ vector TF-IDF đã chuẩn hóa L2 cho danh sách cặp câu."""
    sent_a = [it.text_a for it in items]
    sent_b = [it.text_b for it in items]
    t0 = time.perf_counter()
    mat_a = vectorizer.transform(sent_a)
    mat_b = vectorizer.transform(sent_b)
    cos = np.asarray(mat_a.multiply(mat_b).sum(axis=1), dtype=np.float64).ravel()
    elapsed = time.perf_counter() - t0
    return cos, elapsed


def _compute_group_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Tính các chỉ số phân loại nhị phân cho một lát cắt dữ liệu."""
    preds = (scores >= threshold).astype(np.int64)
    has_two_classes = np.unique(y_true).size > 1
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel()]
    pos_scores = scores[y_true == 1]
    neg_scores = scores[y_true == 0]
    return {
        "n_samples": int(len(y_true)),
        "pos_count": int(np.sum(y_true == 1)),
        "neg_count": int(np.sum(y_true == 0)),
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 6) if has_two_classes else None,
        "pr_auc": round(float(average_precision_score(y_true, scores)), 6) if has_two_classes else None,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "total_errors": int(fp + fn),
        "score_summary": {
            "min": round(float(np.min(scores)), 6),
            "max": round(float(np.max(scores)), 6),
            "mean_pos": round(float(np.mean(pos_scores)), 6) if pos_scores.size else None,
            "mean_neg": round(float(np.mean(neg_scores)), 6) if neg_scores.size else None,
            "std_pos": round(float(np.std(pos_scores)), 6) if pos_scores.size else None,
            "std_neg": round(float(np.std(neg_scores)), 6) if neg_scores.size else None,
        },
    }


def evaluate_split(
    vectorizer: TfidfVectorizer,
    items: list[PairItem],
    threshold: float,
    train_norm_sents: set[str],
    *,
    collect_errors: bool = False,
) -> dict[str, Any]:
    """Đánh giá đầy đủ một tập dữ liệu (tổng thể, theo type, theo source, seen/unseen)."""
    scores, elapsed = score_pairs_tfidf(vectorizer, items)
    y_true = np.array([it.label for it in items], dtype=np.int64)
    preds = (scores >= threshold).astype(np.int64)

    metrics = _compute_group_metrics(y_true, scores, threshold)
    metrics_at_05 = _compute_group_metrics(y_true, scores, 0.5)

    # Phân rã theo nhóm type
    by_type_rows: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    by_source_idx: dict[str, list[int]] = defaultdict(list)
    seen_idx: list[int] = []
    unseen_idx: list[int] = []

    for i, (it, pred, sc) in enumerate(zip(items, preds.tolist(), scores.tolist(), strict=True)):
        by_type_rows[it.item_type].append((it.label, int(pred), float(sc)))
        by_source_idx[it.source].append(i)
        is_seen = _norm_raw(it.raw_a) in train_norm_sents or _norm_raw(it.raw_b) in train_norm_sents
        if is_seen:
            seen_idx.append(i)
        else:
            unseen_idx.append(i)

    type_breakdown: dict[str, dict[str, Any]] = {}
    for t in sorted(by_type_rows.keys()):
        rows = by_type_rows[t]
        lbls = [r[0] for r in rows]
        scs = [r[2] for r in rows]
        correct = sum(1 for lbl, pr, _ in rows if lbl == pr)
        total = len(rows)
        type_breakdown[t] = {
            "label": int(lbls[0]) if len(set(lbls)) == 1 else "mixed",
            "total": total,
            "correct": correct,
            "wrong": total - correct,
            "accuracy": round(correct / total, 6),
            "mean_score": round(float(np.mean(scs)), 6),
            "median_score": round(float(np.median(scs)), 6),
        }

    source_breakdown: dict[str, dict[str, Any]] = {}
    for src in sorted(by_source_idx.keys()):
        idx_arr = np.array(by_source_idx[src], dtype=np.int64)
        source_breakdown[src] = _compute_group_metrics(
            y_true[idx_arr], scores[idx_arr], threshold
        )

    seen_unseen: dict[str, Any] = {}
    for name, idx_list in [("seen", seen_idx), ("unseen", unseen_idx)]:
        if idx_list:
            idx_arr = np.array(idx_list, dtype=np.int64)
            seen_unseen[name] = _compute_group_metrics(
                y_true[idx_arr], scores[idx_arr], threshold
            )

    result: dict[str, Any] = {
        "n_samples": len(items),
        "infer_seconds": round(elapsed, 6),
        "ms_per_pair": round(elapsed * 1000.0 / len(items), 4) if items else 0.0,
        "metrics": metrics,
        "metrics_at_05": metrics_at_05,
        "type_breakdown": type_breakdown,
        "source_breakdown": source_breakdown,
        "seen_vs_unseen": seen_unseen,
    }

    if collect_errors:
        errors = []
        for it, pred, sc in zip(items, preds.tolist(), scores.tolist(), strict=True):
            if pred != it.label:
                errors.append(
                    {
                        "id": it.sample_id,
                        "source": it.source,
                        "type": it.item_type,
                        "label": it.label,
                        "pred": int(pred),
                        "score": round(float(sc), 6),
                        "abs_margin": round(abs(float(sc) - threshold), 6),
                        "sentence1": it.raw_a,
                        "sentence2": it.raw_b,
                    }
                )
        # Sắp xếp lỗi có độ tự tin sai cao nhất lên đầu để phân tích điểm yếu
        errors.sort(key=lambda r: r["abs_margin"], reverse=True)
        result["sample_high_conf_errors"] = errors[:20]

    return result


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Tạo báo cáo chi tiết bằng Tiếng Việt cho kết quả TF-IDF trên `data/gop_3_bo/`."""
    meta = payload["meta"]
    dev_res = payload["dev"]
    test_splits = payload["test_splits"]
    thr = meta["best_dev_threshold"]

    lines: list[str] = [
        "# Báo cáo Mô hình TF-IDF + Cosine Similarity trên Tập Dữ liệu Mới (`data/gop_3_bo/`)",
        "",
        f"> **Cấu hình:** `{meta['config_path']}` · **Script:** `src/tfidf_gop_3_bo.py`",
        f"> **Thư mục mô hình mới:** `{meta['artifacts_dir']}` · **Báo cáo mới:** `{meta['reports_dir']}`",
        f"> **Tiền xử lý:** `pyvi` (`use_word_segmentation={meta['preprocessing']['use_word_segmentation']}`, `lowercase={meta['preprocessing']['lowercase']}`) · **TF-IDF:** `ngram_range={meta['tfidf']['ngram_range']}`, `sublinear_tf={meta['tfidf']['sublinear_tf']}`, `lowercase={meta['tfidf']['lowercase']}`",
        f"> **Từ vựng (`vocab_size`):** `{meta['vocab_size']:,}` n-gram (fit duy nhất trên `{meta['n_train_unique_sentences']:,}` câu thuộc `train.json`)",
        f"> **Thời gian fit:** `{meta['fit_seconds']:.4f}s` · **Ngưỡng tối ưu F1 chọn trên `dev`:** `{thr:.4f}` (Dev F1 = `{meta['best_dev_f1']*100:.2f}%`)",
        "",
        "---",
        "",
        "## 1. Tổng hợp Kết quả trên `dev` và 5 Mặt cắt `test` (tại ngưỡng `dev = "
        + f"{thr:.4f}`)",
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

        sample_errors = t_all.get("sample_high_conf_errors") or []
        if sample_errors:
            lines.extend(
                [
                    "",
                    "## 4. Một số lỗi tự tin cao trên `test` (minh họa giới hạn của Bag-of-Words)",
                    "",
                    "| Nguồn | Nhóm `type` | Nhãn thật | Dự đoán | Điểm TF-IDF | Câu 1 | Câu 2 |",
                    "| :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
                ]
            )
            for ex in sample_errors[:8]:
                s1 = ex["sentence1"].replace("|", "\\|")
                s2 = ex["sentence2"].replace("|", "\\|")
                lines.append(
                    f"| `{ex['source']}` | `{ex['type']}` | `{ex['label']}` | `{ex['pred']}` | "
                    f"`{ex['score']:.4f}` | {s1} | {s2} |"
                )

    lines.append("")
    return "\n".join(lines)


def run_tfidf_gop_3_bo(cfg: TfidfGop3BoConfig, config_path: str) -> dict[str, Any]:
    """Fit TF-IDF trên `train.json`, chọn ngưỡng trên `dev.json` và đánh giá trên 5 mặt cắt `test`."""
    t_total0 = time.perf_counter()
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)

    print(f"[TF-IDF gop_3_bo] Đang đọc dữ liệu từ: {cfg.data_dir}", flush=True)
    train_items = load_split(cfg.data_dir / "train.json", preprocessor)
    dev_items = load_split(cfg.data_dir / "dev.json", preprocessor)

    # Chỉ fit trên các câu duy nhất trong tập train để tránh rò rỉ dev/test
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

    # Warm-up nhỏ trước khi đo thời gian suy luận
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

    # Lưu artifacts vào thư mục mới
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

    # Lưu kết quả & báo cáo vào thư mục mới
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = cfg.reports_dir / "tfidf_gop_3_bo_eval_results.json"
    md_path = cfg.reports_dir / "tfidf_gop_3_bo_report.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")

    print(
        f"[TF-IDF gop_3_bo] Hoàn tất! vocab={vocab_size:,} | dev_thr={best_thr:.4f} | "
        f"test Acc={test_splits_report['test']['metrics']['accuracy']*100:.2f}%, "
        f"F1={test_splits_report['test']['metrics']['f1']*100:.2f}%, "
        f"ROC-AUC={test_splits_report['test']['metrics']['roc_auc']:.4f}",
        flush=True,
    )
    print(f"- Artifact: {vec_path}\n- JSON: {json_path}\n- Báo cáo: {md_path}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy mô hình TF-IDF + Cosine trên tập dữ liệu mới (data/gop_3_bo/)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/tfidf_gop_3_bo_config.yaml",
        help="Đường dẫn tệp YAML cấu hình TF-IDF cho tập mới.",
    )
    args = parser.parse_args()
    cfg = load_tfidf_config(args.config)
    run_tfidf_gop_3_bo(cfg, args.config)


if __name__ == "__main__":
    main()
