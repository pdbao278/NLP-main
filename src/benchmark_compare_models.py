from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from src.config import load_bi_encoder_config, load_tfidf_config
from src.cross_encoder import PhoBERTCrossEncoder
from src.preprocessing import TextPreprocessor
from src.train_cross_encoder_v2 import load_v2_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BI_ENCODER_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"
TYPE_ORDER = [
    "p",
    "np__role_permutation",
    "np__action_permutation",
    "np__context_permutation",
]
TYPE_LABELS_VI = {
    "p": "Trùng nghĩa (p)",
    "np__role_permutation": "Hoán vị vai trò",
    "np__action_permutation": "Hoán vị hành động",
    "np__context_permutation": "Hoán vị ngữ cảnh",
}


@dataclass(frozen=True)
class PairItem:
    """Một mẫu cặp câu từ tập ViePAWS (data/lan1)."""

    sample_id: str
    raw_a: str
    raw_b: str
    text_a: str
    text_b: str
    label: int
    item_type: str


class PairDataset(Dataset[PairItem]):
    """Dataset PyTorch cho huấn luyện Bi-Encoder."""

    def __init__(self, items: list[PairItem]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> PairItem:
        return self.items[idx]


def set_seed(seed: int) -> None:
    """Cố định seed tái lập cho Python, NumPy và PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(path: Path, preprocessor: TextPreprocessor) -> list[PairItem]:
    """Đọc và tiền xử lý một tập dữ liệu ViePAWS JSON."""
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
            )
        )
    return out


def find_optimal_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Tìm ngưỡng tối ưu F1 trên tập dev (quét toàn bộ ứng viên hợp lệ)."""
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


def compute_metrics(
    items: list[PairItem],
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Tính đầy đủ bộ chỉ số tổng thể và phân rã theo nhóm type."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.array([it.label for it in items], dtype=np.int64)
    preds = (s >= threshold).astype(np.int64)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y, preds, labels=[0, 1]).ravel()]

    by_type: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for it, pred, sc in zip(items, preds, s, strict=True):
        grouped[it.item_type].append((it.label, int(pred), float(sc)))

    for t in TYPE_ORDER + sorted(k for k in grouped if k not in TYPE_ORDER):
        rows = grouped.get(t, [])
        if not rows:
            continue
        correct = sum(1 for lbl, pr, _ in rows if lbl == pr)
        total = len(rows)
        by_type[t] = {
            "correct": correct,
            "total": total,
            "accuracy": round(correct / total, 6),
            "mean_score": round(float(np.mean([sc for _, _, sc in rows])), 6),
        }

    return {
        "n_samples": len(items),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "total_errors": int(fp + fn),
        "score_summary": {
            "min": float(np.min(s)),
            "max": float(np.max(s)),
            "mean_pos": float(np.mean(s[y == 1])),
            "mean_neg": float(np.mean(s[y == 0])),
            "std_pos": float(np.std(s[y == 1])),
            "std_neg": float(np.std(s[y == 0])),
        },
        "type_breakdown": by_type,
    }


def sync_device(device: str) -> None:
    """Đồng bộ GPU trước/sau khi đo thời gian suy luận."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def evaluate_tfidf(
    train_items: list[PairItem],
    dev_items: list[PairItem],
    test_items: list[PairItem],
    *,
    ngram_range: tuple[int, int] = (1, 2),
    sublinear_tf: bool = True,
    lowercase: bool = True,
    token_pattern: str = r"(?u)\b\w+\b",
) -> dict[str, Any]:
    """Fit TF-IDF trên train.json, chọn ngưỡng trên dev.json và đánh giá trên test.json."""
    print("\n=== [1/4] Đánh giá TF-IDF + Cosine Similarity ===", flush=True)
    # Chỉ fit từ vựng và trọng số IDF trên các câu thuộc tập train (tránh rò rỉ dữ liệu)
    seen_corpus: dict[str, None] = {}
    for it in train_items:
        seen_corpus[it.text_a] = None
        seen_corpus[it.text_b] = None
    corpus = list(seen_corpus.keys())

    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
        lowercase=lowercase,
        token_pattern=token_pattern,
    )
    t_fit0 = time.perf_counter()
    vectorizer.fit(corpus)
    fit_seconds = time.perf_counter() - t_fit0

    def _score_pairs(items: list[PairItem]) -> tuple[np.ndarray, float]:
        sent_a = [it.text_a for it in items]
        sent_b = [it.text_b for it in items]
        t0 = time.perf_counter()
        mat_a = vectorizer.transform(sent_a)
        mat_b = vectorizer.transform(sent_b)
        cos = np.asarray(mat_a.multiply(mat_b).sum(axis=1), dtype=np.float64).ravel()
        elapsed = time.perf_counter() - t0
        return cos, elapsed

    # Warm-up nhỏ
    _score_pairs(dev_items[:16])

    dev_scores, dev_elapsed = _score_pairs(dev_items)
    dev_labels = np.array([it.label for it in dev_items], dtype=np.int64)
    best_thr, best_dev_f1 = find_optimal_f1_threshold(dev_scores, dev_labels)

    test_scores, test_elapsed = _score_pairs(test_items)
    dev_metrics = compute_metrics(dev_items, dev_scores, best_thr)
    test_metrics = compute_metrics(test_items, test_scores, best_thr)
    test_metrics_05 = compute_metrics(test_items, test_scores, 0.5)

    print(
        f"TF-IDF xong | vocab={len(vectorizer.vocabulary_):,} | fit={fit_seconds:.3f}s | "
        f"dev_thr={best_thr:.4f} (dev F1={best_dev_f1:.4f}) | "
        f"test Acc={test_metrics['accuracy']:.4f}, F1={test_metrics['f1']:.4f}, "
        f"ROC-AUC={test_metrics['roc_auc']:.4f}, PR-AUC={test_metrics['pr_auc']:.4f} | "
        f"infer={test_elapsed * 1000:.2f}ms ({test_elapsed * 1000 / len(test_items):.4f} ms/cặp)",
        flush=True,
    )
    return {
        "key": "tfidf_cosine",
        "display_name": "TF-IDF + Cosine",
        "architecture": "lexical-tfidf",
        "fine_tuned": False,
        "device": "cpu",
        "vocab_size": int(len(vectorizer.vocabulary_)),
        "fit_seconds": round(fit_seconds, 4),
        "dev_infer_seconds": round(dev_elapsed, 4),
        "test_infer_seconds": round(test_elapsed, 4),
        "ms_per_pair": round(test_elapsed * 1000.0 / len(test_items), 4),
        "dev": dev_metrics,
        "test": test_metrics,
        "test_at_05": test_metrics_05,
        "test_scores": test_scores.tolist(),
    }


def score_bi_encoder(
    model: SentenceTransformer,
    items: list[PairItem],
    *,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, float]:
    """Tính cosine similarity bằng Bi-Encoder và đo thời gian suy luận thuần trên thiết bị."""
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


def evaluate_bi_encoder_zeroshot(
    dev_items: list[PairItem],
    test_items: list[PairItem],
    *,
    model_name: str = BI_ENCODER_MODEL,
    max_seq_length: int = 256,
    device: str,
    eval_batch_size: int,
) -> dict[str, Any]:
    """Đánh giá Bi-Encoder Zero-shot (chỉnh ngưỡng tối ưu F1 trên dev.json)."""
    print(
        f"\n=== [2/4] Đánh giá Bi-Encoder Zero-shot ({model_name}) trên {device} ===",
        flush=True,
    )
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    model.eval()

    # Warm-up GPU
    score_bi_encoder(model, dev_items[:16], batch_size=eval_batch_size, device=device)

    dev_scores, dev_elapsed = score_bi_encoder(
        model, dev_items, batch_size=eval_batch_size, device=device
    )
    dev_labels = np.array([it.label for it in dev_items], dtype=np.int64)
    best_thr, best_dev_f1 = find_optimal_f1_threshold(dev_scores, dev_labels)

    test_scores, test_elapsed = score_bi_encoder(
        model, test_items, batch_size=eval_batch_size, device=device
    )
    dev_metrics = compute_metrics(dev_items, dev_scores, best_thr)
    test_metrics = compute_metrics(test_items, test_scores, best_thr)
    test_metrics_05 = compute_metrics(test_items, test_scores, 0.5)

    print(
        f"Bi-Encoder Zero-shot xong | dev_thr={best_thr:.4f} (dev F1={best_dev_f1:.4f}) | "
        f"test Acc={test_metrics['accuracy']:.4f}, F1={test_metrics['f1']:.4f}, "
        f"ROC-AUC={test_metrics['roc_auc']:.4f}, PR-AUC={test_metrics['pr_auc']:.4f} | "
        f"test@0.5 Acc={test_metrics_05['accuracy']:.4f} | "
        f"infer={test_elapsed:.3f}s ({test_elapsed * 1000 / len(test_items):.3f} ms/cặp)",
        flush=True,
    )

    del model
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "key": "bi_encoder_zeroshot",
        "display_name": "Bi-Encoder (Zero-shot)",
        "model_name": model_name,
        "architecture": "bi-encoder",
        "fine_tuned": False,
        "device": device,
        "dev_infer_seconds": round(dev_elapsed, 4),
        "test_infer_seconds": round(test_elapsed, 4),
        "ms_per_pair": round(test_elapsed * 1000.0 / len(test_items), 4),
        "dev": dev_metrics,
        "test": test_metrics,
        "test_at_05": test_metrics_05,
        "test_scores": test_scores.tolist(),
    }


def _collate_pairs(batch: list[PairItem]) -> tuple[list[str], list[str], torch.Tensor]:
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


def train_and_evaluate_bi_encoder(
    train_items: list[PairItem],
    dev_items: list[PairItem],
    test_items: list[PairItem],
    *,
    output_dir: Path,
    device: str,
    model_name: str = BI_ENCODER_MODEL,
    max_seq_length: int = 256,
    seed: int = 42,
    epochs: int = 4,
    batch_size: int = 8,
    grad_accum_steps: int = 4,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    margin: float = 0.5,
    eval_batch_size: int = 32,
    skip_train_if_exists: bool = False,
) -> dict[str, Any]:
    """Fine-tune Bi-Encoder với Cosine Contrastive Loss trên train và chấm test."""
    best_dir = output_dir / "best"
    history: list[dict[str, Any]] = []
    train_elapsed = 0.0
    best_tag = "loaded_existing"
    best_dev_auc = -1.0

    if skip_train_if_exists and best_dir.is_dir():
        print(f"\n=== [3/4] Nạp Bi-Encoder Fine-tuned có sẵn từ {best_dir} ===", flush=True)
        summary_path = output_dir / "train_summary.json"
        if summary_path.is_file():
            saved = json.loads(summary_path.read_text(encoding="utf-8"))
            history = saved.get("history", [])
            train_elapsed = float(saved.get("train_elapsed_seconds", 0.0))
            best_tag = str(saved.get("best_checkpoint_tag", best_tag))
            best_dev_auc = float(saved.get("best_dev_roc_auc", -1.0))
    else:
        print(
            f"\n=== [3/4] Fine-tune Bi-Encoder ({model_name}) trên data/lan1/train.json ===",
            flush=True,
        )
        set_seed(seed)
        output_dir.mkdir(parents=True, exist_ok=True)
        best_dir.mkdir(parents=True, exist_ok=True)

        model = SentenceTransformer(model_name, device=device)
        model.max_seq_length = max_seq_length
        first_module = model[0]
        if hasattr(first_module, "auto_model") and hasattr(
            first_module.auto_model, "gradient_checkpointing_enable"
        ):
            first_module.auto_model.gradient_checkpointing_enable()

        use_fp16 = device.startswith("cuda") and torch.cuda.is_available()
        generator = torch.Generator()
        generator.manual_seed(seed + 1)
        loader = DataLoader(
            PairDataset(train_items),
            batch_size=batch_size,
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
                "weight_decay": weight_decay,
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
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=lr)
        steps_per_epoch = len(loader)
        optim_steps_per_epoch = (steps_per_epoch + grad_accum_steps - 1) // grad_accum_steps
        total_optim_steps = optim_steps_per_epoch * epochs
        warmup_steps = int(total_optim_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_optim_steps,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

        eval_steps = sorted({max(1, steps_per_epoch // 2), steps_per_epoch})
        dev_labels = np.array([it.label for it in dev_items], dtype=np.int64)

        eff_batch = batch_size * grad_accum_steps
        print(
            f"Cấu hình train Bi-Encoder: {len(train_items)} mẫu | {epochs} epoch | "
            f"batch={batch_size} x accum={grad_accum_steps} (eff={eff_batch}) | "
            f"lr={lr} | margin={margin} | fp16={use_fp16} | steps/epoch={steps_per_epoch}",
            flush=True,
        )

        t_train0 = time.perf_counter()
        for epoch in range(1, epochs + 1):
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
                    neg_loss = (1.0 - labels) * F.relu(margin - distances).pow(2)
                    loss = 0.5 * torch.mean(pos_loss + neg_loss)
                    scaled_loss = loss / grad_accum_steps

                scaler.scale(scaled_loss).backward()
                running_loss += float(loss.detach().item())
                n_batches_since_eval += 1

                if step % grad_accum_steps == 0 or step == steps_per_epoch:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                if step in eval_steps:
                    model.eval()
                    avg_loss = running_loss / max(1, n_batches_since_eval)
                    running_loss = 0.0
                    n_batches_since_eval = 0

                    dev_scores, _ = score_bi_encoder(
                        model, dev_items, batch_size=eval_batch_size, device=device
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
                        model.save(str(best_dir))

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
                    model.train()

            print(
                f"  Hoàn tất Epoch {epoch}/{epochs} trong {time.perf_counter() - t_ep0:.1f}s",
                flush=True,
            )

        train_elapsed = time.perf_counter() - t_train0
        train_summary = {
            "base_model": model_name,
            "data_dir": "data/lan1",
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "loss": "cosine_contrastive_loss",
            "margin": margin,
            "selection_metric": "roc_auc",
            "best_checkpoint_tag": best_tag,
            "best_dev_roc_auc": round(best_dev_auc, 6),
            "train_elapsed_seconds": round(train_elapsed, 2),
            "history": history,
        }
        (output_dir / "train_summary.json").write_text(
            json.dumps(train_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        del model, optimizer, scheduler, scaler
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Nạp checkpoint tốt nhất để hiệu chỉnh ngưỡng trên dev & đánh giá chính thức trên test
    best_model = SentenceTransformer(str(best_dir), device=device)
    best_model.max_seq_length = max_seq_length
    best_model.eval()

    # Warm-up
    score_bi_encoder(best_model, dev_items[:16], batch_size=eval_batch_size, device=device)

    dev_scores, dev_elapsed = score_bi_encoder(
        best_model, dev_items, batch_size=eval_batch_size, device=device
    )
    dev_labels = np.array([it.label for it in dev_items], dtype=np.int64)
    best_thr, best_dev_f1 = find_optimal_f1_threshold(dev_scores, dev_labels)

    test_scores, test_elapsed = score_bi_encoder(
        best_model, test_items, batch_size=eval_batch_size, device=device
    )
    dev_metrics = compute_metrics(dev_items, dev_scores, best_thr)
    test_metrics = compute_metrics(test_items, test_scores, best_thr)
    test_metrics_05 = compute_metrics(test_items, test_scores, 0.5)

    print(
        f"Bi-Encoder Fine-tuned xong ({best_tag}) | train={train_elapsed:.1f}s | "
        f"dev_thr={best_thr:.4f} (dev F1={best_dev_f1:.4f}) | "
        f"test Acc={test_metrics['accuracy']:.4f}, F1={test_metrics['f1']:.4f}, "
        f"ROC-AUC={test_metrics['roc_auc']:.4f}, PR-AUC={test_metrics['pr_auc']:.4f} | "
        f"infer={test_elapsed:.3f}s ({test_elapsed * 1000 / len(test_items):.3f} ms/cặp)",
        flush=True,
    )

    del best_model
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "key": "bi_encoder_finetuned",
        "display_name": "Bi-Encoder (Fine-tuned)",
        "model_name": model_name,
        "checkpoint_dir": str(best_dir),
        "architecture": "bi-encoder",
        "fine_tuned": True,
        "device": device,
        "best_checkpoint_tag": best_tag,
        "train_elapsed_seconds": round(train_elapsed, 2),
        "train_history": history,
        "dev_infer_seconds": round(dev_elapsed, 4),
        "test_infer_seconds": round(test_elapsed, 4),
        "ms_per_pair": round(test_elapsed * 1000.0 / len(test_items), 4),
        "dev": dev_metrics,
        "test": test_metrics,
        "test_at_05": test_metrics_05,
        "test_scores": test_scores.tolist(),
    }


def evaluate_cross_encoder(
    cfg_path: str | Path,
    preprocessor: TextPreprocessor,
    dev_items: list[PairItem],
    test_items: list[PairItem],
    *,
    device: str,
) -> dict[str, Any]:
    """Đánh giá Cross-Encoder Fine-tuned (lan1_v2) trên cùng dev/test và đo latency."""
    cfg = load_v2_config(cfg_path)
    print(
        f"\n=== [4/4] Đánh giá Cross-Encoder Fine-tuned ({cfg.best_model_dir}) trên {device} ===",
        flush=True,
    )
    use_fp16 = bool(cfg.fp16 and device.startswith("cuda") and torch.cuda.is_available())
    ce = PhoBERTCrossEncoder.load(
        cfg.best_model_dir,
        preprocessor,
        expected_max_length=cfg.max_length,
        expected_truncation=cfg.truncation,
        expected_symmetry_mode=cfg.symmetry_mode,
        device=device,
        fp16=use_fp16,
    )

    dev_pairs = [(it.text_a, it.text_b) for it in dev_items]
    test_pairs = [(it.text_a, it.text_b) for it in test_items]

    # Warm-up
    ce.predict(dev_pairs[:16], batch_size=cfg.eval_batch_size, preprocess=False)

    sync_device(device)
    t0 = time.perf_counter()
    dev_scores = ce.predict(dev_pairs, batch_size=cfg.eval_batch_size, preprocess=False)
    sync_device(device)
    dev_elapsed = time.perf_counter() - t0

    sync_device(device)
    t1 = time.perf_counter()
    test_scores = ce.predict(test_pairs, batch_size=cfg.eval_batch_size, preprocess=False)
    sync_device(device)
    test_elapsed = time.perf_counter() - t1

    thr = float(ce.threshold)
    dev_metrics = compute_metrics(dev_items, dev_scores, thr)
    test_metrics = compute_metrics(test_items, test_scores, thr)
    test_metrics_05 = compute_metrics(test_items, test_scores, 0.5)

    # Đọc thời gian train từ train_summary.json nếu có
    train_elapsed = None
    summary_path = Path(cfg.output_dir) / "train_summary.json"
    if summary_path.is_file():
        train_elapsed = json.loads(summary_path.read_text(encoding="utf-8")).get(
            "train_elapsed_seconds"
        )

    print(
        f"Cross-Encoder xong | thr={thr:.4f} (T={ce.temperature:.4f}) | "
        f"test Acc={test_metrics['accuracy']:.4f}, F1={test_metrics['f1']:.4f}, "
        f"ROC-AUC={test_metrics['roc_auc']:.4f}, PR-AUC={test_metrics['pr_auc']:.4f} | "
        f"infer={test_elapsed:.3f}s ({test_elapsed * 1000 / len(test_items):.3f} ms/cặp)",
        flush=True,
    )

    del ce
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "key": "cross_encoder_lan1_v2",
        "display_name": "Cross-Encoder (Fine-tuned)",
        "model_name": cfg.backbone_name,
        "checkpoint_dir": cfg.best_model_dir,
        "architecture": "cross-encoder",
        "fine_tuned": True,
        "symmetry_mode": cfg.symmetry_mode,
        "device": device,
        "train_elapsed_seconds": train_elapsed,
        "dev_infer_seconds": round(dev_elapsed, 4),
        "test_infer_seconds": round(test_elapsed, 4),
        "ms_per_pair": round(test_elapsed * 1000.0 / len(test_items), 4),
        "dev": dev_metrics,
        "test": test_metrics,
        "test_at_05": test_metrics_05,
        "test_scores": np.asarray(test_scores, dtype=np.float64).tolist(),
    }


def analyze_agreement(
    test_items: list[PairItem],
    models: list[dict[str, Any]],
) -> dict[str, Any]:
    """Phân tích giao thoa dự đoán đúng/sai giữa 3 họ kiến trúc trên tập test."""
    by_key = {m["key"]: m for m in models}
    y = np.array([it.label for it in test_items], dtype=np.int64)

    def _correct_mask(key: str) -> np.ndarray:
        m = by_key[key]
        sc = np.asarray(m["test_scores"], dtype=np.float64)
        thr = float(m["test"]["threshold"])
        return (sc >= thr).astype(np.int64) == y

    ok_tfidf = _correct_mask("tfidf_cosine")
    ok_bi_zs = _correct_mask("bi_encoder_zeroshot")
    ok_bi_ft = _correct_mask("bi_encoder_finetuned")
    ok_ce = _correct_mask("cross_encoder_lan1_v2")

    # Trích 5 ví dụ tiêu biểu Cross-Encoder đúng nhưng cả TF-IDF và Bi-Encoder Fine-tuned đều sai
    ce_only_examples: list[dict[str, Any]] = []
    for i, it in enumerate(test_items):
        if ok_ce[i] and (not ok_tfidf[i]) and (not ok_bi_ft[i]):
            ce_only_examples.append(
                {
                    "id": it.sample_id,
                    "type": it.item_type,
                    "label": it.label,
                    "sentence1": it.raw_a,
                    "sentence2": it.raw_b,
                    "tfidf_score": round(float(by_key["tfidf_cosine"]["test_scores"][i]), 4),
                    "bi_zs_score": round(float(by_key["bi_encoder_zeroshot"]["test_scores"][i]), 4),
                    "bi_ft_score": round(
                        float(by_key["bi_encoder_finetuned"]["test_scores"][i]), 4
                    ),
                    "ce_score": round(float(by_key["cross_encoder_lan1_v2"]["test_scores"][i]), 4),
                }
            )

    return {
        "n_test": len(test_items),
        "all_four_correct": int(np.sum(ok_tfidf & ok_bi_zs & ok_bi_ft & ok_ce)),
        "all_four_wrong": int(np.sum((~ok_tfidf) & (~ok_bi_zs) & (~ok_bi_ft) & (~ok_ce))),
        "ce_correct_both_tfidf_and_bi_ft_wrong": int(np.sum(ok_ce & (~ok_tfidf) & (~ok_bi_ft))),
        "bi_ft_correct_ce_wrong": int(np.sum(ok_bi_ft & (~ok_ce))),
        "tfidf_correct_ce_wrong": int(np.sum(ok_tfidf & (~ok_ce))),
        "sample_ce_advantage_cases": ce_only_examples[:8],
    }


def generate_charts(
    test_items: list[PairItem],
    models: list[dict[str, Any]],
    charts_dir: Path,
) -> None:
    """Tạo bộ 4 biểu đồ so sánh trực quan độ phân giải cao."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False

    colors = ["#64748b", "#f59e0b", "#2563eb", "#16a34a"]
    y_true = np.array([it.label for it in test_items], dtype=np.int64)

    # 1. Biểu đồ cột tổng hợp các chỉ số chính trên tập test
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(metric_keys))
    width = 0.19

    fig, ax = plt.subplots(figsize=(12.5, 6.0), dpi=180)
    for idx, (m, col) in enumerate(zip(models, colors, strict=True)):
        vals = [m["test"][k] * 100.0 for k in metric_keys]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset, vals, width, label=m["display_name"], color=col, edgecolor="white"
        )
        for b, v in zip(bars, vals, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.9,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#1e293b",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Điểm số (%)", fontsize=10.5)
    ax.set_ylim(0, 118)
    ax.set_title(
        "So sánh Hiệu năng Tổng thể trên Tập Test ViePAWS (1.096 cặp — Ngưỡng hiệu chỉnh trên Dev)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, loc="upper center", ncol=4, fontsize=9.2)
    fig.tight_layout()
    fig.savefig(charts_dir / "01_overall_metrics_comparison.png", dpi=180)
    plt.close(fig)

    # 2. Đường cong ROC và Precision-Recall
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.6), dpi=180)
    for m, col in zip(models, colors, strict=True):
        sc = np.asarray(m["test_scores"], dtype=np.float64)
        fpr, tpr, _ = roc_curve(y_true, sc)
        auc_val = m["test"]["roc_auc"]
        ax1.plot(fpr, tpr, lw=2.3, color=col, label=f"{m['display_name']} (AUC={auc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_true, sc)
        ap_val = m["test"]["pr_auc"]
        ax2.plot(rec, prec, lw=2.3, color=col, label=f"{m['display_name']} (AP={ap_val:.4f})")

    ax1.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", lw=1.2, label="Ngẫu nhiên (0.5000)")
    ax1.set_title("Đường cong ROC trên tập Test (1.096 cặp)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (FPR)", fontsize=10)
    ax1.set_ylabel("True Positive Rate (TPR)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=9)

    baseline_pos = float(np.mean(y_true))
    ax2.axhline(
        baseline_pos,
        linestyle="--",
        color="#94a3b8",
        lw=1.2,
        label=f"Baseline dương ({baseline_pos:.4f})",
    )
    ax2.set_title(
        "Đường cong Precision–Recall trên tập Test (1.096 cặp)", fontsize=11.5, fontweight="bold"
    )
    ax2.set_xlabel("Recall", fontsize=10)
    ax2.set_ylabel("Precision", fontsize=10)
    ax2.set_ylim(0.4, 1.03)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig(charts_dir / "02_roc_pr_curves.png", dpi=180)
    plt.close(fig)

    # 3. Phân rã Accuracy theo nhóm type + Biểu đồ đánh đổi F1 vs Latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=180)
    x_t = np.arange(len(TYPE_ORDER))
    w_t = 0.19
    for idx, (m, col) in enumerate(zip(models, colors, strict=True)):
        vals = [m["test"]["type_breakdown"][t]["accuracy"] * 100.0 for t in TYPE_ORDER]
        offset = (idx - 1.5) * w_t
        bars = ax1.bar(
            x_t + offset, vals, w_t, label=m["display_name"], color=col, edgecolor="white"
        )
        for b, v in zip(bars, vals, strict=True):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.0,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )
    ax1.set_xticks(x_t)
    ax1.set_xticklabels([TYPE_LABELS_VI[t] for t in TYPE_ORDER], fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Accuracy (%)", fontsize=10)
    ax1.set_ylim(0, 122)
    ax1.set_title("Accuracy theo từng Nhóm Cặp Câu ViePAWS", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.4)

    # Scatter trade-off F1 vs ms/pair (log scale x)
    for m, col in zip(models, colors, strict=True):
        ms = max(m["ms_per_pair"], 1e-4)
        f1_pct = m["test"]["f1"] * 100.0
        ax2.scatter(ms, f1_pct, s=180, color=col, edgecolors="#0f172a", linewidth=1.2, zorder=4)
        dx = 1.15 if ms < 2.0 else 0.72
        dy = -3.0 if m["key"] == "bi_encoder_zeroshot" else 1.8
        ha = "left" if ms < 2.0 else "right"
        ax2.annotate(
            f"{m['display_name']}\nF1={f1_pct:.2f}% | {ms:.3f} ms/cặp",
            xy=(ms, f1_pct),
            xytext=(ms * dx, f1_pct + dy),
            fontsize=8.6,
            fontweight="bold",
            ha=ha,
            color="#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.9},
        )
    ax2.set_xscale("log")
    ax2.set_xlabel("Độ trễ suy luận (ms / cặp, thang log — nhỏ hơn là nhanh hơn)", fontsize=9.8)
    ax2.set_ylabel("F1-score trên Test (%)", fontsize=10)
    ax2.set_ylim(50, 102)
    ax2.set_title(
        "Đánh đổi giữa Chất lượng (F1) và Tốc độ Suy luận", fontsize=11.5, fontweight="bold"
    )
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(charts_dir / "03_type_breakdown_and_latency.png", dpi=180)
    plt.close(fig)

    # 4. Ma trận nhầm lẫn 2x2 của cả 4 mô hình
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.8), dpi=180)
    for ax, m in zip(axes, models, strict=True):
        cm_d = m["test"]["confusion_matrix"]
        mat = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]], dtype=np.int64)
        total = int(np.sum(mat))
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(550, int(np.max(mat))))
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Đoán 0", "Đoán 1"], fontsize=9)
        ax.set_yticklabels(["Thực 0", "Thực 1"], fontsize=9)
        thr_v = m["test"]["threshold"]
        err_v = m["test"]["total_errors"]
        ax.set_title(
            f"{m['display_name']}\n(thr={thr_v:.4f}, lỗi={err_v})",
            fontsize=9.5,
            fontweight="bold",
        )
        for r in range(2):
            for c in range(2):
                val = int(mat[r, c])
                pct = val / total * 100.0
                txt_col = "white" if val > 300 else "#0f172a"
                ax.text(
                    c,
                    r,
                    f"{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color=txt_col,
                )

    fig.suptitle(
        "Ma trận Nhầm lẫn (Confusion Matrix) trên Tập Test ViePAWS (1.096 cặp)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "04_confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    report_path: Path,
    payload: dict[str, Any],
) -> None:
    """Sinh báo cáo so sánh tiếng Việt đầy đủ kèm bảng số liệu và biểu đồ."""
    models: list[dict[str, Any]] = payload["models"]
    by_key = {m["key"]: m for m in models}
    agr = payload["agreement"]
    meta = payload["meta"]

    n_test_vi = f"{meta['n_test']:,}".replace(",", ".")
    lines: list[str] = [
        "# Báo cáo So sánh TF-IDF, Bi-Encoder và Cross-Encoder trên Tập Test ViePAWS (`data/lan1`)",
        "",
        "> **Phạm vi thực nghiệm:** So sánh công bằng 3 họ kiến trúc trên **cùng 1 bộ dữ liệu "
        f"chuẩn** `data/lan1` (`train`: `{meta['n_train']:,}` cặp · `dev`: `{meta['n_dev']:,}` "
        f"cặp · `test`: `{meta['n_test']:,}` cặp — **không sử dụng `hard_pairs.json`**).  ",
        "> **Tiền xử lý thống nhất:** Chuẩn hóa Unicode NFC + tách từ tiếng Việt `pyvi` "
        "(dùng chung `TextPreprocessor` của dự án).  ",
        f"> **Phần cứng đo chuẩn:** `{meta['gpu_name']}` (Bi-Encoder & Cross-Encoder chạy cùng "
        "`cuda`, `fp16` khi khả dụng; TF-IDF chạy trên `cpu`).  ",
        "> **Nguyên tắc hiệu chỉnh ngưỡng:** Tất cả mô hình đều chọn ngưỡng tối ưu `F1` trên "
        "`dev.json` rồi khóa ngưỡng đó đánh giá trên `test.json` (không rò rỉ dữ liệu).",
        "",
        "---",
        "",
        f"## 1. Bảng Tổng hợp Kết quả trên Tập Test (`data/lan1/test.json`, {n_test_vi} cặp)",
        "",
        "| Mô hình | Fine-tune trên ViePAWS | Ngưỡng (`dev`) | Accuracy | Precision | Recall | "
        f"F1-score | ROC-AUC | PR-AUC | Tổng lỗi | Thời gian test (`{n_test_vi}` cặp) | "
        "Độ trễ (`ms/cặp`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | "
        ":---: | :---: | :---: |",
    ]

    for m in models:
        t = m["test"]
        ft_txt = "Có" if m["fine_tuned"] else "Không"
        is_ce = m["key"] == "cross_encoder_lan1_v2"
        fmt = (lambda s: f"**{s}**") if is_ce else (lambda s: s)
        acc_s = f"`{t['accuracy'] * 100:.2f}%`"
        prec_s = f"`{t['precision'] * 100:.2f}%`"
        rec_s = f"`{t['recall'] * 100:.2f}%`"
        f1_s = f"`{t['f1'] * 100:.2f}%`"
        roc_s = f"`{t['roc_auc']:.4f}`"
        pr_s = f"`{t['pr_auc']:.4f}`"
        lines.append(
            f"| {fmt(m['display_name'])} | {ft_txt} | `{t['threshold']:.4f}` | "
            f"{fmt(acc_s)} | {prec_s} | {rec_s} | {fmt(f1_s)} | "
            f"{fmt(roc_s)} | {fmt(pr_s)} | "
            f"{fmt(str(t['total_errors']))} | `{m['test_infer_seconds']:.3f}s` | "
            f"`{m['ms_per_pair']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "![So sánh hiệu năng tổng thể 4 mô hình](charts/01_overall_metrics_comparison.png)",
            "",
            "### Đối chiếu thêm ở ngưỡng mặc định `0.5000` "
            "(cho thấy vai trò của hiệu chỉnh ngưỡng trên `dev`)",
            "",
            "| Mô hình | Accuracy (`@0.50`) | F1 (`@0.50`) | Accuracy (`@dev_thr`) | "
            "F1 (`@dev_thr`) | Chênh lệch Accuracy |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in models:
        t05 = m["test_at_05"]
        td = m["test"]
        diff_acc = (td["accuracy"] - t05["accuracy"]) * 100.0
        lines.append(
            f"| {m['display_name']} | `{t05['accuracy'] * 100:.2f}%` | `{t05['f1'] * 100:.2f}%` | "
            f"`{td['accuracy'] * 100:.2f}%` | `{td['f1'] * 100:.2f}%` | `{diff_acc:+.2f}` điểm % |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Đường cong Xếp hạng (ROC & Precision–Recall) và Ma trận Nhầm lẫn",
            "",
            "Các chỉ số **ROC-AUC** và **PR-AUC** không phụ thuộc ngưỡng quyết định, "
            "phản ánh năng lực tách biệt cặp trùng nghĩa vs. không trùng nghĩa thuần túy "
            "của từng kiến trúc.",
            "",
            "![Đường cong ROC và PR](charts/02_roc_pr_curves.png)",
            "",
            "![Ma trận nhầm lẫn 4 mô hình](charts/04_confusion_matrices.png)",
            "",
            "| Mô hình | TP | FP | TN | FN | Điểm TB nhãn `1` | Điểm TB nhãn `0` | "
            "Khoảng tách (`mean_1 - mean_0`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in models:
        cm = m["test"]["confusion_matrix"]
        ss = m["test"]["score_summary"]
        gap = ss["mean_pos"] - ss["mean_neg"]
        lines.append(
            f"| {m['display_name']} | {cm['tp']} | {cm['fp']} | {cm['tn']} | {cm['fn']} | "
            f"`{ss['mean_pos']:.4f}` | `{ss['mean_neg']:.4f}` | `{gap:+.4f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Phân rã Accuracy theo Nhóm Cặp Câu ViePAWS (`type`) và Tốc độ Suy luận",
            "",
            "Đây là bảng quan trọng nhất cho bài toán ViePAWS, nơi các cặp nhãn `0` được tạo ra "
            "bằng cách **hoán vị vai trò, hành động hoặc ngữ cảnh** "
            "(giữ độ trùng lắp từ vựng rất cao).",
            "",
            "| Nhóm `type` | Số mẫu | TF-IDF + Cosine | Bi-Encoder (Zero-shot) | "
            "Bi-Encoder (Fine-tuned) | Cross-Encoder (Fine-tuned) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for t in TYPE_ORDER:
        n_t = models[0]["test"]["type_breakdown"][t]["total"]
        row_vals = [
            f"`{m['test']['type_breakdown'][t]['accuracy'] * 100:.2f}%` "
            f"({m['test']['type_breakdown'][t]['correct']}/{n_t})"
            for m in models
        ]
        lines.append(f"| `{t}` ({TYPE_LABELS_VI[t]}) | {n_t} | " + " | ".join(row_vals) + " |")

    lines.extend(
        [
            "",
            "![Phân rã theo nhóm type và đánh đổi tốc độ]"
            "(charts/03_type_breakdown_and_latency.png)",
            "",
            "---",
            "",
            "## 4. Quá trình Fine-tune Bi-Encoder trên `data/lan1/train.json`",
            "",
        ]
    )
    bi_ft = by_key["bi_encoder_finetuned"]
    lines.append(
        f"- **Mô hình khởi tạo:** `{BI_ENCODER_MODEL}` · "
        "**Loss:** Cosine Contrastive Loss (`margin = 0.5`) · "
        f"**Thời gian huấn luyện:** `{bi_ft.get('train_elapsed_seconds', 0):.1f}s` · "
        f"**Checkpoint tốt nhất (theo `dev ROC-AUC`):** `{bi_ft.get('best_checkpoint_tag')}`."
    )
    lines.append("")
    if bi_ft.get("train_history"):
        lines.extend(
            [
                "| Mốc | Epoch | Train Loss | Dev ROC-AUC | Dev PR-AUC | "
                "Dev Ngưỡng tối ưu | Dev F1 | Ghi chú |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        best_tag = bi_ft.get("best_checkpoint_tag")
        for h in bi_ft["train_history"]:
            if h["tag"] == best_tag:
                note = "**Checkpoint tốt nhất (`ROC-AUC`)**"
            elif h.get("is_best"):
                note = "Best tạm"
            else:
                note = "—"
            lines.append(
                f"| `{h['tag']}` | {h['epoch_progress']:.1f} | `{h['train_loss']:.4f}` | "
                f"`{h['dev_roc_auc']:.4f}` | `{h['dev_pr_auc']:.4f}` | "
                f"`{h['dev_best_thr']:.4f}` | `{h['dev_f1_at_best_thr']:.4f}` | {note} |"
            )
        lines.append("")

    # Phân tích giao thoa và kết luận khoa học
    tfidf_m = by_key["tfidf_cosine"]["test"]
    bi_zs_m = by_key["bi_encoder_zeroshot"]["test"]
    bi_ft_m = by_key["bi_encoder_finetuned"]["test"]
    ce_m = by_key["cross_encoder_lan1_v2"]["test"]

    speedup_bi_vs_ce = by_key["cross_encoder_lan1_v2"]["test_infer_seconds"] / max(
        by_key["bi_encoder_finetuned"]["test_infer_seconds"], 1e-9
    )
    speedup_tfidf_vs_ce = by_key["cross_encoder_lan1_v2"]["test_infer_seconds"] / max(
        by_key["tfidf_cosine"]["test_infer_seconds"], 1e-9
    )

    bi_zs_05_acc = by_key["bi_encoder_zeroshot"]["test_at_05"]["accuracy"] * 100
    d_acc = (ce_m["accuracy"] - bi_ft_m["accuracy"]) * 100
    d_f1 = (ce_m["f1"] - bi_ft_m["f1"]) * 100
    d_auc = ce_m["roc_auc"] - bi_ft_m["roc_auc"]

    lines.extend(
        [
            "---",
            "",
            "## 5. Phân tích Giao thoa Lỗi & Nhận xét Kiến trúc",
            "",
            f"- Cả 4 mô hình cùng đoán đúng: **{agr['all_four_correct']}/{agr['n_test']}** cặp.",
            f"- Cả 4 mô hình cùng đoán sai: **{agr['all_four_wrong']}/{agr['n_test']}** cặp.",
            f"- Số cặp **Cross-Encoder đúng nhưng cả TF-IDF và Bi-Encoder Fine-tuned đều sai**: "
            f"**{agr['ce_correct_both_tfidf_and_bi_ft_wrong']}** cặp.",
            f"- Số cặp Bi-Encoder Fine-tuned đúng nhưng Cross-Encoder sai: "
            f"**{agr['bi_ft_correct_ce_wrong']}** cặp.",
            "",
            "### Kết luận chính rút ra từ thực nghiệm",
            "",
            f"1. **TF-IDF + Cosine (`Accuracy = {tfidf_m['accuracy'] * 100:.2f}%`, "
            f"`F1 = {tfidf_m['f1'] * 100:.2f}%`, `ROC-AUC = {tfidf_m['roc_auc']:.4f}`):** "
            f"Nhanh vượt trội (nhanh gấp **{speedup_tfidf_vs_ce:.0f}×** so với Cross-Encoder), "
            "nhưng vì biểu diễn theo túi từ/n-gram (`bag-of-words`) nên gần như "
            "**bất lực trước bẫy hoán vị từ vựng** của ViePAWS "
            "(hai câu đổi chủ ngữ–tân ngữ có vector gần như y hệt nhau).",
            f"2. **Bi-Encoder Zero-shot (`Accuracy = {bi_zs_m['accuracy'] * 100:.2f}%`, "
            f"`F1 = {bi_zs_m['f1'] * 100:.2f}%`, `ROC-AUC = {bi_zs_m['roc_auc']:.4f}`):** "
            f"Khi hiệu chỉnh ngưỡng trên `dev` (`thr = {bi_zs_m['threshold']:.4f}`), "
            f"Accuracy cải thiện mạnh so với ngưỡng cố định `0.5` (`{bi_zs_05_acc:.2f}%`), "
            "nhưng vẫn bị trần kiến trúc khi nén từng câu thành 1 vector cố định độc lập.",
            f"3. **Bi-Encoder Fine-tuned (`Accuracy = {bi_ft_m['accuracy'] * 100:.2f}%`, "
            f"`F1 = {bi_ft_m['f1'] * 100:.2f}%`, `ROC-AUC = {bi_ft_m['roc_auc']:.4f}`):** "
            "Fine-tune trực tiếp trên `data/lan1/train.json` giúp nâng `ROC-AUC` từ "
            f"`{bi_zs_m['roc_auc']:.4f}` lên `{bi_ft_m['roc_auc']:.4f}` và `Accuracy` từ "
            f"`{bi_zs_m['accuracy'] * 100:.2f}%` lên `{bi_ft_m['accuracy'] * 100:.2f}%`. "
            "Khi chấm độc lập từng cặp mới (pairwise), Bi-Encoder (`fp32`) nhanh hơn "
            f"Cross-Encoder (`fp16`) khoảng **{speedup_bi_vs_ce:.1f}×**, nhưng lợi thế lớn nhất "
            "của Bi-Encoder nằm ở khả năng **tiền tính toán vector và truy vấn FAISS** ở quy mô "
            "hàng trăm nghìn câu ($O(N)$ thay vì $O(N^2)$).",
            f"4. **Cross-Encoder Fine-tuned (`Accuracy = {ce_m['accuracy'] * 100:.2f}%`, "
            f"`F1 = {ce_m['f1'] * 100:.2f}%`, `ROC-AUC = {ce_m['roc_auc']:.4f}`):** "
            f"Vượt trội toàn diện so với Bi-Encoder Fine-tuned (`+{d_acc:.2f}` điểm % Accuracy, "
            f"`+{d_f1:.2f}` điểm % F1, `+{d_auc:.4f}` ROC-AUC) nhờ cơ chế "
            "**cross-attention trực tiếp giữa mọi token của hai câu**, phát hiện chính xác "
            "các cặp hoán vị vai trò, hành động và ngữ cảnh.",
            "5. **Gợi ý kiến trúc triển khai thực tế:** Nếu tìm câu trùng trong kho lớn "
            "(hàng trăm nghìn câu), nên kết hợp **2 tầng (Retrieve & Rerank)**: dùng "
            "**TF-IDF / Bi-Encoder** lọc nhanh top-K ứng viên, sau đó dùng "
            "**PhoBERT Cross-Encoder** chấm điểm chính xác cuối cùng.",
            "",
        ]
    )

    if agr["sample_ce_advantage_cases"]:
        lines.extend(
            [
                "### Ví dụ tiêu biểu Cross-Encoder phân biệt đúng nhưng TF-IDF & "
                "Bi-Encoder Fine-tuned đều nhầm",
                "",
                "| Nhóm `type` | Nhãn | Câu 1 | Câu 2 | TF-IDF | Bi-Enc (FT) | Cross-Enc |",
                "| :--- | :---: | :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for ex in agr["sample_ce_advantage_cases"][:5]:
            s1 = ex["sentence1"].replace("|", "\\|")
            s2 = ex["sentence2"].replace("|", "\\|")
            lines.append(
                f"| `{ex['type']}` | `{ex['label']}` | {s1} | {s2} | "
                f"`{ex['tfidf_score']:.3f}` | `{ex['bi_ft_score']:.3f}` | "
                f"**`{ex['ce_score']:.3f}`** |"
            )
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "So sánh TF-IDF, Bi-Encoder (Zero-shot & Fine-tuned) và Cross-Encoder trên data/lan1."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/lan1_viepaws/cross_encoder_v2.yaml",
        help="Đường dẫn cấu hình Cross-Encoder v2 (dùng chung data_dir và preprocessing).",
    )
    parser.add_argument(
        "--tfidf-config",
        default="configs/lan1_viepaws/tfidf.yaml",
        help="Đường dẫn cấu hình TF-IDF baseline.",
    )
    parser.add_argument(
        "--bi-config",
        default="configs/lan1_viepaws/bi_encoder.yaml",
        help="Đường dẫn cấu hình Bi-Encoder.",
    )
    parser.add_argument(
        "--reports-dir",
        default="reports/lan1_viepaws/so_sanh_4_mo_hinh",
        help="Thư mục lưu JSON kết quả, báo cáo Markdown và biểu đồ.",
    )
    parser.add_argument(
        "--bi-output-dir",
        default=None,
        help="Thư mục lưu checkpoint Bi-Encoder sau khi fine-tune (mặc định lấy từ --bi-config).",
    )
    parser.add_argument(
        "--bi-epochs",
        type=int,
        default=None,
        help="Số epoch fine-tune Bi-Encoder (mặc định lấy từ --bi-config).",
    )
    parser.add_argument(
        "--bi-batch-size",
        type=int,
        default=None,
        help="Batch size mỗi bước train Bi-Encoder (mặc định lấy từ --bi-config).",
    )
    parser.add_argument(
        "--bi-grad-accum",
        type=int,
        default=None,
        help="Số bước tích lũy gradient cho Bi-Encoder (mặc định lấy từ --bi-config).",
    )
    parser.add_argument(
        "--skip-bi-train",
        action="store_true",
        help="Bỏ qua fine-tune Bi-Encoder nếu đã có checkpoint tại --bi-output-dir/best.",
    )
    parser.add_argument(
        "--from-json",
        default="",
        help="Đường dẫn tới comparison_results.json có sẵn để vẽ lại biểu đồ và xuất lại báo cáo.",
    )
    args = parser.parse_args()

    out_dir = Path(args.reports_dir)
    charts_dir = out_dir / "charts"
    report_path = out_dir / "comparison_report.md"

    if args.from_json:
        payload = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        data_dir = Path(payload["meta"]["data_dir"])
        raw_test = json.loads((data_dir / "test.json").read_text(encoding="utf-8"))
        test_items_only = [
            PairItem(
                sample_id=str(row.get("id", i)),
                raw_a=str(row["sentence1"]),
                raw_b=str(row["sentence2"]),
                text_a="",
                text_b="",
                label=int(row["label"]),
                item_type=str(row.get("type", "unknown")),
            )
            for i, row in enumerate(raw_test)
        ]
        generate_charts(test_items_only, payload["models"], charts_dir)
        write_markdown_report(report_path, payload)
        print(f"Đã cập nhật biểu đồ và báo cáo từ {args.from_json}: {report_path}", flush=True)
        return

    cfg = load_v2_config(args.config)
    tfidf_cfg = load_tfidf_config(args.tfidf_config)
    bi_cfg = load_bi_encoder_config(args.bi_config)
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Thiết bị chạy: {device} ({gpu_name}) | dữ liệu: {cfg.data_dir}", flush=True)

    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    data_dir = Path(cfg.data_dir)
    print("Đang đọc và tiền xử lý train/dev/test bằng pyvi...", flush=True)
    t_prep = time.perf_counter()
    train_items = load_split(data_dir / "train.json", preprocessor)
    dev_items = load_split(data_dir / "dev.json", preprocessor)
    test_items = load_split(data_dir / "test.json", preprocessor)
    print(
        f"Hoàn tất tiền xử lý trong {time.perf_counter() - t_prep:.1f}s | "
        f"train={len(train_items)}, dev={len(dev_items)}, test={len(test_items)}",
        flush=True,
    )

    res_tfidf = evaluate_tfidf(
        train_items,
        dev_items,
        test_items,
        ngram_range=tfidf_cfg.tfidf.ngram_range,
        sublinear_tf=tfidf_cfg.tfidf.sublinear_tf,
        lowercase=tfidf_cfg.tfidf.lowercase,
        token_pattern=tfidf_cfg.tfidf.token_pattern,
    )
    res_bi_zs = evaluate_bi_encoder_zeroshot(
        dev_items,
        test_items,
        model_name=bi_cfg.model.backbone_name,
        max_seq_length=bi_cfg.model.max_seq_length,
        device=device,
        eval_batch_size=bi_cfg.evaluation.batch_size,
    )
    res_bi_ft = train_and_evaluate_bi_encoder(
        train_items,
        dev_items,
        test_items,
        output_dir=Path(args.bi_output_dir or bi_cfg.model.output_dir),
        device=device,
        model_name=bi_cfg.model.backbone_name,
        max_seq_length=bi_cfg.model.max_seq_length,
        seed=bi_cfg.seed,
        epochs=args.bi_epochs if args.bi_epochs is not None else bi_cfg.training.epochs,
        batch_size=(
            args.bi_batch_size if args.bi_batch_size is not None else bi_cfg.training.batch_size
        ),
        grad_accum_steps=(
            args.bi_grad_accum
            if args.bi_grad_accum is not None
            else bi_cfg.training.grad_accum_steps
        ),
        lr=bi_cfg.training.learning_rate,
        weight_decay=bi_cfg.training.weight_decay,
        warmup_ratio=bi_cfg.training.warmup_ratio,
        margin=bi_cfg.training.margin,
        eval_batch_size=bi_cfg.evaluation.batch_size,
        skip_train_if_exists=args.skip_bi_train,
    )
    res_ce = evaluate_cross_encoder(args.config, preprocessor, dev_items, test_items, device=device)

    models = [res_tfidf, res_bi_zs, res_bi_ft, res_ce]
    agreement = analyze_agreement(test_items, models)

    out_dir = Path(args.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "data_dir": str(data_dir),
            "n_train": len(train_items),
            "n_dev": len(dev_items),
            "n_test": len(test_items),
            "seed": cfg.seed,
            "device": device,
            "gpu_name": gpu_name,
            "preprocessing": {
                "use_word_segmentation": cfg.preprocessing.use_word_segmentation,
                "tokenizer_backend": cfg.preprocessing.tokenizer_backend,
                "lowercase": cfg.preprocessing.lowercase,
            },
        },
        "models": models,
        "agreement": agreement,
    }
    json_path = out_dir / "comparison_results.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    charts_dir = out_dir / "charts"
    print(f"\nĐang vẽ biểu đồ tại {charts_dir}...", flush=True)
    generate_charts(test_items, models, charts_dir)

    report_path = out_dir / "comparison_report.md"
    write_markdown_report(report_path, payload)
    print(f"Hoàn tất toàn bộ benchmark! Báo cáo: {report_path}", flush=True)


if __name__ == "__main__":
    main()
