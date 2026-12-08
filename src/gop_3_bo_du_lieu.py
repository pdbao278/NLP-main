"""Xây dựng tập dữ liệu gộp cân bằng từ 3 bộ gốc tiếng Việt (ViePAWS + ViQP + ViANLI).

Tuân thủ đầy đủ quy trình trong `du_lieu_va_phuong_phap_gop.md`:
- Không dùng `hard_pairs.json`.
- Cố định `seed = 42`.
- Cân bằng 4 chiều: nguồn dữ liệu, nhãn 0/1 tổng thể, nhóm câu hỏi (`?`) và nhóm từ phủ định.
- Schema đầu ra tương thích 100% với `src/train_cross_encoder_v2.py` và `src/eval_cross_encoder.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Danh sách từ phủ định tiếng Việt cốt lõi (khớp khảo sát thực tế trên 3 bộ gốc)
NEGATION_RE = re.compile(
    r"\b("
    r"không|chưa|chẳng|chả|đừng|chớ|cấm|"
    r"thiếu|ngừng|chấm\s+dứt|từ\s+chối|phủ\s+nhận|bác\s+bỏ|phản\s+đối"
    r")\b",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_MULTISPACE_RE = re.compile(r"\s+")

# Quy tắc phân nhóm từ để hỏi tiếng Việt để ưu tiên chọn cặp âm khó khác phạm vi hỏi
_WH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("why", re.compile(r"\b(tại\s+sao|vì\s+sao|lý\s+do|lí\s+do|nguyên\s+nhân|do\s+đâu)\b", re.I)),
    ("when_duration", re.compile(r"\b(khi\s+nào|bao\s+giờ|lúc\s+nào|bao\s+lâu|năm\s+nào|ngày\s+nào|tháng\s+nào|thời\s+gian\s+nào)\b", re.I)),
    ("where", re.compile(r"\b(ở\s+đâu|tại\s+đâu|nơi\s+nào|chỗ\s+nào|địa\s+điểm\s+nào|đâu)\b", re.I)),
    ("how_many_much", re.compile(r"\b(bao\s+nhiêu|mấy|số\s+lượng|giá\s+bao\s+nhiêu|chi\s+phí|tỷ\s+lệ|phần\s+trăm)\b", re.I)),
    ("how", re.compile(r"\b(như\s+thế\s+nào|thế\s+nào|ra\s+sao|bằng\s+cách\s+nào|cách\s+nào|làm\s+sao|làm\s+cách\s+nào)\b", re.I)),
    ("who", re.compile(r"\b(ai|người\s+nào|nhân\s+vật\s+nào|vị\s+nào|cầu\s+thủ\s+nào|bác\s+sĩ\s+nào)\b", re.I)),
    ("what_which", re.compile(r"\b(cái\s+gì|gì|nào)\b", re.I)),
]


def clean_text(text: str) -> str:
    """Chuẩn hóa Unicode NFC, sửa chuỗi thoát `\\/` và gom khoảng trắng thừa."""
    normalized = unicodedata.normalize("NFC", str(text)).replace("\\/", "/")
    return _MULTISPACE_RE.sub(" ", normalized).strip()


def tokenize_words(text: str) -> list[str]:
    """Tách từ đơn giản phục vụ tính Jaccard và tỷ lệ độ dài."""
    return _WORD_RE.findall(clean_text(text).lower())


def jaccard_ratio(a: str, b: str) -> float:
    """Tính độ tương đồng Jaccard theo tập từ trong khoảng [0, 1]."""
    sa = set(tokenize_words(a))
    sb = set(tokenize_words(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def has_negation(text: str) -> bool:
    """Kiểm tra câu có chứa từ phủ định hay không."""
    return bool(NEGATION_RE.search(clean_text(text)))


def has_question_mark(text: str) -> bool:
    """Kiểm tra câu có dấu hỏi hay không."""
    return "?" in text


def detect_wh_group(text: str) -> str:
    """Phân nhóm từ để hỏi chính của câu hỏi tiếng Việt."""
    s = clean_text(text)
    for name, pattern in _WH_PATTERNS:
        if pattern.search(s):
            return name
    return "yes_no_other"


def canonical_text_key(text: str) -> str:
    """Khóa chuẩn hóa cho 1 câu để khử trùng và kiểm tra rò rỉ."""
    return clean_text(text).lower()


def canonical_pair_key(a: str, b: str) -> tuple[str, str]:
    """Khóa không thứ tự `(A, B) ≡ (B, A)` sau chuẩn hóa Unicode/khoảng trắng."""
    ka = canonical_text_key(a)
    kb = canonical_text_key(b)
    return (ka, kb) if ka <= kb else (kb, ka)


def make_stable_id(prefix: str, a: str, b: str) -> str:
    """Sinh ID ổn định từ tiền tố nguồn và cặp câu."""
    digest = hashlib.md5(f"{a}|||{b}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def build_record(
    *,
    sample_id: str,
    sentence1: str,
    sentence2: str,
    label: int,
    item_type: str,
    source_dataset: str,
    jac_score: float | None = None,
    bleu_score: float | None = None,
) -> dict[str, Any]:
    """Tạo bản ghi đúng schema cho `train_cross_encoder_v2.py` và `eval_cross_encoder.py`."""
    s1 = clean_text(sentence1)
    s2 = clean_text(sentence2)
    jac_val = round(jaccard_ratio(s1, s2) * 100.0, 2) if jac_score is None else round(float(jac_score), 2)
    rec: dict[str, Any] = {
        "id": str(sample_id),
        "sentence1": s1,
        "sentence2": s2,
        "label": int(label),
        "type": str(item_type),
        "source": str(source_dataset),
        "jac_score": jac_val,
    }
    if bleu_score is not None:
        rec["bleu_score"] = round(float(bleu_score), 2)
    return rec


def load_viepaws(raw_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Đọc nguyên vẹn 3 tập ViePAWS gốc làm dữ liệu nền đối kháng."""
    file_map = {
        "train": raw_dir / "train.json",
        "dev": raw_dir / "dev .json",
        "test": raw_dir / "test.json",
    }
    if not file_map["dev"].exists() and (raw_dir / "dev.json").exists():
        file_map["dev"] = raw_dir / "dev.json"

    splits: dict[str, list[dict[str, Any]]] = {}
    for split, path in file_map.items():
        items = json.loads(path.read_text(encoding="utf-8"))
        out: list[dict[str, Any]] = []
        for idx, it in enumerate(items):
            out.append(
                build_record(
                    sample_id=str(it.get("id", f"viepaws_{split}_{idx}")),
                    sentence1=str(it["sentence1"]),
                    sentence2=str(it["sentence2"]),
                    label=int(it["label"]),
                    item_type=str(it["type"]),
                    source_dataset="ViePAWS",
                    jac_score=it.get("jac_score"),
                    bleu_score=it.get("bleu_score"),
                )
            )
        splits[split] = out
    return splits


def _extract_unique_cluster_questions(cluster: dict[str, Any]) -> list[str]:
    """Lấy danh sách câu hỏi duy nhất, đã làm sạch từ một cụm ViQP."""
    raw_list = [cluster.get("source", "")] + list(cluster.get("target", []))
    seen: set[str] = set()
    questions: list[str] = []
    for q in raw_list:
        cq = clean_text(q)
        if not cq:
            continue
        k = canonical_text_key(cq)
        if k in seen:
            continue
        seen.add(k)
        questions.append(cq)
    return questions


def _select_viqp_positives(
    clusters: list[dict[str, Any]],
    *,
    split_name: str,
    target_count: int,
    rng: random.Random,
    forbidden_pair_keys: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Chọn nhánh dương ViQP (`viqp__pos`, `viqp__pos_neg`) ưu tiên phủ định & Jaccard [0.35, 0.85]."""
    cluster_candidates: list[list[dict[str, Any]]] = []
    for c_idx, cl in enumerate(clusters):
        qs = _extract_unique_cluster_questions(cl)
        if len(qs) < 2:
            cluster_candidates.append([])
            continue
        cands: list[dict[str, Any]] = []
        for i in range(len(qs)):
            for j in range(i + 1, len(qs)):
                a, b = qs[i], qs[j]
                pk = canonical_pair_key(a, b)
                if pk in forbidden_pair_keys:
                    continue
                jac = jaccard_ratio(a, b)
                neg_a, neg_b = has_negation(a), has_negation(b)
                neg_xor = neg_a != neg_b
                neg_any = neg_a or neg_b
                in_band = 0.35 <= jac <= 0.85
                from_source = i == 0
                # Điểm ưu tiên: nằm trong dải [0.35, 0.85] gần 0.60, ưu tiên ghép với câu nguồn
                band_score = (1.0 if in_band else 0.0) - abs(jac - 0.60) + (0.05 if from_source else 0.0)
                cands.append(
                    {
                        "cluster_idx": c_idx,
                        "a": a,
                        "b": b,
                        "pk": pk,
                        "jac": jac,
                        "neg_xor": neg_xor,
                        "neg_any": neg_any,
                        "in_band": in_band,
                        "band_score": band_score,
                    }
                )
        # Xáo trộn nhẹ trước khi sắp xếp để phá hòa theo seed
        rng.shuffle(cands)
        cluster_candidates.append(cands)

    selected: list[dict[str, Any]] = []
    used_pks: set[tuple[str, str]] = set()
    per_cluster_count: Counter[int] = Counter()

    def try_add(cand: dict[str, Any]) -> bool:
        if len(selected) >= target_count:
            return False
        if cand["pk"] in used_pks:
            return False
        used_pks.add(cand["pk"])
        per_cluster_count[cand["cluster_idx"]] += 1
        selected.append(cand)
        return True

    # Vòng 1: Ưu tiên toàn bộ các cặp phủ định lệch 1 vế (tối đa 3 cặp/cụm để tăng đối trọng XOR nhãn 1)
    xor_cands = [c for cands in cluster_candidates for c in cands if c["neg_xor"]]
    xor_cands.sort(key=lambda c: (c["in_band"], c["band_score"]), reverse=True)
    for cand in xor_cands:
        if per_cluster_count[cand["cluster_idx"]] >= 3:
            continue
        try_add(cand)

    # Vòng 2: Ưu tiên cặp có phủ định (2 vế) trên các cụm chưa được chọn (tối đa 1 cặp/cụm)
    neg_both_cands = [
        c
        for cands in cluster_candidates
        for c in cands
        if c["neg_any"] and not c["neg_xor"]
    ]
    neg_both_cands.sort(key=lambda c: (c["in_band"], c["band_score"]), reverse=True)
    for cand in neg_both_cands:
        if per_cluster_count[cand["cluster_idx"]] >= 1:
            continue
        try_add(cand)

    # Vòng 3: Phủ đều 1 cặp tốt nhất cho mỗi cụm chưa có cặp nào
    unpicked_best: list[dict[str, Any]] = []
    for c_idx, cands in enumerate(cluster_candidates):
        if per_cluster_count[c_idx] > 0 or not cands:
            continue
        best = max(cands, key=lambda c: (c["in_band"], c["band_score"]))
        unpicked_best.append(best)
    # Ưu tiên cụm có cặp nằm trong dải Jaccard đẹp trước, sau đó chọn đều theo seed
    rng.shuffle(unpicked_best)
    unpicked_best.sort(key=lambda c: (c["in_band"], c["band_score"]), reverse=True)
    for cand in unpicked_best:
        if len(selected) >= target_count:
            break
        try_add(cand)

    # Vòng 4: Bù đủ `target_count` bằng cặp thứ 2 (hoặc thứ 3 nếu vẫn thiếu) ở các cụm đa biến thể
    max_cap = 2
    while len(selected) < target_count and max_cap <= 5:
        extra: list[dict[str, Any]] = []
        for c_idx, cands in enumerate(cluster_candidates):
            if per_cluster_count[c_idx] >= max_cap:
                continue
            rem = [c for c in cands if c["pk"] not in used_pks]
            if not rem:
                continue
            best = max(rem, key=lambda c: (c["neg_any"], c["in_band"], c["band_score"]))
            extra.append(best)
        if not extra:
            break
        extra.sort(key=lambda c: (c["neg_any"], c["in_band"], c["band_score"]), reverse=True)
        added_this_round = 0
        for cand in extra:
            if len(selected) >= target_count:
                break
            if per_cluster_count[cand["cluster_idx"]] >= max_cap:
                continue
            if try_add(cand):
                added_this_round += 1
        if added_this_round == 0:
            break
        max_cap += 1

    records: list[dict[str, Any]] = []
    for cand in selected:
        item_type = "viqp__pos_neg" if cand["neg_any"] else "viqp__pos"
        records.append(
            build_record(
                sample_id=make_stable_id(f"viqp_{split_name}_pos", cand["a"], cand["b"]),
                sentence1=cand["a"],
                sentence2=cand["b"],
                label=1,
                item_type=item_type,
                source_dataset="ViQP",
                jac_score=cand["jac"] * 100.0,
            )
        )
    return records


def _select_viqp_hard_negatives(
    clusters: list[dict[str, Any]],
    *,
    split_name: str,
    target_count: int,
    rng: random.Random,
    forbidden_pair_keys: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Khai thác nhánh âm khó ViQP (`viqp__hard_neg`) trong cùng split bằng TF-IDF (1–2 gram)."""
    # Lấy tối đa 2 câu hỏi đại diện cho mỗi cụm để đa dạng hóa ứng viên ghép
    pool_texts: list[str] = []
    pool_cluster: list[int] = []
    pool_qtype: list[str] = []
    pool_coarse: list[str] = []
    pool_wh: list[str] = []

    for c_idx, cl in enumerate(clusters):
        qs = _extract_unique_cluster_questions(cl)
        if not qs:
            continue
        qtype = str(cl.get("type", "UNK"))
        coarse = qtype.split("_")[0] if "_" in qtype else qtype
        reps = [qs[0]]
        if len(qs) > 1:
            # Chọn thêm 1 biến thể có Jaccard khác biệt nhất so với source
            alt = min(qs[1:], key=lambda q: jaccard_ratio(qs[0], q))
            reps.append(alt)
        for text in reps:
            pool_texts.append(text)
            pool_cluster.append(c_idx)
            pool_qtype.append(qtype)
            pool_coarse.append(coarse)
            pool_wh.append(detect_wh_group(text))

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    tfidf = vectorizer.fit_transform(pool_texts)
    sim_matrix = (tfidf @ tfidf.T).toarray()

    pool_token_sets = [set(tokenize_words(t)) for t in pool_texts]
    n = len(pool_texts)
    top_k = min(35, n - 1)
    candidate_map: dict[tuple[str, str], tuple[float, int, int, float]] = {}

    for i in range(n):
        row = sim_matrix[i]
        row[i] = -1.0
        # Lấy nhanh top_k chỉ số có cosine cao nhất
        if top_k < n:
            top_indices = np.argpartition(-row, top_k)[:top_k]
        else:
            top_indices = np.arange(n)
        sa = pool_token_sets[i]
        for j in top_indices:
            j_int = int(j)
            if pool_cluster[i] == pool_cluster[j_int]:
                continue
            cos_sim = float(row[j_int])
            if cos_sim < 0.14:
                continue
            a, b = pool_texts[i], pool_texts[j_int]
            pk = canonical_pair_key(a, b)
            if pk in forbidden_pair_keys:
                continue

            sb = pool_token_sets[j_int]
            if not sa or not sb:
                continue
            jac = len(sa & sb) / len(sa | sb)
            if jac < 0.12:
                continue

            diff_qtype = pool_qtype[i] != pool_qtype[j_int]
            diff_coarse = pool_coarse[i] != pool_coarse[j_int]
            diff_wh = pool_wh[i] != pool_wh[j_int]

            # Lọc 2 lớp chống nhãn âm giả (false negative):
            # - Chỉ cho phép Jaccard cao (tới 0.75) khi KHÁC ĐỒNG THỜI nhóm thô (NUM/LOC/HUM/DESC/ENTY)
            #   và nhóm từ để hỏi (đảm bảo hỏi hai phạm vi thông tin hoàn toàn khác nhau).
            # - Nếu cùng nhóm thô hoặc cùng từ để hỏi: siết trần nghiêm ngặt và cấm tập con
            #   để loại sạch các cụm trùng nghĩa bị tách riêng trong ViQP gốc.
            if diff_coarse and diff_wh:
                if jac >= 0.75 or cos_sim >= 0.82:
                    continue
            else:
                if sa.issubset(sb) or sb.issubset(sa):
                    continue
                if jac >= 0.50 or cos_sim >= 0.58:
                    continue

            # Cân chỉnh độ ưu tiên: đặt độ trùng ngữ cảnh (cosine + Jaccard) làm chính,
            # thưởng vừa phải cho cặp khác phạm vi hỏi để nâng độ khó trung bình của hard_neg
            priority = cos_sim + 0.35 * jac
            if diff_qtype:
                priority += 0.12
            if diff_coarse:
                priority += 0.08
            if diff_wh:
                priority += 0.10

            prev = candidate_map.get(pk)
            if prev is None or priority > prev[0]:
                candidate_map[pk] = (priority, i, j_int, jac)

    all_cands = list(candidate_map.items())
    rng.shuffle(all_cands)
    all_cands.sort(key=lambda item: item[1][0], reverse=True)

    selected: list[dict[str, Any]] = []
    used_pks: set[tuple[str, str]] = set()
    cluster_usage: Counter[int] = Counter()

    # Tăng dần giới hạn sử dụng mỗi cụm để phủ đều toàn bộ kho cụm trong split
    base_cap = 3 if split_name == "train" else 2
    for cap in (base_cap, base_cap + 2, base_cap + 5, 20):
        for pk, (_score, i, j_int, jac) in all_cands:
            if len(selected) >= target_count:
                break
            if pk in used_pks:
                continue
            ci, cj = pool_cluster[i], pool_cluster[j_int]
            if cluster_usage[ci] >= cap or cluster_usage[cj] >= cap:
                continue
            used_pks.add(pk)
            cluster_usage[ci] += 1
            cluster_usage[cj] += 1
            a, b = pool_texts[i], pool_texts[j_int]
            # Đảo chiều ngẫu nhiên nhẹ theo seed cho tự nhiên
            if rng.random() < 0.5:
                a, b = b, a
            selected.append(
                build_record(
                    sample_id=make_stable_id(f"viqp_{split_name}_hneg", a, b),
                    sentence1=a,
                    sentence2=b,
                    label=0,
                    item_type="viqp__hard_neg",
                    source_dataset="ViQP",
                    jac_score=jac * 100.0,
                )
            )
        if len(selected) >= target_count:
            break

    return selected


def load_and_build_viqp(
    origin_zip_path: Path,
    *,
    seed: int,
    forbidden_pair_keys: set[tuple[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    """Đọc cụm gốc từ `origin.zip`, tách `2000 / 335 / 572` cụm và sinh nhánh dương + âm khó 1:1."""
    rng = random.Random(seed)
    with zipfile.ZipFile(origin_zip_path, "r") as zf:
        train_raw = json.loads(zf.read("ViQP_train.json").decode("utf-8"))["data"]
        test_clusters = json.loads(zf.read("ViQP_test.json").decode("utf-8"))["data"]

    train_indices = list(range(len(train_raw)))
    rng.shuffle(train_indices)
    train_clusters = [train_raw[i] for i in train_indices[:2000]]
    dev_clusters = [train_raw[i] for i in train_indices[2000:]]

    split_clusters = {
        "train": (train_clusters, 2400),
        "dev": (dev_clusters, 335),
        "test": (test_clusters, 500),
    }

    # Bảo đảm 0 câu hỏi trùng nhau giữa train/dev/test (cấp cụm đã sạch, kiểm tra thêm cho chắc)
    seen_global_pairs = set(forbidden_pair_keys)
    result: dict[str, list[dict[str, Any]]] = {}

    for split_name, (clusters, target_n) in split_clusters.items():
        pos_records = _select_viqp_positives(
            clusters,
            split_name=split_name,
            target_count=target_n,
            rng=random.Random(seed + hash(split_name) % 1000),
            forbidden_pair_keys=seen_global_pairs,
        )
        for r in pos_records:
            seen_global_pairs.add(canonical_pair_key(r["sentence1"], r["sentence2"]))

        neg_records = _select_viqp_hard_negatives(
            clusters,
            split_name=split_name,
            target_count=target_n,
            rng=random.Random(seed + 100 + hash(split_name) % 1000),
            forbidden_pair_keys=seen_global_pairs,
        )
        for r in neg_records:
            seen_global_pairs.add(canonical_pair_key(r["sentence1"], r["sentence2"]))

        result[split_name] = pos_records + neg_records

    return result


def load_and_build_vianli(
    raw_dir: Path,
    *,
    forbidden_pair_keys: set[tuple[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    """Trích lọc ViANLI (loại neutral, cân bằng contra_neg XOR/both + contra_other + equiv lọc chặt)."""
    contra_targets = {"train": 1150, "dev": 150, "test": 150}
    # Giới hạn trần phủ định lệch 1 vế (XOR) nhãn 0 để giảm đường tắt "1 vế có phủ định -> nhãn 0"
    # đồng thời ưu tiên giữ những cặp XOR có Jaccard cao nhất (khó nhất).
    contra_xor_caps = {"train": 360, "dev": 55, "test": 55}
    seen_global_pairs = set(forbidden_pair_keys)
    result: dict[str, list[dict[str, Any]]] = {}

    for split_name in ("train", "dev", "test"):
        path = raw_dir / f"vianli_{split_name}.jsonl"
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        contra_neg_both: list[tuple[float, str, dict[str, Any]]] = []
        contra_neg_xor: list[tuple[float, str, dict[str, Any]]] = []
        contra_other_pool: list[tuple[float, str, dict[str, Any]]] = []
        equiv_pool: list[tuple[bool, float, str, dict[str, Any]]] = []

        for idx, row in enumerate(rows):
            label_str = str(row.get("label", "")).strip().lower()
            if label_str == "neutral":
                continue
            p = clean_text(row["premise"])
            h = clean_text(row["hypothesis"])
            if not p or not h:
                continue
            if canonical_text_key(p) == canonical_text_key(h):
                continue
            pk = canonical_pair_key(p, h)
            if pk in seen_global_pairs:
                continue

            uid = str(row.get("uid", f"vianli_{split_name}_{idx}"))
            jac = jaccard_ratio(p, h)
            neg_p, neg_h = has_negation(p), has_negation(h)
            neg_any = neg_p or neg_h
            neg_both = neg_p and neg_h

            if label_str == "contradiction":
                if neg_any:
                    rec = build_record(
                        sample_id=f"vianli_{uid}",
                        sentence1=p,
                        sentence2=h,
                        label=0,
                        item_type="vianli__contra_neg",
                        source_dataset="ViANLI",
                        jac_score=jac * 100.0,
                    )
                    if neg_both:
                        contra_neg_both.append((jac, uid, rec))
                    else:
                        contra_neg_xor.append((jac, uid, rec))
                elif jac >= 0.35:
                    contra_other_pool.append(
                        (
                            jac,
                            uid,
                            build_record(
                                sample_id=f"vianli_{uid}",
                                sentence1=p,
                                sentence2=h,
                                label=0,
                                item_type="vianli__contra_other",
                                source_dataset="ViANLI",
                                jac_score=jac * 100.0,
                            ),
                        )
                    )
            elif label_str == "entailment":
                len_p = max(1, len(tokenize_words(p)))
                len_h = len(tokenize_words(h))
                len_ratio = len_h / len_p
                # Siết ngưỡng chặt hơn để loại các cặp suy diễn 1 chiều / nới ý
                if jac >= 0.50 and 0.78 <= len_ratio <= 1.28:
                    equiv_pool.append(
                        (
                            neg_any,
                            jac,
                            uid,
                            build_record(
                                sample_id=f"vianli_{uid}",
                                sentence1=p,
                                sentence2=h,
                                label=1,
                                item_type="vianli__equiv",
                                source_dataset="ViANLI",
                                jac_score=jac * 100.0,
                            ),
                        )
                    )

        # Lấy toàn bộ contra phủ định 2 vế + top contra XOR có Jaccard cao nhất tới ngưỡng trần
        contra_neg_both.sort(key=lambda x: (-x[0], x[1]))
        contra_neg_xor.sort(key=lambda x: (-x[0], x[1]))

        contra_neg: list[dict[str, Any]] = []
        for _jac, _uid, rec in contra_neg_both:
            pk = canonical_pair_key(rec["sentence1"], rec["sentence2"])
            if pk in seen_global_pairs:
                continue
            seen_global_pairs.add(pk)
            contra_neg.append(rec)

        xor_added = 0
        xor_cap = contra_xor_caps[split_name]
        for _jac, _uid, rec in contra_neg_xor:
            if xor_added >= xor_cap:
                break
            pk = canonical_pair_key(rec["sentence1"], rec["sentence2"])
            if pk in seen_global_pairs:
                continue
            seen_global_pairs.add(pk)
            contra_neg.append(rec)
            xor_added += 1

        # Lấy phần bù `vianli__contra_other` (ưu tiên Jaccard cao nhất, tối thiểu >= 0.35)
        need_other = max(0, contra_targets[split_name] - len(contra_neg))
        contra_other_pool.sort(key=lambda x: (-x[0], x[1]))
        contra_other: list[dict[str, Any]] = []
        for _jac, _uid, rec in contra_other_pool:
            if len(contra_other) >= need_other:
                break
            pk = canonical_pair_key(rec["sentence1"], rec["sentence2"])
            if pk in seen_global_pairs:
                continue
            seen_global_pairs.add(pk)
            contra_other.append(rec)

        equiv_pool.sort(key=lambda x: (not x[0], -x[1], x[2]))
        equiv_records: list[dict[str, Any]] = []
        for _neg, _jac, _uid, rec in equiv_pool:
            pk = canonical_pair_key(rec["sentence1"], rec["sentence2"])
            if pk in seen_global_pairs:
                continue
            seen_global_pairs.add(pk)
            equiv_records.append(rec)

        result[split_name] = contra_neg + contra_other + equiv_records

    return result


def load_ai_double_neg(
    raw_dir: Path,
    *,
    forbidden_pair_keys: set[tuple[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    """Đọc bộ tăng cường phủ định kép (`AI_DoubleNeg`) đã chia sẵn train/dev/test không rò rỉ."""
    result: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    if not raw_dir.exists():
        return result

    seen_keys = set(forbidden_pair_keys)
    for split_name in ("train", "dev", "test"):
        path = raw_dir / f"double_neg_{split_name}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        out: list[dict[str, Any]] = []
        for row in rows:
            s1 = clean_text(row["sentence1"])
            s2 = clean_text(row["sentence2"])
            pk = canonical_pair_key(s1, s2)
            if pk in seen_keys:
                continue
            seen_keys.add(pk)
            out.append(
                build_record(
                    sample_id=str(row["id"]),
                    sentence1=s1,
                    sentence2=s2,
                    label=int(row["label"]),
                    item_type=str(row["type"]),
                    source_dataset=str(row.get("source", "AI_DoubleNeg")),
                    jac_score=float(row["jac_score"]) if row.get("jac_score") is not None else None,
                )
            )
        result[split_name] = out
    return result


def compute_split_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Tính thống kê kiểm chứng 4 trục cân bằng cho một split."""
    n = len(records)
    by_type = Counter(r["type"] for r in records)
    by_source = Counter(r.get("source", "unknown") for r in records)
    by_label = Counter(int(r["label"]) for r in records)

    q_records = [
        r for r in records if has_question_mark(r["sentence1"]) or has_question_mark(r["sentence2"])
    ]
    q_labels = Counter(int(r["label"]) for r in q_records)

    neg_records = [
        r for r in records if has_negation(r["sentence1"]) or has_negation(r["sentence2"])
    ]
    neg_labels = Counter(int(r["label"]) for r in neg_records)

    jacs = [float(r["jac_score"]) for r in records if r.get("jac_score") is not None]
    w_single = [len(tokenize_words(r["sentence1"])) for r in records] + [
        len(tokenize_words(r["sentence2"])) for r in records
    ]
    w_pair = [
        len(tokenize_words(r["sentence1"])) + len(tokenize_words(r["sentence2"]))
        for r in records
    ]

    # Kiểm tra quy ước: mỗi type chỉ gắn đúng 1 nhãn duy nhất
    type_to_labels: dict[str, set[int]] = defaultdict(set)
    for r in records:
        type_to_labels[r["type"]].add(int(r["label"]))
    invalid_types = {t: sorted(ls) for t, ls in type_to_labels.items() if len(ls) != 1}

    return {
        "tong_mau": n,
        "theo_nhan": {
            "0": by_label[0],
            "1": by_label[1],
            "ty_le_nhan_1_pct": round(100.0 * by_label[1] / max(1, n), 2),
        },
        "theo_nguon": dict(sorted(by_source.items())),
        "theo_type": dict(sorted(by_type.items())),
        "nhom_cau_hoi": {
            "tong": len(q_records),
            "nhan_0": q_labels[0],
            "nhan_1": q_labels[1],
            "ty_le_nhan_1_pct": round(100.0 * q_labels[1] / max(1, len(q_records)), 2),
        },
        "nhom_phu_dinh": {
            "tong": len(neg_records),
            "nhan_0": neg_labels[0],
            "nhan_1": neg_labels[1],
            "ty_le_nhan_1_pct": round(100.0 * neg_labels[1] / max(1, len(neg_records)), 2),
        },
        "so_tu_cau_don": {
            "min": int(min(w_single)) if w_single else 0,
            "mean": round(float(np.mean(w_single)), 2) if w_single else 0.0,
            "p95": round(float(np.percentile(w_single, 95)), 1) if w_single else 0.0,
            "max": int(max(w_single)) if w_single else 0,
        },
        "so_tu_cap_cau": {
            "min": int(min(w_pair)) if w_pair else 0,
            "mean": round(float(np.mean(w_pair)), 2) if w_pair else 0.0,
            "p95": round(float(np.percentile(w_pair, 95)), 1) if w_pair else 0.0,
            "max": int(max(w_pair)) if w_pair else 0,
        },
        "jaccard_trung_binh_pct": round(float(np.mean(jacs)), 2) if jacs else 0.0,
        "type_vi_pham_da_nhan": invalid_types,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gộp cân bằng 3 bộ dữ liệu tiếng Việt (ViePAWS + ViQP + ViANLI)."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Thư mục chứa 3 bộ dữ liệu gốc (mặc định: data/raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/gop_3_bo"),
        help="Thư mục dữ liệu mới sau khi gộp (mặc định: data/gop_3_bo).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định (mặc định: 42).")
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir
    out_dir: Path = args.output_dir
    seed: int = args.seed
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. ViePAWS làm nền đối kháng
    viepaws = load_viepaws(raw_dir / "ViePAWS")
    viepaws_keys: set[tuple[str, str]] = {
        canonical_pair_key(r["sentence1"], r["sentence2"])
        for split_list in viepaws.values()
        for r in split_list
    }

    # 2. ViQP từ cấp độ cụm gốc trong origin.zip
    viqp = load_and_build_viqp(
        raw_dir / "ViQP" / "origin.zip",
        seed=seed,
        forbidden_pair_keys=viepaws_keys,
    )
    used_keys = set(viepaws_keys) | {
        canonical_pair_key(r["sentence1"], r["sentence2"])
        for split_list in viqp.values()
        for r in split_list
    }

    # 3. ViANLI lọc sạch phủ định & tương đương 2 chiều
    vianli = load_and_build_vianli(
        raw_dir / "ViANLI",
        forbidden_pair_keys=used_keys,
    )
    used_keys |= {
        canonical_pair_key(r["sentence1"], r["sentence2"])
        for split_list in vianli.values()
        for r in split_list
    }

    # 3b. Bộ tăng cường phủ định kép AI_DoubleNeg (cân bằng nhãn, cấu trúc & độ dài)
    ai_double_neg = load_ai_double_neg(
        raw_dir / "AI_DoubleNeg",
        forbidden_pair_keys=used_keys,
    )

    # 4. Gộp các nguồn & kiểm tra rò rỉ chéo giữa train / dev / test
    merged: dict[str, list[dict[str, Any]]] = {}
    rng = random.Random(seed)
    for split_name in ("train", "dev", "test"):
        combined = (
            viepaws[split_name]
            + viqp[split_name]
            + vianli[split_name]
            + ai_double_neg[split_name]
        )
        if split_name == "train":
            rng.shuffle(combined)
        merged[split_name] = combined

    split_keys = {
        s: {canonical_pair_key(r["sentence1"], r["sentence2"]) for r in merged[s]}
        for s in ("train", "dev", "test")
    }
    leakage = {
        "train_dev": len(split_keys["train"] & split_keys["dev"]),
        "train_test": len(split_keys["train"] & split_keys["test"]),
        "dev_test": len(split_keys["dev"] & split_keys["test"]),
    }

    # Kiểm chứng quy ước type chỉ gắn 1 nhãn duy nhất trên toàn bộ 3 split
    all_records = merged["train"] + merged["dev"] + merged["test"]
    type_labels: dict[str, set[int]] = defaultdict(set)
    for r in all_records:
        type_labels[r["type"]].add(int(r["label"]))
    for t, ls in type_labels.items():
        if len(ls) != 1:
            raise ValueError(f"Vi phạm quy ước type 1 nhãn: {t!r} có nhãn {sorted(ls)}")

    # 5. Ghi các tập chính + 3 tập test tách nguồn + file thống kê kiểm chứng
    for split_name in ("train", "dev", "test"):
        (out_dir / f"{split_name}.json").write_text(
            json.dumps(merged[split_name], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (out_dir / "test_viepaws.json").write_text(
        json.dumps(viepaws["test"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "test_viqp.json").write_text(
        json.dumps(viqp["test"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "test_vianli.json").write_text(
        json.dumps(vianli["test"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if ai_double_neg["test"]:
        (out_dir / "test_double_neg.json").write_text(
            json.dumps(ai_double_neg["test"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    nguon_list = ["ViePAWS", "ViQP (origin.zip)", "ViANLI"]
    test_tach = {
        "test_viepaws": len(viepaws["test"]),
        "test_viqp": len(viqp["test"]),
        "test_vianli": len(vianli["test"]),
    }
    if ai_double_neg["test"]:
        nguon_list.append("AI_DoubleNeg (phủ định kép tăng cường)")
        test_tach["test_double_neg"] = len(ai_double_neg["test"])

    summary = {
        "seed": seed,
        "nguon_du_lieu": nguon_list,
        "khong_dung_hard_pairs": True,
        "kiem_tra_ro_ri_cheo": leakage,
        "splits": {s: compute_split_stats(merged[s]) for s in ("train", "dev", "test")},
        "test_tach_nguon": test_tach,
    }
    (out_dir / "thong_ke_gop.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
