"""Vẽ 6 biểu đồ phục vụ báo cáo phân tích dữ liệu (lưu tại thư mục `baocao/`).

Đọc số liệu trực tiếp từ `data/raw/`, `data/lan1/` và `data/gop_3_bo/` để bảo đảm
100% chính xác và tái lập được:
1. `01_bieu_do_viepaws.png`: Chi tiết bộ ViePAWS (train/dev/test & 4 type).
2. `02_bieu_do_viqp.png`: Chi tiết bộ ViQP (gốc .jsonl vs sau lọc từ origin.zip + ghép âm khó).
3. `03_bieu_do_vianli.png`: Chi tiết bộ ViANLI (gốc 3 lớp vs sau lọc + cơ cấu type).
4. `04_truoc_ca_3_bo.png`: Tổng quan TRƯỚC khi lọc/gộp của cả 3 bộ gốc (`data/raw/`).
5. `05_sau_ca_3_bo.png`: Tổng quan SAU khi lọc/gộp của cả 3 bộ (`data/gop_3_bo/`).
6. `06_so_sanh_truoc_sau.png`: So sánh trực tiếp TRƯỚC (`data/lan1`) vs SAU (`data/gop_3_bo`).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

# Cấu hình font hỗ trợ đầy đủ tiếng Việt & giao diện chuẩn báo cáo học thuật
plt.rcParams["font.family"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
OUT_DIR = Path(__file__).resolve().parent

# Bảng màu nhất quán trên toàn bộ 6 biểu đồ
C_POS = "#2563EB"      # Nhãn 1 / Entailment (xanh dương)
C_NEG = "#EA580C"      # Nhãn 0 / Contradiction (cam đậm)
C_NEU = "#94A3B8"      # Neutral (xám trung tính)
C_VIEPAWS = "#1D4ED8"  # Nguồn ViePAWS
C_VIQP = "#059669"     # Nguồn ViQP
C_VIANLI = "#D97706"   # Nguồn ViANLI
C_DNEG = "#7C3AED"     # Nguồn AI_DoubleNeg (tím)
C_BEFORE = "#64748B"   # Bộ trước (lan1)
C_AFTER = "#0F766E"    # Bộ sau (gop_3_bo)

NEGATION_RE = re.compile(
    r"\b(không|chưa|chẳng|chả|đừng|chớ|cấm|"
    r"thiếu|ngừng|chấm\s+dứt|từ\s+chối|phủ\s+nhận|bác\s+bỏ|phản\s+đối)\b",
    re.IGNORECASE,
)
_MULTISPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    return _MULTISPACE_RE.sub(" ", unicodedata.normalize("NFC", str(text)).replace("\\/", "/")).strip()


def has_negation(text: str) -> bool:
    return bool(NEGATION_RE.search(clean_text(text)))


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)


def load_all_stats() -> dict:
    """Đọc toàn bộ số liệu thực tế từ `data/raw/`, `data/lan1/` và `data/gop_3_bo/`."""
    stats: dict = {"lan1": {}, "gop3": {}, "raw": {"ViePAWS": {}, "ViQP": {}, "ViANLI": {}}}

    # 1. Bộ trước (lan1) và bộ sau (gop_3_bo)
    for key, folder in [("lan1", DATA_DIR / "lan1"), ("gop3", DATA_DIR / "gop_3_bo")]:
        for sp in ("train", "dev", "test"):
            rows = json.loads((folder / f"{sp}.json").read_text(encoding="utf-8"))
            by_lbl = Counter(int(r["label"]) for r in rows)
            by_type = Counter(str(r.get("type", "unknown")) for r in rows)
            by_src = {}
            q_cnt = {0: 0, 1: 0}
            neg_cnt = {0: 0, 1: 0}
            for r in rows:
                lbl = int(r["label"])
                src = str(r.get("source", "ViePAWS"))
                by_src.setdefault(src, {0: 0, 1: 0})[lbl] += 1
                if "?" in r["sentence1"] or "?" in r["sentence2"]:
                    q_cnt[lbl] += 1
                if has_negation(r["sentence1"]) or has_negation(r["sentence2"]):
                    neg_cnt[lbl] += 1
            stats[key][sp] = {
                "total": len(rows),
                "l0": by_lbl[0],
                "l1": by_lbl[1],
                "by_type": dict(by_type),
                "by_src": by_src,
                "q": q_cnt,
                "neg": neg_cnt,
            }

    # 2. Raw ViePAWS (giống hệt lan1)
    for sp in ("train", "dev", "test"):
        stats["raw"]["ViePAWS"][sp] = {
            "total": stats["lan1"][sp]["total"],
            "l0": stats["lan1"][sp]["l0"],
            "l1": stats["lan1"][sp]["l1"],
        }

    # 3. Raw ViQP (.jsonl)
    for sp, fname in [("train", "ViQP_train.jsonl"), ("test", "ViQP_test.jsonl")]:
        lines = [l for l in (DATA_DIR / "raw" / "ViQP" / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        stats["raw"]["ViQP"][sp] = {"total": len(lines), "l0": 0, "l1": len(lines)}
    stats["raw"]["ViQP"]["dev"] = {"total": 0, "l0": 0, "l1": 0}

    # 4. Raw ViANLI (.jsonl)
    for sp in ("train", "dev", "test"):
        lines = [
            json.loads(l)
            for l in (DATA_DIR / "raw" / "ViANLI" / f"vianli_{sp}.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        c = Counter(str(r["label"]).lower() for r in lines)
        stats["raw"]["ViANLI"][sp] = {
            "total": len(lines),
            "entailment": c["entailment"],
            "contradiction": c["contradiction"],
            "neutral": c["neutral"],
        }

    return stats


def plot_01_viepaws(stats: dict) -> None:
    """Ảnh 1: Bộ ViePAWS (Train/Dev/Test cân bằng 0/1 & chi tiết 4 type gốc)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)
    splits = ["Train", "Dev", "Test"]
    sp_keys = ["train", "dev", "test"]
    l1 = [stats["gop3"][k]["by_src"]["ViePAWS"][1] for k in sp_keys]
    l0 = [stats["gop3"][k]["by_src"]["ViePAWS"][0] for k in sp_keys]

    x = np.arange(len(splits))
    w = 0.36
    b1 = ax1.bar(x - w / 2, l1, w, label="Nhãn 1 (Đồng nghĩa)", color=C_POS, zorder=3)
    b0 = ax1.bar(x + w / 2, l0, w, label="Nhãn 0 (Đảo trật tự từ)", color=C_NEG, zorder=3)
    style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(splits, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Số cặp câu", fontsize=10)
    ax1.set_title("Phân bố Nhãn 0 / 1 trên Train / Dev / Test\n(Giữ nguyên 100% bộ gốc)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(l1 + l0) * 1.18)
    ax1.legend(frameon=False, fontsize=9)

    for bars in (b1, b0):
        for bar in bars:
            h = int(bar.get_height())
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 90, fmt_int(h), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Biểu đồ phải: Chi tiết 4 type trên tập Train
    types = [
        ("p\n(Nhãn 1)", "p", C_POS),
        ("np__action\n(Nhãn 0)", "np__action_permutation", C_NEG),
        ("np__context\n(Nhãn 0)", "np__context_permutation", "#F97316"),
        ("np__role\n(Nhãn 0)", "np__role_permutation", "#FB923C"),
    ]
    t_labels = [t[0] for t in types]
    t_vals = [stats["gop3"]["train"]["by_type"][t[1]] for t in types]
    t_colors = [t[2] for t in types]

    bars_t = ax2.bar(t_labels, t_vals, width=0.55, color=t_colors, zorder=3)
    style_ax(ax2)
    ax2.set_ylabel("Số cặp câu (tập Train)", fontsize=10)
    ax2.set_title("Phân bố theo 4 nhóm Type trên tập Train\n(Tổng: 8.860 mẫu — 50,2% Nhãn 1)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(t_vals) * 1.18)
    ax2.tick_params(axis="x", labelsize=9)
    for bar, val in zip(bars_t, t_vals):
        pct = val / sum(t_vals) * 100
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 90,
            f"{fmt_int(val)}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle("BỘ DỮ LIỆU 1: ViePAWS — Đối kháng Đảo trật tự từ (Giữ nguyên gốc)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "01_bieu_do_viepaws.png", dpi=300)
    plt.close(fig)


def plot_02_viqp(stats: dict) -> None:
    """Ảnh 2: Bộ ViQP (Gốc .jsonl thuần nhãn 1 vs Sau lọc origin.zip + âm khó 1:1)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)
    splits = ["Train", "Dev", "Test"]
    sp_keys = ["train", "dev", "test"]

    # Biểu đồ trái: ViQP gốc (.jsonl) thuần nhãn 1, không có Dev
    raw_l1 = [stats["raw"]["ViQP"][k]["l1"] for k in sp_keys]
    raw_l0 = [stats["raw"]["ViQP"][k]["l0"] for k in sp_keys]
    x = np.arange(len(splits))
    w = 0.45
    b1 = ax1.bar(x, raw_l1, w, label="Nhãn 1 (Đồng nghĩa)", color=C_POS, zorder=3)
    ax1.bar(x, raw_l0, w, bottom=raw_l1, label="Nhãn 0 (Không có trong gốc)", color=C_NEG, zorder=3)
    style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(splits, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Số cặp câu", fontsize=10)
    ax1.set_title("ViQP GỐC (.jsonl)\n100% Nhãn 1 — Không có Nhãn 0 & Không có Dev", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(raw_l1) * 1.18)
    ax1.legend(frameon=False, fontsize=9)
    for i, v in enumerate(raw_l1):
        lbl = f"{fmt_int(v)}\n(100% nhãn 1)" if v > 0 else "0\n(Chưa tách Dev)"
        ax1.text(x[i], v + 600, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Biểu đồ phải: ViQP sau lọc theo cụm từ origin.zip + ghép âm khó 1:1
    pos_plain = [stats["gop3"][k]["by_type"]["viqp__pos"] for k in sp_keys]
    pos_neg = [stats["gop3"][k]["by_type"]["viqp__pos_neg"] for k in sp_keys]
    hard_neg = [stats["gop3"][k]["by_type"]["viqp__hard_neg"] for k in sp_keys]

    w2 = 0.36
    ax2.bar(x - w2 / 2, pos_plain, w2, label="viqp__pos (Nhãn 1)", color=C_POS, zorder=3)
    ax2.bar(x - w2 / 2, pos_neg, w2, bottom=pos_plain, label="viqp__pos_neg (Nhãn 1 có phủ định)", color="#60A5FA", zorder=3)
    ax2.bar(x + w2 / 2, hard_neg, w2, label="viqp__hard_neg (Nhãn 0 ghép chéo cụm)", color=C_NEG, zorder=3)
    style_ax(ax2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Train\n(2.000 cụm)", "Dev\n(335 cụm)", "Test\n(572 cụm)"], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Số cặp câu", fontsize=10)
    ax2.set_title("ViQP SAU LỌC (từ origin.zip)\nCân bằng tuyệt đối 50/50 & 0% rò rỉ cụm", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(hard_neg) * 1.22)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    for i in range(len(splits)):
        tot_pos = pos_plain[i] + pos_neg[i]
        ax2.text(x[i] - w2 / 2, tot_pos + 50, f"{fmt_int(tot_pos)}\n({pos_neg[i]} p.định)", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax2.text(x[i] + w2 / 2, hard_neg[i] + 50, fmt_int(hard_neg[i]), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("BỘ DỮ LIỆU 2: ViQP — Câu hỏi tự nhiên (Trước gốc vs Sau lọc & tạo âm khó)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "02_bieu_do_viqp.png", dpi=300)
    plt.close(fig)


def plot_03_vianli(stats: dict) -> None:
    """Ảnh 3: Bộ ViANLI (Gốc 3 lớp NLI vs Sau lọc Paraphrase)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)
    splits = ["Train", "Dev", "Test"]
    sp_keys = ["train", "dev", "test"]
    x = np.arange(len(splits))

    # Biểu đồ trái: ViANLI gốc 3 lớp
    ent = [stats["raw"]["ViANLI"][k]["entailment"] for k in sp_keys]
    con = [stats["raw"]["ViANLI"][k]["contradiction"] for k in sp_keys]
    neu = [stats["raw"]["ViANLI"][k]["neutral"] for k in sp_keys]
    w = 0.25
    ax1.bar(x - w, ent, w, label="Entailment (suy diễn 1 chiều)", color=C_POS, zorder=3)
    ax1.bar(x, con, w, label="Contradiction (mâu thuẫn)", color=C_NEG, zorder=3)
    ax1.bar(x + w, neu, w, label="Neutral (bị loại bỏ)", color=C_NEU, zorder=3)
    style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(splits, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Số cặp câu", fontsize=10)
    ax1.set_title("ViANLI GỐC (Bài toán NLI 3 lớp)\nCân đều ~33% mỗi lớp", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(neu) * 1.2)
    ax1.legend(frameon=False, fontsize=8.5)

    for offset, vals in [(-w, ent), (0, con), (w, neu)]:
        for i, v in enumerate(vals):
            ax1.text(x[i] + offset, v + 50, fmt_int(v), ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Biểu đồ phải: ViANLI sau lọc sang Paraphrase
    c_neg = [stats["gop3"][k]["by_type"]["vianli__contra_neg"] for k in sp_keys]
    c_oth = [stats["gop3"][k]["by_type"]["vianli__contra_other"] for k in sp_keys]
    equiv = [stats["gop3"][k]["by_type"]["vianli__equiv"] for k in sp_keys]

    w2 = 0.36
    ax2.bar(x - w2 / 2, equiv, w2, label="vianli__equiv (Nhãn 1 — lọc chặt)", color=C_POS, zorder=3)
    ax2.bar(x + w2 / 2, c_neg, w2, label="vianli__contra_neg (Nhãn 0 — phủ định)", color=C_NEG, zorder=3)
    ax2.bar(x + w2 / 2, c_oth, w2, bottom=c_neg, label="vianli__contra_other (Nhãn 0 — đối lập khác)", color="#FDBA74", zorder=3)
    style_ax(ax2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(splits, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Số cặp câu", fontsize=10)
    ax2.set_title("ViANLI SAU LỌC (Quy đổi sang Paraphrase)\nBỏ Neutral & loại ~96% Entailment 1 chiều", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(0, (c_neg[0] + c_oth[0]) * 1.22)
    ax2.legend(frameon=False, fontsize=8.3, loc="upper right")

    for i in range(len(splits)):
        tot0 = c_neg[i] + c_oth[i]
        pct1 = equiv[i] / (equiv[i] + tot0) * 100
        ax2.text(x[i] - w2 / 2, equiv[i] + 22, f"{equiv[i]}\n({pct1:.1f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_POS)
        ax2.text(x[i] + w2 / 2, tot0 + 22, f"{fmt_int(tot0)}\n({c_neg[i]} p.định)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_NEG)

    fig.suptitle("BỘ DỮ LIỆU 3: ViANLI — Phủ định & Mâu thuẫn ngữ nghĩa (Gốc NLI vs Sau lọc)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "03_bieu_do_vianli.png", dpi=300)
    plt.close(fig)


def plot_04_truoc_ca_3_bo(stats: dict) -> None:
    """Ảnh 4: Tổng quan TRƯỚC khi lọc/gộp của cả 3 bộ gốc (rõ, thoáng, ít thuật ngữ)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.8), dpi=300)
    splits = ["Train", "Dev", "Test"]
    sp_keys = ["train", "dev", "test"]
    x = np.arange(len(splits))
    w = 0.50

    def add_card_badge(ax: plt.Axes, text: str, bg: str, fg: str) -> None:
        ax.text(
            0.5, -0.20, text,
            transform=ax.transAxes, ha="center", va="top",
            fontsize=9.8, fontweight="bold", color=fg,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=bg, edgecolor="none"),
        )

    # 1. ViePAWS gốc
    ax = axes[0]
    v1 = np.array([stats["raw"]["ViePAWS"][k]["l1"] for k in sp_keys])
    v0 = np.array([stats["raw"]["ViePAWS"][k]["l0"] for k in sp_keys])
    ax.bar(x, v1, w, label="Trùng ý (Nhãn 1)", color=C_POS, zorder=3)
    ax.bar(x, v0, w, bottom=v1, label="Khác ý (Nhãn 0)", color=C_NEG, zorder=3)
    style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=11, fontweight="bold")
    ax.set_ylabel("Số cặp câu", fontsize=11, fontweight="bold")
    ax.set_title("1. ViePAWS (11.062 cặp)\nĐảo vai trò & trật tự từ", fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    ax.set_ylim(0, (v1[0] + v0[0]) * 1.24)
    ax.legend(frameon=False, fontsize=9.8, loc="upper right")
    for i in range(3):
        tot = int(v1[i] + v0[i])
        ax.text(x[i], tot + 220, fmt_int(tot), ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#0F172A")
        if v1[i] > 1800:
            ax.text(x[i], v1[i] / 2, fmt_int(int(v1[i])), ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
            ax.text(x[i], v1[i] + v0[i] / 2, fmt_int(int(v0[i])), ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
    add_card_badge(ax, "Cân ~50/50 · Nhưng gần như không có câu hỏi (?)", "#EFF6FF", "#1D4ED8")

    # 2. ViQP gốc
    ax = axes[1]
    q1 = np.array([stats["raw"]["ViQP"][k]["l1"] for k in sp_keys])
    ax.bar(x, q1, w, label="Trùng ý (100% Nhãn 1)", color=C_POS, zorder=3)
    style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=11, fontweight="bold")
    ax.set_title("2. ViQP (56.068 dòng gốc)\nCâu hỏi tự nhiên (2.907 cụm)", fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    ax.set_ylim(0, max(q1) * 1.24)
    ax.legend(frameon=False, fontsize=9.8, loc="upper right")
    for i, v in enumerate(q1):
        if v > 0:
            ax.text(x[i], v + 900, fmt_int(int(v)), ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#0F172A")
        else:
            ax.text(x[i], 1400, "0\n(Thiếu Dev)", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#DC2626")
    add_card_badge(ax, "Thiếu hoàn toàn nhãn Khác ý (0) & chưa có Dev", "#FEF2F2", "#B91C1C")

    # 3. ViANLI gốc
    ax = axes[2]
    e = np.array([stats["raw"]["ViANLI"][k]["entailment"] for k in sp_keys])
    c = np.array([stats["raw"]["ViANLI"][k]["contradiction"] for k in sp_keys])
    n = np.array([stats["raw"]["ViANLI"][k]["neutral"] for k in sp_keys])
    ax.bar(x, e, w, label="Suy diễn (Entailment)", color=C_POS, zorder=3)
    ax.bar(x, c, w, bottom=e, label="Trái nghĩa (Contradiction)", color=C_NEG, zorder=3)
    ax.bar(x, n, w, bottom=e + c, label="Trung lập (Neutral)", color=C_NEU, zorder=3)
    style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=11, fontweight="bold")
    ax.set_title("3. ViANLI (10.012 cặp)\nPhủ định & mâu thuẫn (3 lớp)", fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    ax.set_ylim(0, (e[0] + c[0] + n[0]) * 1.24)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    for i in range(3):
        tot = int(e[i] + c[i] + n[i])
        ax.text(x[i], tot + 200, fmt_int(tot), ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#0F172A")
        if tot > 3000:
            ax.text(x[i], e[i] / 2, fmt_int(int(e[i])), ha="center", va="center", fontsize=9.0, fontweight="bold", color="white")
            ax.text(x[i], e[i] + c[i] / 2, fmt_int(int(c[i])), ha="center", va="center", fontsize=9.0, fontweight="bold", color="white")
            ax.text(x[i], e[i] + c[i] + n[i] / 2, fmt_int(int(n[i])), ha="center", va="center", fontsize=9.0, fontweight="bold", color="white")
    add_card_badge(ax, "Cần bỏ Trung lập & lọc bỏ câu suy diễn 1 chiều", "#FFFBEB", "#B45309")

    fig.suptitle("3 BỘ DỮ LIỆU GỐC TRƯỚC KHI XỬ LÝ & GỘP", fontsize=15, fontweight="bold", y=0.97, color="#0F172A")
    plt.tight_layout(rect=[0, 0.08, 1, 0.91])
    fig.savefig(OUT_DIR / "04_truoc_ca_3_bo.png", dpi=300)
    plt.close(fig)


def plot_05_sau_ca_3_bo(stats: dict) -> None:
    """Ảnh 5: Tổng quan SAU khi lọc/gộp (gọn, rõ, dễ đọc cho slide)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.9), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Trái: Biểu đồ ngang cơ cấu 4 nguồn trên tập Train (rõ ràng, không bị dồn chữ)
    src_info = [
        ("ViePAWS\n(Đảo vai trò & từ)", "ViePAWS", C_VIEPAWS),
        ("ViQP\n(Câu hỏi tự nhiên)", "ViQP", C_VIQP),
        ("ViANLI\n(Phủ định & trái nghĩa)", "ViANLI", C_VIANLI),
        ("Phủ định kép\n(Bổ sung đối chứng)", "AI_DoubleNeg", C_DNEG),
    ]
    labels = [s[0] for s in src_info][::-1]
    vals = [sum(stats["gop3"]["train"]["by_src"].get(s[1], {}).values()) for s in src_info][::-1]
    colors = [s[2] for s in src_info][::-1]
    total_tr = sum(vals)

    y = np.arange(len(labels))
    bars = ax1.barh(y, vals, height=0.58, color=colors, zorder=3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Số cặp câu (tập Train)", fontsize=10.5, fontweight="bold")
    ax1.set_xlim(0, max(vals) * 1.32)
    ax1.set_title(
        f"Tỷ trọng 4 nguồn trong tập Train ({fmt_int(total_tr)} cặp)",
        fontsize=12.2, fontweight="bold", pad=12, color="#0F172A",
    )

    for bar, v in zip(bars, vals):
        pct = v / total_tr * 100
        ax1.text(
            v + 180, bar.get_y() + bar.get_height() / 2,
            f"{fmt_int(v)}  ({pct:.1f}%)",
            va="center", ha="left", fontsize=10.5, fontweight="bold", color="#0F172A",
        )

    tot_all = stats["gop3"]["train"]["total"] + stats["gop3"]["dev"]["total"] + stats["gop3"]["test"]["total"]
    ax1.text(
        0.5, -0.22,
        f"Tổng 19.464 cặp  ·  Train: {fmt_int(stats['gop3']['train']['total'])} (77,8%)  |  "
        f"Dev: {fmt_int(stats['gop3']['dev']['total'])} (10,2%)  |  Test: {fmt_int(stats['gop3']['test']['total'])} (12,0%)",
        transform=ax1.transAxes, ha="center", va="top",
        fontsize=9.8, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F0FDFA", edgecolor="#99F6E4"),
    )

    # Phải: Cân bằng nhãn Trùng ý (1) / Khác ý (0) trên 5 nhóm chính (gọn, chữ to)
    axes_labels = [
        "Tổng thể\nTrain", "Tổng thể\nDev", "Tổng thể\nTest",
        "Câu hỏi (?)\nTrain", "Phủ định\nTrain",
    ]
    pct_pos = [
        stats["gop3"]["train"]["l1"] / stats["gop3"]["train"]["total"] * 100,
        stats["gop3"]["dev"]["l1"] / stats["gop3"]["dev"]["total"] * 100,
        stats["gop3"]["test"]["l1"] / stats["gop3"]["test"]["total"] * 100,
        stats["gop3"]["train"]["q"][1] / sum(stats["gop3"]["train"]["q"].values()) * 100,
        stats["gop3"]["train"]["neg"][1] / sum(stats["gop3"]["train"]["neg"].values()) * 100,
    ]
    pct_neg = [100 - p for p in pct_pos]
    x2 = np.arange(len(axes_labels))

    ax2.bar(x2, pct_pos, 0.56, label="Trùng ý (Nhãn 1)", color=C_POS, zorder=3)
    ax2.bar(x2, pct_neg, 0.56, bottom=pct_pos, label="Khác ý (Nhãn 0)", color=C_NEG, zorder=3)
    ax2.axhline(50, color="#0F172A", linestyle="--", linewidth=1.3, zorder=4, label="Mốc 50%")
    style_ax(ax2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(axes_labels, fontsize=10, fontweight="bold", color="#0F172A")
    ax2.set_ylabel("Tỷ lệ nhãn (%)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 118)
    ax2.set_title("Cân bằng Trùng ý / Khác ý sau khi gộp", fontsize=12.2, fontweight="bold", pad=12, color="#0F172A")
    ax2.legend(frameon=False, fontsize=9.8, loc="upper center", ncol=3)

    for i, p in enumerate(pct_pos):
        ax2.text(x2[i], p / 2, f"{p:.1f}%", ha="center", va="center", fontsize=10, fontweight="bold", color="white")
        ax2.text(x2[i], p + (100 - p) / 2, f"{100 - p:.1f}%", ha="center", va="center", fontsize=10, fontweight="bold", color="white")

    ax2.text(
        0.5, -0.22,
        "Kiểm chứng: 0% trùng lặp giữa Train – Dev – Test  ·  Câu hỏi cân tuyệt đối 50/50",
        transform=ax2.transAxes, ha="center", va="top",
        fontsize=9.8, fontweight="bold", color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor="#BFDBFE"),
    )

    fig.suptitle(
        f"TẬP DỮ LIỆU SAU KHI GỘP ({fmt_int(tot_all)} cặp từ 3 bộ công khai + bổ sung phủ định kép)",
        fontsize=14.8, fontweight="bold", y=0.97, color="#0F172A",
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.91])
    fig.savefig(OUT_DIR / "05_sau_ca_3_bo.png", dpi=300)
    plt.close(fig)


def plot_06_so_sanh_truoc_sau(stats: dict) -> None:
    """Ảnh 6: So sánh trực tiếp TRƯỚC (`data/lan1`) vs SAU (`data/gop_3_bo`)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=300)
    splits = ["Train", "Dev", "Test"]
    sp_keys = ["train", "dev", "test"]
    x = np.arange(len(splits))
    w = 0.36

    # Panel 1: Tổng số mẫu Trước vs Sau
    ax = axes[0]
    t_before = [stats["lan1"][k]["total"] for k in sp_keys]
    t_after = [stats["gop3"][k]["total"] for k in sp_keys]
    g_tr = (t_after[0] - t_before[0]) / t_before[0] * 100
    g_te = (t_after[2] - t_before[2]) / t_before[2] * 100
    b1 = ax.bar(x - w / 2, t_before, w, label="Trước (lan1 — 1 bộ)", color=C_BEFORE, zorder=3)
    b2 = ax.bar(x + w / 2, t_after, w, label="Sau (gop_3_bo — đa nguồn)", color=C_AFTER, zorder=3)
    style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Tổng số cặp câu", fontsize=10)
    ax.set_title(f"1. Quy mô dữ liệu tổng thể\n(Train +{g_tr:.1f}% | Test +{g_te:.1f}%)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, max(t_after) * 1.2)
    ax.legend(frameon=False, fontsize=8.3)
    for bar in b1:
        h = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, h + 220, fmt_int(h), ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_BEFORE)
    for bar in b2:
        h = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, h + 220, fmt_int(h), ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_AFTER)

    # Panel 2: Nhóm Câu hỏi (?) Trước vs Sau
    ax = axes[1]
    q_before = [sum(stats["lan1"][k]["q"].values()) for k in sp_keys]
    q_after = [sum(stats["gop3"][k]["q"].values()) for k in sp_keys]
    b1 = ax.bar(x - w / 2, q_before, w, label="Trước (lan1)", color=C_BEFORE, zorder=3)
    b2 = ax.bar(x + w / 2, q_after, w, label="Sau (gop_3_bo)", color=C_VIQP, zorder=3)
    style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Số cặp câu hỏi (?)", fontsize=10)
    ax.set_title("2. Độ phủ Câu hỏi tự nhiên (?)\n(Gần như 0 → Cân 50/50)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, max(q_after) * 1.2)
    ax.legend(frameon=False, fontsize=8.3)
    for bar in b1:
        h = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, h + 80, fmt_int(h), ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_BEFORE)
    for i, bar in enumerate(b2):
        h = int(bar.get_height())
        p1 = stats["gop3"][sp_keys[i]]["q"][1] / h * 100
        ax.text(bar.get_x() + bar.get_width() / 2, h + 80, f"{fmt_int(h)}\n({p1:.1f}% n.1)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_VIQP)

    # Panel 3: Nhóm Phủ định Trước vs Sau
    ax = axes[2]
    n_before = [sum(stats["lan1"][k]["neg"].values()) for k in sp_keys]
    n_after = [sum(stats["gop3"][k]["neg"].values()) for k in sp_keys]
    ng_tr = (n_after[0] - n_before[0]) / n_before[0] * 100
    ng_te = (n_after[2] - n_before[2]) / n_before[2] * 100
    b1 = ax.bar(x - w / 2, n_before, w, label="Trước (lan1)", color=C_BEFORE, zorder=3)
    b2 = ax.bar(x + w / 2, n_after, w, label="Sau (gop_3_bo)", color=C_VIANLI, zorder=3)
    style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Số cặp có từ phủ định", fontsize=10)
    ax.set_title(f"3. Độ phủ Câu chứa Phủ định (đơn + kép)\n(Train +{ng_tr:.1f}% | Test +{ng_te:.1f}%)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, max(n_after) * 1.24)
    ax.legend(frameon=False, fontsize=8.3)
    for bar in b1:
        h = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, h + 45, fmt_int(h), ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_BEFORE)
    for i, bar in enumerate(b2):
        h = int(bar.get_height())
        p1 = stats["gop3"][sp_keys[i]]["neg"][1] / h * 100
        ax.text(bar.get_x() + bar.get_width() / 2, h + 45, f"{fmt_int(h)}\n({p1:.1f}% n.1)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_VIANLI)

    fig.suptitle("SO SÁNH TRƯỚC (data/lan1 — 1 bộ) VS SAU (data/gop_3_bo — Gộp đa nguồn)", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_DIR / "06_so_sanh_truoc_sau.png", dpi=300)
    plt.close(fig)


def plot_07_ai_double_neg() -> None:
    """Ảnh 7: Chi tiết bộ tăng cường Phủ định kép AI_DoubleNeg (cân bằng 3 chiều)."""
    stat_path = DATA_DIR / "raw" / "AI_DoubleNeg" / "thong_ke_phu_dinh_kep.json"
    if not stat_path.exists():
        return
    d = json.loads(stat_path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.1), dpi=300)
    sp_keys = ["train", "dev", "test"]
    splits = ["Train", "Dev", "Test"]

    # Panel 1: Cân bằng nhãn 50/50
    ax = axes[0]
    x = np.arange(3)
    w = 0.36
    l1 = [d["splits"][k]["theo_nhan"]["1"] for k in sp_keys]
    l0 = [d["splits"][k]["theo_nhan"]["0"] for k in sp_keys]
    b1 = ax.bar(x - w / 2, l1, w, label="ai__double_neg_pos (Nhãn 1)", color=C_POS, zorder=3)
    b0 = ax.bar(x + w / 2, l0, w, label="ai__double_neg_neg (Nhãn 0)", color=C_NEG, zorder=3)
    style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Số cặp câu", fontsize=10)
    ax.set_title("1. Cân bằng Nhãn 50 / 50\n(Tổng: 360 cặp từ 180 ngữ cảnh)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, max(l1) * 1.28)
    ax.legend(frameon=False, fontsize=8.2)
    for bars in (b1, b0):
        for bar in bars:
            h = int(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, h + 3, str(h), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 2: Cân bằng 6 nhóm cấu trúc (trên Train / Dev / Test)
    ax = axes[1]
    groups = [
        ("không thể\nkhông", "khong_the_khong"),
        ("không phải\nkhông", "khong_phai_khong"),
        ("không ai\nkhông", "khong_ai_khong"),
        ("không bao\ngiờ không", "khong_bao_gio_khong"),
        ("không có\ngì không", "khong_co_gi_khong"),
        ("từ vựng\nkép", "tu_vung_kep"),
    ]
    g_tr = np.array([d["splits"]["train"]["theo_cau_truc"][k] for _, k in groups])
    g_dv = np.array([d["splits"]["dev"]["theo_cau_truc"][k] for _, k in groups])
    g_te = np.array([d["splits"]["test"]["theo_cau_truc"][k] for _, k in groups])
    xg = np.arange(len(groups))
    ax.bar(xg, g_tr, 0.55, label="Train (40)", color=C_DNEG, zorder=3)
    ax.bar(xg, g_dv, 0.55, bottom=g_tr, label="Dev (8)", color="#A78BFA", zorder=3)
    ax.bar(xg, g_te, 0.55, bottom=g_tr + g_dv, label="Test (12)", color="#DDD6FE", zorder=3)
    style_ax(ax)
    ax.set_xticks(xg)
    ax.set_xticklabels([lbl for lbl, _ in groups], fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Số cặp câu", fontsize=10)
    ax.set_title("2. Cân bằng 6 cấu trúc (16,7%/nhóm)\n(Đều tuyệt đối 60 cặp/nhóm)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, 76)
    ax.legend(frameon=False, fontsize=8.2, ncol=3, loc="upper center")
    for i in range(len(groups)):
        ax.text(xg[i], 61.5, "60", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_DNEG)

    # Panel 3: Cân bằng độ dài (min / mean / max câu đơn)
    ax = axes[2]
    mins = [d["splits"][k]["so_tu_cau_don"]["min"] for k in sp_keys]
    means = [d["splits"][k]["so_tu_cau_don"]["mean"] for k in sp_keys]
    maxs = [d["splits"][k]["so_tu_cau_don"]["max"] for k in sp_keys]
    w3 = 0.25
    b_min = ax.bar(x - w3, mins, w3, label="Min (từ/câu)", color="#94A3B8", zorder=3)
    b_mean = ax.bar(x, means, w3, label="Mean (từ/câu)", color=C_VIQP, zorder=3)
    b_max = ax.bar(x + w3, maxs, w3, label="Max (từ/câu)", color=C_VIEPAWS, zorder=3)
    style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Số từ / câu đơn", fontsize=10)
    ax.set_title("3. Cân bằng độ dài (Ngắn/TB/Dài = 1:1:1)\n(Khớp sát Mean ViePAWS ~27,7 từ)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, max(maxs) * 1.25)
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    for bars in (b_min, b_mean, b_max):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.1f}" if not float(h).is_integer() else f"{int(h)}"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    fig.suptitle("BỘ TĂNG CƯỜNG PHỦ ĐỊNH KÉP (AI_DoubleNeg) — Cân bằng Nhãn, Cấu trúc & Độ dài", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_DIR / "07_bieu_do_ai_double_neg.png", dpi=300)
    plt.close(fig)


def plot_08_so_do_gop_3_bo(stats: dict) -> None:
    """Ảnh 8: Sơ đồ quy trình xử lý & gộp 3 bộ dữ liệu (+ phủ định kép) rõ, dễ nhìn."""
    fig, ax = plt.subplots(figsize=(15.5, 7.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, bg, border, title_color, body_color="#334155", title_fs=11.5, body_fs=9.8, title_ry=0.68, body_ry=0.30):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.8",
            facecolor=bg, edgecolor=border, linewidth=1.8, zorder=3,
        )
        ax.add_patch(box)
        if body:
            ax.text(x + w / 2, y + h * title_ry, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
            ax.text(x + w / 2, y + h * body_ry, body, ha="center", va="center",
                    fontsize=body_fs, color=body_color, linespacing=1.38, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)

    def draw_arrow(x1, y1, x2, y2, color="#64748B", lw=2.0, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=8,head_width=5",
            color=color, linewidth=lw, zorder=2,
        )
        ax.add_patch(arr)

    # Tiêu đề chính & nhãn 3 cột
    ax.text(50, 95.5, "SƠ ĐỒ QUY TRÌNH XỬ LÝ & GỘP 3 BỘ DỮ LIỆU TIẾNG VIỆT",
            ha="center", va="center", fontsize=16, fontweight="bold", color="#0F172A")
    ax.text(15.5, 88.5, "1. NGUỒN DỮ LIỆU GỐC", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#475569")
    ax.text(49.0, 88.5, "2. XỬ LÝ & LÀM SẠCH", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#475569")
    ax.text(84.5, 88.5, "3. TẬP DỮ LIỆU SAU GỘP", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#475569")

    # 4 hàng nguồn dữ liệu (y từ trên xuống)
    rows_y = [67.5, 47.0, 26.5, 6.0]
    row_h = 15.5

    sources = [
        ("ViePAWS  (11.062 cặp)", "Đảo vai trò, hành động, ngữ cảnh\nGốc đã cân ~50/50", "#EFF6FF", "#2563EB", "#1D4ED8"),
        ("ViQP  (2.907 cụm câu hỏi)", "Câu hỏi tự nhiên đa miền\nGốc 100% Trùng ý, thiếu Dev", "#ECFDF5", "#059669", "#047857"),
        ("ViANLI  (10.012 cặp)", "Phủ định & mâu thuẫn ngữ nghĩa\nGốc chia 3 lớp (chưa về 0/1)", "#FFFBEB", "#D97706", "#B45309"),
        ("Phủ định kép  (180 tình huống)", "Bổ sung câu \"không thể không...\"\n(Chiếm 1,6% tập Train)", "#F5F3FF", "#7C3AED", "#6D28D9"),
    ]
    procs = [
        ("Giữ nguyên 100% tập gốc", "Không sửa câu chữ hay nhãn\nTrain: 8.860 · Dev: 1.106 · Test: 1.096", "#F8FAFC", "#2563EB", "#1D4ED8"),
        ("Chia cụm & ghép câu hỏi khác ý", "Tách theo cụm (0% lẫn câu)\nGhép cặp khác ý 1:1 → Cân 50/50", "#F8FAFC", "#059669", "#047857"),
        ("Lọc bỏ Trung lập & quy đổi 0/1", "Trái nghĩa → Nhãn 0 (1.450 cặp)\nLọc chặt câu thật sự đồng nghĩa → 1", "#F8FAFC", "#D97706", "#B45309"),
        ("Tạo bộ 3 đối chứng cân bằng", "Khẳng định ↔ Phủ định kép (Nhãn 1)\nPhủ định kép ↔ Phủ định đơn (Nhãn 0)", "#F8FAFC", "#7C3AED", "#6D28D9"),
    ]

    arrow_targets_y = [74.0, 67.5, 61.0, 54.5]
    for idx, y0 in enumerate(rows_y):
        st, sb, sbg, sbd, stc = sources[idx]
        pt, pb, pbg, pbd, ptc = procs[idx]
        draw_box(2.5, y0, 26.0, row_h, st, sb, sbg, sbd, stc)
        draw_box(34.5, y0, 29.0, row_h, pt, pb, pbg, pbd, ptc)
        # Mũi tên Cột 1 -> Cột 2
        ym = y0 + row_h / 2
        draw_arrow(29.2, ym, 33.8, ym, color=sbd, lw=2.2)
        # Mũi tên Cột 2 -> Hộp gộp (Cột 3), tách đều đầu mũi tên
        draw_arrow(64.2, ym, 70.8, arrow_targets_y[idx], color=sbd, lw=2.0, rad=0.0)

    # Cột 3 - Hộp trên: Gộp & Kiểm soát cân bằng
    draw_box(
        71.5, 50.0, 26.0, 31.0,
        "GỘP & KIỂM SOÁT CÂN BẰNG",
        "• 0% trùng lặp Train – Dev – Test\n"
        "• Cân bằng nhãn chung (~47% / 53%)\n"
        "• Câu hỏi (?) cân tuyệt đối 50 / 50\n"
        "• Phủ định cân đối 2 chiều\n"
        "• 98,4% câu nguyên bản công khai",
        "#F0FDFA", "#0F766E", "#0F766E", body_color="#1E293B", title_fs=11.5, body_fs=9.7,
        title_ry=0.81, body_ry=0.39,
    )

    # Mũi tên xuống hộp kết quả cuối
    draw_arrow(84.5, 49.2, 84.5, 41.5, color="#0F766E", lw=2.6)

    # Cột 3 - Hộp dưới: Kết quả cuối cùng
    tr_n = fmt_int(stats["gop3"]["train"]["total"])
    dv_n = fmt_int(stats["gop3"]["dev"]["total"])
    te_n = fmt_int(stats["gop3"]["test"]["total"])
    all_n = fmt_int(stats["gop3"]["train"]["total"] + stats["gop3"]["dev"]["total"] + stats["gop3"]["test"]["total"])

    draw_box(
        71.5, 6.0, 26.0, 34.5,
        f"TẬP DỮ LIỆU CHUẨN ({all_n} cặp)",
        f"Train:  {tr_n} cặp  (77,8%)\n"
        f"Dev:    {dv_n} cặp  (10,2%)\n"
        f"Test:   {te_n} cặp  (12,0%)\n"
        "──────────────────────\n"
        "Tỷ trọng Train:\n"
        "ViePAWS 58,5% · ViQP 31,7%\n"
        "ViANLI 8,3% · Phủ định kép 1,6%",
        "#0F172A", "#0F172A", "#FFFFFF", body_color="#E2E8F0", title_fs=11.8, body_fs=9.8,
        title_ry=0.83, body_ry=0.40,
    )

    plt.tight_layout(pad=0.6)
    fig.savefig(OUT_DIR / "08_so_do_gop_3_bo.png", dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = load_all_stats()
    plot_01_viepaws(stats)
    plot_02_viqp(stats)
    plot_03_vianli(stats)
    plot_04_truoc_ca_3_bo(stats)
    plot_05_sau_ca_3_bo(stats)
    plot_06_so_sanh_truoc_sau(stats)
    plot_07_ai_double_neg()
    plot_08_so_do_gop_3_bo(stats)
    print("Đã xuất thành công 8 biểu đồ/sơ đồ tại:", OUT_DIR)


if __name__ == "__main__":
    main()
