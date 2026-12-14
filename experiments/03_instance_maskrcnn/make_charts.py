"""Mask R-CNN özet grafikleri (results/ altındaki JSON ve CSV'lerden; model gerekmez).

Kullanım (depo kökünden):
    python experiments/03_instance_maskrcnn/make_charts.py
Çıktı: reports/figures/maskrcnn_charts/*.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = PROJECT_ROOT / "reports" / "figures" / "maskrcnn_charts"

# Renk ve yazı biçimi SAM grafikleriyle (04_prompt_sam/make_charts.py) aynıdır.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
})


def summary(exp: str, split: str = "control") -> Dict[str, Dict]:
    return json.loads((RESULTS_DIR / f"03_instance__{exp}__{split}.json").read_text(encoding="utf-8"))


def read_csv(name: str) -> List[Dict[str, str]]:
    with (RESULTS_DIR / f"03_instance__{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _style(ax, ylabel: str, ymax: float) -> None:
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _labels(ax, bars, fmt: str) -> None:
    pad = ax.get_ylim()[1] * 0.012
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + pad, fmt.format(b.get_height()),
                ha="center", va="bottom", color=TEXT, fontsize=10)


def _pairs(ax, groups, first, second, names, fmt, ylabel, ymax) -> None:
    """Yan yana iki seri (mavi, turuncu)."""
    w, xs = 0.34, range(len(groups))
    b1 = ax.bar([x - w / 2 - 0.01 for x in xs], first, w, color=BLUE, label=names[0])
    b2 = ax.bar([x + w / 2 + 0.01 for x in xs], second, w, color=ORANGE, label=names[1])
    ax.set_xticks(list(xs), groups)
    _style(ax, ylabel, ymax)
    _labels(ax, b1, fmt)
    _labels(ax, b2, fmt)


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, dpi=150)
    plt.close(fig)


def chart_score_selection() -> None:
    rows = [r for r in read_csv("score_selection__dev_per_threshold") if r["candidate"] == "1"]
    x = [float(r["score_threshold"]) for r in rows]
    sel = summary("score_selection", "dev")["metrics"]
    s = sel["selected_score_threshold"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(x, [float(r["f1"]) for r in rows], color=BLUE, lw=2)
    axes[0].plot([s], [sel["f1"]], "o", ms=9, color=BLUE, mec="white", mew=1.5)
    axes[0].annotate(f"seçilen eşik {s}\nF1 = {sel['f1']:.3f}", (s, sel["f1"]), (0.56, 0.93),
                     color=TEXT, fontsize=10, va="center")
    _style(axes[0], "F1", 1.05)
    axes[0].set_title("F1 (yüksek = iyi)", fontsize=11)

    axes[1].plot(x, [int(r["fp"]) for r in rows], color=BLUE, lw=2, label="FP (yanlış pozitif)")
    axes[1].plot(x, [int(r["fn"]) for r in rows], color=ORANGE, lw=2, label="FN (yanlış negatif)")
    _style(axes[1], "Adet", 480)
    axes[1].set_title("FP ve FN sayısı", fontsize=11)
    axes[1].legend(frameon=False, fontsize=10)
    for ax in axes:
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("Skor eşiği")
    fig.suptitle("Skor eşiğinin seçimi (geliştirme kümesi, 50 görüntü, 114 yaya)", color=TEXT)
    _save(fig, "skor_esigi_secimi.png")


def chart_d1() -> None:
    ts = [0.3, 0.5, 0.7]
    m = [summary(f"D1_mask{t}")["metrics"] for t in ts]
    area = []
    for t in ts:
        rows = [r for r in read_csv(f"D1_mask{t}__control_per_instance") if r["matched"] == "1"]
        area.append(median(int(r["pred_area"]) / int(r["gt_area"]) for r in rows))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.5, 1]})
    _pairs(axes[0], [str(t) for t in ts], [x["mean_iou"] for x in m], [x["mean_dice"] for x in m],
           ("IoU", "Dice"), "{:.3f}", "Ortalama", 1.12)
    axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].legend(frameon=False, ncols=2, loc="upper left", fontsize=10)
    axes[0].set_title(f"Ortalama IoU ve Dice ({m[0]['num_instances']} yaya)", fontsize=11)

    b = axes[1].bar([str(t) for t in ts], area, 0.5, color=BLUE)
    _style(axes[1], "Tahmin / gerçek alan (medyan)", 1.35)
    for bar in b:
        axes[1].text(bar.get_x() + bar.get_width() / 2, 0.82, f"{bar.get_height():.2f}",
                     ha="center", va="top", color="white", fontsize=11)
    axes[1].axhline(1.0, color=TEXT2, lw=1, ls="--")
    axes[1].set_title("Maske büyüklüğü (kesikli çizgi = gerçek alan)", fontsize=11)
    for ax in axes:
        ax.set_xlabel("Maske ikili eşiği")
    fig.suptitle("D1 – Maske ikili eşiği (kontrol kümesi, skor eşiği 0.99 sabit)", color=TEXT)
    _save(fig, "d1_maske_esigi.png")


def chart_d5() -> None:
    m = [summary(f"D5_score{t}")["metrics"] for t in (0.3, 0.5, 0.8)] + [summary("baseline")["metrics"]]
    sel = summary("baseline")["params"]["score_threshold"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    _pairs(ax, ["0.3", "0.5", "0.8", f"{sel}\n(geliştirmede seçilen)"], [x["fp"] for x in m], [x["fn"] for x in m],
           ("FP (yanlış pozitif)", "FN (yanlış negatif)"), "{:.0f}", "Adet", 500)
    ax.set_xlabel("Skor eşiği")
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    ax.set_title("D5 – Skor eşiği (kontrol kümesi, 309 yaya, maske eşiği 0.5 sabit)", fontsize=12)
    _save(fig, "d5_skor_esigi.png")


def chart_overlap() -> None:
    runs = [summary("baseline"), summary("D5_score0.5")]
    o = [r["overlap_metrics"] for r in runs]
    n_ov = o[0]["num_overlap_instances"]
    n_solo = runs[0]["metrics"]["num_instances"] - n_ov
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    _pairs(ax, [f"skor eşiği {r['params']['score_threshold']}" for r in runs],
           [x["mean_iou_non_overlap"] for x in o], [x["mean_iou_overlap"] for x in o],
           (f"Örtüşmeyen yaya (n={n_solo})", f"Örtüşen çiftteki yaya (n={n_ov})"),
           "{:.3f}", "Ortalama IoU", 1.15)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(frameon=False, ncols=2, loc="upper left", fontsize=10)
    ax.set_title("H4 – Örtüşen yayalardaki kaybın çoğu skor eşiğinden geliyor", fontsize=12)
    _save(fig, "h4_ortusme_etkisi.png")


def chart_distribution() -> None:
    ious = [float(r["iou"]) for r in read_csv("baseline__control_per_instance")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(ious, bins=[i / 20 for i in range(21)], color=BLUE, edgecolor="white", linewidth=1.5)
    ax.axvline(median(ious), color=TEXT, lw=1.2, ls="--")
    ax.set_xlim(0, 1)
    _style(ax, "Yaya sayısı", ax.get_ylim()[1])
    ax.set_xlabel("Yaya başına en iyi IoU")
    ax.set_title(f"Yaya başına IoU dağılımı (kontrol, {len(ious)} yaya; kesikli çizgi = medyan {median(ious):.2f})",
                 fontsize=11)
    _save(fig, "iou_dagilimi.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chart_score_selection()
    chart_d1()
    chart_d5()
    chart_overlap()
    chart_distribution()
    print(f"Grafikler -> {OUT_DIR}")


if __name__ == "__main__":
    main()
