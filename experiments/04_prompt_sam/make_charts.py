"""SAM D2 / H3 / H4 özet grafikleri (results/ altındaki CSV'lerden; model gerekmez).

Kullanım (depo kökünden):
    python experiments/04_prompt_sam/make_charts.py
Çıktı: reports/figures/sam_charts/*.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, median
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROMPTS = ["1_point", "3_points", "box"]
LABELS = {"1_point": "1 nokta", "3_points": "3 nokta", "box": "Kutu"}
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load(results_dir: Path, split: str) -> Dict[str, List[Dict[str, str]]]:
    out = {}
    for p in PROMPTS:
        path = results_dir / f"04_sam__D2_{p}__{split}_per_instance.csv"
        with path.open(encoding="utf-8") as f:
            out[p] = list(csv.DictReader(f))
    return out


def _style(ax, ylabel: str, ymax: float = 1.0) -> None:
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _bar_labels(ax, bars, fmt="{:.2f}") -> None:
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                fmt.format(b.get_height()), ha="center", va="bottom", color=TEXT, fontsize=10)


def chart_d2(data, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = [LABELS[p] for p in PROMPTS]
    m = [mean(float(r["iou"]) for r in data[p]) for p in PROMPTS]
    ok = [mean(float(r["iou"]) >= 0.5 for r in data[p]) for p in PROMPTS]
    b = axes[0].bar(x, m, color=BLUE, width=0.55)
    _bar_labels(axes[0], b)
    _style(axes[0], "Ortalama IoU")
    axes[0].set_title("Ortalama IoU (yüksek = iyi)", fontsize=11)
    b = axes[1].bar(x, ok, color=BLUE, width=0.55)
    _bar_labels(axes[1], b, "{:.0%}")
    _style(axes[1], "Yaya oranı", ymax=1.12)
    axes[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[1].set_title("IoU ≥ 0,5 olan yayaların oranı", fontsize=11)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    n = len(data[PROMPTS[0]])
    fig.suptitle(f"D2 – SAM istem türü karşılaştırması (kontrol kümesi, {n} yaya)", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "d2_istem_karsilastirma.png", dpi=150)
    plt.close(fig)


def chart_overlap(data, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    w = 0.36
    xs = range(len(PROMPTS))
    solo = [mean(float(r["iou"]) for r in data[p] if r["in_overlap_pair"] == "0") for p in PROMPTS]
    ovl = [mean(float(r["iou"]) for r in data[p] if r["in_overlap_pair"] == "1") for p in PROMPTS]
    n_ovl = sum(r["in_overlap_pair"] == "1" for r in data[PROMPTS[0]])
    n_solo = len(data[PROMPTS[0]]) - n_ovl
    b1 = ax.bar([i - w / 2 - 0.01 for i in xs], solo, w, color=BLUE, label=f"Örtüşmeyen yaya (n={n_solo})")
    b2 = ax.bar([i + w / 2 + 0.01 for i in xs], ovl, w, color=ORANGE, label=f"Örtüşen çiftteki yaya (n={n_ovl})")
    _bar_labels(ax, b1)
    _bar_labels(ax, b2)
    ax.set_xticks(list(xs), [LABELS[p] for p in PROMPTS])
    _style(ax, "Ortalama IoU")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("H4 – Örtüşen yayalarda SAM IoU'su düşüyor", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "h4_ortusme_etkisi.png", dpi=150)
    plt.close(fig)


def chart_distribution(data, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    bins = [i / 20 for i in range(21)]
    for ax, p in zip(axes, PROMPTS):
        ious = [float(r["iou"]) for r in data[p]]
        ax.hist(ious, bins=bins, color=BLUE, edgecolor="white", linewidth=1.5)
        ax.axvline(median(ious), color=TEXT, lw=1.2, ls="--")
        ax.set_title(f"{LABELS[p]}  (kesikli çizgi = medyan {median(ious):.2f})", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_xlabel("IoU")
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Yaya sayısı")
    fig.suptitle("H3 – Yaya başına IoU dağılımı", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "h3_iou_dagilimi.png", dpi=150)
    plt.close(fig)


def chart_area(data, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    med = [median(int(r["pred_area"]) / int(r["gt_area"]) for r in data[p]) for p in PROMPTS]
    b = ax.bar([LABELS[p] for p in PROMPTS], med, color=BLUE, width=0.55)
    for bar in b:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 0.04,
                f"{bar.get_height():.2f}", ha="center", va="top", color="white", fontsize=11)
    ax.axhline(1.0, color=TEXT2, lw=1, ls="--")
    ax.text(-0.3, 1.02, "gerçek alan = 1,0", color=TEXT2, fontsize=9, va="bottom", ha="left")
    _style(ax, "Boyanan alan / gerçek alan (medyan)", ymax=max(1.25, max(med) * 1.15))
    ax.set_title("H3 – Tek noktada SAM yayanın yalnızca bir parçasını boyuyor", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "h3_alan_orani.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="control")
    ap.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "reports" / "figures" / "sam_charts"))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = load(Path(a.results_dir), a.split)
    chart_d2(data, out)
    chart_overlap(data, out)
    chart_distribution(data, out)
    chart_area(data, out)
    print(f"Grafikler -> {out}")


if __name__ == "__main__":
    main()
