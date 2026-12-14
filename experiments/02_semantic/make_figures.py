"""2. Kişi - Sunum görselleri. Yalnızca run_semantic.py'nin kaydettiği sonuçları okur.

Kullanım (depo kökünden, run_semantic.py'den sonra):
    python experiments/02_semantic/make_figures.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src import PennFudanDataset, load_config  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
HERE = Path(__file__).resolve().parent
MASKS = {
    "fcn_resnet50": HERE / "outputs" / "D4_fcn_resnet50_masks_control",
    "deeplabv3_resnet50": HERE / "outputs" / "baseline_masks_control",
    "lraspp_mobilenet_v3_large": HERE / "outputs" / "D4_lraspp_mobilenet_v3_large_masks_control",
}
FIGS = HERE / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MODEL_LABELS = {
    "fcn_resnet50": "FCN-ResNet50",
    "deeplabv3_resnet50": "DeepLabV3-ResNet50",
    "lraspp_mobilenet_v3_large": "LRASPP-MobileNetV3",
}
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "xtick.color": INK,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.axisbelow": True,
    }
)


def summary(experiment_id: str) -> Dict[str, Any]:
    return json.loads((RESULTS / f"02_semantic__{experiment_id}__control.json").read_text(encoding="utf-8"))


def rows(experiment_id: str) -> List[Dict[str, str]]:
    with (RESULTS / f"02_semantic__{experiment_id}__control_per_image.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tr(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def bars(ax: plt.Axes, x: np.ndarray, values: List[float], color: str, width: float, digits: int = 3, **kw: Any) -> None:
    ax.bar(x, values, width=width, color=color, edgecolor="white", linewidth=1.5, **kw)
    for xi, v in zip(x, values):
        ax.annotate(tr(v, digits), (xi, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9.5)


def finish(fig: plt.Figure, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        if ax.axison:
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    fig.savefig(FIGS / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("figures/" + name)


def fig_h2() -> None:
    m, data = summary("baseline")["metrics"], rows("baseline")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"wspace": 0.22})
    x = np.arange(3)
    bars(a, x - 0.19, [m["all_background_pixel_accuracy"], 0.0, 0.0], ORANGE, 0.36, label="Her piksele 'arka plan' de")
    bars(a, x + 0.19, [m["mean_pixel_accuracy"], m["mean_iou"], m["mean_dice"]], BLUE, 0.36, label="DeepLabV3-ResNet50")
    a.set_xticks(x, ["Piksel doğruluğu", "IoU", "Dice"])
    a.set_ylim(0, 1.28)
    a.set_yticks(np.arange(0, 1.01, 0.25))
    a.yaxis.grid(True, color=GRID)
    a.legend(frameon=False, loc="upper right", fontsize=10)
    a.set_title("Ölçüte göre iki yöntem (ortalama)")

    iou = np.array([float(r["iou"]) for r in data])
    acc = np.array([float(r["pixel_accuracy"]) for r in data])
    b.scatter(iou, acc, s=42, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.8)
    b.set_xlim(0, 1.02)
    b.set_ylim(0, 1.02)
    b.grid(True, color=GRID)
    b.set_xlabel("IoU (yaya)")
    b.set_ylabel("Piksel doğruluğu")
    b.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    b.set_title("Görüntü başına (120 kontrol görüntüsü)")
    finish(fig, "h2_piksel_dogrulugu_vs_iou.png")


def fig_d3() -> None:
    edges = load_config()["experiments"]["D3_semantic_long_edges"]
    ms = [summary(f"D3_long{e}")["metrics"] for e in edges]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"wspace": 0.25})
    x = np.arange(len(edges))
    bars(a, x, [m["mean_iou"] for m in ms], BLUE, 0.5)
    a.set_ylim(0, 1)
    a.set_title("Ortalama yaya IoU")
    bars(b, x, [m["mean_forward_ms"] for m in ms], BLUE, 0.5, digits=1)
    b.margins(y=0.12)
    b.set_title("Model süresi (ms / görüntü)")
    for ax in (a, b):
        ax.set_xticks(x, [str(e) for e in edges])
        ax.set_xlabel("Giriş uzun kenarı (piksel)")
        ax.yaxis.grid(True, color=GRID)
    finish(fig, "d3_cozunurluk.png")


def fig_d4() -> None:
    names = load_config()["experiments"]["D4_semantic_models"]
    ms = [summary(f"D4_{n}")["metrics"] for n in names]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.18})
    x = np.arange(len(names))
    for off, key, color, label in (
        (-0.27, "mean_iou", BLUE, "IoU"),
        (0.0, "mean_dice", ORANGE, "Dice"),
        (0.27, "mean_pixel_accuracy", AQUA, "Piksel doğruluğu"),
    ):
        bars(a, x + off, [m[key] for m in ms], color, 0.26, label=label)
    a.set_ylim(0, 1.2)
    a.set_yticks(np.arange(0, 1.01, 0.25))
    a.legend(frameon=False, ncol=3, loc="upper left", fontsize=10)
    a.set_title("Başarı (120 kontrol görüntüsü)")
    bars(b, x, [m["mean_forward_ms"] for m in ms], BLUE, 0.5, digits=1)
    b.margins(y=0.12)
    b.set_title("Model süresi (ms / görüntü)")
    labels = [MODEL_LABELS[n].replace("-", "-\n") for n in names]
    for ax in (a, b):
        ax.set_xticks(x, labels)
        ax.yaxis.grid(True, color=GRID)
    finish(fig, "d4_modeller.png")


def rgb(hex_color: str) -> np.ndarray:
    return np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)


def overlay(image: np.ndarray, parts: List[tuple]) -> np.ndarray:
    out = image.astype(float) * 0.6 + 255 * 0.15
    for mask, color in parts:
        out[mask] = 0.35 * image[mask] + 0.65 * rgb(color)
    return out.clip(0, 255).astype(np.uint8)


def load_mask(model: str, image_id: str) -> np.ndarray:
    return np.array(Image.open(MASKS[model] / f"{image_id}.png"), dtype=bool)


def error_overlay(img: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return overlay(img, [(pred & gt, AQUA), (pred & ~gt, ORANGE), (~pred & gt, BLUE)])


def add_legend(fig: plt.Figure) -> None:
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (AQUA, ORANGE, BLUE)]
    fig.legend(handles, ["Doğru yaya pikseli", "Fazladan (FP)", "Kaçırılan (FN)"], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))


def fig_model_masks() -> None:
    """Same image, three models. Images are picked by rule, not by eye (see row titles)."""
    names = load_config()["experiments"]["D4_semantic_models"]
    iou = {n: {r["image_id"]: float(r["iou"]) for r in rows(f"D4_{n}")} for n in names}
    deeplab, lraspp = iou["deeplabv3_resnet50"], iou["lraspp_mobilenet_v3_large"]
    ranked = sorted(deeplab, key=deeplab.get)
    gap = sorted(deeplab, key=lambda i: deeplab[i] - lraspp[i])
    picks = (
        (ranked[len(ranked) // 2], "ortanca DeepLabV3 IoU'su"),
        (gap[-1], "LRASPP'nin en çok geride kaldığı"),
        (gap[0], "LRASPP'nin en çok önde olduğu"),
    )
    ds = PennFudanDataset(split="control")
    fig, axes = plt.subplots(len(picks), 4, figsize=(16, 3.9 * len(picks)))
    for row, (image_id, why) in enumerate(picks):
        s = ds[ds.image_ids.index(image_id)]
        img, gt = np.array(s["image"]), s["semantic_mask"]
        panels = [(overlay(img, [(gt, AQUA)]), f"{image_id} - gerçek maske\n({why})")]
        for n in names:
            label = f"{MODEL_LABELS[n]}\nIoU={tr(iou[n][image_id])}"
            panels.append((error_overlay(img, load_mask(n, image_id), gt), label))
        for ax, (panel, text) in zip(axes[row], panels):
            ax.imshow(panel)
            ax.set_title(text, fontsize=10, fontweight="normal")
            ax.axis("off")
    add_legend(fig)
    finish(fig, "d4_maske_karsilastirma.png")


def grid(ids: List[str], titles: List[str], name: str) -> None:
    ds = PennFudanDataset(split="control")
    fig, axes = plt.subplots(len(ids), 3, figsize=(12, 3.5 * len(ids)), squeeze=False)
    for row, (image_id, title) in enumerate(zip(ids, titles)):
        s = ds[ds.image_ids.index(image_id)]
        img, gt = np.array(s["image"]), s["semantic_mask"]
        pred = load_mask("deeplabv3_resnet50", image_id)
        panels = (
            (img, title),
            (overlay(img, [(gt, AQUA)]), "Gerçek maske"),
            (error_overlay(img, pred, gt), "Tahmin ve hatalar"),
        )
        for ax, (panel, text) in zip(axes[row], panels):
            ax.imshow(panel)
            ax.set_title(text, fontsize=10, fontweight="normal")
            ax.axis("off")
    add_legend(fig)
    finish(fig, name)


def main() -> None:
    fig_h2()
    fig_d3()
    fig_d4()
    fig_model_masks()
    ranked = sorted(rows("baseline"), key=lambda r: float(r["iou"]))
    worst, best = ranked[:3], ranked[::-1][:3]
    for group, name in ((best, "basarili_ornekler.png"), (worst, "basarisiz_ornekler.png")):
        titles = [
            f"{r['image_id']}  IoU={tr(float(r['iou']))}  piksel doğr.={tr(float(r['pixel_accuracy']))}" for r in group
        ]
        grid([r["image_id"] for r in group], titles, name)
    pairs = sorted(rows("baseline_overlap_pairs"), key=lambda r: -float(r["gt_box_iou"]))[:3]
    titles = [
        f"{p['image_id']}  yaya {p['id_a']}-{p['id_b']}  kutu IoU={tr(float(p['gt_box_iou']), 2)}" for p in pairs
    ]
    grid([p["image_id"] for p in pairs], titles, "ortusen_yayalar.png")


if __name__ == "__main__":
    main()
