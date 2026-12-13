"""Generate verification & presentation figures for Penn-Fudan samples and overlaps."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import PennFudanDataset


PALETTE = [
    (230, 57, 70),
    (42, 157, 143),
    (233, 196, 106),
    (69, 123, 157),
    (244, 162, 97),
    (168, 85, 247),
    (16, 185, 129),
    (236, 72, 153),
]


def colorize_instance_mask(instance_mask: np.ndarray) -> np.ndarray:
    """Map each pedestrian ID (1..K) to a distinct RGB color."""
    h, w = instance_mask.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    for inst_id in np.unique(instance_mask):
        if inst_id == 0:
            continue
        color = PALETTE[(int(inst_id) - 1) % len(PALETTE)]
        canvas[instance_mask == inst_id] = color
    return canvas


def plot_sample_overview(samples: List[dict], out_path: Path) -> None:
    """Save a 4-row grid showing RGB, colored instance masks + boxes, and semantic mask."""
    fig, axes = plt.subplots(len(samples), 3, figsize=(13, 3.6 * len(samples)))
    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, sample in enumerate(samples):
        img = np.array(sample["image"])
        inst_mask = sample["raw_instance_mask"]
        sem_mask = sample["semantic_mask"]
        boxes = sample["boxes"]
        inst_ids = sample["instance_ids"]

        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"{sample['image_id']} (RGB)", fontsize=10)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(colorize_instance_mask(inst_mask))
        for inst_id, box in zip(inst_ids, boxes):
            x1, y1, x2, y2 = box
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor="white", facecolor="none"
            )
            axes[row, 1].add_patch(rect)
            axes[row, 1].text(
                x1 + 3,
                max(y1 - 4, 12),
                f"ID {inst_id}",
                color="white",
                fontsize=8,
                bbox={"facecolor": "black", "alpha": 0.65, "pad": 1.5},
            )
        axes[row, 1].set_title(f"Örnek Maskesi ({len(inst_ids)} yaya)", fontsize=10)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(sem_mask, cmap="gray")
        bg_pct = (1.0 - float(np.mean(sem_mask))) * 100.0
        axes[row, 2].set_title(f"Semantik Birleşim (Arka plan: %{bg_pct:.1f})", fontsize=10)
        axes[row, 2].axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_overlapping_examples(control_ds: PennFudanDataset, out_path: Path, max_examples: int = 4) -> None:
    """Plot control-split images containing overlapping pedestrian box pairs (IoU > 0.2)."""
    overlap_samples = []
    for idx in range(len(control_ds)):
        sample = control_ds[idx]
        if sample["overlapping_pairs"]:
            max_iou = max(pair[2] for pair in sample["overlapping_pairs"])
            overlap_samples.append((max_iou, sample))

    overlap_samples.sort(key=lambda item: item[0], reverse=True)
    chosen = [item[1] for item in overlap_samples[:max_examples]]

    fig, axes = plt.subplots(len(chosen), 2, figsize=(11, 3.8 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, sample in enumerate(chosen):
        img = np.array(sample["image"])
        inst_mask = sample["raw_instance_mask"]
        boxes = sample["boxes"]
        inst_ids = sample["instance_ids"]
        pairs = sample["overlapping_pairs"]

        axes[row, 0].imshow(img)
        for inst_id, box in zip(inst_ids, boxes):
            x1, y1, x2, y2 = box
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor="#00ff88", facecolor="none"
            )
            axes[row, 0].add_patch(rect)
            axes[row, 0].text(
                x1 + 3,
                max(y1 - 4, 12),
                f"ID {inst_id}",
                color="yellow",
                fontsize=8,
                bbox={"facecolor": "black", "alpha": 0.65, "pad": 1.5},
            )
        pair_desc = ", ".join(f"({a}-{b}): IoU={iou:.2f}" for a, b, iou in pairs)
        axes[row, 0].set_title(f"{sample['image_id']} | {pair_desc}", fontsize=9.5)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(colorize_instance_mask(inst_mask))
        axes[row, 1].set_title("Gerçek Örnek Maskesi (Ayrı Kimlikler)", fontsize=9.5)
        axes[row, 1].axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    dev_ds = PennFudanDataset(split="dev")
    ctrl_ds = PennFudanDataset(split="control")

    # Pick 2 FudanPed + 2 PennPed examples across dev and control
    chosen_samples = []
    for ds, prefix in [(dev_ds, "FudanPed"), (dev_ds, "PennPed"), (ctrl_ds, "FudanPed"), (ctrl_ds, "PennPed")]:
        for i in range(len(ds)):
            s = ds[i]
            if str(s["image_id"]).startswith(prefix) and len(s["instance_ids"]) >= 2:
                chosen_samples.append(s)
                break

    plot_sample_overview(chosen_samples, figures_dir / "sample_overview.png")
    plot_overlapping_examples(ctrl_ds, figures_dir / "overlapping_pedestrians.png")
    print("Generated verification figures in reports/figures/")


if __name__ == "__main__":
    main()
