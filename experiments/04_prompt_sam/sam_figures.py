"""H4 ve H3 için SAM görselleri (örtüşen çiftler ve en kötü örnekler)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

COLOR_A = np.array([230, 57, 70], dtype=np.float32)    # kırmızı: çiftin 1. yayası
COLOR_B = np.array([29, 120, 214], dtype=np.float32)   # mavi:    çiftin 2. yayası
COLOR_GT = np.array([46, 160, 67], dtype=np.float32)   # yeşil:   hedef gerçek maske
COLOR_OTHER = np.array([150, 150, 150], dtype=np.float32)


def _overlay(img: np.ndarray, masks_colors: Sequence[Tuple[np.ndarray, np.ndarray]], alpha=0.5):
    out = img.astype(np.float32).copy()
    for m, c in masks_colors:
        out[m] = (1 - alpha) * out[m] + alpha * c
    return out.clip(0, 255).astype(np.uint8)


def _crop_box(boxes: Sequence[Sequence[int]], shape, margin=0.15):
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    h, w = shape[:2]
    return max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)


def _mask_box(m: np.ndarray) -> List[int]:
    ys, xs = np.where(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _draw_prompt(ax, prompt: Dict[str, object], color: np.ndarray, ox: int, oy: int) -> None:
    c = color / 255.0
    if prompt["box"] is not None:
        x1, y1, x2, y2 = prompt["box"]
        ax.add_patch(
            Rectangle((x1 - ox, y1 - oy), x2 - x1, y2 - y1, fill=False, ec=c, lw=1.5, ls="--")
        )
    if prompt["points"] is not None:
        for x, y in prompt["points"]:
            ax.plot(x - ox, y - oy, marker="*", ms=13, mfc=c, mec="white", mew=1.2)


def save_overlap_figures(
    cache: List[Dict[str, object]],
    prompt_types: Sequence[str],
    out_dir: Path,
) -> int:
    """Her örtüşen çift için: gerçek maskeler + her istem türünde SAM maskeleri."""
    from src import compute_binary_iou_dice

    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for item in cache:
        img = np.array(item["image"])
        ids = item["inst_ids"]
        gts = item["gt_masks"]
        for a, b, biou in item["pairs"]:
            ka, kb = ids.index(a), ids.index(b)
            x1, y1, x2, y2 = _crop_box([_mask_box(gts[ka]), _mask_box(gts[kb])], img.shape)
            crop = lambda arr: arr[y1:y2, x1:x2]  # noqa: E731

            n = 1 + len(prompt_types)
            fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 4.2))
            axes[0].imshow(crop(_overlay(img, [(gts[ka], COLOR_A), (gts[kb], COLOR_B)])))
            axes[0].set_title(f"Gerçek maske\nkutu IoU={biou:.3f}", fontsize=9)

            for col, ptype in enumerate(prompt_types, start=1):
                pa = item["pred_masks"][ptype][ka]
                pb = item["pred_masks"][ptype][kb]
                iou_a = compute_binary_iou_dice(pa, gts[ka])[0]
                iou_b = compute_binary_iou_dice(pb, gts[kb])[0]
                axes[col].imshow(crop(_overlay(img, [(pa, COLOR_A), (pb, COLOR_B)], alpha=0.45)))
                _draw_prompt(axes[col], item["prompts"][ptype][ka], COLOR_A, x1, y1)
                _draw_prompt(axes[col], item["prompts"][ptype][kb], COLOR_B, x1, y1)
                axes[col].set_title(
                    f"SAM – {ptype}\nIoU #{a}={iou_a:.3f}  #{b}={iou_b:.3f}", fontsize=9
                )
            for ax in axes:
                ax.axis("off")
            fig.suptitle(f"{item['image_id']}  yaya #{a} (kırmızı) – #{b} (mavi)", fontsize=10)
            fig.tight_layout()
            fig.savefig(out_dir / f"{item['image_id']}_{a}-{b}.png", dpi=110)
            plt.close(fig)
            count += 1
    return count


def save_worst_figures(
    ds,
    rows: List[Dict[str, object]],
    prompt_type: str,
    max_n: int,
    out_dir: Path,
    predict_fn: Callable,
) -> int:
    """IoU'su en düşük yayalar: hedef gerçek maske (yeşil) vs SAM maskesi (kırmızı)."""
    if max_n <= 0 or not rows:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    worst = sorted(rows, key=lambda r: float(r["iou"]))[:max_n]
    id_to_idx = {iid: i for i, iid in enumerate(ds.image_ids)}

    count = 0
    for r in worst:
        s = ds[id_to_idx[r["image_id"]]]
        masks, prompts = predict_fn(s, prompt_type)
        k = s["instance_ids"].index(int(r["instance_id"]))
        img = np.array(s["image"])
        others = [m for j, m in enumerate(s["instance_masks"]) if j != k]

        fig, axes = plt.subplots(1, 2, figsize=(8, 5))
        gt_layers = [(m, COLOR_OTHER) for m in others] + [(s["instance_masks"][k], COLOR_GT)]
        axes[0].imshow(_overlay(img, gt_layers))
        axes[0].set_title("Gerçek: hedef yaya (yeşil), diğerleri (gri)", fontsize=9)
        axes[1].imshow(_overlay(img, [(masks[k], COLOR_A)]))
        _draw_prompt(axes[1], prompts[k], np.array([255, 215, 0], dtype=np.float32), 0, 0)
        note = ""
        if r.get("point_on_target_ratio", "") != "":
            note = (
                f"\nnokta hedefte={float(r['point_on_target_ratio']):.2f} "
                f"başka yayada={float(r['point_on_other_ratio']):.2f}"
            )
        axes[1].set_title(
            f"SAM – {prompt_type}  IoU={float(r['iou']):.3f}  taşma={float(r['leak_ratio']):.2f}{note}",
            fontsize=9,
        )
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"{r['image_id']}  yaya #{r['instance_id']}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"{prompt_type}_{r['image_id']}_{r['instance_id']}.png", dpi=110)
        plt.close(fig)
        count += 1
    return count
