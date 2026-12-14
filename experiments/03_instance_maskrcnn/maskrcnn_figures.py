"""Mask R-CNN görselleri: gerçek–tahmin örnekleri, D1 maske eşiği, örtüşen çiftler, bütün FP ve FN'ler."""

from __future__ import annotations

from pathlib import Path
from statistics import median
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Kimlik renkleri scripts/03_visualize_samples.py ile, çift renkleri SAM görselleriyle aynıdır.
PALETTE = [(230, 57, 70), (42, 157, 143), (233, 196, 106), (69, 123, 157),
           (244, 162, 97), (168, 85, 247), (16, 185, 129), (236, 72, 153)]
COLOR_A, COLOR_B = (230, 57, 70), (29, 120, 214)
COLOR_GT, COLOR_FP = (46, 160, 67), (255, 0, 255)


def _overlay(img: np.ndarray, layers: Sequence[Tuple[np.ndarray, Tuple[int, int, int]]], alpha=0.5):
    out = img.astype(np.float32).copy()
    for m, c in layers:
        out[m] = (1 - alpha) * out[m] + alpha * np.array(c, dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def _outline(ax, mask: np.ndarray, color, lw=1.6, ls="-") -> None:
    if mask.any() and not mask.all():
        ax.contour(mask.astype(float), levels=[0.5], colors=[np.array(color) / 255.0],
                   linewidths=lw, linestyles=ls)


def _tag(ax, mask: np.ndarray, text: str) -> None:
    ys, xs = np.where(mask)
    if len(xs):
        ax.text(xs.mean(), max(ys.min() - 3, 10), text, color="white", fontsize=7.5, ha="center",
                va="bottom", bbox={"facecolor": "black", "alpha": 0.65, "pad": 1.2, "lw": 0})


def _window(masks: Sequence[np.ndarray], shape, margin=0.2) -> Tuple[int, int, int, int]:
    ys, xs = np.where(np.logical_or.reduce(list(masks)))
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    mx, my = max(8, int((x2 - x1) * margin)), max(8, int((y2 - y1) * margin))
    return max(0, x1 - mx), max(0, y1 - my), min(shape[1], x2 + mx), min(shape[0], y2 + my)


def _set_window(ax, win) -> None:
    x1, y1, x2, y2 = win
    ax.set_xlim(x1 - 0.5, x2 - 0.5)
    ax.set_ylim(y2 - 0.5, y1 - 0.5)
    ax.axis("off")


def _save(fig, path: Path, dpi=120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def save_examples(ds, base, out_dir: Path) -> int:
    """İyi / tipik / kötü görüntüler. Seçim kuralı sabittir, elle seçilmez."""
    idx_multi = [i for i, e in enumerate(base) if e["image"]["num_pedestrians"] >= 2]
    med = median(base[i]["image"]["mean_iou"] for i in idx_multi)
    chosen = {
        "iyi": sorted(idx_multi, key=lambda i: -base[i]["image"]["mean_iou"])[:3],
        "tipik": sorted(idx_multi, key=lambda i: abs(base[i]["image"]["mean_iou"] - med))[:3],
        "kotu": sorted(range(len(base)),
                       key=lambda i: -(base[i]["image"]["fp"] + base[i]["image"]["fn"]))[:4],
    }
    count = 0
    for kind, idxs in chosen.items():
        for i in idxs:
            s, e = ds[i], base[i]
            img, r = np.array(s["image"]), e["image"]
            gts = s["instance_masks"]
            colors = [PALETTE[k % len(PALETTE)] for k in range(len(gts))]
            matched = {g for g in e["pred_to_gt"] if g >= 0}

            fig, axes = plt.subplots(1, 2, figsize=(11, 11 * 0.5 * img.shape[0] / img.shape[1] + 0.7))
            axes[0].imshow(_overlay(img, list(zip(gts, colors))))
            for k, gm in enumerate(gts):
                _tag(axes[0], gm, f"#{s['instance_ids'][k]}")
            axes[0].set_title(f"Gerçek maskeler ({len(gts)} yaya)", fontsize=10)

            layers = [(m, colors[g] if g >= 0 else COLOR_FP) for m, g in zip(e["masks"], e["pred_to_gt"])]
            axes[1].imshow(_overlay(img, layers))
            for m, g, sc in zip(e["masks"], e["pred_to_gt"], e["scores"]):
                if g >= 0:
                    _tag(axes[1], m, f"#{s['instance_ids'][g]} IoU={e['instances'][g]['iou']:.2f}")
                else:
                    _tag(axes[1], m, f"FP skor={sc:.2f}")
            for k, gm in enumerate(gts):
                if k not in matched:
                    _outline(axes[1], gm, (255, 255, 0), ls="--")
                    _tag(axes[1], gm, f"#{s['instance_ids'][k]} FN")
            axes[1].set_title(
                f"Mask R-CNN: ort. IoU={r['mean_iou']:.3f}  TP={r['tp']} FP={r['fp']} FN={r['fn']}\n"
                "(renk = eşleşen yaya, pembe = FP, sarı kesikli = FN)", fontsize=10)
            for ax in axes:
                ax.axis("off")
            fig.suptitle(s["image_id"], fontsize=11)
            fig.tight_layout()
            _save(fig, out_dir / f"{kind}_{s['image_id']}.png")
            count += 1
    return count


def save_d1_examples(ds, evals, thresholds: Sequence[float], out_dir: Path) -> int:
    """Aynı yayanın maskesi 0,3 / 0,5 / 0,7 eşiklerinde: biri tipik, biri eşikten en çok etkilenen."""
    runs = [evals[f"D1_mask{t}"] for t in thresholds]
    items = []
    for i in range(len(runs[0])):
        for k in range(len(runs[0][i]["instances"])):
            rows = [run[i]["instances"][k] for run in runs]
            if all(r["matched"] for r in rows) and rows[0]["gt_area"] >= 8000:
                ious = [r["iou"] for r in rows]
                items.append((max(ious) - min(ious), i, k))
    if not items:
        return 0
    items.sort()
    count = 0
    for kind, (_, i, k) in (("tipik", items[len(items) // 2]), ("en_cok_etkilenen", items[-1])):
        s = ds[i]
        img, gt = np.array(s["image"]), s["instance_masks"][k]
        preds = [run[i]["masks"][run[i]["instances"][k]["best_pred"]] for run in runs]
        win = _window([gt] + preds, img.shape)
        fig, axes = plt.subplots(1, len(runs), figsize=(3.3 * len(runs), 5.4))
        for ax, t, run, pm in zip(axes, thresholds, runs, preds):
            ax.imshow(_overlay(img, [(pm, COLOR_A)]))
            _outline(ax, gt, (0, 255, 0))
            r = run[i]["instances"][k]
            ax.set_title(f"maske eşiği {t}\nIoU={r['iou']:.3f}  Dice={r['dice']:.3f}\n"
                         f"alan / gerçek alan={r['pred_area'] / r['gt_area']:.2f}", fontsize=9)
            _set_window(ax, win)
        fig.suptitle(f"D1 – {s['image_id']} yaya #{s['instance_ids'][k]}\n"
                     "kırmızı = tahmin, yeşil çizgi = gerçek sınır", fontsize=10)
        fig.tight_layout()
        _save(fig, out_dir / f"d1_{kind}_{s['image_id']}_{s['instance_ids'][k]}.png")
        count += 1
    return count


def save_overlap(ds, overlap_runs, out_dir: Path) -> int:
    """Adım 5: 10 örtüşen çift. Çiftteki her yaya için IoU'su en yüksek tahmin çizilir.

    overlap_runs: [(başlık, değerlendirmeler), ...] – her ayar ayrı bir panel olur.
    """
    count = 0
    for i in range(len(overlap_runs[0][1])):
        s = ds[i]
        for a, b, box_iou in s["overlapping_pairs"]:
            img = np.array(s["image"])
            ka, kb = s["instance_ids"].index(a), s["instance_ids"].index(b)
            gt_a, gt_b = s["instance_masks"][ka], s["instance_masks"][kb]
            win = _window([gt_a, gt_b], img.shape)

            fig, axes = plt.subplots(1, 1 + len(overlap_runs), figsize=(3.7 * (1 + len(overlap_runs)), 5))
            axes[0].imshow(_overlay(img, [(gt_a, COLOR_A), (gt_b, COLOR_B)]))
            axes[0].set_title(f"Gerçek maske\nkutu IoU={box_iou:.3f}", fontsize=9)
            for ax, (title, evs) in zip(axes[1:], overlap_runs):
                e = evs[i]
                ra, rb = e["instances"][ka], e["instances"][kb]
                ax.imshow(_overlay(img, [(e["masks"][r["best_pred"]], c)
                                         for r, c in ((ra, COLOR_A), (rb, COLOR_B)) if r["matched"]]))
                for r, gm in ((ra, gt_a), (rb, gt_b)):
                    if not r["matched"]:
                        _outline(ax, gm, (255, 255, 0), ls="--")
                ax.set_title(f"Mask R-CNN – {title}\nIoU #{a}={ra['iou']:.3f}  #{b}={rb['iou']:.3f}", fontsize=9)
            for ax in axes:
                _set_window(ax, win)
            fig.suptitle(f"{s['image_id']}  yaya #{a} (kırmızı) – #{b} (mavi)   "
                         "sarı kesikli = eşleşmeyen yaya (IoU < 0,5)", fontsize=10)
            fig.tight_layout()
            _save(fig, out_dir / f"{s['image_id']}_{a}-{b}.png", dpi=110)
            count += 1
    return count


def _montage(cells: List[Dict[str, object]], title: str, path: Path, cols=6, rows=3) -> int:
    per_page = cols * rows
    pages = [cells[i:i + per_page] for i in range(0, len(cells), per_page)]
    for n, page in enumerate(pages, start=1):
        ncols = min(cols, len(page))
        nrows = (len(page) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.5 * ncols, 3.5 * nrows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, c in zip(axes.flat, page):
            ax.imshow(c["img"])
            for m in c["gt"]:
                _outline(ax, m, (0, 255, 0), lw=1.2)
            for m in c["pred"]:
                _outline(ax, m, c["color"], lw=1.6)
            ax.set_title(c["title"], fontsize=8)
            _set_window(ax, c["win"])
        fig.suptitle(f"{title} – sayfa {n}/{len(pages)}", fontsize=11)
        fig.tight_layout()
        _save(fig, path.with_name(f"{path.name}_{n}.png"))
    return len(pages)


def save_errors(ds, base, out_dir: Path) -> int:
    """Baseline'daki BÜTÜN FP ve FN'ler (seçme yok); hata türü gözle kontrol edilebilsin diye."""
    fps, fns = [], []
    for i, e in enumerate(base):
        if e["image"]["fp"] + e["image"]["fn"] == 0:
            continue
        s = ds[i]
        img, gts = np.array(s["image"]), s["instance_masks"]
        for p, row in enumerate(e["predictions"]):
            if not row["is_tp"] and e["masks"][p].any():
                fps.append({"img": img, "gt": gts, "pred": [e["masks"][p]], "color": COLOR_FP,
                            "win": _window([e["masks"][p]], img.shape, margin=0.6),
                            "title": f"{s['image_id']} t{p}\nskor={row['score']:.2f} IoU={row['best_iou']:.2f}\n"
                                     f"etiketli yaya üstünde={row['on_labeled_ratio']:.2f}"})
        for k, row in enumerate(e["instances"]):
            if not row["matched"]:
                fns.append({"img": img, "gt": [gts[k]], "pred": e["masks"], "color": COLOR_A,
                            "win": _window([gts[k]], img.shape, margin=0.6),
                            "title": f"{s['image_id']} #{row['instance_id']}\nen iyi IoU={row['iou']:.2f}\n"
                                     f"alan={row['gt_area']} px"})
    n = 0
    if fps:
        n += _montage(fps, "Yanlış pozitifler (pembe = tahmin, yeşil = etiketli yayalar)", out_dir / "fp_sayfa")
    if fns:
        n += _montage(fns, "Yanlış negatifler (yeşil = kaçan yaya, kırmızı = tahminler)", out_dir / "fn_sayfa")
    return n


def save_all_figures(ds, evals, d1_thresholds: Sequence[float], overlap_runs, figures_dir: Path) -> int:
    base = evals["baseline"]
    return (
        save_examples(ds, base, figures_dir / "maskrcnn_examples")
        + save_d1_examples(ds, evals, d1_thresholds, figures_dir / "maskrcnn_examples")
        + save_overlap(ds, overlap_runs, figures_dir / "maskrcnn_overlap")
        + save_errors(ds, base, figures_dir / "maskrcnn_errors")
    )
