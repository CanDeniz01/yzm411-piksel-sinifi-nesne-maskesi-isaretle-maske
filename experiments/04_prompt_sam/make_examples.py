"""Seçilmiş yayalar için SAM örnek görselleri (iyi / tipik / kötü).

run_sam.py çalıştıktan sonra results/ altındaki yaya başına CSV'leri okur, örnek
yayaları seçer ve yalnızca o görüntülerde SAM'i yeniden çalıştırır. Her görselde
aynı yaya için: gerçek maske | 1 nokta | 3 nokta | kutu yan yana gösterilir.

Seçim:
  - kotu_<istem> : o istemde IoU'su en düşük N yaya (her istem için ayrı)
  - iyi          : 3 nokta IoU'su en yüksek N yaya
  - tipik        : kutu IoU'su medyana en yakın N yaya

  --all          : seçim yapmadan BÜTÜN yayalar (kontrol kümesinde 309 görsel)
                   -> reports/figures/sam_all/<görüntü>_yaya<no>.png

Kullanım (depo kökünden):
    python experiments/04_prompt_sam/make_examples.py
    python experiments/04_prompt_sam/make_examples.py --all
    python experiments/04_prompt_sam/make_examples.py --n-worst 4 --n-best 3 --n-typical 3
Çıktı: reports/figures/sam_examples/*.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from statistics import median
from typing import Dict, List, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import run_sam  # noqa: E402  (src yolunu ve modeli buradan alır)
from run_sam import PROJECT_ROOT, PennFudanDataset, build_prompt, predict_instances  # noqa: E402
from sam_figures import COLOR_A, COLOR_GT, COLOR_OTHER, _draw_prompt, _overlay  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROMPTS = ["1_point", "3_points", "box"]
LABELS = {"1_point": "1 nokta", "3_points": "3 nokta", "box": "Kutu"}
SHORT = {"1_point": "1nokta", "3_points": "3nokta", "box": "kutu"}
Key = Tuple[str, int]


def load_ious(results_dir: Path, split: str) -> Dict[Key, Dict[str, float]]:
    table: Dict[Key, Dict[str, float]] = {}
    for p in PROMPTS:
        path = results_dir / f"04_sam__D2_{p}__{split}_per_instance.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} yok. Önce run_sam.py'yi çalıştırın.")
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                table.setdefault((r["image_id"], int(r["instance_id"])), {})[p] = float(r["iou"])
    return table


def select(table: Dict[Key, Dict[str, float]], n_worst: int, n_best: int, n_typ: int):
    """[(kategori, (image_id, instance_id)), ...] — aynı yaya iki kez seçilmez."""
    chosen: List[Tuple[str, Key]] = []
    used = set()

    def take(cat: str, keys: List[Key], n: int) -> None:
        k = 0
        for key in keys:
            if k >= n:
                break
            if key not in used:
                used.add(key)
                chosen.append((cat, key))
                k += 1

    for p in PROMPTS:
        take(f"kotu_{SHORT[p]}", sorted(table, key=lambda k: table[k][p]), n_worst)
    take("iyi", sorted(table, key=lambda k: -table[k]["3_points"]), n_best)
    med = median(v["box"] for v in table.values())
    take("tipik", sorted(table, key=lambda k: abs(table[k]["box"] - med)), n_typ)
    return chosen


def crop_around(box, shape, margin=0.6):
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * 0.25)
    h, w = shape[:2]
    return max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="control", choices=["dev", "control", "all"])
    ap.add_argument("--model", default=run_sam.DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mask-selection", default="best_of_3", choices=["best_of_3", "single"],
                    help="run_sam.py'de kullanılan kuralla AYNI olmalı.")
    ap.add_argument("--n-worst", type=int, default=4)
    ap.add_argument("--n-best", type=int, default=3)
    ap.add_argument("--n-typical", type=int, default=3)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--all", action="store_true", help="Bütün yayaları çiz (seçim yapma)")
    a = ap.parse_args()

    table = load_ious(PROJECT_ROOT / "results", a.split)
    if a.all:
        chosen = [("tum", key) for key in sorted(table)]
    else:
        chosen = select(table, a.n_worst, a.n_best, a.n_typical)

    device = run_sam.pick_device(a.device)
    model, processor = run_sam.load_sam(a.model, device)
    multimask = a.mask_selection == "best_of_3"
    ds = PennFudanDataset(split=a.split, data_root=Path(a.data_root) if a.data_root else None)
    id_to_idx = {iid: i for i, iid in enumerate(ds.image_ids)}

    out_dir = PROJECT_ROOT / "reports" / "figures" / ("sam_all" if a.all else "sam_examples")
    out_dir.mkdir(parents=True, exist_ok=True)

    by_image: Dict[str, List[Tuple[str, int]]] = {}
    for cat, (img_id, inst) in chosen:
        by_image.setdefault(img_id, []).append((cat, inst))

    count = 0
    for img_id, items in by_image.items():
        s = ds[id_to_idx[img_id]]
        img = np.array(s["image"])
        pix = processor(images=s["image"], return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad():
            emb = model.get_image_embeddings(pix)
        preds = {}
        for p in PROMPTS:
            prompts = [build_prompt(p, b) for b in s["boxes"]]
            out = predict_instances(model, processor, s["image"], emb, prompts, multimask, device)
            preds[p] = (out["masks"], prompts)

        for cat, inst in items:
            k = s["instance_ids"].index(inst)
            gt = s["instance_masks"][k]
            others = [m for j, m in enumerate(s["instance_masks"]) if j != k]
            x1, y1, x2, y2 = crop_around(s["boxes"][k], img.shape)
            crop = lambda arr: arr[y1:y2, x1:x2]  # noqa: E731

            fig, axes = plt.subplots(1, 4, figsize=(12, 4.6))
            axes[0].imshow(crop(_overlay(img, [(m, COLOR_OTHER) for m in others] + [(gt, COLOR_GT)])))
            axes[0].set_title("Gerçek: hedef (yeşil)\ndiğer yayalar (gri)", fontsize=9)
            for col, p in enumerate(PROMPTS, start=1):
                masks, prompts = preds[p]
                axes[col].imshow(crop(_overlay(img, [(masks[k], COLOR_A)], alpha=0.5)))
                _draw_prompt(axes[col], prompts[k], np.array([255, 215, 0], dtype=np.float32), x1, y1)
                axes[col].set_title(f"SAM – {LABELS[p]}\nIoU = {table[(img_id, inst)][p]:.3f}", fontsize=9)
            for ax in axes:
                ax.axis("off")
            title = f"{img_id}  yaya #{inst}" if a.all else f"[{cat}]  {img_id}  yaya #{inst}"
            fig.suptitle(title, fontsize=10)
            fig.tight_layout()
            name = f"{img_id}_yaya{inst}.png" if a.all else f"{cat}_{img_id}_{inst}.png"
            fig.savefig(out_dir / name, dpi=90 if a.all else 110)
            plt.close(fig)
            count += 1
        print(f"  {img_id}: {len(items)} görsel")

    print(f"\n{count} örnek görsel -> {out_dir}")


if __name__ == "__main__":
    main()
