"""2. Kişi - Semantik bölütleme: temel model, H2, D3 (çözünürlük), D4 (model), örtüşme.

Kullanım (depo kökünden):
    python experiments/02_semantic/run_semantic.py

Akış:
  1. Uzun kenar (400/800/1200) yalnızca 50 geliştirme görüntüsünde DeepLabV3 ile seçilir.
  2. Seçilen değer temel modelde ve D4'te SABİT tutulur; bütün raporlama 120 kontrol
     görüntüsündedir.
  3. D3'te yalnızca uzun kenar, D4'te yalnızca model değişir. Aynı (model, uzun kenar)
     çifti bir kez çalıştırılır; temel model, D3'ün seçilen noktası ve D4'ün DeepLabV3
     satırı bu yüzden aynı koşudur.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.models import segmentation as seg

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src import (  # noqa: E402
    PennFudanDataset,
    compute_binary_iou_dice,
    compute_pixel_accuracy_and_bg_ratio,
    load_config,
    save_experiment_summary,
    save_per_image_csv,
)

METHOD = "02_semantic"
BASE_MODEL = "deeplabv3_resnet50"
OUTPUTS = Path(__file__).resolve().parent / "outputs"

MODELS = {
    "fcn_resnet50": (seg.fcn_resnet50, seg.FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1),
    "deeplabv3_resnet50": (
        seg.deeplabv3_resnet50,
        seg.DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1,
    ),
    "lraspp_mobilenet_v3_large": (
        seg.lraspp_mobilenet_v3_large,
        seg.LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1,
    ),
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model(name: str, device: torch.device) -> Tuple[torch.nn.Module, int]:
    """Load pretrained weights and read the person class id from the weight metadata."""
    builder, weights = MODELS[name]
    person_id = weights.meta["categories"].index("person")
    if person_id != 15:
        raise RuntimeError(f"{name}: person sınıfı 15 bekleniyordu, {person_id} bulundu.")
    model = builder(weights=weights)
    # The auxiliary head is only a training loss; dropping it leaves "out" unchanged and
    # keeps FCN/DeepLabV3 timings comparable with LRASPP, which has no such head.
    if getattr(model, "aux_classifier", None) is not None:
        model.aux_classifier = None
    return model.eval().to(device), person_id


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def predict(
    model: torch.nn.Module, person_id: int, image: Image.Image, long_edge: int, device: torch.device
) -> Tuple[np.ndarray, float, float]:
    """Return the person mask at original size, forward time and end-to-end time (ms)."""
    w, h = image.size
    sync(device)
    t0 = time.perf_counter()

    scale = long_edge / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = image.resize((new_w, new_h), Image.BILINEAR)
    x = torch.from_numpy(np.array(resized)).permute(2, 0, 1)[None].float() / 255.0
    x = ((x - MEAN) / STD).to(device)

    sync(device)
    t1 = time.perf_counter()
    logits = model(x)["out"]
    sync(device)
    t2 = time.perf_counter()

    # Metrics are always computed at the original resolution, whatever the input size was.
    logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    mask = (logits.argmax(dim=1)[0] == person_id).cpu().numpy()
    t3 = time.perf_counter()
    return mask, (t2 - t1) * 1000.0, (t3 - t0) * 1000.0


def connected_components(mask: np.ndarray, device: torch.device) -> np.ndarray:
    """8-connected component labels (0 = background) by max-label propagation."""
    m = torch.from_numpy(mask).to(device)[None, None].double()
    labels = torch.arange(1, mask.size + 1, device=device).view(m.shape).double() * m
    while True:
        new = F.max_pool2d(labels, 3, stride=1, padding=1) * m
        if torch.equal(new, labels):
            return labels[0, 0].long().cpu().numpy()
        labels = new


def overlap_analysis(
    sample: Dict[str, Any], pred: np.ndarray, device: torch.device
) -> List[Dict[str, Any]]:
    """Evaluate pedestrian pairs with GT box IoU > 0.2.

    A semantic mask carries no identity, so two views are reported:
      - pair_region_iou: prediction vs. union of all GT masks inside the box around the pair
      - component_iou_a/b: each pedestrian vs. its best connected component, i.e. what is
        left when separate people must be read out of the semantic mask
    """
    labels = connected_components(pred, device)
    by_id = {i: (m, b) for i, m, b in zip(sample["instance_ids"], sample["instance_masks"], sample["boxes"])}
    rows = []
    for id_a, id_b, box_iou in sample["overlapping_pairs"]:
        (_, box_a), (_, box_b) = by_id[id_a], by_id[id_b]
        x1, y1 = min(box_a[0], box_b[0]), min(box_a[1], box_b[1])
        x2, y2 = max(box_a[2], box_b[2]), max(box_a[3], box_b[3])
        region = np.s_[y1:y2, x1:x2]
        region_iou, region_dice = compute_binary_iou_dice(pred[region], sample["semantic_mask"][region])

        best: Dict[str, Tuple[float, int]] = {}
        for key, inst_id in (("a", id_a), ("b", id_b)):
            gt = by_id[inst_id][0]
            best[key] = (0.0, 0)
            for comp in np.unique(labels[gt]):
                if comp:
                    iou, _ = compute_binary_iou_dice(labels == comp, gt)
                    best[key] = max(best[key], (iou, int(comp)))
        rows.append(
            {
                "image_id": sample["image_id"],
                "id_a": id_a,
                "id_b": id_b,
                "gt_box_iou": round(box_iou, 4),
                "pair_region_iou": round(region_iou, 4),
                "pair_region_dice": round(region_dice, 4),
                "component_iou_a": round(best["a"][0], 4),
                "component_iou_b": round(best["b"][0], 4),
                "same_component": best["a"][1] == best["b"][1] != 0,
            }
        )
    return rows


def evaluate(
    name: str, long_edge: int, split: str, device: torch.device, repeats: int, mask_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Run one (model, long edge) configuration over a whole split; optionally save its masks."""
    dataset = PennFudanDataset(split=split)
    samples = [dataset[i] for i in range(len(dataset))]
    model, person_id = load_model(name, device)
    for s in samples[:10]:  # warm-up, not measured
        predict(model, person_id, s["image"], long_edge, device)

    rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []
    fwd = np.zeros((repeats, len(samples)))
    e2e = np.zeros((repeats, len(samples)))
    tp = fp = fn = 0
    for r in range(repeats):
        for i, s in enumerate(samples):
            pred, fwd[r, i], e2e[r, i] = predict(model, person_id, s["image"], long_edge, device)
            if r > 0:  # later passes only refine the timings
                continue
            gt = s["semantic_mask"]
            iou, dice = compute_binary_iou_dice(pred, gt)
            acc, bg = compute_pixel_accuracy_and_bg_ratio(pred, gt)
            i_tp, i_fp, i_fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
            tp, fp, fn = tp + i_tp, fp + i_fp, fn + i_fn
            rows.append(
                {
                    "image_id": s["image_id"],
                    "iou": round(iou, 4),
                    "dice": round(dice, 4),
                    "pixel_accuracy": round(acc, 4),
                    "background_ratio": round(bg, 4),
                    "precision": round(i_tp / (i_tp + i_fp), 4) if i_tp + i_fp else 0.0,
                    "recall": round(i_tp / (i_tp + i_fn), 4),
                    "num_pedestrians": len(s["instance_ids"]),
                    "has_overlap": bool(s["overlapping_pairs"]),
                }
            )
            if s["overlapping_pairs"]:
                pair_rows.extend(overlap_analysis(s, pred, device))
            if mask_dir is not None:
                mask_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pred).save(mask_dir / f"{s['image_id']}.png")
    fwd_ms, e2e_ms = np.median(fwd, axis=0), np.median(e2e, axis=0)
    for row, f_ms, e_ms in zip(rows, fwd_ms, e2e_ms):
        row["forward_ms"], row["end_to_end_ms"] = round(f_ms, 2), round(e_ms, 2)

    def mean(key: str, subset: List[Dict[str, Any]] = rows) -> float:
        return round(float(np.mean([x[key] for x in subset])), 4)

    n_params = sum(p.numel() for p in model.parameters())
    metrics = {
        "num_images": len(rows),
        "mean_iou": mean("iou"),
        "mean_dice": mean("dice"),
        "mean_pixel_accuracy": mean("pixel_accuracy"),
        "mean_background_ratio": mean("background_ratio"),
        "median_iou": round(float(np.median([x["iou"] for x in rows])), 4),
        "pooled_iou": round(tp / (tp + fp + fn), 4),
        "pooled_dice": round(2 * tp / (2 * tp + fp + fn), 4),
        "mean_precision": mean("precision"),
        "mean_recall": mean("recall"),
        "mean_forward_ms": round(float(fwd_ms.mean()), 2),
        "mean_end_to_end_ms": round(float(e2e_ms.mean()), 2),
        # Reference for H2: a "model" that labels every pixel as background.
        "all_background_pixel_accuracy": mean("background_ratio"),
        "all_background_iou": 0.0,
    }
    over = [x for x in rows if x["has_overlap"]]
    rest = [x for x in rows if not x["has_overlap"]]
    overlap = {
        "num_images": len(over),
        "num_pairs": len(pair_rows),
        "mean_image_iou_overlap": mean("iou", over),
        "mean_image_iou_no_overlap": mean("iou", rest),
        "mean_pair_region_iou": mean("pair_region_iou", pair_rows),
        "mean_component_iou_per_pedestrian": round(
            float(np.mean([v for p in pair_rows for v in (p["component_iou_a"], p["component_iou_b"])])), 4
        ),
        "pairs_merged_into_one_component": sum(p["same_component"] for p in pair_rows),
    }
    params = {
        "weights": "COCO_WITH_VOC_LABELS_V1",
        "person_class_id": person_id,
        "input_long_edge": long_edge,
        "num_parameters_million": round(n_params / 1e6, 2),
        "prediction_rule": "argmax over 21 classes == person, evaluated at original resolution",
        "timing": f"batch=1, float32, per-image median of {repeats} passes after warm-up",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[{split:7s}] {name:26s} long={long_edge:4d} IoU={metrics['mean_iou']:.4f} "
        f"Dice={metrics['mean_dice']:.4f} PA={metrics['mean_pixel_accuracy']:.4f} "
        f"fwd={metrics['mean_forward_ms']:.1f}ms e2e={metrics['mean_end_to_end_ms']:.1f}ms",
        flush=True,
    )
    return {"params": params, "metrics": metrics, "overlap": overlap, "rows": rows, "pairs": pair_rows}


def save(run: Dict[str, Any], experiment_id: str, split: str, name: str) -> None:
    save_experiment_summary(METHOD, experiment_id, split, name, run["params"], run["metrics"], run["overlap"])
    save_per_image_csv(METHOD, experiment_id, split, run["rows"])


def save_overlap_instances(pairs: List[Dict[str, Any]]) -> None:
    """Write the pairs in the shared long format read by 04_prompt_sam/compare_overlap.py."""
    path = PROJECT_ROOT / "results" / f"{METHOD}__overlap_instances__control.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method_key", "variant", "image_id", "id_a", "id_b", "box_iou", "instance_id", "iou"])
        for p in pairs:
            for side in ("a", "b"):
                writer.writerow(
                    [METHOD, "baseline", p["image_id"], p["id_a"], p["id_b"], p["gt_box_iou"],
                     p[f"id_{side}"], p[f"component_iou_{side}"]]
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repeats", type=int, default=3, help="Süre ölçümü için tekrar sayısı")
    args = parser.parse_args()
    device = torch.device(args.device)

    experiments = load_config()["experiments"]
    long_edges = [int(v) for v in experiments["D3_semantic_long_edges"]]
    model_names = list(experiments["D4_semantic_models"])

    print("1) Uzun kenar seçimi (50 geliştirme görüntüsü)")
    dev_iou = {}
    for edge in long_edges:
        run = evaluate(BASE_MODEL, edge, "dev", device, repeats=1)
        save(run, f"D3_long{edge}", "dev", BASE_MODEL)
        dev_iou[edge] = run["metrics"]["mean_iou"]
    best_edge = max(dev_iou, key=dev_iou.get)
    print(f"   Seçilen uzun kenar: {best_edge}")

    print("2) Kontrol kümesi (120 görüntü)")
    baseline = evaluate(
        BASE_MODEL, best_edge, "control", device, args.repeats, OUTPUTS / "baseline_masks_control"
    )
    baseline["params"]["long_edge_selected_on"] = f"dev_50 mean IoU {dev_iou}"
    save(baseline, "baseline", "control", BASE_MODEL)
    save_per_image_csv(METHOD, "baseline_overlap_pairs", "control", baseline["pairs"])
    save_overlap_instances(baseline["pairs"])

    for edge in long_edges:
        run = baseline if edge == best_edge else evaluate(BASE_MODEL, edge, "control", device, args.repeats)
        save(run, f"D3_long{edge}", "control", BASE_MODEL)
    for name in model_names:
        # DeepLabV3's D4 masks are the baseline masks, so only the other two are written here.
        mask_dir = OUTPUTS / f"D4_{name}_masks_control"
        run = baseline if name == BASE_MODEL else evaluate(name, best_edge, "control", device, args.repeats, mask_dir)
        save(run, f"D4_{name}", "control", name)


if __name__ == "__main__":
    main()
