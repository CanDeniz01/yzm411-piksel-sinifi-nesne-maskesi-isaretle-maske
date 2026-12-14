"""4. Kişi – SAM işaretle-maske deneyi (Adım 4, Adım 5, H3, H4, D2).

Her gerçek yaya için SAM'e üç ayrı istem verilir ve çıkan maske o yayanın gerçek
maskesiyle karşılaştırılır:
  - 1_point : gerçek kutunun merkezinde tek nokta          (Adım 4-i)
  - 3_points: kutunun dikey orta çizgisinde 3 nokta          (D2)
  - box     : gerçek kutunun kendisi                         (Adım 4-ii)

D2 tek değişkenli deneydir: model, görüntü, maske seçim kuralı ve eşik sabit kalır;
yalnızca istem türü değişir.

Kullanım (depo kök klasöründen):
    python experiments/04_prompt_sam/run_sam.py
    python experiments/04_prompt_sam/run_sam.py --limit 5        # hızlı deneme
    python experiments/04_prompt_sam/run_sam.py --split dev

Üretilen dosyalar:
    results/04_sam__D2_<istem>__<split>.json                 (ortak özet şeması)
    results/04_sam__D2_<istem>__<split>_per_image.csv        (görüntü başına ortalama)
    results/04_sam__D2_<istem>__<split>_per_instance.csv     (yaya başına ayrıntı)
    results/04_sam__overlap_instances__<split>.csv           (Adım 5 ortak tablo girdisi)
    reports/figures/sam_overlap/*.png                        (H4 görselleri)
    reports/figures/sam_worst/*.png                          (en kötü 1-nokta örnekleri)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from statistics import mean, median
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(THIS_DIR))

from src import (  # noqa: E402
    PennFudanDataset,
    compute_binary_iou_dice,
    load_config,
    save_experiment_summary,
    save_per_image_csv,
)
from sam_prompts import (  # noqa: E402
    PROMPT_TYPES,
    THREE_POINT_REL_HEIGHTS,
    build_prompt,
    leak_ratio,
    point_hits,
)

METHOD_KEY = "04_sam"
DEFAULT_MODEL = "facebook/sam-vit-base"  # Apache 2.0
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_sam(model_name: str, device: torch.device):
    """SAM modelini ve işlemcisini (processor) yükler."""
    from transformers import SamModel, SamProcessor

    processor = SamProcessor.from_pretrained(model_name)
    model = SamModel.from_pretrained(model_name).to(device).eval()
    return model, processor


# --------------------------------------------------------------------------- #
# Bir görüntüdeki tüm yayalar için tek istem türüyle tahmin
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_instances(
    model,
    processor,
    image,
    image_embeddings: torch.Tensor,
    prompts: Sequence[Dict[str, object]],
    multimask_output: bool,
    device: torch.device,
) -> Dict[str, object]:
    """Bir görüntüdeki K yaya için (aynı istem türüyle) K maske döndürür.

    Görüntü kodlaması (image_embeddings) dışarıda bir kez hesaplanır; burada
    yalnızca hafif maske çözücü (mask decoder) çalışır. Böylece istem türleri
    aynı görüntü kodlamasını paylaşır.
    """
    proc_kwargs: Dict[str, object] = {"images": image, "return_tensors": "pt"}
    if prompts[0]["box"] is not None:
        # Biçim: [görüntü][yaya] -> [x1, y1, x2, y2]
        proc_kwargs["input_boxes"] = [[p["box"] for p in prompts]]
    else:
        # Biçim: [görüntü][yaya][nokta] -> [x, y]
        proc_kwargs["input_points"] = [[[list(pt) for pt in p["points"]] for p in prompts]]
        proc_kwargs["input_labels"] = [[list(p["labels"]) for p in prompts]]

    inputs = processor(**proc_kwargs)
    model_inputs = {
        k: inputs[k].to(device)
        for k in ("input_points", "input_labels", "input_boxes")
        if k in inputs
    }

    t0 = time.perf_counter()
    outputs = model(
        image_embeddings=image_embeddings,
        multimask_output=multimask_output,
        **model_inputs,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    decode_sec = time.perf_counter() - t0

    # (K, M, H, W) bool  -- M = 3 (multimask) ya da 1
    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )[0].numpy().astype(bool)
    scores = outputs.iou_scores[0].float().cpu().numpy()  # (K, M)

    # Maske seçim kuralı: SAM'in kendi tahmin ettiği IoU skoru en yüksek aday.
    # (Bu kural tüm istem türlerinde aynıdır -> D2 tek değişkenli kalır.)
    best = scores.argmax(axis=1)
    chosen_masks = [masks[k, best[k]] for k in range(masks.shape[0])]
    chosen_scores = [float(scores[k, best[k]]) for k in range(masks.shape[0])]
    return {"masks": chosen_masks, "scores": chosen_scores, "decode_sec": decode_sec}


# --------------------------------------------------------------------------- #
# Ana deney döngüsü
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> None:
    cfg = load_config()
    torch.manual_seed(int(cfg["split"]["seed"]))
    prompt_types = list(args.prompts)
    multimask = args.mask_selection == "best_of_3"

    device = pick_device(args.device)
    print(f"[SAM] model={args.model}  device={device}  split={args.split}")
    model, processor = load_sam(args.model, device)

    ds = PennFudanDataset(
        split=args.split,
        data_root=Path(args.data_root) if args.data_root else None,
    )
    n_images = len(ds) if args.limit is None else min(args.limit, len(ds))

    rows: Dict[str, List[Dict[str, object]]] = {p: [] for p in prompt_types}
    image_rows: Dict[str, List[Dict[str, object]]] = {p: [] for p in prompt_types}
    decode_times: Dict[str, List[float]] = {p: [] for p in prompt_types}
    embed_times: List[float] = []
    overlap_rows: List[Dict[str, object]] = []
    # Görsel üretmek için örtüşen görüntülerin tahminleri bellekte tutulur.
    overlap_cache: List[Dict[str, object]] = []

    for idx in range(n_images):
        s = ds[idx]
        image = s["image"]
        gt_masks: List[np.ndarray] = s["instance_masks"]
        boxes: List[List[int]] = s["boxes"]
        inst_ids: List[int] = s["instance_ids"]
        pairs = s["overlapping_pairs"]
        overlap_ids = {a for a, _, _ in pairs} | {b for _, b, _ in pairs}

        # 1) Görüntü kodlaması: her görüntü için bir kez
        pix = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            emb = model.get_image_embeddings(pix)
        if device.type == "cuda":
            torch.cuda.synchronize()
        embed_times.append(time.perf_counter() - t0)

        per_prompt_masks: Dict[str, List[np.ndarray]] = {}
        per_prompt_prompts: Dict[str, List[Dict[str, object]]] = {}

        # 2) Her istem türü için tüm yayaları tahmin et
        for ptype in prompt_types:
            prompts = [build_prompt(ptype, b) for b in boxes]
            pred = predict_instances(model, processor, image, emb, prompts, multimask, device)
            decode_times[ptype].append(pred["decode_sec"])
            per_prompt_masks[ptype] = pred["masks"]
            per_prompt_prompts[ptype] = prompts

            img_ious: List[float] = []
            for k, inst_id in enumerate(inst_ids):
                gt = gt_masks[k]
                others = [m for j, m in enumerate(gt_masks) if j != k]
                pm = pred["masks"][k]
                iou, dice = compute_binary_iou_dice(pm, gt)
                img_ious.append(iou)
                hits = (
                    point_hits(prompts[k]["points"], gt, others)
                    if prompts[k]["points"] is not None
                    else {"on_target_ratio": "", "on_other_ratio": "", "on_background_ratio": ""}
                )
                rows[ptype].append(
                    {
                        "image_id": s["image_id"],
                        "instance_id": inst_id,
                        "prompt": ptype,
                        "iou": round(iou, 6),
                        "dice": round(dice, 6),
                        "sam_score": round(pred["scores"][k], 6),
                        "in_overlap_pair": int(inst_id in overlap_ids),
                        "leak_ratio": round(leak_ratio(pm, others), 6),
                        "point_on_target_ratio": hits["on_target_ratio"],
                        "point_on_other_ratio": hits["on_other_ratio"],
                        "point_on_background_ratio": hits["on_background_ratio"],
                        "gt_area": int(gt.sum()),
                        "pred_area": int(pm.sum()),
                        "box": " ".join(str(v) for v in boxes[k]),
                    }
                )

            image_rows[ptype].append(
                {
                    "image_id": s["image_id"],
                    "num_pedestrians": len(inst_ids),
                    "mean_iou": round(float(np.mean(img_ious)), 6),
                    "min_iou": round(float(np.min(img_ious)), 6),
                    "embed_sec": round(embed_times[-1], 4),
                    "decode_sec": round(pred["decode_sec"], 4),
                }
            )

        # 3) Örtüşen çiftler (Adım 5) – ortak "uzun" biçimde kaydedilir
        for a, b, biou in pairs:
            for inst_id in (a, b):
                k = inst_ids.index(inst_id)
                partner = b if inst_id == a else a
                kp = inst_ids.index(partner)
                for ptype in prompt_types:
                    pm = per_prompt_masks[ptype][k]
                    iou, dice = compute_binary_iou_dice(pm, gt_masks[k])
                    overlap_rows.append(
                        {
                            "method_key": METHOD_KEY,
                            "variant": ptype,
                            "image_id": s["image_id"],
                            "id_a": a,
                            "id_b": b,
                            "box_iou": round(float(biou), 4),
                            "instance_id": inst_id,
                            "iou": round(iou, 6),
                            "dice": round(dice, 6),
                            # Bu yayanın tahmini, çiftteki partnerine ne kadar taşıyor?
                            "leak_into_partner": round(leak_ratio(pm, [gt_masks[kp]]), 6),
                        }
                    )
        if pairs:
            overlap_cache.append(
                {
                    "image_id": s["image_id"],
                    "image": image,
                    "gt_masks": gt_masks,
                    "inst_ids": inst_ids,
                    "pairs": pairs,
                    "pred_masks": per_prompt_masks,
                    "prompts": per_prompt_prompts,
                }
            )

        print(
            f"  [{idx + 1:3d}/{n_images}] {s['image_id']}  yaya={len(inst_ids)}  "
            + "  ".join(
                f"{p}={np.mean([r['iou'] for r in rows[p][-len(inst_ids):]]):.3f}"
                for p in prompt_types
            )
        )

    # ------------------------------------------------------------------ #
    # Kaydet
    # ------------------------------------------------------------------ #
    params_common = {
        "model": args.model,
        "license": "Apache-2.0",
        "mask_selection": args.mask_selection,
        "multimask_output": multimask,
        "mask_threshold_logit": 0.0,
        "prompt_source": "gerçek kutu (gerçek maske kullanılmadı)",
        "three_point_rel_heights": list(THREE_POINT_REL_HEIGHTS),
        "device": str(device),
        "num_images": n_images,
    }
    mean_embed = float(np.mean(embed_times)) if embed_times else 0.0

    print("\n=== D2 özeti (yaya başına IoU) ===")
    for ptype in prompt_types:
        r = rows[ptype]
        ious = [float(x["iou"]) for x in r]
        dices = [float(x["dice"]) for x in r]
        ov = [float(x["iou"]) for x in r if x["in_overlap_pair"]]
        non_ov = [float(x["iou"]) for x in r if not x["in_overlap_pair"]]
        leaks_ov = [float(x["leak_ratio"]) for x in r if x["in_overlap_pair"]]
        metrics = {
            "num_instances": len(r),
            "mean_iou": mean(ious),
            "median_iou": median(ious),
            "mean_dice": mean(dices),
            "ratio_iou_ge_0_5": sum(i >= 0.5 for i in ious) / len(ious),
            "mean_leak_ratio": mean(float(x["leak_ratio"]) for x in r),
            "mean_embed_sec_per_image": mean_embed,
            "mean_decode_sec_per_image": float(np.mean(decode_times[ptype])),
        }
        if r[0]["point_on_target_ratio"] != "":
            metrics["mean_point_on_target_ratio"] = mean(
                float(x["point_on_target_ratio"]) for x in r
            )
            metrics["mean_point_on_other_ratio"] = mean(
                float(x["point_on_other_ratio"]) for x in r
            )
        overlap_metrics = {
            "num_overlap_instances": len(ov),
            "mean_iou_overlap": mean(ov) if ov else None,
            "mean_iou_non_overlap": mean(non_ov) if non_ov else None,
            "mean_leak_ratio_overlap": mean(leaks_ov) if leaks_ov else None,
            "pairs": [
                {k: o[k] for k in ("image_id", "id_a", "id_b", "box_iou", "instance_id", "iou")}
                for o in overlap_rows
                if o["variant"] == ptype
            ],
        }
        exp_id = f"D2_{ptype}"
        params = {**params_common, "prompt": ptype}
        save_experiment_summary(
            method_key=METHOD_KEY,
            experiment_id=exp_id,
            split=args.split,
            model_name=args.model,
            params=params,
            metrics=metrics,
            overlap_metrics=overlap_metrics,
        )
        save_per_image_csv(METHOD_KEY, exp_id, args.split, image_rows[ptype])
        _write_csv(RESULTS_DIR / f"{METHOD_KEY}__{exp_id}__{args.split}_per_instance.csv", r)

        print(
            f"  {ptype:9s} IoU ort={metrics['mean_iou']:.4f}  medyan={metrics['median_iou']:.4f}  "
            f"Dice={metrics['mean_dice']:.4f}  IoU>=0.5 oranı={metrics['ratio_iou_ge_0_5']:.3f}  "
            f"örtüşen IoU={_fmt(overlap_metrics['mean_iou_overlap'])}  "
            f"örtüşmeyen IoU={_fmt(overlap_metrics['mean_iou_non_overlap'])}"
        )

    if overlap_rows:
        _write_csv(RESULTS_DIR / f"{METHOD_KEY}__overlap_instances__{args.split}.csv", overlap_rows)

    if not args.no_figures:
        from sam_figures import save_overlap_figures, save_worst_figures

        n_fig = save_overlap_figures(overlap_cache, prompt_types, FIGURES_DIR / "sam_overlap")
        worst_type = "1_point" if "1_point" in prompt_types else prompt_types[0]

        def predict_fn(sample, ptype):
            """En kötü örnek görselleri için tek görüntüde yeniden tahmin."""
            pix = processor(images=sample["image"], return_tensors="pt")["pixel_values"].to(device)
            with torch.no_grad():
                emb_ = model.get_image_embeddings(pix)
            prompts_ = [build_prompt(ptype, b) for b in sample["boxes"]]
            pred_ = predict_instances(
                model, processor, sample["image"], emb_, prompts_, multimask, device
            )
            return pred_["masks"], prompts_

        n_worst = save_worst_figures(
            ds, rows[worst_type], worst_type, args.max_worst, FIGURES_DIR / "sam_worst", predict_fn
        )
        print(f"\nGörseller: {n_fig} örtüşme + {n_worst} en kötü örnek -> {FIGURES_DIR}")

    print(f"Sonuçlar -> {RESULTS_DIR}")


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _fmt(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.4f}"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SAM işaretle-maske deneyi (Adım 4-5, D2)")
    p.add_argument("--split", default="control", choices=["dev", "control", "all"])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu | mps")
    p.add_argument("--prompts", nargs="+", default=list(PROMPT_TYPES), choices=list(PROMPT_TYPES))
    p.add_argument(
        "--mask-selection",
        default="best_of_3",
        choices=["best_of_3", "single"],
        help="best_of_3: SAM 3 aday maske üretir, skoru en yüksek olan alınır. "
        "single: SAM tek maske üretir. Seçilen kural tüm istemlerde aynı uygulanır.",
    )
    p.add_argument("--limit", type=int, default=None, help="Yalnızca ilk N görüntü (deneme için)")
    p.add_argument("--data-root", default=None)
    p.add_argument("--max-worst", type=int, default=6, help="Kaydedilecek en kötü örnek sayısı")
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
