"""3. Kişi – Mask R-CNN örnek bölütleme deneyi (Adım 3, Adım 5, D1, D5).

1) Skor eşiği 50 geliştirme görüntüsünde seçilir (maske eşiği 0,5 sabit).
   Kural: 0,05–0,99 arasında (0,01 adım) F1 = 2TP / (2TP + FP + FN) değerini en büyük yapan
   eşik; eşitlikte büyük olan eşik.
2) 120 kontrol görüntüsünde ölçülür:
   - baseline : maske eşiği 0,5 + seçilen skor eşiği                     (Adım 3)
   - D1       : maske eşiği 0,3 / 0,5 / 0,7; skor eşiği seçilen değerde  -> IoU, Dice
   - D5       : skor eşiği 0,3 / 0,5 / 0,8; maske eşiği 0,5              -> FP, FN
   - örtüşen yaya çiftleri: baseline ve karşılaştırma için skor eşiği 0,5  (Adım 5)

Kullanım (depo kök klasöründen):
    python experiments/03_instance_maskrcnn/run_maskrcnn.py
    python experiments/03_instance_maskrcnn/run_maskrcnn.py --limit 5   # deneme, dosya yazmaz

Üretilen dosyalar:
    results/03_instance__score_selection__dev.json + _per_threshold.csv
    results/03_instance__<deney>__control.json / _per_image.csv / _per_instance.csv
    results/03_instance__baseline__control_per_prediction.csv   (TP/FP ayrıntısı)
    results/03_instance__overlap_instances__control.csv         (Adım 5 ortak tablo girdisi)
    reports/figures/maskrcnn_*/                                 (görseller)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from statistics import mean, median
from typing import Dict, List, Optional, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(THIS_DIR))

from src import (  # noqa: E402
    PennFudanDataset,
    load_config,
    match_instances_best_iou,
    save_experiment_summary,
    save_per_image_csv,
)
from maskrcnn_model import (  # noqa: E402
    MODEL_NAME,
    PERSON_LABEL,
    WEIGHTS,
    apply_thresholds,
    load_maskrcnn,
    match_details,
    pick_device,
    predict_people,
)

METHOD_KEY = "03_instance"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
# Adım 5 dosyasına yazılan ayarlar. İkincisi, örtüşen yayalardaki kaybın skor eşiğinden mi yoksa
# maskenin kendisinden mi geldiğini gösterir.
OVERLAP_VARIANTS = ("baseline", "D5_score0.5")
SCORE_GRID = [round(0.01 * i, 2) for i in range(5, 100)]  # aday eşikler: 0,05 … 0,99
# Aday değildir; F1'in 0,99'dan sonra ne yaptığını göstermek için tabloya yazılır.
TAIL_CHECK = [round(0.991 + 0.001 * i, 3) for i in range(9)]  # 0,991 … 0,999


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


# --------------------------------------------------------------------------- #
# 1) Skor eşiğinin geliştirme kümesinde seçilmesi
# --------------------------------------------------------------------------- #
def select_score_threshold(model, preprocess, ds, n_images, mask_thr, match_iou, device):
    counts = {thr: [0, 0, 0] for thr in SCORE_GRID + TAIL_CHECK}
    for idx in range(n_images):
        s = ds[idx]
        pred = predict_people(model, preprocess, s["image"], device)
        for thr in counts:
            p = apply_thresholds(pred, thr, mask_thr)
            m = match_instances_best_iou(p["masks"], s["instance_masks"], p["scores"], match_iou)
            for i, key in enumerate(("tp", "fp", "fn")):
                counts[thr][i] += m[key]
        print(f"  [dev {idx + 1:3d}/{n_images}] {s['image_id']}")

    table = [
        {"score_threshold": thr, "candidate": int(thr in SCORE_GRID),
         "tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn)}
        for thr, (tp, fp, fn) in counts.items()
    ]
    best = max((r for r in table if r["candidate"]), key=lambda r: (r["f1"], r["score_threshold"]))
    return best, table


# --------------------------------------------------------------------------- #
# 2) Bir görüntünün bir ayarla değerlendirilmesi
# --------------------------------------------------------------------------- #
def evaluate_image(s, pred, score_thr, mask_thr, match_iou) -> Dict[str, object]:
    p = apply_thresholds(pred, score_thr, mask_thr)
    gts = s["instance_masks"]
    m = match_instances_best_iou(p["masks"], gts, p["scores"], match_iou)
    d = match_details(p["masks"], p["scores"], gts, match_iou)
    if sum(g >= 0 for g in d["pred_to_gt"]) != m["tp"]:
        raise RuntimeError(f"{s['image_id']}: eşleştirme ortak ölçüt fonksiyonuyla uyuşmuyor.")

    overlap_ids = {i for a, b, _ in s["overlapping_pairs"] for i in (a, b)}
    instance_rows = []
    for k, inst_id in enumerate(s["instance_ids"]):
        bp = d["best_pred"][k]
        instance_rows.append(
            {
                "image_id": s["image_id"],
                "instance_id": inst_id,
                "iou": round(m["best_ious"][k], 6),
                "dice": round(m["best_dices"][k], 6),
                "matched": int(m["best_ious"][k] >= match_iou),
                "best_pred": bp,
                "best_pred_score": round(p["scores"][bp], 6) if bp >= 0 else "",
                "in_overlap_pair": int(inst_id in overlap_ids),
                "gt_area": int(gts[k].sum()),
                "pred_area": int(p["masks"][bp].sum()) if bp >= 0 else 0,
                "box": " ".join(str(v) for v in s["boxes"][k]),
            }
        )

    prediction_rows = []
    for i, pm in enumerate(p["masks"]):
        area = int(pm.sum())
        prediction_rows.append(
            {
                "image_id": s["image_id"],
                "pred": i,
                "score": round(p["scores"][i], 6),
                "is_tp": int(d["pred_to_gt"][i] >= 0),
                "best_iou": round(d["pred_best_iou"][i], 6),
                "best_instance_id": s["instance_ids"][d["pred_best_gt"][i]],
                # Tahminin ne kadarı etiketli bir yayanın üstünde? (FP türünü ayırmak için)
                "on_labeled_ratio": round(float((pm & s["semantic_mask"]).sum()) / area, 6) if area else 0.0,
                "pred_area": area,
            }
        )

    image_row = {
        "image_id": s["image_id"],
        "num_pedestrians": len(gts),
        "num_predictions": len(p["masks"]),
        "mean_iou": round(mean(m["best_ious"]), 6),
        "min_iou": round(min(m["best_ious"]), 6),
        "mean_dice": round(mean(m["best_dices"]), 6),
        "tp": m["tp"],
        "fp": m["fp"],
        "fn": m["fn"],
        "infer_sec": round(pred["infer_sec"], 4),
    }
    return {
        "image": image_row,
        "instances": instance_rows,
        "predictions": prediction_rows,
        "masks": p["masks"],
        "scores": p["scores"],
        "pred_to_gt": d["pred_to_gt"],
    }


def overlap_rows_for(s, ev, variant: str) -> List[Dict[str, object]]:
    """Adım 5: her örtüşen çift için iki satır (4. kişinin compare_overlap.py biçimi)."""
    by_id = {r["instance_id"]: r for r in ev["instances"]}
    out = []
    for a, b, box_iou in s["overlapping_pairs"]:
        for inst_id in (a, b):
            r, partner = by_id[inst_id], by_id[b if inst_id == a else a]
            out.append(
                {
                    "method_key": METHOD_KEY,
                    "variant": variant,
                    "image_id": s["image_id"],
                    "id_a": a,
                    "id_b": b,
                    "box_iou": round(float(box_iou), 4),
                    "instance_id": inst_id,
                    "iou": r["iou"],
                    "dice": r["dice"],
                    "matched": r["matched"],
                    # 1 ise çiftteki iki yayaya da en yakın tahmin aynı maske: biri ayrı bulunamamış.
                    "shares_pred_with_partner": int(r["best_pred"] >= 0 and r["best_pred"] == partner["best_pred"]),
                }
            )
    return out


def summarize(evals: List[Dict[str, object]], ov_rows: Sequence[Dict[str, object]]):
    inst = [r for e in evals for r in e["instances"]]
    ious = [r["iou"] for r in inst]
    matched = [r for r in inst if r["matched"]]
    tp, fp, fn = (sum(e["image"][k] for e in evals) for k in ("tp", "fp", "fn"))
    metrics = {
        "num_instances": len(inst),
        "num_predictions": tp + fp,
        "mean_iou": mean(ious),
        "median_iou": median(ious),
        "mean_dice": mean(r["dice"] for r in inst),
        "ratio_iou_ge_0_5": len(matched) / len(inst),
        "mean_iou_matched": mean(r["iou"] for r in matched) if matched else None,
        "mean_dice_matched": mean(r["dice"] for r in matched) if matched else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        **prf(tp, fp, fn),
        "mean_infer_sec_per_image": mean(e["image"]["infer_sec"] for e in evals),
    }
    ov = [r for r in inst if r["in_overlap_pair"]]
    non_ov = [r for r in inst if not r["in_overlap_pair"]]
    overlap = {
        "num_overlap_instances": len(ov),
        "mean_iou_overlap": mean(r["iou"] for r in ov) if ov else None,
        "mean_iou_non_overlap": mean(r["iou"] for r in non_ov) if non_ov else None,
        "ratio_iou_ge_0_5_overlap": float(mean(r["matched"] for r in ov)) if ov else None,
        "ratio_iou_ge_0_5_non_overlap": float(mean(r["matched"] for r in non_ov)) if non_ov else None,
        "pairs": [
            {k: o[k] for k in ("image_id", "id_a", "id_b", "box_iou", "instance_id", "iou")}
            for o in ov_rows
        ],
    }
    return metrics, overlap


# --------------------------------------------------------------------------- #
# Ana akış
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> None:
    cfg = load_config()
    mask_default = float(cfg["evaluation"]["default_mask_threshold"])
    match_iou = float(cfg["evaluation"]["instance_match_iou_threshold"])
    d1_thresholds = [float(t) for t in cfg["experiments"]["D1_mask_thresholds"]]
    d5_thresholds = [float(t) for t in cfg["experiments"]["D5_score_thresholds"]]
    write = args.limit is None

    device = pick_device(args.device)
    print(f"[Mask R-CNN] model={MODEL_NAME}  ağırlık={WEIGHTS}  device={device}")
    model, preprocess = load_maskrcnn(device)

    root = Path(args.data_root) if args.data_root else None
    dev_ds = PennFudanDataset(split="dev", data_root=root)
    ctrl_ds = PennFudanDataset(split="control", data_root=root)
    n_dev = min(args.limit or len(dev_ds), len(dev_ds))
    n_ctrl = min(args.limit or len(ctrl_ds), len(ctrl_ds))

    # ---- 1) Skor eşiği (yalnızca geliştirme kümesi) ----
    best, table = select_score_threshold(
        model, preprocess, dev_ds, n_dev, mask_default, match_iou, device
    )
    score_sel = best["score_threshold"]
    print(f"\nSeçilen skor eşiği = {score_sel}  (dev F1={best['f1']:.4f}, "
          f"TP={best['tp']} FP={best['fp']} FN={best['fn']})\n")

    params_common = {
        "weights": str(WEIGHTS),
        "person_label": PERSON_LABEL,
        "match_iou_threshold": match_iou,
        "nms_iou_threshold": model.roi_heads.nms_thresh,
        "input_min_size": model.transform.min_size[0],
        "input_max_size": model.transform.max_size,
        "device": str(device),
    }
    if write:
        save_experiment_summary(
            METHOD_KEY, "score_selection", "dev", MODEL_NAME,
            params={**params_common, "mask_threshold": mask_default, "num_images": n_dev,
                    "selection_rule": "en yüksek F1; eşitlikte büyük eşik",
                    "score_grid": f"{SCORE_GRID[0]}-{SCORE_GRID[-1]}, adım 0.01"},
            metrics={"selected_score_threshold": score_sel,
                     **{k: best[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")}},
        )
        _write_csv(RESULTS_DIR / f"{METHOD_KEY}__score_selection__dev_per_threshold.csv", table)

    # ---- 2) Kontrol kümesi: her görüntüde tek çıkarım, bütün ayarlar aynı ham çıktıdan ----
    settings = {"baseline": (score_sel, mask_default)}
    settings.update({f"D1_mask{t}": (score_sel, t) for t in d1_thresholds})
    settings.update({f"D5_score{t}": (t, mask_default) for t in d5_thresholds})

    evals: Dict[str, List[Dict[str, object]]] = {k: [] for k in settings}
    ov_rows: Dict[str, List[Dict[str, object]]] = {k: [] for k in settings}
    for idx in range(n_ctrl):
        s = ctrl_ds[idx]
        pred = predict_people(model, preprocess, s["image"], device)
        for name, (score_thr, mask_thr) in settings.items():
            ev = evaluate_image(s, pred, score_thr, mask_thr, match_iou)
            ov_rows[name].extend(overlap_rows_for(s, ev, name))
            evals[name].append(ev)
        r = evals["baseline"][-1]["image"]
        print(f"  [{idx + 1:3d}/{n_ctrl}] {r['image_id']}  yaya={r['num_pedestrians']}  "
              f"IoU={r['mean_iou']:.3f}  TP={r['tp']} FP={r['fp']} FN={r['fn']}")

    print("\n=== Kontrol kümesi özeti ===")
    for name, (score_thr, mask_thr) in settings.items():
        metrics, overlap = summarize(evals[name], ov_rows[name])
        print(f"  {name:12s} skor={score_thr:<4} maske={mask_thr}  IoU={metrics['mean_iou']:.4f}  "
              f"Dice={metrics['mean_dice']:.4f}  IoU>=0.5={metrics['ratio_iou_ge_0_5']:.4f}  "
              f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']}  F1={metrics['f1']:.4f}")
        if not write:
            continue
        save_experiment_summary(
            METHOD_KEY, name, "control", MODEL_NAME,
            params={**params_common, "score_threshold": score_thr, "mask_threshold": mask_thr,
                    "num_images": n_ctrl},
            metrics=metrics, overlap_metrics=overlap,
        )
        save_per_image_csv(METHOD_KEY, name, "control", [e["image"] for e in evals[name]])
        _write_csv(RESULTS_DIR / f"{METHOD_KEY}__{name}__control_per_instance.csv",
                   [r for e in evals[name] for r in e["instances"]])

    if not write:
        print("\n--limit kullanıldı: deneme koşusu, hiçbir dosya yazılmadı.")
        return

    _write_csv(RESULTS_DIR / f"{METHOD_KEY}__baseline__control_per_prediction.csv",
               [r for e in evals["baseline"] for r in e["predictions"]])
    _write_csv(RESULTS_DIR / f"{METHOD_KEY}__overlap_instances__control.csv",
               [r for name in OVERLAP_VARIANTS for r in ov_rows[name]])

    if not args.no_figures:
        from maskrcnn_figures import save_all_figures

        overlap_runs = [(f"skor eşiği {settings[n][0]}", evals[n]) for n in OVERLAP_VARIANTS]
        n_fig = save_all_figures(ctrl_ds, evals, d1_thresholds, overlap_runs, FIGURES_DIR)
        print(f"\n{n_fig} görsel -> {FIGURES_DIR}")
    print(f"Sonuçlar -> {RESULTS_DIR}")


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mask R-CNN örnek bölütleme (Adım 3 ve 5, D1, D5)")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--limit", type=int, default=None,
                   help="Her kümeden yalnızca ilk N görüntü (deneme; dosya yazmaz)")
    p.add_argument("--data-root", default=None)
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
