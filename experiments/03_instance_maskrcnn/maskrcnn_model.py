"""Mask R-CNN modelini yükler ve yaya tahminlerini üretir; tahmin–gerçek eşleştirme ayrıntıları."""

from __future__ import annotations

import time
from typing import Dict, List, Sequence

import numpy as np
import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn

from src import compute_binary_iou_dice

MODEL_NAME = "torchvision/maskrcnn_resnet50_fpn"
WEIGHTS = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
PERSON_LABEL = 1  # COCO sınıf listesinde "person"


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_maskrcnn(device: torch.device):
    """COCO ön eğitimli Mask R-CNN'i ve ön işleme fonksiyonunu döndürür."""
    if WEIGHTS.meta["categories"][PERSON_LABEL] != "person":
        raise RuntimeError("COCO ağırlıklarında 1 numaralı sınıf 'person' değil.")
    model = maskrcnn_resnet50_fpn(weights=WEIGHTS).to(device).eval()
    return model, WEIGHTS.transforms()


@torch.no_grad()
def predict_people(model, preprocess, image, device: torch.device) -> Dict[str, object]:
    """Bir görüntüdeki yaya tahminleri: skorlar (N,) ve yumuşak maskeler (N, H, W), skora göre sıralı.

    Burada skor ya da maske eşiği uygulanmaz. Model her görüntüde bir kez çalışır, D1 ve D5'in
    bütün eşikleri aynı ham çıktıya sonradan uygulanır. (Modelin kendi alt sınırı skor 0,05'tir.
    NMS yüksek skordan düşüğe ilerlediği için skor eşiğini sonradan uygulamak, modele baştan
    vermekle aynı sonucu verir.)
    """
    x = preprocess(image).to(device)
    t0 = time.perf_counter()
    out = model([x])[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t0

    keep = out["labels"] == PERSON_LABEL
    return {
        "scores": out["scores"][keep].cpu().numpy(),
        "soft_masks": out["masks"][keep, 0].cpu().numpy(),
        "infer_sec": infer_sec,
    }


def apply_thresholds(pred: Dict[str, object], score_thr: float, mask_thr: float) -> Dict[str, object]:
    """Skor eşiğini (D5) ve maske ikili eşiğini (D1) ham çıktıya uygular."""
    keep = np.flatnonzero(pred["scores"] >= score_thr)
    return {
        "scores": [float(pred["scores"][i]) for i in keep],
        "masks": [pred["soft_masks"][i] >= mask_thr for i in keep],
    }


def match_details(
    pred_masks: Sequence[np.ndarray],
    scores: Sequence[float],
    gt_masks: Sequence[np.ndarray],
    iou_threshold: float,
) -> Dict[str, List]:
    """Ortak `match_instances_best_iou` ile aynı kuralı izler, ek olarak *hangi* tahminin eşleştiğini verir.

    - best_pred[g] : g yayasıyla IoU'su en yüksek tahminin sırası (tahmin yoksa -1)
    - pred_to_gt[p]: p tahmininin 1-1 eşleştiği yaya (FP ise -1)
    - pred_best_iou[p], pred_best_gt[p]: p tahmininin en çok örtüştüğü yaya
    """
    n_p, n_g = len(pred_masks), len(gt_masks)
    iou = np.zeros((n_p, n_g))
    for p in range(n_p):
        for g in range(n_g):
            iou[p, g] = compute_binary_iou_dice(pred_masks[p], gt_masks[g])[0]

    pred_to_gt = [-1] * n_p
    free = set(range(n_g))
    for p in sorted(range(n_p), key=lambda i: scores[i], reverse=True):
        candidates = [g for g in free if iou[p, g] >= iou_threshold]
        if candidates:
            g = max(candidates, key=lambda j: iou[p, j])
            pred_to_gt[p] = g
            free.remove(g)

    return {
        "best_pred": [int(iou[:, g].argmax()) if n_p else -1 for g in range(n_g)],
        "pred_to_gt": pred_to_gt,
        "pred_best_iou": [float(iou[p].max()) for p in range(n_p)],
        "pred_best_gt": [int(iou[p].argmax()) for p in range(n_p)],
    }
