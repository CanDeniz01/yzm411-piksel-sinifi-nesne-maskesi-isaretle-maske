"""Canonical evaluation metrics shared across all segmentation methods."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np


def compute_binary_iou_dice(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> Tuple[float, float]:
    """Compute IoU and Dice score between two binary masks."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred={pred.shape}, gt={gt.shape}")

    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())

    if union == 0:
        return 1.0, 1.0

    iou = intersection / union
    denom = pred_sum + gt_sum
    dice = (2.0 * intersection / denom) if denom > 0 else 1.0
    return float(iou), float(dice)


def compute_pixel_accuracy_and_bg_ratio(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> Tuple[float, float]:
    """Compute overall pixel accuracy and ground-truth background pixel ratio."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred={pred.shape}, gt={gt.shape}")

    pixel_acc = float(np.mean(pred == gt))
    bg_ratio = float(np.mean(~gt))
    return pixel_acc, bg_ratio


def compute_box_iou(
    box_a: Sequence[float],
    box_b: Sequence[float],
) -> float:
    """Compute IoU between two [x1, y1, x2, y2] bounding boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
        0.0, float(box_a[3]) - float(box_a[1])
    )
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
        0.0, float(box_b[3]) - float(box_b[1])
    )
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0.0 else 0.0


def find_overlapping_gt_pairs(
    boxes: Sequence[Sequence[float]],
    instance_ids: Optional[Sequence[int]] = None,
    iou_threshold: float = 0.2,
) -> List[Tuple[int, int, float]]:
    """Return ground-truth pedestrian pairs whose bounding box IoU exceeds threshold."""
    ids = list(instance_ids) if instance_ids is not None else list(range(1, len(boxes) + 1))
    pairs: List[Tuple[int, int, float]] = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            iou = compute_box_iou(boxes[i], boxes[j])
            if iou > iou_threshold:
                pairs.append((int(ids[i]), int(ids[j]), float(iou)))
    return pairs


def match_instances_best_iou(
    pred_masks: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
    pred_scores: Optional[Sequence[float]] = None,
    iou_threshold: float = 0.5,
) -> Dict[str, object]:
    """Evaluate predicted instance masks against ground-truth instance masks.

    Computes both:
    - Per-GT best IoU and Dice (for "her gerçek yaya için en iyi IoU")
    - Greedy 1-to-1 matching at `iou_threshold` for TP, FP, FN counts.
    """
    num_gt = len(gt_masks)
    num_pred = len(pred_masks)

    if num_gt == 0:
        return {
            "best_ious": [],
            "best_dices": [],
            "matched_gt_ratio": 1.0,
            "tp": 0,
            "fp": num_pred,
            "fn": 0,
        }

    if num_pred == 0:
        return {
            "best_ious": [0.0] * num_gt,
            "best_dices": [0.0] * num_gt,
            "matched_gt_ratio": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": num_gt,
        }

    iou_matrix = np.zeros((num_pred, num_gt), dtype=np.float64)
    dice_matrix = np.zeros((num_pred, num_gt), dtype=np.float64)
    for p_idx, pm in enumerate(pred_masks):
        for g_idx, gm in enumerate(gt_masks):
            iou, dice = compute_binary_iou_dice(pm, gm)
            iou_matrix[p_idx, g_idx] = iou
            dice_matrix[p_idx, g_idx] = dice

    best_pred_idx = np.argmax(iou_matrix, axis=0)
    best_ious = [float(iou_matrix[best_pred_idx[g], g]) for g in range(num_gt)]
    best_dices = [float(dice_matrix[best_pred_idx[g], g]) for g in range(num_gt)]

    # Greedy 1-to-1 matching ordered by prediction score (descending) if provided.
    order: Iterable[int]
    if pred_scores is not None:
        order = sorted(range(num_pred), key=lambda idx: float(pred_scores[idx]), reverse=True)
    else:
        order = sorted(range(num_pred), key=lambda idx: float(iou_matrix[idx].max()), reverse=True)

    used_gt = set()
    tp = 0
    for p_idx in order:
        best_g = -1
        best_iou = iou_threshold
        for g_idx in range(num_gt):
            if g_idx in used_gt:
                continue
            if iou_matrix[p_idx, g_idx] >= best_iou:
                best_iou = float(iou_matrix[p_idx, g_idx])
                best_g = g_idx
        if best_g != -1:
            used_gt.add(best_g)
            tp += 1

    fp = num_pred - tp
    fn = num_gt - tp
    matched_gt_ratio = sum(iou >= iou_threshold for iou in best_ious) / num_gt

    return {
        "best_ious": best_ious,
        "best_dices": best_dices,
        "matched_gt_ratio": float(matched_gt_ratio),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }
