"""Shared dataset utilities and evaluation metrics for YZM 411 Group 7."""

from .dataset import PennFudanDataset, load_config, load_split_ids
from .metrics import (
    compute_binary_iou_dice,
    compute_box_iou,
    compute_pixel_accuracy_and_bg_ratio,
    find_overlapping_gt_pairs,
    match_instances_best_iou,
)
from .results_schema import (
    load_all_summaries,
    save_experiment_summary,
    save_per_image_csv,
)

__all__ = [
    "PennFudanDataset",
    "load_config",
    "load_split_ids",
    "compute_binary_iou_dice",
    "compute_box_iou",
    "compute_pixel_accuracy_and_bg_ratio",
    "find_overlapping_gt_pairs",
    "match_instances_best_iou",
    "save_experiment_summary",
    "save_per_image_csv",
    "load_all_summaries",
]
