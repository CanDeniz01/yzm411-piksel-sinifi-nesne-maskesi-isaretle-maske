"""Shared Penn-Fudan Pedestrian dataset loader for all team members."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .metrics import find_overlapping_gt_pairs


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "project_config.json"


def load_config(config_path: Optional[Path] = None) -> Dict[str, object]:
    """Load project configuration JSON."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_split_ids(
    split: str,
    splits_dir: Optional[Path] = None,
) -> List[str]:
    """Load image IDs for 'dev', 'control', or 'all'."""
    base = Path(splits_dir) if splits_dir else (PROJECT_ROOT / "splits")
    split_norm = split.lower().strip()
    if split_norm == "dev":
        path = base / "dev_50.txt"
    elif split_norm == "control":
        path = base / "control_120.txt"
    elif split_norm == "all":
        return load_split_ids("dev", base) + load_split_ids("control", base)
    else:
        raise ValueError(f"Unknown split '{split}'. Expected 'dev', 'control', or 'all'.")

    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_annotation_boxes(annotation_path: Path) -> List[Tuple[int, int, int, int]]:
    """Parse 1-based PASCAL annotation bounding boxes from Penn-Fudan txt file."""
    text = annotation_path.read_text(encoding="utf-8", errors="replace")
    pattern = r"Bounding box for object \d+.*?: \((\d+), (\d+)\) - \((\d+), (\d+)\)"
    return [tuple(map(int, match)) for match in re.findall(pattern, text)]  # type: ignore[misc]


def extract_instance_data(
    instance_mask: np.ndarray,
    overlap_iou_threshold: float = 0.2,
) -> Dict[str, object]:
    """Extract per-pedestrian binary masks, tight boxes [x1, y1, x2, y2], and overlaps."""
    instance_ids = [int(val) for val in np.unique(instance_mask) if val > 0]
    masks: List[np.ndarray] = []
    boxes: List[List[int]] = []

    for inst_id in instance_ids:
        binary = instance_mask == inst_id
        ys, xs = np.where(binary)
        # Convert inclusive pixel coordinates into [x1, y1, x2, y2] box format (x2/y2 exclusive).
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        masks.append(binary)
        boxes.append(box)

    overlapping_pairs = find_overlapping_gt_pairs(
        boxes=boxes,
        instance_ids=instance_ids,
        iou_threshold=overlap_iou_threshold,
    )
    return {
        "instance_ids": instance_ids,
        "instance_masks": masks,
        "boxes": boxes,
        "overlapping_pairs": overlapping_pairs,
    }


class PennFudanDataset:
    """Unified dataset wrapper ensuring all models use identical images, splits, and GT masks."""

    def __init__(
        self,
        split: str = "control",
        data_root: Optional[Path] = None,
        splits_dir: Optional[Path] = None,
        overlap_iou_threshold: float = 0.2,
    ) -> None:
        self.data_root = Path(data_root) if data_root else (PROJECT_ROOT / "data" / "PennFudanPed")
        self.images_dir = self.data_root / "PNGImages"
        self.masks_dir = self.data_root / "PedMasks"
        self.annotations_dir = self.data_root / "Annotation"
        self.overlap_iou_threshold = overlap_iou_threshold
        self.image_ids = load_split_ids(split, splits_dir=splits_dir)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        image_id = self.image_ids[idx]
        image_path = self.images_dir / f"{image_id}.png"
        mask_path = self.masks_dir / f"{image_id}_mask.png"
        anno_path = self.annotations_dir / f"{image_id}.txt"

        image = Image.open(image_path).convert("RGB")
        instance_mask = np.array(Image.open(mask_path), dtype=np.uint8)
        semantic_mask = instance_mask > 0

        inst_data = extract_instance_data(
            instance_mask,
            overlap_iou_threshold=self.overlap_iou_threshold,
        )

        return {
            "image_id": image_id,
            "image": image,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "annotation_path": str(anno_path),
            "semantic_mask": semantic_mask,
            "raw_instance_mask": instance_mask,
            **inst_data,
        }
