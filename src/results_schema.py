"""Standardized result saving & loading schema so all 3 methods merge cleanly."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def save_experiment_summary(
    method_key: str,
    experiment_id: str,
    split: str,
    model_name: str,
    params: Dict[str, Any],
    metrics: Dict[str, Any],
    overlap_metrics: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
) -> Path:
    """Save a standardized JSON summary for a model/experiment run.

    Example filenames:
      results/02_semantic__baseline__control.json
      results/03_instance__D1_mask0.3__control.json
      results/04_sam__D2_box__control.json
    """
    target_dir = Path(output_dir) if output_dir else RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "method_key": method_key,
        "experiment_id": experiment_id,
        "split": split,
        "model_name": model_name,
        "params": params,
        "metrics": metrics,
        "overlap_metrics": overlap_metrics or {},
    }
    out_path = target_dir / f"{method_key}__{experiment_id}__{split}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def save_per_image_csv(
    method_key: str,
    experiment_id: str,
    split: str,
    rows: List[Dict[str, Any]],
    output_dir: Optional[Path] = None,
) -> Path:
    """Save per-image evaluation rows with a consistent column structure."""
    if not rows:
        raise ValueError("rows must be a non-empty list of dicts.")
    target_dir = Path(output_dir) if output_dir else RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    out_path = target_dir / f"{method_key}__{experiment_id}__{split}_per_image.csv"
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def load_all_summaries(results_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load all standardized summary JSON files for final 3-method comparison."""
    target_dir = Path(results_dir) if results_dir else RESULTS_DIR
    if not target_dir.exists():
        return []
    summaries: List[Dict[str, Any]] = []
    for path in sorted(target_dir.glob("*.json")):
        summaries.append(json.loads(path.read_text(encoding="utf-8")))
    return summaries
