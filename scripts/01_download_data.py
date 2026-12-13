"""Download and extract the Penn-Fudan Pedestrian dataset from the official source."""

from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_config


def main() -> None:
    cfg = load_config()
    dataset_cfg = cfg["dataset"]
    zip_url = str(dataset_cfg["zip_url"])
    root_dir = PROJECT_ROOT / str(dataset_cfg["root_dir"])
    data_dir = root_dir.parent
    zip_path = data_dir / "PennFudanPed.zip"

    png_dir = root_dir / "PNGImages"
    if png_dir.exists() and len(list(png_dir.glob("*.png"))) == 170:
        print(f"Dataset already exists at {root_dir} (170 images found). Skipping download.")
        return

    data_dir.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        print(f"Downloading {zip_url} -> {zip_path} ...")
        req = urllib.request.Request(zip_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        print(f"Downloaded {zip_path.stat().st_size:,} bytes.")

    print(f"Extracting {zip_path} -> {data_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    print(f"Done. Extracted dataset to {root_dir}")


if __name__ == "__main__":
    main()
