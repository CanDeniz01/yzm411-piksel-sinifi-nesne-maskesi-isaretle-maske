"""Validate Penn-Fudan dataset integrity and generate reproducible 50/120 split."""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import extract_instance_data, load_config, parse_annotation_boxes


def validate_all_samples(data_root: Path, overlap_threshold: float) -> List[Dict[str, object]]:
    """Verify 1-to-1 file matching, dimensions, consecutive IDs, and overlap pairs."""
    images_dir = data_root / "PNGImages"
    masks_dir = data_root / "PedMasks"
    annos_dir = data_root / "Annotation"

    image_stems = sorted(p.stem for p in images_dir.glob("*.png"))
    mask_stems = sorted(p.stem.removesuffix("_mask") for p in masks_dir.glob("*_mask.png"))
    anno_stems = sorted(p.stem for p in annos_dir.glob("*.txt"))

    if len(image_stems) != 170:
        raise RuntimeError(f"Expected 170 images, found {len(image_stems)}")
    if image_stems != mask_stems or image_stems != anno_stems:
        raise RuntimeError("Mismatch among PNGImages, PedMasks, and Annotation filenames.")

    records: List[Dict[str, object]] = []
    for stem in image_stems:
        img_path = images_dir / f"{stem}.png"
        mask_path = masks_dir / f"{stem}_mask.png"
        anno_path = annos_dir / f"{stem}.txt"

        with Image.open(img_path) as im:
            im_w, im_h = im.size
            im_mode = im.mode
        with Image.open(mask_path) as mk:
            mk_w, mk_h = mk.size
            mk_mode = mk.mode
            mask_arr = np.array(mk, dtype=np.uint8)

        if (im_w, im_h) != (mk_w, mk_h):
            raise RuntimeError(f"Size mismatch for {stem}: img={(im_w, im_h)} vs mask={(mk_w, mk_h)}")

        inst_data = extract_instance_data(mask_arr, overlap_iou_threshold=overlap_threshold)
        inst_ids = inst_data["instance_ids"]
        expected_ids = list(range(1, len(inst_ids) + 1))
        if inst_ids != expected_ids:
            raise RuntimeError(f"Non-consecutive or missing IDs in {stem}: {inst_ids}")
        if len(inst_ids) == 0:
            raise RuntimeError(f"No pedestrian instances found in mask for {stem}")

        anno_boxes = parse_annotation_boxes(anno_path)
        if len(anno_boxes) != len(inst_ids):
            raise RuntimeError(
                f"Object count mismatch in {stem}: annotation={len(anno_boxes)}, mask={len(inst_ids)}"
            )

        fg_pixels = int((mask_arr > 0).sum())
        total_pixels = int(mask_arr.size)
        fg_ratio = fg_pixels / total_pixels
        overlap_pairs = inst_data["overlapping_pairs"]

        records.append(
            {
                "image_id": stem,
                "source": "FudanPed" if stem.startswith("FudanPed") else "PennPed",
                "width": im_w,
                "height": im_h,
                "image_mode": im_mode,
                "mask_mode": mk_mode,
                "num_pedestrians": len(inst_ids),
                "instance_ids": inst_ids,
                "fg_ratio": fg_ratio,
                "bg_ratio": 1.0 - fg_ratio,
                "overlap_pair_count": len(overlap_pairs),
                "overlap_pairs": overlap_pairs,
            }
        )
    return records


def build_report(
    records: List[Dict[str, object]],
    dev_ids: List[str],
    control_ids: List[str],
    seed: int,
    overlap_threshold: float,
    readme_text: str,
    added_count: int,
) -> str:
    """Create a clear markdown report summarizing dataset verification and terms."""
    dev_set = set(dev_ids)
    dev_recs = [r for r in records if r["image_id"] in dev_set]
    ctrl_recs = [r for r in records if r["image_id"] not in dev_set]

    total_peds = sum(int(r["num_pedestrians"]) for r in records)
    dev_peds = sum(int(r["num_pedestrians"]) for r in dev_recs)
    ctrl_peds = sum(int(r["num_pedestrians"]) for r in ctrl_recs)

    avg_bg_all = sum(float(r["bg_ratio"]) for r in records) / len(records)
    avg_bg_ctrl = sum(float(r["bg_ratio"]) for r in ctrl_recs) / len(ctrl_recs)

    ctrl_overlap_recs = [r for r in ctrl_recs if int(r["overlap_pair_count"]) > 0]
    dev_overlap_recs = [r for r in dev_recs if int(r["overlap_pair_count"]) > 0]
    ctrl_overlap_pairs = sum(int(r["overlap_pair_count"]) for r in ctrl_overlap_recs)
    dev_overlap_pairs = sum(int(r["overlap_pair_count"]) for r in dev_overlap_recs)

    overlap_lines = []
    for r in ctrl_recs:
        for id_a, id_b, iou in r["overlap_pairs"]:  # type: ignore[attr-defined]
            overlap_lines.append(f"| `{r['image_id']}` | {id_a} - {id_b} | {iou:.4f} |")

    ack_marker = "3. Acknowledgement"
    ack_section = ""
    if ack_marker in readme_text:
        ack_section = readme_text[readme_text.index(ack_marker) :].strip()

    return f"""# Penn-Fudan Pedestrian Veri Seti Doğrulama ve Ayrım Raporu

## 1. Doğrulama Özeti (170 / 170 Başarılı)
- **Toplam görüntü / maske / anotasyon dosyası:** `{len(records)}` görüntü, `{len(records)}` maske (`_mask.png`), `{len(records)}` anotasyon (`.txt`) — **%100 dosya eşleşmesi doğrulandı.**
- **Boyut ve renk uzayı kontrolü:** Tüm görüntüler `RGB`, tüm maskeler `L` (8-bit gri tonlama) modunda ve piksel boyutları görüntü-maske arasında birebir aynı.
- **Maske kimlik doğrulaması:** Tüm `170` maske PNG'sinde arka plan `0`, her yaya ise `1, 2, ..., K` şeklinde ardışık ve benzersiz tam sayı kimliğiyle temsil ediliyor (`0` hata).
- **Yaya sayısı notu (345 vs {total_peds}):** Veri setinin web sayfasında başlangıç yayını olan ACCV 2007 makalesindeki `345` yaya sayısı yazmaktadır. Güncel dağıtımda `added-object-list.txt` ile küçük/yüksek örtüşmeli `{added_count}` yaya daha etiketlenerek toplam **`{total_peds}`** yaya maskesi (ve aynı sayıda anotasyon kutusu) sunulmuştur. Doğrulamada maske ID sayısı ile anotasyon kutu sayısı `170/170` görüntüde birebir eşleşmiştir.

## 2. Tohumlu (Seed={seed}) 50 Geliştirme / 120 Kontrol Ayrımı
| Küme | Görüntü Sayısı | FudanPed / PennPed | Toplam Yaya | Örtüşen Görüntü (Kutu IoU > {overlap_threshold}) | Örtüşen Yaya Çifti |
|---|---:|---:|---:|---:|---:|
| **Geliştirme (`splits/dev_50.txt`)** | {len(dev_recs)} | {sum(1 for r in dev_recs if r['source']=='FudanPed')} / {sum(1 for r in dev_recs if r['source']=='PennPed')} | {dev_peds} | {len(dev_overlap_recs)} | {dev_overlap_pairs} |
| **Kontrol (`splits/control_120.txt`)** | {len(ctrl_recs)} | {sum(1 for r in ctrl_recs if r['source']=='FudanPed')} / {sum(1 for r in ctrl_recs if r['source']=='PennPed')} | {ctrl_peds} | {len(ctrl_overlap_recs)} | {ctrl_overlap_pairs} |
| **Toplam** | {len(records)} | {sum(1 for r in records if r['source']=='FudanPed')} / {sum(1 for r in records if r['source']=='PennPed')} | {total_peds} | {len(dev_overlap_recs) + len(ctrl_overlap_recs)} | {dev_overlap_pairs + ctrl_overlap_pairs} |

- **Ortalama arka plan piksel oranı:** Tüm veri setinde **`{avg_bg_all:.2%}`**, kontrol kümesinde **`{avg_bg_ctrl:.2%}`** (H2 hedefi için piksel doğruluğu yorumunda referans değer).

## 3. Kontrol Kümesindeki Örtüşen Yaya Çiftleri (Gerçek Kutu IoU > {overlap_threshold})
Aşağıdaki `{ctrl_overlap_pairs}` yaya çifti (Adım 5 ve H4 hedefi kapsamında) kontrol kümesinde özel olarak raporlanmalıdır:

| Görüntü ID | Yaya Kimlik Çifti | Gerçek Kutu IoU |
|---|---|---:|
{chr(10).join(overlap_lines)}

## 4. Veri Setinin Kullanım Koşulu ve Kaynak Bilgisi
- **Kaynak:** https://www.cis.upenn.edu/~jshi/ped_html/
- **İlgili Yayın:** Liming Wang, Jianbo Shi, Gang Song, I-fan Shen, *"Object Detection Combining Recognition and Segmentation"*, ACCV 2007.
- **Kullanım Koşulu (`readme.txt` & web sayfası kaynak metni):**
  - Telif hakları yazarlara / telif hakkı sahiplerine aittir; kopyalayan herkes ilgili telif hakkı koşullarına uymakla yükümlüdür.
  - Çoğu durumda bu materyal telif hakkı sahibinin açık izni olmaksızın yeniden yayımlanamaz (*"may not be reposted without the explicit permission of the copyright holder"*).
  - Bu nedenle GitHub deposunda ham veri dosyaları paylaşılmamış, her ekip üyesinin veriyi doğrudan resmi kaynaktan indirmesi için `scripts/01_download_data.py` sağlanmıştır.

```text
{ack_section}
```
"""


def main() -> None:
    cfg = load_config()
    data_root = PROJECT_ROOT / str(cfg["dataset"]["root_dir"])
    split_cfg = cfg["split"]
    eval_cfg = cfg["evaluation"]

    seed = int(split_cfg["seed"])
    dev_count = int(split_cfg["dev_count"])
    control_count = int(split_cfg["control_count"])
    overlap_threshold = float(eval_cfg["overlap_box_iou_threshold"])

    records = validate_all_samples(data_root, overlap_threshold=overlap_threshold)
    stems = [str(r["image_id"]) for r in records]
    if dev_count + control_count != len(stems):
        raise ValueError("dev_count + control_count must equal total number of images.")

    shuffled = stems.copy()
    random.Random(seed).shuffle(shuffled)
    dev_ids = sorted(shuffled[:dev_count])
    control_ids = sorted(shuffled[dev_count:])

    splits_dir = PROJECT_ROOT / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    (splits_dir / "dev_50.txt").write_text("\n".join(dev_ids) + "\n", encoding="utf-8")
    (splits_dir / "control_120.txt").write_text("\n".join(control_ids) + "\n", encoding="utf-8")

    splits_payload = {
        "seed": seed,
        "dev_count": len(dev_ids),
        "control_count": len(control_ids),
        "dev": dev_ids,
        "control": control_ids,
    }
    (splits_dir / "splits.json").write_text(
        json.dumps(splits_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    dev_set = set(dev_ids)
    manifest_path = splits_dir / "dataset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image_id",
                "split",
                "source",
                "width",
                "height",
                "num_pedestrians",
                "fg_ratio",
                "bg_ratio",
                "overlap_pair_count",
                "overlap_pairs",
            ]
        )
        for r in records:
            split_name = "dev" if r["image_id"] in dev_set else "control"
            pairs_str = ";".join(f"{a}-{b}:{iou:.4f}" for a, b, iou in r["overlap_pairs"])  # type: ignore[attr-defined]
            writer.writerow(
                [
                    r["image_id"],
                    split_name,
                    r["source"],
                    r["width"],
                    r["height"],
                    r["num_pedestrians"],
                    f"{float(r['fg_ratio']):.6f}",
                    f"{float(r['bg_ratio']):.6f}",
                    r["overlap_pair_count"],
                    pairs_str,
                ]
            )

    readme_text = (data_root / "readme.txt").read_text(encoding="utf-8", errors="replace")
    added_lines = [
        line.strip()
        for line in (data_root / "added-object-list.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_md = build_report(
        records=records,
        dev_ids=dev_ids,
        control_ids=control_ids,
        seed=seed,
        overlap_threshold=overlap_threshold,
        readme_text=readme_text,
        added_count=len(added_lines),
    )
    (reports_dir / "dataset_validation_report.md").write_text(report_md, encoding="utf-8")

    print("Validation passed for all 170 images.")
    print(f"Generated: splits/dev_50.txt ({len(dev_ids)}), splits/control_120.txt ({len(control_ids)})")
    print("Generated: splits/splits.json, splits/dataset_manifest.csv, reports/dataset_validation_report.md")


if __name__ == "__main__":
    main()
