"""Adım 5 – Örtüşen yaya çiftlerinde üç yöntemin IoU tablosu.

Her yöntem kendi sonucunu aynı "uzun" biçimde şu dosyaya yazar:
    results/<method_key>__overlap_instances__<split>.csv

Zorunlu sütunlar:
    method_key, variant, image_id, id_a, id_b, box_iou, instance_id, iou
  - method_key : 02_semantic | 03_instance | 04_sam
  - variant    : yöntemin ayarı (ör. "baseline", "1_point", "box")
  - instance_id: çiftteki hangi yayanın IoU'su (her çift için 2 satır)

Bu betik bulduğu dosyaları birleştirir; eksik yöntem tabloda "—" görünür.

Kullanım:
    python experiments/04_prompt_sam/compare_overlap.py --split control
"""

from __future__ import annotations

import argparse
import csv
from collections import OrderedDict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
REQUIRED = ["method_key", "variant", "image_id", "id_a", "id_b", "box_iou", "instance_id", "iou"]
METHOD_ORDER = ["02_semantic", "03_instance", "04_sam"]


def load_rows(split: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in sorted(RESULTS_DIR.glob(f"*__overlap_instances__{split}.csv")):
        with path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
            if missing:
                print(f"[UYARI] {path.name} atlandı, eksik sütunlar: {missing}")
                continue
            rows.extend(reader)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="control")
    args = ap.parse_args()

    rows = load_rows(args.split)
    if not rows:
        print("Hiç örtüşme dosyası bulunamadı.")
        return

    def col_key(r: Dict[str, str]) -> Tuple[int, str, str]:
        m = r["method_key"]
        order = METHOD_ORDER.index(m) if m in METHOD_ORDER else len(METHOD_ORDER)
        return (order, m, r["variant"])

    columns = sorted({col_key(r) for r in rows})
    col_names = [f"{m} [{v}]" for _, m, v in columns]

    table: "OrderedDict[Tuple[str, int, int, int], Dict[str, object]]" = OrderedDict()
    for r in sorted(rows, key=lambda x: (x["image_id"], int(x["id_a"]), int(x["id_b"]), int(x["instance_id"]))):
        key = (r["image_id"], int(r["id_a"]), int(r["id_b"]), int(r["instance_id"]))
        entry = table.setdefault(key, {"box_iou": float(r["box_iou"])})
        _, m, v = col_key(r)
        entry[f"{m} [{v}]"] = float(r["iou"])

    out_csv = RESULTS_DIR / f"overlap_comparison__{args.split}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "pair", "instance_id", "box_iou"] + col_names)
        for (img, a, b, inst), e in table.items():
            w.writerow(
                [img, f"{a}-{b}", inst, f"{e['box_iou']:.4f}"]
                + [f"{e[c]:.4f}" if c in e else "" for c in col_names]
            )

    lines = [
        f"# Örtüşen yaya çiftleri – yöntem karşılaştırması ({args.split})",
        "",
        "| Görüntü | Çift | Yaya | Kutu IoU | " + " | ".join(col_names) + " |",
        "|---|---|---:|---:|" + "---:|" * len(col_names),
    ]
    for (img, a, b, inst), e in table.items():
        cells = [f"{e[c]:.3f}" if c in e else "—" for c in col_names]
        lines.append(f"| {img} | {a}-{b} | {inst} | {e['box_iou']:.3f} | " + " | ".join(cells) + " |")
    means = []
    for c in col_names:
        vals = [e[c] for e in table.values() if c in e]
        means.append(f"**{mean(vals):.3f}**" if vals else "—")
    lines.append("| **Ortalama** | | | | " + " | ".join(means) + " |")
    lines.append("")
    lines.append(f"Çift sayısı: {len({k[:3] for k in table})}, yaya satırı: {len(table)}")

    out_md = RESULTS_DIR / f"overlap_comparison__{args.split}.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out_csv}\n-> {out_md}")


if __name__ == "__main__":
    main()
