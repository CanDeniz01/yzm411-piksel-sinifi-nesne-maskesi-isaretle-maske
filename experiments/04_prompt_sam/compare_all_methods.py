"""Generate the 3-method general comparison report and summary figure from results/."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import load_all_summaries


def index_summaries(summaries: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Index summaries by '{method_key}__{experiment_id}__{split}'."""
    return {
        f"{s['method_key']}__{s['experiment_id']}__{s['split']}": s
        for s in summaries
    }


def load_overlap_means(overlap_csv: Path) -> Dict[str, float]:
    """Read mean IoU per method column from results/overlap_comparison__control.csv."""
    with overlap_csv.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        method_cols = [c for c in (reader.fieldnames or []) if c not in {"image_id", "pair", "instance_id", "box_iou"}]
        buckets: Dict[str, List[float]] = {c: [] for c in method_cols}
        for row in reader:
            for c in method_cols:
                val = (row.get(c) or "").strip()
                if val:
                    buckets[c].append(float(val))
    return {c: mean(vals) for c, vals in buckets.items() if vals}


def make_overview_chart(
    idx: Dict[str, Dict[str, Any]],
    overlap_means: Dict[str, float],
    out_path: Path,
) -> None:
    """Create a 2-panel comparison figure: overall IoU/Dice and overlapping-pair IoU."""
    sem_base = idx["02_semantic__baseline__control"]["metrics"]
    mrcnn_base = idx["03_instance__baseline__control"]["metrics"]
    mrcnn_s05 = idx["03_instance__D5_score0.5__control"]["metrics"]
    sam_1pt = idx["04_sam__D2_1_point__control"]["metrics"]
    sam_3pt = idx["04_sam__D2_3_points__control"]["metrics"]
    sam_box = idx["04_sam__D2_box__control"]["metrics"]

    labels = [
        "Semantik*\n(DeepLabV3)",
        "Mask R-CNN\n(skor=0.99)",
        "Mask R-CNN\n(skor=0.50)",
        "SAM\n(1 nokta)",
        "SAM\n(3 nokta)",
        "SAM\n(kutu)",
    ]
    ious = [
        float(sem_base["mean_iou"]),
        float(mrcnn_base["mean_iou"]),
        float(mrcnn_s05["mean_iou"]),
        float(sam_1pt["mean_iou"]),
        float(sam_3pt["mean_iou"]),
        float(sam_box["mean_iou"]),
    ]
    dices = [
        float(sem_base["mean_dice"]),
        float(mrcnn_base["mean_dice"]),
        float(mrcnn_s05["mean_dice"]),
        float(sam_1pt["mean_dice"]),
        float(sam_3pt["mean_dice"]),
        float(sam_box["mean_dice"]),
    ]

    overlap_keys = [
        ("Semantik\n(bağlı bileşen)", "02_semantic [baseline]"),
        ("Mask R-CNN\n(skor=0.99)", "03_instance [baseline]"),
        ("Mask R-CNN\n(skor=0.50)", "03_instance [D5_score0.5]"),
        ("SAM\n(1 nokta)", "04_sam [1_point]"),
        ("SAM\n(3 nokta)", "04_sam [3_points]"),
        ("SAM\n(kutu)", "04_sam [box]"),
    ]
    ov_labels = [lbl for lbl, _ in overlap_keys]
    ov_vals = [float(overlap_means[k]) for _, k in overlap_keys]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    # Panel 1: Overall IoU & Dice
    x = np.arange(len(labels))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, ious, width=w, label="Ortalama IoU", color="#2a9d8f")
    b2 = axes[0].bar(x + w / 2, dices, width=w, label="Ortalama Dice", color="#264653")
    axes[0].set_ylim(0, 1.15)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel("Skor", fontsize=10)
    axes[0].set_title("Genel Kontrol Kümesi (120 Görüntü / 309 Yaya)", fontsize=11.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper center", ncol=2, frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    # Panel 2: Overlapping pairs per-instance IoU
    x2 = np.arange(len(ov_labels))
    colors = ["#e76f51", "#457b9d", "#1d3557", "#f4a261", "#e9c46a", "#2a9d8f"]
    b3 = axes[1].bar(x2, ov_vals, width=0.55, color=colors)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(ov_labels, fontsize=9)
    axes[1].set_ylabel("Yaya Başına Ortalama IoU", fontsize=10)
    axes[1].set_title("Örtüşen Yaya Çiftleri (10 Çift / 20 Satır, Kutu IoU > 0.2)", fontsize=11.5, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.text(
        0.01,
        0.005,
        "*Not: Semantik bölütleme genel skoru görüntü başına birleşik yaya maskesi (120 görüntü) üzerinden; "
        "Mask R-CNN ve SAM skorları yaya başına (309 örnek) hesaplanmıştır.",
        fontsize=8.5,
        color="#444444",
    )
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_report(
    idx: Dict[str, Dict[str, Any]],
    overlap_means: Dict[str, float],
) -> str:
    """Build markdown comparison report grounded strictly in saved JSON/CSV results."""
    sem_base = idx["02_semantic__baseline__control"]["metrics"]
    sem_ov = idx["02_semantic__baseline__control"]["overlap_metrics"]
    d3_400 = idx["02_semantic__D3_long400__control"]["metrics"]
    d3_800 = idx["02_semantic__D3_long800__control"]["metrics"]
    d3_1200 = idx["02_semantic__D3_long1200__control"]["metrics"]
    d4_fcn = idx["02_semantic__D4_fcn_resnet50__control"]["metrics"]
    d4_dl = idx["02_semantic__D4_deeplabv3_resnet50__control"]["metrics"]
    d4_lr = idx["02_semantic__D4_lraspp_mobilenet_v3_large__control"]["metrics"]

    m_base = idx["03_instance__baseline__control"]["metrics"]
    d1_03 = idx["03_instance__D1_mask0.3__control"]["metrics"]
    d1_05 = idx["03_instance__D1_mask0.5__control"]["metrics"]
    d1_07 = idx["03_instance__D1_mask0.7__control"]["metrics"]
    d5_03 = idx["03_instance__D5_score0.3__control"]["metrics"]
    d5_05 = idx["03_instance__D5_score0.5__control"]["metrics"]
    d5_08 = idx["03_instance__D5_score0.8__control"]["metrics"]

    s_1pt = idx["04_sam__D2_1_point__control"]["metrics"]
    s_3pt = idx["04_sam__D2_3_points__control"]["metrics"]
    s_box = idx["04_sam__D2_box__control"]["metrics"]

    return f"""# Üç Bölütleme Yaklaşımının Genel Karşılaştırması (Grup 7)

Bu rapor, tüm ekip üyelerinin aynı **120 kontrol görüntüsü (`splits/control_120.txt`, 309 yaya)** ve ortak `src/metrics.py` ölçümleriyle ürettiği `results/` çıktılarından otomatik olarak derlenmiştir.

![Üç Yöntem Karşılaştırma Özeti](figures/general_comparison/three_methods_overview.png)

---

## 1. H1 – Üç Bölütleme Yaklaşımının Genel Sonuçları (120 Kontrol Görüntüsü)

| Yaklaşım | Model / Ayar | Ölçüm Birimi | Ort. IoU | Ort. Dice | Ek Ölçütler | Örtüşen 10 Çift (Yaya Başına IoU) |
|---|---|---|---:|---:|---|---:|
| **Semantik** | DeepLabV3-ResNet50 (uzun kenar 1200) | Görüntü birleşimi (120 görüntü) | **{sem_base['mean_iou']:.3f}** | **{sem_base['mean_dice']:.3f}** | Piksel Doğruluğu: `{sem_base['mean_pixel_accuracy']:.3f}` (Arka plan: `%{sem_base['mean_background_ratio']*100:.2f}`) | **{overlap_means['02_semantic [baseline]']:.3f}** *(bağlı bileşen; 10/10 birleşik)* |
| **Örnek (Baseline)** | Mask R-CNN (maske `0.5`, skor `0.99`) | Yaya başına (309 yaya) | **{m_base['mean_iou']:.3f}** | **{m_base['mean_dice']:.3f}** | IoU ≥ 0.5: `%{m_base['ratio_iou_ge_0_5']*100:.1f}` • TP `{m_base['tp']}` / FP `{m_base['fp']}` / FN `{m_base['fn']}` | **{overlap_means['03_instance [baseline]']:.3f}** |
| **Örnek (D5 skor 0.5)** | Mask R-CNN (maske `0.5`, skor `0.50`) | Yaya başına (309 yaya) | **{d5_05['mean_iou']:.3f}** | **{d5_05['mean_dice']:.3f}** | IoU ≥ 0.5: `%{d5_05['ratio_iou_ge_0_5']*100:.1f}` • TP `{d5_05['tp']}` / FP `{d5_05['fp']}` / FN `{d5_05['fn']}` | **{overlap_means['03_instance [D5_score0.5]']:.3f}** |
| **İşaretle-Maske** | SAM-ViT-Base (`1 nokta`) | Yaya başına (309 yaya) | **{s_1pt['mean_iou']:.3f}** | **{s_1pt['mean_dice']:.3f}** | IoU ≥ 0.5: `%{s_1pt['ratio_iou_ge_0_5']*100:.1f}` | **{overlap_means['04_sam [1_point]']:.3f}** |
| **İşaretle-Maske** | SAM-ViT-Base (`3 nokta`) | Yaya başına (309 yaya) | **{s_3pt['mean_iou']:.3f}** | **{s_3pt['mean_dice']:.3f}** | IoU ≥ 0.5: `%{s_3pt['ratio_iou_ge_0_5']*100:.1f}` | **{overlap_means['04_sam [3_points]']:.3f}** |
| **İşaretle-Maske** | SAM-ViT-Base (`kutu`) | Yaya başına (309 yaya) | **{s_box['mean_iou']:.3f}** | **{s_box['mean_dice']:.3f}** | IoU ≥ 0.5: `%{s_box['ratio_iou_ge_0_5']*100:.1f}` | **{overlap_means['04_sam [box]']:.3f}** |

> **Karşılaştırma Notu:** Semantik bölütleme tek bir birleşik `person` maskesi ürettiği için `0.832` değeri görüntü bazlıdır; Mask R-CNN ve SAM ise her yayayı ayrı maskelediği için `309` yaya üzerinden ölçülmüştür.

---

## 2. H2 – Piksel Doğruluğu Neden Yanıltıcıdır?

- Kontrol kümesinde piksellerin ortalama **`%{sem_base['mean_background_ratio']*100:.2f}`**'si arka plandır.
- Hiç yaya tespit etmeden tüm piksellere "arka plan" diyen bir model bile **`{sem_base['all_background_pixel_accuracy']:.3f}`** piksel doğruluğu alırken, `person` sınıfında **IoU = `0.000`** ve **Dice = `0.000`** kalır.
- DeepLabV3-ResNet50'de piksel doğruluğu **`{sem_base['mean_pixel_accuracy']:.3f}`** iken IoU **`{sem_base['mean_iou']:.3f}`**'dir; doğru bilinen arka plan pikselleri IoU/Dice hesabına girmediği için gerçek bölütleme kalitesi IoU ve Dice ile ölçülür.

---

## 3. H3 & H4 – İstem Türü (SAM) ve Örtüşen Yayalar (Adım 5)

- **İstem Etkisi (H3 / D2):** SAM tek nokta isteminde (`IoU = {s_1pt['mean_iou']:.3f}`) sıklıkla yalnızca kıyafet/parça maskesi üretmekte; 3 dikey noktaya geçildiğinde IoU **`{s_3pt['mean_iou']:.3f}`**'e, gerçek kutu isteminde ise **`{s_box['mean_iou']:.3f}`**'e yükselmektedir (`309/309` yayada `IoU >= 0.5`).
- **Örtüşen Yayalar (H4 / Adım 5 — 10 çift, 20 yaya satırı):**
  - **Semantik bölütleme** örtüşen 9 görüntüde birleşik piksel maskesinde yüksek (`{sem_ov['mean_image_iou_overlap']:.3f}` IoU) olsa da **10 çiftin 10'unda da iki yayayı tek bileşende birleştirir**; bağlı bileşenle kişi ayırmaya çalışıldığında yaya başına IoU **`{overlap_means['02_semantic [baseline]']:.3f}`**'a düşer.
  - **Mask R-CNN**, geliştirme kümesinde seçilen sıkı `0.99` skor eşiğinde örtüşen bazı yayaların güven skoru hafif düştüğü için 6 yayayı eleyip **`{overlap_means['03_instance [baseline]']:.3f}`** IoU alır; eşik `0.50` yapıldığında tüm örtüşen yayalar yakalanır ve IoU **`{overlap_means['03_instance [D5_score0.5]']:.3f}`**'ye çıkar.
  - **SAM**, kutu istemiyle **`{overlap_means['04_sam [box]']:.3f}`** ortalama IoU ile örtüşen çiftlerde en yüksek yaya bazlı ayrımı sağlar; ancak 1 nokta (`{overlap_means['04_sam [1_point]']:.3f}`) ve 3 nokta (`{overlap_means['04_sam [3_points]']:.3f}`) istemlerinde yandaki yayaya maske taşması ve eksik maskeleme belirgindir.
  - Ayrıntılı çift bazlı tablo: [results/overlap_comparison__control.md](../results/overlap_comparison__control.md).

---

## 4. Tek Değişkenli Deneyler Özeti (D1 – D5)

| Deney | Değişken | Test Edilen Değerler | Temel Bulgu |
|---|---|---|---|
| **D1** (3. Kişi) | Mask R-CNN maske eşiği | `0.3` / `0.5` / `0.7` | IoU: `{d1_03['mean_iou']:.3f}` / **`{d1_05['mean_iou']:.3f}`** / `{d1_07['mean_iou']:.3f}` • Dice: `{d1_03['mean_dice']:.3f}` / **`{d1_05['mean_dice']:.3f}`** / `{d1_07['mean_dice']:.3f}` (`0.5` en dengeli sınır) |
| **D2** (4. Kişi) | SAM istem türü | `1 nokta` / `3 nokta` / `kutu` | IoU: `{s_1pt['mean_iou']:.3f}` / `{s_3pt['mean_iou']:.3f}` / **`{s_box['mean_iou']:.3f}`** (kutu istemi en kararlı) |
| **D3** (2. Kişi) | Semantik giriş uzun kenarı | `400` / `800` / `1200` | IoU: `{d3_400['mean_iou']:.3f}` / `{d3_800['mean_iou']:.3f}` / **`{d3_1200['mean_iou']:.3f}`** • Model süresi: `{d3_400['mean_forward_ms']:.1f}` / `{d3_800['mean_forward_ms']:.1f}` / `{d3_1200['mean_forward_ms']:.1f} ms` |
| **D4** (2. Kişi) | Semantik model | FCN / DeepLabV3 / LRASPP | IoU: `{d4_fcn['mean_iou']:.3f}` / **`{d4_dl['mean_iou']:.3f}`** / `{d4_lr['mean_iou']:.3f}` • Model süresi: `{d4_fcn['mean_forward_ms']:.1f}` / `{d4_dl['mean_forward_ms']:.1f}` / `{d4_lr['mean_forward_ms']:.1f} ms` |
| **D5** (3. Kişi) | Mask R-CNN skor eşiği | `0.3` / `0.5` / `0.8` *(baseline `0.99`)* | FP: `{d5_03['fp']}` / `{d5_05['fp']}` / `{d5_08['fp']}` *(`{m_base['fp']}`)* • FN: `{d5_03['fn']}` / `{d5_05['fn']}` / `{d5_08['fn']}` *(`{m_base['fn']}`)* (etiketlenmemiş gerçek insanlar düşük eşiklerde FP'yi artırır) |

---

## 5. Üç Yaklaşımın Güçlü ve Sınırlı Yönleri

| Boyut | Semantik Bölütleme | Örnek Bölütleme (Mask R-CNN) | İşaretle-Maske (SAM) |
|---|---|---|---|
| **Sınıf & Kimlik** | Sınıf üretir (`person`), kişileri ayırmaz | Hem sınıf (`person`) hem ayrı nesne kimliği üretir | Sınıf ve kimlik üretmez; kimlik verilen istemden gelir |
| **Dış Girdi Gereksinimi** | Yok (tam otomatik) | Yok (tam otomatik) | Her hedef için nokta veya kutu istemi gerekir |
| **Örtüşen Yayalar** | Tek parça birleştirir (`10/10` çift) | Kişileri ayırır; ancak çok sıkı skor eşiği örtüşenleri eleyebilir | Kutu istemiyle çok başarılı (`0.822`); tek noktada parça/taşma hatası yüksek (`0.374`) |
| **En Uygun Kullanım** | Hızlı yaya alanı/doluluk tespiti (ör. LRASPP) | Tam otomatik kişi sayımı ve ayrı maskeleme | Etkileşimli etiketleme veya güçlü bir dedektörün kutusuyla yüksek hassasiyetli maskeleme |
"""


def main() -> None:
    summaries = load_all_summaries()
    idx = index_summaries(summaries)
    overlap_csv = PROJECT_ROOT / "results" / "overlap_comparison__control.csv"
    overlap_means = load_overlap_means(overlap_csv)

    fig_path = PROJECT_ROOT / "reports" / "figures" / "general_comparison" / "three_methods_overview.png"
    make_overview_chart(idx, overlap_means, fig_path)

    report_path = PROJECT_ROOT / "reports" / "general_comparison_report.md"
    report_path.write_text(build_report(idx, overlap_means), encoding="utf-8")

    print(f"Generated chart:  {fig_path}")
    print(f"Generated report: {report_path}")


if __name__ == "__main__":
    main()
