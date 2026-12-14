"""SAM istem (prompt) üretimi ve istem tanılama yardımcıları.

Bütün istemler YALNIZCA gerçek kutudan ([x1, y1, x2, y2]) türetilir; gerçek maskeye
bakılmaz. Böylece SAM'e "cevaptan" (gerçek maskeden) bilgi sızdırılmaz.

Kutu biçimi src/dataset.py ile aynıdır: x2 ve y2 dışlayıcıdır (exclusive).
Nokta biçimi SAM ile aynıdır: (x, y) piksel koordinatı.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

# D2 deneyindeki istem türleri (configs/project_config.json -> D2_sam_prompts ile aynı adlar)
PROMPT_TYPES: Tuple[str, ...] = ("1_point", "3_points", "box")

# 3 nokta istemi için kutunun dikey orta çizgisi üzerindeki göreli yükseklikler.
# AÇIK KARAR: Yönerge "3 nokta"nın nereye konacağını belirtmiyor. Varsayılan olarak
# kutu merkezinden geçen dikey çizgide %25, %50 ve %75 yükseklik seçildi. Ayakta duran
# bir yayada bunlar kabaca göğüs/omuz, bel/kalça ve bacak hizasına düşer (kafaya değil;
# kafa kutunun yaklaşık üst %12'sindedir). Grup başka bir kural seçerse yalnızca bu sabit değişir.
THREE_POINT_REL_HEIGHTS: Tuple[float, float, float] = (0.25, 0.50, 0.75)


def box_center(box: Sequence[float]) -> Tuple[float, float]:
    """Kutunun tam ortası: [(x1+x2)/2, (y1+y2)/2] (yönerge Adım 4-i)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def three_points_on_vertical_line(
    box: Sequence[float],
    rel_heights: Sequence[float] = THREE_POINT_REL_HEIGHTS,
) -> List[Tuple[float, float]]:
    """Kutunun dikey orta çizgisi üzerinde, verilen göreli yüksekliklerde 3 nokta."""
    x1, y1, x2, y2 = (float(v) for v in box)
    cx = (x1 + x2) / 2.0
    h = y2 - y1
    return [(cx, y1 + r * h) for r in rel_heights]


def build_prompt(prompt_type: str, box: Sequence[float]) -> Dict[str, object]:
    """Tek bir yaya için istem sözlüğü döndürür.

    Dönen sözlük:
      {"points": [(x, y), ...] veya None,
       "labels": [1, ...] veya None,   # 1 = ön plan (bu nesne) noktası
       "box": [x1, y1, x2, y2] veya None}
    """
    if prompt_type == "1_point":
        pts = [box_center(box)]
        return {"points": pts, "labels": [1], "box": None}
    if prompt_type == "3_points":
        pts = three_points_on_vertical_line(box)
        return {"points": pts, "labels": [1] * len(pts), "box": None}
    if prompt_type == "box":
        return {"points": None, "labels": None, "box": [float(v) for v in box]}
    raise ValueError(f"Bilinmeyen istem türü '{prompt_type}'. Beklenen: {PROMPT_TYPES}")


def point_hits(
    points: Sequence[Tuple[float, float]],
    target_mask: np.ndarray,
    other_masks: Sequence[np.ndarray],
) -> Dict[str, float]:
    """Nokta istemlerinin nereye düştüğünü ölçer (H3/H4 tanılaması).

    - on_target_ratio: noktaların hedef yayanın gerçek maskesine düşen oranı
    - on_other_ratio : noktaların BAŞKA bir yayanın gerçek maskesine düşen oranı
    - on_background_ratio: hiçbir yayaya düşmeyen (arka plan) oranı
    """
    h, w = target_mask.shape
    n = len(points)
    on_target = on_other = 0
    for x, y in points:
        col = int(np.clip(np.floor(x), 0, w - 1))
        row = int(np.clip(np.floor(y), 0, h - 1))
        if target_mask[row, col]:
            on_target += 1
        elif any(m[row, col] for m in other_masks):
            on_other += 1
    return {
        "on_target_ratio": on_target / n,
        "on_other_ratio": on_other / n,
        "on_background_ratio": (n - on_target - on_other) / n,
    }


def leak_ratio(pred_mask: np.ndarray, other_masks: Sequence[np.ndarray]) -> float:
    """Tahmin maskesinin, başka yayaların gerçek maskelerine taşan piksel oranı (H4).

    0.0 -> hiç taşma yok; 0.3 -> tahmin edilen piksellerin %30'u başka bir yayaya ait.
    """
    pred = np.asarray(pred_mask, dtype=bool)
    total = int(pred.sum())
    if total == 0 or not other_masks:
        return 0.0
    others = np.zeros_like(pred)
    for m in other_masks:
        others |= np.asarray(m, dtype=bool)
    return float(np.logical_and(pred, others).sum() / total)
