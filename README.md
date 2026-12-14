# YZM 411 Bilgisayarlı Görü – Grup 7
**Üç Bölütleme Çıktısı: Piksel Sınıfı (Semantik), Nesne Maskesi (Örnek), İşaretle-Maske (SAM)**

> **Son Teslim / Sunum:** 16/12/2026  
> **Veri Kaynağı:** [Penn-Fudan Database for Pedestrian Detection and Segmentation](https://www.cis.upenn.edu/~jshi/ped_html/)

---

## 1. Hızlı Kurulum (2., 3. ve 4. Kişiler İçin)

Depoyu klonladıktan sonra aşağıdaki komutlarla ortamı ve ortak veri kümesini hazırlayabilirsiniz:

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation
python scripts/01_download_data.py
python scripts/02_validate_and_split.py
```

- `pip install -e . --no-build-isolation` sayesinde `from src import ...` komutu `experiments/` alt klasörlerinden veya Google Colab'dan sorunsuz çalışır.
- `splits/dev_50.txt` ve `splits/control_120.txt` dosyaları **tohum `seed=42`** ile sabitlenmiştir ve depoya dahildir.
- **Tüm modeller birebir aynı `50` geliştirme ve `120` kontrol görüntülerini kullanmalıdır.**
- **Not (Maskeler neden siyah görünüyor?):** `PedMasks/*_mask.png` dosyalarında arka plan `0`, yayalar ise `1, 2, 3...` piksel değerleriyle tutulduğu için normal fotoğraf görüntüleyicide tamamen siyah görünür; bu tamamen normaldir. Renkli önizlemeler için `reports/figures/` klasörüne bakın.

---

## 2. Ortak Veri Yükleyici ve Metriklerin Kullanımı

Her ekip üyesi veri okuma ve metrik hesabı için `src/` altındaki ortak modülleri kullanmalıdır:

```python
from src import (
    PennFudanDataset,
    compute_binary_iou_dice,
    compute_pixel_accuracy_and_bg_ratio,
    match_instances_best_iou,
    save_experiment_summary,
    save_per_image_csv,
)

dev_ds = PennFudanDataset(split="dev")       # 50 geliştirme görüntüsü
ctrl_ds = PennFudanDataset(split="control") # 120 kontrol görüntüsü

sample = ctrl_ds[0]
# sample["image_id"]          -> örn. "FudanPed00001"
# sample["image"]             -> PIL.Image (RGB)
# sample["semantic_mask"]     -> bool ndarray (H, W), tüm yayaların birleşimi
# sample["instance_masks"]    -> List[bool ndarray (H, W)], her yaya için ayrı maske
# sample["instance_ids"]      -> List[int], [1, 2, ..., K]
# sample["boxes"]             -> List[[x1, y1, x2, y2]], maskeden türetilmiş gerçek kutular
# sample["overlapping_pairs"] -> List[(id_a, id_b, box_iou)], kutu IoU > 0.2 çiftleri
```

---

## 3. Klasör Yapısı

```text
├── configs/
│   └── project_config.json            # Sabit seed=42, eşikler ve D1-D5 deney ayarları
├── scripts/
│   ├── 01_download_data.py            # Resmi kaynaktan Penn-Fudan veri setini indirir
│   ├── 02_validate_and_split.py       # 170 görüntü/maske doğrulaması ve 50/120 ayrımı
│   └── 03_visualize_samples.py        # Örnek ve örtüşen yaya görsellerini üretir
├── src/
│   ├── dataset.py                     # Ortak PennFudanDataset yükleyici
│   ├── metrics.py                     # IoU, Dice, piksel doğruluğu, arka plan oranı, FP/FN
│   └── results_schema.py              # Standart JSON/CSV sonuç kayıt ve birleştirme yardımcısı
├── results/                           # 2., 3. ve 4. kişilerin standart özet JSON/CSV çıktıları
├── splits/
│   ├── dev_50.txt                     # 50 geliştirme görüntüsü
│   ├── control_120.txt                # 120 kontrol görüntüsü
│   ├── splits.json                    # Seed ve ayrım listeleri
│   └── dataset_manifest.csv           # 170 görüntünün özet tablosu
├── experiments/
│   ├── 02_semantic/                   # 2. Kişi: Semantik bölütleme (D3, D4)
│   ├── 03_instance_maskrcnn/          # 3. Kişi: Mask R-CNN örnek bölütleme (D1, D5)
│   └── 04_prompt_sam/                 # 4. Kişi: SAM işaretle-maske (D2) ve genel karşılaştırma
└── reports/
    ├── dataset_validation_report.md   # Veri doğrulama raporu ve kullanım koşulu
    └── figures/                       # Örnek ve örtüşme görselleri
```

---

## 4. Ortak Kurallar ve Deney Matrisi

| Deney | Değişken | Değerler | Sorumlu | Ölçüt |
|---|---|---|---|---|
| **D1** | Mask R-CNN maske ikili eşiği | `0.3`, `0.5`, `0.7` | 3. Kişi | IoU ve Dice |
| **D2** | SAM istemi | `1 nokta`, `3 nokta`, `kutu` | 4. Kişi | IoU |
| **D3** | Giriş uzun kenarı | `400`, `800`, `1200` | 2. Kişi | Semantik IoU ve süre |
| **D4** | Semantik model | `FCN-ResNet50`, `DeepLabV3-ResNet50`, `LRASPP-MobileNetV3` | 2. Kişi | IoU ve süre |
| **D5** | Mask R-CNN skor eşiği | `0.3`, `0.5`, `0.8` | 3. Kişi | FP ve FN |

- Her deneyde **yalnızca ilgili değişken** değiştirilmelidir; diğer ayarlar sabit tutulmalıdır.
- Örtüşen yayalar için (`box IoU > 0.2`, kontrol kümesinde `10` çift) üç yöntemin IoU sonucu ayrıca raporlanmalıdır.
- Detaylı veri doğrulama sonuçları ve **veri seti kullanım koşulu** için [reports/dataset_validation_report.md](reports/dataset_validation_report.md) dosyasına bakın.

---

## 5. Tamamlanan Deneyler ve Raporlar

- **1. Kişi (Veri & Doğrulama):** [reports/dataset_validation_report.md](reports/dataset_validation_report.md)
- **2. Kişi (Semantik – D3, D4, H2):** [experiments/02_semantic/README.md](experiments/02_semantic/README.md)
- **3. Kişi (Mask R-CNN – D1, D5, FP/FN):** [experiments/03_instance_maskrcnn/README.md](experiments/03_instance_maskrcnn/README.md)
- **4. Kişi (SAM – D2, H3, H4):** [experiments/04_prompt_sam/README.md](experiments/04_prompt_sam/README.md)
- **Adım 5 – 3 Yöntem Ortak Örtüşme Tablosu:** [results/overlap_comparison__control.md](results/overlap_comparison__control.md)
- **Üç Yöntemin Genel Karşılaştırma Raporu:** [reports/general_comparison_report.md](reports/general_comparison_report.md) (üretim betiği: `python experiments/04_prompt_sam/compare_all_methods.py`)
