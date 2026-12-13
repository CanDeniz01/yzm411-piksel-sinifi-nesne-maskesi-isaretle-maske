# 2. Kişi – Semantik Bölütleme (`02_semantic`)

## Kullanılacak Ortak Kaynaklar
- Veri yükleme: `PennFudanDataset(split="control")` (ve ayar geliştirme için `split="dev"`)
- Hedef maske: `sample["semantic_mask"]` (gerçek yaya maskelerinin birleşimi)
- Metrikler: `compute_binary_iou_dice(pred, gt)` ve `compute_pixel_accuracy_and_bg_ratio(pred, gt)`
- Sonuç kaydı: `save_experiment_summary(method_key="02_semantic", ...)` ile `results/` altına kaydedin.
- Örtüşme analizi (Adım 5): `sample["overlapping_pairs"]` olan `9` kontrol görüntüsündeki semantik IoU'yu da ayrıca kaydedin.

## Yapılacaklar Özeti
1. **Temel model:** `torchvision` `DeepLabV3-ResNet50` (`COCO_WITH_VOC_LABELS_V1`), `person` sınıf kimliğini (`15`) doğrulayıp yazın.
2. Kontrolde (`120` görüntü) `person` **IoU**, **Dice**, **piksel doğruluğu** ve **arka plan payını** (`~%82.32`) hesaplayıp farkı yorumlayın (H2).
3. **D3 Deneyi:** Giriş görüntüsünün uzun kenarını `400`, `800`, `1200` yaparak semantik IoU ve çıkarım süresini ölçün.
4. **D4 Deneyi:** `FCN-ResNet50`, `DeepLabV3-ResNet50` ve `LRASPP-MobileNetV3-Large` modellerini aynı kontrol kümesinde IoU, Dice, piksel doğruluğu ve süre açısından karşılaştırın.
