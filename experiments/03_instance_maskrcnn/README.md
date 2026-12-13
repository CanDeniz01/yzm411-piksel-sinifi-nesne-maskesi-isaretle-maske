# 3. Kişi – Örnek Bölütleme / Mask R-CNN (`03_instance_maskrcnn`)

## Kullanılacak Ortak Kaynaklar
- Veri yükleme: `PennFudanDataset(split="dev")` (skor eşiği seçimi için) ve `PennFudanDataset(split="control")`
- Gerçek maskeler: `sample["instance_masks"]`, `sample["boxes"]`
- Metrikler: `match_instances_best_iou(pred_masks, gt_masks, pred_scores=scores, iou_threshold=0.5)`
- Sonuç kaydı: `save_experiment_summary(method_key="03_instance", ...)` ile `results/` altına kaydedin.

## Yapılacaklar Özeti
1. **Temel model:** `torchvision` `maskrcnn_resnet50_fpn` (COCO ağırlıkları, `person` sınıf etiketi `1`).
2. Maske ikili eşiğini `0.5` alın; skor eşiğini `50` geliştirme görüntüsü üzerinde belirleyip `120` kontrol görüntüsünde raporlayın.
3. Her gerçek yaya için en iyi IoU, `IoU >= 0.5` ile eşleşen yaya oranı, Dice, **FP** ve **FN** değerlerini hesaplayın.
4. **D1 Deneyi:** Maske ikili eşiğini `0.3`, `0.5`, `0.7` değerlerinde karşılaştırın (IoU ve Dice).
5. **D5 Deneyi:** Skor eşiğini `0.3`, `0.5`, `0.8` değerlerinde karşılaştırın (FP ve FN).
6. **Örtüşme analizi (Adım 5):** `sample["overlapping_pairs"]` içindeki `10` çiftte bu yayalara ait en iyi eşleşen tahmin IoU değerlerini ayrıca raporlayın.
