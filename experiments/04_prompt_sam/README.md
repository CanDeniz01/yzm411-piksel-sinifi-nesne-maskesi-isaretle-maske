# 4. Kişi – SAM / İşaretle-Maske ve Genel Karşılaştırma (`04_prompt_sam`)

## Kullanılacak Ortak Kaynaklar
- Veri yükleme: `PennFudanDataset(split="control")`
- Gerçek kutular ve maskeler: `sample["boxes"]`, `sample["instance_masks"]`, `sample["instance_ids"]`
- Örtüşen yaya çiftleri: `sample["overlapping_pairs"]` (kontrol kümesinde `9` görüntüde `10` çift, kutu IoU > `0.2`)
- Metrikler: `compute_binary_iou_dice(pred_mask, gt_mask)`
- Sonuç kaydı: `save_experiment_summary(method_key="04_sam", ...)` ile kaydettikten sonra `load_all_summaries()` ile 3 yöntemi tek yerde karşılaştırabilirsiniz.

## Yapılacaklar Özeti
1. **Model:** `SAM-ViT-Base` (Apache 2.0).
2. Her gerçek yaya için:
   - **(i)** Gerçek kutunun merkezinde tek nokta istemi (`[(x1+x2)/2, (y1+y2)/2]`),
   - **(ii)** Gerçek kutu istemi (`[x1, y1, x2, y2]`)
   ile maske üretip IoU ve Dice hesaplayın.
3. **Kimlik açıklaması:** SAM'in sınıf etiketi üretmediğini, maskenin hangi yayaya ait olduğunun verilen istemin (nokta/kutu) hangi gerçek yayaya karşılık geldiğinden bilindiğini açıklayın.
4. **D2 Deneyi:** `1 nokta`, `3 nokta` ve `kutu` istemlerinin IoU sonuçlarını karşılaştırın.
5. **Örtüşen yayalar (Adım 5 & H4):** `sample["overlapping_pairs"]` çiftlerinde oluşan maske karışmalarını görsel örneklerle inceleyin ve IoU raporlayın.
6. **Genel karşılaştırma:** 2. ve 3. kişilerden gelen sonuçlarla birlikte üç yaklaşımı ortak ölçütler (IoU, Dice, örtüşme performansı) üzerinden özetleyin.
