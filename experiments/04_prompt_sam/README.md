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

---

## Uygulama (4. Kişi)

Kapsam: **Adım 4** (işaretle-maske), **Adım 5** (örtüşme), **H3** (istem türünün etkisi),
**H4** (örtüşen yayalarda hata), **D2** (tek değişkenli istem deneyi).

### Dosyalar

| Dosya | Görevi |
|---|---|
| `sam_prompts.py` | İstemleri gerçek kutudan üretir (1 nokta, 3 nokta, kutu); nokta isabeti ve taşma ölçümleri |
| `run_sam.py` | Ana deney: SAM'i çalıştırır, IoU/Dice hesaplar, sonuçları `results/` altına kaydeder, görselleri üretir |
| `sam_figures.py` | Örtüşen çift görselleri (H4) ve en kötü 1-nokta örnekleri (H3) |
| `compare_overlap.py` | Adım 5: üç yöntemin örtüşen çiftlerdeki IoU'sunu tek tabloda birleştirir |
| `make_charts.py` | Özet grafikler (D2, H3 dağılım ve alan oranı, H4 örtüşme etkisi); model gerekmez |
| `make_examples.py` | Seçilmiş yayalar için iyi / tipik / kötü örnek görselleri (4 panel: gerçek, 1 nokta, 3 nokta, kutu) |

### Çalıştırma (Google Colab, GPU açık)

```bash
!git clone <grup-deposu-adresi> && cd <depo-klasörü>
!pip install -r requirements.txt
!pip install -e . --no-build-isolation
!python scripts/01_download_data.py
!python scripts/02_validate_and_split.py

# Hızlı deneme (ilk 5 görüntü)
!python experiments/04_prompt_sam/run_sam.py --limit 5 --no-figures

# Tam koşu (120 kontrol görüntüsü, 3 istem türü)
!python experiments/04_prompt_sam/run_sam.py

# Adım 5 tablosu (2. ve 3. kişinin örtüşme dosyaları geldikçe yeniden çalıştırın)
!python experiments/04_prompt_sam/compare_overlap.py

# Grafikler ve örnek görseller
!python experiments/04_prompt_sam/make_charts.py
!python experiments/04_prompt_sam/make_examples.py
!python experiments/04_prompt_sam/make_examples.py --all   # bütün yayalar (309 görsel)
```

### Deney tasarımı

**İstemler (hepsi gerçek kutudan türetilir; gerçek maske SAM'e verilmez):**

| İstem | Tanım |
|---|---|
| `1_point` | Kutu merkezi `[(x1+x2)/2, (y1+y2)/2]` – Adım 4 (i) |
| `3_points` | Kutunun dikey orta çizgisinde, yüksekliğin %25, %50 ve %75'inde 3 nokta (kabaca göğüs/omuz, bel, bacak hizası) |
| `box` | Gerçek kutu `[x1, y1, x2, y2]` – Adım 4 (ii) |

**D2'de sabit tutulanlar:** model (`facebook/sam-vit-base`, Apache 2.0), 120 kontrol görüntüsü,
maske seçim kuralı (SAM 3 aday maske üretir, kendi tahmin ettiği skoru en yüksek olan alınır),
maske eşiği (logit 0). **Değişen tek şey istem türüdür.**

**Verimlilik notu:** Görüntü kodlaması (ağır ViT kısmı) her görüntü için bir kez hesaplanır,
üç istem türü aynı kodlamayı paylaşır. Bu hem süreyi azaltır hem de istemler arasında
başka hiçbir farkın kalmamasını garanti eder.

### Üretilen ölçümler

- Yaya başına: `iou`, `dice`, `sam_score`, `leak_ratio` (tahmin maskesinin başka yayalara taşan payı),
  `point_on_target_ratio` / `point_on_other_ratio` (nokta istemleri hedef yayaya mı, yandakine mi,
  arka plana mı düştü).
- Özet (JSON): ortalama/medyan IoU, ortalama Dice, IoU ≥ 0,5 oranı, örtüşen ve örtüşmeyen yayalarda
  ayrı ortalama IoU, görüntü başına süre.

### Maskenin kime ait olduğu (yönerge Adım 4'teki yazılı soru)

SAM yalnızca bir maske üretir; ne sınıf adı ("yaya") ne de kimlik ("2 numaralı yaya") söyler
(ders slaytı 42). Maskenin hangi yayaya ait olduğunu **SAM'e verdiğimiz istemden** biliyoruz:
istemi (noktayı ya da kutuyu) 2 numaralı yayanın **gerçek kutusundan** ürettik. Dolayısıyla
dönen maskeyi 2 numaralı yayanın gerçek maskesiyle karşılaştırırız. Bu kimlik bilgisi SAM'den
değil, istemi oluştururken kullandığımız etiket verisinden gelir. Gerçek kullanımda bu bilgiyi
istemi veren kişi (tıklayan kullanıcı) ya da kutuyu üreten bir dedektör sağlar.

### Adım 5 için ortak dosya biçimi (2. ve 3. kişi)

`compare_overlap.py` her yöntemin şu dosyasını okur:
`results/<method_key>__overlap_instances__control.csv`

Zorunlu sütunlar: `method_key, variant, image_id, id_a, id_b, box_iou, instance_id, iou`
(her çift için iki satır, çiftteki her yaya için bir satır).
