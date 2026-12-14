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


---

# Sonuçlar (2. Kişi)

## Çalıştırma
Depo kökünden, ana README'deki kurulum adımlarından sonra:

```bash
python experiments/02_semantic/run_semantic.py    # tüm deneyler -> results/02_semantic__*.json, *.csv
python experiments/02_semantic/make_figures.py    # görseller    -> experiments/02_semantic/figures/
```

Windows'ta `pip install -r requirements.txt` PyTorch'un yalnızca CPU sürümünü kurar. NVIDIA GPU için önce:
`pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126`

## Semantik bölütleme ve üç model
Semantik bölütleme her piksele bir **sınıf** verir (yaya, araba, arka plan…). Aynı sınıftaki iki kişiyi ayırmaz: çıktı "hangi pikseller yaya?" sorusunu yanıtlar, "kaç yaya var, hangisi hangisi?" sorusunu yanıtlamaz.

| Model | Nasıl çalışır? | Bu projedeki rolü |
|---|---|---|
| FCN-ResNet50 | ResNet50 özelliklerini evrişim katmanlarıyla doğrudan sınıf haritasına çevirir | Sade karşılaştırma noktası |
| DeepLabV3-ResNet50 | Aynı ResNet50 gövdesine ASPP ekler: farklı genişlikte (atrous) evrişimlerle bir pikselin çevresine birkaç ölçekte bakar | Temel model |
| LRASPP-MobileNetV3-Large | Küçük MobileNetV3 gövdesi ve hafif bir bölütleme başlığı kullanır | Hız odaklı seçenek |

## Yöntem
- `person` sınıf kimliği ağırlıkların kendi sınıf listesinden okunup **15** olarak doğrulandı (üç modelde de).
- Tahmin kuralı: 21 sınıf üzerinde `argmax == person`. Ek eğitim yapılmadı.
- Ölçütler, giriş boyutu ne olursa olsun **orijinal çözünürlükte** ve `src/metrics.py` ile hesaplandı; tablolardaki değerler görüntü başına ortalamadır.
- Temel modelin uzun kenarı yalnızca **50 geliştirme görüntüsünde** seçildi (IoU: 400 → 0,784; 800 → 0,814; 1200 → **0,820**). `1200` D4'te sabit tutuldu.
- Aynı koşu bir kez çalıştırıldı: `baseline` = `D3_long1200` = `D4_deeplabv3_resnet50`.
- Süre: RTX 3050 Laptop, batch=1, ısınma sonrası görüntü başına 3 geçişin medyanı. Yalnızca bu donanımda kendi aralarında karşılaştırılabilir.

## Temel model ve H2 (120 kontrol görüntüsü)

| Yöntem | Piksel doğruluğu | IoU | Dice |
|---|---:|---:|---:|
| Her piksele "arka plan" de | 0,823 | 0,000 | 0,000 |
| DeepLabV3-ResNet50 | **0,962** | **0,832** | **0,903** |

- Piksellerin %82,32'si arka plan olduğu için hiç yaya bulmayan bir yöntem bile 0,823 piksel doğruluğu alır. IoU ve Dice doğru bilinen arka planı saymadığından bu durumu 0 olarak gösterir.
- `FudanPed00029`: piksel doğruluğu 0,935, IoU yalnızca 0,534.

![H2](figures/h2_piksel_dogrulugu_vs_iou.png)

## D3 – Giriş uzun kenarı (DeepLabV3-ResNet50)

| Uzun kenar | IoU | Dice | Piksel doğruluğu | Model süresi (ms) | Uçtan uca (ms) |
|---:|---:|---:|---:|---:|---:|
| 400 | 0,796 | 0,881 | 0,953 | 38,0 | 43,9 |
| 800 | 0,824 | 0,898 | 0,961 | 133,2 | 154,7 |
| 1200 | 0,832 | 0,903 | 0,962 | 293,1 | 344,8 |

400 → 800 geçişi 0,028 IoU kazandırır. 800 → 1200 yalnızca 0,008 kazandırır ama süreyi 2,2 katına çıkarır. Kontrol görüntülerinin tamamının uzun kenarı 1200'den küçük olduğundan bu değerde yeni ayrıntı eklenmez, görüntü büyütülür.

![D3](figures/d3_cozunurluk.png)

## D4 – Semantik model (uzun kenar 1200)

| Model | Parametre (M) | IoU | Dice | Piksel doğruluğu | Model süresi (ms) | Uçtan uca (ms) |
|---|---:|---:|---:|---:|---:|---:|
| FCN-ResNet50 | 33,0 | 0,828 | 0,901 | 0,962 | 256,1 | 306,4 |
| DeepLabV3-ResNet50 | 39,6 | 0,832 | 0,903 | 0,962 | 293,1 | 344,8 |
| LRASPP-MobileNetV3-Large | 3,2 | 0,796 | 0,881 | 0,956 | 25,9 | 69,7 |

- DeepLabV3 ile FCN arasındaki 0,004 IoU farkı bu 120 görüntüde belirgin değil (eşli bootstrap %95 aralığı: −0,000 ile 0,008).
- LRASPP 0,036 IoU kaybeder (%95 aralık: 0,028–0,044), buna karşılık model süresi yaklaşık 11 kat kısadır.
- Uzun kenar DeepLabV3 ile seçildi; diğer iki model için en iyi değer farklı olabilir.

![D4](figures/d4_modeller.png)

**Üç modelin maskeleri.** Görüntüler gözle değil kuralla seçildi: DeepLabV3'ün ortanca IoU'lu görüntüsü, LRASPP'nin DeepLabV3'ten en çok geride ve en çok önde olduğu görüntüler.
- `PennPed00011`: LRASPP, yayanın önündeki ağaç gövdesinin büyük kısmını da yaya saymış (IoU 0,625). FCN'de bu hata küçük, DeepLabV3'te görünmüyor.
- `FudanPed00040`: FCN ve DeepLabV3 camdaki insan yansımasını yaya saymış, LRASPP saymamış; bu yüzden burada LRASPP önde (0,912).

![D4 maskeler](figures/d4_maske_karsilastirma.png)

Maskeler (model başına 120 PNG): `outputs/baseline_masks_control/` (DeepLabV3), `outputs/D4_fcn_resnet50_masks_control/`, `outputs/D4_lraspp_mobilenet_v3_large_masks_control/`.

## Örtüşen yayalar (Adım 5: 9 görüntü, 10 çift)

| Ölçüt (DeepLabV3) | Değer |
|---|---:|
| Örtüşme içeren 9 görüntüde semantik IoU | 0,874 |
| Kalan 111 görüntüde semantik IoU | 0,828 |
| Çiftin kutularını saran bölgede semantik IoU | 0,892 |
| Yaya başına, en iyi bağlı bileşenle IoU | **0,399** |
| Tek bileşende birleşen çift | **10 / 10** |

Semantik maske örtüşen yayalarda piksel olarak iyidir ama iki kişiyi ayıramaz: 10 çiftin 10'u da tek parça çıkmıştır. "Yaya başına" satırı, kimlik üretmeyen bu maskeden kişi çıkarmaya çalışmanın sonucudur.
**4. kişi için:** Mask R-CNN ve SAM'in yaya başına IoU'su ile 0,832 doğrudan karşılaştırılmamalıdır (biri yaya başına, diğeri görüntü başına birleşik maske). Örtüşen yayalarda karşılık gelen değer 0,399'dur. Ortak biçimdeki dosya hazırdır: `results/02_semantic__overlap_instances__control.csv` (`compare_overlap.py` bunu okur; `iou` sütunu, yayanın en iyi bağlı bileşenle IoU'sudur). Ayrıntılı çift verisi: `results/02_semantic__baseline_overlap_pairs__control_per_image.csv`.

![Örtüşme](figures/ortusen_yayalar.png)

## Hata incelemesi
Ortalama duyarlılık (recall) 0,966, kesinlik (precision) 0,857: hata daha çok fazladan işaretlenen piksellerden gelir. En düşük IoU'lu üç görüntüde (`FudanPed00047`, `00042`, `00029`) model yayaları bulmuştur; fazladan işaretlenen pikseller büyük ölçüde **gerçek insanlar**, ancak veri setinde etiketlenmemişler (bisikletliler, kısmen görünen kişiler). COCO/VOC'nin `person` sınıfı her insanı, Penn-Fudan ise yalnızca etiketlenen yayaları kapsar. Dolayısıyla bu görüntülerdeki düşük IoU'nun önemli bir kısmı etiket tanımı farkıdır. Aynı etki Mask R-CNN'in FP sayısında da beklenir.

![Başarısız örnekler](figures/basarisiz_ornekler.png)
![Başarılı örnekler](figures/basarili_ornekler.png)
