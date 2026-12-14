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

---

## Uygulama (3. Kişi)

Kapsam: **Adım 3** (örnek bölütleme), **D1** (maske ikili eşiği), **D5** (skor eşiği) ve
**Adım 5**'in Mask R-CNN bölümü (örtüşen yayalar).

### Örnek bölütleme ve Mask R-CNN

Semantik bölütleme bütün yayaları tek bir "person" alanı olarak boyar. Örnek bölütleme ise her
yayaya **ayrı bir maske** verir, bu yüzden yayalar sayılabilir ve tek tek değerlendirilebilir.
Mask R-CNN önce nesnenin bulunabileceği kutuları önerir, sonra her kutu için sınıf, **skor**
(modelin güveni) ve piksel başına 0–1 arası bir **yumuşak maske** üretir. Bu görevde iki eşik incelenir:

- **Skor eşiği (D5):** hangi tahminlerin kabul edileceğini belirler, FP ve FN sayısını değiştirir.
- **Maske ikili eşiği (D1):** kabul edilen tahminde hangi piksellerin yaya sayılacağını belirler,
  maskenin büyüklüğünü değiştirir.

### Dosyalar

| Dosya | Görevi |
|---|---|
| `maskrcnn_model.py` | Modeli yükler, yaya tahminlerini üretir, iki eşiği uygular, eşleştirme ayrıntısını verir |
| `run_maskrcnn.py` | Ana deney: skor eşiğini geliştirmede seçer, kontrolde baseline + D1 + D5 + örtüşmeyi ölçer |
| `maskrcnn_figures.py` | Gerçek–tahmin örnekleri, D1 örnekleri, örtüşen çiftler, bütün FP ve FN'ler |
| `make_charts.py` | Özet grafikler (`results/` dosyalarından; model gerekmez) |

### Çalıştırma (depo kökünden)

```bash
pip install -r requirements.txt
python scripts/01_download_data.py

python experiments/03_instance_maskrcnn/run_maskrcnn.py --limit 5   # deneme, dosya yazmaz
python experiments/03_instance_maskrcnn/run_maskrcnn.py             # tam koşu (CPU'da yaklaşık 5 dk)
python experiments/03_instance_maskrcnn/make_charts.py
```

İlk çalıştırmada torchvision COCO ağırlıklarını (yaklaşık 170 MB) kendisi indirir.

### Deney tasarımı

- **Model:** torchvision `maskrcnn_resnet50_fpn`, `COCO_V1` ağırlıkları, `person` = 1. Eğitim yapılmadı.
- **Tek değişken:** Model her görüntüde bir kez çalışır. D1 ve D5'in bütün eşikleri aynı ham çıktıya
  uygulanır, bu yüzden ayarlar arasında eşikten başka fark yoktur.
  - D1'de skor eşiği 0,99'da (geliştirmede seçilen) sabittir.
  - D5'te maske eşiği 0,5'te sabittir.
- **Ölçüm:** Ortak `match_instances_best_iou`. Her gerçek yaya için en iyi IoU alınır; TP, FP ve FN
  IoU ≥ 0,5 ile bire bir eşleştirmeden gelir. Bulunamayan yayalar da ortalamaya (0'a yakın IoU ile) girer.

### Skor eşiğinin seçimi (yalnızca 50 geliştirme görüntüsü)

Kural: 0,05–0,99 arasında (0,01 adım) **F1 = 2TP / (2TP + FP + FN)** değerini en büyük yapan eşik.

| Skor eşiği | TP | FP | FN | F1 |
|---:|---:|---:|---:|---:|
| 0,50 | 114 | 115 | 0 | 0,665 |
| 0,80 | 114 | 76 | 0 | 0,750 |
| 0,95 | 114 | 39 | 0 | 0,854 |
| 0,98 | 114 | 22 | 0 | 0,912 |
| **0,99** | 112 | 17 | 2 | **0,922** |

- İlk denemede aralık 0,95'te bitiyordu ve F1 orada hâlâ artıyordu. Bu yüzden aralık 0,99'a genişletildi;
  karar yalnızca geliştirme kümesine bakılarak verildi.
- 0,99'un üstünde F1 0,995'e kadar 0,917–0,932 arasında dalgalanır, sonra düşer (0,999'da 0,757). En yüksek
  değer (0,994'te 0,932) ile 0,99 arasındaki fark 3 TP ve 6 FP'dir. Bu kadar küçük fark için üç ondalıklı
  eşik seçilmedi. Bütün tablo: `results/03_instance__score_selection__dev_per_threshold.csv`.

### Sonuçlar (120 kontrol görüntüsü, 309 yaya)

**Temel sonuç (Adım 3) – maske eşiği 0,5, skor eşiği 0,99**

| Ort. IoU | Medyan IoU | Ort. Dice | IoU ≥ 0,5 ile eşleşen yaya | TP | FP | FN | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,826 | 0,881 | 0,883 | %94,5 (292/309) | 292 | 32 | 17 | 0,923 |

Yalnızca eşleşen 292 yayada ortalama IoU 0,872, Dice 0,930'dur.

**D1 – Maske ikili eşiği (skor eşiği 0,99 sabit)**

| Maske eşiği | Ort. IoU | Ort. Dice | Eşleşenlerde IoU | Tahmin / gerçek alan (medyan) | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0,3 | 0,777 | 0,855 | 0,818 | 1,17 | 32 | 17 |
| **0,5** | **0,826** | **0,883** | **0,872** | 1,05 | 32 | 17 |
| 0,7 | 0,811 | 0,873 | 0,859 | 0,93 | 33 | 18 |

- 0,3'te maske gerçek yayadan yaklaşık %17 büyük olur ve arka plana ya da yandaki yayaya taşar.
  0,7'de yaklaşık %7 küçük kalır; el ve ayak gibi ince bölümler kesilir. 0,5 gerçek alana en yakın
  olandır ve IoU ile Dice'ın ikisinde de en iyi sonucu verir.
- Eşik sınır piksellerini değiştirir, yayanın bulunup bulunmamasını neredeyse hiç etkilemez (FN 17 → 18).

**D5 – Skor eşiği (maske eşiği 0,5 sabit)**

| Skor eşiği | FP | FN | TP | Ort. IoU | F1 |
|---:|---:|---:|---:|---:|---:|
| 0,3 | 441 | 1 | 308 | 0,865 | 0,582 |
| 0,5 | 314 | 1 | 308 | 0,865 | 0,662 |
| 0,8 | 187 | 1 | 308 | 0,865 | 0,766 |
| *0,99 (baseline)* | *32* | *17* | *292* | *0,826* | *0,923* |

- 0,3'ten 0,8'e çıkınca FP 441'den 187'ye iner, FN hiç değişmez. Nedeni: kontrol kümesinde doğru bulunan
  yayaların en düşük skoru 0,951'dir, yani bu üç eşik etiketli hiçbir yayayı elemez.
- FP–FN dengesi ancak 0,95'in üstünde ortaya çıkar: 0,99'da FP 32'ye iner ama FN 17'ye çıkar.

### Hata türleri (baseline; `reports/figures/maskrcnn_errors/`)

**32 FP'nin hepsi tek tek gözle incelendi:**

| Tür | Adet |
|---|---:|
| Veri setinde **etiketlenmemiş gerçek insan** (arkadaki, kenarda kesilen, bisikletli, araç içindeki) | 30 |
| Camdaki insan yansıması (`FudanPed00040`) | 1 |
| Etiketli yaya, ama gerçek maske bebek arabasını da içeriyor; IoU 0,44'te kaldı (`PennPed00027` #3) | 1 |

Yani FP sayısı burada çoğunlukla modelin hatasını değil, **etiketlerin eksikliğini** ölçüyor. Seçilen eşiğin
0,99 gibi alışılmadık derecede yüksek çıkması da bundandır. D5'in düşük eşiklerindeki FP'ler tek tek incelenmedi.

**17 FN:** 16'sını model bulmuştur (skor 0,95–0,99; eşik 0,3 iken IoU 0,56–0,88), ama 0,99 eşiği elemiştir.
Kalan 1'i yukarıdaki bebek arabası örneğidir.

### Örtüşen yayalar (Adım 5; 10 çift, 19 farklı yaya)

| Skor eşiği | Örtüşen yayalarda IoU | Örtüşmeyen yayalarda IoU | Örtüşenlerde IoU ≥ 0,5 oranı |
|---:|---:|---:|---:|
| 0,99 (baseline) | 0,586 | 0,842 | %68,4 (13/19) |
| 0,5 | 0,825 | 0,867 | %100 (19/19) |

- Baseline'da 10 çiftin 7'sinde yayalardan biri kaçar (6 farklı yaya; `PennPed00008` #3 iki çiftte birden
  yer alır). Hepsi 0,964–0,990 skorla bulunmuş ama eşiğin altında kalmıştır.
- Skor eşiği 0,5 olunca 19 yayanın hepsi eşleşir ve örtüşmeyenlerle fark 0,256'dan 0,043'e iner. Yani
  örtüşme burada asıl olarak **modelin güvenini düşürüyor**; maske kalitesindeki kayıp daha küçük.
- Kalan maske hatası taşmadır: öndeki yayanın maskesi arkadakinin üstüne sıçrar (ör. `PennPed00057`, `PennPed00058`).

Çift bazında değerler `results/03_instance__overlap_instances__control.csv` dosyasındadır. Dosya 4. kişinin
`compare_overlap.py` biçimindedir ve iki ayarı da (`baseline`, `D5_score0.5`) içerir. Karşılaştırma tablosunda
ortalama 20 satır üzerinden alındığı için (`PennPed00008` #3 iki kez) değerler 0,557 ve 0,820 görünür.

### Sınırlar

- FP ve F1, eksik etiketlerden etkilenir. Modelin gerçek FP oranı tablodakinden düşüktür.
- 0,99 eşiği çok sayıda doğru tahminin skoruna yakındır (ör. 0,9897). Farklı donanım ya da sürümde birkaç
  yaya eşiğin öbür tarafına geçebilir. Buradaki sonuçlar CPU, torch 2.9.1 ve torchvision 0.24.1 ile alındı.
- Örtüşen yaya sayısı azdır (19); bu bölümdeki oranlar kesin sonuç değil, eğilim olarak okunmalıdır.

### Görseller (`reports/figures/`)

| Klasör | İçerik |
|---|---|
| `maskrcnn_charts/` | Eşik seçimi, D1, D5, örtüşme ve IoU dağılımı grafikleri |
| `maskrcnn_examples/` | İyi / tipik / kötü gerçek–tahmin karşılaştırmaları, D1'de aynı yayanın üç maskesi |
| `maskrcnn_overlap/` | 10 örtüşen çift: gerçek maske, skor eşiği 0,99 ve 0,5 |
| `maskrcnn_errors/` | Baseline'daki bütün FP ve FN'ler |
