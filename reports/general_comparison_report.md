# Üç Bölütleme Yaklaşımının Genel Karşılaştırması (Grup 7)

Bu rapor, tüm ekip üyelerinin aynı **120 kontrol görüntüsü (`splits/control_120.txt`, 309 yaya)** ve ortak `src/metrics.py` ölçümleriyle ürettiği `results/` çıktılarından otomatik olarak derlenmiştir.

![Üç Yöntem Karşılaştırma Özeti](figures/general_comparison/three_methods_overview.png)

---

## 1. H1 – Üç Bölütleme Yaklaşımının Genel Sonuçları (120 Kontrol Görüntüsü)

| Yaklaşım | Model / Ayar | Ölçüm Birimi | Ort. IoU | Ort. Dice | Ek Ölçütler | Örtüşen 10 Çift (Yaya Başına IoU) |
|---|---|---|---:|---:|---|---:|
| **Semantik** | DeepLabV3-ResNet50 (uzun kenar 1200) | Görüntü birleşimi (120 görüntü) | **0.832** | **0.903** | Piksel Doğruluğu: `0.962` (Arka plan: `%82.32`) | **0.399** *(bağlı bileşen; 10/10 birleşik)* |
| **Örnek (Baseline)** | Mask R-CNN (maske `0.5`, skor `0.99`) | Yaya başına (309 yaya) | **0.826** | **0.883** | IoU ≥ 0.5: `%94.5` • TP `292` / FP `32` / FN `17` | **0.557** |
| **Örnek (D5 skor 0.5)** | Mask R-CNN (maske `0.5`, skor `0.50`) | Yaya başına (309 yaya) | **0.865** | **0.926** | IoU ≥ 0.5: `%99.7` • TP `308` / FP `314` / FN `1` | **0.820** |
| **İşaretle-Maske** | SAM-ViT-Base (`1 nokta`) | Yaya başına (309 yaya) | **0.404** | **0.544** | IoU ≥ 0.5: `%17.8` | **0.374** |
| **İşaretle-Maske** | SAM-ViT-Base (`3 nokta`) | Yaya başına (309 yaya) | **0.837** | **0.901** | IoU ≥ 0.5: `%92.9` | **0.653** |
| **İşaretle-Maske** | SAM-ViT-Base (`kutu`) | Yaya başına (309 yaya) | **0.898** | **0.945** | IoU ≥ 0.5: `%100.0` | **0.822** |

> **Karşılaştırma Notu:** Semantik bölütleme tek bir birleşik `person` maskesi ürettiği için `0.832` değeri görüntü bazlıdır; Mask R-CNN ve SAM ise her yayayı ayrı maskelediği için `309` yaya üzerinden ölçülmüştür.

---

## 2. H2 – Piksel Doğruluğu Neden Yanıltıcıdır?

- Kontrol kümesinde piksellerin ortalama **`%82.32`**'si arka plandır.
- Hiç yaya tespit etmeden tüm piksellere "arka plan" diyen bir model bile **`0.823`** piksel doğruluğu alırken, `person` sınıfında **IoU = `0.000`** ve **Dice = `0.000`** kalır.
- DeepLabV3-ResNet50'de piksel doğruluğu **`0.962`** iken IoU **`0.832`**'dir; doğru bilinen arka plan pikselleri IoU/Dice hesabına girmediği için gerçek bölütleme kalitesi IoU ve Dice ile ölçülür.

---

## 3. H3 & H4 – İstem Türü (SAM) ve Örtüşen Yayalar (Adım 5)

- **İstem Etkisi (H3 / D2):** SAM tek nokta isteminde (`IoU = 0.404`) sıklıkla yalnızca kıyafet/parça maskesi üretmekte; 3 dikey noktaya geçildiğinde IoU **`0.837`**'e, gerçek kutu isteminde ise **`0.898`**'e yükselmektedir (`309/309` yayada `IoU >= 0.5`).
- **Örtüşen Yayalar (H4 / Adım 5 — 10 çift, 20 yaya satırı):**
  - **Semantik bölütleme** örtüşen 9 görüntüde birleşik piksel maskesinde yüksek (`0.874` IoU) olsa da **10 çiftin 10'unda da iki yayayı tek bileşende birleştirir**; bağlı bileşenle kişi ayırmaya çalışıldığında yaya başına IoU **`0.399`**'a düşer.
  - **Mask R-CNN**, geliştirme kümesinde seçilen sıkı `0.99` skor eşiğinde örtüşen bazı yayaların güven skoru hafif düştüğü için 6 yayayı eleyip **`0.557`** IoU alır; eşik `0.50` yapıldığında tüm örtüşen yayalar yakalanır ve IoU **`0.820`**'ye çıkar.
  - **SAM**, kutu istemiyle **`0.822`** ortalama IoU ile örtüşen çiftlerde en yüksek yaya bazlı ayrımı sağlar; ancak 1 nokta (`0.374`) ve 3 nokta (`0.653`) istemlerinde yandaki yayaya maske taşması ve eksik maskeleme belirgindir.
  - Ayrıntılı çift bazlı tablo: [results/overlap_comparison__control.md](../results/overlap_comparison__control.md).

---

## 4. Tek Değişkenli Deneyler Özeti (D1 – D5)

| Deney | Değişken | Test Edilen Değerler | Temel Bulgu |
|---|---|---|---|
| **D1** (3. Kişi) | Mask R-CNN maske eşiği | `0.3` / `0.5` / `0.7` | IoU: `0.777` / **`0.826`** / `0.811` • Dice: `0.855` / **`0.883`** / `0.873` (`0.5` en dengeli sınır) |
| **D2** (4. Kişi) | SAM istem türü | `1 nokta` / `3 nokta` / `kutu` | IoU: `0.404` / `0.837` / **`0.898`** (kutu istemi en kararlı) |
| **D3** (2. Kişi) | Semantik giriş uzun kenarı | `400` / `800` / `1200` | IoU: `0.796` / `0.824` / **`0.832`** • Model süresi: `38.0` / `133.2` / `293.1 ms` |
| **D4** (2. Kişi) | Semantik model | FCN / DeepLabV3 / LRASPP | IoU: `0.828` / **`0.832`** / `0.796` • Model süresi: `256.1` / `293.1` / `25.9 ms` |
| **D5** (3. Kişi) | Mask R-CNN skor eşiği | `0.3` / `0.5` / `0.8` *(baseline `0.99`)* | FP: `441` / `314` / `187` *(`32`)* • FN: `1` / `1` / `1` *(`17`)* (etiketlenmemiş gerçek insanlar düşük eşiklerde FP'yi artırır) |

---

## 5. Üç Yaklaşımın Güçlü ve Sınırlı Yönleri

| Boyut | Semantik Bölütleme | Örnek Bölütleme (Mask R-CNN) | İşaretle-Maske (SAM) |
|---|---|---|---|
| **Sınıf & Kimlik** | Sınıf üretir (`person`), kişileri ayırmaz | Hem sınıf (`person`) hem ayrı nesne kimliği üretir | Sınıf ve kimlik üretmez; kimlik verilen istemden gelir |
| **Dış Girdi Gereksinimi** | Yok (tam otomatik) | Yok (tam otomatik) | Her hedef için nokta veya kutu istemi gerekir |
| **Örtüşen Yayalar** | Tek parça birleştirir (`10/10` çift) | Kişileri ayırır; ancak çok sıkı skor eşiği örtüşenleri eleyebilir | Kutu istemiyle çok başarılı (`0.822`); tek noktada parça/taşma hatası yüksek (`0.374`) |
| **En Uygun Kullanım** | Hızlı yaya alanı/doluluk tespiti (ör. LRASPP) | Tam otomatik kişi sayımı ve ayrı maskeleme | Etkileşimli etiketleme veya güçlü bir dedektörün kutusuyla yüksek hassasiyetli maskeleme |
