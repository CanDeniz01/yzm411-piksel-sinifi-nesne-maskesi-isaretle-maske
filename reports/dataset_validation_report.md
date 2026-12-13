# Penn-Fudan Pedestrian Veri Seti Doğrulama ve Ayrım Raporu

## 1. Doğrulama Özeti (170 / 170 Başarılı)
- **Toplam görüntü / maske / anotasyon dosyası:** `170` görüntü, `170` maske (`_mask.png`), `170` anotasyon (`.txt`) — **%100 dosya eşleşmesi doğrulandı.**
- **Boyut ve renk uzayı kontrolü:** Tüm görüntüler `RGB`, tüm maskeler `L` (8-bit gri tonlama) modunda ve piksel boyutları görüntü-maske arasında birebir aynı.
- **Maske kimlik doğrulaması:** Tüm `170` maske PNG'sinde arka plan `0`, her yaya ise `1, 2, ..., K` şeklinde ardışık ve benzersiz tam sayı kimliğiyle temsil ediliyor (`0` hata).
- **Yaya sayısı notu (345 vs 423):** Veri setinin web sayfasında başlangıç yayını olan ACCV 2007 makalesindeki `345` yaya sayısı yazmaktadır. Güncel dağıtımda `added-object-list.txt` ile küçük/yüksek örtüşmeli `78` yaya daha etiketlenerek toplam **`423`** yaya maskesi (ve aynı sayıda anotasyon kutusu) sunulmuştur. Doğrulamada maske ID sayısı ile anotasyon kutu sayısı `170/170` görüntüde birebir eşleşmiştir.

## 2. Tohumlu (Seed=42) 50 Geliştirme / 120 Kontrol Ayrımı
| Küme | Görüntü Sayısı | FudanPed / PennPed | Toplam Yaya | Örtüşen Görüntü (Kutu IoU > 0.2) | Örtüşen Yaya Çifti |
|---|---:|---:|---:|---:|---:|
| **Geliştirme (`splits/dev_50.txt`)** | 50 | 24 / 26 | 114 | 4 | 4 |
| **Kontrol (`splits/control_120.txt`)** | 120 | 50 / 70 | 309 | 9 | 10 |
| **Toplam** | 170 | 74 / 96 | 423 | 13 | 14 |

- **Ortalama arka plan piksel oranı:** Tüm veri setinde **`82.72%`**, kontrol kümesinde **`82.32%`** (H2 hedefi için piksel doğruluğu yorumunda referans değer).

## 3. Kontrol Kümesindeki Örtüşen Yaya Çiftleri (Gerçek Kutu IoU > 0.2)
Aşağıdaki `10` yaya çifti (Adım 5 ve H4 hedefi kapsamında) kontrol kümesinde özel olarak raporlanmalıdır:

| Görüntü ID | Yaya Kimlik Çifti | Gerçek Kutu IoU |
|---|---|---:|
| `FudanPed00025` | 1 - 6 | 0.2806 |
| `PennPed00007` | 1 - 2 | 0.2252 |
| `PennPed00008` | 2 - 3 | 0.2422 |
| `PennPed00008` | 3 - 4 | 0.2369 |
| `PennPed00034` | 1 - 4 | 0.5030 |
| `PennPed00035` | 1 - 3 | 0.2509 |
| `PennPed00057` | 1 - 2 | 0.4300 |
| `PennPed00058` | 3 - 4 | 0.2376 |
| `PennPed00066` | 1 - 3 | 0.2558 |
| `PennPed00090` | 1 - 2 | 0.2254 |

## 4. Veri Setinin Kullanım Koşulu ve Kaynak Bilgisi
- **Kaynak:** https://www.cis.upenn.edu/~jshi/ped_html/
- **İlgili Yayın:** Liming Wang, Jianbo Shi, Gang Song, I-fan Shen, *"Object Detection Combining Recognition and Segmentation"*, ACCV 2007.
- **Kullanım Koşulu (`readme.txt` & web sayfası kaynak metni):**
  - Telif hakları yazarlara / telif hakkı sahiplerine aittir; kopyalayan herkes ilgili telif hakkı koşullarına uymakla yükümlüdür.
  - Çoğu durumda bu materyal telif hakkı sahibinin açık izni olmaksızın yeniden yayımlanamaz (*"may not be reposted without the explicit permission of the copyright holder"*).
  - Bu nedenle GitHub deposunda ham veri dosyaları paylaşılmamış, her ekip üyesinin veriyi doğrudan resmi kaynaktan indirmesi için `scripts/01_download_data.py` sağlanmıştır.

```text
3. Acknowledgement

This material is presented to ensure timely dissemination of scholarly and technical work.
Copyright and all rights therein are retained by authors or by other copyright holders. 
 All persons copying this information are expected to adhere to the terms and constraints invoked by 
 each author's copyright. In most cases, these works may not be reposted without 
 the explicit permission of the copyright holder.

4. Related publication
[1] Object Detection Combining Recognition and Segmentation. Liming Wang, Jianbo Shi, Gang Song, I-fan Shen. To Appear in Eighth Asian Conference on Computer Vision(ACCV) 2007
```
