# 🏷️ Türkçe Hukuk NER Etiketleme Rehberi (Annotation Guideline)

Bu rehber, **Kira** ve **Gizlilik (NDA)** sözleşmelerinin tutarlı şekilde etiketlenmesi için iki ekip üyesinin de uyması gereken kuralları tanımlar.

---

## 1. BIO Formatı Nedir?
Her kelime (token) üç durumdan birini alır:
- **`B-<ETIKET>` (Beginning):** Varlığın **ilk** kelimesi (örn. `Ahmet` → `B-TARAF`).
- **`I-<ETIKET>` (Inside):** Aynı varlığın **devam** kelimeleri (örn. `Yılmaz` → `I-TARAF`).
- **`O` (Outside):** Hiçbir hukuki varlığa ait olmayan kelime.

> ⚠️ **Kural:** `I-X` etiketi hiçbir zaman `O` etiketinden veya farklı bir `B-Y` etiketinden hemen sonra gelemez.

---

## 2. Etiket Seti (8 Ana Varlık Tipi)

| Etiket | Tanım | Pozitif Örnek (Etiketlenecek) | Negatif / Dikkat Edilecek Durum |
| :--- | :--- | :--- | :--- |
| **`TARAF`** | Sözleşmeyi imzalayan gerçek veya tüzel kişiler ile hukuki sıfatları | `ABC Teknoloji A.Ş.`, `Ahmet Demir`, `Kiraya Veren` (kişi adı yerine geçiyorsa) | Genel "taraflar" kelimesi tek başına etiketlenmez (`O`). |
| **`TARIH`** | Belirli takvim tarihleri | `01.01.2026`, `15 Mart 2026` | "1 yıl" gibi süreler `SURE` olur, `TARIH` değil. |
| **`SURE`** | Zaman aralığı, dönem veya bildirim süresi | `1 (bir) yıl`, `30 gün önceden`, `5 yıl süreyle` | Tarih noktaları (`01.01.2026`) `TARIH` etiketini alır. |
| **`TUTAR`** | Parasal bedel, depozito, tazminat veya artış oranı | `25.000 TL`, `50.000 ABD Doları`, `%25 oranında` | Para birimi tutarla birlikte tek parça etiketlenir (`25.000` `B-TUTAR`, `TL` `I-TUTAR`). |
| **`CEZAI_SART`** | İhlal veya gecikme halinde uygulanacak yaptırım/ceza ifadeleri | `aylık %5 gecikme faizi`, `100.000 TL cezai şart ödeyecektir` | Sadece normal kira bedeli `TUTAR`dır; ceza bağlamındaki ifade `CEZAI_SART` olur. |
| **`YUKUMLULUK`** | Bir tarafın yapması veya yapmaması gereken açık hukuki edim | `üçüncü kişilere ifşa etmeyecektir`, `bakım ve onarımını üstlenir` | Sadece kısa fiil/eylem öbeğini alın; tüm 4 satırlık paragrafı tek varlık yapmayın. |
| **`YETKILI_MAHKEME`** | Uyuşmazlıkta görevli/yetkili mahkeme veya tahkim yeri | `İstanbul Anadolu Mahkemeleri ve İcra Daireleri`, `ISTAC Tahkim Merkezi` | Tek başına "mahkeme" kelimesi (`O`), şehir/kurumla birlikte etiketlenir. |
| **`RISKLI_IFADE`** | Tek taraflı ağır, muğlak veya kanuna aykırı risk barındıran ifade | `hiçbir gerekçe göstermeksizin tek taraflı feshedebilir`, `sınırsız tazminat sorumluluğu` | Standart dengeli fesih ifadeleri (`30 gün önce yazılı bildirimle`) `RISKLI_IFADE` değildir. |

---

## 3. İki Kişilik Etiketleme ve Uzlaşı (IAA) Akışı
1. **Ortak Kalibrasyon:** Önce 5 sözleşmeyi ikiniz de ayrı ayrı etiketleyin.
2. **Fark İnceleme:** `RISKLI_IFADE` ve `YUKUMLULUK` sınırlarındaki farklılıkları tartışıp bu rehbere not düşün.
3. **Veri Kalitesi:** Kalan sözleşmeleri bölüşün; Label Studio'dan JSON dışa aktarımını aldıktan sonra `src/data_prep/validate_dataset.py` ile BIO geçişlerini doğrulayın.
