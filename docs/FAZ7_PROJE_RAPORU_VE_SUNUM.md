# ⚖️ Faz 7: Proje Değerlendirme Raporu, Sistem Mimarisi ve Canlı Sunum Senaryosu

**Proje:** Hukukta YZ — Türkçe Sözleşme Analizi, Çelişki Tespiti ve Risk Değerlendirme Otomasyonu  
**Ekip:** 2 Kişilik Bitirme Projesi Ekibi  
**Değerlendirme Çıktıları (Tekrarlanabilir):** `scripts/run_faz7_evaluation.py` → `reports/faz7_evaluation/faz7_evaluation_summary.json`

---

## 1. Yönetici Özeti

Bu çalışma; Türkçe **Kira** ve **Gizlilik (NDA)** sözleşmelerini (`.pdf`, `.docx`, `.txt`) otomatik olarak maddelere ayıran, derin öğrenme modelleri (**BERTurk NER** ve **BERTurk Extractive QA**) ile hukuki varlık ve yanıtları çıkaran, bunları sembolik bir **hibrit kural ve mantıksal çelişki motoruyla** birleştirerek açıklanabilir risk raporu üreten uçtan uca bir web uygulaması sunar.

- **KVKK Uyumlu Veri Hattı:** 56 tekil gerçek/baro sözleşmesi (`0` maskelenmemiş PII) + sentetik veri seti; belge bazlı %0 sızıntılı bölme.
- **Gerçek Sözleşme Test Performansı:**
  - **NER (BERTurk):** `F1 = %71.37` (`P = %68.07`, `R = %75.00`, `n = 89` %100 gerçek test kaydı)
  - **QA (BERTurk SQuAD v2.0):** Zero-Shot `EM %33.01 / F1 %53.47` → Fine-Tuned **`EM %74.76 / F1 %83.26`** (`+41.75 EM`, `p = 1.85 × 10⁻⁹`), cevapsız sorularda **`%100.00` (23/23 sıfır halüsinasyon)**
  - **BM25 Madde Bulucu:** `Recall@5 = %90.91`, `MRR = 0.6692` (`99` gerçek çok-maddeli sorgu)
  - **Mantıksal Çelişki Tespiti:** `20` sözleşmelik benchmark'ta **`%100.00` Belge Doğruluğu** (`12 TP, 8 TN, 0 FP, 0 FN`) ve **`%100.00` Kategori F1**
- **Ablation Sonucu:** **Hibrit Sistem** (`Makro F1 = %99.54`, `Hata Oranı = %0.39`), hem **Sadece DL** (`%64.17`, Hata `%13.64`) hem de **Sadece Kural Tabanlı** (`%99.31`, Hata `%0.58`) yaklaşımları geride bırakmıştır.
- **Süre Azaltma Deneyi (Hedef ≥ %70):** 8 sözleşmede ortalama CPU sistem süresi **`12.14 sn`** ölçülmüş; manuel `92.26 dk` toplam inceleme süresi sistem destekli `16.35 dk`'ya inerek **`%82.28` süre azalması** elde edilmiştir (gerçek uzun baro sözleşmelerinde `%87.7–%95.7`).

---

## 2. Sistem Mimari Diyagramı

```mermaid
flowchart TD
    U["Kullanıcı / Avukat\n(PDF, DOCX, TXT Yükleme & QA Sohbet)"] --> FE["Faz 6: Web Arayüzü\n(frontend/index.html, app.js, styles.css)"]
    FE -->|"POST /analyze, POST /ask, GET /export"| API["Faz 6: FastAPI Backend\n(src/api/main.py, services.py, export.py)"]

    API --> PARSER["Faz 2: Belge İşleme & Segmentasyon\n(PyMuPDF + OCR Fallback + python-docx + Madde Bölücü)"]
    PARSER --> NER["Faz 3: BERTurk Hukuk NER\n(checkpoints/ner_turkish_legal — 8 Varlık Sınıfı)"]
    PARSER --> RET["Faz 4: BM25 Madde Erişim (Retriever)\n(Top-K İlgili Maddeler)"]
    RET --> QA["Faz 4: BERTurk Extractive QA\n(checkpoints/qa_legal — Sliding Window + Null Eşik 8.93)"]

    PARSER --> HYBRID["Faz 5: Hibrit Analiz Motoru\n(src/hybrid_engine/analyzer.py)"]
    NER --> HYBRID
    QA --> HYBRID

    subgraph RULES["Sembolik & Hibrit Katman (Explainable AI)"]
        HYBRID --> M1["1. Eksik Madde Tespiti\n(required_clauses.yaml + Semantik Benzerlik + NER + QA)"]
        HYBRID --> M2["2. Hibrit Risk Skorlama\n(risk_patterns.yaml + TBK Sayısal + NER RISKLI_IFADE)"]
        HYBRID --> M3["3. Mantıksal Çelişki Motoru\n(Süre, Tarih, Tutar/Aritmetik, Yetki/Hukuk, Fesih)"]
    end

    M1 --> REP["AnalysisReport JSON\n(0–100 Risk Puanı + Açıklamalar + Madde Referansları)"]
    M2 --> REP
    M3 --> REP
    REP --> API
    API --> EXP["HTML / Çok Sayfalı PDF Rapor\n(PyMuPDF Story + RFC 5987)"]
```

---

## 3. Uçtan Uca Model Performans Tablosu

![Model Performans Özeti](../reports/faz7_evaluation/model_performance_overview.png)

| Bileşen / Görev | Model / Yöntem | Değerlendirme Veri Seti | Precision | Recall | F1 / EM | Not |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Faz 3 — Hukuk NER** | `dbmdz/bert-base-turkish-cased` (T4 GPU) | `89` kayıt / `19` görülmemiş gerçek sözleşme | %68.07 | %75.00 | **F1 %71.37** | `TARIH` %100, `SURE` %87.64, `TARAF` %66.67, `TUTAR` %66.67 |
| **Faz 4 — QA (Zero-Shot)** | `savasy/bert-base-turkish-squad` | `103` soru / `19` görülmemiş gerçek sözleşme | — | — | EM %33.01 / F1 %53.47 | Eğitim öncesi referans |
| **Faz 4 — QA (Fine-Tuned)** | `checkpoints/qa_legal` (T4 GPU, `max_len=512`) | `103` soru (`80` cevaplı, `23` cevapsız) | — | — | **EM %74.76 / F1 %83.26** | `+41.75 EM` (`p = 1.85×10⁻⁹`), No-Answer **`%100.00`** |
| **Faz 4 — BM25 Retriever** | `BM25ClauseRetriever` | `27` gerçek çok-maddeli sözleşme (`99` sorgu) | — | **R@5 %90.91** | MRR **0.6692** | `R@1 = %51.52`, `R@3 = %80.81` |
| **Faz 5 — Çelişki Tespiti (Belge)** | Sembolik + NER + QA Hibrit | `20` sözleşme (`12` çelişkili, `8` temiz/zor negatif) | **%100.00** | **%100.00** | **F1 %100.00** | Doğruluk (Accuracy): **`%100.00`** (`0 FP`, `0 FN`) |
| **Faz 5 — Çelişki Tespiti (Kategori)** | 5 kategori (`duration`, `date`, `amount`, `jurisdiction`, `termination`) | `100` kategori kararı (`13` pozitif, `87` negatif) | **%100.00** | **%100.00** | **F1 %100.00** | Tüm 5 kategoride `%100` F1 |

---

## 4. Ablation (Karşılaştırma) Testi: Sadece Kural vs. Sadece DL vs. Hibrit

Aynı `20` altın-etiketli sözleşme (`data/annotated/faz7_benchmark_contracts.json`) üzerinde, gerçek eğitilmiş **BERTurk NER** (`checkpoints/ner_turkish_legal`) ve **BERTurk QA** (`checkpoints/qa_legal`) modelleriyle 3 mimari kıyaslanmıştır:

![Ablation Karşılaştırması](../reports/faz7_evaluation/ablation_comparison.png)

| Yaklaşım | Çelişki F1 (Hata %) | Riskli İfade F1 (Hata %) | Eksik Madde F1 (Hata %) | **Makro F1** | **Makro Hata Oranı** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sadece Derin Öğrenme (NER + QA)** | %56.25 (`%14.00`) | %60.00 (`%7.62`) | %76.26 (`%19.30`) | %64.17 | %13.64 |
| **Sadece Kural Tabanlı (Sembolik)** | %100.00 (`%0.00`) | %100.00 (`%0.00`) | %97.93 (`%1.75`) | %99.31 | %0.58 |
| **Hibrit Sistem (Kural + Semantik + DL)** | **%100.00 (`%0.00`)** | **%100.00 (`%0.00`)** | **%98.61 (`%1.17`)** | **%99.54** | **%0.39** |

### Akademik Yorum (Neden Hibrit Mimari Gerekli?)
1. **Sadece DL neden tek başına yetersiz kaldı (`%13.64` hata)?**
   - Saf NER/QA çıkarımı sembolik birim/aritmetik normalizasyonu yapamadığı için `"1 yıl"` ile `"12 ay"` eşdeğerliğini veya `"25.000 TL × 12 = 300.000 TL"` aritmetik tutarlılığını ayırt edemedi (`10` yanlış pozitif çelişki).
   - Ayrıca gerçek baro eğitim setinde `RISKLI_IFADE` örnek sayısı sınırlı olduğundan saf NER, sayısal TBK eşik ihlallerinin (`5 aylık depozito`, `aylık %12 faiz`) bir kısmını kaçırdı (`Recall = %42.86`).
2. **Sadece Kural Tabanlı sistemin sınırları nelerdir?**
   - Birebir anahtar kelimeye bağlı kaldığında farklı çekim ekleri veya eş anlamlı ifadelerle yazılan maddelerde (`bench_kira_11_clean_paraphrase_missing` gibi) yanlış eksik uyarısı (`FP = 1`) üretti.
   - Kural listesinde öngörülmemiş yeni risk ifadelerini yakalayamaz ve kullanıcının serbest doğal dil sorularını (`POST /ask`, QA `F1 = %83.26`) yanıtlayamaz.
3. **Hibrit Sistem neden en iyi dengeyi sağladı (`%0.39` hata)?**
   - Sayısal, tarihsel ve hukuki kesinlik gerektiren çelişki ve TBK kontrolleri sembolik katmanla **`%0` hata** ile çözüldü; semantik benzerlik + NER + yüksek güvenli QA çapraz doğrulaması eksik madde tespitindeki yanlış alarmı (`FP: 1 → 0`) sıfırladı; riskli ifadelerde NER doğrulaması güven skorunu güçlendirdi (ör. Demo Madde 6: `source = "hybrid"`, `97/100`).

---

## 5. %70 Süre Azaltma Deneyi (8 Sözleşme)

![Süre Azaltma Deneyi](../reports/faz7_evaluation/time_reduction_chart.png)

> **Şeffaf Metodoloji Notu:** Aşağıdaki **`Sistem CPU (sn)`** sütunu gerçek yerel CPU'da çalışan tam boru hattının (*Parser + BERTurk NER + BERTurk QA 12 soru + Hibrit Motor*) birebir ölçülmüş duvar saati süresidir. **`Manuel (dk)`** (`~95 kelime/dk` dikkatli hukuki okuma + `22 sn/madde` çapraz kontrol/checklist) ve **`Sistem Destekli (dk)`** (`Sistem CPU + 45 sn özet tarama + 25 sn/bulgu doğrulama`) tekrarlanabilir analitik zaman modeliyle hesaplanmıştır.

| Sözleşme | Tür | Kelime | Madde | Bulgu | Sistem CPU (sn) | Manuel (dk) | Sistem Destekli (dk) | **Süre Azalması** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kira_ornek_01_temiz.txt` | Kira | 236 | 8 | 1 | 10.09 | 5.42 | 1.33 | **%75.36** |
| `kira_ornek_02_riskli_celiskili.txt` | Kira | 162 | 8 | 5 | 12.41 | 4.64 | 3.04 | %34.46 |
| `nda_ornek_01_temiz.txt` | NDA | 173 | 7 | 2 | 11.33 | 4.39 | 1.77 | %59.61 |
| `demo_sunum_sozlesmesi.txt` | Kira | 267 | 8 | 5 | 11.36 | 5.74 | 3.02 | %47.38 |
| `real_kira_01.txt` *(Gerçek Baro)* | Kira | 1484 | 21 | 2 | 12.64 | 23.32 | 1.79 | **%92.31** |
| `real_kira_02.txt` *(Gerçek Baro)* | Kira | 1116 | 17 | 3 | 12.25 | 17.98 | 2.20 | **%87.74** |
| `real_nda_01.txt` *(Gerçek Baro)* | NDA | 1849 | 11 | 0 | 15.56 | 23.50 | 1.01 | **%95.70** |
| `real_nda_02.txt` *(Gerçek Baro)* | NDA | 447 | 7 | 3 | 11.50 | 7.27 | 2.19 | %69.86 |
| **TOPLAM / GENEL** | **8 Belge** | **5734** | **87** | **21** | **Ort. 12.14 sn** | **92.26 dk** | **16.35 dk** | **%82.28 ✅** |

- **Temel Bulgu:** Kısa 1 sayfalık riskli sözleşmelerde avukatın 5 ayrı bulguyu doğrulama süresi sabit taban oluşturduğu için azalma `%34–%47` bandında kalırken, gerçek hukuk pratiğindeki uzun baro sözleşmelerinde (`1.100–1.850` kelime) sistem **12–15 saniyede** tam tarama yaptığı için kazanç **`%87.7–%95.7`** düzeyine çıkmakta, 8 sözleşme toplamında **`%82.28`** ile **`≥ %70`** proje hedefi açık farkla aşılmaktadır.

### Jüri Öncesi Opsiyonel Canlı Kronometre Kayıt Şablonu (İnsan Deneyi)
Ekip üyeleri veya gönüllü okuyucularla 5 sözleşmede gerçek kronometre ölçümü eklemek için:

| Sözleşme | Okuyucu | Manuel Süre (dk:sn) | Sistem Destekli Süre (dk:sn) | Manuel Yakalanan Hata | Sistem Destekli Yakalanan Hata |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `demo_sunum_sozlesmesi.txt` | Üye A / B | ___ : ___ | ___ : ___ | ___ / 5 | ___ / 5 |
| `real_kira_01.txt` | Üye A / B | ___ : ___ | ___ : ___ | ___ | ___ |
| `real_nda_01.txt` | Üye A / B | ___ : ___ | ___ : ___ | ___ | ___ |

---

## 6. Canlı Demo Senaryosu (Jüri Sunumu — 5 Dakika)

**Demo Dosyası:** `data/raw/demo_sunum_sozlesmesi.txt` (Web arayüzünde **"Tek Tıkla Demo Sözleşmeleri"** alanında otomatik listelenir.)

### Sunum Öncesi Hazırlık
```powershell
.\.venv\Scripts\python.exe -m src.api --host 127.0.0.1 --port 8000
```
Tarayıcıda `http://127.0.0.1:8000` açın ve sağ üstteki 3 yeşil rozeti jüriye gösterin:
- `Hibrit Motor: Hazır` | `QA: Model Yüklü` | `NER: Model Yüklü`

### Adım Adım Akış
1. **Tek Tıkla Analiz (`~9.5 sn`):** `Demo Sunum Sozlesmesi` butonuna tıklayın (veya aynı dosyayı sürükle-bırak yükleyin).
2. **Genel Risk Puanı (`100 / 100 — Yüksek Risk`):** Sağ üstteki SVG göstergesini ve adım sürelerini (`Ayrıştırma ~1 ms`, `NER ~417 ms`, `QA ~9.0 sn`, `Hibrit ~25 ms`) gösterin.
3. **2 Mantıksal Çelişki (Yan Yana Görünüm):**
   - **Süre Çelişkisi:** `Madde 6` (`"1 yıl"`) ↔ `Madde 8` (`"24 ay"`) — karta tıklayıp sol panelde ilgili maddeye zıplamayı gösterin.
   - **Yetki Çelişkisi:** `Madde 7` (`"İstanbul Anadolu Mahkemeleri"`) ↔ `Madde 8` (`"Ankara Mahkemeleri"`).
4. **1 Eksik Madde + 2 Yüksek Riskli İfade (`Eksik & Risk` Sekmesi):**
   - **Eksik Madde (1):** *Kira Artış Oranı* (TBK m.344 / TÜFE hükmü eksik → Orta Risk + somut öneri).
   - **Yüksek Riskli İfade #1 (`Madde 6` — `Hibrit 97/100`):** *"herhangi bir gerekçe göstermeksizin tek taraflı feshedebilir"* — hem kural motoru hem **BERTurk NER (`RISKLI_IFADE`, `0.98` güven)** tarafından birlikte doğrulandığını vurgulayın!
   - **Yüksek Riskli İfade #2 (`Madde 8` — `Kural 88/100`):** *"sınırsız sorumlu"* — üst sınırı olmayan tazminat yükümlülüğü.
5. **Sol Panel NER Etiketleri:** `NER Etiketleri` anahtarını açıp kapatarak `25.000 TL (TUTAR)`, `50.000 TL (TUTAR)`, `01.01.2026 (TARIH)`, `1 yıl (SURE)`, `15 gün (SURE)`, `İstanbul Anadolu Mahkemeleri ve İcra Daireleri (YETKILI_MAHKEME)` vurgularını gösterin.
6. **Canlı QA Sohbeti (`Soru Sor` Sekmesi):**
   - Cevaplı soru: *"Depozito tutarı nedir?"* → `50.000 TL` (`Madde 4`, karakter aralığı ve `~%100` güven).
   - **Halüsinasyon Testi (Cevapsız Soru):** *"Geç ödeme halinde uygulanacak gecikme faizi nedir?"* → Model uydurmadan **"Bu sorunun cevabı sözleşme metninde açıkça bulunamadı"** yanıtını döner (`No-Answer %100`).
7. **Rapor Dışa Aktarma:** Sağ üstten **`PDF Rapor`** veya **`HTML Rapor`** butonuna tıklayarak Türkçe karakter destekli çok sayfalı denetim raporunu indirin.

---

## 7. Yeniden Çalıştırma Komutları

```powershell
# Faz 7 tam değerlendirme (gerçek BERTurk NER + QA modelleri + 3 grafik)
.\.venv\Scripts\python.exe scripts/run_faz7_evaluation.py

# Hızlı doğrulama modu (CI / checkpoint'siz ortam)
.\.venv\Scripts\python.exe scripts/run_faz7_evaluation.py --fast

# Tüm proje test paketi
.\.venv\Scripts\python.exe -m pytest -v
```
