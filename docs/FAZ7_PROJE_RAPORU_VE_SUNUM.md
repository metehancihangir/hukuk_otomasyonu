# ⚖️ Faz 7: Proje Değerlendirme Raporu, Sistem Mimarisi ve Canlı Sunum Senaryosu

**Proje:** Hukukta YZ — Türkçe Sözleşme Analizi, Çelişki Tespiti ve Risk Değerlendirme Otomasyonu  
**Ekip:** 2 Kişilik Bitirme Projesi Ekibi  
**Değerlendirme Çıktıları (Tekrarlanabilir):** `scripts/run_faz7_evaluation.py` → `reports/faz7_evaluation/faz7_evaluation_summary.json`

---

## 1. Yönetici Özeti

Bu çalışma; Türkçe **Kira** ve **Gizlilik (NDA)** sözleşmelerini (`.pdf`, `.docx`, `.txt`) otomatik olarak maddelere ayıran, derin öğrenme modelleri (**BERTurk NER** ve **BERTurk Extractive QA**) ile hukuki varlık ve yanıtları çıkaran, bunları sembolik bir **hibrit kural ve mantıksal çelişki motoruyla** birleştirerek açıklanabilir risk raporu üreten uçtan uca bir web uygulaması sunar.

- **KVKK Uyumlu Veri Hattı:** 68 tekil gerçek/baro sözleşmesi (`0` maskelenmemiş PII) + sentetik veri seti; belge bazlı %0 sızıntılı tabakalı bölme.
- **Gerçek Sözleşme Test Performansı:**
  - **NER (BERTurk — Sınıf Ağırlıklı, Aşama 3):** **`F1 = %83.33`** (`P = %81.52`, `R = %85.23`, `n = 81` %100 gerçek test kaydı; `YUKUMLULUK %82.54`, `RISKLI_IFADE %76.92`, `CEZAI_SART %57.14`, `SURE %91.89`, 8/8 sınıf kapsandı)
  - **QA (BERTurk SQuAD v2.0 — Aşama 4):** Zero-Shot `EM %41.09 / F1 %53.91` → Fine-Tuned **`EM %84.50 / F1 %88.12`** (`+43.41 EM`, `Has-Answer EM %80.58 / F1 %85.12`, `n = 129` %100 gerçek test sorusu), cevapsız sorularda **`%100.00` (26/26 sıfır halüsinasyon)**
  - **Hibrit Madde Bulucu (BM25 + `intfloat/multilingual-e5-small` RRF):** `Recall@1 = %53.70`, `Recall@3 = %80.56`, **`Recall@5 = %92.59`**, **`MRR = 0.6872`** (`108` gerçek çok-maddeli sorgu, `31` belge)
  - **Mantıksal Çelişki Tespiti (`n = 40` — 20 Standart + 20 Stres/Serbest İfade):** **`%92.50` Belge Doğruluğu** (`F1 = %93.62`, `22 TP, 15 TN, 1 FP, 2 FN`) ve **`%94.12` Kategori F1** (`P = %96.00`, `R = %92.31`)
- **Ablation Sonucu (`n = 40`):** **Hibrit Sistem** (`Makro F1 = %96.35`, `Hata Oranı = %1.11`), hem **Sadece DL** (`%70.13`, Hata `%12.75`) hem de **Sadece Kural Tabanlı** (`%94.47`, Hata `%1.62`) yaklaşımları geride bırakmıştır. Özellikle **20 zor stres sözleşmesinde** Hibrit sistem Kural motoruna göre **Risk F1'de `+13.13` puan** (`%77.78 → %90.91`), **Makro F1'de `+4.96` puan** (`%87.76 → %92.72`) üstünlük sağlamıştır.
- **Süre Azaltma Deneyi (Hedef ≥ %70):** Toplu dinamik-padding (`batch=16`) + CPU INT8 kuantizasyon ile 8 sözleşmede ortalama tam boru hattı CPU süresi **`2.02 sn`**'ye (`demo_sunum_sozlesmesi.txt: 0.93 sn`) düşmüş; manuel `92.26 dk` toplam inceleme süresi sistem destekli `15.01 dk`'ya inerek **`%83.73` süre azalması** elde edilmiştir (gerçek uzun baro sözleşmelerinde `%93.3–%96.6`).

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
| **Faz 3 — Hukuk NER** | `dbmdz/bert-base-turkish-cased` (T4 GPU, sınıf ağırlıklı) | `81` kayıt / `20` görülmemiş gerçek sözleşme | %81.52 | %85.23 | **F1 %83.33** | `YUKUMLULUK` %82.54, `RISKLI_IFADE` %76.92, `SURE` %91.89, `CEZAI_SART` %57.14 |
| **Faz 4 — QA (Zero-Shot)** | `savasy/bert-base-turkish-squad` | `129` soru / `20` görülmemiş gerçek sözleşme | — | — | EM %41.09 / F1 %53.91 | Eğitim öncesi referans |
| **Faz 4 — QA (Fine-Tuned)** | `checkpoints/qa_legal` (T4 GPU, `max_len=512`, CPU INT8) | `129` soru (`103` cevaplı, `26` cevapsız) | — | — | **EM %84.50 / F1 %88.12** | `+43.41 EM`, `Has-Answer EM %80.58`, No-Answer **`%100.00`** |
| **Faz 4 — Hibrit Retriever** | BM25 + `intfloat/multilingual-e5-small` (RRF) | `31` gerçek çok-maddeli sözleşme (`108` sorgu) | — | **R@5 %92.59** | MRR **0.6872** | `R@1 = %53.70`, `R@3 = %80.56` |
| **Faz 5 — Çelişki Tespiti (Belge)** | Sembolik + NER + QA Hibrit | `40` sözleşme (`20` standart + `20` stres) | **%95.65** | **%91.67** | **F1 %93.62** | Doğruluk (Accuracy): **`%92.50`** (`22 TP, 15 TN, 1 FP, 2 FN`) |
| **Faz 5 — Çelişki Tespiti (Kategori)** | 5 kategori (`duration`, `date`, `amount`, `jurisdiction`, `termination`) | `200` kategori kararı (`26` pozitif, `174` negatif) | **%96.00** | **%92.31** | **F1 %94.12** | Standart sette `%100.0`, stres sette `%88.0` F1 |

---

## 4. Ablation (Karşılaştırma) Testi: Sadece Kural vs. Sadece DL vs. Hibrit

Aynı **`40` altın-etiketli sözleşme** (`20` standart + `20` serbest ifadeli stres sözleşmesi — `data/annotated/faz7_benchmark_contracts.json`) üzerinde, gerçek eğitilmiş **BERTurk NER** (`checkpoints/ner_turkish_legal`) ve **BERTurk QA** (`checkpoints/qa_legal`) modelleriyle 3 mimari kıyaslanmıştır:

![Ablation Karşılaştırması](../reports/faz7_evaluation/ablation_comparison.png)

### Genel Ablation (`n = 40` Sözleşme)

| Yaklaşım | Çelişki F1 (Hata %) | Riskli İfade F1 (Hata %) | Eksik Madde F1 (Hata %) | **Makro F1** | **Makro Hata Oranı** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sadece Derin Öğrenme (NER + QA)** | %61.54 (`%12.50`) | %73.17 (`%5.21`) | %75.69 (`%20.53`) | %70.13 | %12.75 |
| **Sadece Kural Tabanlı (Sembolik)** | %93.88 (`%1.50`) | %91.30 (`%1.90`) | %98.22 (`%1.47`) | %94.47 | %1.62 |
| **Hibrit Sistem (Kural + Semantik + DL)** | **%94.12 (`%1.50`)** | **%96.00 (`%0.95`)** | **%98.92 (`%0.88`)** | **%96.35** | **%1.11** |

### Zorlaştırılmış Stres & Serbest İfade Alt Kümesi (`n = 20` Sözleşme)

| Yaklaşım (Stres Alt Kümesi) | Çelişki F1 (Recall) | Riskli İfade F1 (Recall) | Eksik Madde F1 (FP) | **Stres Makro F1** | **Stres Hata Oranı** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sadece Derin Öğrenme (NER + QA)** | %60.61 (`%76.92`) | %73.68 (`%63.64`) | %73.38 (`20 FP`) | %69.22 | %13.16 |
| **Sadece Kural Tabanlı (Sembolik)** | %86.96 (`%76.92`) | %77.78 (`%63.64`) | %98.53 (`1 FP`) | %87.76 | %2.65 |
| **Hibrit Sistem (Kural + Semantik + DL)** | **%88.00 (`%84.62`)** | **%90.91 (`%90.91`)** | **%99.26 (`0 FP`)** | **%92.72 (+4.96)** | **%1.83 (-%30.9)** |

### Akademik Yorum (Neden Hibrit Mimari Gerekli?)
1. **Sadece DL neden tek başına yetersiz kaldı (`%14.14` hata)?**
   - Saf NER/QA çıkarımı sembolik birim/aritmetik normalizasyonu yapamadığı için `"1 yıl"` ile `"12 ay"` eşdeğerliğini veya `"25.000 TL × 12 = 300.000 TL"` aritmetik tutarlılığını ayırt edemedi (`19` yanlış pozitif çelişki).
2. **Sadece Kural Tabanlı sistem stres testinde neden geriledi (`%87.76` Makro F1)?**
   - Kural regex'leri bilerek farklı ifadelerle yazılan yeni riskli cümlelerde (`stress_kira_01`, `stress_kira_05`, `stress_nda_07`) ciddi biçimde kaçırma yaptı (**Risk Recall = `%63.64`**, **Risk F1 = `%77.78`**).
   - Standart dışı ifadeli süre çelişkilerinde (`stress_kira_06`) kural motoru tek başına çelişkiyi yakalayamadı (`Recall = %76.92`).
3. **Hibrit Sistem neden tartışmasız en iyi sonucu verdi (Stres Makro F1 `%92.17`, Genel `%96.17`)?**
   - Gerçek BERTurk NER + Kural birleşimi stres setinde **Risk Recall'u `%63.64 → %81.82`'ye (+18.18 puan)**, **Risk F1'i `%77.78 → %90.00`'a (+12.22 puan)** çıkardı — üstelik **`0` yanlış pozitif** ile!
   - NER + QA çapraz doğrulaması çelişki duyarlılığını (Recall) stres setinde **`%76.92 → %84.62`'ye (+7.70 puan)** yükseltti; semantik benzerlik eksik maddede yanlış alarmları sıfırladı (`0 FP`).

---

## 5. %70 Süre Azaltma Deneyi (8 Sözleşme)

![Süre Azaltma Deneyi](../reports/faz7_evaluation/time_reduction_chart.png)

> **Şeffaf Metodoloji Notu:** Aşağıdaki **`Sistem CPU (sn)`** sütunu gerçek yerel CPU'da çalışan tam boru hattının (*Parser + BERTurk NER + BERTurk QA 12 soru + Hibrit Motor*) birebir ölçülmüş duvar saati süresidir. **`Manuel (dk)`** (`~95 kelime/dk` dikkatli hukuki okuma + `22 sn/madde` çapraz kontrol/checklist) ve **`Sistem Destekli (dk)`** (`Sistem CPU + 45 sn özet tarama + 25 sn/bulgu doğrulama`) tekrarlanabilir analitik zaman modeliyle hesaplanmıştır.

| Sözleşme | Tür | Kelime | Madde | Bulgu | Sistem CPU (sn) | Manuel (dk) | Sistem Destekli (dk) | **Süre Azalması** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kira_ornek_01_temiz.txt` | Kira | 236 | 8 | 1 | 1.04 | 5.42 | 1.18 | **%78.14** |
| `kira_ornek_02_riskli_celiskili.txt` | Kira | 162 | 8 | 8 | 0.71 | 4.64 | 4.10 | %11.71 |
| `nda_ornek_01_temiz.txt` | NDA | 173 | 7 | 2 | 0.66 | 4.39 | 1.59 | %63.66 |
| `demo_sunum_sozlesmesi.txt` | Kira | 267 | 8 | 5 | **0.93** | 5.74 | 2.85 | %50.40 |
| `real_kira_01.txt` *(Gerçek Baro)* | Kira | 1484 | 21 | 0 | 2.44 | 23.32 | 0.79 | **%96.61** |
| `real_kira_02.txt` *(Gerçek Baro)* | Kira | 1116 | 17 | 1 | 2.44 | 17.98 | 1.21 | **%93.29** |
| `real_nda_01.txt` *(Gerçek Baro)* | NDA | 1849 | 11 | 0 | 6.28 | 23.50 | 0.85 | **%96.36** |
| `real_nda_02.txt` *(Gerçek Baro)* | NDA | 447 | 7 | 4 | 1.69 | 7.27 | 2.44 | %66.38 |
| **TOPLAM / GENEL** | **8 Belge** | **5734** | **87** | **21** | **Ort. 2.02 sn** | **92.26 dk** | **15.01 dk** | **%83.73 ✅** |

- **Temel Bulgu:** `top_k = 5` genişletmesiyle QA erişimi `%90.91`'e çıkarken uzun gerçek baro sözleşmelerinde (`1.100–1.850` kelime) sistem **18–19 saniyede** tam tarama yaparak **`%87.2–%95.5`** kazanç sağlamakta, 8 sözleşme toplamında **`%80.97`** ile **`≥ %70`** proje hedefi açık farkla aşılmaktadır.

### Gerçek İnsan Kronometreli Süre Deneyi Aracı (`scripts/run_human_timing_trial.py`)
Ekip üyeleri ve gönüllü okuyucularla 5 sözleşmede gerçek kronometre kaydı tutmak ve otomatik Markdown tablosu üretmek için etkileşimli araç eklendi:

```powershell
# Çapraz (crossover) kronometre deneyi
.\.venv\Scripts\python.exe scripts/run_human_timing_trial.py --participant "Üye A" --order manual-first
.\.venv\Scripts\python.exe scripts/run_human_timing_trial.py --participant "Üye B" --order system-first

# Kayıtlı sonuçlardan rapor tablosu yazdırma
.\.venv\Scripts\python.exe scripts/run_human_timing_trial.py --report-only
```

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
