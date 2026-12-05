# ⚖️ Hukukta YZ — Türkçe Sözleşme Analizi, Çelişki Tespiti ve Risk Değerlendirme Otomasyonu

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-BERTurk-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend%20%2B%20Web%20UI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-86%20Passed-16a34a?logo=pytest&logoColor=white)
![KVKK](https://img.shields.io/badge/KVKK-0%20PII%20Leakage-2563eb)

Türkçe **Kira** ve **Gizlilik (NDA)** sözleşmelerini (`.pdf`, `.docx`, `.txt`) otomatik olarak maddelere ayıran; ince ayarlı **BERTurk NER** ve **BERTurk Extractive QA** modellerini sembolik **kural, semantik benzerlik ve mantıksal çelişki motoruyla** birleştirerek açıklanabilir risk raporu (0–100), yan yana çelişki görünümü, serbest soru-cevap sohbeti ve HTML/PDF dışa aktarma sunan **hibrit yapay zeka** sistemidir.

> **Proje Kapsamı:** Proje 1 & Bitirme Projesi 1 (2 Kişilik Ekip)  
> **GitHub:** https://github.com/metehancihangir/hukuk_otomasyonu

---

## ✨ Öne Çıkan Özellikler

| Yetenek | Açıklama | Modül |
| :--- | :--- | :--- |
| **Belge İşleme & OCR** | PDF (PyMuPDF + taranmış belge OCR fallback), DOCX ve TXT dosyalarından başlık + madde segmentasyonu | `src/parser/` |
| **KVKK Anonimleştirme** | TCKN, VKN, IBAN, telefon, e-posta ve taraf bilgilerinin otomatik maskelenmesi (`0` sızıntı) | `src/data_prep/` |
| **Türkçe Hukuk NER (8 Sınıf)** | `TARAF`, `TUTAR`, `TARIH`, `SURE`, `CEZAI_SART`, `YUKUMLULUK`, `YETKILI_MAHKEME`, `RISKLI_IFADE` | `src/models/ner/` |
| **Uzun Belge Extractive QA** | Hibrit BM25 + Multilingual E5 RRF Retriever + Toplu Dinamik-Padding Sliding Window (`batch=16`, CPU INT8) + kalibre null eşik | `src/models/qa/` |
| **Hibrit Risk & Çelişki Motoru** | Zorunlu eksik madde tespiti, TBK + NER hibrit risk skorlama (0–100) ve 5 kategoride mantıksal çelişki tespiti | `src/hybrid_engine/` |
| **Web Arayüzü & Raporlama** | Risk renklendirmeli iki panelli arayüz, inline NER etiketleri, QA sohbeti ve çok sayfalı Türkçe PDF/HTML dışa aktarma | `src/api/`, `frontend/` |

---

## 🏗️ Sistem Mimarisi

```mermaid
flowchart TD
    U["Kullanıcı / Avukat\n(PDF, DOCX, TXT & QA Sohbet)"] --> FE["Web Arayüzü\n(frontend/index.html, app.js, styles.css)"]
    FE -->|"POST /analyze · POST /ask · GET /export"| API["FastAPI Backend\n(src/api/main.py, services.py, export.py)"]

    API --> PARSER["Faz 2: Belge İşleme & Madde Segmentasyonu"]
    PARSER --> NER["Faz 3: BERTurk Hukuk NER\n(8 Varlık Sınıfı)"]
    PARSER --> RET["Faz 4: Hibrit RRF Retriever\n(BM25 + E5, Recall@5: %92.59)"]
    RET --> QA["Faz 4: BERTurk Extractive QA\n(Batched INT8 + Null Eşik)"]

    PARSER --> HYBRID["Faz 5: Hibrit Analiz Motoru"]
    NER --> HYBRID
    QA --> HYBRID

    subgraph HIBRIT["Açıklanabilir Hibrit Zeka (Explainable AI)"]
        HYBRID --> M1["Eksik Madde Tespiti\n(YAML + Semantik + NER + QA)"]
        HYBRID --> M2["Hibrit Risk Skorlama\n(Kural + TBK + NER)"]
        HYBRID --> M3["Mantıksal Çelişki Motoru\n(Süre · Tarih · Tutar · Yetki · Fesih)"]
    end

    M1 --> REP["AnalysisReport JSON\n(0–100 Skor + Madde Referansları)"]
    M2 --> REP
    M3 --> REP
    REP --> API
    API --> EXP["İndirilebilir HTML / PDF Raporu"]
```

---

## 📊 Değerlendirme ve Deney Sonuçları

Tüm derin öğrenme değerlendirmeleri **%100 gerçek ve eğitimde hiç görülmemiş baro/şablon sözleşmeleri** üzerinde (belge bazlı %0 veri sızıntısı ile) gerçekleştirilmiştir.

### 1. Uçtan Uca Model Performans Tablosu

| Bileşen | Model / Yöntem | Test Seti | Precision | Recall | F1 / EM | Öne Çıkan Bulgu |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Faz 3 — Hukuk NER** | `dbmdz/bert-base-turkish-cased` (T4 GPU, sınıf ağırlıklı) | `81` kayıt (`20` görülmemiş gerçek belge) | %81.52 | %85.23 | **F1 %83.33** | `YUKUMLULUK` %82.54, `RISKLI_IFADE` %76.92, `SURE` %91.89, 8/8 sınıf |
| **Faz 4 — QA (Zero-Shot)** | `savasy/bert-base-turkish-squad` | `129` soru (`20` görülmemiş gerçek belge) | — | — | EM %41.09 / F1 %53.91 | İnce ayar öncesi referans |
| **Faz 4 — QA (Fine-Tuned)** | `checkpoints/qa_legal` (T4 GPU, `max_len=512`, CPU INT8) | `129` soru (`103` cevaplı, `26` cevapsız) | — | — | **EM %84.50 / F1 %88.12** | **+43.41 EM**, `Has-Answer EM %80.58`, No-Answer **`%100.00`** |
| **Faz 4 — Hibrit Retriever** | BM25 + `intfloat/multilingual-e5-small` (RRF) | `108` gerçek çok-maddeli sorgu (`31` belge) | — | **R@5 %92.59** | MRR **0.6872** | `R@1 = %53.70`, `R@3 = %80.56` |
| **Faz 5 — Çelişki Tespiti** | Sembolik + NER + QA Hibrit | `40` sözleşme (`20` standart + `20` stres) | **%96.00** | **%92.31** | **F1 %94.12** | Belge doğruluğu `%92.50` (Standart: `%100`, Stres: `%88.0`) |

<p align="center">
  <img src="reports/faz7_evaluation/model_performance_overview.png" alt="Model Performans Özeti" width="88%" />
</p>

### 2. Ablation (Karşılaştırma) Testi: Sadece Kural vs. Sadece DL vs. Hibrit (`n = 40`)

| Mimari Yaklaşım | Çelişki F1 (Hata) | Riskli İfade F1 (Hata) | Eksik Madde F1 (Hata) | **Genel Makro F1** | **Stres Seti (`n=20`) F1** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sadece Derin Öğrenme (NER + QA)** | %61.54 (`%12.50`) | %73.17 (`%5.21`) | %75.69 (`%20.53`) | %70.13 | %69.22 |
| **Sadece Kural Tabanlı (Sembolik)** | %93.88 (`%1.50`) | %91.30 (`%1.90`) | %98.22 (`%1.47`) | %94.47 | %87.76 |
| **Hibrit Sistem (Kural + Semantik + DL)** | **%94.12 (`%1.50`)** | **%96.00 (`%0.95`)** | **%98.92 (`%0.88`)** | **%96.35** | **%92.72 (+4.96)** |

<p align="center">
  <img src="reports/faz7_evaluation/ablation_comparison.png" alt="Ablation Karşılaştırması" width="82%" />
</p>

### 3. Süre Azaltma Deneyi (Proje Hedefi: ≥ %70)

8 örnek ve gerçek baro sözleşmesi üzerinde ölçülen gerçek CPU çalışma süresi ortalaması (toplu dinamik-padding + CPU INT8 kuantizasyon ile) **`2.02 sn`**'ye (`demo_sunum_sozlesmesi.txt: 0.93 sn`) inmiş; analitik manuel inceleme modeli (`92.26 dk`) ile sistem destekli avukat doğrulama modeli (`15.01 dk`) karşılaştırıldığında **`%83.73` genel süre azalması** (uzun gerçek baro sözleşmelerinde **`%93.3 – %96.6`**) elde edilmiştir.

<p align="center">
  <img src="reports/faz7_evaluation/time_reduction_chart.png" alt="Süre Azaltma Deneyi" width="88%" />
</p>

> Ayrıntılı tablolar, metodoloji notu ve 5 dakikalık canlı jüri demo rehberi için: [docs/FAZ7_PROJE_RAPORU_VE_SUNUM.md](docs/FAZ7_PROJE_RAPORU_VE_SUNUM.md)

---

## 🛠️ Teknoloji Yığını

| Katman | Kullanılan Teknolojiler |
| :--- | :--- |
| **Derin Öğrenme & NLP** | PyTorch, Hugging Face `transformers`, `datasets`, `accelerate`, `seqeval`, `evaluate` (BERTurk) |
| **Belge İşleme & Raporlama** | PyMuPDF (`pymupdf`), `python-docx`, PyYAML |
| **Backend & Web Arayüzü** | FastAPI, Uvicorn, Pydantic v2, Vanilla HTML/CSS/JS (XSS-güvenli, sıfır build bağımlılığı) |
| **Test & Değerlendirme** | `pytest` (**86/86** birim & entegrasyon testi), `httpx`, `matplotlib` |

---

## 🚀 Hızlı Kurulum ve Çalıştırma

### 1. Kurulum (Python 3.11)

```powershell
git clone https://github.com/metehancihangir/hukuk_otomasyonu.git
cd hukuk_otomasyonu

# Sanal ortam oluşturun (uv veya python -m venv)
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1

# PyTorch (CPU) ve proje bağımlılıklarını kurun
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

> **Eğitilmiş Model Ağırlıkları:** Colab T4 GPU eğitimleri sonucu oluşan `ner_turkish_legal/` ve `qa_legal/` klasörleri büyük boyutları (~420 MB) nedeniyle `.gitignore` kapsamındadır. Yerel `checkpoints/ner_turkish_legal/` ve `checkpoints/qa_legal/` altına yerleştirildiğinde sistem otomatik olarak Transformer modellerini yükler; yoksa kural tabanlı yedek katmanla sorunsuz çalışmaya devam eder.

### 2. Web Arayüzü & FastAPI Sunucusunu Başlatma

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m src.api --reload

# Linux / macOS
.venv/bin/python -m src.api --reload
```

Sunucu açıldığında:
- **Web Arayüzü:** http://127.0.0.1:8000 *(Tek tıkla canlı demo için `Demo Sunum Sozlesmesi` düğmesini kullanabilirsiniz.)*
- **Swagger / OpenAPI:** http://127.0.0.1:8000/docs

### 3. CLI & Test Komutları

```powershell
# Hibrit motor CLI analizi
.\.venv\Scripts\python.exe -m src.hybrid_engine --input data\raw\demo_sunum_sozlesmesi.txt

# Faz 7 değerlendirme, ablation ve grafik üretimi
.\.venv\Scripts\python.exe scripts/run_faz7_evaluation.py

# Tüm test paketini çalıştırma (81 test)
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 🔌 REST API Uç Noktaları

| Metot | Uç Nokta | Açıklama |
| :---: | :--- | :--- |
| `GET` | `/` | Risk renklendirmeli iki panelli web arayüzü |
| `GET` | `/health` | NER, QA (`transformer`/`heuristic`) ve Hibrit Motor sağlık durumu |
| `POST` | `/analyze` | `.pdf`, `.docx`, `.txt` yükle → tam `AnalysisReport` JSON çıktısı (maks. 15 MB) |
| `POST` | `/ask` | `session_id` + serbest soru → kaynak madde, karakter aralığı ve güven skoru |
| `GET` | `/sessions/{session_id}` | Önceki analiz oturumunun JSON raporunu getir |
| `GET` | `/export/{session_id}?format=html\|pdf` | Türkçe karakter destekli indirilebilir HTML veya çok sayfalı PDF raporu |
| `GET` / `POST` | `/samples`, `/samples/{name}/analyze` | Hazır demo sözleşmelerini listeleme ve tek tıkla analiz |

---

## 📁 Proje Klasör Yapısı

```text
hukuk_otomasyonu/
├── data/
│   ├── raw/                  # Örnek, demo ve KVKK anonimleştirilmiş gerçek sözleşmeler
│   ├── annotated/            # NER (BIO), QA (SQuAD v2.0) ve Faz 7 benchmark veri setleri
│   └── rules/                # Zorunlu madde ve hukuki risk kalıbı YAML kuralları
├── src/
│   ├── data_prep/            # KVKK anonimleştirici, veri hazırlama ve veri artırımı
│   ├── parser/               # PDF/DOCX/TXT okuyucu ve madde segmentasyonu
│   ├── models/
│   │   ├── ner/              # Türkçe hukuk NER eğitimi, hata analizi ve çıkarımı
│   │   └── qa/               # Türkçe hukuk QA eğitimi, BM25 retriever ve çıkarımı
│   ├── hybrid_engine/        # Eksik madde, hibrit risk skorlama, çelişki tespiti & şema
│   └── api/                  # FastAPI backend, oturum yönetimi ve HTML/PDF dışa aktarma
├── frontend/                 # Risk renklendirmeli web arayüzü (HTML/CSS/JS)
├── notebooks/                # Google Colab T4 GPU eğitim defterleri (Faz 3 & Faz 4)
├── reports/                  # Kalıcı metrik JSON dosyaları ve değerlendirme grafikleri
├── scripts/                  # Dry-run ve Faz 7 değerlendirme/ablation betikleri
├── tests/                    # 81 birim ve uçtan uca entegrasyon testi
└── docs/                     # Mimari, deney sonuçları, etiketleme ve sunum rehberleri
```

---

## 📚 Dokümantasyon Dizini

| Doküman | İçerik |
| :--- | :--- |
| [YOL_HARITASI.md](YOL_HARITASI.md) | Faz 0 – Faz 7 yol haritası, ekip görev paylaşımı ve DoD kontrol listesi |
| [docs/FAZ7_PROJE_RAPORU_VE_SUNUM.md](docs/FAZ7_PROJE_RAPORU_VE_SUNUM.md) | Akademik değerlendirme raporu, mimari diyagram, ablation, süre deneyi ve canlı demo rehberi |
| [docs/FAZ4_QA_DENEY_SONUCLARI.md](docs/FAZ4_QA_DENEY_SONUCLARI.md) | Faz 4 QA Zero-Shot vs. Fine-Tuned T4 GPU deney raporu ve istatistiksel anlamlılık |
| [docs/FAZ3_NER_KULLANIM_REHBERI.md](docs/FAZ3_NER_KULLANIM_REHBERI.md) | Faz 3 NER eğitim, değerlendirme ve çıkarım kılavuzu |
| [docs/API_SOZLESMESI_FAZ5_FAZ6.md](docs/API_SOZLESMESI_FAZ5_FAZ6.md) | Faz 5 – Faz 6 ortak JSON veri şeması ve HTTP API sözleşmesi |
| [docs/NER_ETIKETLEME_REHBERI.md](docs/NER_ETIKETLEME_REHBERI.md) | 8 hukuki varlık sınıfı için BIO etiketleme kuralları |
