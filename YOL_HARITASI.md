# ⚖️ Hukukta YZ: Sözleşme Analizi ve Risk Değerlendirme Otomasyonu — Yol Haritası

> **Proje Kapsamı:** Proje 1 & Bitirme Projesi 1 (2 Kişilik Ekip)  
> **Amaç:** Türkçe sözleşme ve hukuk metinlerini (PDF/Word) otomatik analiz ederek **kritik maddeleri etiketleyen (NER)**, **soru-cevap yapabilen (QA)**, **eksik maddeleri ve mantıksal çelişkileri** derin öğrenme + kural tabanlı **hibrit** bir yapıyla tespit eden ve **riskleri önem derecesine göre renklendirerek** sunan dijital bir hukuk asistanı geliştirmek.

---

## 🎯 1. Projenin Temel Bileşenleri (Büyük Resim)

Sistem uçtan uca şu akışla çalışacaktır:

```text
[PDF / DOCX Yükleme]
        │
        ▼
[1. Belge İşleme & Madde Segmentasyonu]  ──► Metin temizleme, madde madde bölme
        │
        ├──► [2. Türkçe Hukuk NER Modeli] ──► Taraf, Tutar, Süre, Yükümlülük, Ceza, Mahkeme etiketleme
        ├──► [3. Türkçe Hukuk QA Modeli]  ──► "Fesih süresi nedir?" gibi sorulara sözleşmeden yanıt
        └──► [4. Hibrit Kural + DL Motoru]──► Eksik madde kontrolü + maddeler arası çelişki + risk skoru
        │
        ▼
[5. Web Arayüzü (Dashboard)] ──► Kırmızı/Turuncu/Yeşil renklendirilmiş maddeler + Risk Raporu + QA Paneli
```

---

## 👥 2. İki Kişilik Ekip İş Bölümü ve Öğrenme Modeli

İkinizin de hem projeyi zamanında bitirmesi hem de jüride sistemin her parçasını savunabilmesi için **paralel ama çapraz öğrenmeli** bir rol dağılımı önerilir:

| Rol | Ana Sorumluluk Alanları | Öğreneceği Ana Yetkinlikler |
| :--- | :--- | :--- |
| **Kişi A (NLP & Yapay Zeka Odağı)** | Veri seti hazırlama/etiketleme, Türkçe BERT tabanlı **NER** ve **QA** modellerinin fine-tuning'i, model metrikleri (F1, EM), Hugging Face pipeline | Tokenization, BIO etiketleme, Transformer mimarisi, PyTorch / Hugging Face, model değerlendirme |
| **Kişi B (Sistem, Hibrit Motor & Arayüz Odağı)** | PDF/DOCX metin çıkarımı, madde parçalama, **kural tabanlı çelişki & eksik madde motoru**, FastAPI backend, risk renklendirmeli web arayüzü | Python belge işleme, Regex/kural motorları, REST API (FastAPI), veritabanı/JSON şeması, Frontend (React veya Streamlit) |

> **Altın Kural (Çapraz Öğrenme):** Her faz sonunda 30 dakikalık **"Kod & Mantık Aktarımı"** yapın. Kişi A, NER modelinin nasıl eğitildiğini Kişi B'ye anlatsın; Kişi B, kural motorunu ve API'yi Kişi A'ya anlatsın. Git'te her PR'ı (Pull Request) diğer kişi incelesin.

---

## 🤖 3. Yapay Zekayı "Öğrenerek" Kullanma Kuralları

Projeyi AI ile geliştirirken sadece kopyala-yapıştır yaparsanız jüri sorularında zorlanırsınız. Bunun yerine şu 3 adımlı yöntemi uygulayın:

1. **Önce Kendi Tasarımını Kur:** AI'a *"Bana tüm projeyi yaz"* demek yerine, *"Sözleşme maddelerini bölmek için 3 farklı yaklaşım öner ve avantaj/dezavantajlarını açıkla"* deyin.
2. **Satır Satır Açıklama İste:** AI'ın yazdığı her kritik fonksiyonda *"Burada neden `offset_mapping` kullandık? Kullanmasaydık ne bozulurdu?"* gibi sorular sorun.
3. **Sıfırdan Küçük Deney Yap:** Büyük veriyi eğitmeden önce 5 cümlelik kendi yazdığınız sahte veri üzerinde kodu çalıştırıp mantığını gözünüzle görün.

---

## 🗺️ AŞAMA AŞAMA YOL HARİTASI

### Faz 0: Kurulum, Kapsam Daraltma ve Literatür (Hafta 1–2)
**Hedef:** Hangi sözleşme türleriyle çalışılacağına karar vermek, geliştirme ortamını kurmak ve temel kavramları oturtmak.

- **Ortak Görevler:**
  - [x] **Sözleşme Türünü Sınırlandırın:** İlk aşamada tüm hukuk metinlerini almak yerine **2–3 net sözleşme türü** seçin (Önerilen: *Gizlilik Sözleşmesi (NDA)*, *İş Sözleşmesi*, *Kira / Hizmet Sözleşmesi*). Bu türlerde standart maddeler ve çelişkiler çok nettir.
  - [x] GitHub/GitLab deposu açın, `main` ve özellik branch'leri (`feat/pdf-parser`, `feat/ner-model`) oluşturun.
  - [x] Python sanal ortamı (`venv` veya `conda`), PyTorch, Hugging Face `transformers`, `datasets`, `fastapi`, `pymupdf`, `python-docx` kurulumlarını yapın.
  - [x] GPU erişimi planlayın (Google Colab, Kaggle veya üniversite GPU sunucusu).
- **Ne Öğreneceksiniz?** Git temel akışı (branch/PR), Türkçe NLP modelleri (`dbmdz/bert-base-turkish-cased` vb.), hukuki sözleşme anatomisi (Taraflar, Konu, Süre, Bedel, Cezai Şart, Fesih, Yetkili Mahkeme).
- **AI Öğrenme Promptu:** *"Türkçe sözleşmelerde en sık bulunan 10 zorunlu maddeyi ve bunlarda avukatların aradığı tipik riskleri tablo halinde anlat."*
- **Çıktı (DoD):** Seçilen sözleşme türlerinin listesi, çalışan Python ortamı ve Git reposu.

---

### Faz 1: Veri Toplama, Anonimleştirme ve Etiketleme Şeması (Hafta 3–4)
**Hedef:** Modellerin eğitileceği ve kuralların test edileceği temiz, anonimleştirilmiş Türkçe sözleşme veri setini oluşturmak.

- **Kişi A:**
  - [x] Açık kaynak Türkçe sözleşme şablonları toplayın (Baro şablonları, kamuya açık örnek sözleşmeler; hedef 30–50 adet). *Başlangıç için `data/raw/` içine 4 örnek sözleşme ve KVKK anonimleştirme aracı (`src/data_prep/anonymizer.py`) eklendi.*
  - [x] **NER Etiket Setini** tanımlayın (`data/annotated/ner_schema.json` ve `docs/NER_ETIKETLEME_REHBERI.md` içinde 8 varlık / 17 BIO etiketi tanımlandı):
    - `TARAF` (Sözleşme tarafları)
    - `TARIH` / `SURE` (Başlangıç, bitiş, fesih ihbar süresi)
    - `TUTAR` (Sözleşme bedeli, depozito, tazminat miktarı veya oranı)
    - `CEZAI_SART` (Gecikme faizi, ceza ifadeleri)
    - `YUKUMLULUK` (Tarafların yapması gereken edimler)
    - `YETKILI_MAHKEME` (İstanbul Mahkemeleri vb.)
    - `RISKLI_IFADE` (Tek taraflı fesih, sınırsız sorumluluk vb.)
  - [x] Etiketleme aracı kurun (**Label Studio** veya **Doccano**) ve ilk 30–50 sözleşmeyi etiketlemeye başlayın. *(`data/annotated/label_studio_config.xml`, `label_studio_tasks.json`, örnek `sample_ner_bio.json` ve `validate_dataset.py` hazır; sıra 30–50 sözleşmeyi etiketlemede.)*
- **Kişi B:**
  - [x] **QA (Soru-Cevap) soru seti** hazırlayın (`data/annotated/qa_questions.yaml` içinde Kira ve NDA için 12'şer standart soru + `sample_qa_squad.json` oluşturuldu).
  - [x] **Eksik Madde Kontrol Listesi (Checklist)** çıkarın (`data/rules/kira_checklist.yaml` ve `data/rules/nda_checklist.yaml` oluşturuldu).
- **Ne Öğreneceksiniz?** BIO etiketleme formatı (`B-TARAF`, `I-TARAF`, `O`), SQuAD formatında QA veri yapısı (`context`, `question`, `answers`), KVKK/veri anonimleştirme.
- **Çıktı (DoD):** En az 30–50 anonimleştirilmiş sözleşme, tanımlı NER etiket rehberi (Annotation Guideline) ve ilk etiketli JSON verisi.

---

### Faz 2: Belge İşleme (PDF & Word Parser) ve Madde Segmentasyonu (Hafta 5–6)
**Hedef:** Yüklenen `.pdf` ve `.docx` dosyalarından düzgün Türkçe metin çıkarmak ve bunu "Madde 1, Madde 2..." şeklinde parçalara bölmek.

- **Kişi B (Ana Sorumlu) + Kişi A (Test/Destek):**
  - [x] `.docx` okuyucu yazın (`src/parser/docx_parser.py` — `python-docx` ile paragrafları ve tabloları belge sırasıyla alma, birleştirilmiş hücre tekrarlarını temizleme).
  - [x] `.pdf` okuyucu yazın (`src/parser/pdf_parser.py` ve `src/parser/text_cleaner.py` — `PyMuPDF` ile metin çıkarma; satır sonu kırılmalarını, tirelemeleri ve tekrar eden üstbilgi/altbilgi gürültüsünü temizleme).
  - [x] *(Opsiyonel İleri Özellik)* Taranmış (resim) PDF gelirse uyarı verme veya `tesseract-ocr` (`tur` dil paketi) ile OCR fallback ekleme (`src/parser/pdf_parser.py` içinde taranmış PDF tespiti, uyarı mekanizması ve `tesseract` mevcutsa `tur` OCR fallback eklendi).
  - [x] **Madde Segmentasyonu:** Regex + kural yapısıyla metni `Madde 1 - Taraflar`, `Madde 2 - Konu` gibi yapısal JSON objelerine bölme (`src/parser/clause_segmenter.py`, `src/parser/pipeline.py` CLI ve `tests/test_parser.py` birim testleri tamamlandı).
- **Ne Öğreneceksiniz?** PDF içindeki gizli karakter/encoding sorunları (`ı, İ, ş, ğ`), Regex ile Türkçe madde başlığı yakalama, temiz metin ön işleme (preprocessing).
- **Çıktı (DoD):** Verilen herhangi bir örnek PDF/DOCX sözleşmesini `[{"madde_no": "1", "baslik": "...", "metin": "..."}]` JSON formatına dönüştüren modül + birim testleri.

---

### Faz 3: Türkçe Hukuk NER Modelinin Eğitilmesi (Hafta 7–9)
**Hedef:** Sözleşme maddelerindeki varlıkları (taraflar, tutarlar, yükümlülükler, süreler) otomatik etiketleyen NER modelini eğitmek.

- **Kişi A (Ana Sorumlu):**
  - [x] Etiketlenen veriyi `train / validation / test` (%70 / %15 / %15) olarak ayırın (`src/models/ner/dataset.py` — `split_by_document` ile belge bazlı *data leakage* önleme).
  - [x] Türkçe önceden eğitilmiş model seçin (`dbmdz/bert-base-turkish-cased` varsayılan olarak `src/models/ner/train_ner.py` içinde yapılandırıldı).
  - [x] Tokenization sırasında kelimelerin alt-parçalara bölünmesiyle (`subword`) etiket hizalamasını (`align_labels_with_tokens`) yazın (`src/models/ner/dataset.py`).
  - [x] Modeli eğitin (`Trainer` API) ve `seqeval` kütüphanesi ile **Precision, Recall, F1-Score** ölçün. *(`src/models/ner/train_ner.py` ve `notebooks/faz3_ner_colab_egitim.ipynb` hazır; `scripts/dry_run_ner.py` ile CPU'da 10 adımlık dry-run doğrulandı; Google Colab'da tam eğitim için notebook hazır.)*
  - [x] Hata analizi yapın: Model hangi etikette zorlanıyor? Gerekirse zor sınıflar için veri artırımı (data augmentation) / ek etiketleme yapın. *(`src/models/ner/evaluate_ner.py` ve `error_analysis.json` çıktısı hazır; `src/data_prep/augment_ner.py` ile entity-swap augmentasyonu ve `src/models/ner/plot_metrics.py` ile F1 bar chart + confusion heatmap görselleştirmesi eklendi.)*
- **Kişi B:**
  - [x] Kişi A'nın eğittiği modeli alıp örnek bir sözleşme JSON'ı üzerinde çalıştıran `ner_inference.py` servis fonksiyonunu yazın (`src/models/ner/ner_inference.py` + Faz 2 parser entegrasyonu tamamlandı).
- **Ne Öğreneceksiniz?** Subword tokenization hizalaması, Overfitting tespiti, Entity-level F1 skoru (`seqeval`), Confusion Matrix yorumlama.
- **Çıktı (DoD):** Test setinde ölçülmüş F1 skoruna sahip kayıtlı NER modeli ve metinden etiket çıkaran Python modülü.

---

### Faz 4: Türkçe Hukuk Soru-Cevap (QA) Modelinin Eğitilmesi (Hafta 10–11)
**Hedef:** Kullanıcının veya sistemin sözleşmeye sorduğu soruların cevabını metin içinden bulan QA modelini eğitmek.

- **Kişi A (Ana Sorumlu):**
  - [x] Türkçe genel QA veri seti (örn. TQuAD / XQuAD-tr gibi açık Türkçe QA verileri) ile **ön-eğitim/transfer learning** yapıp ardından kendi hazırladığınız **hukuk QA verisiyle fine-tune** edin (`savasy/bert-base-turkish-squad` üzerinden 36 sözleşme / 216 soru-cevaplık `data/annotated/legal_qa_squad.json` ile fine-tune edildi: Test **EM %94.44**, **F1 %95.96**; detaylar `docs/FAZ4_QA_DENEY_SONUCLARI.md`).
  - [x] Uzun sözleşmelerde BERT'in 512 token sınırını aşmamak için **Sliding Window (`stride`)** ve **Retriever + Reader** yapısını kurun (`src/models/qa/retriever.py`, `src/models/qa/dataset_utils.py`, `src/models/qa/qa_inference.py`).
  - [x] **Exact Match (EM)** ve **F1** metriklerini hesaplayın (`src/models/qa/metrics.py` ve `tests/test_qa.py`).
- **Kişi B:**
  - [x] Sözleşme yüklendiğinde otomatik sorulacak **"Standart Hukuk Denetim Soruları"** listesini sisteme entegre edin (`src/models/qa/standard_audit.py` — `data/annotated/qa_questions.yaml` ile otomatik tür tespiti ve özet kart üretimi + `python -m src.models.qa` CLI).
- **Ne Öğreneceksiniz?** Extractive QA mantığı (`start_logits`, `end_logits`), 512 token limiti çözümü, Transfer Learning stratejisi.
- **Çıktı (DoD):** Uzun sözleşmelerde bile soruya doğru madde ve karakter aralığıyla yanıt döndüren QA modülü.

---

### Faz 5: Hibrit Motor — Eksik Madde, Risk Skorlama ve Mantıksal Çelişki Tespiti (Hafta 12–14)
**Hedef:** Projenin en ayırt edici mühendislik kısmı olan **"kural tabanlı sistem + derin öğrenme"** hibrit yapısını kurmak.

- **Kişi B (Kural Motoru) + Kişi A (DL/Anlamsal Katman) Birlikte:**
  - [x] **1. Eksik Madde Tespiti:** Sözleşme türüne göre zorunlu madde şablonuyla karşılaştırma (Semantik benzerlik + anahtar kelime + NER + QA kontrolü — `data/rules/required_clauses.yaml`, `src/hybrid_engine/missing_clauses.py`).
  - [x] **2. Riskli İfade Skorlama:** (`data/rules/risk_patterns.yaml`, `src/hybrid_engine/risk_scorer.py`)
    - Kural katmanı: *"herhangi bir gerekçe göstermeksizin tek taraflı fesih"*, *"sınırsız tazminat"*, *"tüm masraflar karşı tarafa aittir"* gibi kalıplar ve sayısal TBK kontrolleri.
    - DL katmanı: NER'den gelen `RISKLI_IFADE` ve `CEZAI_SART` tahminleriyle hibrit doğrulama (`rule` / `ner` / `hybrid`).
    - Çıktı: **Düşük (Yeşil)**, **Orta (Turuncu)**, **Yüksek (Kırmızı)** risk seviyesi (`0–100`) + **neden riskli olduğunun açıklaması**.
  - [x] **3. Mantıksal Çelişki Tespiti (Hibrit Zeka):** (`src/hybrid_engine/contradiction_detector.py`, `src/hybrid_engine/analyzer.py`, `tests/test_hybrid_engine.py`)
    NER ve QA çıktılarından yapısal değerler çıkarıp kurallarla kıyaslama:
    - *Tarih/Süre Çelişkisi:* Madde 3'te sözleşme süresi "1 yıl", Madde 11'de "24 ay geçerlidir" denmesi ve tutarsız başlangıç/bitiş tarihleri.
    - *Para/Tutar Çelişkisi:* Üstte toplam bedel `100.000 TL`, ödeme tablosu toplamı `120.000 TL` çıkması ve aylık × 12 vs. yıllık tutarsızlığı.
    - *Yetki/Hukuk Çelişkisi:* Bir maddede "İstanbul Mahkemeleri", başka maddede "Ankara Tahkim" veya "yabancı hukuk" yazması.
    - *Fesih Çelişkisi:* Bir maddede "30 gün önceden bildirim", diğerinde "derhal fesih" haklarının çakışması.
- **Ne Öğreneceksiniz?** Sembolik YZ (kural motoru) ile istatistiksel YZ'nin (DL) birbirinin açığını nasıl kapattığı (Explainable AI — Açıklanabilir Yapay Zeka).
- **Çıktı (DoD):** JSON formatında tam analiz raporu üreten hibrit motor (`missing_clauses`, `contradictions`, `risky_clauses`, `overall_risk_score` — `src/hybrid_engine/schema.py`, `python -m src.hybrid_engine`).

---

### Faz 6: Backend API & Risk Renklendirmeli Kullanıcı Arayüzü (Hafta 15–17)
**Hedef:** Avukatların / noterlik çalışanlarının kullanabileceği, riskleri renklendiren anlaşılır bir arayüz sunmak.

- **Kişi B (Backend & UI) + Kişi A (Model Entegrasyon & Hızlı İyileştirme):**
  - [x] **Backend (FastAPI):** (`src/api/main.py`, `src/api/services.py`, `src/api/export.py`, `tests/test_api.py`)
    - `POST /analyze`: PDF/DOCX/TXT yükle → parser → NER → QA → hibrit motor → JSON sonuç dön.
    - `POST /ask`: Yüklü sözleşme hakkında serbest soru sor → QA cevabı + `latency_ms` dön.
    - `GET /health`, `GET /sessions/{id}`, `GET /samples`, `GET /export/{id}?format=html|pdf`, CORS ve yapısal adım süre logları tamamlandı.
  - [x] **Frontend (Web Arayüzü — `frontend/`):**
    - Sol panel: Sözleşme metni, **riskli maddeler önem derecesine göre vurgulanmış** (🔴 Yüksek Risk, 🟠 Orta Risk, 🟢 Güvenli/Bilgi), risk filtreleri ve renklendirilmiş **NER etiketleri**.
    - Sağ panel:
      1. Genel Risk Puanı (0–100) SVG göstergesi ve Özet Kartı
      2. Eksik Maddeler Listesi ve Riskli İfadeler
      3. Tespit Edilen Mantıksal Çelişkiler (ilgili iki maddeyi yan yana gösterme ve tıklayıp maddeye gitme!)
      4. Standart Denetim Özeti ve Sözleşmeye Soru Sor (QA Chat kutusu)
    - *(Bonus)* Analiz raporunu PDF ve HTML olarak dışa aktarma (`GET /export/{session_id}?format=html|pdf`) eklendi.
- **Ne Öğreneceksiniz?** FastAPI dosya yükleme & CORS, asenkron/senkron model çıkarımı, kullanıcı deneyimi (UX) tasarımı.
- **Çıktı (DoD):** Uçtan uca çalışan web uygulaması.

---

### Faz 7: Değerlendirme, %70 Süre Azaltma Testi ve Sunum (Hafta 18+)
**Hedef:** Projenin hedefini sayısal verilerle kanıtlamak ve akademik raporu/sunumu hazırlamak.

- **Ortak Görevler:**
  - [x] **Model Performans Tablosu:** NER F1 (%71.37), QA EM/F1 (%74.76 / %83.26, No-Answer %100), BM25 Recall@5 (%90.91) ve 20 sözleşmelik Çelişki Benchmark (%100 Belge Doğruluğu / %100 Kategori F1) raporlandı (`scripts/run_faz7_evaluation.py`, `reports/faz7_evaluation/faz7_evaluation_summary.json`, `reports/faz7_evaluation/model_performance_overview.png`).
  - [x] **Süre Azaltma Deneyi (Proje Hedefi: %70):** 8 örnek/gerçek baro sözleşmesi üzerinde gerçek CPU sistem süreleri (ort. `12.14 sn`) ile manuel vs. sistem destekli inceleme kıyaslandı: `92.26 dk` → `16.35 dk` (**%82.28 azalma**, `reports/faz7_evaluation/time_reduction_chart.png`).
  - [x] **Ablation (Karşılaştırma) Testi:** Gerçek BERTurk NER + QA modelleriyle *Sadece Kural Tabanlı* (Makro F1 `%99.31`, Hata `%0.58`) vs. *Sadece DL* (`%64.17`, Hata `%13.64`) vs. *Hibrit Sistem* (**`%99.54`, Hata `%0.39`**) kıyaslandı (`reports/faz7_evaluation/ablation_comparison.png`).
  - [x] **Proje Raporu, Sistem Mimari Diyagramı ve Canlı Demo Senaryosu:** `docs/FAZ7_PROJE_RAPORU_VE_SUNUM.md` ve tam olarak 2 çelişki, 1 eksik madde, 2 yüksek riskli ifade içeren `data/raw/demo_sunum_sozlesmesi.txt` hazırlandı ve doğrulandı.

---

## 📅 Proje 1 vs. Bitirme Projesi 1 Dönem Planı (Öneri)

Projeniz iki dönemlik (**Proje 1** + **Bitirme Projesi 1**) göründüğü için teslim sınırını şöyle bölebilirsiniz:

| Dönem | Tamamlanacak Fazlar | Ara Teslimde Elinizde Olacak Somut Çıktı |
| :--- | :--- | :--- |
| **1. Dönem (Proje 1)** | **Faz 0 → Faz 3 (+ Basit Prototip)** | Çalışan PDF/DOCX okuyucu, etiketlenmiş Türkçe sözleşme veri seti, eğitilmiş **NER modeli** (F1 metrikleriyle) ve basit bir demo arayüzü. |
| **2. Dönem (Bitirme Projesi 1)** | **Faz 4 → Faz 7** | Türkçe hukuk **QA modeli**, **hibrit mantıksal çelişki & eksik madde motoru**, risk renklendirmeli tam **web arayüzü** ve %70 süre azaltma deney raporu. |

---

## 📁 Önerilen Klasör Yapısı

```text
hukuk_otomasyonu/
├── data/
│   ├── raw/                  # Anonimleştirilmiş ham PDF/DOCX sözleşmeler
│   ├── annotated/            # Label Studio / Doccano çıktıları (NER & QA)
│   └── rules/                # Sözleşme türüne göre zorunlu madde ve risk kuralları (YAML/JSON)
├── src/
│   ├── data_prep/            # KVKK anonimleştirme, örnek veri üretici ve doğrulayıcı
│   ├── parser/               # PDF, DOCX okuma ve madde segmentasyonu
│   ├── models/
│   │   ├── ner/              # NER eğitim, değerlendirme ve inference kodları
│   │   └── qa/               # QA eğitim, değerlendirme ve inference kodları
│   ├── hybrid_engine/        # Eksik madde, risk skorlama ve çelişki kuralları
│   └── api/                  # FastAPI backend endpoints
├── frontend/                 # Web arayüzü (React veya Streamlit)
├── tests/                    # Birim ve entegrasyon testleri (sentetik çelişkili sözleşmeler dahil)
├── docs/                     # Mimari notlar, etiketleme rehberi, deney sonuçları
├── YOL_HARITASI.md           # Bu yol haritası
└── requirements.txt
```

---

## ⚠️ En Sık Yapılan Hatalar (Bunlardan Kaçının!)

1. **Veri setini büyütmeden modele geçmek:** 500 karışık ve kötü etiketli cümle yerine, tutarlı etiketlenmiş 50 temiz sözleşme çok daha iyi sonuç verir.
2. **Gerçek müvekkil/kişi verisi yüklemek:** Her zaman isimleri, TC kimlik ve adresleri sahte verilerle değiştirin.
3. **Çelişki tespitini sadece LLM/DL'ye bırakmak:** "Madde 2'de 100.000 TL, Madde 8'de 120.000 TL" gibi sayısal ve tarihsel çelişkileri kural motoru %100 kesinlikle yakalar; hibrit yaklaşımın gücü buradadır.
4. **Tek kişinin kod yazıp diğerinin sunum yapması:** Jüride bireysel soru sorulur; ikiniz de hem `ner` hem `hybrid_engine` kodunu okuyup açıklayabiliyor olmalısınız.

---

### 🚀 Bugün İlk Adım Olarak Ne Yapalım?
1. Hangi **2–3 sözleşme türüyle** başlayacağınıza karar verin (örn. Kira + NDA + İş).
2. Kişi A ve Kişi B rollerini aranızda seçin.
3. Bir sonraki adımda isterseniz klasör yapısını, `requirements.txt` dosyasını ve **Faz 1 için NER Etiketleme Rehberi**ni birlikte oluşturalım.
