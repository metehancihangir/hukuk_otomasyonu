# ⚖️ Hukukta YZ: Sözleşme Analizi ve Risk Değerlendirme Otomasyonu

**GitHub Deposu:** https://github.com/metehancihangir/hukuk_otomasyonu  
**Ders / Kapsam:** Proje 1 & Bitirme Projesi 1 (2 Kişilik Ekip)

Türkçe sözleşme ve hukuk metinlerini (PDF / DOCX) otomatik analiz ederek kritik maddeleri etiketleyen (**NER**), sözleşmeye dair soruları yanıtlayan (**QA**), kural tabanlı sistem + derin öğrenme ile **eksik maddeleri ve mantıksal çelişkileri** tespit eden **hibrit** yapay zeka asistanı.

---

## 🚀 Hızlı Kurulum (Faz 0)

Projeyi kendi bilgisayarınızda çalıştırmak için Python 3.11 önerilir.

```powershell
# 1. Repoyu klonlayın
git clone https://github.com/metehancihangir/hukuk_otomasyonu.git
cd hukuk_otomasyonu

# 2. Sanal ortam oluşturun (uv veya python -m venv)
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1

# 3. PyTorch (CPU) ve proje bağımlılıklarını kurun
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

> Model eğitimleri (NER & QA fine-tuning) **Google Colab (T4 GPU)** üzerinden yapılacaktır; detaylar için [docs/GPU_VE_ORTAM_PLANI.md](docs/GPU_VE_ORTAM_PLANI.md) dosyasına bakın. Yerelde CUDA kullanmak isterseniz PyTorch'u `https://download.pytorch.org/whl/cu124` indeksiyle kurabilirsiniz.

---

## 🖥️ Uygulamayı Çalıştırma (Faz 6 — Web Arayüzü & API)

Eğitilmiş model ağırlıkları varsa `checkpoints/ner_turkish_legal/` ve `checkpoints/qa_legal/` altına yerleştirin (yoksa sistem kural tabanlı yedek katmanla yine sorunsuz çalışır).

```bash
# Linux / macOS
.venv/bin/python -m src.api --reload

# Windows (PowerShell)
.\.venv\Scripts\python.exe -m src.api --reload
```

Sunucu açıldıktan sonra tarayıcıda:
- **Web Arayüzü:** http://127.0.0.1:8000
- **Swagger API Dokümantasyonu:** http://127.0.0.1:8000/docs

> Herkese açık 7/24 canlı web linki (Hugging Face Spaces / Docker) yayınlamak için [docs/DEPLOY_REHBERI.md](docs/DEPLOY_REHBERI.md) rehberine bakın.

---

## 📁 Proje Klasör Yapısı

```text
hukuk_otomasyonu/
├── data/
│   ├── raw/                  # Anonimleştirilmiş ham PDF/DOCX sözleşmeler
│   ├── annotated/            # Etiketlenmiş NER & QA veri setleri
│   └── rules/                # Sözleşme türüne göre kural dosyaları (YAML/JSON)
├── src/
│   ├── parser/               # PDF, DOCX okuma ve madde segmentasyonu
│   ├── models/
│   │   ├── ner/              # Türkçe hukuk NER eğitimi ve çıkarımı
│   │   └── qa/               # Türkçe hukuk QA eğitimi ve çıkarımı
│   ├── hybrid_engine/        # Eksik madde, risk skorlama ve çelişki motoru
│   └── api/                  # FastAPI backend servisleri
├── frontend/                 # Risk renklendirmeli web arayüzü
├── notebooks/                # Google Colab T4 GPU eğitim defterleri (Faz 3 NER & Faz 4 QA)
├── scripts/                  # Yardımcı doğrulama ve dry-run betikleri
├── tests/                    # Birim ve entegrasyon testleri
├── docs/                     # Kurulum, GPU planı ve etiketleme rehberleri
├── YOL_HARITASI.md           # Aşama aşama proje yol haritası
└── requirements.txt
```

---

## 🗺️ Yol Haritası

Tüm fazlar, iki kişilik görev dağılımı ve öğrenme hedefleri için [YOL_HARITASI.md](YOL_HARITASI.md) dosyasına bakın.
