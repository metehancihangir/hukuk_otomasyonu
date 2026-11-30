# 🖥️ GPU ve Geliştirme Ortamı Planı

Bu doküman, Faz 0 kapsamında model eğitimi (NER & QA fine-tuning) için GPU ve geliştirme ortamı stratejisini tanımlar.

## 1. Birincil Eğitim Ortamı: Google Colab (T4 GPU)
Ekip olarak model eğitimlerini (Faz 3 NER ve Faz 4 QA fine-tuning) **Google Colab** üzerinde yürüteceğiz:
- **Donanım:** Google Colab ücretsiz **NVIDIA T4 (16 GB VRAM)** GPU.
- **Avantajı:** İki ekip üyesinin de aynı notebook üzerinden paralel çalışabilmesi, Google Drive ile model ağırlıklarının kolay paylaşılması ve yerel disk/kurulum yükü olmaması.
- **Colab Kurulum Adımları:**
  1. Runtime → *Change runtime type* → **T4 GPU** seçin.
  2. GitHub reposunu Colab'a çekin: `!git clone https://github.com/metehancihangir/hukuk_otomasyonu.git`
  3. Gerekli kütüphaneleri kurun: `!pip install transformers datasets accelerate seqeval evaluate`
  4. Eğitilen modeli Google Drive'a kaydedin (`drive.mount('/content/drive')`) ve ardından inference için `checkpoints/` klasörüne alın.

## 2. Yerel Bilgisayar (Geliştirme, Parser, Hibrit Motor & Arayüz)
- Yerel bilgisayarda `.venv` içinde **CPU PyTorch** ve FastAPI / PyMuPDF / python-docx kurulu tutulur.
- Belge işleme (Faz 2), hibrit çelişki motoru (Faz 5), API/UI (Faz 6) ve Colab'dan indirilen eğitilmiş modellerin inference testleri yerelde çalıştırılır.
- *(İsteğe bağlı not: Yerel bilgisayarda RTX 4070 8 GB GPU bulunduğu için ileride istenirse CUDA PyTorch kurularak çevrimdışı eğitim de yapılabilir.)*

## 3. Colab T4 (16 GB VRAM) İçin Önerilen Eğitim Ayarları
- `fp16=True` (Mixed precision ile 2 kat hızlı eğitim)
- `per_device_train_batch_size=16`
- `max_length=512` (QA için `doc_stride=128`)
- `save_strategy="epoch"` ve `load_best_model_at_end=True` (Colab oturumu kapanırsa en iyi epoch Drive'da güvende kalır)
