# 🧠 Faz 3: Türkçe Hukuk NER Kullanım ve Eğitim Rehberi

Bu rehber, Faz 3 kapsamında kodlanan NER pipeline'ını **Google Colab** üzerinde nasıl eğiteceğinizi ve çıktıyı yerel bilgisayarda nasıl çalıştıracağınızı adım adım anlatır.

---

## 1. Kodlanan Modüller
- [dataset.py](../src/models/ner/dataset.py):
  - `split_by_document`: Aynı sözleşmedeki cümlelerin hem eğitim hem test setine düşmesini (**data leakage**) önleyerek `%70 / %15 / %15` böler.
  - `align_labels_with_tokens`: BERT subword tokenization sonrası `-100` maskelemesi ve etiket hizalaması yapar.
  - `label_studio_to_bio`: Label Studio JSON export dosyasını doğrudan eğitim formatına çevirir.
- [train_ner.py](../src/models/ner/train_ner.py): `dbmdz/bert-base-turkish-cased` modelini fine-tune eder (`warmup_ratio=0.1`, `EarlyStoppingCallback`, `--max-steps` CPU dry-run ve `seqeval` metrikleri).
- [evaluate_ner.py](../src/models/ner/evaluate_ner.py): Entity bazlı F1 skorlarını çıkarır, en zayıf varlık tipini ve en sık karıştırılan etiket çiftlerini listeler.
- [plot_metrics.py](../src/models/ner/plot_metrics.py): `error_analysis.json` çıktısından `entity_f1_bar.png` ve `confusion_heatmap.png` grafiklerini üretir.
- [augment_ner.py](../src/data_prep/augment_ner.py): Az örnekli varlık sınıfları için entity-swap yöntemiyle ek BIO kayıtları (`data/annotated/augmented_ner_bio.json`) üretir.
- [dry_run_ner.py](../scripts/dry_run_ner.py): Tam Colab eğitimi öncesinde CPU üzerinde kısa adımlı (`--steps 10`) boru hattı doğrulaması yapar.
- [ner_inference.py](../src/models/ner/ner_inference.py): Eğitilen modeli yükleyip Faz 2'deki `src/parser` çıktısı veya `.json` sözleşme dosyaları üzerinde madde madde varlık çıkarımı yapar (subword-bütçeli örtüşmeli chunking, kelime-bazlı subword hizalama, KVKK `[...]` yer tutucu filtreleme ve `--min-score` güven eşiği içerir).

---

## 2. Sizin Yapmanız Gerekenler (Adım Adım)

1. **Veri Setini Seçin / Büyütün:**
   - Başlangıç eğitimi için `data/annotated/expanded_ner_bio.json` (60 sözleşme, 300 benzersiz Kira/NDA maddesi, train/val/test arası 0 verbatim tekrar) hazır olarak üretilmiştir.
   - Gerçek/baro sözleşmeleriyle doğruluğu daha da artırmak için `data/raw/` içine ek sözleşmeler koyup Label Studio'da etiketleyerek `data/annotated/label_studio_export.json` olarak dışa aktarabilirsiniz.
2. **GitHub'a Push Edin:**
   - Güncel kodları ve etiketli veriyi GitHub'a (`https://github.com/metehancihangir/hukuk_otomasyonu`) gönderin ki Google Colab doğrudan çekebilsin.
3. **Google Colab'da Eğitin:**
   - `notebooks/faz3_ner_colab_egitim.ipynb` dosyasını Google Colab'da açın.
   - `Runtime -> Change runtime type -> T4 GPU` seçip hücreleri sırayla çalıştırın.
   - `DATA_PATH` değişkenini kendi etiketlediğiniz JSON dosyasına yönlendirin.
4. **Hata Analizini İnceleyin:**
   - Eğitim bitince oluşan `checkpoints/ner_turkish_legal/error_analysis.json` dosyasında F1 skoru en düşük varlıkları kontrol edin (ör. `RISKLI_IFADE` düşükse o sınıfa 15–20 örnek daha ekleyip tekrar eğitin).
5. **Eğitilmiş Modeli Yerel Projeye Alın:**
   - Google Drive'a kaydedilen `ner_turkish_legal` klasörünü bilgisayarınızdaki `hukuk_otomasyonu/checkpoints/ner_turkish_legal` içine kopyalayın.
   - Ardından yerelde herhangi bir PDF/DOCX sözleşme üzerinde test edin:
     ```powershell
     .\.venv\Scripts\python.exe -m src.models.ner.ner_inference --input data\raw\kira_ornek_01_temiz.txt
     ```
