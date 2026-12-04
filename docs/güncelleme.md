# 📋 Faz 3 (NER) & Faz 4 (QA) — Kalan Güncellemeler ve Kapanış Listesi

Bu belge, Faz 3 ve Faz 4 teknik denetimi sonrasında **tamamlanmış** işlerin özetini ve **henüz kapanmamış / yapılması gereken** tüm adımları takip etmek için oluşturulmuştur.

---

## ✅ 1. Tamamlanan İşler (Kod & Veri Tarafı)

### Faz 4 — QA (`fix/faz4-qa` → `main` merge edildi, `e83ff91`)
- [x] `src/models/qa/dataset_utils.py`: Pencere sonu tek-token cevaplarda `[PAD]` indeksine taşma hatası (`start_pos > end_pos`) giderildi; tabakalı belge bölme eklendi; `raw_score` / `null_score` / `null_score_diff` çıktıları eklendi.
- [x] `src/models/qa/standard_audit.py`: `"nda"` alt-dizgi hatası (`arasında`) `\bnda\b` kelime sınırıyla düzeltildi; eşleşme yoksa `"unknown"` dönüyor.
- [x] `src/models/qa/qa_inference.py` & `models.py`: `allow_unanswerable=True`, `null_score_diff` ile maddeler arası logit sıralaması, `doc_char_start`/`doc_char_end` alanları, `HeuristicQAReader` `T.C.` kesilme ve cevapsız soru halüsinasyon düzeltmeleri tamamlandı.
- [x] `src/models/qa/metrics.py` & `retriever.py`: Sayı sonu nokta normalizasyonu (`25.000.`), ölü `_PUNCT_RE` temizliği, `chunk_long_text` entegrasyonu, `evaluate_qa_breakdown` ve `evaluate_retriever_recall` eklendi.
- [x] `src/models/qa/build_legal_qa_dataset.py` & `data/annotated/legal_qa_squad.json`: 48 sözleşme / 408 QA (96 cevaplanamaz + 12 adet >512 token uzun sözleşme) üretildi.
- [x] `src/models/qa/train.py` & `notebooks/faz4_qa_colab_egitim.ipynb`: Eğitim öncesi otomatik zero-shot baseline ölçümü, validation eşik kalibrasyonu (`qa_inference_config.json`), `main` dalı ve `max_length=512, doc_stride=128` ayarları eklendi.

### Faz 3 — NER (`fix/faz3-audit` → `main` merge edildi, `ffd6e27`)
- [x] `src/data_prep/expand_ner_dataset.py` & `data/annotated/expanded_ner_bio.json`: 60 sözleşme / 300 benzersiz maddeye çıkarılarak train–test arası **%63,3 verbatim tekrar %0'a indirildi**.
- [x] `src/data_prep/build_sample_dataset.py` & `augment_ner.py`: `TOKEN_PATTERN` içindeki `%` silinme hatası ve `.split()` tutarsızlığı giderildi; `sample_ner_bio.json`, `expanded_ner_bio.json` ve `augmented_ner_bio.json` (600 kayıt) yeniden üretildi.
- [x] `src/models/ner/ner_inference.py`: Subword-bütçeli örtüşmeli chunking (`max_subwords_per_chunk=440`, `overlap_words=20`), çakışma tekilleştirme ve CLI `.json` sözleşme girdisi desteği eklendi.
- [x] `src/models/ner/train_ner.py`: `warmup_ratio=0.1`, `save_total_limit=2` ve `EarlyStoppingCallback(patience=3)` eklendi.
- [x] `docs/FAZ3_NER_KULLANIM_REHBERI.md` & `README.md` güncellendi; `47/47` test geçiyor.

---

## ⏳ 2. Halledilmesi Gerekenler (Öncelik Sırasıyla)

### A. Git / Branch İşlemleri (Hemen)
- [x] **PR Merge (`fix/faz3-audit` → `main`):** GitHub'da PR #9 (`ffd6e27`) ile merge edildi.
- [x] **Yerel `main` senkronizasyonu & `docs/güncelleme.md` push:** Yerel `main` güncel ve `docs/güncelleme.md` pushlandı.

### B. Faz 4 — QA Colab T4 Eğitimi ve Raporlama (Yüksek Öncelik / DoD)
- [x] **Colab T4 GPU eğitimini tamamla:** `notebooks/faz4_qa_colab_egitim.ipynb` defteri `main` dalından çalıştırıldı (`Tesla T4`, `141.67 sn`, `n=103` %100 gerçek test: Zero-Shot `EM %33.01 / F1 %53.47` → Fine-Tuned **`EM %74.76 / F1 %83.26`**, `No-Answer %100.00`, `p = 1.85e-9`) ve Google Drive'a yedeklendi.
- [x] **Eğitilmiş QA modelini yerelde doğrula:** Drive'daki güncel `qa_legal` klasörü `checkpoints/qa_legal/` altına çıkarıldı (`420.5 MB`, ara `optimizer.pt` dosyaları ayıklandı) ve FastAPI `/health` (`qa_loaded: true`, `qa_mode: "transformer"`), `/analyze` (`kira_ornek_01_temiz.txt`: `10/12` doğru yanıt, `kira_q09`/`kira_q11` sıfır halüsinasyon) ve `/ask` (`15 gün`, `Madde 6`, `118–124`, `score: 1.0`) üzerinden canlı doğrulandı.
- [x] **Kalıcı metrik kanıtını repoya ekle:** Colab'da oluşan `eval_metrics.json` dosyası `reports/faz4_qa_eval_metrics.json` olarak repoya kaydedildi.
- [x] **`docs/FAZ4_QA_DENEY_SONUCLARI.md` dosyasını güncelle:** Yeni Colab T4 GPU sonuçları (`overall`, `has_answer`, `no_answer`, zero-shot baseline vs. fine-tuned, %95 Wilson GA, anlamlılık testi ve kalibre edilen eşik `8.9259`) işlendi.

### C. Faz 3 — NER Yeniden Eğitim ve Raporlama (Yüksek Öncelik / DoD)
- [x] **Yeni %0-tekrarlı gerçek-testli veriyle Colab T4 NER eğitimi al:** `notebooks/faz3_ner_colab_egitim.ipynb` defteri `main` dalından çalıştırıldı (`Tesla T4`, `161.3 sn`, Epoch 6 en iyi val `F1 %75.00`, Epoch 9 Early Stopping; `89` %100 gerçek test kaydında **Precision %68.07, Recall %75.00, F1 %71.37**) ve Google Drive'a yedeklendi.
- [x] **Eğitilmiş NER modelini yerelde doğrula:** Drive'daki güncel `ner_turkish_legal` klasörü `checkpoints/ner_turkish_legal/` altına çıkarıldı (`420.6 MB`, ara `optimizer.pt` dosyaları ayıklandı) ve FastAPI `/health` (`ner_loaded: true`) + `/analyze` (`kira_ornek_01_temiz.txt`, `9` NER varlığı, `309 ms`) üzerinden canlı doğrulandı.
- [x] **Kalıcı metrik ve hata analizi kanıtını repoya ekle:** Yeni Colab koşusundan gelen `training_summary.json`, `error_analysis.json`, `entity_f1_bar.png` ve `confusion_heatmap.png` dosyaları `reports/faz3_ner/` altına kaydedildi.

### D. Ortam Tekrarlanabilirliği (Küçük / Hızlı)
- [x] **`requirements.lock` oluştur:** `97` sabitlenmiş paketle `requirements.lock` oluşturuldu.

### E. Veri Kalitesi & Akademik Güçlendirme (Gerçek Sözleşmelerle Hazırlandı)
- [x] **Gerçek/baro sözleşmelerinin KVKK anonimleştirilmesi ve veri setlerine dahil edilmesi (`src/data_prep/build_real_datasets.py`):**
  - `docs/kira/` ve `docs/gizlilik/` içindeki kapsam dışı (`AVUKATLIK-UCRET`, `tahliye-taahhutnamesi`, çift dilli `baylosuites`) ve birebir kopya dosyalar ayıklandı; **56 tekil gerçek sözleşme** (29 Kira + 27 NDA) KVKK anonimleştirilerek `data/raw/real_kira/` ve `data/raw/real_nda/` altına kaydedildi (`0` maskelenmemiş PII) ve `data/annotated/label_studio_tasks.json` güncellendi.
  - **Faz 3 NER (`data/annotated/real_combined_ner_bio.json`):** `412` train (300 sentetik + 112 gerçek), `32` validation (%100 gerçek, 9 belge), `89` test (%100 gerçek, 19 belge, %0 verbatim tekrar).
  - **Faz 4 QA (`data/annotated/real_legal_qa_squad.json`):** `547` train (408 sentetik + 139 gerçek), `66` validation (%100 gerçek), **`103` test (%100 gerçek, 19 belge, %22,3 cevaplanamaz, 41 uzun >512 token bağlam)**.
  - Her iki Colab notebook (`faz3_ner_colab_egitim.ipynb`, `faz4_qa_colab_egitim.ipynb`) yeni gerçek-testli veri setlerine yönlendirildi.
- [x] **QA test setini 100+ soruya genişletme (Faz 4):** `real_legal_qa_squad.json` içinde **103 gerçek test sorusu** hazırlandı.
- [x] **Retriever Recall benchmark raporu:** `27` gerçek çok-maddeli sözleşme / `99` soru üzerinde ölçüldü ve `reports/retriever_benchmark.json` kaydedildi (`Recall@1=0.5152`, `Recall@3=0.8081`, `Recall@5=0.9091`, `MRR=0.6692`).
- [ ] *(Opsiyonel ileri adım)* Label Studio üzerinde `data/annotated/label_studio_tasks.json` içindeki gerçek sözleşmelerin elle gözden geçirilip ince ayar yapılması.

---

## 🎯 Faz 3 & Faz 4 DoD Kapanış Kriteri
- `checkpoints/ner_turkish_legal` ve `checkpoints/qa_legal` yerelde yeniden yüklenip CLI ile örnek sözleşmelerde doğrulandığında,
- `reports/` altında her iki fazın gerçek Colab T4 GPU metrik JSON'ları ve güncel `docs/FAZ4_QA_DENEY_SONUCLARI.md` yer aldığında,
- `pytest` paketinin tamamı yeşil geçtiğinde,
Faz 3 ve Faz 4 **tam onaylı** olarak kapatılabilir ve **Faz 5 (Hibrit Motor)** aşamasına geçilebilir.
