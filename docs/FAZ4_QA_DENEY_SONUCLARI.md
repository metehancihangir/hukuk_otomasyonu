# 📊 Faz 4: Türkçe Hukuk QA Modeli Eğitim ve Değerlendirme Raporu

Bu doküman, Faz 4 kapsamında **Transfer Learning** stratejisiyle Google Colab **Tesla T4 GPU** üzerinde eğitilen Türkçe Hukuk Extractive QA (SQuAD v2.0 — cevaplanabilir + cevaplanamaz + uzun sözleşmeler) modelinin eğitim ayarlarını, veri bölmesini, **Zero-Shot Baseline vs. Fine-Tuned** kıyaslamasını ve **BM25 Retriever** başarımını kayıt altına alır.

- **Kalıcı Metrik Kaynağı:** `reports/faz4_qa_eval_metrics.json`
- **Retriever Benchmark Kaynağı:** `reports/retriever_benchmark.json`

---

## 1. Eğitim Yapılandırması ve Veri Bölmesi

- **Başlangıç (Transfer Learning) Modeli:** `savasy/bert-base-turkish-squad` (Genel Türkçe SQuAD ön-eğitimli BERTurk)
- **Hukuk Veri Seti:** `data/annotated/real_legal_qa_squad.json` (**104 anonimleştirilmiş sözleşme**, **716 soru-cevap**; sentetik + 56 tekil gerçek/baro Kira & NDA sözleşmesi)
- **Belge Bazlı Sızıntısız Bölme (*Data Leakage* Önleme, `seed=42`):**
  - **Train:** `76` sözleşme / **`547`** soru-cevap (`128` cevaplanamaz; 48 sentetik + 28 gerçek sözleşme)
  - **Validation (%100 Gerçek Sözleşmeler):** `9` sözleşme / **`66`** soru-cevap (`53` cevaplanabilir, `13` cevaplanamaz)
  - **Test (%100 Hiç Görülmemiş Gerçek Sözleşmeler):** `19` sözleşme / **`103`** soru-cevap (`80` cevaplanabilir, `23` cevaplanamaz — %22,3)
- **Hiperparametreler:**
  - `num_train_epochs`: `5.0`
  - `learning_rate`: `3e-5` (`warmup_ratio=0.1`, `weight_decay=0.01`)
  - `per_device_train_batch_size`: `16` (`per_device_eval_batch_size=16`)
  - `max_length`: `512`, `doc_stride`: `128` (Sliding Window + `BM25ClauseRetriever`)
  - `fp16`: T4 GPU'da otomatik aktif
  - `load_best_model_at_end`: `True` (`metric_for_best_model="eval_loss"`)
- **Validation-Only Null Eşik Kalibrasyonu (`allow_unanswerable=True`):**
  - Zero-Shot Baseline eşiği: `11.5890`
  - Fine-Tuned kalibre eşik (`qa_inference_config.json`): **`8.9259`**
- **Eğitim Süresi & Kayıp:** **`141.67 sn`** (~2.4 dk, Tesla T4 GPU), `train_loss = 0.2668`
- **Kayıt Konumu (`.gitignore` kapsamında, Drive yedeği mevcut):** `checkpoints/qa_legal/`

---

## 2. Zero-Shot Baseline vs. Hukuk Fine-Tuned (Test Seti: 103 Soru / 19 Gerçek Sözleşme)

| Alt Küme | Model | Exact Match (EM) | Token F1 | %95 Wilson GA (EM) |
| :--- | :--- | :---: | :---: | :---: |
| **Genel (`n = 103`)** | Zero-Shot Baseline (`savasy/bert-base-turkish-squad`) | %33.01 | %53.47 | [%24.68, %42.56] |
| **Genel (`n = 103`)** | **Hukuk Fine-Tuned (`checkpoints/qa_legal`)** | **%74.76 (+41.75)** | **%83.26 (+29.79)** | **[%65.58, %82.15]** |
| **Cevaplanabilir (`n = 80`)** | Zero-Shot Baseline | %21.25 | %47.59 | [%13.71, %31.42] |
| **Cevaplanabilir (`n = 80`)** | **Hukuk Fine-Tuned** | **%67.50 (+46.25)** | **%78.45 (+30.86)** | **[%56.64, %76.76]** |
| **Cevapsız / Halüsinasyon Testi (`n = 23`)** | Zero-Shot Baseline | %73.91 | %73.91 | — |
| **Cevapsız / Halüsinasyon Testi (`n = 23`)** | **Hukuk Fine-Tuned** | **%100.00 (+26.09)** | **%100.00 (+26.09)** | **[%85.69, %100.00]** |

- **İstatistiksel Anlamlılık:** Genel EM artışı (`34/103` → `77/103`) iki oranlı z-testinde bile **`z = 6.01, p = 1.85 × 10⁻⁹`** ile yüksek düzeyde anlamlıdır (`Has-Answer` alt kümesinde `17/80` → `54/80`, `z = 5.89, p = 3.92 × 10⁻⁹`).
- **Halüsinasyon Önleme (`No-Answer`):** Gerçek sözleşmelerde ilgili hükmün bulunmadığı `23` sorunun tamamında (**`23/23` = %100.00**) model doğru biçimde *"yanıt yok"* kararı vererek sıfır halüsinasyon üretmiştir.
- **Doğrulama (Validation) Seti (`n = 66`, 9 gerçek sözleşme):**
  - Zero-Shot Baseline: Genel `EM = %40.91`, `F1 = %59.43` (`Has-Answer: %30.19 / %53.26`, `No-Answer: %84.62`)
  - Fine-Tuned: Genel **`EM = %83.33`**, **`F1 = %90.52`** (`Has-Answer: %79.25 / %88.19`, `No-Answer: %100.00`)

---

## 3. BM25 Madde Erişim (Retriever) Performansı

Uzun sözleşmelerde doğru maddeyi bulma başarımı `27` gerçek çok-maddeli sözleşme ve `99` sorgu üzerinde ölçülmüştür (`reports/retriever_benchmark.json`):

| Metrik | Skor |
| :--- | :---: |
| **Recall@1** | %51.52 (`51/99`) |
| **Recall@3** | %80.81 (`80/99`) |
| **Recall@5** | **%90.91 (`90/99`)** |
| **MRR** | **0.6692** |

---

## 4. Yeniden Çalıştırma Komutları

```bash
# Modeli gerçek + sentetik SQuAD v2.0 verisiyle yeniden eğitme (Zero-Shot Baseline + Kalibrasyon dahil)
python -m src.models.qa.train \
  --model-name savasy/bert-base-turkish-squad \
  --train-file data/annotated/real_legal_qa_squad.json \
  --output-dir checkpoints/qa_legal \
  --epochs 5 --batch-size 16 --lr 3e-5 --max-length 512 --doc-stride 128

# Eğitilmiş modelle tek soru sorma
python -m src.models.qa \
  --input data/raw/kira_ornek_01_temiz.txt \
  --question "Fesih bildirim süresi kaç gündür?" \
  --model-path checkpoints/qa_legal

# Eğitilmiş modelle 12 standart denetim sorusu özet kartı
python -m src.models.qa \
  --input data/raw/kira_ornek_01_temiz.txt \
  --audit \
  --model-path checkpoints/qa_legal
```
