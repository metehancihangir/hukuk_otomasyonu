# 📊 Faz 4: Türkçe Hukuk QA Modeli Eğitim ve Değerlendirme Raporu

Bu doküman, Faz 4 kapsamında **Transfer Learning** stratejisiyle eğitilen Türkçe Hukuk Extractive QA modelinin eğitim ayarlarını, veri bölmesini ve **Exact Match (EM) / F1** kıyaslama sonuçlarını kayıt altına alır.

---

## 1. Eğitim Yapılandırması ve Veri Bölmesi

- **Başlangıç (Transfer Learning) Modeli:** `savasy/bert-base-turkish-squad` (Genel Türkçe SQuAD ön-eğitimli BERTurk)
- **Hukuk Veri Seti:** `data/annotated/legal_qa_squad.json` (**36 anonimleştirilmiş sözleşme**, **216 soru-cevap**; 18 Kira + 18 NDA)
- **Belge Bazlı Bölme (*Data Leakage* Önleme, `seed=42`):**
  - **Train:** 25 sözleşme / **150** soru-cevap
  - **Validation:** 5 sözleşme / **30** soru-cevap
  - **Test (Hiç Görülmemiş Sözleşmeler):** 6 sözleşme / **36** soru-cevap
- **Hiperparametreler:**
  - `num_train_epochs`: 4
  - `learning_rate`: `3e-5` (warmup ratio: `0.1`, weight decay: `0.01`)
  - `per_device_train_batch_size`: 8
  - `max_length`: 192, `doc_stride`: 64 (çıkarımda uzun sözleşmeler için `max_length=512`, `doc_stride=128` + BM25 Clause Retriever)
  - `load_best_model_at_end`: `True` (`metric_for_best_model="eval_loss"`)
- **Eğitim Süresi & Kayıp:** 328.2 sn (~5.5 dk, 12 çekirdekli CPU), `train_loss = 0.1552`
- **Kayıt Konumu (Yerel, `.gitignore` kapsamında):** `checkpoints/qa_legal/` (metrik çıktısı: `checkpoints/qa_legal/eval_metrics.json`)

---

## 2. Transfer Learning Öncesi vs. Sonrası (Test Seti: 36 Soru / 6 Görülmemiş Sözleşme)

| Model | Exact Match (EM) | Token F1 | Not |
| :--- | :---: | :---: | :--- |
| **Zero-Shot Baseline** (`savasy/bert-base-turkish-squad`) | %83.33 | %95.37 | Yalnızca genel Türkçe SQuAD ön-eğitimi |
| **Hukuk Fine-Tuned** (`checkpoints/qa_legal`) | **%94.44** (+11.11) | **%95.96** (+0.59) | Hukuk sözleşmesi fine-tuning sonrası |

- **Doğrulama (Validation) Seti (30 Soru / 5 Sözleşme):** `EM = %100.00`, `F1 = %100.00`

---

## 3. Gerçek Sözleşme Üzerinde Çıkarım Örnekleri (`data/raw/kira_ornek_01_temiz.txt`)

`python -m src.models.qa --input data/raw/kira_ornek_01_temiz.txt --audit --model-path checkpoints/qa_legal` çıktısından örnekler:

| Soru | Bulunan Yanıt | Madde | Güven Skoru |
| :--- | :--- | :---: | :---: |
| Aylık kira bedeli ne kadardır? | `25.000 TL` | Madde 3 | `0.9989` |
| Kira bedeli hangi tarihe kadar ödenmelidir? | `her ayın en geç 5. günü` | Madde 3 | `0.9921` |
| Sözleşme başlangıç tarihi nedir? | `01.01.2026` | Madde 6 | `1.0000` |
| Kira sözleşmesinin süresi ne kadardır? | `1 yıl` | Madde 6 | `1.0000` |
| Depozito (güvence bedeli) tutarı nedir? | `50.000 TL` | Madde 5 | `0.9999` |
| Fesih bildirim süresi kaç gündür? | `15 gün` | Madde 6 | `1.0000` |
| Kiralanan taşınmazın kullanım amacı nedir? | `konut` | Madde 2 | `0.9999` |
| Uyuşmazlıklarda yetkili mahkeme neresidir? | `İstanbul Anadolu Mahkemeleri ve İcra Daireleri` | Madde 8 | `0.9989` |

---

## 4. Yeniden Çalıştırma Komutları

```bash
# Modeli yeniden eğitme
.venv/bin/python -m src.models.qa.train \
  --model-name savasy/bert-base-turkish-squad \
  --train-file data/annotated/legal_qa_squad.json \
  --output-dir checkpoints/qa_legal \
  --epochs 4 --batch-size 8 --lr 3e-5 --max-length 192 --doc-stride 64

# Eğitilmiş modelle tek soru sorma
.venv/bin/python -m src.models.qa \
  --input data/raw/kira_ornek_01_temiz.txt \
  --question "Fesih bildirim süresi kaç gündür?" \
  --model-path checkpoints/qa_legal

# Eğitilmiş modelle 12 standart denetim sorusu özet kartı
.venv/bin/python -m src.models.qa \
  --input data/raw/kira_ornek_01_temiz.txt \
  --audit \
  --model-path checkpoints/qa_legal
```
