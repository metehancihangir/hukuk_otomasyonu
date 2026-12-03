# 🤝 Faz 5 & Faz 6 Ortak API ve Veri Sözleşmesi

Bu belge, **Faz 5 (Hibrit Motor)** ile **Faz 6 (FastAPI Backend & Frontend Arayüzü)** ekiplerinin birbirini beklemeden, sıfır şema uyumsuzluğu ve sıfır merge conflict ile paralel geliştirme yapması için tek doğruluk kaynağıdır.

- **Python Şema Kaynağı:** `src/hybrid_engine/schema.py` (`AnalysisReport`)
- **Örnek Mock JSON:** `tests/fixtures/mock_analysis_report.json`

---

## 1. Klasör ve Branch Sahipliği

| Taraf | Branch | Sahip Olduğu Klasörler / Dosyalar | Dokunulmayacaklar |
| :--- | :--- | :--- | :--- |
| **Faz 5 (Hibrit Motor)** | `phase-5` | `data/rules/`, `src/hybrid_engine/`, `tests/test_hybrid_engine.py` | `src/api/`, `frontend/` |
| **Faz 6 (Backend & UI)** | `feat/faz6-api-ui` | `src/api/`, `frontend/`, `tests/test_api.py` | `src/hybrid_engine/`, `data/rules/` |
| **Mevcut Faz 2–4** | `main` | `src/parser/`, `src/models/ner/`, `src/models/qa/` | Her iki taraf sadece `import` eder |

---

## 2. Sabit Enum Değerleri

- `contract_type`: `"kira"` | `"nda"` | `"unknown"`
- `risk_level` / `severity`: `"low"` | `"medium"` | `"high"`
  - Eşik kuralı: `0–34` → `"low"` (Yeşil), `35–64` → `"medium"` (Turuncu), `65–100` → `"high"` (Kırmızı)
- `overall_risk_score` / `risk_score`: `0`–`100` tam sayı (`int`)
- `risky_clauses[].source`: `"rule"` | `"ner"` | `"hybrid"`
- `contradictions[].category`: `"duration"` | `"amount"` | `"jurisdiction"` | `"termination"` | `"date"`

---

## 3. HTTP Uç Noktaları (FastAPI — Faz 6)

### `GET /health`
```json
{
  "status": "ok",
  "models": {
    "ner_loaded": true,
    "qa_loaded": true,
    "hybrid_engine_ready": true
  }
}
```

### `POST /analyze`
- **İstek:** `multipart/form-data` ile `file` (`.pdf`, `.docx`, `.txt`) ve opsiyonel `contract_type` (`kira` | `nda` | otomatik tespit için boş)
- **Yanıt (`200 OK`):** `src/hybrid_engine/schema.py` içindeki `AnalysisReport.to_dict()` şeması (örnek: `tests/fixtures/mock_analysis_report.json`)
- **Doğrudan Python Çağrısı (Faz 5 entegre edildiğinde):**
  ```python
  from src.hybrid_engine import HybridContractAnalyzer

  analyzer = HybridContractAnalyzer()
  report = analyzer.analyze_file("path/to/contract.pdf")
  payload = report.to_dict()
  ```

### `POST /ask`
- **İstek (`application/json`):**
  ```json
  {
    "session_id": "a1b2c3d4",
    "question": "Fesih bildirim süresi kaç gündür?"
  }
  ```
- **Yanıt (`200 OK`):** Mevcut `QAAnswer.to_dict()` alanları + `latency_ms`:
  ```json
  {
    "question": "Fesih bildirim süresi kaç gündür?",
    "answer": "15 gün",
    "score": 0.9985,
    "char_start": 94,
    "char_end": 100,
    "doc_char_start": 1042,
    "doc_char_end": 1048,
    "madde_no": "6",
    "madde_baslik": "SÜRE VE FESİH ŞARTLARI",
    "context_snippet": "Kiracı, sözleşme bitiminden en az 15 gün önce yazılı bildirimde bulunarak...",
    "is_found": true,
    "latency_ms": 84
  }
  ```
