"""Faz 6 FastAPI Backend, Dışa Aktarma ve Web Arayüzü entegrasyon testleri."""

from __future__ import annotations

import html
from io import BytesIO
from pathlib import Path

import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.services import ContractAnalysisService
from src.hybrid_engine.analyzer import HybridContractAnalyzer
from src.hybrid_engine.schema import (
    VALID_CONTRACT_TYPES,
    VALID_CONTRADICTION_CATEGORIES,
    VALID_RISK_LEVELS,
    VALID_RISK_SOURCES,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"


@pytest.fixture()
def client() -> TestClient:
    """Hızlı ve deterministik çevrimdışı test istemcisi (gerçek Faz 2 + Faz 4 + Faz 5)."""
    analyzer = HybridContractAnalyzer(
        ner_model_dir=None,
        qa_model_dir=None,
        enable_ner=False,
        enable_qa=True,
    )
    service = ContractAnalysisService(analyzer=analyzer)
    app = create_app(service=service)
    return TestClient(app)


def _text_to_docx_bytes(text: str) -> bytes:
    doc = Document()
    for line in text.splitlines():
        if line.strip():
            doc.add_paragraph(line)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _text_to_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    html_body = "".join(
        f"<p style='margin:0 0 6pt 0; font-size:10.5pt;'>{html.escape(line)}</p>"
        for line in text.splitlines()
        if line.strip()
    )
    page.insert_htmlbox(pymupdf.Rect(45, 45, 550, 795), html_body)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_health_endpoint_matches_contract_schema(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert set(body["models"].keys()) == {"ner_loaded", "qa_loaded", "hybrid_engine_ready"}
    assert body["models"]["hybrid_engine_ready"] is True
    assert body["models"]["ner_loaded"] is False
    assert body["models"]["qa_loaded"] is False
    assert body["qa_mode"] == "heuristic"


def test_frontend_index_and_static_assets_are_served(client: TestClient) -> None:
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "Hukukta YZ" in root_res.text
    assert "/static/app.js" in root_res.text

    css_res = client.get("/static/styles.css")
    assert css_res.status_code == 200
    assert "--high:" in css_res.text

    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200
    assert "/analyze" in js_res.text
    assert "/ask" in js_res.text


def test_analyze_and_ask_end_to_end_on_clean_and_risky_kira(client: TestClient) -> None:
    clean_path = RAW_DIR / "kira_ornek_01_temiz.txt"
    res = client.post(
        "/analyze",
        files={"file": (clean_path.name, clean_path.read_bytes(), "text/plain")},
    )
    assert res.status_code == 200
    data = res.json()

    expected_keys = {
        "session_id",
        "document",
        "overall_risk_score",
        "overall_risk_level",
        "risk_summary",
        "clauses",
        "missing_clauses",
        "risky_clauses",
        "contradictions",
        "audit_summary",
        "timings_ms",
        "warnings",
    }
    assert expected_keys.issubset(data.keys())
    assert data["document"]["filename"] == clean_path.name
    assert data["document"]["contract_type"] == "kira"
    assert data["document"]["clause_count"] == 8
    assert data["overall_risk_level"] in VALID_RISK_LEVELS
    assert 0 <= data["overall_risk_score"] <= 100
    assert set(data["timings_ms"].keys()) == {"parse", "ner", "qa_audit", "hybrid_engine", "total"}

    # Oturum geri okuma
    sess_res = client.get(f"/sessions/{data['session_id']}")
    assert sess_res.status_code == 200
    assert sess_res.json()["session_id"] == data["session_id"]

    # POST /ask serbest QA testi
    ask_res = client.post(
        "/ask",
        json={
            "session_id": data["session_id"],
            "question": "Fesih bildirim süresi kaç gündür?",
        },
    )
    assert ask_res.status_code == 200
    ans = ask_res.json()
    assert ans["is_found"] is True
    assert "15 gün" in ans["answer"]
    assert ans["madde_no"] == "6"
    assert isinstance(ans["latency_ms"], int) and ans["latency_ms"] >= 0

    # Riskli ve çelişkili sözleşme
    risky_path = RAW_DIR / "kira_ornek_02_riskli_celiskili.txt"
    risky_res = client.post(
        "/analyze",
        files={"file": (risky_path.name, risky_path.read_bytes(), "text/plain")},
    )
    assert risky_res.status_code == 200
    risky = risky_res.json()
    assert risky["overall_risk_level"] == "high"
    assert risky["overall_risk_score"] >= 65
    assert len(risky["contradictions"]) >= 1
    assert len(risky["risky_clauses"]) >= 1
    for c in risky["contradictions"]:
        assert c["category"] in VALID_CONTRADICTION_CATEGORIES
        assert c["severity"] in VALID_RISK_LEVELS
    for r in risky["risky_clauses"]:
        assert r["source"] in VALID_RISK_SOURCES
        assert r["risk_level"] in VALID_RISK_LEVELS


def test_analyze_supports_docx_and_pdf_uploads(client: TestClient) -> None:
    nda_text = (RAW_DIR / "nda_ornek_02_riskli_celiskili.txt").read_text(encoding="utf-8")

    docx_bytes = _text_to_docx_bytes(nda_text)
    res_docx = client.post(
        "/analyze",
        files={
            "file": (
                "nda_demo.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert res_docx.status_code == 200
    body_docx = res_docx.json()
    assert body_docx["document"]["contract_type"] == "nda"
    assert body_docx["overall_risk_level"] == "high"
    assert body_docx["document"]["clause_count"] == 5

    pdf_bytes = _text_to_pdf_bytes(nda_text)
    res_pdf = client.post(
        "/analyze",
        files={"file": ("nda_demo.pdf", pdf_bytes, "application/pdf")},
        data={"contract_type": "nda"},
    )
    assert res_pdf.status_code == 200
    body_pdf = res_pdf.json()
    assert body_pdf["document"]["contract_type"] == "nda"
    assert body_pdf["overall_risk_level"] == "high"
    assert body_pdf["document"]["clause_count"] == 5


def test_export_html_and_pdf_reports(client: TestClient) -> None:
    risky_path = RAW_DIR / "kira_ornek_02_riskli_celiskili.txt"
    res = client.post(
        "/analyze",
        files={"file": (risky_path.name, risky_path.read_bytes(), "text/plain")},
    )
    session_id = res.json()["session_id"]

    html_res = client.get(f"/export/{session_id}?format=html")
    assert html_res.status_code == 200
    assert "text/html" in html_res.headers["content-type"]
    assert "Sözleşme Analiz ve Risk Raporu" in html_res.text
    assert "Mantıksal Çelişkiler" in html_res.text

    pdf_res = client.get(f"/export/{session_id}?format=pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF")

    with pymupdf.open(stream=pdf_res.content, filetype="pdf") as pdf_doc:
        assert len(pdf_doc) >= 1
        extracted = "\n".join(page.get_text("text") for page in pdf_doc)
        assert "Sözleşme Analiz ve Risk Raporu" in extracted


def test_samples_endpoints_and_path_traversal_guard(client: TestClient) -> None:
    list_res = client.get("/samples")
    assert list_res.status_code == 200
    samples = list_res.json()["samples"]
    assert any(s["filename"] == "kira_ornek_01_temiz.txt" for s in samples)
    for s in samples:
        assert s["contract_type"] in VALID_CONTRACT_TYPES

    run_res = client.post("/samples/kira_ornek_01_temiz.txt/analyze")
    assert run_res.status_code == 200
    assert run_res.json()["document"]["contract_type"] == "kira"

    bad_res = client.post("/samples/olmayan_dosya.txt/analyze")
    assert bad_res.status_code == 404


def test_error_handling_for_bad_uploads_and_unknown_sessions(client: TestClient) -> None:
    # Desteklenmeyen uzantı
    res_ext = client.post(
        "/analyze",
        files={"file": ("tablo.xlsx", b"binary", "application/octet-stream")},
    )
    assert res_ext.status_code == 400

    # Boş dosya
    res_empty = client.post(
        "/analyze",
        files={"file": ("bos.txt", b"", "text/plain")},
    )
    assert res_empty.status_code == 400

    # Geçersiz session_id
    assert client.post("/ask", json={"session_id": "yok_123", "question": "Süre nedir?"}).status_code == 404
    assert client.get("/sessions/yok_123").status_code == 404
    assert client.get("/export/yok_123?format=html").status_code == 404

    # Boş soru
    assert client.post("/ask", json={"session_id": "yok_123", "question": "   "}).status_code == 400

    # Bozuk PDF ve bozuk DOCX -> 500 değil 400 dönmeli
    corrupt_pdf = client.post(
        "/analyze",
        files={"file": ("bozuk.pdf", b"not a valid pdf", "application/pdf")},
    )
    assert corrupt_pdf.status_code == 400
    assert "bozuk" in corrupt_pdf.json()["detail"].lower()

    corrupt_docx = client.post(
        "/analyze",
        files={
            "file": (
                "bozuk.docx",
                b"not a valid docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert corrupt_docx.status_code == 400

    # 15 MB üzeri dosya -> 413 Payload Too Large
    oversized = client.post(
        "/analyze",
        files={"file": ("dev.txt", b"a" * (15 * 1024 * 1024 + 5), "text/plain")},
    )
    assert oversized.status_code == 413


def test_turkish_filename_export_and_cors_security(client: TestClient) -> None:
    sample_bytes = (RAW_DIR / "kira_ornek_01_temiz.txt").read_bytes()
    res = client.post(
        "/analyze",
        files={"file": ("kira_sözleşmesi_örneği.txt", sample_bytes, "text/plain")},
    )
    assert res.status_code == 200
    sid = res.json()["session_id"]

    for fmt in ("html", "pdf"):
        exp = client.get(f"/export/{sid}?format={fmt}")
        assert exp.status_code == 200
        cd = exp.headers.get("content-disposition", "")
        assert f'filename="kira_sozlesmesi_ornegi_rapor.{fmt}"' in cd
        assert "filename*=UTF-8''" in cd

    # Wildcard CORS ile credentials açık olmamalı
    cors = client.options(
        "/analyze",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert cors.headers.get("access-control-allow-credentials") != "true"

