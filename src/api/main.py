"""Faz 6: FastAPI Backend API ve Web Arayüzü sunucusu.

Ortak sözleşme (`docs/API_SOZLESMESI_FAZ5_FAZ6.md`) uç noktaları:
- `GET  /health`
- `POST /analyze`
- `POST /ask`
- `GET  /sessions/{session_id}`
- `GET  /export/{session_id}?format=html|pdf`
- `GET  /samples` & `POST /samples/{sample_name}/analyze`
- `GET  /` → Risk renklendirmeli web arayüzü (`frontend/index.html`)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.api.export import render_report_html, render_report_pdf
from src.api.services import ContractAnalysisService

ROOT_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT_DIR / "frontend"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


class AskRequest(BaseModel):
    """`POST /ask` JSON istek gövdesi."""

    session_id: str = Field(..., min_length=1, description="POST /analyze tarafından dönen oturum kimliği")
    question: str = Field(..., min_length=1, description="Yüklü sözleşmeye yöneltilen serbest soru")


def create_app(service: ContractAnalysisService | None = None) -> FastAPI:
    """FastAPI uygulamasını (isteğe bağlı enjekte edilen servisle) oluşturur."""
    app = FastAPI(
        title="Hukukta YZ — Sözleşme Analizi ve Risk Değerlendirme API",
        version="1.0.0",
        description=(
            "Türkçe sözleşmeler için belge işleme (Faz 2), hukuk NER (Faz 3), "
            "extractive QA (Faz 4) ve hibrit risk/çelişki analizi (Faz 5) servisi."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    analysis_service = service or ContractAnalysisService()
    app.state.analysis_service = analysis_service

    # Statik arayüz dosyaları (CSS / JS)
    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend() -> Response:
        index_file = FRONTEND_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file), media_type="text/html; charset=utf-8")
        return HTMLResponse(
            "<h1>Hukukta YZ API</h1><p>Swagger dokümantasyonu için <a href='/docs'>/docs</a> sayfasına gidin.</p>"
        )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        """Servis ve model yükleme durumunu döndürür."""
        return analysis_service.health_status()

    @app.post("/analyze")
    def analyze_document_endpoint(
        file: UploadFile = File(..., description="Analiz edilecek .pdf, .docx veya .txt sözleşme"),
        contract_type: str | None = Form(
            default=None,
            description="Opsiyonel sözleşme türü ('kira' | 'nda'; boş bırakılırsa otomatik tespit edilir)",
        ),
    ) -> Dict[str, Any]:
        """Yüklenen sözleşmeyi uçtan uca analiz eder ve `AnalysisReport` JSON şeması döndürür."""
        content = file.file.read()
        filename = file.filename or "yuklenen_sozlesme.txt"
        try:
            return analysis_service.analyze_upload(
                content,
                filename,
                contract_type=contract_type,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Sözleşme analiz edilirken beklenmeyen hata oluştu: {exc}",
            ) from exc

    @app.post("/ask")
    def ask_question_endpoint(payload: AskRequest) -> Dict[str, Any]:
        """Oturumdaki sözleşme hakkında serbest soru-cevap (QA) çalıştırır."""
        try:
            return analysis_service.ask_question(payload.session_id, payload.question)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/sessions/{session_id}")
    def get_session_report(session_id: str) -> Dict[str, Any]:
        """Daha önce analiz edilen bir oturumun raporunu döndürür."""
        try:
            session = analysis_service.get_session(session_id)
            return session.report.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/export/{session_id}")
    def export_report(
        session_id: str,
        format: Literal["html", "pdf"] = Query(default="html", description="Dışa aktarma biçimi (html veya pdf)"),
    ) -> Response:
        """Analiz raporunu HTML veya PDF dosyası olarak dışa aktarır."""
        try:
            session = analysis_service.get_session(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        stem = Path(session.filename).stem or session_id
        if format == "pdf":
            pdf_bytes = render_report_pdf(session.report)
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="{stem}_rapor.pdf"'},
            )

        html_text = render_report_html(session.report)
        return Response(
            content=html_text.encode("utf-8"),
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_rapor.html"'},
        )

    @app.get("/samples")
    def list_sample_contracts() -> Dict[str, Any]:
        """Hızlı demo için `data/raw/` içindeki örnek sözleşmeleri listeler."""
        return {"samples": analysis_service.list_samples()}

    @app.post("/samples/{sample_name}/analyze")
    def analyze_sample_contract(
        sample_name: str,
        contract_type: str | None = Query(default=None),
    ) -> Dict[str, Any]:
        """`data/raw/` içindeki hazır bir örnek sözleşmeyi tek tıkla analiz eder."""
        try:
            return analysis_service.analyze_sample(sample_name, contract_type=contract_type)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
