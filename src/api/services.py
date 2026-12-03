"""Faz 6 FastAPI servis katmanı: model orkestrasyonu, oturum yönetimi ve adım süre loglaması."""

from __future__ import annotations

import logging
import threading
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import pymupdf
from docx.opc.exceptions import PackageNotFoundError

from src.hybrid_engine.analyzer import DEFAULT_NER_DIR, DEFAULT_QA_DIR, HybridContractAnalyzer
from src.hybrid_engine.schema import AnalysisReport
from src.models.qa.qa_inference import LegalQAService
from src.parser.models import ParsedContract
from src.parser.pipeline import SUPPORTED_EXTENSIONS

logger = logging.getLogger("hukuk_otomasyonu.api")

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_SAMPLES_DIR = ROOT_DIR / "data" / "raw"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB


class PayloadTooLargeError(ValueError):
    """Yüklenen dosya boyutu izin verilen sınırı aştığında fırlatılır."""


@dataclass
class AnalysisSession:
    """Yüklenip analiz edilen bir sözleşmenin bellek içi oturum kaydı."""

    session_id: str
    filename: str
    parsed_contract: ParsedContract
    report: AnalysisReport
    created_at: float = field(default_factory=time.time)


class ContractAnalysisService:
    """Faz 2–5 bileşenlerini FastAPI uç noktaları için tek serviste toplar."""

    def __init__(
        self,
        *,
        analyzer: HybridContractAnalyzer | None = None,
        ner_model_dir: str | Path | None = DEFAULT_NER_DIR,
        qa_model_dir: str | Path | None = DEFAULT_QA_DIR,
        enable_ner: bool = True,
        enable_qa: bool = True,
        max_sessions: int = 50,
        samples_dir: Path = RAW_SAMPLES_DIR,
    ) -> None:
        self._analyzer = analyzer
        self._ner_model_dir = ner_model_dir
        self._qa_model_dir = qa_model_dir
        self._enable_ner = enable_ner
        self._enable_qa = enable_qa
        self._max_sessions = max(1, max_sessions)
        self._samples_dir = Path(samples_dir)
        self._sessions: OrderedDict[str, AnalysisSession] = OrderedDict()
        self._lock = threading.RLock()
        self._fallback_qa: LegalQAService | None = None

    @property
    def analyzer(self) -> HybridContractAnalyzer:
        """Hibrit analiz motorunu ilk kullanımda (lazy) ve thread-safe biçimde yükler."""
        if self._analyzer is None:
            with self._lock:
                if self._analyzer is None:
                    logger.info(
                        "HybridContractAnalyzer başlatılıyor (ner_dir=%s, qa_dir=%s)",
                        self._ner_model_dir,
                        self._qa_model_dir,
                    )
                    self._analyzer = HybridContractAnalyzer(
                        ner_model_dir=self._ner_model_dir,
                        qa_model_dir=self._qa_model_dir,
                        enable_ner=self._enable_ner,
                        enable_qa=self._enable_qa,
                    )
        return self._analyzer

    def health_status(self) -> Dict[str, Any]:
        """`GET /health` yanıt şemasını döndürür."""
        eng = self.analyzer
        return {
            "status": "ok",
            "models": {
                "ner_loaded": bool(eng.ner_loaded),
                "qa_loaded": bool(eng.qa_transformer_loaded),
                "hybrid_engine_ready": True,
            },
            "qa_mode": "transformer" if eng.qa_transformer_loaded else "heuristic",
        }

    def _store_session(self, session: AnalysisSession) -> None:
        with self._lock:
            self._sessions[session.session_id] = session
            self._sessions.move_to_end(session.session_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

    def get_session(self, session_id: str) -> AnalysisSession:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"Oturum bulunamadı: '{session_id}'")
            self._sessions.move_to_end(session_id)
            return session

    def analyze_upload(
        self,
        content: bytes,
        filename: str,
        *,
        contract_type: str | None = None,
        enable_ocr: bool = True,
    ) -> Dict[str, Any]:
        """Yüklenen PDF/DOCX/TXT belgesini analiz eder, oturumu kaydeder ve JSON rapor döndürür."""
        clean_name = Path(filename or "belge.txt").name
        ext = Path(clean_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Desteklenmeyen dosya uzantısı: '{ext}'. Desteklenenler: {supported}"
            )
        if not content:
            raise ValueError("Yüklenen dosya boş.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise PayloadTooLargeError(
                f"Dosya boyutu sınırı ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB) aşıldı."
            )

        normalized_type = (contract_type or "").strip().lower() or None
        if normalized_type == "auto":
            normalized_type = None

        try:
            parsed, report = self.analyzer.analyze_bytes(
                content,
                clean_name,
                contract_type=normalized_type,
                enable_ocr=enable_ocr,
            )
        except (
            pymupdf.FileDataError,
            pymupdf.EmptyFileError,
            PackageNotFoundError,
            zipfile.BadZipFile,
        ) as exc:
            raise ValueError(
                "Yüklenen dosya bozuk veya geçerli bir PDF/DOCX belgesi değil."
            ) from exc
        except RuntimeError as exc:
            if "cannot open" in str(exc).lower() or "failed to open" in str(exc).lower():
                raise ValueError(
                    "Yüklenen dosya bozuk veya geçerli bir PDF/DOCX belgesi değil."
                ) from exc
            raise
        session = AnalysisSession(
            session_id=report.session_id,
            filename=clean_name,
            parsed_contract=parsed,
            report=report,
        )
        self._store_session(session)

        t = report.timings_ms
        logger.info(
            "Analiz tamamlandı | session=%s file=%s type=%s risk=%s(%d) "
            "parse=%dms ner=%dms qa=%dms hybrid=%dms total=%dms",
            report.session_id,
            clean_name,
            report.document.contract_type,
            report.overall_risk_level,
            report.overall_risk_score,
            t.parse,
            t.ner,
            t.qa_audit,
            t.hybrid_engine,
            t.total,
        )
        return report.to_dict()

    def ask_question(self, session_id: str, question: str) -> Dict[str, Any]:
        """Oturumdaki sözleşme hakkında serbest QA sorusu yanıtlar."""
        clean_q = (question or "").strip()
        if not clean_q:
            raise ValueError("Soru metni boş olamaz.")

        session = self.get_session(session_id)
        qa_service = self.analyzer.qa_service
        if qa_service is None:
            if self._fallback_qa is None:
                self._fallback_qa = LegalQAService()
            qa_service = self._fallback_qa

        t0 = time.perf_counter()
        answer = qa_service.answer_question(clean_q, session.parsed_contract)
        latency_ms = int(round((time.perf_counter() - t0) * 1000))

        payload = answer.to_dict()
        payload["latency_ms"] = latency_ms

        logger.info(
            "QA yanıtlandı | session=%s found=%s madde=%s score=%.4f latency=%dms",
            session_id,
            answer.is_found,
            answer.madde_no,
            answer.score,
            latency_ms,
        )
        return payload

    def list_samples(self) -> List[Dict[str, str]]:
        """Arayüzde tek tıkla demo için `data/raw/` içindeki örnek sözleşmeleri listeler."""
        if not self._samples_dir.exists():
            return []
        samples: List[Dict[str, str]] = []
        for path in sorted(self._samples_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                low = path.name.lower()
                if "kira" in low:
                    c_type = "kira"
                elif "nda" in low or "gizlilik" in low:
                    c_type = "nda"
                else:
                    c_type = "unknown"
                samples.append(
                    {
                        "filename": path.name,
                        "contract_type": c_type,
                        "label": path.stem.replace("_", " ").title(),
                    }
                )
        return samples

    def analyze_sample(
        self,
        sample_name: str,
        *,
        contract_type: str | None = None,
    ) -> Dict[str, Any]:
        """`data/raw/` içindeki örnek bir sözleşmeyi güvenli şekilde okuyup analiz eder."""
        safe_name = Path(sample_name).name
        if safe_name != sample_name:
            raise ValueError("Geçersiz örnek dosya adı.")
        sample_path = (self._samples_dir / safe_name).resolve()
        samples_root = self._samples_dir.resolve()
        if samples_root not in sample_path.parents or not sample_path.is_file():
            raise FileNotFoundError(f"Örnek sözleşme bulunamadı: '{safe_name}'")

        return self.analyze_upload(
            sample_path.read_bytes(),
            sample_path.name,
            contract_type=contract_type,
            enable_ocr=False,
        )
