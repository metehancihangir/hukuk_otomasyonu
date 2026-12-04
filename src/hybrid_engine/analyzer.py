"""Faz 5 — Adım 3b: Ana Hibrit Sözleşme Analiz Orkestratörü + CLI.

Faz 2 (`src.parser`), Faz 3 (`src.models.ner`), Faz 4 (`src.models.qa`) ve Faz 5
(eksik madde, hibrit risk skorlama, mantıksal çelişki tespiti) bileşenlerini
tek bir giriş noktasında (`HybridContractAnalyzer`) birleştirir ve `AnalysisReport`
JSON şemasında tam analiz raporu döndürür.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from src.hybrid_engine.contradiction_detector import detect_contradictions
from src.hybrid_engine.missing_clauses import (
    DEFAULT_REQUIRED_CLAUSES_PATH,
    detect_missing_clauses,
)
from src.hybrid_engine.risk_scorer import (
    DEFAULT_RISK_PATTERNS_PATH,
    score_contract_risks,
)
from src.hybrid_engine.schema import (
    AnalysisReport,
    AnalyzedClause,
    ClauseEntity,
    ContractType,
    Contradiction,
    DocumentInfo,
    MissingClause,
    RiskLevel,
    RiskSummary,
    RiskyClause,
    TimingsMs,
    VALID_CONTRACT_TYPES,
    score_to_risk_level,
)
from src.models.qa.qa_inference import LegalQAService
from src.models.qa.standard_audit import detect_contract_type, run_standard_audit
from src.parser.models import ParsedContract
from src.parser.pipeline import parse_bytes, parse_document

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_NER_DIR = ROOT_DIR / "checkpoints" / "ner_turkish_legal"
DEFAULT_QA_DIR = ROOT_DIR / "checkpoints" / "qa_legal"


def compute_overall_risk_score(
    *,
    risky_clauses: Sequence[RiskyClause],
    contradictions: Sequence[Contradiction],
    missing_clauses: Sequence[MissingClause],
) -> tuple[int, RiskLevel]:
    """Riskli ifadeler, mantıksal çelişkiler ve eksik maddelerden 0–100 genel risk puanı hesaplar."""
    # 1. Riskli maddeler katkısı
    risky_component = 0.0
    max_risky = 0
    if risky_clauses:
        sorted_scores = sorted((r.risk_score for r in risky_clauses), reverse=True)
        max_risky = sorted_scores[0]
        extra = min(18, 5 * (len(sorted_scores) - 1))
        risky_component = max_risky * 0.65 + extra

    # 2. Çelişki katkısı (tek bir yüksek çelişki dahi ciddi risk yaratır)
    contra_weights = {"high": 24, "medium": 14, "low": 6}
    contra_component = min(45, sum(contra_weights.get(c.severity, 12) for c in contradictions))

    # 3. Eksik madde katkısı
    missing_weights = {"high": 12, "medium": 6, "low": 2}
    missing_component = min(35, sum(missing_weights.get(m.severity, 5) for m in missing_clauses))

    raw_total = risky_component + contra_component + missing_component

    # Yüksek riskli tek bir kritik bulgu varsa genel skor yanıltıcı biçimde düşük kalmasın
    if max_risky >= 80:
        raw_total = max(raw_total, max_risky * 0.80)
    if any(c.severity == "high" for c in contradictions):
        raw_total = max(raw_total, 55.0)

    clamped = max(0, min(100, int(round(raw_total))))
    return clamped, score_to_risk_level(clamped)


def _checkpoint_ready(model_dir: Path | None) -> bool:
    return bool(model_dir and model_dir.exists() and (model_dir / "config.json").exists())


class HybridContractAnalyzer:
    """Faz 2–3–4–5 uçtan uca hibrit sözleşme analiz motoru."""

    def __init__(
        self,
        *,
        ner_extractor: Any | None = None,
        qa_service: LegalQAService | None = None,
        ner_model_dir: str | Path | None = DEFAULT_NER_DIR,
        qa_model_dir: str | Path | None = DEFAULT_QA_DIR,
        enable_ner: bool = True,
        enable_qa: bool = True,
        ner_min_score: float = 0.50,
        required_clauses_path: str | Path = DEFAULT_REQUIRED_CLAUSES_PATH,
        risk_patterns_path: str | Path = DEFAULT_RISK_PATTERNS_PATH,
    ) -> None:
        self.enable_ner = enable_ner
        self.enable_qa = enable_qa
        self.ner_min_score = ner_min_score
        self.required_clauses_path = Path(required_clauses_path)
        self.risk_patterns_path = Path(risk_patterns_path)
        self._startup_warnings: List[str] = []

        self.ner_extractor = ner_extractor
        self.ner_loaded = ner_extractor is not None
        if self.enable_ner and self.ner_extractor is None:
            ner_path = Path(ner_model_dir) if ner_model_dir else None
            if _checkpoint_ready(ner_path):
                from src.models.ner.ner_inference import LegalNERPredictor

                self.ner_extractor = LegalNERPredictor(
                    model_dir=ner_path,
                    min_score=self.ner_min_score,
                )
                self.ner_loaded = True
            else:
                self._startup_warnings.append(
                    f"NER checkpoint bulunamadı ({ner_path}); risk analizi kural katmanı ile çalıştırıldı."
                )

        self.qa_service = qa_service
        self.qa_transformer_loaded = False
        if self.enable_qa and self.qa_service is None:
            qa_path = Path(qa_model_dir) if qa_model_dir else None
            if _checkpoint_ready(qa_path):
                self.qa_service = LegalQAService.from_pretrained(qa_path)
                self.qa_transformer_loaded = True
            else:
                self.qa_service = LegalQAService()
                self._startup_warnings.append(
                    f"QA checkpoint bulunamadı ({qa_path}); kural tabanlı HeuristicQAReader ile devam edildi."
                )

    def _run_ner(self, contract: ParsedContract) -> Dict[str, List[ClauseEntity]]:
        entities_by_clause: Dict[str, List[ClauseEntity]] = {}
        if not self.enable_ner or self.ner_extractor is None:
            return entities_by_clause

        for clause in contract.maddeler:
            madde_no = str(clause.madde_no)
            if hasattr(self.ner_extractor, "predict_text"):
                preds = self.ner_extractor.predict_text(clause.metin, min_score=self.ner_min_score)
            else:
                preds = self.ner_extractor.extract_entities(clause.metin, min_score=self.ner_min_score)
            entities_by_clause[madde_no] = [
                ClauseEntity(
                    text=p.text,
                    label=p.label,
                    score=p.score,
                    start=p.start,
                    end=p.end,
                )
                for p in preds
            ]
        return entities_by_clause

    def _run_qa_audit(
        self,
        contract: ParsedContract,
        contract_type: ContractType,
    ) -> Dict[str, Any]:
        if not self.enable_qa or self.qa_service is None:
            return {}
        if contract_type not in ("kira", "nda"):
            return {
                "contract_type": contract_type,
                "total_questions": 0,
                "answered_count": 0,
                "unanswered_count": 0,
                "items": [],
            }
        summary = run_standard_audit(
            contract,
            qa_service=self.qa_service,
            contract_type=contract_type,
        )
        return summary.to_dict()

    def analyze_contract(
        self,
        contract: ParsedContract,
        *,
        filename: str | None = None,
        contract_type: str | None = None,
        session_id: str | None = None,
        precomputed_entities: Mapping[str, Sequence[ClauseEntity | Mapping[str, Any]]] | None = None,
        precomputed_audit: Mapping[str, Any] | None = None,
        parse_ms: int = 0,
    ) -> AnalysisReport:
        """Ayrıştırılmış bir `ParsedContract` üzerinde tam hibrit analiz raporu üretir."""
        t_total_start = time.perf_counter()
        warnings = list(self._startup_warnings) + list(contract.document.warnings)

        # Sözleşme türü tespiti
        raw_type = (contract_type or detect_contract_type(contract)).strip().lower()
        if raw_type not in VALID_CONTRACT_TYPES:
            warnings.append(f"Desteklenmeyen sözleşme türü '{raw_type}', 'unknown' olarak işlendi.")
            resolved_type: ContractType = "unknown"
        else:
            resolved_type = raw_type  # type: ignore[assignment]

        if resolved_type == "unknown":
            warnings.append(
                "Sözleşme türü otomatik olarak 'kira' veya 'nda' şeklinde sınıflandırılamadı; "
                "eksik madde ve standart QA denetimi atlandı."
            )

        # 1. NER
        t_ner_start = time.perf_counter()
        if precomputed_entities is not None:
            entities_by_clause: Dict[str, List[ClauseEntity]] = {}
            for k, vals in precomputed_entities.items():
                entities_by_clause[str(k)] = [
                    v
                    if isinstance(v, ClauseEntity)
                    else ClauseEntity(
                        text=str(v["text"]),
                        label=str(v["label"]).upper(),
                        score=float(v.get("score", 1.0)),
                        start=int(v.get("start", 0)),
                        end=int(v.get("end", 0)),
                    )
                    for v in vals
                ]
        else:
            entities_by_clause = self._run_ner(contract)
        ner_ms = int(round((time.perf_counter() - t_ner_start) * 1000))

        # 2. Standart QA Denetimi
        t_qa_start = time.perf_counter()
        if precomputed_audit is not None:
            audit_summary = dict(precomputed_audit)
        else:
            audit_summary = self._run_qa_audit(contract, resolved_type)
        qa_ms = int(round((time.perf_counter() - t_qa_start) * 1000))

        # 3. Faz 5 Hibrit Motor (Eksik Madde + Hibrit Risk + Mantıksal Çelişki)
        # Yalnızca kalibre edilmiş Transformer QA (veya açıkça verilmiş precomputed_audit) hibrit karara beslenir
        trusted_audit = audit_summary if (precomputed_audit is not None or self.qa_transformer_loaded) else None

        t_hybrid_start = time.perf_counter()
        missing_clauses = detect_missing_clauses(
            contract,
            resolved_type,
            entities_by_clause=entities_by_clause,
            audit_summary=trusted_audit,
            rules_path=self.required_clauses_path,
        )
        clause_scores, risky_clauses = score_contract_risks(
            contract,
            resolved_type,
            entities_by_clause=entities_by_clause,
            rules_path=self.risk_patterns_path,
        )
        contradictions = detect_contradictions(
            contract,
            entities_by_clause=entities_by_clause,
            audit_summary=trusted_audit,
        )

        # Çelişkiye karışan maddelerin kendi risk skorunu da yükselt (UI sol panelde vurgulansın)
        for contra in contradictions:
            contra_floor = 75 if contra.severity == "high" else 50
            for m_no in (contra.clause_a.madde_no, contra.clause_b.madde_no):
                cur_score, _ = clause_scores.get(m_no, (0, "low"))
                new_score = max(cur_score, contra_floor)
                clause_scores[m_no] = (new_score, score_to_risk_level(new_score))

        # Madde bazlı zenginleştirilmiş liste + risk dağılım özeti
        analyzed_clauses: List[AnalyzedClause] = []
        high_c = medium_c = low_c = 0
        for clause in contract.maddeler:
            m_no = str(clause.madde_no)
            c_score, c_level = clause_scores.get(m_no, (0, "low"))
            if c_level == "high":
                high_c += 1
            elif c_level == "medium":
                medium_c += 1
            else:
                low_c += 1

            analyzed_clauses.append(
                AnalyzedClause(
                    madde_no=m_no,
                    baslik=clause.baslik,
                    metin=clause.metin,
                    char_start=clause.char_start,
                    char_end=clause.char_end,
                    risk_level=c_level,
                    risk_score=c_score,
                    entities=entities_by_clause.get(m_no, []),
                )
            )

        overall_score, overall_level = compute_overall_risk_score(
            risky_clauses=risky_clauses,
            contradictions=contradictions,
            missing_clauses=missing_clauses,
        )
        hybrid_ms = int(round((time.perf_counter() - t_hybrid_start) * 1000))
        total_ms = parse_ms + int(round((time.perf_counter() - t_total_start) * 1000))

        resolved_filename = filename or (
            Path(contract.document.source_path).name if contract.document.source_path else "inline_contract.txt"
        )

        return AnalysisReport(
            session_id=session_id or uuid.uuid4().hex[:12],
            document=DocumentInfo(
                filename=resolved_filename,
                contract_type=resolved_type,
                title=contract.title or resolved_filename,
                page_count=contract.document.page_count,
                clause_count=len(contract.maddeler),
            ),
            overall_risk_score=overall_score,
            overall_risk_level=overall_level,
            risk_summary=RiskSummary(
                high_count=high_c,
                medium_count=medium_c,
                low_count=low_c,
            ),
            clauses=analyzed_clauses,
            missing_clauses=missing_clauses,
            risky_clauses=risky_clauses,
            contradictions=contradictions,
            audit_summary=audit_summary,
            timings_ms=TimingsMs(
                parse=parse_ms,
                ner=ner_ms,
                qa_audit=qa_ms,
                hybrid_engine=hybrid_ms,
                total=total_ms,
            ),
            warnings=warnings,
        )

    def analyze_file(
        self,
        file_path: str | Path,
        *,
        contract_type: str | None = None,
        session_id: str | None = None,
        enable_ocr: bool = True,
    ) -> AnalysisReport:
        """Diskteki `.pdf`, `.docx` veya `.txt` sözleşmesini okuyup uçtan uca analiz eder."""
        path = Path(file_path)
        t0 = time.perf_counter()
        parsed = parse_document(path, enable_ocr=enable_ocr)
        parse_ms = int(round((time.perf_counter() - t0) * 1000))
        return self.analyze_contract(
            parsed,
            filename=path.name,
            contract_type=contract_type,
            session_id=session_id,
            parse_ms=parse_ms,
        )

    def analyze_bytes(
        self,
        content: bytes,
        filename: str,
        *,
        contract_type: str | None = None,
        session_id: str | None = None,
        enable_ocr: bool = True,
    ) -> tuple[ParsedContract, AnalysisReport]:
        """Bellekteki dosya baytlarını (FastAPI UploadFile için) ayrıştırır ve analiz eder."""
        t0 = time.perf_counter()
        parsed = parse_bytes(content, filename, enable_ocr=enable_ocr)
        parse_ms = int(round((time.perf_counter() - t0) * 1000))
        report = self.analyze_contract(
            parsed,
            filename=filename,
            contract_type=contract_type,
            session_id=session_id,
            parse_ms=parse_ms,
        )
        return parsed, report

    def analyze_text(
        self,
        text: str,
        *,
        filename: str = "inline_contract.txt",
        contract_type: str | None = None,
        session_id: str | None = None,
    ) -> AnalysisReport:
        """Düz metin halindeki sözleşmeyi doğrudan analiz eder."""
        _, report = self.analyze_bytes(
            text.encode("utf-8"),
            filename=filename,
            contract_type=contract_type,
            session_id=session_id,
            enable_ocr=False,
        )
        return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Faz 5 Hibrit Sözleşme Analiz Motoru CLI (Eksik Madde, Risk, Çelişki)"
    )
    parser.add_argument("--input", required=True, help="Analiz edilecek .pdf, .docx veya .txt sözleşme dosyası")
    parser.add_argument("--contract-type", default=None, choices=["kira", "nda"], help="Sözleşme türü (boşsa otomatik)")
    parser.add_argument("--ner-model-dir", default=str(DEFAULT_NER_DIR), help="NER checkpoint dizini")
    parser.add_argument("--qa-model-dir", default=str(DEFAULT_QA_DIR), help="QA checkpoint dizini")
    parser.add_argument("--no-ner", action="store_true", help="NER katmanını devre dışı bırak")
    parser.add_argument("--no-qa", action="store_true", help="QA standart denetimini devre dışı bırak")
    parser.add_argument("--output", default=None, help="JSON raporun kaydedileceği dosya yolu")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    analyzer = HybridContractAnalyzer(
        ner_model_dir=args.ner_model_dir,
        qa_model_dir=args.qa_model_dir,
        enable_ner=not args.no_ner,
        enable_qa=not args.no_qa,
    )
    report = analyzer.analyze_file(args.input, contract_type=args.contract_type)
    payload = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
        print(f"Rapor kaydedildi: {out_path}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
