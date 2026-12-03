"""Faz 5 & Faz 6 ortak veri sözleşmesi (Contract-First şema).

Hem Hibrit Motor (`src/hybrid_engine/`) hem de FastAPI Backend & UI (`src/api/`, `frontend/`)
bu modüldeki veri yapılarını ve sabit enum değerlerini tek doğruluk kaynağı olarak kullanır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal

ContractType = Literal["kira", "nda", "unknown"]
RiskLevel = Literal["low", "medium", "high"]
RiskSource = Literal["rule", "ner", "hybrid"]
ContradictionCategory = Literal["duration", "amount", "jurisdiction", "termination", "date"]

VALID_CONTRACT_TYPES = ("kira", "nda", "unknown")
VALID_RISK_LEVELS = ("low", "medium", "high")
VALID_RISK_SOURCES = ("rule", "ner", "hybrid")
VALID_CONTRADICTION_CATEGORIES = ("duration", "amount", "jurisdiction", "termination", "date")

HIGH_RISK_THRESHOLD = 65
MEDIUM_RISK_THRESHOLD = 35


def score_to_risk_level(score: int | float) -> RiskLevel:
    """0–100 aralığındaki risk puanını `low` / `medium` / `high` seviyesine çevirir."""
    clamped = max(0, min(100, int(round(score))))
    if clamped >= HIGH_RISK_THRESHOLD:
        return "high"
    if clamped >= MEDIUM_RISK_THRESHOLD:
        return "medium"
    return "low"


@dataclass
class DocumentInfo:
    """Analiz edilen sözleşme belgesinin temel üst verisi."""

    filename: str
    contract_type: ContractType
    title: str
    page_count: int = 1
    clause_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "contract_type": self.contract_type,
            "title": self.title,
            "page_count": int(self.page_count),
            "clause_count": int(self.clause_count),
        }


@dataclass
class RiskSummary:
    """Sözleşmedeki maddelerin risk seviyesine göre dağılımı."""

    high_count: int = 0
    medium_count: int = 0
    low_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "high_count": int(self.high_count),
            "medium_count": int(self.medium_count),
            "low_count": int(self.low_count),
        }


@dataclass
class ClauseEntity:
    """Bir madde içinde NER tarafından çıkarılan hukuki varlık."""

    text: str
    label: str
    score: float
    start: int
    end: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "label": self.label,
            "score": round(float(self.score), 4),
            "start": int(self.start),
            "end": int(self.end),
        }


@dataclass
class AnalyzedClause:
    """Risk skoru ve NER varlıklarıyla zenginleştirilmiş tek bir sözleşme maddesi."""

    madde_no: str
    baslik: str
    metin: str
    char_start: int | None = None
    char_end: int | None = None
    risk_level: RiskLevel = "low"
    risk_score: int = 0
    entities: List[ClauseEntity] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "madde_no": self.madde_no,
            "baslik": self.baslik,
            "metin": self.metin,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "risk_level": self.risk_level,
            "risk_score": max(0, min(100, int(self.risk_score))),
            "entities": [e.to_dict() for e in self.entities],
        }


@dataclass
class MissingClause:
    """Sözleşme türüne göre zorunlu olmasına rağmen bulunamayan madde uyarısı."""

    rule_id: str
    title: str
    severity: RiskLevel
    reason: str
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "title": self.title,
            "severity": self.severity,
            "reason": self.reason,
            "recommendation": self.recommendation,
        }


@dataclass
class RiskyClause:
    """Kural motoru, NER veya hibrit katman tarafından tespit edilen riskli ifade."""

    madde_no: str
    madde_baslik: str
    matched_text: str
    risk_level: RiskLevel
    risk_score: int
    source: RiskSource
    rule_id: str | None
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "madde_no": self.madde_no,
            "madde_baslik": self.madde_baslik,
            "matched_text": self.matched_text,
            "risk_level": self.risk_level,
            "risk_score": max(0, min(100, int(self.risk_score))),
            "source": self.source,
            "rule_id": self.rule_id,
            "explanation": self.explanation,
        }


@dataclass
class ClauseRef:
    """Çelişki kartında yan yana gösterilecek tek bir madde referansı."""

    madde_no: str
    baslik: str
    excerpt: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "madde_no": self.madde_no,
            "baslik": self.baslik,
            "excerpt": self.excerpt,
        }


@dataclass
class Contradiction:
    """İki farklı sözleşme maddesi arasındaki mantıksal/sayısal/hukuki çelişki."""

    contradiction_id: str
    category: ContradictionCategory
    severity: RiskLevel
    clause_a: ClauseRef
    clause_b: ClauseRef
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contradiction_id": self.contradiction_id,
            "category": self.category,
            "severity": self.severity,
            "clause_a": self.clause_a.to_dict(),
            "clause_b": self.clause_b.to_dict(),
            "explanation": self.explanation,
        }


@dataclass
class TimingsMs:
    """Boru hattı aşamalarının milisaniye cinsinden çalışma süreleri."""

    parse: int = 0
    ner: int = 0
    qa_audit: int = 0
    hybrid_engine: int = 0
    total: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "parse": int(self.parse),
            "ner": int(self.ner),
            "qa_audit": int(self.qa_audit),
            "hybrid_engine": int(self.hybrid_engine),
            "total": int(self.total),
        }


@dataclass
class AnalysisReport:
    """Faz 5 Hibrit Motor ve Faz 6 `POST /analyze` uç noktasının tam JSON çıktısı."""

    session_id: str
    document: DocumentInfo
    overall_risk_score: int
    overall_risk_level: RiskLevel
    risk_summary: RiskSummary
    clauses: List[AnalyzedClause] = field(default_factory=list)
    missing_clauses: List[MissingClause] = field(default_factory=list)
    risky_clauses: List[RiskyClause] = field(default_factory=list)
    contradictions: List[Contradiction] = field(default_factory=list)
    audit_summary: Dict[str, Any] = field(default_factory=dict)
    timings_ms: TimingsMs = field(default_factory=TimingsMs)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "document": self.document.to_dict(),
            "overall_risk_score": max(0, min(100, int(self.overall_risk_score))),
            "overall_risk_level": self.overall_risk_level,
            "risk_summary": self.risk_summary.to_dict(),
            "clauses": [c.to_dict() for c in self.clauses],
            "missing_clauses": [m.to_dict() for m in self.missing_clauses],
            "risky_clauses": [r.to_dict() for r in self.risky_clauses],
            "contradictions": [c.to_dict() for c in self.contradictions],
            "audit_summary": dict(self.audit_summary),
            "timings_ms": self.timings_ms.to_dict(),
            "warnings": list(self.warnings),
        }
