"""Faz 4: Türkçe hukuk Soru-Cevap (QA) ve standart denetim veri modelleri."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class QAAnswer:
    """Sözleşmeye yöneltilen tek bir sorunun extractive QA yanıtı.

    Not: `char_start` ve `char_end` eşleşen maddenin (`clause.metin`) içine göre;
    `doc_char_start` ve `doc_char_end` ise (mevcutsa) belgenin temizlenmiş tam
    metnine (`cleaned_text`) göre karakter aralığını verir.
    """

    question: str
    answer: str
    score: float
    char_start: int | None = None
    char_end: int | None = None
    doc_char_start: int | None = None
    doc_char_end: int | None = None
    madde_no: str | None = None
    madde_baslik: str | None = None
    context_snippet: str = ""
    is_found: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Yanıtı API ve raporlama için JSON uyumlu sözlüğe dönüştürür."""
        return {
            "question": self.question,
            "answer": self.answer,
            "score": round(float(self.score), 4),
            "char_start": self.char_start,
            "char_end": self.char_end,
            "doc_char_start": self.doc_char_start,
            "doc_char_end": self.doc_char_end,
            "madde_no": self.madde_no,
            "madde_baslik": self.madde_baslik,
            "context_snippet": self.context_snippet,
            "is_found": self.is_found,
        }


@dataclass
class AuditQuestion:
    """`qa_questions.yaml` dosyasından okunan standart denetim sorusu."""

    id: str
    question: str
    target_entity: str


@dataclass
class AuditItem:
    """Standart hukuk denetim sorusunun sözleşme üzerindeki yanıt kartı."""

    question_id: str
    question: str
    target_entity: str
    answer: str
    score: float
    madde_no: str | None = None
    madde_baslik: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    doc_char_start: int | None = None
    doc_char_end: int | None = None
    context_snippet: str = ""
    is_found: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "target_entity": self.target_entity,
            "answer": self.answer,
            "score": round(float(self.score), 4),
            "madde_no": self.madde_no,
            "madde_baslik": self.madde_baslik,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "doc_char_start": self.doc_char_start,
            "doc_char_end": self.doc_char_end,
            "context_snippet": self.context_snippet,
            "is_found": self.is_found,
        }


@dataclass
class AuditSummary:
    """Sözleşme yüklendiğinde otomatik üretilen standart denetim özeti."""

    contract_type: str
    total_questions: int
    answered_count: int
    unanswered_count: int
    items: List[AuditItem] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_type": self.contract_type,
            "total_questions": self.total_questions,
            "answered_count": self.answered_count,
            "unanswered_count": self.unanswered_count,
            "items": [item.to_dict() for item in self.items],
        }
