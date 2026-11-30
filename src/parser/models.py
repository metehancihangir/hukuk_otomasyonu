"""Faz 2 belge işleme ve madde segmentasyonu veri modelleri."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Clause:
    """Sözleşmeden ayrıştırılmış tek bir maddeyi temsil eder."""

    madde_no: str
    baslik: str
    metin: str
    char_start: int | None = None
    char_end: int | None = None

    def to_dict(self, *, include_offsets: bool = False) -> Dict[str, Any]:
        """Maddeyi yol haritası JSON şemasına dönüştürür."""
        payload: Dict[str, Any] = {
            "madde_no": self.madde_no,
            "baslik": self.baslik,
            "metin": self.metin,
        }
        if include_offsets:
            payload["char_start"] = self.char_start
            payload["char_end"] = self.char_end
        return payload


@dataclass
class ExtractedDocument:
    """PDF, DOCX veya TXT kaynağından çıkarılmış metin ve belge metaverisi."""

    source_path: str | None
    file_type: str
    raw_text: str
    cleaned_text: str
    page_count: int = 1
    is_scanned: bool = False
    ocr_applied: bool = False
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedContract:
    """Belge okuma ve madde segmentasyonu sonrası uçtan uca ayrıştırılmış sözleşme."""

    document: ExtractedDocument
    title: str
    preamble: str
    maddeler: List[Clause] = field(default_factory=list)

    def to_clauses_json(self, *, include_offsets: bool = False) -> List[Dict[str, Any]]:
        """Yol haritası DoD çıktısı: `[{"madde_no": "1", "baslik": "...", "metin": "..."}]`."""
        return [clause.to_dict(include_offsets=include_offsets) for clause in self.maddeler]

    def to_dict(self, *, include_offsets: bool = False) -> Dict[str, Any]:
        """Belge metaverisi, başlık ve maddeleri içeren tam JSON sözlüğü."""
        return {
            "source_path": self.document.source_path,
            "file_type": self.document.file_type,
            "title": self.title,
            "preamble": self.preamble,
            "page_count": self.document.page_count,
            "is_scanned": self.document.is_scanned,
            "ocr_applied": self.document.ocr_applied,
            "warnings": list(self.document.warnings),
            "clause_count": len(self.maddeler),
            "maddeler": self.to_clauses_json(include_offsets=include_offsets),
        }
