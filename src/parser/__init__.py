"""Faz 2: PDF ve DOCX belge okuma, metin temizleme ve madde segmentasyonu modülleri."""

from src.parser.clause_segmenter import segment_clauses
from src.parser.docx_parser import extract_docx, extract_docx_bytes
from src.parser.models import Clause, ExtractedDocument, ParsedContract
from src.parser.pdf_parser import extract_pdf, extract_pdf_bytes, is_tesseract_available
from src.parser.pipeline import parse_bytes, parse_document, parse_to_clauses_json
from src.parser.text_cleaner import (
    clean_contract_text,
    remove_repeating_headers_footers,
    turkish_lower,
    turkish_upper,
)

__all__ = [
    "Clause",
    "ExtractedDocument",
    "ParsedContract",
    "clean_contract_text",
    "extract_docx",
    "extract_docx_bytes",
    "extract_pdf",
    "extract_pdf_bytes",
    "is_tesseract_available",
    "parse_bytes",
    "parse_document",
    "parse_to_clauses_json",
    "remove_repeating_headers_footers",
    "segment_clauses",
    "turkish_lower",
    "turkish_upper",
]
