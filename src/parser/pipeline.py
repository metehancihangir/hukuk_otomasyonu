"""Uçtan uca belge işleme ve madde segmentasyonu pipeline'ı + CLI.

Desteklenen formatlar: `.pdf`, `.docx`, `.txt`.
Çıktı formatı (DoD): `[{"madde_no": "1", "baslik": "...", "metin": "..."}]`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from src.parser.clause_segmenter import segment_clauses
from src.parser.docx_parser import extract_docx, extract_docx_bytes
from src.parser.models import ExtractedDocument, ParsedContract
from src.parser.pdf_parser import extract_pdf, extract_pdf_bytes
from src.parser.text_cleaner import clean_contract_text

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _extract_txt(file_path: Path) -> ExtractedDocument:
    if not file_path.exists():
        raise FileNotFoundError(f"TXT dosyası bulunamadı: {file_path}")
    raw_text = file_path.read_text(encoding="utf-8")
    cleaned_text = clean_contract_text(raw_text, rejoin_wrapped_lines=False)
    warnings = [] if cleaned_text else ["TXT dosyası boş."]
    return ExtractedDocument(
        source_path=str(file_path),
        file_type="txt",
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        page_count=1,
        warnings=warnings,
    )


def _extract_txt_bytes(content: bytes, *, source_name: str | None = None) -> ExtractedDocument:
    raw_text = content.decode("utf-8", errors="replace")
    cleaned_text = clean_contract_text(raw_text, rejoin_wrapped_lines=False)
    warnings = [] if cleaned_text else ["TXT içeriği boş."]
    return ExtractedDocument(
        source_path=source_name,
        file_type="txt",
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        page_count=1,
        warnings=warnings,
    )


def _build_parsed_contract(
    extracted: ExtractedDocument,
    *,
    fallback_single_clause: bool = True,
) -> ParsedContract:
    title, preamble, clauses = segment_clauses(
        extracted.cleaned_text,
        fallback_single_clause=fallback_single_clause,
    )
    return ParsedContract(
        document=extracted,
        title=title,
        preamble=preamble,
        maddeler=clauses,
    )


def parse_document(
    file_path: str | Path,
    *,
    enable_ocr: bool = True,
    ocr_lang: str = "tur",
    fallback_single_clause: bool = True,
) -> ParsedContract:
    """Verilen `.pdf`, `.docx` veya `.txt` sözleşmesini okuyup maddelere böler."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Desteklenmeyen dosya uzantısı: '{ext}'. "
            f"Desteklenenler: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        extracted = extract_pdf(path, enable_ocr=enable_ocr, ocr_lang=ocr_lang)
    elif ext == ".docx":
        extracted = extract_docx(path)
    else:
        extracted = _extract_txt(path)

    return _build_parsed_contract(extracted, fallback_single_clause=fallback_single_clause)


def parse_bytes(
    content: bytes,
    filename: str,
    *,
    enable_ocr: bool = True,
    ocr_lang: str = "tur",
    fallback_single_clause: bool = True,
) -> ParsedContract:
    """Bellekteki belge içeriğini dosya adına göre okuyup maddelere böler."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Desteklenmeyen dosya uzantısı: '{ext}'. "
            f"Desteklenenler: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        extracted = extract_pdf_bytes(
            content,
            source_name=filename,
            enable_ocr=enable_ocr,
            ocr_lang=ocr_lang,
        )
    elif ext == ".docx":
        extracted = extract_docx_bytes(content, source_name=filename)
    else:
        extracted = _extract_txt_bytes(content, source_name=filename)

    return _build_parsed_contract(extracted, fallback_single_clause=fallback_single_clause)


def parse_to_clauses_json(
    file_path: str | Path,
    *,
    enable_ocr: bool = True,
    ocr_lang: str = "tur",
    include_offsets: bool = False,
) -> List[Dict[str, Any]]:
    """Sözleşmeyi doğrudan `[{"madde_no": "1", "baslik": "...", "metin": "..."}]` listesine çevirir."""
    parsed = parse_document(file_path, enable_ocr=enable_ocr, ocr_lang=ocr_lang)
    return parsed.to_clauses_json(include_offsets=include_offsets)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Türkçe sözleşme (PDF/DOCX/TXT) okuyucu ve madde segmentasyonu aracı"
    )
    parser.add_argument("--input", type=Path, required=True, help="Sözleşme dosyası (.pdf/.docx/.txt)")
    parser.add_argument("--output", type=Path, default=None, help="JSON çıktı dosya yolu (opsiyonel)")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Yalnızca madde listesi yerine belge metaverisini de içeren tam JSON üret",
    )
    parser.add_argument(
        "--include-offsets",
        action="store_true",
        help="Her maddeye char_start ve char_end alanlarını ekle",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Taranmış PDF'lerde Tesseract OCR denemesini kapat",
    )
    args = parser.parse_args()

    parsed = parse_document(args.input, enable_ocr=not args.no_ocr)
    payload: Any = (
        parsed.to_dict(include_offsets=args.include_offsets)
        if args.full
        else parsed.to_clauses_json(include_offsets=args.include_offsets)
    )
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(f"{len(parsed.maddeler)} madde çıkarıldı -> {args.output}")
    else:
        print(serialized)


if __name__ == "__main__":
    main()
