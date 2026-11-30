"""PDF (.pdf) sözleşme okuyucu ve opsiyonel OCR fallback modülü.

`PyMuPDF` (`pymupdf`) kullanarak metin çıkarır; tekrar eden üstbilgi/altbilgi
gürültüsünü ve satır sonu kırılmalarını temizler. Taranmış (görüntü tabanlı)
PDF algılandığında uyarı üretir ve kuruluysa Tesseract (`tur`) OCR uygular.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

import pymupdf

from src.parser.models import ExtractedDocument
from src.parser.text_cleaner import clean_contract_text, remove_repeating_headers_footers

DEFAULT_MIN_CHARS_PER_PAGE = 30


def is_tesseract_available() -> bool:
    """Sistemde `tesseract` komutunun erişilebilir olup olmadığını kontrol eder."""
    return shutil.which("tesseract") is not None


def _run_page_ocr(page: pymupdf.Page, *, ocr_lang: str = "tur", dpi: int = 300) -> str:
    """PyMuPDF yerleşik Tesseract entegrasyonu ile tek sayfa OCR çalıştırır."""
    textpage = page.get_textpage_ocr(language=ocr_lang, dpi=dpi, full=True)
    return page.get_text("text", textpage=textpage)


def _extract_from_pdf_document(
    doc: pymupdf.Document,
    *,
    source_path: str | None = None,
    enable_ocr: bool = True,
    ocr_lang: str = "tur",
    ocr_dpi: int = 300,
    min_chars_per_page: int = DEFAULT_MIN_CHARS_PER_PAGE,
) -> ExtractedDocument:
    page_count = len(doc)
    warnings: List[str] = []
    raw_pages: List[str] = []
    image_page_count = 0

    for page in doc:
        page_text = page.get_text("text") or ""
        raw_pages.append(page_text)
        if page.get_images(full=False):
            image_page_count += 1

    non_ws_chars = sum(len("".join(p.split())) for p in raw_pages)
    avg_chars_per_page = (non_ws_chars / page_count) if page_count > 0 else 0.0

    is_scanned = page_count > 0 and avg_chars_per_page < min_chars_per_page
    ocr_applied = False

    if is_scanned:
        if image_page_count > 0:
            warnings.append(
                f"Taranmış (görüntü tabanlı) PDF tespit edildi "
                f"(ortalama {avg_chars_per_page:.1f} karakter/sayfa, {image_page_count} görüntülü sayfa)."
            )
        else:
            warnings.append(
                f"PDF metin katmanı çok zayıf veya boş tespit edildi "
                f"(ortalama {avg_chars_per_page:.1f} karakter/sayfa)."
            )

        if enable_ocr:
            if not is_tesseract_available():
                warnings.append(
                    "OCR fallback uygulanamadı: sistemde 'tesseract' bulunamadı. "
                    "Kurulum için: sudo apt install tesseract-ocr tesseract-ocr-tur"
                )
            else:
                try:
                    ocr_pages = [_run_page_ocr(page, ocr_lang=ocr_lang, dpi=ocr_dpi) for page in doc]
                    ocr_chars = sum(len("".join(p.split())) for p in ocr_pages)
                    if ocr_chars > non_ws_chars:
                        raw_pages = ocr_pages
                        ocr_applied = True
                        warnings.append(
                            f"Tesseract OCR ({ocr_lang}) başarıyla uygulandı ({ocr_chars} karakter çıkarıldı)."
                        )
                    else:
                        warnings.append(
                            f"Tesseract OCR ({ocr_lang}) çalıştırıldı ancak ek metin elde edilemedi."
                        )
                except Exception as exc:  # pragma: no cover - harici OCR motor hatası
                    warnings.append(
                        f"Tesseract OCR ({ocr_lang}) çalıştırılırken hata oluştu: {exc}"
                    )

    raw_text = "\n\n".join(raw_pages)
    pages_without_noise = remove_repeating_headers_footers(raw_pages)
    cleaned_text = clean_contract_text(
        "\n\n".join(pages_without_noise),
        rejoin_wrapped_lines=True,
    )

    if not cleaned_text and not warnings:
        warnings.append("PDF belgesinden okunabilir metin çıkarılamadı.")

    pdf_meta = doc.metadata or {}
    metadata = {
        "image_page_count": image_page_count,
        "avg_chars_per_page": round(avg_chars_per_page, 2),
        "author": pdf_meta.get("author") or "",
        "doc_title": pdf_meta.get("title") or "",
        "producer": pdf_meta.get("producer") or "",
    }

    return ExtractedDocument(
        source_path=source_path,
        file_type="pdf",
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        page_count=page_count,
        is_scanned=is_scanned,
        ocr_applied=ocr_applied,
        warnings=warnings,
        metadata=metadata,
    )


def extract_pdf(
    file_path: str | Path,
    *,
    enable_ocr: bool = True,
    ocr_lang: str = "tur",
    ocr_dpi: int = 300,
    min_chars_per_page: int = DEFAULT_MIN_CHARS_PER_PAGE,
) -> ExtractedDocument:
    """Diskteki bir `.pdf` dosyasından temizlenmiş Türkçe metin çıkarır."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF dosyası bulunamadı: {path}")

    with pymupdf.open(str(path)) as doc:
        return _extract_from_pdf_document(
            doc,
            source_path=str(path),
            enable_ocr=enable_ocr,
            ocr_lang=ocr_lang,
            ocr_dpi=ocr_dpi,
            min_chars_per_page=min_chars_per_page,
        )


def extract_pdf_bytes(
    content: bytes,
    *,
    source_name: str | None = None,
    enable_ocr: bool = True,
    ocr_lang: str = "tur",
    ocr_dpi: int = 300,
    min_chars_per_page: int = DEFAULT_MIN_CHARS_PER_PAGE,
) -> ExtractedDocument:
    """Bellekteki (bytes) `.pdf` içeriğinden temizlenmiş Türkçe metin çıkarır."""
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        return _extract_from_pdf_document(
            doc,
            source_path=source_name,
            enable_ocr=enable_ocr,
            ocr_lang=ocr_lang,
            ocr_dpi=ocr_dpi,
            min_chars_per_page=min_chars_per_page,
        )
