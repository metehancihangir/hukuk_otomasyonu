"""Word (.docx) sözleşme okuyucu modülü.

`python-docx` kullanarak belgedeki paragrafları ve tabloları orijinal
okuma sırasıyla çıkarır; birleştirilmiş (merged) hücre tekrarlarını temizler.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Iterator, List, Union

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.parser.models import ExtractedDocument
from src.parser.text_cleaner import clean_contract_text


def _iter_block_items(document: DocxDocument) -> Iterator[Union[Paragraph, Table]]:
    """Belge gövdesindeki paragraf ve tabloları gerçek belge sırasıyla döndürür."""
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def _extract_table_lines(table: Table) -> List[str]:
    """Tablo satırlarını birleştirilmiş hücre tekrarlarını eleyerek düz metne çevirir."""
    lines: List[str] = []
    for row in table.rows:
        seen_tcs: set[int] = set()
        cell_texts: List[str] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tcs:
                continue
            seen_tcs.add(tc_id)
            parts = [p.text.strip() for p in cell.paragraphs if p.text.strip()]
            cell_value = " ".join(parts).strip()
            cell_texts.append(cell_value)

        if any(cell_texts):
            lines.append(" | ".join(cell_texts))
    return lines


def _extract_from_docx_document(
    doc: DocxDocument,
    *,
    source_path: str | None = None,
) -> ExtractedDocument:
    blocks: List[str] = []
    paragraph_count = 0
    table_count = 0

    for item in _iter_block_items(doc):
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if text:
                blocks.append(text)
                paragraph_count += 1
        elif isinstance(item, Table):
            table_lines = _extract_table_lines(item)
            if table_lines:
                blocks.append("\n".join(table_lines))
                table_count += 1

    raw_text = "\n".join(blocks)
    # DOCX paragrafları zaten gerçek paragraf yapısındadır; satır birleştirme kapalı tutulur
    cleaned_text = clean_contract_text(raw_text, rejoin_wrapped_lines=False)

    warnings: List[str] = []
    if not cleaned_text:
        warnings.append("DOCX belgesinden okunabilir metin çıkarılamadı (belge boş olabilir).")

    metadata = {
        "paragraph_count": paragraph_count,
        "table_count": table_count,
        "author": doc.core_properties.author or "",
        "doc_title": doc.core_properties.title or "",
    }

    return ExtractedDocument(
        source_path=source_path,
        file_type="docx",
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        page_count=1,
        is_scanned=False,
        ocr_applied=False,
        warnings=warnings,
        metadata=metadata,
    )


def extract_docx(file_path: str | Path) -> ExtractedDocument:
    """Diskteki bir `.docx` dosyasını paragraf ve tablo sırasını koruyarak okur."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"DOCX dosyası bulunamadı: {path}")
    doc = Document(str(path))
    return _extract_from_docx_document(doc, source_path=str(path))


def extract_docx_bytes(content: bytes, *, source_name: str | None = None) -> ExtractedDocument:
    """Bellekteki (bytes) `.docx` içeriğini okur (FastAPI dosya yükleme uyumlu)."""
    doc = Document(BytesIO(content))
    return _extract_from_docx_document(doc, source_path=source_name)
