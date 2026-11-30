"""Faz 2: PDF/DOCX belge okuyucu, metin temizleme ve madde segmentasyonu testleri."""

from __future__ import annotations

import html
import zlib
import struct
from pathlib import Path

import pymupdf
import pytest
from docx import Document

from src.parser import (
    clean_contract_text,
    extract_docx,
    extract_pdf,
    parse_bytes,
    parse_document,
    parse_to_clauses_json,
    remove_repeating_headers_footers,
    segment_clauses,
    turkish_lower,
    turkish_upper,
)
from src.parser import pdf_parser

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"


def _make_minimal_png_bytes(width: int = 32, height: int = 32) -> bytes:
    """Harici kütüphane gerektirmeden geçerli bir düz beyaz PNG üretir."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + (b"\xff\xff\xff" * width) for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )


def _create_turkish_pdf(path: Path, pages_lines: list[list[str]]) -> None:
    """PyMuPDF `insert_htmlbox` ile Türkçe karakter uyumlu test PDF'i oluşturur."""
    doc = pymupdf.open()
    for lines in pages_lines:
        page = doc.new_page(width=595, height=842)
        paragraphs_html = "".join(
            f"<p style='margin:0 0 6pt 0; font-size:11pt;'>{html.escape(line)}</p>"
            if line.strip()
            else "<p style='margin:0 0 8pt 0;'>&nbsp;</p>"
            for line in lines
        )
        page.insert_htmlbox(pymupdf.Rect(50, 50, 545, 792), paragraphs_html)
    doc.save(str(path))
    doc.close()


def test_turkish_case_helpers_and_text_cleaner() -> None:
    assert turkish_lower("İSTANBUL IĞDIR ŞIRNAK") == "istanbul ığdır şırnak"
    assert turkish_upper("istanbul ığdır şırnak") == "İSTANBUL IĞDIR ŞIRNAK"

    # NFD ayrışmış karakterler, ligature, görünmez karakter, tireli satır sonu ve yumuşak kırılma
    dirty = (
        "I\u0307s\u0327bu so\u0308z-\nles\u0327me \ufb01yat tekli\ufb01ni\u200b ic\u0327erir.\n"
        "Kiracı aylık 25.000 TL tutarındaki\n"
        "kira bedelini ödeyecektir.\n"
        "MADDE 2 - SÜRE\n"
        "Sözleşme 1 yıl geçerlidir."
    )
    cleaned = clean_contract_text(dirty)

    assert "İşbu sözleşme fiyat teklifini içerir." in cleaned
    assert "\u200b" not in cleaned
    assert "Kiracı aylık 25.000 TL tutarındaki kira bedelini ödeyecektir." in cleaned
    assert "\nMADDE 2 - SÜRE\n" in cleaned


def test_remove_repeating_headers_and_footers() -> None:
    pages = [
        "GİZLİ SÖZLEŞME ŞABLONU\nMADDE 1 - TARAFLAR\nTaraflar aşağıda yazılıdır.\nSayfa 1 / 3",
        "GİZLİ SÖZLEŞME ŞABLONU\nMADDE 2 - BEDEL\nAylık bedel 30.000 TL'dir.\nSayfa 2 / 3",
        "GİZLİ SÖZLEŞME ŞABLONU\nMADDE 3 - YETKİ\nİstanbul Mahkemeleri yetkilidir.\nSayfa 3 / 3",
    ]
    cleaned_pages = remove_repeating_headers_footers(pages)
    joined = "\n".join(cleaned_pages)

    assert "GİZLİ SÖZLEŞME ŞABLONU" not in joined
    assert "Sayfa 1 / 3" not in joined
    assert "Sayfa 2 / 3" not in joined
    assert "Sayfa 3 / 3" not in joined
    assert "MADDE 1 - TARAFLAR" in joined
    assert "MADDE 2 - BEDEL" in joined
    assert "MADDE 3 - YETKİ" in joined


@pytest.mark.parametrize(
    ("filename", "expected_clause_count", "expected_first_title"),
    [
        ("kira_ornek_01_temiz.txt", 8, "TARAFLAR"),
        ("kira_ornek_02_riskli_celiskili.txt", 8, "TARAFLAR"),
        ("nda_ornek_01_temiz.txt", 7, "TARAFLAR"),
        ("nda_ornek_02_riskli_celiskili.txt", 5, "TARAFLAR"),
    ],
)
def test_parse_all_raw_sample_contracts(
    filename: str,
    expected_clause_count: int,
    expected_first_title: str,
) -> None:
    parsed = parse_document(RAW_DIR / filename)
    clauses_json = parsed.to_clauses_json()

    assert parsed.title
    assert len(clauses_json) == expected_clause_count
    assert clauses_json[0]["madde_no"] == "1"
    assert clauses_json[0]["baslik"] == expected_first_title
    for idx, item in enumerate(clauses_json, start=1):
        assert set(item.keys()) == {"madde_no", "baslik", "metin"}
        assert item["madde_no"] == str(idx)
        assert item["metin"].strip() != ""


def test_segment_clauses_variants_and_body_reference_guard() -> None:
    text = (
        "HİZMET SÖZLEŞMESİ\n\n"
        "1. MADDE - TARAFLAR\n"
        "Taraflar ABC A.Ş. ile XYZ Ltd. Şti.'dir.\n"
        "Madde 1 uyarınca taraflar adres bildirmek zorundadır.\n"
        "Madde 2'de belirtilen ücret esastır.\n\n"
        "Madde 2.1: ÖDEME PLANI\n"
        "1. İlk taksit peşin ödenir.\n"
        "2. İkinci taksit teslimde ödenir.\n\n"
        "MADDE 3\n"
        "FESİH KOŞULLARI\n"
        "Taraflar 30 gün önceden yazılı bildirimle feshedebilir.\n\n"
        "MADDE 4 - YETKİ: İstanbul Çağlayan Mahkemeleri yetkilidir.\n\n"
        "GEÇİCİ MADDE 1 - GEÇİŞ HÜKMÜ\n"
        "İlk ay kurulum desteği ücretsizdir.\n\n"
        "EK MADDE 1 - EK PROTOKOL\n"
        "Ek protokol sözleşmenin ayrılmaz parçasıdır."
    )
    title, _preamble, clauses = segment_clauses(text)

    assert title == "HİZMET SÖZLEŞMESİ"
    assert [c.madde_no for c in clauses] == ["1", "2.1", "3", "4", "GEÇİCİ 1", "EK 1"]
    assert [c.baslik for c in clauses] == [
        "TARAFLAR",
        "ÖDEME PLANI",
        "FESİH KOŞULLARI",
        "YETKİ",
        "GEÇİŞ HÜKMÜ",
        "EK PROTOKOL",
    ]
    # Body içi "Madde 1 uyarınca..." ve "Madde 2'de..." yanlışlıkla bölünmemeli
    assert "Madde 1 uyarınca" in clauses[0].metin
    assert "Madde 2'de belirtilen" in clauses[0].metin
    # Alt numaralı liste Madde 2.1 içinde kalmalı
    assert "1. İlk taksit peşin ödenir." in clauses[1].metin
    assert "2. İkinci taksit teslimde ödenir." in clauses[1].metin
    # Tek satırda başlık + metin doğru ayrılmalı
    assert clauses[3].metin == "İstanbul Çağlayan Mahkemeleri yetkilidir."


def test_segment_clauses_numbered_fallback_without_madde_keyword() -> None:
    text = (
        "BASİT GİZLİLİK TAAHHÜTNAMESİ\n\n"
        "1. TARAFLAR\n"
        "Bir tarafta Alfa A.Ş. diğer tarafta Beta A.Ş. bulunmaktadır.\n\n"
        "2. GİZLİLİK SÜRESİ\n"
        "Gizlilik yükümlülüğü 5 yıl süreyle devam eder.\n\n"
        "3. YETKİLİ MAHKEME\n"
        "Ankara Mahkemeleri yetkilidir."
    )
    title, _preamble, clauses = segment_clauses(text)

    assert title == "BASİT GİZLİLİK TAAHHÜTNAMESİ"
    assert [(c.madde_no, c.baslik) for c in clauses] == [
        ("1", "TARAFLAR"),
        ("2", "GİZLİLİK SÜRESİ"),
        ("3", "YETKİLİ MAHKEME"),
    ]


def test_docx_parser_preserves_order_of_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "ornek_kira.docx"
    doc = Document()
    doc.add_paragraph("KONUT KİRA SÖZLEŞMESİ")
    doc.add_paragraph("MADDE 1 - TARAFLAR")
    doc.add_paragraph("Kiraya Veren: Şahin Öztürk, Kiracı: İrem Çelik")
    doc.add_paragraph("MADDE 2 - ÖDEME TABLOSU")

    table = doc.add_table(rows=3, cols=2)
    # Yatay birleştirilmiş başlık hücresi tekrar etmemeli
    merged_header = table.cell(0, 0).merge(table.cell(0, 1))
    merged_header.text = "ÖDEME PLANI"
    table.cell(1, 0).text = "Ocak 2026"
    table.cell(1, 1).text = "25.000 TL"
    table.cell(2, 0).text = "Şubat 2026"
    table.cell(2, 1).text = "25.000 TL"

    doc.add_paragraph("MADDE 3 - YETKİLİ MAHKEME")
    doc.add_paragraph("İstanbul Anadolu Mahkemeleri yetkilidir.")
    doc.save(str(docx_path))

    extracted = extract_docx(docx_path)
    assert extracted.file_type == "docx"
    assert extracted.metadata["table_count"] == 1
    assert extracted.cleaned_text.count("ÖDEME PLANI") == 1

    # Tablo, Madde 2 ile Madde 3 arasında yer almalı
    idx_m2 = extracted.cleaned_text.index("MADDE 2 - ÖDEME TABLOSU")
    idx_tbl = extracted.cleaned_text.index("Ocak 2026 | 25.000 TL")
    idx_m3 = extracted.cleaned_text.index("MADDE 3 - YETKİLİ MAHKEME")
    assert idx_m2 < idx_tbl < idx_m3

    parsed = parse_document(docx_path)
    clauses = parsed.to_clauses_json()
    assert len(clauses) == 3
    assert "Şahin Öztürk" in clauses[0]["metin"]
    assert "Ocak 2026 | 25.000 TL" in clauses[1]["metin"]
    assert "Şubat 2026 | 25.000 TL" in clauses[1]["metin"]
    assert "İstanbul Anadolu Mahkemeleri" in clauses[2]["metin"]

    # Bellekten (bytes) okuma da aynı sonucu vermeli
    parsed_mem = parse_bytes(docx_path.read_bytes(), "ornek_kira.docx")
    assert parsed_mem.to_clauses_json() == clauses


def test_pdf_parser_extracts_turkish_text_and_strips_repeating_noise(tmp_path: Path) -> None:
    pdf_path = tmp_path / "ornek_nda.pdf"
    _create_turkish_pdf(
        pdf_path,
        pages_lines=[
            [
                "HUKUK OTOMASYONU STANDART ŞABLON",
                "GİZLİLİK SÖZLEŞMESİ (NDA)",
                "MADDE 1 - TARAFLAR",
                "İşbu sözleşme Şahin Yazılım A.Ş. ile Güneş Danışmanlık Ltd. Şti. arasında imzalanmıştır.",
                "Sayfa 1 / 2",
            ],
            [
                "HUKUK OTOMASYONU STANDART ŞABLON",
                "MADDE 2 - CEZAİ ŞART",
                "Gizlilik yükümlülüğünün ihlali halinde 150.000 TL cezai şart uygulanacaktır.",
                "MADDE 3 - YETKİLİ MAHKEME",
                "Uyuşmazlıklarda İstanbul Çağlayan Mahkemeleri yetkilidir.",
                "Sayfa 2 / 2",
            ],
        ],
    )

    extracted = extract_pdf(pdf_path, enable_ocr=False)
    assert extracted.file_type == "pdf"
    assert extracted.page_count == 2
    assert not extracted.is_scanned
    assert "HUKUK OTOMASYONU STANDART ŞABLON" not in extracted.cleaned_text
    assert "Sayfa 1 / 2" not in extracted.cleaned_text
    assert "Sayfa 2 / 2" not in extracted.cleaned_text

    parsed = parse_document(pdf_path, enable_ocr=False)
    clauses = parsed.to_clauses_json()
    assert len(clauses) == 3
    assert [(c["madde_no"], c["baslik"]) for c in clauses] == [
        ("1", "TARAFLAR"),
        ("2", "CEZAİ ŞART"),
        ("3", "YETKİLİ MAHKEME"),
    ]
    assert "Şahin Yazılım A.Ş." in clauses[0]["metin"]
    assert "Güneş Danışmanlık" in clauses[0]["metin"]
    assert "150.000 TL" in clauses[1]["metin"]
    assert "İstanbul Çağlayan" in clauses[2]["metin"]

    parsed_mem = parse_bytes(pdf_path.read_bytes(), "ornek_nda.pdf", enable_ocr=False)
    assert parsed_mem.to_clauses_json() == clauses


def test_pdf_parser_detects_scanned_pdf_and_supports_ocr_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scanned_pdf = tmp_path / "taranmis.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(50, 50, 500, 500), stream=_make_minimal_png_bytes())
    doc.save(str(scanned_pdf))
    doc.close()

    # 1) OCR kapalıyken taranmış PDF uyarısı vermeli
    res_no_ocr = extract_pdf(scanned_pdf, enable_ocr=False)
    assert res_no_ocr.is_scanned is True
    assert res_no_ocr.ocr_applied is False
    assert any("Taranmış" in w for w in res_no_ocr.warnings)

    # 2) Tesseract sistemde yokken hata fırlatmadan uyarı üretmeli
    monkeypatch.setattr(pdf_parser, "is_tesseract_available", lambda: False)
    res_missing_tess = extract_pdf(scanned_pdf, enable_ocr=True)
    assert res_missing_tess.is_scanned is True
    assert res_missing_tess.ocr_applied is False
    assert any("tesseract" in w.lower() for w in res_missing_tess.warnings)

    # 3) Tesseract erişilebilirse OCR çıktısını alıp maddelere bölebilmeli
    monkeypatch.setattr(pdf_parser, "is_tesseract_available", lambda: True)
    monkeypatch.setattr(
        pdf_parser,
        "_run_page_ocr",
        lambda _page, ocr_lang="tur", dpi=300: (
            "GİZLİLİK SÖZLEŞMESİ\n"
            "MADDE 1 - TARAFLAR\n"
            "Taraflar OCR üzerinden başarıyla okunmuştur.\n"
        ),
    )
    parsed_ocr = parse_document(scanned_pdf, enable_ocr=True)
    assert parsed_ocr.document.is_scanned is True
    assert parsed_ocr.document.ocr_applied is True
    assert len(parsed_ocr.maddeler) == 1
    assert parsed_ocr.maddeler[0].baslik == "TARAFLAR"
    assert "OCR üzerinden" in parsed_ocr.maddeler[0].metin


def test_round_trip_consistency_across_txt_docx_and_pdf(tmp_path: Path) -> None:
    txt_path = RAW_DIR / "nda_ornek_01_temiz.txt"
    lines = txt_path.read_text(encoding="utf-8").splitlines()

    docx_path = tmp_path / "nda_ornek_01_temiz.docx"
    doc = Document()
    for line in lines:
        if line.strip():
            doc.add_paragraph(line)
    doc.save(str(docx_path))

    pdf_path = tmp_path / "nda_ornek_01_temiz.pdf"
    _create_turkish_pdf(pdf_path, pages_lines=[lines])

    txt_clauses = parse_to_clauses_json(txt_path)
    docx_clauses = parse_to_clauses_json(docx_path)
    pdf_clauses = parse_to_clauses_json(pdf_path, enable_ocr=False)

    assert len(txt_clauses) == len(docx_clauses) == len(pdf_clauses) == 7
    assert [(c["madde_no"], c["baslik"]) for c in txt_clauses] == [
        (c["madde_no"], c["baslik"]) for c in docx_clauses
    ]
    assert [(c["madde_no"], c["baslik"]) for c in txt_clauses] == [
        (c["madde_no"], c["baslik"]) for c in pdf_clauses
    ]


def test_unsupported_extension_and_missing_file_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Desteklenmeyen dosya uzantısı"):
        parse_document(tmp_path / "tablo.xlsx")

    with pytest.raises(ValueError, match="Desteklenmeyen dosya uzantısı"):
        parse_bytes(b"hello", "belge.rtf")

    with pytest.raises(FileNotFoundError):
        parse_document(tmp_path / "olmayan.pdf")

    with pytest.raises(FileNotFoundError):
        parse_document(tmp_path / "olmayan.docx")
