"""Türkçe hukuk metinleri için ön işleme ve temizleme yardımcıları.

PDF/DOCX çıktılarındaki gizli Unicode karakterleri, bozuk satır sonu
tirelemelerini, tekrar eden üstbilgi/altbilgi satırlarını ve sayfa
numaralarını temizler; Türkçe karakterleri (ı, İ, ş, ğ, ö, ü, ç) korur.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Dict, List, Sequence

# PDF'lerden sık gelen birleşik harf (ligature) ve görünmez karakterler
_LIGATURE_MAP: Dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
}

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")

# Türkçe harfler (küçük / büyük)
TR_LOWER = "a-zçğıöşü"
TR_UPPER = "A-ZÇĞİÖŞÜ"
TR_ALPHA = f"{TR_LOWER}{TR_UPPER}"

# Satır sonunda tire ile bölünmüş kelimeyi birleştirir: "söz-\nleşme" -> "sözleşme"
_HYPHEN_LINEBREAK_RE = re.compile(
    rf"([{TR_ALPHA}]{{2,}})-\s*\n\s*([{TR_LOWER}]{{2,}})"
)

# Tek başına sayfa numarası / sayfa etiketi kalıpları
_PAGE_NUMBER_PATTERNS: Sequence[re.Pattern[str]] = (
    re.compile(r"^(?:sayfa|sf\.?|page)\s*\d+(?:\s*(?:/|of|de)\s*\d+)?$", re.IGNORECASE),
    re.compile(r"^[-–—]?\s*\d+\s*(?:/\s*\d+)?\s*[-–—]?$"),
    re.compile(r"^\d+\s*/\s*\d+$"),
)

# Madde veya liste başlangıcı gibi görünen satırlar (satır birleştirmede korunur)
_STRUCTURAL_LINE_RE = re.compile(
    r"^(?:"
    r"(?:(?:GEÇİCİ|GECICI|EK)\s+)?MADDE\s+\d+"
    r"|\d+(?:\.\d+)*\.\s*(?:(?:GEÇİCİ|GECICI|EK)\s+)?MADDE"
    r"|\d+(?:\.\d+)*[\.)\-]\s+"
    r"|[a-zçğıöşüA-ZÇĞİÖŞÜ][\)\.]\s+"
    r"|[-•▪◦*]\s+"
    r"|.+?:"
    r")",
    re.IGNORECASE,
)


def turkish_lower(text: str) -> str:
    """Türkçe büyük I/İ kurallarına uygun küçük harfe çevirme."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def turkish_upper(text: str) -> str:
    """Türkçe küçük i/ı kurallarına uygun büyük harfe çevirme."""
    return text.replace("i", "İ").replace("ı", "I").upper()


def _normalize_digits_for_header_check(line: str) -> str:
    """Tekrar eden üstbilgi/altbilgi tespitinde sayfa rakamlarını maskeler."""
    collapsed = _MULTI_SPACE_RE.sub(" ", line).strip()
    return re.sub(r"\d+", "#", turkish_lower(collapsed))


def _is_page_number_line(line: str) -> bool:
    """Satırın yalnızca sayfa numarası gürültüsü olup olmadığını kontrol eder."""
    stripped = line.strip()
    if not stripped or len(stripped) > 30:
        return False
    return any(pattern.match(stripped) for pattern in _PAGE_NUMBER_PATTERNS)


def remove_repeating_headers_footers(pages: Sequence[str], *, margin_lines: int = 2) -> List[str]:
    """Çok sayfalı PDF metinlerinde tekrar eden üstbilgi, altbilgi ve sayfa numaralarını siler.

    Args:
        pages: Her elemanı bir sayfanın ham metni olan liste.
        margin_lines: Her sayfanın üstünden ve altından incelenecek boş olmayan satır sayısı.

    Returns:
        Üstbilgi/altbilgi gürültüsü temizlenmiş sayfa metinleri listesi.
    """
    if not pages:
        return []

    split_pages: List[List[str]] = [
        [line.strip() for line in page.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        for page in pages
    ]

    # Tek sayfalı belgelerde sadece bariz sayfa numarası kenar satırlarını temizle
    if len(split_pages) == 1:
        lines = split_pages[0]
        non_empty_indices = [idx for idx, line in enumerate(lines) if line]
        if non_empty_indices:
            edge_indices = set(non_empty_indices[:margin_lines] + non_empty_indices[-margin_lines:])
            cleaned_single = [
                "" if (idx in edge_indices and _is_page_number_line(line)) else line
                for idx, line in enumerate(lines)
            ]
            return ["\n".join(cleaned_single)]
        return ["\n".join(lines)]

    top_counter: Counter[str] = Counter()
    bottom_counter: Counter[str] = Counter()
    page_edges: List[tuple[set[int], set[int]]] = []

    for lines in split_pages:
        non_empty_indices = [idx for idx, line in enumerate(lines) if line]
        top_indices = set(non_empty_indices[:margin_lines])
        bottom_indices = set(non_empty_indices[-margin_lines:])
        page_edges.append((top_indices, bottom_indices))

        seen_top: set[str] = set()
        for idx in top_indices:
            sig = _normalize_digits_for_header_check(lines[idx])
            if sig and sig not in seen_top:
                top_counter[sig] += 1
                seen_top.add(sig)

        seen_bottom: set[str] = set()
        for idx in bottom_indices:
            sig = _normalize_digits_for_header_check(lines[idx])
            if sig and sig not in seen_bottom:
                bottom_counter[sig] += 1
                seen_bottom.add(sig)

    threshold = max(2, int(len(split_pages) * 0.6 + 0.9999))
    repeating_top = {sig for sig, cnt in top_counter.items() if cnt >= threshold}
    repeating_bottom = {sig for sig, cnt in bottom_counter.items() if cnt >= threshold}

    cleaned_pages: List[str] = []
    for lines, (top_indices, bottom_indices) in zip(split_pages, page_edges):
        kept_lines: List[str] = []
        for idx, line in enumerate(lines):
            if not line:
                kept_lines.append("")
                continue

            sig = _normalize_digits_for_header_check(line)
            is_top_noise = idx in top_indices and (
                sig in repeating_top or _is_page_number_line(line)
            )
            is_bottom_noise = idx in bottom_indices and (
                sig in repeating_bottom or _is_page_number_line(line)
            )
            if is_top_noise or is_bottom_noise:
                continue
            kept_lines.append(line)
        cleaned_pages.append("\n".join(kept_lines))

    return cleaned_pages


def _rejoin_soft_wrapped_lines(text: str) -> str:
    """PDF satır genişliğinden kaynaklanan yapay satır kırılmalarını birleştirir."""
    lines = text.split("\n")
    merged: List[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            merged.append("")
            continue

        if (
            merged
            and merged[-1]
            and not merged[-1].endswith((".", "!", "?", ":", ";"))
            and not _STRUCTURAL_LINE_RE.match(stripped)
            and re.match(rf"^[{TR_LOWER}]", stripped)
        ):
            merged[-1] = f"{merged[-1]} {stripped}"
        else:
            merged.append(stripped)

    return "\n".join(merged)


def clean_contract_text(text: str, *, rejoin_wrapped_lines: bool = True) -> str:
    """Ham sözleşme metnini Türkçe karakterleri koruyarak normalize eder.

    İşlemler:
    1. Unicode NFC normalizasyonu (birleşik aksanlı Türkçe karakterleri düzeltir)
    2. Ligature (`ﬁ`, `ﬂ` vb.) ve görünmez/kontrol karakter temizliği
    3. Satır sonu tireleme (`söz-\\nleşme` -> `sözleşme`) düzeltmesi
    4. İsteğe bağlı yumuşak satır kırılmalarını paragraf içinde birleştirme
    5. Fazla boşluk ve ardışık boş satır sadeleştirmesi
    """
    if not text:
        return ""

    # Satır sonlarını normalize et
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # Unicode NFC: örn. "s\u0327" -> "ş", "I\u0307" -> "İ"
    cleaned = unicodedata.normalize("NFC", cleaned)

    # Ligature dönüşümü
    for ligature, replacement in _LIGATURE_MAP.items():
        if ligature in cleaned:
            cleaned = cleaned.replace(ligature, replacement)

    # Görünmez karakterler ve kontrol karakterleri
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)

    # Satır içi fazla boşlukları tek boşluğa indir (satır sonlarını koru)
    cleaned = "\n".join(_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n"))

    # Satır sonu tirelemelerini birleştir
    cleaned = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)

    # Yapay satır kırılmalarını birleştir
    if rejoin_wrapped_lines:
        cleaned = _rejoin_soft_wrapped_lines(cleaned)

    # 3 veya daha fazla ardışık satır sonunu 2 satır sonuna indir
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()
