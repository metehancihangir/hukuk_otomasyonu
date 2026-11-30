"""Türkçe sözleşmeler için regex + kural tabanlı madde segmentasyonu.

Desteklenen madde başlığı biçimleri:
- `MADDE 1 - TARAFLAR`, `Madde 2: Konu`, `MADDE 3. ÖDEME`, `MADDE 4 – SÜRE`
- `MADDE 1` (başlık bir sonraki satırda veya başlıksız)
- `1. MADDE - TARAFLAR`, `2. Madde: Konu`
- `MADDE 3.1 - ALT HÜKÜM`, `GEÇİCİ MADDE 1 - ...`, `EK MADDE 1 - ...`
- `MADDE 1 - TARAFLAR: İşbu sözleşme...` (tek satırda başlık + metin)
- Yedek mod (belgede hiç "Madde" başlığı yoksa): `1. TARAFLAR`, `2. KONU`, `1) BEDEL`
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

from src.parser.models import Clause
from src.parser.text_cleaner import TR_ALPHA, TR_LOWER, TR_UPPER, turkish_lower

# "Madde 3 uyarınca...", "Madde 5 gereğince..." gibi atıfları başlık sanmamak için
_BODY_REFERENCE_STARTERS = (
    "uyarınca",
    "gereğince",
    "kapsamında",
    "hükümleri",
    "hükmü",
    "ile",
    "ve",
    "veya",
    "içinde",
    "dışında",
    "altında",
    "doğrultusunda",
    "çerçevesinde",
    "maddesi",
)

# Form A: [GEÇİCİ|EK] MADDE 1[.2] [-–—:.] [Başlık]
_MADDE_PREFIX_RE = re.compile(
    r"^(?:(?P<kind>GEÇİCİ|GECICI|EK)\s+)?"
    r"(?P<kw>MADDE)\s+"
    r"(?P<num>\d+(?:\.\d+)*)"
    r"(?!['’])"
    r"(?:"
    r"\s*(?P<sep>[-–—:.])\s*(?P<rest_sep>.*)"
    r"|"
    r"(?:\s+(?P<rest_space>\S.*))?"
    r")$",
    re.IGNORECASE,
)

# Form B: 1[.2]. [GEÇİCİ|EK] MADDE [-–—:.] [Başlık]
_NUMBER_FIRST_MADDE_RE = re.compile(
    r"^(?P<num>\d+(?:\.\d+)*)\.\s*"
    r"(?:(?P<kind>GEÇİCİ|GECICI|EK)\s+)?"
    r"(?P<kw>MADDE)"
    r"(?!['’])"
    r"(?:"
    r"\s*(?P<sep>[-–—:.])\s*(?P<rest_sep>.*)"
    r"|"
    r"(?:\s+(?P<rest_space>\S.*))?"
    r")$",
    re.IGNORECASE,
)

# Yedek form (belgede hiç MADDE kelimesi geçmiyorsa): "1. TARAFLAR" / "2 - KONU" / "3) SÜRE"
_NUMBERED_HEADING_RE = re.compile(
    rf"^(?P<num>\d+(?:\.\d+)*)\s*(?P<sep>[.\)\-–—:])\s*(?P<rest>[{TR_UPPER}].*)$"
)


@dataclass
class _HeadingMatch:
    line_index: int
    madde_no: str
    baslik: str
    inline_body: str
    consumed_next_line: bool = False


def _format_madde_no(kind: str | None, num: str) -> str:
    if not kind:
        return num
    upper_kind = kind.upper()
    if upper_kind in {"GEÇİCİ", "GECICI"}:
        return f"GEÇİCİ {num}"
    return f"{upper_kind} {num}"


def _looks_like_body_reference(rest: str) -> bool:
    """'Madde 3 uyarınca...' gibi metin içi atıfları ayırt eder."""
    stripped = rest.strip()
    if not stripped:
        return False
    first_word = turkish_lower(re.split(r"[\s,;.:]+", stripped, maxsplit=1)[0])
    if first_word in _BODY_REFERENCE_STARTERS:
        return True
    if re.match(rf"^[{TR_LOWER}]", stripped):
        return True
    return False


def _split_heading_and_inline_body(rest: str) -> Tuple[str, str]:
    """Satırdaki başlık ile varsa aynı satırdaki madde gövdesini ayırır."""
    cleaned = rest.strip().strip("-–—:").strip()
    if not cleaned:
        return "", ""

    # "TARAFLAR: İşbu sözleşme..." biçimi
    if ":" in cleaned:
        left, right = cleaned.split(":", 1)
        left_s = left.strip()
        right_s = right.strip()
        if left_s and right_s and len(left_s) <= 90 and not re.search(r"[.!?]", left_s):
            return left_s, right_s

    # Çok uzun veya birden fazla cümle içeren metin başlık değil doğrudan gövdedir
    if len(cleaned) > 100 or (cleaned.endswith(".") and len(cleaned.split()) > 8):
        return "", cleaned

    return cleaned, ""


def _is_standalone_title_candidate(line: str) -> bool:
    """`MADDE 1` satırının hemen altındaki satırın başlık adayı olup olmadığını kontrol eder."""
    stripped = line.strip()
    if not stripped or len(stripped) > 85:
        return False
    if _match_explicit_madde(stripped) is not None:
        return False
    if stripped.endswith((".", ";", "!", "?")):
        return False
    # "Kiraya Veren: ..." gibi alan satırları başlık değildir
    if ":" in stripped:
        return False
    return bool(re.match(rf"^[{TR_UPPER}]", stripped))


def _match_explicit_madde(line: str) -> Tuple[str, str, str] | None:
    """Satır açık bir MADDE başlığıysa `(madde_no, baslik, inline_body)` döndürür."""
    stripped = line.strip()
    if not stripped:
        return None

    match = _MADDE_PREFIX_RE.match(stripped) or _NUMBER_FIRST_MADDE_RE.match(stripped)
    if not match:
        return None

    kind = match.group("kind")
    num = match.group("num")
    sep = match.group("sep")
    rest = (match.group("rest_sep") if sep else match.group("rest_space")) or ""
    rest = rest.strip()

    # Ayırıcı yoksa (örn. "Madde 3 uyarınca kiracı...") metin içi atıf kontrolü yap
    if not sep and rest:
        if _looks_like_body_reference(rest):
            return None
        # Küçük harfli "Madde 3 ..." satırı ayırıcısız uzun cümleyse başlık sayma
        if match.group("kw") != "MADDE" and len(rest) > 70:
            return None

    # Nokta ayırıcı varsa "Madde 3. fıkra gereği..." gibi atıfları ele
    if sep == "." and rest and _looks_like_body_reference(rest):
        return None

    baslik, inline_body = _split_heading_and_inline_body(rest)
    return _format_madde_no(kind, num), baslik, inline_body


def _match_numbered_fallback_heading(line: str) -> Tuple[str, str, str] | None:
    """'MADDE' içermeyen sözleşmeler için `1. TARAFLAR` biçimli başlık yakalar."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return None

    match = _NUMBERED_HEADING_RE.match(stripped)
    if not match:
        return None

    num = match.group("num")
    rest = match.group("rest").strip()
    if not rest:
        return None

    baslik, inline_body = _split_heading_and_inline_body(rest)
    if not baslik:
        return None

    # Yedek modda sahte pozitifleri önlemek için başlık ya çoğunlukla BÜYÜK HARF ya da kısa olmalı
    alpha_chars = [ch for ch in baslik if re.match(rf"[{TR_ALPHA}]", ch)]
    if not alpha_chars:
        return None
    upper_ratio = sum(1 for ch in alpha_chars if ch == ch.upper()) / len(alpha_chars)
    word_count = len(baslik.split())

    if upper_ratio >= 0.7 or (word_count <= 6 and not baslik.endswith(".")):
        return num, baslik, inline_body
    return None


def _compute_line_offsets(lines: List[str]) -> List[int]:
    """Her satırın tam metindeki başlangıç karakter indeksini hesaplar."""
    offsets: List[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1  # '\n'
    return offsets


def _find_headings(lines: List[str]) -> List[_HeadingMatch]:
    """Belgedeki madde başlıklarını sırasıyla bulur."""
    explicit_matches: List[_HeadingMatch] = []
    idx = 0
    while idx < len(lines):
        parsed = _match_explicit_madde(lines[idx])
        if parsed is not None:
            madde_no, baslik, inline_body = parsed
            consumed_next = False
            if not baslik and not inline_body and idx + 1 < len(lines):
                # Boş olmayan bir sonraki satır başlık adayı mı?
                if _is_standalone_title_candidate(lines[idx + 1]):
                    baslik = lines[idx + 1].strip()
                    consumed_next = True
            explicit_matches.append(
                _HeadingMatch(
                    line_index=idx,
                    madde_no=madde_no,
                    baslik=baslik,
                    inline_body=inline_body,
                    consumed_next_line=consumed_next,
                )
            )
            idx += 2 if consumed_next else 1
            continue
        idx += 1

    if explicit_matches:
        return explicit_matches

    # Açık "MADDE" başlığı bulunamadıysa numaralı başlık (1. TARAFLAR, 2. KONU) yedeğini dene
    numbered_matches: List[_HeadingMatch] = []
    for line_idx, line in enumerate(lines):
        parsed = _match_numbered_fallback_heading(line)
        if parsed is not None:
            madde_no, baslik, inline_body = parsed
            numbered_matches.append(
                _HeadingMatch(
                    line_index=line_idx,
                    madde_no=madde_no,
                    baslik=baslik,
                    inline_body=inline_body,
                )
            )

    if len(numbered_matches) >= 2:
        return numbered_matches
    return []


def extract_title_and_preamble(lines: List[str], first_heading_line: int) -> Tuple[str, str]:
    """İlk maddeden önceki başlık ve giriş (önsöz) metnini ayırır."""
    header_lines = [line.strip() for line in lines[:first_heading_line] if line.strip()]
    if not header_lines:
        return "", ""
    title = header_lines[0]
    preamble = "\n".join(header_lines[1:]).strip()
    return title, preamble


def segment_clauses(
    text: str,
    *,
    fallback_single_clause: bool = True,
) -> Tuple[str, str, List[Clause]]:
    """Temizlenmiş sözleşme metnini başlık, önsöz ve maddelere böler.

    Args:
        text: Temizlenmiş Türkçe sözleşme metni.
        fallback_single_clause: Hiç madde başlığı bulunamazsa tüm metni tek
            madde (`madde_no="1"`) olarak döndürür.

    Returns:
        `(title, preamble, clauses)` üçlüsü.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return "", "", []

    lines = normalized.split("\n")
    line_offsets = _compute_line_offsets(lines)
    headings = _find_headings(lines)

    if not headings:
        if not fallback_single_clause:
            return "", normalized, []
        return (
            "",
            "",
            [
                Clause(
                    madde_no="1",
                    baslik="",
                    metin=normalized,
                    char_start=0,
                    char_end=len(normalized),
                )
            ],
        )

    title, preamble = extract_title_and_preamble(lines, headings[0].line_index)
    clauses: List[Clause] = []

    for i, heading in enumerate(headings):
        body_start_line = heading.line_index + (2 if heading.consumed_next_line else 1)
        body_end_line = headings[i + 1].line_index if i + 1 < len(headings) else len(lines)

        body_parts: List[str] = []
        if heading.inline_body:
            body_parts.append(heading.inline_body)
        body_slice = "\n".join(lines[body_start_line:body_end_line]).strip()
        if body_slice:
            body_parts.append(body_slice)
        body_text = "\n".join(body_parts).strip()

        char_start = line_offsets[heading.line_index]
        if i + 1 < len(headings):
            char_end = line_offsets[headings[i + 1].line_index]
            # Sondaki boşluk/yeni satırları kırp
            while char_end > char_start and normalized[char_end - 1].isspace():
                char_end -= 1
        else:
            char_end = len(normalized)

        clauses.append(
            Clause(
                madde_no=heading.madde_no,
                baslik=heading.baslik,
                metin=body_text,
                char_start=char_start,
                char_end=char_end,
            )
        )

    return title, preamble, clauses
