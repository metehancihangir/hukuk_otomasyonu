"""KVKK uyumlu Türkçe sözleşme metni anonimleştirme modülü.

Gerçek sözleşmelerdeki kişisel verileri (T.C. Kimlik No, IBAN, telefon,
e-posta, MERSİS/Vergi No) belge içi tutarlı yer tutucularla değiştirir.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


def _is_valid_tckn(value: str) -> bool:
    """11 haneli T.C. Kimlik Numarası algoritma kontrolü."""
    if len(value) != 11 or not value.isdigit() or value[0] == "0":
        return False
    digits = [int(ch) for ch in value]
    odd_sum = sum(digits[0:9:2])
    even_sum = sum(digits[1:8:2])
    digit_10 = ((odd_sum * 7) - even_sum) % 10
    digit_11 = sum(digits[:10]) % 10
    return digits[9] == digit_10 and digits[10] == digit_11


@dataclass(frozen=True)
class PIIPattern:
    """Anonimleştirilecek kişisel veri deseni."""

    label: str
    regex: re.Pattern[str]
    validator: str | None = None
    value_group: int = 0
    prefix_group: int | None = None


PII_PATTERNS: Tuple[PIIPattern, ...] = (
    # IBAN: TR + 24 rakam (arada boşluk olabilir)
    PIIPattern(
        label="IBAN",
        regex=re.compile(r"\bTR\d{2}(?:\s?\d{4}){5}\s?\d{2}\b", re.IGNORECASE),
    ),
    # E-posta adresi
    PIIPattern(
        label="EPOSTA",
        regex=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    # Türkiye telefon numaraları (+90 5xx..., (+090) 5xx..., 05xx..., 0212...)
    PIIPattern(
        label="TELEFON",
        regex=re.compile(
            r"(?<!\d)(?:\(\+?0?90\)|\+?0?90|0)\s*\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}(?!\d)"
        ),
    ),
    # MERSİS No (16 haneli)
    PIIPattern(
        label="MERSIS_NO",
        regex=re.compile(r"\b0\d{15}\b"),
    ),
    # T.C. Kimlik No (11 haneli, ilk hane 0 olamaz)
    PIIPattern(
        label="TC_KIMLIK",
        regex=re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)"),
        validator="tckn",
    ),
    # Etiketli Vergi No (örn. "Vergi No: 1234567890", "VKN: 123 456 7890")
    PIIPattern(
        label="VERGI_NO",
        regex=re.compile(
            r"(\b(?:Vergi\s*(?:Kimlik)?\s*No|VKN)\s*[:.]?\s*)(\d{3}\s?\d{3}\s?\d{4}|\d{10})\b",
            re.IGNORECASE,
        ),
        value_group=2,
        prefix_group=1,
    ),
    # Sonekli Vergi No (örn. "325 004 9561 vergi numarası")
    PIIPattern(
        label="VERGI_NO",
        regex=re.compile(
            r"\b(\d{3}\s?\d{3}\s?\d{4}|\d{10})(?=\s+vergi\s+(?:numarası|no))",
            re.IGNORECASE,
        ),
        value_group=1,
    ),
)


@dataclass
class AnonymizationResult:
    """Anonimleştirme çıktısı ve belge içi eşleme tablosu."""

    anonymized_text: str
    replacements: Dict[str, str] = field(default_factory=dict)
    counts_by_label: Dict[str, int] = field(default_factory=dict)


def anonymize_contract_text(
    text: str,
    *,
    strict_tckn_checksum: bool = False,
) -> AnonymizationResult:
    """Verilen sözleşme metnindeki hassas kişisel verileri maskeler.

    Aynı belge içinde aynı hassas değer her zaman aynı yer tutucuya
    (örn. `[IBAN_1]`) dönüştürülür; böylece tutarlılık ve çelişki
    analizi bozulmaz.

    Args:
        text: Ham sözleşme metni.
        strict_tckn_checksum: True ise 11 haneli sayılarda TCKN sağlama
            algoritmasını zorunlu kılar.

    Returns:
        Anonimleştirilmiş metin ve istatistikleri içeren AnonymizationResult.
    """
    value_to_placeholder: Dict[str, str] = {}
    counts: Dict[str, int] = {}
    current_text = text

    for pattern in PII_PATTERNS:
        def _replace(match: re.Match[str], pat: PIIPattern = pattern) -> str:
            prefix = match.group(pat.prefix_group) if pat.prefix_group is not None else ""
            raw_value = match.group(pat.value_group)
            if pat.validator == "tckn" and strict_tckn_checksum and not _is_valid_tckn(raw_value):
                return match.group(0)

            normalized = re.sub(r"\s+", " ", raw_value).strip()
            if normalized not in value_to_placeholder:
                next_idx = counts.get(pat.label, 0) + 1
                counts[pat.label] = next_idx
                value_to_placeholder[normalized] = f"[{pat.label}_{next_idx}]"
            return f"{prefix}{value_to_placeholder[normalized]}"

        current_text = pattern.regex.sub(_replace, current_text)

    return AnonymizationResult(
        anonymized_text=current_text,
        replacements=value_to_placeholder,
        counts_by_label=counts,
    )


def anonymize_directory(input_dir: Path, output_dir: Path, *, strict_tckn: bool = False) -> List[Path]:
    """Klasördeki tüm `.txt` dosyalarını anonimleştirip hedef klasöre yazar."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written_files: List[Path] = []
    for txt_path in sorted(input_dir.glob("*.txt")):
        raw = txt_path.read_text(encoding="utf-8")
        result = anonymize_contract_text(raw, strict_tckn_checksum=strict_tckn)
        target = output_dir / txt_path.name
        target.write_text(result.anonymized_text, encoding="utf-8")
        written_files.append(target)
    return written_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Türkçe sözleşme KVKK anonimleştirme aracı")
    parser.add_argument("--input-dir", type=Path, required=True, help="Ham .txt sözleşme klasörü")
    parser.add_argument("--output-dir", type=Path, required=True, help="Çıktı klasörü")
    parser.add_argument(
        "--strict-tckn",
        action="store_true",
        help="11 haneli sayılarda T.C. Kimlik algoritma kontrolünü aç",
    )
    args = parser.parse_args()
    files = anonymize_directory(args.input_dir, args.output_dir, strict_tckn=args.strict_tckn)
    print(f"{len(files)} dosya anonimleştirildi -> {args.output_dir}")


if __name__ == "__main__":
    main()
