"""Faz 1 NER (BIO) ve QA (SQuAD) etiketli veri seti doğrulayıcı.

Model eğitimine geçmeden önce etiket tutarsızlıklarını, geçersiz BIO
geçişlerini ve yanlış QA karakter indekslerini (answer_start) yakalar.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Set


@dataclass
class ValidationReport:
    """Veri seti doğrulama sonucu."""

    total_records: int = 0
    errors: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


def load_ner_labels(schema_path: Path) -> Set[str]:
    """`ner_schema.json` dosyasından geçerli BIO etiket kümesini okur."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return set(schema["bio_labels"])


def validate_ner_dataset(records: Iterable[dict], valid_labels: Set[str]) -> ValidationReport:
    """BIO formatındaki NER kayıtlarını doğrular.

    Beklenen kayıt yapısı:
        {"id": "...", "tokens": [...], "ner_tags": [...]}
    """
    report = ValidationReport()
    for idx, rec in enumerate(records):
        report.total_records += 1
        rec_id = rec.get("id", f"index:{idx}")
        tokens = rec.get("tokens")
        tags = rec.get("ner_tags")

        if not isinstance(tokens, list) or not isinstance(tags, list):
            report.errors.append(f"[{rec_id}] 'tokens' ve 'ner_tags' liste olmalıdır.")
            continue

        if len(tokens) != len(tags):
            report.errors.append(
                f"[{rec_id}] token ({len(tokens)}) ve etiket ({len(tags)}) sayısı eşit değil."
            )
            continue

        prev_tag = "O"
        for tok_idx, tag in enumerate(tags):
            if tag not in valid_labels:
                report.errors.append(f"[{rec_id}] token #{tok_idx}: bilinmeyen etiket '{tag}'.")
                prev_tag = tag
                continue

            if tag.startswith("I-"):
                entity_type = tag[2:]
                valid_prev = {f"B-{entity_type}", f"I-{entity_type}"}
                if prev_tag not in valid_prev:
                    report.errors.append(
                        f"[{rec_id}] token #{tok_idx}: geçersiz BIO geçişi '{prev_tag}' -> '{tag}'."
                    )
            prev_tag = tag

    return report


def validate_qa_dataset(squad_payload: dict) -> ValidationReport:
    """SQuAD benzeri QA JSON verisinde answer_start hizalamasını doğrular."""
    report = ValidationReport()
    data = squad_payload.get("data", [])
    if not isinstance(data, list):
        report.errors.append("'data' alanı liste olmalıdır.")
        return report

    for doc_idx, doc in enumerate(data):
        title = doc.get("title", f"doc:{doc_idx}")
        for para_idx, para in enumerate(doc.get("paragraphs", [])):
            context = para.get("context", "")
            for qa in para.get("qas", []):
                report.total_records += 1
                qa_id = qa.get("id", f"{title}:p{para_idx}")
                question = qa.get("question", "").strip()
                if not question:
                    report.errors.append(f"[{qa_id}] soru metni boş.")

                is_impossible = qa.get("is_impossible", False)
                answers = qa.get("answers", [])
                if not is_impossible and not answers:
                    report.errors.append(f"[{qa_id}] cevaplanabilir soruda 'answers' boş olamaz.")
                    continue

                for ans in answers:
                    text = ans.get("text", "")
                    start = ans.get("answer_start")
                    if not isinstance(start, int) or start < 0:
                        report.errors.append(f"[{qa_id}] geçersiz answer_start: {start!r}")
                        continue
                    extracted = context[start : start + len(text)]
                    if extracted != text:
                        report.errors.append(
                            f"[{qa_id}] metin hizalama hatası: beklenen '{text}', "
                            f"context[{start}:{start + len(text)}] = '{extracted}'"
                        )

    return report
