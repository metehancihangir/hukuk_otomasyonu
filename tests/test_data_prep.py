"""Faz 1 veri hazırlama, anonimleştirme ve şema doğrulama testleri."""

import json
from pathlib import Path

import yaml

from src.data_prep.anonymizer import anonymize_contract_text
from src.data_prep.build_sample_dataset import build_ner_records, build_squad_payload
from src.data_prep.validate_dataset import (
    load_ner_labels,
    validate_ner_dataset,
    validate_qa_dataset,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_anonymizer_masks_turkish_pii_consistently() -> None:
    sample = (
        "Kiracı: Ali Veli, TC: 10000000146, Tel: 0532 111 22 33, "
        "E-posta: ali.veli@example.com. Kira ödemesi TR12 0006 1005 1978 6457 8413 26 "
        "hesabına yapılacaktır. İade yine TR12 0006 1005 1978 6457 8413 26 hesabından yapılır. "
        "Vergi No: 1234567890."
    )
    res = anonymize_contract_text(sample, strict_tckn_checksum=True)

    assert "[TC_KIMLIK_1]" in res.anonymized_text
    assert "[TELEFON_1]" in res.anonymized_text
    assert "[EPOSTA_1]" in res.anonymized_text
    assert res.anonymized_text.count("[IBAN_1]") == 2
    assert "[VERGI_NO_1]" in res.anonymized_text
    assert "10000000146" not in res.anonymized_text
    assert "ali.veli@example.com" not in res.anonymized_text


def test_anonymizer_respects_strict_tckn_checksum() -> None:
    invalid_tckn = "12345678901"
    res = anonymize_contract_text(f"Sayı: {invalid_tckn}", strict_tckn_checksum=True)
    assert invalid_tckn in res.anonymized_text


def test_ner_validator_catches_invalid_bio_transition() -> None:
    valid_labels = load_ner_labels(ROOT_DIR / "data" / "annotated" / "ner_schema.json")
    bad_records = [
        {
            "id": "bad_1",
            "tokens": ["Ahmet", "Yılmaz"],
            "ner_tags": ["O", "I-TARAF"],
        }
    ]
    report = validate_ner_dataset(bad_records, valid_labels)
    assert not report.is_valid
    assert any("geçersiz BIO geçişi" in err for err in report.errors)


def test_qa_validator_catches_offset_mismatch() -> None:
    bad_squad = {
        "data": [
            {
                "title": "Test",
                "paragraphs": [
                    {
                        "context": "Aylık kira bedeli 25.000 TL olarak belirlenmiştir.",
                        "qas": [
                            {
                                "id": "q1",
                                "question": "Kira bedeli nedir?",
                                "answers": [{"text": "25.000 TL", "answer_start": 0}],
                            }
                        ],
                    }
                ],
            }
        ]
    }
    report = validate_qa_dataset(bad_squad)
    assert not report.is_valid


def test_generated_sample_datasets_and_rules_are_valid() -> None:
    valid_labels = load_ner_labels(ROOT_DIR / "data" / "annotated" / "ner_schema.json")

    ner_records = build_ner_records()
    ner_report = validate_ner_dataset(ner_records, valid_labels)
    assert ner_report.is_valid, ner_report.errors
    assert ner_report.total_records >= 8

    squad_payload = build_squad_payload()
    qa_report = validate_qa_dataset(squad_payload)
    assert qa_report.is_valid, qa_report.errors
    assert qa_report.total_records >= 10

    for yaml_file in ["kira_checklist.yaml", "nda_checklist.yaml"]:
        data = yaml.safe_load((ROOT_DIR / "data" / "rules" / yaml_file).read_text(encoding="utf-8"))
        assert len(data["required_clauses"]) >= 7
        assert len(data["risk_rules"]) >= 3

    qa_bank = yaml.safe_load(
        (ROOT_DIR / "data" / "annotated" / "qa_questions.yaml").read_text(encoding="utf-8")
    )
    assert len(qa_bank["kira"]) >= 10
    assert len(qa_bank["nda"]) >= 10

    # Diskteki JSON çıktılarının şemayla tutarlılığını kontrol et
    disk_ner = json.loads(
        (ROOT_DIR / "data" / "annotated" / "sample_ner_bio.json").read_text(encoding="utf-8")
    )
    assert validate_ner_dataset(disk_ner, valid_labels).is_valid
