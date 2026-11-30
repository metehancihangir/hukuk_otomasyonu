"""Faz 1 başlangıç NER (BIO), QA (SQuAD) ve Label Studio örnek veri üreticisi.

Span (karakter aralığı) tabanlı etiketlerden hatasız BIO token dizileri ve
karakter indeksli SQuAD QA kayıtları üretir, ardından doğrulayıcıdan geçirir.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from src.data_prep.validate_dataset import (
    load_ner_labels,
    validate_ner_dataset,
    validate_qa_dataset,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
ANNOTATED_DIR = ROOT_DIR / "data" / "annotated"
RAW_DIR = ROOT_DIR / "data" / "raw"

TOKEN_PATTERN = re.compile(r"%\d+(?:[.,]\d+)*|\w+(?:[./%'-]\w+)*|[.,;:!?()\[\]\"'%]")

# (id, contract_type, text, [(substring, entity_label), ...])
SAMPLE_NER_SPECS: List[Tuple[str, str, str, List[Tuple[str, str]]]] = [
    (
        "kira_ner_01",
        "kira",
        "Kiraya Veren Ahmet Yılmaz ile Kiracı Mehmet Kaya arasında 01.01.2026 tarihinde 1 yıl süreli sözleşme imzalanmıştır.",
        [
            ("Ahmet Yılmaz", "TARAF"),
            ("Mehmet Kaya", "TARAF"),
            ("01.01.2026", "TARIH"),
            ("1 yıl", "SURE"),
        ],
    ),
    (
        "kira_ner_02",
        "kira",
        "Aylık kira bedeli 25.000 TL olup her ayın 5. günü ödenecek ve depozito 50.000 TL olarak yatırılacaktır.",
        [
            ("25.000 TL", "TUTAR"),
            ("50.000 TL", "TUTAR"),
        ],
    ),
    (
        "kira_ner_03",
        "kira",
        "Ödemenin gecikmesi halinde aylık %5 gecikme faizi uygulanır ve uyuşmazlıklarda İstanbul Anadolu Mahkemeleri yetkilidir.",
        [
            ("aylık %5 gecikme faizi", "CEZAI_SART"),
            ("İstanbul Anadolu Mahkemeleri", "YETKILI_MAHKEME"),
        ],
    ),
    (
        "kira_ner_04",
        "kira",
        "Ödemenin 5 gün gecikmesi halinde tüm yılın kirası muaccel hale gelir ve Kiraya Veren tek taraflı olarak belirleyeceği oran ile artış yapar.",
        [
            ("5 gün", "SURE"),
            ("tüm yılın kirası muaccel hale gelir", "RISKLI_IFADE"),
            ("tek taraflı olarak belirleyeceği", "RISKLI_IFADE"),
        ],
    ),
    (
        "kira_ner_05",
        "kira",
        "Kiracı taşınmazı üçüncü kişilere devretmeyecektir ve tahliye tarihinden 15 gün önce yazılı bildirim yapacaktır.",
        [
            ("üçüncü kişilere devretmeyecektir", "YUKUMLULUK"),
            ("15 gün", "SURE"),
        ],
    ),
    (
        "nda_ner_01",
        "nda",
        "Alfa Yazılım A.Ş. ile Beta Danışmanlık Ltd. Şti. arasında 10.02.2026 tarihinde imzalanan gizlilik yükümlülüğü 3 yıl devam eder.",
        [
            ("Alfa Yazılım A.Ş.", "TARAF"),
            ("Beta Danışmanlık Ltd. Şti.", "TARAF"),
            ("10.02.2026", "TARIH"),
            ("3 yıl", "SURE"),
        ],
    ),
    (
        "nda_ner_02",
        "nda",
        "Bilgi Alan gizli bilgileri üçüncü kişilere ifşa etmeyecektir ve ihlal halinde 150.000 TL cezai şart ödeyecektir.",
        [
            ("üçüncü kişilere ifşa etmeyecektir", "YUKUMLULUK"),
            ("150.000 TL cezai şart", "CEZAI_SART"),
        ],
    ),
    (
        "nda_ner_03",
        "nda",
        "Bilgi Alan kusuru bulunmasa dahi sınırsız tazmin sorumluluğu taşır ve uyuşmazlıklarda ISTAC Tahkim Merkezi yetkilidir.",
        [
            ("kusuru bulunmasa dahi sınırsız tazmin sorumluluğu", "RISKLI_IFADE"),
            ("ISTAC Tahkim Merkezi", "YETKILI_MAHKEME"),
        ],
    ),
]

# (doc_id, title, context, [(qa_id, question, answer_text), ...])
SAMPLE_QA_SPECS: List[Tuple[str, str, str, List[Tuple[str, str, str]]]] = [
    (
        "kira_qa_doc_01",
        "Konut Kira Sözleşmesi - Örnek 01",
        (
            "Aylık net kira bedeli 25.000 TL olup her ayın en geç 5. günü ödenecektir. "
            "Kiracı 50.000 TL tutarında depozito yatıracaktır. İşbu sözleşme 01.01.2026 "
            "tarihinde başlamak üzere 1 yıl süre ile geçerlidir. Kiracı 15 gün önce yazılı "
            "bildirimde bulunarak sözleşmeyi feshedebilir. Uyuşmazlıklarda İstanbul Anadolu "
            "Mahkemeleri ve İcra Daireleri yetkilidir."
        ),
        [
            ("kira_qa_01", "Aylık kira bedeli ne kadardır?", "25.000 TL"),
            ("kira_qa_02", "Depozito tutarı nedir?", "50.000 TL"),
            ("kira_qa_03", "Sözleşme başlangıç tarihi nedir?", "01.01.2026"),
            ("kira_qa_04", "Fesih bildirim süresi kaç gündür?", "15 gün"),
            (
                "kira_qa_05",
                "Uyuşmazlıklarda yetkili mahkeme neresidir?",
                "İstanbul Anadolu Mahkemeleri ve İcra Daireleri",
            ),
        ],
    ),
    (
        "nda_qa_doc_01",
        "Gizlilik Sözleşmesi (NDA) - Örnek 01",
        (
            "İşbu Gizlilik Sözleşmesi Alfa Yazılım A.Ş. ile Beta Danışmanlık Ltd. Şti. "
            "arasında 10.02.2026 tarihinde akdedilmiştir. Gizlilik yükümlülüğü sözleşmenin "
            "sona ermesinden itibaren 3 yıl süreyle devam eder. Sözleşme bitiminde tüm kopyalar "
            "15 gün içinde iade veya imha edilecektir. İhlal halinde 150.000 TL cezai şart "
            "uygulanacaktır. Uyuşmazlıklarda İstanbul Çağlayan Mahkemeleri yetkilidir."
        ),
        [
            ("nda_qa_01", "Sözleşme hangi tarihte akdedilmiştir?", "10.02.2026"),
            ("nda_qa_02", "Gizlilik yükümlülüğü kaç yıl devam eder?", "3 yıl"),
            ("nda_qa_03", "Gizli belgeler kaç gün içinde iade veya imha edilmelidir?", "15 gün"),
            ("nda_qa_04", "İhlal halinde cezai şart tutarı nedir?", "150.000 TL"),
            (
                "nda_qa_05",
                "Yetkili mahkeme neresidir?",
                "İstanbul Çağlayan Mahkemeleri",
            ),
        ],
    ),
]


def _tokenize_with_spans(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_PATTERN.finditer(text)]


def _spans_to_bio(
    text: str,
    entity_specs: List[Tuple[str, str]],
) -> Tuple[List[str], List[str]]:
    token_spans = _tokenize_with_spans(text)
    tokens = [tok for tok, _, _ in token_spans]
    tags = ["O"] * len(tokens)

    char_ranges: List[Tuple[int, int, str]] = []
    search_from = 0
    for substring, label in entity_specs:
        start = text.find(substring, search_from)
        if start == -1:
            start = text.find(substring)
        if start == -1:
            raise ValueError(f"Alt metin bulunamadı: {substring!r} in {text!r}")
        end = start + len(substring)
        char_ranges.append((start, end, label))
        search_from = end

    for ent_start, ent_end, label in char_ranges:
        started = False
        for idx, (_, tok_start, tok_end) in enumerate(token_spans):
            # Token ile varlık aralığı kesişiyorsa etiketle
            if tok_end > ent_start and tok_start < ent_end:
                tags[idx] = f"B-{label}" if not started else f"I-{label}"
                started = True

    return tokens, tags


def build_ner_records() -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for rec_id, contract_type, text, specs in SAMPLE_NER_SPECS:
        tokens, tags = _spans_to_bio(text, specs)
        records.append(
            {
                "id": rec_id,
                "contract_type": contract_type,
                "text": text,
                "tokens": tokens,
                "ner_tags": tags,
            }
        )
    return records


def build_squad_payload() -> Dict[str, object]:
    data = []
    for doc_id, title, context, qa_items in SAMPLE_QA_SPECS:
        qas = []
        for qa_id, question, answer_text in qa_items:
            start = context.find(answer_text)
            if start == -1:
                raise ValueError(f"QA cevabı context içinde bulunamadı: {answer_text!r}")
            qas.append(
                {
                    "id": qa_id,
                    "question": question,
                    "is_impossible": False,
                    "answers": [{"text": answer_text, "answer_start": start}],
                }
            )
        data.append({"id": doc_id, "title": title, "paragraphs": [{"context": context, "qas": qas}]})
    return {"version": "1.0.0", "data": data}


def build_label_studio_tasks() -> List[Dict[str, object]]:
    tasks = []
    for idx, txt_path in enumerate(sorted(RAW_DIR.glob("*.txt")), start=1):
        tasks.append(
            {
                "id": idx,
                "data": {
                    "filename": txt_path.name,
                    "contract_type": "kira" if txt_path.name.startswith("kira") else "nda",
                    "text": txt_path.read_text(encoding="utf-8"),
                },
            }
        )
    return tasks


def main() -> None:
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    valid_labels = load_ner_labels(ANNOTATED_DIR / "ner_schema.json")

    ner_records = build_ner_records()
    ner_report = validate_ner_dataset(ner_records, valid_labels)
    if not ner_report.is_valid:
        raise RuntimeError(f"NER doğrulama hatası: {ner_report.errors}")

    squad_payload = build_squad_payload()
    qa_report = validate_qa_dataset(squad_payload)
    if not qa_report.is_valid:
        raise RuntimeError(f"QA doğrulama hatası: {qa_report.errors}")

    ls_tasks = build_label_studio_tasks()

    (ANNOTATED_DIR / "sample_ner_bio.json").write_text(
        json.dumps(ner_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (ANNOTATED_DIR / "sample_qa_squad.json").write_text(
        json.dumps(squad_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (ANNOTATED_DIR / "label_studio_tasks.json").write_text(
        json.dumps(ls_tasks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Üretildi ve doğrulandı: {ner_report.total_records} NER kaydı, "
        f"{qa_report.total_records} QA kaydı, {len(ls_tasks)} Label Studio görevi."
    )


if __name__ == "__main__":
    main()
