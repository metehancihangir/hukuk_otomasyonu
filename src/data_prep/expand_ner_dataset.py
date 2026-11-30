"""Faz 3 için çeşitlendirilmiş 40 sözleşmelik (20 Kira + 20 NDA) sentetik BIO veri üretici.

Her sözleşme ayrı bir `doc_id` ile etiketlenir; böylece `split_by_document`
belge düzeyinde sızıntısız (leakage-free) train/val/test bölmesi yapabilir.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.data_prep.build_sample_dataset import _spans_to_bio
from src.data_prep.validate_dataset import load_ner_labels, validate_ner_dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
ANNOTATED_DIR = ROOT_DIR / "data" / "annotated"
OUTPUT_PATH = ANNOTATED_DIR / "expanded_ner_bio.json"

LANDLORDS = [
    "Ahmet Yılmaz",
    "Fatma Demir",
    "Mustafa Çelik",
    "Zeynep Arslan",
    "Hüseyin Koç",
    "Ayşe Şahin",
    "Emre Aydın",
    "Elif Öztürk",
]
TENANTS = [
    "Mehmet Kaya",
    "Selin Yıldız",
    "Burak Aksoy",
    "Deniz Polat",
    "Caner Kurt",
    "Merve Özkan",
    "Oğuzhan Doğan",
    "Büşra Acar",
]
COMPANIES_A = [
    "Alfa Yazılım A.Ş.",
    "Kuzey Teknoloji Ltd. Şti.",
    "Marmara Bilişim A.Ş.",
    "Anadolu Savunma Sanayi A.Ş.",
    "Vega Veri Sistemleri Ltd. Şti.",
]
COMPANIES_B = [
    "Beta Danışmanlık Ltd. Şti.",
    "Yıldız Mühendislik A.Ş.",
    "Boğaziçi Finans Teknolojileri A.Ş.",
    "Ege Bulut Çözümleri Ltd. Şti.",
    "Atlas Lojistik A.Ş.",
]
DATES = [
    "01.01.2026",
    "15.02.2026",
    "01.03.2026",
    "10.04.2026",
    "01.05.2026",
    "20.06.2026",
    "01.09.2026",
    "15.10.2026",
]
RENTS = ["18.500 TL", "22.000 TL", "25.000 TL", "32.000 TL", "40.000 TL", "55.000 TL"]
DEPOSITS = ["37.000 TL", "44.000 TL", "50.000 TL", "75.000 TL", "120.000 TL", "150.000 TL"]
PENALTIES = [
    "aylık %5 gecikme faizi",
    "günlük binde iki gecikme cezası",
    "100.000 TL cezai şart",
    "250.000 TL tutarında cezai şart",
    "50.000 ABD Doları cezai şart",
]
COURTS = [
    "İstanbul Anadolu Mahkemeleri ve İcra Daireleri",
    "İstanbul Çağlayan Mahkemeleri",
    "Ankara Mahkemeleri ve İcra Daireleri",
    "İzmir Mahkemeleri",
    "Bursa Mahkemeleri ve İcra Daireleri",
    "ISTAC Tahkim Merkezi",
]
DURATIONS = ["1 yıl", "2 yıl", "3 yıl", "5 yıl", "12 ay", "24 ay"]
NOTICE_PERIODS = ["15 gün", "30 gün", "45 gün", "60 gün"]


def _build_kira_clauses(
    idx: int, rng: random.Random
) -> List[Tuple[str, str, str, List[Tuple[str, str]]]]:
    doc_id = f"kira_syn_{idx:03d}"
    landlord = rng.choice(LANDLORDS)
    tenant = rng.choice([t for t in TENANTS if t != landlord])
    start_date = rng.choice(DATES)
    duration = rng.choice(DURATIONS[:4])
    rent = rng.choice(RENTS)
    deposit = rng.choice(DEPOSITS)
    notice = rng.choice(NOTICE_PERIODS)
    penalty = rng.choice(PENALTIES[:3])
    court = rng.choice(COURTS[:5])

    clauses: List[Tuple[str, str, List[Tuple[str, str]]]] = [
        (
            f"{doc_id}_m1",
            f"Kiraya Veren {landlord} ile Kiracı {tenant} arasında {start_date} tarihinde {duration} süreli kira sözleşmesi akdedilmiştir.",
            [(landlord, "TARAF"), (tenant, "TARAF"), (start_date, "TARIH"), (duration, "SURE")],
        ),
        (
            f"{doc_id}_m2",
            f"Aylık net kira bedeli {rent} olup kiracı sözleşme başlangıcında {deposit} güvence bedeli yatıracaktır.",
            [(rent, "TUTAR"), (deposit, "TUTAR")],
        ),
        (
            f"{doc_id}_m3",
            f"Kiracı taşınmazı üçüncü kişilere devretmeyecektir ve tahliyeden {notice} önce yazılı bildirim yapacaktır.",
            [("üçüncü kişilere devretmeyecektir", "YUKUMLULUK"), (notice, "SURE")],
        ),
        (
            f"{doc_id}_m4",
            f"Kira ödemesinin gecikmesi halinde {penalty} uygulanacak olup uyuşmazlıklarda {court} yetkilidir.",
            [(penalty, "CEZAI_SART"), (court, "YETKILI_MAHKEME")],
        ),
    ]

    if idx % 2 == 0:
        clauses.append(
            (
                f"{doc_id}_m5",
                "Ödemenin gecikmesi halinde tüm yılın kirası muaccel hale gelir ve Kiraya Veren tek taraflı olarak belirleyeceği oranda artış yapar.",
                [
                    ("tüm yılın kirası muaccel hale gelir", "RISKLI_IFADE"),
                    ("tek taraflı olarak belirleyeceği", "RISKLI_IFADE"),
                ],
            )
        )
    else:
        clauses.append(
            (
                f"{doc_id}_m5",
                "Kira artış oranı TÜFE on iki aylık ortalamalara göre değişim oranını geçmemek üzere uygulanır ve taşınmaz hasarsız teslim edilir.",
                [("hasarsız teslim edilir", "YUKUMLULUK")],
            )
        )
    return [(doc_id, cid, text, spans) for cid, text, spans in clauses]


def _build_nda_clauses(idx: int, rng: random.Random) -> List[Tuple[str, str, str, List[Tuple[str, str]]]]:
    doc_id = f"nda_syn_{idx:03d}"
    party_a = rng.choice(COMPANIES_A)
    party_b = rng.choice(COMPANIES_B)
    start_date = rng.choice(DATES)
    duration = rng.choice(DURATIONS[1:4])
    return_days = rng.choice(NOTICE_PERIODS[:2])
    penalty = rng.choice(PENALTIES[2:])
    court = rng.choice(COURTS)

    clauses: List[Tuple[str, str, List[Tuple[str, str]]]] = [
        (
            f"{doc_id}_m1",
            f"İşbu Gizlilik Sözleşmesi {party_a} ile {party_b} arasında {start_date} tarihinde yürürlüğe girmiştir.",
            [(party_a, "TARAF"), (party_b, "TARAF"), (start_date, "TARIH")],
        ),
        (
            f"{doc_id}_m2",
            f"Bilgi Alan kendisine paylaşılan ticari sırları üçüncü kişilere ifşa etmeyecektir ve gizlilik yükümlülüğü {duration} devam eder.",
            [("üçüncü kişilere ifşa etmeyecektir", "YUKUMLULUK"), (duration, "SURE")],
        ),
        (
            f"{doc_id}_m3",
            f"Sözleşme sona erdiğinde tüm gizli belgeler {return_days} içinde iade veya imha edilecektir.",
            [(return_days, "SURE"), ("iade veya imha edilecektir", "YUKUMLULUK")],
        ),
        (
            f"{doc_id}_m4",
            f"Gizlilik ihlali durumunda {penalty} ödenir ve uyuşmazlıklarda {court} yetkilidir.",
            [(penalty, "CEZAI_SART"), (court, "YETKILI_MAHKEME")],
        ),
    ]

    if idx % 2 == 0:
        clauses.append(
            (
                f"{doc_id}_m5",
                "Bilgi Alan kusuru bulunmasa dahi sınırsız tazmin sorumluluğu taşır ve Bilgi Veren hiçbir gerekçe göstermeksizin tek taraflı feshedebilir.",
                [
                    ("kusuru bulunmasa dahi sınırsız tazmin sorumluluğu", "RISKLI_IFADE"),
                    ("hiçbir gerekçe göstermeksizin tek taraflı feshedebilir", "RISKLI_IFADE"),
                ],
            )
        )
    else:
        clauses.append(
            (
                f"{doc_id}_m5",
                "Kamuya mal olmuş bilgiler ve mahkeme kararı ile açıklanan veriler gizlilik kapsamı dışındadır.",
                [("mahkeme kararı ile açıklanan veriler", "YUKUMLULUK")],
            )
        )
    return [(doc_id, cid, text, spans) for cid, text, spans in clauses]


def generate_expanded_ner_dataset(
    *,
    num_kira: int = 20,
    num_nda: int = 20,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Belge gruplu, doğrulanmış genişletilmiş NER BIO veri setini üretir."""
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []

    for i in range(1, num_kira + 1):
        for doc_id, cid, text, spans in _build_kira_clauses(i, rng):
            tokens, tags = _spans_to_bio(text, spans)
            records.append(
                {
                    "id": cid,
                    "doc_id": doc_id,
                    "contract_type": "kira",
                    "text": text,
                    "tokens": tokens,
                    "ner_tags": tags,
                }
            )

    for i in range(1, num_nda + 1):
        for doc_id, cid, text, spans in _build_nda_clauses(i, rng):
            tokens, tags = _spans_to_bio(text, spans)
            records.append(
                {
                    "id": cid,
                    "doc_id": doc_id,
                    "contract_type": "nda",
                    "text": text,
                    "tokens": tokens,
                    "ner_tags": tags,
                }
            )

    return records


def main() -> None:
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    valid_labels = load_ner_labels(ANNOTATED_DIR / "ner_schema.json")
    records = generate_expanded_ner_dataset()
    report = validate_ner_dataset(records, valid_labels)
    if not report.is_valid:
        raise RuntimeError(f"Genişletilmiş NER veri doğrulaması başarısız: {report.errors[:5]}")

    OUTPUT_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    doc_count = len({r["doc_id"] for r in records})
    print(f"Üretildi ve doğrulandı: {doc_count} sözleşme, {len(records)} madde/cümle -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
