"""Faz 3 NER veri artırma (data augmentation) modülü.

Zayıf sınıfları (az örnekli entity türleri) hedefleyerek entity-swap
yöntemiyle `ner_schema.json` ile tam uyumlu yeni BIO kayıtları üretir.

Kullanım:
    python -m src.data_prep.augment_ner
    python -m src.data_prep.augment_ner --input data/annotated/expanded_ner_bio.json \
        --output data/annotated/augmented_ner_bio.json --min-count 60
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.data_prep.build_sample_dataset import TOKEN_PATTERN

DEFAULT_INPUT = (
    Path(__file__).resolve().parents[2] / "data" / "annotated" / "expanded_ner_bio.json"
)
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2] / "data" / "annotated" / "augmented_ner_bio.json"
)

# `data/annotated/ner_schema.json` içindeki 8 entity türü için alternatif ifadeler
_SWAP_POOL: Dict[str, List[str]] = {
    "RISKLI_IFADE": [
        "herhangi bir neden göstermeksizin",
        "tek taraflı olarak",
        "dilediği zaman",
        "önceden bildirim yapmaksızın",
        "koşulsuz olarak",
        "keyfi biçimde",
        "bildirimsiz şekilde",
        "makul süre tanımaksızın",
        "sebep göstermeksizin",
    ],
    "CEZAI_SART": [
        "aylık kira bedelinin üç katı cezai şart",
        "sözleşme bedelinin yüzde yirmisi oranında ceza",
        "10.000 TL cezai şart",
        "aylık 5.000 TL gecikme cezası",
        "toplam bedelin iki katı tutarında ceza",
        "50.000 TL sabit cezai şart",
    ],
    "TARAF": [
        "ABC Ticaret A.Ş.",
        "XYZ Danışmanlık Ltd. Şti.",
        "Güven İnşaat A.Ş.",
        "Yıldız Teknoloji Ltd.",
        "Kartal Hukuk Bürosu",
        "Mavi Deniz Turizm A.Ş.",
        "Ege Lojistik A.Ş.",
    ],
    "TARIH": [
        "01.01.2026",
        "15.03.2026",
        "30.06.2026",
        "01.09.2026",
        "12.11.2026",
        "20.12.2026",
    ],
    "SURE": [
        "24 ay",
        "36 ay",
        "1 yıl",
        "3 yıl",
        "6 ay",
        "18 ay",
        "2 yıl",
        "5 yıl",
    ],
    "TUTAR": [
        "15.000 TL",
        "25.000 TL",
        "50.000 TL",
        "100.000 TL",
        "7.500 TL",
        "200.000 TL",
        "35.000 TL",
    ],
    "YETKILI_MAHKEME": [
        "İstanbul Mahkemeleri ve İcra Daireleri",
        "Ankara Asliye Hukuk Mahkemesi",
        "İzmir Mahkemeleri ve İcra Daireleri",
        "Bursa Nöbetçi Mahkemeleri",
        "Ankara Tüketici Mahkemesi",
    ],
    "YUKUMLULUK": [
        "taşınmazı hasarsız ve eksiksiz teslim edecektir",
        "gizli bilgileri üçüncü kişilerle paylaşmayacaktır",
        "kira bedelini her ayın beşinci gününe kadar ödeyecektir",
        "tüm güvenlik önlemlerini eksiksiz alacaktır",
        "belgeleri iade yükümlülüğünü yerine getirecektir",
    ],
}


def _get_tags(record: Dict[str, Any]) -> List[str]:
    """Kayıttan BIO etiket listesini okur (`ner_tags` öncelikli, `labels` geriye dönük)."""
    tags = record.get("ner_tags")
    if tags is None:
        tags = record.get("labels", [])
    return list(tags)


def _extract_entities(record: Dict[str, Any]) -> Dict[str, List[Tuple[int, int, str]]]:
    """BIO token listesinden entity span'larını çıkarır.

    Returns:
        {entity_type: [(start_idx, end_idx, surface_text), ...]}
    """
    tokens: List[str] = record["tokens"]
    tags: List[str] = _get_tags(record)
    entities: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)

    i = 0
    while i < len(tags):
        if tags[i].startswith("B-"):
            etype = tags[i][2:]
            start = i
            i += 1
            while i < len(tags) and tags[i] == f"I-{etype}":
                i += 1
            surface = " ".join(tokens[start:i])
            entities[etype].append((start, i, surface))
        else:
            i += 1
    return dict(entities)


def _swap_entity_in_record(
    record: Dict[str, Any],
    etype: str,
    span: Tuple[int, int, str],
    new_surface: str,
    new_id: str,
    new_doc_id: str,
    source_doc_id: str,
) -> Dict[str, Any]:
    """Bir entity span'ını yeni surface text ile değiştirir ve BIO etiketlerini günceller."""
    tokens = list(record["tokens"])
    tags = _get_tags(record)
    start, end, _ = span

    new_tokens = TOKEN_PATTERN.findall(new_surface) or new_surface.split()
    new_tags = [f"B-{etype}"] + [f"I-{etype}"] * (len(new_tokens) - 1)

    tokens = tokens[:start] + new_tokens + tokens[end:]
    tags = tags[:start] + new_tags + tags[end:]

    return {
        "id": new_id,
        "doc_id": new_doc_id,
        "source_doc_id": source_doc_id,
        "is_augmented": True,
        "contract_type": record.get("contract_type", "unknown"),
        "text": " ".join(tokens),
        "tokens": tokens,
        "ner_tags": tags,
    }


def _count_entity_support(records: Sequence[Dict[str, Any]]) -> Counter:
    """Her entity türündeki başlangıç (B-) sayısını hesaplar."""
    counter: Counter = Counter()
    for rec in records:
        for lbl in _get_tags(rec):
            if lbl.startswith("B-"):
                counter[lbl[2:]] += 1
    return counter


def augment_dataset(
    records: Sequence[Dict[str, Any]],
    *,
    min_count: int = 60,
    target_types: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Entity-swap augmentasyonu uygular.

    Args:
        records: Orijinal BIO kayıt listesi.
        min_count: Bu sayının altındaki entity türleri hedeflenir.
        target_types: Verilirse sadece bu entity türleri artırılır.
        seed: Rastgelelik tohumu.

    Returns:
        (augmented_records, report) — tüm kayıtlar + istatistik raporu.
    """
    rng = random.Random(seed)
    base_records = [dict(r) for r in records]
    support_before = _count_entity_support(base_records)

    if target_types is not None:
        weak_types = {t for t in target_types if t in _SWAP_POOL}
    else:
        weak_types = {
            etype
            for etype, cnt in support_before.items()
            if cnt < min_count and etype in _SWAP_POOL
        }

    augmented: List[Dict[str, Any]] = []
    aug_counter: Counter = Counter()

    for idx, rec in enumerate(base_records):
        entities = _extract_entities(rec)
        orig_doc_id = str(rec.get("doc_id") or f"doc_{idx}")
        orig_id = str(rec.get("id") or f"{orig_doc_id}_{idx}")
        for etype in sorted(weak_types):
            if etype not in entities:
                continue
            for span in entities[etype]:
                pool = [s for s in _SWAP_POOL[etype] if s != span[2]]
                if not pool:
                    continue
                new_surface = rng.choice(pool)
                seq_no = aug_counter[etype]
                new_id = f"aug_{orig_id}_{etype.lower()}_{seq_no}"
                new_doc_id = f"aug_{orig_doc_id}_{etype.lower()}_{seq_no}"
                new_rec = _swap_entity_in_record(
                    rec, etype, span, new_surface, new_id, new_doc_id, orig_doc_id
                )
                augmented.append(new_rec)
                aug_counter[etype] += 1

    all_records = base_records + augmented
    support_after = _count_entity_support(all_records)

    report: Dict[str, Any] = {
        "original_count": len(base_records),
        "augmented_count": len(augmented),
        "total_count": len(all_records),
        "weak_types_targeted": sorted(weak_types),
        "entity_support_before": dict(support_before),
        "entity_support_after": dict(support_after),
        "augmented_per_type": dict(aug_counter),
    }
    return all_records, report


def main() -> None:
    parser = argparse.ArgumentParser(description="NER veri artırma (entity-swap)")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--min-count",
        type=int,
        default=60,
        help="Bu sayının altındaki entity türleri artırılır (varsayılan: 60).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = json.loads(args.input.read_text(encoding="utf-8"))
    augmented, report = augment_dataset(records, min_count=args.min_count, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(augmented, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[augment_ner] Orijinal: {report['original_count']} kayıt")
    print(f"[augment_ner] Üretilen: {report['augmented_count']} augmented kayıt")
    print(f"[augment_ner] Toplam  : {report['total_count']} kayıt -> {args.output}")
    print(f"[augment_ner] Hedef türler: {report['weak_types_targeted']}")
    print(f"[augment_ner] Sonrası dağılım: {report['entity_support_after']}")


if __name__ == "__main__":
    main()
