"""Faz 3 Türkçe Hukuk NER veri yükleme, leakage-free bölme ve subword hizalama."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.data_prep.build_sample_dataset import _spans_to_bio

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "data" / "annotated" / "ner_schema.json"


def load_label_mappings(
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """`ner_schema.json` dosyasından BIO etiket listesini ve id sözlüklerini döndürür."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    labels: List[str] = list(schema["bio_labels"])
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for idx, label in enumerate(labels)}
    return labels, label2id, id2label


def resolve_doc_group(record: Dict[str, Any]) -> str:
    """Data leakage'ı önlemek için kaydın ait olduğu belge grubunu çıkarır."""
    for key in ("source_doc_id", "doc_id", "contract_id", "source_file"):
        if record.get(key):
            return str(record[key])
    rec_id = str(record.get("id", "unknown"))
    # Örn. "kira_ner_01" -> "kira_ner_01"; "kira01_m2" -> "kira01"
    if "_m" in rec_id:
        return rec_id.split("_m", 1)[0]
    return rec_id


def split_by_document(
    records: Sequence[Dict[str, Any]],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Kayıtları belge grubuna göre train / validation / test olarak böler.

    Aynı sözleşmeye ait cümle veya maddelerin farklı kümelere dağılmasını
    engelleyerek veri sızıntısını (data leakage) önler.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Bölme oranları toplamı 1.0 olmalıdır, gelen: {total_ratio:.4f}")

    if records and all(r.get("split") in {"train", "validation", "test"} for r in records):
        pre_splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}
        split_groups: Dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
        for rec in records:
            sp = str(rec["split"])
            grp = resolve_doc_group(rec)
            split_groups[sp].add(grp)
            if sp in {"validation", "test"} and rec.get("is_augmented"):
                continue
            pre_splits[sp].append(dict(rec))
        if (
            split_groups["train"].isdisjoint(split_groups["validation"])
            and split_groups["train"].isdisjoint(split_groups["test"])
            and split_groups["validation"].isdisjoint(split_groups["test"])
        ):
            return pre_splits

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[resolve_doc_group(rec)].append(dict(rec))

    groups = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)

    n_groups = len(groups)
    if n_groups == 0:
        return {"train": [], "validation": [], "test": []}

    if n_groups >= 3:
        n_train = max(1, round(n_groups * train_ratio))
        n_val = max(1, round(n_groups * val_ratio))
        if n_train + n_val >= n_groups:
            n_train = max(1, n_groups - 2)
            n_val = 1
        train_groups = groups[:n_train]
        val_groups = groups[n_train : n_train + n_val]
        test_groups = groups[n_train + n_val :]
    elif n_groups == 2:
        train_groups, val_groups, test_groups = [groups[0]], [groups[1]], []
    else:
        train_groups, val_groups, test_groups = [groups[0]], [], []

    def _collect(selected: Sequence[str], *, exclude_augmented: bool = False) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for g in selected:
            items = grouped[g]
            if exclude_augmented:
                originals = [rec for rec in items if not rec.get("is_augmented")]
                out.extend(originals if originals else items)
            else:
                out.extend(items)
        return out

    return {
        "train": _collect(train_groups, exclude_augmented=False),
        "validation": _collect(val_groups, exclude_augmented=True),
        "test": _collect(test_groups, exclude_augmented=True),
    }


def align_labels_with_tokens(
    word_ids: Sequence[int | None],
    word_label_ids: Sequence[int],
    *,
    label_all_tokens: bool = False,
) -> List[int]:
    """Kelime düzeyindeki etiketleri BERT alt-parça (subword) token'larına hizalar.

    Özel token'lar (`[CLS]`, `[SEP]`, padding -> `word_id=None`) için `-100`
    atanır; böylece CrossEntropyLoss bu pozisyonları yoksayar.
    """
    aligned: List[int] = []
    previous_word_id: int | None = None
    for word_id in word_ids:
        if word_id is None:
            aligned.append(-100)
        elif word_id != previous_word_id:
            aligned.append(word_label_ids[word_id])
        else:
            aligned.append(word_label_ids[word_id] if label_all_tokens else -100)
        previous_word_id = word_id
    return aligned


def tokenize_and_align_records(
    records: Sequence[Dict[str, Any]],
    tokenizer: Any,
    label2id: Dict[str, int],
    *,
    max_length: int = 512,
) -> List[Dict[str, Any]]:
    """BIO kayıt listesini `Trainer` için hazır token sözlüklerine çevirir."""
    if not records:
        return []

    tokens_batch = [rec["tokens"] for rec in records]
    encoded = tokenizer(
        tokens_batch,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )

    items: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        word_ids = encoded.word_ids(batch_index=idx)
        word_label_ids = [label2id[tag] for tag in rec["ner_tags"]]
        aligned_labels = align_labels_with_tokens(word_ids, word_label_ids)
        items.append(
            {
                "input_ids": encoded["input_ids"][idx],
                "attention_mask": encoded["attention_mask"][idx],
                "labels": aligned_labels,
            }
        )
    return items


def label_studio_to_bio(export_payload: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Label Studio JSON export çıktısını eğitim için BIO formatına dönüştürür."""
    bio_records: List[Dict[str, Any]] = []
    for item in export_payload:
        data = item.get("data", {})
        text = data.get("text", "")
        doc_id = data.get("filename") or f"ls_{item.get('id', len(bio_records) + 1)}"
        annotations = item.get("annotations") or []
        if not text or not annotations:
            continue

        # İlk tamamlanmış annotation sonucunu al
        results = annotations[0].get("result", [])
        spans: List[Tuple[int, int, str]] = []
        for res in results:
            val = res.get("value", {})
            labels = val.get("labels") or []
            if not labels:
                continue
            start = val.get("start")
            end = val.get("end")
            if isinstance(start, int) and isinstance(end, int) and end > start:
                spans.append((start, end, str(labels[0])))

        spans.sort(key=lambda s: s[0])
        entity_specs = [(text[s:e], lbl) for s, e, lbl in spans]
        tokens, tags = _spans_to_bio(text, entity_specs)
        bio_records.append(
            {
                "id": f"ls_{item.get('id', len(bio_records) + 1)}",
                "doc_id": doc_id,
                "contract_type": data.get("contract_type", "unknown"),
                "text": text,
                "tokens": tokens,
                "ner_tags": tags,
            }
        )
    return bio_records
