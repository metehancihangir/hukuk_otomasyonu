"""SQuAD veri yükleme, belge bazlı bölme, sliding-window tokenization ve logit çözümleme.

BERT'in 512 token sınırını aşan uzun sözleşmelerde `max_length` + `doc_stride`
kaydırmalı pencere (sliding window) stratejisini ve `start_logits`/`end_logits`
üzerinden karakter aralığı (`char_start`, `char_end`) geri çözümlemesini sağlar.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


@dataclass
class QAExample:
    """Tek bir SQuAD soru-cevap örneği."""

    id: str
    doc_id: str
    title: str
    context: str
    question: str
    answers_text: List[str]
    answers_start: List[int]
    is_impossible: bool = False
    split: str | None = None

    def to_hf_dict(self) -> Dict[str, Any]:
        """Hugging Face `datasets.Dataset` uyumlu SQuAD satır sözlüğüne çevirir."""
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "title": self.title,
            "context": self.context,
            "question": self.question,
            "answers": {
                "text": list(self.answers_text),
                "answer_start": list(self.answers_start),
            },
        }


def load_squad_examples(json_path: str | Path) -> List[QAExample]:
    """SQuAD v1.1/v2.0 biçimindeki JSON dosyasını düz `QAExample` listesine dönüştürür."""
    path = Path(json_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    examples: List[QAExample] = []

    for doc_idx, article in enumerate(payload.get("data", [])):
        doc_id = str(article.get("id") or f"doc_{doc_idx}")
        title = str(article.get("title") or doc_id)
        doc_split = article.get("split")
        for paragraph in article.get("paragraphs", []):
            context = str(paragraph.get("context", ""))
            for qa in paragraph.get("qas", []):
                answers = qa.get("answers", [])
                texts = [str(a["text"]) for a in answers]
                starts = [int(a["answer_start"]) for a in answers]
                is_impossible = bool(qa.get("is_impossible", len(texts) == 0))
                examples.append(
                    QAExample(
                        id=str(qa["id"]),
                        doc_id=doc_id,
                        title=title,
                        context=context,
                        question=str(qa["question"]).strip(),
                        answers_text=texts,
                        answers_start=starts,
                        is_impossible=is_impossible,
                        split=str(doc_split) if doc_split in {"train", "validation", "test"} else None,
                    )
                )
    return examples


def split_qa_examples_by_document(
    examples: Sequence[QAExample],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    stratify: bool = True,
) -> Tuple[List[QAExample], List[QAExample], List[QAExample]]:
    """Örnekleri aynı sözleşme hem train hem test'e düşmeyecek şekilde belge bazlı böler.

    `stratify=True` olduğunda belgeleri uzunluk/tür kovalarına (kısa/uzun + önek) göre
    tabakalı bölerek train/val/test kümelerinin her birinde dengeli dağılım sağlar.
    """
    if not examples:
        return [], [], []

    # Belgeler önceden sızıntısız `split` etiketi taşıyorsa (örn. sentetik -> train, gerçek -> val/test) doğrudan uygula
    if all(ex.split in {"train", "validation", "test"} for ex in examples):
        pre_tr = [ex for ex in examples if ex.split == "train"]
        pre_va = [ex for ex in examples if ex.split == "validation"]
        pre_te = [ex for ex in examples if ex.split == "test"]
        tr_d = {ex.doc_id for ex in pre_tr}
        va_d = {ex.doc_id for ex in pre_va}
        te_d = {ex.doc_id for ex in pre_te}
        if tr_d.isdisjoint(va_d) and tr_d.isdisjoint(te_d) and va_d.isdisjoint(te_d):
            return pre_tr, pre_va, pre_te

    by_doc: Dict[str, List[QAExample]] = defaultdict(list)
    for ex in examples:
        by_doc[ex.doc_id].append(ex)

    doc_ids = sorted(by_doc.keys())
    rng = random.Random(seed)

    n_docs = len(doc_ids)
    if n_docs == 1:
        return list(examples), [], []
    if n_docs == 2:
        rng.shuffle(doc_ids)
        return list(by_doc[doc_ids[0]]), list(by_doc[doc_ids[1]]), []

    def _split_group(group_docs: List[str]) -> Tuple[List[str], List[str], List[str]]:
        shuffled = list(group_docs)
        rng.shuffle(shuffled)
        m = len(shuffled)
        n_tr = max(1, int(round(m * train_ratio)))
        n_va = max(1, int(round(m * val_ratio)))
        if n_tr + n_va >= m:
            n_tr = max(1, m - 2)
            n_va = 1
        return shuffled[:n_tr], shuffled[n_tr : n_tr + n_va], shuffled[n_tr + n_va :]

    train_docs: set[str] = set()
    val_docs: set[str] = set()
    test_docs: set[str] = set()

    if stratify:
        buckets: Dict[Tuple[str, bool], List[str]] = defaultdict(list)
        for did in doc_ids:
            prefix = did.split("_", 1)[0] if "_" in did else "doc"
            is_long = any(len(ex.context) >= 2000 for ex in by_doc[did])
            buckets[(prefix, is_long)].append(did)

        if len(buckets) > 1 and all(len(b) >= 3 for b in buckets.values()):
            for b_key in sorted(buckets.keys()):
                tr_g, va_g, te_g = _split_group(buckets[b_key])
                train_docs.update(tr_g)
                val_docs.update(va_g)
                test_docs.update(te_g)
        else:
            tr_g, va_g, te_g = _split_group(doc_ids)
            train_docs.update(tr_g)
            val_docs.update(va_g)
            test_docs.update(te_g)
    else:
        tr_g, va_g, te_g = _split_group(doc_ids)
        train_docs.update(tr_g)
        val_docs.update(va_g)
        test_docs.update(te_g)

    train = [ex for ex in examples if ex.doc_id in train_docs]
    val = [ex for ex in examples if ex.doc_id in val_docs]
    test = [ex for ex in examples if ex.doc_id in test_docs]
    return train, val, test


def prepare_train_features(
    examples: Mapping[str, List[Any]],
    tokenizer: Any,
    *,
    max_length: int = 512,
    doc_stride: int = 128,
) -> Dict[str, List[Any]]:
    """Eğitim verisini kaydırmalı pencere (sliding window) ile tokenize edip token indekslerine hizalar."""
    questions = [q.strip() for q in examples["question"]]
    tokenized = tokenizer(
        questions,
        examples["context"],
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")

    start_positions: List[int] = []
    end_positions: List[int] = []

    cls_token_id = getattr(tokenizer, "cls_token_id", 0)

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][i]
        cls_index = input_ids.index(cls_token_id) if cls_token_id in input_ids else 0
        sequence_ids = tokenized.sequence_ids(i)

        sample_idx = sample_mapping[i]
        answers = examples["answers"][sample_idx]
        if not answers["answer_start"]:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        start_char = int(answers["answer_start"][0])
        end_char = start_char + len(answers["text"][0])

        # Bu pencerede context token'larının başladığı ve bittiği indeksleri bul
        token_start_index = 0
        while token_start_index < len(sequence_ids) and sequence_ids[token_start_index] != 1:
            token_start_index += 1

        token_end_index = len(input_ids) - 1
        while token_end_index >= 0 and sequence_ids[token_end_index] != 1:
            token_end_index -= 1

        if token_start_index > token_end_index:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        # Cevap bu pencerenin sınırları içinde değilse CLS token'ına işaret et
        if not (
            offsets[token_start_index][0] <= start_char
            and offsets[token_end_index][1] >= end_char
        ):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        ctx_start = token_start_index
        ctx_end = token_end_index

        while token_start_index <= ctx_end and offsets[token_start_index][0] <= start_char:
            token_start_index += 1
        start_positions.append(max(ctx_start, token_start_index - 1))

        while token_end_index >= ctx_start and offsets[token_end_index][1] >= end_char:
            token_end_index -= 1
        end_positions.append(min(ctx_end, token_end_index + 1))

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return dict(tokenized)


def prepare_validation_features(
    examples: Mapping[str, List[Any]],
    tokenizer: Any,
    *,
    max_length: int = 512,
    doc_stride: int = 128,
    padding: str | bool = "max_length",
) -> Dict[str, List[Any]]:
    """Doğrulama/çıkarım verisini sliding window + context offset haritasıyla hazırlar."""
    questions = [q.strip() for q in examples["question"]]
    tokenized = tokenizer(
        questions,
        examples["context"],
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=padding,
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    example_ids: List[str] = []

    for i in range(len(tokenized["input_ids"])):
        sequence_ids = tokenized.sequence_ids(i)
        sample_idx = sample_mapping[i]
        example_ids.append(str(examples["id"][sample_idx]))

        # Yalnızca context token'larının offset'lerini koru; soru/özel token'ları None yap
        tokenized["offset_mapping"][i] = [
            offset if sequence_ids[k] == 1 else None
            for k, offset in enumerate(tokenized["offset_mapping"][i])
        ]

    tokenized["example_id"] = example_ids
    return dict(tokenized)


def _softmax(scores: Sequence[float]) -> List[float]:
    if not scores:
        return []
    max_s = max(scores)
    exps = [math.exp(s - max_s) for s in scores]
    total = sum(exps)
    return [e / total for e in exps] if total > 0 else [0.0 for _ in scores]


def postprocess_qa_predictions(
    examples: Sequence[Mapping[str, Any]],
    features: Sequence[Mapping[str, Any]],
    start_logits_list: Sequence[Sequence[float]],
    end_logits_list: Sequence[Sequence[float]],
    *,
    n_best_size: int = 20,
    max_answer_length: int = 40,
    allow_unanswerable: bool = False,
    null_score_diff_threshold: float = 0.0,
) -> Dict[str, Dict[str, Any]]:
    """Kaydırmalı pencere logit çıktılarından en yüksek skorlu metin aralığını ve offset'leri çözer.

    Returns:
        `{example_id: {"text": ..., "score": ..., "char_start": ..., "char_end": ...}}`
    """
    example_id_to_index = {str(ex["id"]): idx for idx, ex in enumerate(examples)}
    features_per_example: Dict[int, List[int]] = defaultdict(list)
    for feat_idx, feat in enumerate(features):
        ex_id = str(feat["example_id"])
        if ex_id in example_id_to_index:
            features_per_example[example_id_to_index[ex_id]].append(feat_idx)

    results: Dict[str, Dict[str, Any]] = {}

    for ex_idx, example in enumerate(examples):
        ex_id = str(example["id"])
        context = str(example["context"])
        feat_indices = features_per_example.get(ex_idx, [])

        candidates: List[Dict[str, Any]] = []
        min_null_score: float | None = None

        for feat_idx in feat_indices:
            start_logits = list(start_logits_list[feat_idx])
            end_logits = list(end_logits_list[feat_idx])
            offset_mapping = features[feat_idx]["offset_mapping"]

            # CLS (index 0) null skoru
            null_score = float(start_logits[0]) + float(end_logits[0])
            if min_null_score is None or null_score < min_null_score:
                min_null_score = null_score

            start_indices = sorted(
                range(len(start_logits)),
                key=lambda k: start_logits[k],
                reverse=True,
            )[:n_best_size]
            end_indices = sorted(
                range(len(end_logits)),
                key=lambda k: end_logits[k],
                reverse=True,
            )[:n_best_size]

            for start_index in start_indices:
                for end_index in end_indices:
                    if (
                        start_index >= len(offset_mapping)
                        or end_index >= len(offset_mapping)
                        or offset_mapping[start_index] is None
                        or offset_mapping[end_index] is None
                    ):
                        continue
                    if end_index < start_index or (end_index - start_index + 1) > max_answer_length:
                        continue

                    char_start = int(offset_mapping[start_index][0])
                    char_end = int(offset_mapping[end_index][1])
                    if char_end <= char_start:
                        continue

                    raw_score = float(start_logits[start_index]) + float(end_logits[end_index])
                    candidates.append(
                        {
                            "raw_score": raw_score,
                            "text": context[char_start:char_end],
                            "char_start": char_start,
                            "char_end": char_end,
                        }
                    )

        if not candidates:
            results[ex_id] = {
                "text": "",
                "score": 0.0,
                "raw_score": float("-inf"),
                "null_score": round(float(min_null_score), 4) if min_null_score is not None else 0.0,
                "null_score_diff": float("-inf"),
                "char_start": None,
                "char_end": None,
                "is_unanswerable": True,
            }
            continue

        candidates.sort(key=lambda item: item["raw_score"], reverse=True)
        top_candidates = candidates[:n_best_size]
        probs = _softmax([c["raw_score"] for c in top_candidates])
        best = top_candidates[0]
        best_prob = probs[0]
        null_score_val = float(min_null_score) if min_null_score is not None else 0.0
        # Pozitif null_score_diff => span CLS (cevap yok) skorundan daha güçlü
        null_score_diff = float(best["raw_score"]) - null_score_val

        if (
            allow_unanswerable
            and min_null_score is not None
            and (min_null_score - best["raw_score"]) > null_score_diff_threshold
        ):
            results[ex_id] = {
                "text": "",
                "score": 0.0,
                "raw_score": round(float(best["raw_score"]), 4),
                "null_score": round(null_score_val, 4),
                "null_score_diff": round(null_score_diff, 4),
                "char_start": None,
                "char_end": None,
                "is_unanswerable": True,
            }
            continue

        results[ex_id] = {
            "text": best["text"],
            "score": round(float(best_prob), 4),
            "raw_score": round(float(best["raw_score"]), 4),
            "null_score": round(null_score_val, 4),
            "null_score_diff": round(null_score_diff, 4),
            "char_start": best["char_start"],
            "char_end": best["char_end"],
            "is_unanswerable": False,
        }

    return results
