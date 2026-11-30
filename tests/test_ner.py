"""Faz 3 Türkçe Hukuk NER veri bölme, hizalama, metrik ve çıkarım testleri."""

import json
from pathlib import Path
from typing import List

import numpy as np

from src.models.ner.dataset import (
    align_labels_with_tokens,
    label_studio_to_bio,
    load_label_mappings,
    split_by_document,
)
from src.models.ner.evaluate_ner import (
    analyze_errors,
    compute_ner_metrics,
    decode_predictions_and_labels,
)
from src.models.ner.ner_inference import (
    EntityPrediction,
    annotate_clauses_with_predictor,
    merge_bio_spans,
)
from src.parser.pipeline import parse_document

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_split_by_document_prevents_data_leakage() -> None:
    records = [
        {"id": "doc1_m1", "doc_id": "sozlesme_1", "tokens": ["A"], "ner_tags": ["O"]},
        {"id": "doc1_m2", "doc_id": "sozlesme_1", "tokens": ["B"], "ner_tags": ["O"]},
        {"id": "doc2_m1", "doc_id": "sozlesme_2", "tokens": ["C"], "ner_tags": ["O"]},
        {"id": "doc3_m1", "doc_id": "sozlesme_3", "tokens": ["D"], "ner_tags": ["O"]},
        {"id": "doc4_m1", "doc_id": "sozlesme_4", "tokens": ["E"], "ner_tags": ["O"]},
        {"id": "doc5_m1", "doc_id": "sozlesme_5", "tokens": ["F"], "ner_tags": ["O"]},
        {"id": "doc6_m1", "doc_id": "sozlesme_6", "tokens": ["G"], "ner_tags": ["O"]},
    ]
    splits = split_by_document(records, seed=42)
    assert splits["train"] and splits["validation"] and splits["test"]

    train_docs = {r["doc_id"] for r in splits["train"]}
    val_docs = {r["doc_id"] for r in splits["validation"]}
    test_docs = {r["doc_id"] for r in splits["test"]}

    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)


def test_align_labels_with_tokens_masks_special_and_subwords() -> None:
    # Örnek: [CLS], "Ahmet", "Yıl", "##maz", "geldi", [SEP]
    word_ids = [None, 0, 1, 1, 2, None]
    word_label_ids = [1, 2, 0]  # B-TARAF=1, I-TARAF=2, O=0

    aligned = align_labels_with_tokens(word_ids, word_label_ids, label_all_tokens=False)
    assert aligned == [-100, 1, 2, -100, 0, -100]

    aligned_all = align_labels_with_tokens(word_ids, word_label_ids, label_all_tokens=True)
    assert aligned_all == [-100, 1, 2, 2, 0, -100]


def test_label_studio_to_bio_converts_spans_accurately() -> None:
    text = "Kiraya Veren Ahmet Yılmaz 25.000 TL ödeyecektir."
    ls_export = [
        {
            "id": 10,
            "data": {"filename": "kira_test.txt", "contract_type": "kira", "text": text},
            "annotations": [
                {
                    "result": [
                        {
                            "value": {
                                "start": text.index("Ahmet Yılmaz"),
                                "end": text.index("Ahmet Yılmaz") + len("Ahmet Yılmaz"),
                                "labels": ["TARAF"],
                            }
                        },
                        {
                            "value": {
                                "start": text.index("25.000 TL"),
                                "end": text.index("25.000 TL") + len("25.000 TL"),
                                "labels": ["TUTAR"],
                            }
                        },
                    ]
                }
            ],
        }
    ]
    bio_records = label_studio_to_bio(ls_export)
    assert len(bio_records) == 1
    assert bio_records[0]["doc_id"] == "kira_test.txt"
    tags = bio_records[0]["ner_tags"]
    assert "B-TARAF" in tags and "I-TARAF" in tags
    assert "B-TUTAR" in tags and "I-TUTAR" in tags


def test_decode_metrics_and_error_analysis() -> None:
    _, label2id, id2label = load_label_mappings()
    # 1 cümle, 4 token: [CLS], Ahmet, Yılmaz, [SEP]
    gold_ids = np.array([[-100, label2id["B-TARAF"], label2id["I-TARAF"], -100]])
    num_labels = len(id2label)
    logits = np.zeros((1, 4, num_labels), dtype=float)
    logits[0, 1, label2id["B-TARAF"]] = 10.0
    logits[0, 2, label2id["O"]] = 10.0  # kasıtlı yanlış tahmin

    true_seqs, pred_seqs = decode_predictions_and_labels(logits, gold_ids, id2label)
    assert true_seqs == [["B-TARAF", "I-TARAF"]]
    assert pred_seqs == [["B-TARAF", "O"]]

    metrics = compute_ner_metrics(true_seqs, pred_seqs)
    assert metrics["f1"] == 0.0  # tam span eşleşmediği için seqeval 0 döner

    report = analyze_errors([["Ahmet", "Yılmaz"]], true_seqs, pred_seqs)
    assert report["top_confusion_pairs"][0]["transition"] == "I-TARAF -> O"


def test_merge_bio_spans_and_parser_integration() -> None:
    text = "Kiracı Mehmet Kaya aylık 25.000 TL ödeyecektir."
    token_preds = [
        {"tag": "O", "score": 0.99, "start": 0, "end": 6},
        {"tag": "B-TARAF", "score": 0.95, "start": 7, "end": 13},
        {"tag": "I-TARAF", "score": 0.93, "start": 14, "end": 18},
        {"tag": "O", "score": 0.98, "start": 19, "end": 24},
        {"tag": "B-TUTAR", "score": 0.97, "start": 25, "end": 31},
        {"tag": "I-TUTAR", "score": 0.96, "start": 32, "end": 34},
        {"tag": "O", "score": 0.99, "start": 35, "end": 46},
    ]
    entities = merge_bio_spans(text, token_preds)
    assert len(entities) == 2
    assert entities[0].label == "TARAF" and entities[0].text == "Mehmet Kaya"
    assert entities[1].label == "TUTAR" and entities[1].text == "25.000 TL"

    # Faz 2 parser entegrasyonu testi (sahte predictor ile)
    class _DummyPredictor:
        def predict_text(self, clause_text: str) -> List[EntityPrediction]:
            if "25.000 TL" in clause_text:
                idx = clause_text.index("25.000 TL")
                return [EntityPrediction("25.000 TL", "TUTAR", 0.99, idx, idx + 9)]
            return []

    parsed = parse_document(ROOT_DIR / "data" / "raw" / "kira_ornek_01_temiz.txt")
    annotated = annotate_clauses_with_predictor(parsed.to_clauses_json(), _DummyPredictor())
    assert len(annotated) >= 5
    assert any(
        ent["label"] == "TUTAR" and ent["text"] == "25.000 TL"
        for clause in annotated
        for ent in clause["entities"]
    )


def test_colab_notebook_is_valid_json() -> None:
    nb_path = ROOT_DIR / "notebooks" / "faz3_ner_colab_egitim.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6


def test_expanded_ner_dataset_has_40_docs_and_leakage_free_split() -> None:
    from src.data_prep.validate_dataset import load_ner_labels, validate_ner_dataset

    expanded_path = ROOT_DIR / "data" / "annotated" / "expanded_ner_bio.json"
    records = json.loads(expanded_path.read_text(encoding="utf-8"))
    valid_labels = load_ner_labels(ROOT_DIR / "data" / "annotated" / "ner_schema.json")

    report = validate_ner_dataset(records, valid_labels)
    assert report.is_valid, report.errors
    assert len(records) == 200
    assert len({r["doc_id"] for r in records}) == 40

    splits = split_by_document(records, seed=42)
    train_docs = {r["doc_id"] for r in splits["train"]}
    val_docs = {r["doc_id"] for r in splits["validation"]}
    test_docs = {r["doc_id"] for r in splits["test"]}
    assert len(train_docs) == 28 and len(val_docs) == 6 and len(test_docs) == 6
    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)
