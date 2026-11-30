"""Faz 3 Türkçe Hukuk NER metrik hesaplama (seqeval) ve hata analizi modülü."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score


def decode_predictions_and_labels(
    predictions: np.ndarray,
    label_ids: np.ndarray,
    id2label: Dict[int, str],
) -> Tuple[List[List[str]], List[List[str]]]:
    """Model logit'lerini ve `-100` maskeli hedefleri seqeval BIO dizilerine çevirir."""
    pred_indices = np.argmax(predictions, axis=2)

    true_labels: List[List[str]] = []
    pred_labels: List[List[str]] = []
    for pred_seq, gold_seq in zip(pred_indices, label_ids):
        seq_true: List[str] = []
        seq_pred: List[str] = []
        for pred_id, gold_id in zip(pred_seq, gold_seq):
            if int(gold_id) == -100:
                continue
            seq_true.append(id2label[int(gold_id)])
            seq_pred.append(id2label[int(pred_id)])
        true_labels.append(seq_true)
        pred_labels.append(seq_pred)
    return true_labels, pred_labels


def compute_ner_metrics(
    true_labels: Sequence[Sequence[str]],
    pred_labels: Sequence[Sequence[str]],
) -> Dict[str, Any]:
    """Entity düzeyinde Precision, Recall, F1 ve sınıf bazlı kırılımı hesaplar."""
    true_list = [list(seq) for seq in true_labels]
    pred_list = [list(seq) for seq in pred_labels]

    report_dict = classification_report(
        true_list,
        pred_list,
        output_dict=True,
        zero_division=0,
    )
    return {
        "precision": float(precision_score(true_list, pred_list, zero_division=0)),
        "recall": float(recall_score(true_list, pred_list, zero_division=0)),
        "f1": float(f1_score(true_list, pred_list, zero_division=0)),
        "per_entity": {
            key: {
                "precision": float(vals["precision"]),
                "recall": float(vals["recall"]),
                "f1": float(vals["f1-score"]),
                "support": int(vals["support"]),
            }
            for key, vals in report_dict.items()
            if isinstance(vals, dict) and key not in {"micro avg", "macro avg", "weighted avg"}
        },
    }


def analyze_errors(
    tokens_list: Sequence[Sequence[str]],
    true_labels: Sequence[Sequence[str]],
    pred_labels: Sequence[Sequence[str]],
    *,
    top_k: int = 10,
) -> Dict[str, Any]:
    """En sık karıştırılan BIO etiket çiftlerini ve hatalı örnekleri raporlar."""
    confusion_pairs: Counter[str] = Counter()
    mismatched_examples: List[Dict[str, Any]] = []

    for idx, (toks, golds, preds) in enumerate(zip(tokens_list, true_labels, pred_labels)):
        diffs = []
        for tok, g, p in zip(toks, golds, preds):
            if g != p:
                confusion_pairs[f"{g} -> {p}"] += 1
                diffs.append({"token": tok, "gold": g, "pred": p})
        if diffs and len(mismatched_examples) < top_k:
            mismatched_examples.append({"index": idx, "errors": diffs})

    metrics = compute_ner_metrics(true_labels, pred_labels)
    weakest = sorted(
        metrics["per_entity"].items(),
        key=lambda item: item[1]["f1"],
    )

    return {
        "overall": {
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
        },
        "weakest_entities": [
            {"entity": name, **stats} for name, stats in weakest
        ],
        "top_confusion_pairs": [
            {"transition": pair, "count": count}
            for pair, count in confusion_pairs.most_common(top_k)
        ],
        "sample_mismatches": mismatched_examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NER test çıktısı hata analizi aracı")
    parser.add_argument("--predictions", type=Path, required=True, help="Tahmin JSON dosyası")
    args = parser.parse_args()

    payload = json.loads(args.predictions.read_text(encoding="utf-8"))
    report = analyze_errors(
        payload["tokens"],
        payload["true_labels"],
        payload["pred_labels"],
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
