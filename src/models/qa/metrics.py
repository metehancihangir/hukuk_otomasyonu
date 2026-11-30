"""Türkçe Extractive QA değerlendirme metrikleri: Exact Match (EM) ve Token F1.

SQuAD değerlendirme standardını Türkçe büyük/küçük harf (`İ`/`i`, `I`/`ı`)
ve noktalama normalizasyonuyla uygular.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Mapping, Sequence

from src.parser.text_cleaner import turkish_lower

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_turkish_answer(text: str) -> str:
    """QA yanıtlarını EM/F1 kıyaslaması için Türkçe kurallarına göre normalize eder."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    normalized = turkish_lower(normalized)
    # Yalnızca iki rakam arasındaki binlik/ondalık ayırıcıları koru (25.000, 2,5);
    # sayı sonundaki cümle noktalarını ("25.000.", "5.") temizle.
    normalized = re.sub(r"(?<!\d)[.,]|[.,](?!\d)", " ", normalized)
    normalized = re.sub(r"[^\w\s.,%]", " ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def _tokenize(text: str) -> List[str]:
    norm = normalize_turkish_answer(text)
    if not norm:
        return []
    # Noktalama yalnızca sayı içi değilse ayrılır
    return [tok for tok in norm.split(" ") if tok]


def compute_exact_match(prediction: str, ground_truths: Sequence[str]) -> float:
    """Tahminin referans yanıtlardan biriyle birebir eşleşip eşleşmediğini (0.0 veya 1.0) döndürür."""
    norm_pred = normalize_turkish_answer(prediction)
    refs = list(ground_truths) if ground_truths else [""]
    for gt in refs:
        if norm_pred == normalize_turkish_answer(gt):
            return 1.0
    return 0.0


def compute_token_f1(prediction: str, ground_truths: Sequence[str]) -> float:
    """Tahmin ile en yüksek örtüşen referans yanıt arasındaki token düzeyinde F1 skorunu hesaplar."""
    pred_tokens = _tokenize(prediction)
    refs = list(ground_truths) if ground_truths else [""]

    best_f1 = 0.0
    for gt in refs:
        gt_tokens = _tokenize(gt)
        if not pred_tokens and not gt_tokens:
            return 1.0
        if not pred_tokens or not gt_tokens:
            continue

        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue

        precision = num_same / len(pred_tokens)
        recall = num_same / len(gt_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1

    return best_f1


def evaluate_qa_predictions(
    predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
) -> Dict[str, float]:
    """Veri seti genelinde ortalama Exact Match (EM) ve F1 skorlarını hesaplar.

    Args:
        predictions: `{question_id: predicted_answer_text}` sözlüğü.
        references: `{question_id: [gold_answer_1, ...]}` sözlüğü.

    Returns:
        `exact_match`, `f1` (0-1 arası), `em_percent`, `f1_percent` (0-100 arası) ve `total`.
    """
    if not references:
        return {
            "exact_match": 0.0,
            "f1": 0.0,
            "em_percent": 0.0,
            "f1_percent": 0.0,
            "total": 0.0,
        }

    em_total = 0.0
    f1_total = 0.0
    for qid, gold_answers in references.items():
        pred = predictions.get(qid, "")
        em_total += compute_exact_match(pred, gold_answers)
        f1_total += compute_token_f1(pred, gold_answers)

    n = len(references)
    em = em_total / n
    f1 = f1_total / n
    return {
        "exact_match": round(em, 4),
        "f1": round(f1, 4),
        "em_percent": round(em * 100.0, 2),
        "f1_percent": round(f1 * 100.0, 2),
        "total": float(n),
    }


def evaluate_qa_breakdown(
    predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
) -> Dict[str, Any]:
    """Genel, cevaplanabilir (HasAns) ve cevaplanamaz (NoAns) kırılımında EM/F1 hesaplar."""
    has_ans_refs = {qid: gts for qid, gts in references.items() if any(g.strip() for g in gts)}
    no_ans_refs = {qid: [""] for qid, gts in references.items() if not any(g.strip() for g in gts)}
    return {
        "overall": evaluate_qa_predictions(predictions, references),
        "has_answer": evaluate_qa_predictions(predictions, has_ans_refs),
        "no_answer": evaluate_qa_predictions(predictions, no_ans_refs),
    }
