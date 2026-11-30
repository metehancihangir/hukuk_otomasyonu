"""Faz 3 Türkçe Hukuk NER çıkarım (inference) servisi.

Eğitilmiş BERT NER modelini yükler, tekil metinler veya Faz 2 (`src/parser`)
tarafından bölünmüş sözleşme maddeleri üzerinde varlık etiketlemesi yapar.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.data_prep.build_sample_dataset import TOKEN_PATTERN
from src.parser.pipeline import parse_document

DEFAULT_CHECKPOINT_DIR = (
    Path(__file__).resolve().parents[3] / "checkpoints" / "ner_turkish_legal"
)
DEFAULT_MIN_SCORE = 0.50

# `anonymizer.py` tarafından üretilen [TARAF_KIRAYA_VEREN_1], [IBAN_1], [TC_KIMLIK_1] yer tutucuları
_PLACEHOLDER_PATTERN = re.compile(r"\[[A-ZÇĞİÖŞÜ0-9_]+\]")


@dataclass(frozen=True)
class EntityPrediction:
    """Metin içinden çıkarılan tek bir hukuki varlık."""

    text: str
    label: str
    score: float
    start: int
    end: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def merge_bio_spans(
    text: str,
    token_preds: Sequence[Dict[str, Any]],
    *,
    min_score: float = 0.0,
) -> List[EntityPrediction]:
    """Token/kelime düzeyindeki BIO tahminlerini birleştirip varlık listesi üretir.

    Her öğe `{"tag": "B-TARAF", "score": 0.98, "start": 0, "end": 5}` biçiminde
    karakter aralığı ve etiket içermelidir.
    """
    entities: List[EntityPrediction] = []
    current_label: str | None = None
    current_start: int | None = None
    current_end: int | None = None
    scores: List[float] = []

    def _flush() -> None:
        nonlocal current_label, current_start, current_end, scores
        if current_label is not None and current_start is not None and current_end is not None:
            snippet = text[current_start:current_end].strip()
            avg_score = sum(scores) / len(scores) if scores else 0.0
            if snippet and avg_score >= min_score:
                entities.append(
                    EntityPrediction(
                        text=snippet,
                        label=current_label,
                        score=round(float(avg_score), 4),
                        start=current_start,
                        end=current_end,
                    )
                )
        current_label = None
        current_start = None
        current_end = None
        scores = []

    for item in token_preds:
        tag = str(item["tag"])
        start = int(item["start"])
        end = int(item["end"])
        score = float(item.get("score", 1.0))

        if end <= start or tag == "O":
            _flush()
            continue

        if "-" in tag:
            prefix, ent_type = tag.split("-", 1)
        else:
            prefix, ent_type = "B", tag

        if prefix == "B" or ent_type != current_label:
            _flush()
            current_label = ent_type
            current_start = start
            current_end = end
            scores = [score]
        else:
            current_end = max(current_end or end, end)
            scores.append(score)

    _flush()
    return entities


def _extract_word_spans(text: str) -> List[Tuple[str, int, int]]:
    """Eğitim verisindeki `TOKEN_PATTERN` ile uyumlu `(kelime, start, end)` listesi üretir."""
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_PATTERN.finditer(text)]


def _find_placeholder_ranges(text: str) -> List[Tuple[int, int]]:
    """KVKK anonimleştirme yer tutucularının `[...]` karakter aralıklarını döndürür."""
    return [(m.start(), m.end()) for m in _PLACEHOLDER_PATTERN.finditer(text)]


def _inside_any_range(start: int, end: int, ranges: Sequence[Tuple[int, int]]) -> bool:
    return any(r_start <= start and end <= r_end for r_start, r_end in ranges)


def align_word_predictions(
    word_spans: Sequence[Tuple[str, int, int]],
    word_ids: Sequence[int | None],
    pred_tags: Sequence[str],
    pred_scores: Sequence[float],
    *,
    offset: int = 0,
    placeholder_ranges: Sequence[Tuple[int, int]] = (),
) -> List[Dict[str, Any]]:
    """Alt-kelime (subword) tahminlerini kelime düzeyine hizalar.

    Eğitimde (`align_labels_with_tokens(..., label_all_tokens=False)`) yalnızca her
    kelimenin ilk subword token'ı etiketlendiği için, çıkarımda da aynı kural
    uygulanır; devam subword'leri (`##000`, `##ede`) tekil kelimeyi bölemez.
    """
    token_preds: List[Dict[str, Any]] = []
    previous_word_id: int | None = None

    for word_id, tag, score in zip(word_ids, pred_tags, pred_scores):
        if word_id is None or word_id == previous_word_id:
            continue
        previous_word_id = word_id
        if word_id >= len(word_spans):
            continue

        _, w_start, w_end = word_spans[word_id]
        abs_start = offset + int(w_start)
        abs_end = offset + int(w_end)

        resolved_tag = "O" if _inside_any_range(abs_start, abs_end, placeholder_ranges) else tag
        token_preds.append(
            {
                "tag": resolved_tag,
                "score": float(score),
                "start": abs_start,
                "end": abs_end,
            }
        )
    return token_preds


class LegalNERPredictor:
    """Eğitilmiş Türkçe Hukuk NER modeli için çıkarım sınıfı."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
        *,
        min_score: float = DEFAULT_MIN_SCORE,
        ignore_placeholders: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"NER model klasörü bulunamadı: {self.model_dir}. "
                "Önce `train_ner.py` veya Colab notebook ile modeli eğitip kaydedin."
            )
        self.min_score = float(min_score)
        self.ignore_placeholders = bool(ignore_placeholders)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForTokenClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def predict_text(
        self,
        text: str,
        *,
        min_score: float | None = None,
        max_words_per_chunk: int = 180,
    ) -> List[EntityPrediction]:
        """Verilen ham Türkçe hukuk metnindeki varlıkları çıkarır."""
        if not text.strip():
            return []

        threshold = self.min_score if min_score is None else float(min_score)
        word_spans = _extract_word_spans(text)
        if not word_spans:
            return []

        placeholder_ranges = _find_placeholder_ranges(text) if self.ignore_placeholders else []
        all_entities: List[EntityPrediction] = []

        for chunk_start in range(0, len(word_spans), max_words_per_chunk):
            batch_spans = word_spans[chunk_start : chunk_start + max_words_per_chunk]
            words = [item[0] for item in batch_spans]
            encoded = self.tokenizer(
                words,
                is_split_into_words=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            word_ids = encoded.word_ids(batch_index=0)
            inputs = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                logits = self.model(**inputs).logits[0]
                probs = torch.softmax(logits, dim=-1)
                pred_ids = torch.argmax(probs, dim=-1).tolist()
                pred_scores = probs.max(dim=-1).values.tolist()

            pred_tags = [self.id2label[int(pid)] for pid in pred_ids]
            token_preds = align_word_predictions(
                batch_spans,
                word_ids,
                pred_tags,
                pred_scores,
                placeholder_ranges=placeholder_ranges,
            )
            all_entities.extend(merge_bio_spans(text, token_preds, min_score=threshold))

        return all_entities

    def annotate_clauses(
        self,
        clauses: Iterable[Dict[str, Any]],
        *,
        min_score: float | None = None,
    ) -> List[Dict[str, Any]]:
        """Faz 2 parser çıktısındaki her maddeyi NER varlıklarıyla zenginleştirir."""
        annotated: List[Dict[str, Any]] = []
        for clause in clauses:
            metin = str(clause.get("metin", ""))
            entities = [ent.to_dict() for ent in self.predict_text(metin, min_score=min_score)]
            annotated.append({**clause, "entities": entities})
        return annotated

    def annotate_contract_file(
        self,
        file_path: str | Path,
        *,
        min_score: float | None = None,
    ) -> Dict[str, Any]:
        """PDF/DOCX/TXT dosyasını Faz 2 parser'dan geçirip madde bazlı NER çalıştırır."""
        parsed = parse_document(file_path)
        clauses_json = parsed.to_clauses_json(include_offsets=True)
        return {
            "source_path": parsed.document.source_path,
            "title": parsed.title,
            "clause_count": len(clauses_json),
            "maddeler": self.annotate_clauses(clauses_json, min_score=min_score),
        }


def annotate_clauses_with_predictor(
    clauses: Sequence[Dict[str, Any]],
    predictor: Any,
) -> List[Dict[str, Any]]:
    """Test ve servis entegrasyonu için herhangi bir predictor nesnesiyle madde etiketler."""
    return [
        {**clause, "entities": [ent.to_dict() for ent in predictor.predict_text(clause.get("metin", ""))]}
        for clause in clauses
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Türkçe Hukuk NER çıkarım CLI")
    parser.add_argument("--input", type=Path, required=True, help="Sözleşme dosyası (.pdf/.docx/.txt)")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR, help="Eğitilmiş NER model klasörü")
    parser.add_argument("--output", type=Path, default=None, help="JSON çıktı yolu (opsiyonel)")
    parser.add_argument(
        "--min-score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help="Bu güven skorunun altındaki tahminleri filtreler (varsayılan: 0.50).",
    )
    parser.add_argument(
        "--keep-placeholders",
        action="store_true",
        help="KVKK yer tutucularını ([TARAF_KIRAYA_VEREN_1], [IBAN_1] vb.) filtrelemeden korur.",
    )
    args = parser.parse_args()

    predictor = LegalNERPredictor(
        model_dir=args.model_dir,
        min_score=args.min_score,
        ignore_placeholders=not args.keep_placeholders,
    )
    result = predictor.annotate_contract_file(args.input)
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(f"NER çıktısı kaydedildi -> {args.output}")
    else:
        print(serialized)


if __name__ == "__main__":
    main()
