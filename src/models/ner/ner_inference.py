"""Faz 3 Türkçe Hukuk NER çıkarım (inference) servisi.

Eğitilmiş BERT NER modelini yükler, tekil metinler veya Faz 2 (`src/parser`)
tarafından bölünmüş sözleşme maddeleri üzerinde varlık etiketlemesi yapar.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.parser.pipeline import parse_document

DEFAULT_CHECKPOINT_DIR = (
    Path(__file__).resolve().parents[3] / "checkpoints" / "ner_turkish_legal"
)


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
) -> List[EntityPrediction]:
    """Token/subword düzeyindeki BIO tahminlerini birleştirip varlık listesi üretir.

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
            if snippet:
                avg_score = sum(scores) / len(scores) if scores else 0.0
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


def _split_long_text(text: str, max_chars: int = 1200) -> List[tuple[int, str]]:
    """512 token sınırını aşabilecek uzun maddeleri cümle/satır sınırından böler."""
    if len(text) <= max_chars:
        return [(0, text)]

    chunks: List[tuple[int, str]] = []
    cursor = 0
    n = len(text)
    while cursor < n:
        end = min(n, cursor + max_chars)
        if end < n:
            split_at = max(
                text.rfind(". ", cursor, end),
                text.rfind("\n", cursor, end),
            )
            if split_at > cursor:
                end = split_at + 1
        chunks.append((cursor, text[cursor:end]))
        cursor = end
    return chunks


class LegalNERPredictor:
    """Eğitilmiş Türkçe Hukuk NER modeli için çıkarım sınıfı."""

    def __init__(self, model_dir: str | Path = DEFAULT_CHECKPOINT_DIR) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"NER model klasörü bulunamadı: {self.model_dir}. "
                "Önce `train_ner.py` veya Colab notebook ile modeli eğitip kaydedin."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForTokenClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def predict_text(self, text: str) -> List[EntityPrediction]:
        """Verilen ham Türkçe hukuk metnindeki varlıkları çıkarır."""
        if not text.strip():
            return []

        all_entities: List[EntityPrediction] = []
        for offset, chunk in _split_long_text(text):
            encoded = self.tokenizer(
                chunk,
                return_offsets_mapping=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            offsets = encoded.pop("offset_mapping")[0].tolist()
            inputs = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                logits = self.model(**inputs).logits[0]
                probs = torch.softmax(logits, dim=-1)
                pred_ids = torch.argmax(probs, dim=-1).tolist()
                pred_scores = probs.max(dim=-1).values.tolist()

            token_preds: List[Dict[str, Any]] = []
            for pred_id, score, (start, end) in zip(pred_ids, pred_scores, offsets):
                if start == end:
                    continue
                token_preds.append(
                    {
                        "tag": self.id2label[int(pred_id)],
                        "score": float(score),
                        "start": offset + int(start),
                        "end": offset + int(end),
                    }
                )
            all_entities.extend(merge_bio_spans(text, token_preds))
        return all_entities

    def annotate_clauses(
        self,
        clauses: Iterable[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Faz 2 parser çıktısındaki her maddeyi NER varlıklarıyla zenginleştirir."""
        annotated: List[Dict[str, Any]] = []
        for clause in clauses:
            metin = str(clause.get("metin", ""))
            entities = [ent.to_dict() for ent in self.predict_text(metin)]
            annotated.append({**clause, "entities": entities})
        return annotated

    def annotate_contract_file(self, file_path: str | Path) -> Dict[str, Any]:
        """PDF/DOCX/TXT dosyasını Faz 2 parser'dan geçirip madde bazlı NER çalıştırır."""
        parsed = parse_document(file_path)
        clauses_json = parsed.to_clauses_json(include_offsets=True)
        return {
            "source_path": parsed.document.source_path,
            "title": parsed.title,
            "clause_count": len(clauses_json),
            "maddeler": self.annotate_clauses(clauses_json),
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
    args = parser.parse_args()

    predictor = LegalNERPredictor(model_dir=args.model_dir)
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
