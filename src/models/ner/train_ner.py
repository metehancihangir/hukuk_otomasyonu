"""Faz 3 Türkçe Hukuk NER (BERT fine-tuning) eğitim scripti.

Hem yerel CPU/GPU ortamında hem de Google Colab (T4 GPU) üzerinde
`dbmdz/bert-base-turkish-cased` modelini BIO etiketli sözleşme verisiyle
eğitmek için kullanılır.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.models.ner.dataset import (
    DEFAULT_SCHEMA_PATH,
    label_studio_to_bio,
    load_label_mappings,
    split_by_document,
    tokenize_and_align_records,
)
from src.models.ner.evaluate_ner import (
    analyze_errors,
    compute_ner_metrics,
    decode_predictions_and_labels,
)

DEFAULT_MODEL_NAME = "dbmdz/bert-base-turkish-cased"
DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "annotated" / "expanded_ner_bio.json"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "checkpoints" / "ner_turkish_legal"


class ListDataset(torch.utils.data.Dataset):
    """Tokenize edilmiş sözlük listesini PyTorch Dataset olarak sarar."""

    def __init__(self, items: List[Dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def _load_records(data_path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    if isinstance(raw, list) and raw and "annotations" in raw[0] and "tokens" not in raw[0]:
        return label_studio_to_bio(raw)
    if not isinstance(raw, list):
        raise ValueError(f"Beklenen JSON liste formatı bulunamadı: {data_path}")
    return raw


def _build_training_arguments(
    output_dir: Path,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    has_eval: bool,
    fp16: bool,
    seed: int,
    max_steps: int = -1,
    warmup_ratio: float = 0.1,
) -> TrainingArguments:
    """transformers v4 ve v5 ile uyumlu TrainingArguments oluşturur.

    max_steps > 0 ise num_train_epochs'u geçersiz kılar (dry-run için).
    """
    params = inspect.signature(TrainingArguments.__init__).parameters
    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": learning_rate,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "weight_decay": 0.01,
        "warmup_ratio": warmup_ratio,
        "logging_steps": 5,
        "save_strategy": "no" if max_steps > 0 else ("epoch" if has_eval else "no"),
        "save_total_limit": 2,
        "load_best_model_at_end": False if max_steps > 0 else has_eval,
        "metric_for_best_model": None if max_steps > 0 else ("f1" if has_eval else None),
        "greater_is_better": None if max_steps > 0 else (True if has_eval else None),
        "fp16": fp16,
        "seed": seed,
        "report_to": [],
    }
    eval_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    kwargs[eval_key] = "no" if max_steps > 0 else ("epoch" if has_eval else "no")
    # None değerleri temizle
    filtered = {k: v for k, v in kwargs.items() if k in params and v is not None}
    return TrainingArguments(**filtered)


def train_ner_model(
    *,
    data_path: Path = DEFAULT_DATASET_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    epochs: int = 5,
    batch_size: int = 8,
    learning_rate: float = 5e-5,
    warmup_ratio: float = 0.1,
    early_stopping_patience: int = 3,
    max_length: int = 512,
    seed: int = 42,
    max_steps: int = -1,
) -> Dict[str, Any]:
    """Türkçe hukuk NER modelini eğitir, test setini değerlendirir ve kaydeder.

    Args:
        max_steps: >0 ise bu kadar adımda durur (CPU dry-run için). -1 = tam eğitim.
    """
    set_seed(seed)
    labels, label2id, id2label = load_label_mappings(schema_path)
    records = _load_records(data_path)
    splits = split_by_document(records, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    train_items = tokenize_and_align_records(
        splits["train"], tokenizer, label2id, max_length=max_length
    )
    val_items = tokenize_and_align_records(
        splits["validation"], tokenizer, label2id, max_length=max_length
    )
    test_items = tokenize_and_align_records(
        splits["test"], tokenizer, label2id, max_length=max_length
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    use_fp16 = torch.cuda.is_available()

    def _compute_metrics(eval_pred: Any) -> Dict[str, float]:
        logits, gold_ids = eval_pred
        true_seqs, pred_seqs = decode_predictions_and_labels(logits, gold_ids, id2label)
        metrics = compute_ner_metrics(true_seqs, pred_seqs)
        return {
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
        }

    training_args = _build_training_arguments(
        output_dir,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        has_eval=bool(val_items),
        fp16=use_fp16,
        seed=seed,
        max_steps=max_steps,
        warmup_ratio=warmup_ratio,
    )

    trainer_params = inspect.signature(Trainer.__init__).parameters
    tok_arg = "processing_class" if "processing_class" in trainer_params else "tokenizer"
    callbacks = []
    if val_items and max_steps <= 0 and early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": ListDataset(train_items),
        "eval_dataset": ListDataset(val_items) if val_items else None,
        "data_collator": data_collator,
        "compute_metrics": _compute_metrics if val_items else None,
        "callbacks": callbacks,
        tok_arg: tokenizer,
    }
    trainer = Trainer(**trainer_kwargs)
    trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary: Dict[str, Any] = {
        "model_name": model_name,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "output_dir": str(output_dir),
    }

    eval_target_items = test_items if test_items else val_items
    eval_target_records = splits["test"] if test_items else splits["validation"]
    if eval_target_items:
        pred_output = trainer.predict(ListDataset(eval_target_items))
        true_seqs, pred_seqs = decode_predictions_and_labels(
            pred_output.predictions, pred_output.label_ids, id2label
        )
        tokens_list = [rec["tokens"][: len(seq)] for rec, seq in zip(eval_target_records, true_seqs)]
        error_report = analyze_errors(tokens_list, true_seqs, pred_seqs)
        summary["evaluation"] = error_report
        (output_dir / "error_analysis.json").write_text(
            json.dumps(error_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Türkçe Hukuk NER eğitim scripti")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Adım sınırı (CPU dry-run). -1 = tam eğitim.",
    )
    args = parser.parse_args()

    summary = train_ner_model(
        data_path=args.data,
        schema_path=args.schema,
        model_name=args.model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        early_stopping_patience=args.early_stopping_patience,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
