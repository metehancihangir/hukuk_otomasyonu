"""Faz 4: Türkçe Hukuk Extractive QA Transfer Learning & Fine-Tuning eğitim scripti.

İki aşamalı transfer learning akışını destekler:
1. (Opsiyonel) Genel Türkçe QA veri seti (örn. `google/xquad` `xquad.tr`) üzerinde ön-eğitim
   veya doğrudan önceden Türkçe SQuAD eğitilmiş `savasy/bert-base-turkish-squad` başlangıcı.
2. Hukuk sözleşmesi SQuAD v2.0 veri seti (`data/annotated/legal_qa_squad.json`) üzerinde
   tabakalı belge-bazlı train/val/test bölmesi, eğitim öncesi zero-shot baseline ölçümü,
   validation seti üzerinden `null_score_diff_threshold` kalibrasyonu ve cevaplanabilir /
   cevaplanamaz kırılımlı EM + F1 değerlendirmesi.

Google Colab (T4 16 GB VRAM) ayarları (`fp16=True`, `max_length=512`, `doc_stride=128`,
`save_strategy="epoch"`, `load_best_model_at_end=True`) ile doğrudan uyumludur.
"""

from __future__ import annotations

import argparse
import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

from src.models.qa.dataset_utils import (
    QAExample,
    load_squad_examples,
    postprocess_qa_predictions,
    prepare_train_features,
    prepare_validation_features,
    split_qa_examples_by_document,
)
from src.models.qa.metrics import evaluate_qa_breakdown, evaluate_qa_predictions

DEFAULT_BASE_MODEL = "dbmdz/bert-base-turkish-cased"
DEFAULT_TURKISH_QA_MODEL = "savasy/bert-base-turkish-squad"
DEFAULT_LEGAL_QA_PATH = Path("data/annotated/legal_qa_squad.json")


@dataclass
class QATrainingConfig:
    """QA model eğitimi hiperparametre ve yol yapılandırması."""

    model_name_or_path: str = DEFAULT_TURKISH_QA_MODEL
    train_file: str = str(DEFAULT_LEGAL_QA_PATH)
    val_file: str | None = None
    output_dir: str = "checkpoints/qa_legal"
    pretrain_hf_dataset: str | None = None
    pretrain_hf_config: str | None = None
    pretrain_epochs: float = 2.0
    num_train_epochs: float = 5.0
    learning_rate: float = 3e-5
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 16
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_length: int = 512
    doc_stride: int = 128
    seed: int = 42
    max_steps: int = -1
    eval_baseline: bool = True
    fp16: bool | None = None


def _build_training_args(
    *,
    output_dir: Path,
    num_train_epochs: float,
    learning_rate: float,
    train_batch_size: int,
    eval_batch_size: int,
    weight_decay: float,
    warmup_ratio: float,
    seed: int,
    use_fp16: bool,
    has_eval: bool,
    max_steps: int = -1,
) -> Any:
    """`transformers` 4.x ve 5.x sürümleriyle uyumlu `TrainingArguments` oluşturur."""
    from transformers import TrainingArguments

    sig = inspect.signature(TrainingArguments.__init__)
    params = sig.parameters
    is_dry_run = max_steps > 0

    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": num_train_epochs,
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "weight_decay": weight_decay,
        "seed": seed,
        "fp16": use_fp16,
        "logging_steps": 10,
        "save_strategy": "no" if is_dry_run else ("epoch" if has_eval else "no"),
        "save_total_limit": 2,
        "report_to": "none",
    }

    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = warmup_ratio

    eval_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    kwargs[eval_key] = "no" if is_dry_run else ("epoch" if has_eval else "no")

    if has_eval and not is_dry_run:
        kwargs["load_best_model_at_end"] = True
        kwargs["metric_for_best_model"] = "eval_loss"

    return TrainingArguments(**kwargs)


def _build_trainer(
    *,
    model: Any,
    args: Any,
    train_dataset: Any,
    eval_dataset: Any,
    tokenizer: Any,
) -> Any:
    """`transformers` 4.x (`tokenizer`) ve 5.x (`processing_class`) uyumlu `Trainer` kurar."""
    from transformers import DefaultDataCollator, Trainer

    sig = inspect.signature(Trainer.__init__)
    kwargs: Dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": DefaultDataCollator(),
    }
    if "processing_class" in sig.parameters:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer
    return Trainer(**kwargs)


def _examples_to_hf_dataset(examples: Sequence[QAExample]) -> Any:
    from datasets import Dataset

    return Dataset.from_list([ex.to_hf_dict() for ex in examples])


def _predict_raw_logits(
    trainer: Any,
    tokenizer: Any,
    eval_examples: Sequence[QAExample],
    *,
    max_length: int = 512,
    doc_stride: int = 128,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Any, Any]:
    raw_ds = _examples_to_hf_dataset(eval_examples)
    val_features = raw_ds.map(
        lambda batch: prepare_validation_features(
            batch,
            tokenizer,
            max_length=max_length,
            doc_stride=doc_stride,
        ),
        batched=True,
        remove_columns=raw_ds.column_names,
    )
    predict_ds = val_features.remove_columns(["example_id", "offset_mapping"])
    raw_preds = trainer.predict(predict_ds)
    start_logits, end_logits = raw_preds.predictions

    examples_dicts = [ex.to_hf_dict() for ex in eval_examples]
    features_meta = [
        {
            "example_id": val_features[i]["example_id"],
            "offset_mapping": val_features[i]["offset_mapping"],
        }
        for i in range(len(val_features))
    ]
    return examples_dicts, features_meta, start_logits, end_logits


def calibrate_null_threshold(
    examples_dicts: Sequence[Dict[str, Any]],
    features_meta: Sequence[Dict[str, Any]],
    start_logits: Any,
    end_logits: Any,
    references: Dict[str, List[str]],
) -> float:
    """Validation seti üzerinde EM'i maksimize eden `null_score_diff_threshold` değerini bulur."""
    decoded_raw = postprocess_qa_predictions(
        examples=examples_dicts,
        features=features_meta,
        start_logits_list=start_logits,
        end_logits_list=end_logits,
        allow_unanswerable=False,
    )
    # Aday eşikler: (null_score - best_raw_score) = -null_score_diff
    candidate_thresholds = sorted(
        {0.0}
        | {
            round(-float(info.get("null_score_diff", 0.0)), 4)
            for info in decoded_raw.values()
            if isinstance(info.get("null_score_diff"), (int, float))
        }
    )

    best_threshold = 0.0
    best_em = -1.0
    best_f1 = -1.0
    for thr in candidate_thresholds:
        # thr'nin hemen üstünde/altında karar sınırını dene
        for probe in (thr - 1e-4, thr + 1e-4):
            preds = {
                qid: ("" if (-float(info.get("null_score_diff", 0.0))) > probe else info["text"])
                for qid, info in decoded_raw.items()
            }
            scores = evaluate_qa_predictions(preds, references)
            if (scores["exact_match"], scores["f1"]) > (best_em, best_f1):
                best_em = scores["exact_match"]
                best_f1 = scores["f1"]
                best_threshold = round(probe, 4)
    return best_threshold


def evaluate_model_on_examples(
    trainer: Any,
    tokenizer: Any,
    eval_examples: Sequence[QAExample],
    *,
    max_length: int = 512,
    doc_stride: int = 128,
    allow_unanswerable: bool = True,
    null_score_diff_threshold: float | None = None,
    tune_threshold: bool = False,
) -> Dict[str, Any]:
    """Eğitilen modeli doğrulama/test örneklerinde çalıştırıp EM, F1 ve kırılımı hesaplar."""
    if not eval_examples:
        empty = evaluate_qa_predictions({}, {})
        return {
            "metrics": empty,
            "breakdown": {"overall": empty, "has_answer": empty, "no_answer": empty},
            "null_score_diff_threshold": 0.0,
            "predictions": {},
        }

    examples_dicts, features_meta, start_logits, end_logits = _predict_raw_logits(
        trainer,
        tokenizer,
        eval_examples,
        max_length=max_length,
        doc_stride=doc_stride,
    )
    references = {ex.id: (ex.answers_text if ex.answers_text else [""]) for ex in eval_examples}

    resolved_threshold = 0.0 if null_score_diff_threshold is None else float(null_score_diff_threshold)
    if allow_unanswerable and tune_threshold and any(ex.is_impossible for ex in eval_examples):
        resolved_threshold = calibrate_null_threshold(
            examples_dicts,
            features_meta,
            start_logits,
            end_logits,
            references,
        )

    decoded = postprocess_qa_predictions(
        examples=examples_dicts,
        features=features_meta,
        start_logits_list=start_logits,
        end_logits_list=end_logits,
        allow_unanswerable=allow_unanswerable,
        null_score_diff_threshold=resolved_threshold,
    )

    pred_texts = {qid: info["text"] for qid, info in decoded.items()}
    breakdown = evaluate_qa_breakdown(pred_texts, references)
    return {
        "metrics": breakdown["overall"],
        "breakdown": breakdown,
        "null_score_diff_threshold": resolved_threshold,
        "predictions": decoded,
    }


def run_qa_training(config: QATrainingConfig) -> Dict[str, Any]:
    """İki aşamalı Türkçe QA transfer learning + hukuk QA fine-tuning sürecini çalıştırır."""
    from datasets import load_dataset
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer, set_seed

    set_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    use_fp16 = config.fp16 if config.fp16 is not None else torch.cuda.is_available()

    current_model_ref = config.model_name_or_path
    stage_reports: Dict[str, Any] = {}

    # Aşama 1 (Opsiyonel): Genel Türkçe QA (örn. XQuAD-tr) ile Transfer Learning
    if config.pretrain_hf_dataset:
        stage1_dir = output_dir / "stage1_general_tr"
        stage1_dir.mkdir(parents=True, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(current_model_ref, use_fast=True)
        model = AutoModelForQuestionAnswering.from_pretrained(current_model_ref)

        ds_raw = (
            load_dataset(config.pretrain_hf_dataset, config.pretrain_hf_config)
            if config.pretrain_hf_config
            else load_dataset(config.pretrain_hf_dataset)
        )
        train_split_name = "train" if "train" in ds_raw else list(ds_raw.keys())[0]
        pretrain_train_ds = ds_raw[train_split_name].map(
            lambda batch: prepare_train_features(
                batch,
                tokenizer,
                max_length=config.max_length,
                doc_stride=config.doc_stride,
            ),
            batched=True,
            remove_columns=ds_raw[train_split_name].column_names,
        )

        s1_args = _build_training_args(
            output_dir=stage1_dir,
            num_train_epochs=config.pretrain_epochs,
            learning_rate=config.learning_rate,
            train_batch_size=config.per_device_train_batch_size,
            eval_batch_size=config.per_device_eval_batch_size,
            weight_decay=config.weight_decay,
            warmup_ratio=config.warmup_ratio,
            seed=config.seed,
            use_fp16=use_fp16,
            has_eval=False,
            max_steps=config.max_steps,
        )
        s1_trainer = _build_trainer(
            model=model,
            args=s1_args,
            train_dataset=pretrain_train_ds,
            eval_dataset=None,
            tokenizer=tokenizer,
        )
        s1_trainer.train()
        s1_trainer.save_model(str(stage1_dir))
        tokenizer.save_pretrained(str(stage1_dir))
        current_model_ref = str(stage1_dir)
        stage_reports["stage1"] = {
            "dataset": config.pretrain_hf_dataset,
            "config": config.pretrain_hf_config,
            "saved_to": str(stage1_dir),
        }

    # Aşama 2: Hukuk Sözleşmesi QA Fine-Tuning
    tokenizer = AutoTokenizer.from_pretrained(current_model_ref, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(current_model_ref)

    all_examples = load_squad_examples(config.train_file)
    has_unanswerable = any(ex.is_impossible for ex in all_examples)
    if config.val_file:
        train_examples = all_examples
        val_examples = load_squad_examples(config.val_file)
        test_examples: List[QAExample] = []
    else:
        train_examples, val_examples, test_examples = split_qa_examples_by_document(
            all_examples,
            seed=config.seed,
        )

    train_hf = _examples_to_hf_dataset(train_examples).map(
        lambda batch: prepare_train_features(
            batch,
            tokenizer,
            max_length=config.max_length,
            doc_stride=config.doc_stride,
        ),
        batched=True,
        remove_columns=["id", "doc_id", "title", "context", "question", "answers"],
    )

    eval_hf = None
    if val_examples:
        eval_hf = _examples_to_hf_dataset(val_examples).map(
            lambda batch: prepare_train_features(
                batch,
                tokenizer,
                max_length=config.max_length,
                doc_stride=config.doc_stride,
            ),
            batched=True,
            remove_columns=["id", "doc_id", "title", "context", "question", "answers"],
        )

    training_args = _build_training_args(
        output_dir=output_dir,
        num_train_epochs=config.num_train_epochs,
        learning_rate=config.learning_rate,
        train_batch_size=config.per_device_train_batch_size,
        eval_batch_size=config.per_device_eval_batch_size,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        seed=config.seed,
        use_fp16=use_fp16,
        has_eval=eval_hf is not None,
        max_steps=config.max_steps,
    )

    trainer = _build_trainer(
        model=model,
        args=training_args,
        train_dataset=train_hf,
        eval_dataset=eval_hf,
        tokenizer=tokenizer,
    )

    # Fine-tune öncesi zero-shot baseline değerlendirmesi (aynı val/test üzerinde adil kıyaslama)
    baseline_report: Dict[str, Any] = {}
    if config.eval_baseline:
        base_val = evaluate_model_on_examples(
            trainer,
            tokenizer,
            val_examples,
            max_length=config.max_length,
            doc_stride=config.doc_stride,
            allow_unanswerable=has_unanswerable,
            tune_threshold=has_unanswerable,
        )
        base_thr = base_val["null_score_diff_threshold"]
        base_test = evaluate_model_on_examples(
            trainer,
            tokenizer,
            test_examples,
            max_length=config.max_length,
            doc_stride=config.doc_stride,
            allow_unanswerable=has_unanswerable,
            null_score_diff_threshold=base_thr,
            tune_threshold=False,
        )
        baseline_report = {
            "null_score_diff_threshold": base_thr,
            "val_metrics": base_val["metrics"],
            "val_breakdown": base_val["breakdown"],
            "test_metrics": base_test["metrics"],
            "test_breakdown": base_test["breakdown"],
        }

    train_result = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Fine-tune sonrası: eşik YALNIZCA validation setinde kalibre edilir, test setinde sabit uygulanır
    val_eval = evaluate_model_on_examples(
        trainer,
        tokenizer,
        val_examples,
        max_length=config.max_length,
        doc_stride=config.doc_stride,
        allow_unanswerable=has_unanswerable,
        tune_threshold=has_unanswerable,
    )
    calibrated_thr = val_eval["null_score_diff_threshold"]
    test_eval = evaluate_model_on_examples(
        trainer,
        tokenizer,
        test_examples,
        max_length=config.max_length,
        doc_stride=config.doc_stride,
        allow_unanswerable=has_unanswerable,
        null_score_diff_threshold=calibrated_thr,
        tune_threshold=False,
    )

    # Çıkarım servisi (`from_pretrained`) için kalibre eşik ayarını checkpoint'e kaydet
    (output_dir / "qa_inference_config.json").write_text(
        json.dumps(
            {
                "allow_unanswerable": has_unanswerable,
                "null_score_diff_threshold": calibrated_thr,
                "max_length": config.max_length,
                "doc_stride": config.doc_stride,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = {
        "config": asdict(config),
        "train_runtime_sec": round(float(train_result.metrics.get("train_runtime", 0.0)), 2),
        "train_loss": round(float(train_result.metrics.get("train_loss", 0.0)), 4),
        "splits": {
            "train_count": len(train_examples),
            "train_docs": len({ex.doc_id for ex in train_examples}),
            "train_unanswerable": sum(1 for ex in train_examples if ex.is_impossible),
            "val_count": len(val_examples),
            "val_docs": len({ex.doc_id for ex in val_examples}),
            "val_unanswerable": sum(1 for ex in val_examples if ex.is_impossible),
            "test_count": len(test_examples),
            "test_docs": len({ex.doc_id for ex in test_examples}),
            "test_unanswerable": sum(1 for ex in test_examples if ex.is_impossible),
        },
        "stages": stage_reports,
        "baseline": baseline_report,
        "calibrated_null_threshold": calibrated_thr,
        "val_metrics": val_eval["metrics"],
        "val_breakdown": val_eval["breakdown"],
        "test_metrics": test_eval["metrics"],
        "test_breakdown": test_eval["breakdown"],
        "model_dir": str(output_dir),
    }
    (output_dir / "eval_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Türkçe Hukuk QA Transfer Learning ve Fine-Tuning aracı"
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_TURKISH_QA_MODEL,
        help="Başlangıç Hugging Face modeli (varsayılan: savasy/bert-base-turkish-squad)",
    )
    parser.add_argument(
        "--train-file",
        default=str(DEFAULT_LEGAL_QA_PATH),
        help="Hukuk SQuAD JSON veri seti yolu",
    )
    parser.add_argument("--val-file", default=None, help="Opsiyonel ayrı doğrulama SQuAD JSON yolu")
    parser.add_argument("--output-dir", default="checkpoints/qa_legal", help="Eğitilen model çıkış klasörü")
    parser.add_argument(
        "--pretrain-hf-dataset",
        default=None,
        help="Aşama-1 genel Türkçe QA HF veri seti (örn. google/xquad)",
    )
    parser.add_argument(
        "--pretrain-hf-config",
        default=None,
        help="Aşama-1 veri seti alt yapılandırması (örn. xquad.tr)",
    )
    parser.add_argument("--pretrain-epochs", type=float, default=2.0)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--doc-stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1, help="Dry-run adım sınırı (-1 = tam eğitim)")
    parser.add_argument("--skip-baseline", action="store_true", help="Zero-shot baseline ölçümünü atla")
    args = parser.parse_args()

    cfg = QATrainingConfig(
        model_name_or_path=args.model_name,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        pretrain_hf_dataset=args.pretrain_hf_dataset,
        pretrain_hf_config=args.pretrain_hf_config,
        pretrain_epochs=args.pretrain_epochs,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        max_length=args.max_length,
        doc_stride=args.doc_stride,
        seed=args.seed,
        max_steps=args.max_steps,
        eval_baseline=not args.skip_baseline,
    )
    summary = run_qa_training(cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
