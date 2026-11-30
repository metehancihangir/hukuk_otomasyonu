"""Faz 4: Türkçe hukuk Soru-Cevap (QA) eğitimi, çıkarımı ve standart denetim modülü."""

from src.models.qa.dataset_utils import (
    QAExample,
    load_squad_examples,
    postprocess_qa_predictions,
    prepare_train_features,
    prepare_validation_features,
    split_qa_examples_by_document,
)
from src.models.qa.metrics import (
    compute_exact_match,
    compute_token_f1,
    evaluate_qa_breakdown,
    evaluate_qa_predictions,
    normalize_turkish_answer,
)
from src.models.qa.models import AuditItem, AuditQuestion, AuditSummary, QAAnswer
from src.models.qa.qa_inference import (
    HeuristicQAReader,
    LegalQAService,
    QAReader,
    TransformerQAReader,
)
from src.models.qa.retriever import (
    ClauseRetriever,
    RetrievedClause,
    chunk_long_text,
    evaluate_retriever_recall,
)
from src.models.qa.standard_audit import (
    detect_contract_type,
    load_standard_questions,
    run_standard_audit,
)
from src.models.qa.train import QATrainingConfig, run_qa_training

__all__ = [
    "AuditItem",
    "AuditQuestion",
    "AuditSummary",
    "ClauseRetriever",
    "HeuristicQAReader",
    "LegalQAService",
    "QAAnswer",
    "QAExample",
    "QAReader",
    "QATrainingConfig",
    "RetrievedClause",
    "TransformerQAReader",
    "chunk_long_text",
    "compute_exact_match",
    "compute_token_f1",
    "detect_contract_type",
    "evaluate_qa_breakdown",
    "evaluate_qa_predictions",
    "evaluate_retriever_recall",
    "load_squad_examples",
    "load_standard_questions",
    "normalize_turkish_answer",
    "postprocess_qa_predictions",
    "prepare_train_features",
    "prepare_validation_features",
    "run_qa_training",
    "run_standard_audit",
    "split_qa_examples_by_document",
]
