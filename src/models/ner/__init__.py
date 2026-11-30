"""Türkçe hukuk NER (Named Entity Recognition) modülü."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.models.ner.ner_inference import (
        EntityPrediction,
        LegalNERPredictor,
        merge_bio_spans,
    )

__all__ = [
    "EntityPrediction",
    "LegalNERPredictor",
    "merge_bio_spans",
]


def __getattr__(name: str) -> Any:
    # Lazy export: `python -m src.models.ner.ner_inference` çalıştırıldığında
    # runpy'nin RuntimeWarning üretmesini önler.
    if name in __all__:
        from src.models.ner import ner_inference

        return getattr(ner_inference, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
