"""Faz 6: FastAPI backend servisleri ve dışa aktarma modülü."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.api.main import app, create_app
    from src.api.services import AnalysisSession, ContractAnalysisService

__all__ = [
    "AnalysisSession",
    "ContractAnalysisService",
    "app",
    "create_app",
]


def __getattr__(name: str) -> Any:
    if name in {"app", "create_app"}:
        from src.api import main

        return getattr(main, name)
    if name in {"AnalysisSession", "ContractAnalysisService"}:
        from src.api import services

        return getattr(services, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
