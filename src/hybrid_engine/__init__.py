"""Faz 5: Hibrit Motor — Eksik Madde, Risk Skorlama ve Mantıksal Çelişki Tespiti."""

from __future__ import annotations

from src.hybrid_engine.analyzer import HybridContractAnalyzer, compute_overall_risk_score
from src.hybrid_engine.contradiction_detector import detect_contradictions
from src.hybrid_engine.missing_clauses import (
    compute_semantic_similarity,
    detect_missing_clauses,
    load_required_clause_rules,
)
from src.hybrid_engine.risk_scorer import load_risk_pattern_rules, score_contract_risks
from src.hybrid_engine.schema import (
    AnalysisReport,
    AnalyzedClause,
    ClauseEntity,
    ClauseRef,
    Contradiction,
    DocumentInfo,
    MissingClause,
    RiskSummary,
    RiskyClause,
    TimingsMs,
    score_to_risk_level,
)

__all__ = [
    "AnalysisReport",
    "AnalyzedClause",
    "ClauseEntity",
    "ClauseRef",
    "Contradiction",
    "DocumentInfo",
    "HybridContractAnalyzer",
    "MissingClause",
    "RiskSummary",
    "RiskyClause",
    "TimingsMs",
    "compute_overall_risk_score",
    "compute_semantic_similarity",
    "detect_contradictions",
    "detect_missing_clauses",
    "load_required_clause_rules",
    "load_risk_pattern_rules",
    "score_contract_risks",
    "score_to_risk_level",
]
