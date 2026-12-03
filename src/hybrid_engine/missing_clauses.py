"""Faz 5 — Adım 1: Eksik Madde Tespiti (Hibrit: Başlık/Anahtar Kelime + NER + QA).

Sözleşme türüne (`kira`, `nda`) göre `data/rules/required_clauses.yaml` içindeki
zorunlu madde şablonlarını değerlendirir; yalnızca birebir kelime araması yerine
başlık sinyalleri, madde gövdesi eşleşmeleri, NER varlık kanıtları ve Faz 4 QA
standart denetim yanıtlarını birleştirerek eksik maddeleri tespit eder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import yaml

from src.hybrid_engine.schema import ClauseEntity, MissingClause, RiskLevel
from src.parser.models import Clause, ParsedContract
from src.parser.text_cleaner import turkish_lower

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_REQUIRED_CLAUSES_PATH = ROOT_DIR / "data" / "rules" / "required_clauses.yaml"


@dataclass(frozen=True)
class RequiredClauseRule:
    """Bir sözleşme türü için beklenen zorunlu madde şablonu."""

    rule_id: str
    title: str
    severity: RiskLevel
    reason: str
    recommendation: str
    title_keywords: Sequence[str] = field(default_factory=tuple)
    body_keywords: Sequence[str] = field(default_factory=tuple)
    min_body_hits: int = 1
    required_entities: Sequence[str] = field(default_factory=tuple)
    qa_question_ids: Sequence[str] = field(default_factory=tuple)


def load_required_clause_rules(
    yaml_path: str | Path = DEFAULT_REQUIRED_CLAUSES_PATH,
) -> Dict[str, List[RequiredClauseRule]]:
    """`required_clauses.yaml` dosyasından sözleşme türüne göre kuralları yükler."""
    path = Path(yaml_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rules_by_type: Dict[str, List[RequiredClauseRule]] = {}

    for contract_type, entries in raw.items():
        if contract_type == "version" or not isinstance(entries, list):
            continue
        parsed_rules: List[RequiredClauseRule] = []
        for item in entries:
            parsed_rules.append(
                RequiredClauseRule(
                    rule_id=str(item["rule_id"]),
                    title=str(item["title"]),
                    severity=str(item.get("severity", "medium")),  # type: ignore[arg-type]
                    reason=str(item["reason"]),
                    recommendation=str(item["recommendation"]),
                    title_keywords=tuple(turkish_lower(k) for k in item.get("title_keywords", [])),
                    body_keywords=tuple(turkish_lower(k) for k in item.get("body_keywords", [])),
                    min_body_hits=int(item.get("min_body_hits", 1)),
                    required_entities=tuple(str(e).upper() for e in item.get("required_entities", [])),
                    qa_question_ids=tuple(str(q) for q in item.get("qa_question_ids", [])),
                )
            )
        rules_by_type[turkish_lower(contract_type)] = parsed_rules

    return rules_by_type


def _extract_answered_qa_ids(
    audit_summary: Mapping[str, Any] | None,
    *,
    min_qa_score: float = 0.45,
) -> set[str]:
    """QA standart denetim özetinde yüksek güvenle yanıtlanmış soru kimliklerini toplar."""
    if not audit_summary:
        return set()
    answered: set[str] = set()
    for item in audit_summary.get("items", []):
        if (
            bool(item.get("is_found"))
            and str(item.get("answer", "")).strip()
            and float(item.get("score", 0.0)) >= min_qa_score
        ):
            answered.add(str(item.get("question_id", "")))
    return answered


def _normalize_clause_entities(
    entities_by_clause: Mapping[str, Sequence[ClauseEntity | Mapping[str, Any]]] | None,
) -> Dict[str, set[str]]:
    """Her madde numarası için NER tarafından bulunan varlık etiketlerini kümeleştirir."""
    result: Dict[str, set[str]] = {}
    if not entities_by_clause:
        return result
    for madde_no, items in entities_by_clause.items():
        labels: set[str] = set()
        for ent in items:
            if isinstance(ent, ClauseEntity):
                labels.add(ent.label.upper())
            elif isinstance(ent, Mapping) and "label" in ent:
                labels.add(str(ent["label"]).upper())
        result[str(madde_no)] = labels
    return result


def _is_rule_satisfied(
    rule: RequiredClauseRule,
    clauses: Sequence[Clause],
    full_text_low: str,
    entity_labels_by_clause: Mapping[str, set[str]],
    answered_qa_ids: set[str],
) -> bool:
    """Kuralın başlık, gövde, NER veya QA kanıtlarından en az biriyle karşılanıp karşılanmadığını kontrol eder."""
    # 1. Faz 4 QA semantik doğrulaması (standart soruya yüksek güvenli yanıt bulunduysa)
    if rule.qa_question_ids and any(qid in answered_qa_ids for qid in rule.qa_question_ids):
        return True

    # 2. Madde bazlı başlık + gövde + NER birleşik kontrolü
    for clause in clauses:
        header_low = turkish_lower(clause.baslik)
        body_low = turkish_lower(clause.metin)

        # Başlıkta güçlü sinyal varsa ve madde boş değilse
        if body_low.strip() and any(kw in header_low for kw in rule.title_keywords):
            return True

        body_hits = sum(1 for kw in rule.body_keywords if kw in body_low)
        if body_hits >= rule.min_body_hits:
            return True

        # Hibrit destek: Gövdede en az 1 anahtar kelime + aynı maddede beklenen NER varlığı
        if body_hits >= 1 and rule.required_entities:
            clause_labels = entity_labels_by_clause.get(str(clause.madde_no), set())
            if any(req in clause_labels for req in rule.required_entities):
                return True

    # 3. Başlangıç/giriş (preamble) veya maddelere bölünmemiş metin fallback'i
    if full_text_low:
        total_hits = sum(1 for kw in rule.body_keywords if kw in full_text_low)
        # Belge genelinde rastgele tek kelime eşleşmesini önlemek için en az max(2, min_body_hits)
        threshold = max(2, rule.min_body_hits) if len(rule.body_keywords) >= 2 else rule.min_body_hits
        if total_hits >= threshold:
            return True

    return False


def detect_missing_clauses(
    contract: ParsedContract,
    contract_type: str,
    *,
    entities_by_clause: Mapping[str, Sequence[ClauseEntity | Mapping[str, Any]]] | None = None,
    audit_summary: Mapping[str, Any] | None = None,
    rules_path: str | Path = DEFAULT_REQUIRED_CLAUSES_PATH,
    min_qa_score: float = 0.45,
) -> List[MissingClause]:
    """Sözleşmede bulunmayan zorunlu maddeleri tespit edip önem derecesine göre sıralar."""
    rules_bank = load_required_clause_rules(rules_path)
    resolved_type = turkish_lower(contract_type)
    rules = rules_bank.get(resolved_type)
    if not rules:
        return []

    answered_qa_ids = _extract_answered_qa_ids(audit_summary, min_qa_score=min_qa_score)
    entity_labels_by_clause = _normalize_clause_entities(entities_by_clause)
    full_text_low = turkish_lower(
        f"{contract.title}\n{contract.preamble}\n{contract.document.cleaned_text}"
    )

    missing: List[MissingClause] = []
    for rule in rules:
        if not _is_rule_satisfied(
            rule,
            contract.maddeler,
            full_text_low,
            entity_labels_by_clause,
            answered_qa_ids,
        ):
            missing.append(
                MissingClause(
                    rule_id=rule.rule_id,
                    title=rule.title,
                    severity=rule.severity,
                    reason=rule.reason,
                    recommendation=rule.recommendation,
                )
            )

    severity_order = {"high": 0, "medium": 1, "low": 2}
    missing.sort(key=lambda item: severity_order.get(item.severity, 3))
    return missing
