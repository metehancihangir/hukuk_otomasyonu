"""Faz 5 — Adım 1: Eksik Madde Tespiti (Hibrit: Semantik Benzerlik + Anahtar Kelime + NER + QA).

Sözleşme türüne (`kira`, `nda`) göre `data/rules/required_clauses.yaml` içindeki
zorunlu madde şablonlarını değerlendirir; başlık/gövde anahtar kelimeleri, Türkçe
eklere dayanıklı karakter n-gram + kelime TF-IDF kosinüs semantik benzerliği,
NER varlık kanıtları ve Faz 4 QA standart denetim yanıtlarını birleştirir.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import yaml

from src.hybrid_engine.schema import ClauseEntity, MissingClause, RiskLevel
from src.parser.models import Clause, ParsedContract
from src.parser.text_cleaner import turkish_lower

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_REQUIRED_CLAUSES_PATH = ROOT_DIR / "data" / "rules" / "required_clauses.yaml"

_WORD_RE = re.compile(r"[a-zçğıöşü]{3,}")
_TR_STOPWORDS = frozenset(
    {
        "ile",
        "veya",
        "için",
        "olan",
        "olarak",
        "işbu",
        "sözleşme",
        "sözleşmenin",
        "sözleşmede",
        "madde",
        "taraf",
        "taraflar",
        "tarafların",
        "göre",
        "kadar",
        "ancak",
        "fakat",
        "dair",
        "ilgili",
        "üzerine",
        "üzere",
        "hakkında",
        "her",
        "tüm",
        "bir",
        "halinde",
        "durumunda",
        "edilir",
        "edilecektir",
        "olacaktır",
    }
)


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
    semantic_reference: str = ""


def _extract_semantic_features(text: str) -> Counter[str]:
    """Türkçe ek çeşitliliğine dayanıklı kelime + karakter 4-gram özellik vektörü çıkarır."""
    low = turkish_lower(text)
    words = [w for w in _WORD_RE.findall(low) if w not in _TR_STOPWORDS]
    feats: Counter[str] = Counter()
    for w in words:
        feats[f"w:{w}"] += 2.0  # Tam kelime eşleşmesine yüksek ağırlık
        if len(w) >= 5:
            # Türkçe kök/gövde yakınsaması (ilk 5 karakter + kayan 4-gramlar)
            feats[f"stem:{w[:5]}"] += 1.5
            for idx in range(len(w) - 3):
                feats[f"c4:{w[idx : idx + 4]}"] += 0.5
    return feats


def compute_semantic_similarity(text_a: str, text_b: str) -> float:
    """İki Türkçe hukuk metni arasında kelime + gövde/4-gram kosinüs benzerliği (0.0–1.0) hesaplar."""
    va = _extract_semantic_features(text_a)
    vb = _extract_semantic_features(text_b)
    if not va or not vb:
        return 0.0
    common = set(va.keys()) & set(vb.keys())
    if not common:
        return 0.0
    dot = sum(va[k] * vb[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in va.values()))
    norm_b = math.sqrt(sum(v * v for v in vb.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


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
                    semantic_reference=str(item.get("semantic_reference", "")),
                )
            )
        rules_by_type[turkish_lower(contract_type)] = parsed_rules

    return rules_by_type


def _extract_answered_qa_items(
    audit_summary: Mapping[str, Any] | None,
    *,
    min_qa_score: float = 0.85,
) -> Dict[str, List[Mapping[str, Any]]]:
    """QA standart denetim özetinde yüksek güvenle yanıtlanmış öğeleri soru kimliğine göre gruplar."""
    if not audit_summary:
        return {}
    answered: Dict[str, List[Mapping[str, Any]]] = {}
    for item in audit_summary.get("items", []):
        if (
            bool(item.get("is_found"))
            and str(item.get("answer", "")).strip()
            and float(item.get("score", 0.0)) >= min_qa_score
        ):
            qid = str(item.get("question_id", ""))
            answered.setdefault(qid, []).append(item)
    return answered


def _qa_item_corroborates_rule(
    rule: RequiredClauseRule,
    item: Mapping[str, Any],
    clause_map: Mapping[str, Clause],
) -> bool:
    """QA yanıtının ilgisiz bir maddeden yanlış çekilmediğini domain sinyalleriyle doğrular."""
    ans_low = turkish_lower(str(item.get("answer", "")))
    m_no = item.get("madde_no")
    clause_text = ""
    if m_no is not None and str(m_no) in clause_map:
        cl = clause_map[str(m_no)]
        clause_text = turkish_lower(f"{cl.baslik} {cl.metin}")

    combined = f"{ans_low} {clause_text}".strip()
    if any(kw in combined for kw in rule.title_keywords):
        return True
    if any(kw in ans_low for kw in rule.body_keywords):
        return True
    if rule.semantic_reference and compute_semantic_similarity(combined, rule.semantic_reference) >= 0.20:
        return True
    return False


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
    answered_qa_items: Mapping[str, Sequence[Mapping[str, Any]]],
    clause_map: Mapping[str, Clause],
    *,
    semantic_threshold: float = 0.36,
) -> bool:
    """Kuralın QA, başlık, gövde, NER veya semantik benzerlik kanıtlarıyla karşılanmasını kontrol eder."""
    # 1. Faz 4 QA semantik doğrulaması (yüksek güven + domain çapraz doğrulaması)
    for qid in rule.qa_question_ids:
        for item in answered_qa_items.get(qid, ()):
            if _qa_item_corroborates_rule(rule, item, clause_map):
                return True

    # 2. Madde bazlı başlık + gövde + NER + semantik benzerlik kontrolü
    for clause in clauses:
        header_low = turkish_lower(clause.baslik)
        body_low = turkish_lower(clause.metin)
        if not body_low.strip():
            continue

        if any(kw in header_low for kw in rule.title_keywords):
            return True

        body_hits = sum(1 for kw in rule.body_keywords if kw in body_low)
        if body_hits >= rule.min_body_hits:
            return True

        # Hibrit NER desteği: en az 1 anahtar kelime + beklenen NER varlığı
        if body_hits >= 1 and rule.required_entities:
            clause_labels = entity_labels_by_clause.get(str(clause.madde_no), set())
            if any(req in clause_labels for req in rule.required_entities):
                return True

        # Semantik benzerlik katmanı: farklı ifade/eklerle yazılmış eşdeğer madde tespiti
        if rule.semantic_reference:
            sim = compute_semantic_similarity(f"{clause.baslik} {clause.metin}", rule.semantic_reference)
            if sim >= semantic_threshold:
                return True

    # 3. Başlangıç/giriş (preamble) veya maddelere bölünmemiş metin fallback'i
    if full_text_low:
        total_hits = sum(1 for kw in rule.body_keywords if kw in full_text_low)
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
    min_qa_score: float = 0.85,
    semantic_threshold: float = 0.36,
) -> List[MissingClause]:
    """Sözleşmede bulunmayan zorunlu maddeleri tespit edip önem derecesine göre sıralar."""
    rules_bank = load_required_clause_rules(rules_path)
    resolved_type = turkish_lower(contract_type)
    rules = rules_bank.get(resolved_type)
    if not rules:
        return []

    answered_qa_items = _extract_answered_qa_items(audit_summary, min_qa_score=min_qa_score)
    entity_labels_by_clause = _normalize_clause_entities(entities_by_clause)
    clause_map = {str(c.madde_no): c for c in contract.maddeler}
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
            answered_qa_items,
            clause_map,
            semantic_threshold=semantic_threshold,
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
