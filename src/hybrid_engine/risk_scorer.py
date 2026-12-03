"""Faz 5 — Adım 2: Hibrit Risk Skorlama (Kural Katmanı + NER `RISKLI_IFADE`/`CEZAI_SART`).

Her sözleşme maddesini hem `data/rules/risk_patterns.yaml` içindeki deterministik
hukuki risk kalıpları hem de Faz 3 NER modelinden gelen `RISKLI_IFADE` ve `CEZAI_SART`
tahminleriyle birlikte değerlendirerek açıklanabilir 0–100 risk puanı üretir.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import yaml

from src.hybrid_engine.schema import (
    ClauseEntity,
    RiskLevel,
    RiskSource,
    RiskyClause,
    score_to_risk_level,
)
from src.parser.models import Clause, ParsedContract
from src.parser.text_cleaner import turkish_lower

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_RISK_PATTERNS_PATH = ROOT_DIR / "data" / "rules" / "risk_patterns.yaml"

# Sayısal TBK kontrol regex'leri
_EXCESSIVE_DEPOSIT_RE = re.compile(
    r"\b([4-9]|[1-9]\d)\s*(?:aylık|ay)\s+(?:kira\s+bedeli\s+)?(?:tutarında\s+)?(?:depozito|güvence\s+bedeli)",
    re.IGNORECASE,
)
_EXCESSIVE_MONTHLY_INTEREST_RE = re.compile(
    r"aylık\s*(?:%\s*(\d+(?:[.,]\d+)?)|yüzde\s*(\d+(?:[.,]\d+)?))\s*(?:oranında\s+)?(?:gecikme\s+)?(?:faiz|ceza)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RiskPatternRule:
    """YAML dosyasından yüklenen tek bir risk kalıbı kuralı."""

    rule_id: str
    contract_types: Tuple[str, ...]
    base_score: int
    patterns: Tuple[re.Pattern[str], ...]
    explanation: str


def load_risk_pattern_rules(
    yaml_path: str | Path = DEFAULT_RISK_PATTERNS_PATH,
) -> List[RiskPatternRule]:
    """`risk_patterns.yaml` dosyasındaki kuralları derlenmiş regex'lerle yükler."""
    path = Path(yaml_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rules: List[RiskPatternRule] = []

    for item in raw.get("rules", []):
        compiled = tuple(
            re.compile(str(pat), re.IGNORECASE | re.DOTALL)
            for pat in item.get("patterns", [])
        )
        rules.append(
            RiskPatternRule(
                rule_id=str(item["rule_id"]),
                contract_types=tuple(turkish_lower(ct) for ct in item.get("contract_types", ["all"])),
                base_score=int(item.get("base_score", 60)),
                patterns=compiled,
                explanation=str(item["explanation"]),
            )
        )
    return rules


def _coerce_entities(
    raw_entities: Sequence[ClauseEntity | Mapping[str, Any]] | None,
) -> List[ClauseEntity]:
    """Sözlük veya `ClauseEntity` listesini standart `ClauseEntity` listesine çevirir."""
    result: List[ClauseEntity] = []
    if not raw_entities:
        return result
    for ent in raw_entities:
        if isinstance(ent, ClauseEntity):
            result.append(ent)
        elif isinstance(ent, Mapping):
            result.append(
                ClauseEntity(
                    text=str(ent.get("text", "")),
                    label=str(ent.get("label", "")).upper(),
                    score=float(ent.get("score", 0.0)),
                    start=int(ent.get("start", 0)),
                    end=int(ent.get("end", 0)),
                )
            )
    return result


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return max(a_start, b_start) < min(a_end, b_end)


def _rule_applies_to_type(rule: RiskPatternRule, contract_type: str) -> bool:
    ct = turkish_lower(contract_type)
    return "all" in rule.contract_types or ct in rule.contract_types


def _check_numeric_tbk_risks(
    clause: Clause,
    contract_type: str,
) -> List[Tuple[str, str, int, str, int, int]]:
    """Sayısal hukuki eşik kontrolleri (ör. >3 aylık depozito, >%5 aylık gecikme faizi)."""
    hits: List[Tuple[str, str, int, str, int, int]] = []
    text_low = turkish_lower(clause.metin)

    if turkish_lower(contract_type) in ("kira", "unknown"):
        m_dep = _EXCESSIVE_DEPOSIT_RE.search(text_low)
        if m_dep:
            months = int(m_dep.group(1))
            matched = clause.metin[m_dep.start() : m_dep.end()].strip()
            hits.append(
                (
                    "kira_excessive_deposit_tbk342",
                    matched,
                    82,
                    f"TBK m.342 uyarınca konut/çatılı işyeri kiralarında güvence bedeli 3 aylık kira bedelini aşamaz; maddede {months} aylık depozito öngörülmüştür.",
                    m_dep.start(),
                    m_dep.end(),
                )
            )

    m_int = _EXCESSIVE_MONTHLY_INTEREST_RE.search(text_low)
    if m_int:
        raw_num = (m_int.group(1) or m_int.group(2) or "0").replace(",", ".")
        rate = float(raw_num)
        if rate > 5.0:
            matched = clause.metin[m_int.start() : m_int.end()].strip()
            score = 80 if rate >= 10.0 else 65
            hits.append(
                (
                    "excessive_monthly_delay_interest",
                    matched,
                    score,
                    f"Aylık %{raw_num} gecikme faizi/ceza oranı piyasa ve TBK fahiş faiz sınırlarına göre aşırı yüksektir.",
                    m_int.start(),
                    m_int.end(),
                )
            )

    return hits


def score_contract_risks(
    contract: ParsedContract,
    contract_type: str,
    *,
    entities_by_clause: Mapping[str, Sequence[ClauseEntity | Mapping[str, Any]]] | None = None,
    rules_path: str | Path = DEFAULT_RISK_PATTERNS_PATH,
    ner_min_score: float = 0.55,
) -> Tuple[Dict[str, Tuple[int, RiskLevel]], List[RiskyClause]]:
    """Her madde için hibrit risk puanı (0–100) ve açıklanabilir `RiskyClause` listesi üretir.

    Returns:
        `(clause_scores, risky_clauses)`:
        - `clause_scores`: `{madde_no: (score_0_100, risk_level)}`
        - `risky_clauses`: Risk skoruna göre azalan sıralı bulgular
    """
    rules = load_risk_pattern_rules(rules_path)
    clause_scores: Dict[str, Tuple[int, RiskLevel]] = {}
    findings: List[RiskyClause] = []

    for clause in contract.maddeler:
        madde_no = str(clause.madde_no)
        text_low = turkish_lower(clause.metin)
        clause_entities = _coerce_entities((entities_by_clause or {}).get(madde_no))

        ner_risk_spans = [
            ent
            for ent in clause_entities
            if ent.label == "RISKLI_IFADE" and ent.score >= ner_min_score
        ]
        ner_penalty_spans = [
            ent
            for ent in clause_entities
            if ent.label == "CEZAI_SART" and ent.score >= ner_min_score
        ]

        matched_ner_indices: set[int] = set()
        clause_rule_hits: List[RiskyClause] = []
        has_penalty_rule_hit = False

        # 1. Kural tabanlı + sayısal TBK taraması
        raw_hits: List[Tuple[str, str, int, str, int, int]] = []
        for rule in rules:
            if not _rule_applies_to_type(rule, contract_type):
                continue
            for pat in rule.patterns:
                match = pat.search(text_low)
                if match:
                    matched_original = clause.metin[match.start() : match.end()].strip()
                    raw_hits.append(
                        (
                            rule.rule_id,
                            matched_original or match.group(0),
                            rule.base_score,
                            rule.explanation,
                            match.start(),
                            match.end(),
                        )
                    )
                    if "penalty" in rule.rule_id or "ceza" in rule.rule_id:
                        has_penalty_rule_hit = True
                    break

        raw_hits.extend(_check_numeric_tbk_risks(clause, contract_type))

        for rule_id, matched_text, base_score, explanation, m_start, m_end in raw_hits:
            source: RiskSource = "rule"
            final_score = base_score
            final_explanation = explanation

            # Kural eşleşmesini NER `RISKLI_IFADE` ile doğrula (Hibrit Sinerji)
            corroborating_scores: List[float] = []
            for idx, n_ent in enumerate(ner_risk_spans):
                if _spans_overlap(m_start, m_end, n_ent.start, n_ent.end) or (
                    turkish_lower(n_ent.text) in turkish_lower(matched_text)
                    or turkish_lower(matched_text) in turkish_lower(n_ent.text)
                ):
                    matched_ner_indices.add(idx)
                    corroborating_scores.append(n_ent.score)

            if corroborating_scores:
                best_ner = max(corroborating_scores)
                boost = min(12, int(round(best_ner * 12)))
                final_score = min(100, base_score + boost)
                source = "hybrid"
                final_explanation = (
                    f"{explanation} (Hem kural motoru hem NER RISKLI_IFADE modeli "
                    f"[{best_ner:.2f} güven] tarafından doğrulandı.)"
                )

            clause_rule_hits.append(
                RiskyClause(
                    madde_no=madde_no,
                    madde_baslik=clause.baslik,
                    matched_text=matched_text,
                    risk_level=score_to_risk_level(final_score),
                    risk_score=final_score,
                    source=source,
                    rule_id=rule_id,
                    explanation=final_explanation,
                )
            )

        # 2. Kural motorunun yakalamadığı saf NER `RISKLI_IFADE` bulguları
        for idx, n_ent in enumerate(ner_risk_spans):
            if idx in matched_ner_indices:
                continue
            ner_only_score = min(92, max(45, int(round(50 + n_ent.score * 30))))
            clause_rule_hits.append(
                RiskyClause(
                    madde_no=madde_no,
                    madde_baslik=clause.baslik,
                    matched_text=n_ent.text,
                    risk_level=score_to_risk_level(ner_only_score),
                    risk_score=ner_only_score,
                    source="ner",
                    rule_id=None,
                    explanation=(
                        f"NER derin öğrenme modeli bu ifadeyi yüksek olasılıkla RISKLI_IFADE "
                        f"olarak işaretledi (güven: {n_ent.score:.2f}); hukuki inceleme önerilir."
                    ),
                )
            )

        # 3. Kural eşleşmesi olmayan `CEZAI_SART` varlıkları için orta seviye dikkat uyarısı
        if ner_penalty_spans and not has_penalty_rule_hit:
            top_pen = max(ner_penalty_spans, key=lambda e: e.score)
            pen_score = min(64, max(38, int(round(38 + top_pen.score * 20))))
            clause_rule_hits.append(
                RiskyClause(
                    madde_no=madde_no,
                    madde_baslik=clause.baslik,
                    matched_text=top_pen.text,
                    risk_level=score_to_risk_level(pen_score),
                    risk_score=pen_score,
                    source="ner",
                    rule_id="ner_cezai_sart",
                    explanation=(
                        f"Maddede cezai şart/yaptırım ifadesi tespit edildi ('{top_pen.text}', "
                        f"güven: {top_pen.score:.2f}); tutar ve orantılılık kontrolü önerilir."
                    ),
                )
            )

        # Madde toplam risk skoru: en yüksek bulgu + ek bulgular için küçük artış
        if clause_rule_hits:
            sorted_hits = sorted(clause_rule_hits, key=lambda r: r.risk_score, reverse=True)
            top_score = sorted_hits[0].risk_score
            extra_bonus = min(15, 5 * (len(sorted_hits) - 1))
            clause_total = min(100, top_score + extra_bonus)
            clause_scores[madde_no] = (clause_total, score_to_risk_level(clause_total))
            findings.extend(sorted_hits)
        else:
            clause_scores[madde_no] = (0, "low")

    findings.sort(key=lambda item: (-item.risk_score, item.madde_no))
    return clause_scores, findings
