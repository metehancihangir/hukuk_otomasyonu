"""Faz 5 — Adım 3a: Mantıksal Çelişki Tespiti (Süre, Tarih, Tutar, Yetki, Fesih).

Sözleşme maddeleri ile Faz 3 NER (`SURE`, `TARIH`, `TUTAR`, `CEZAI_SART`,
`YETKILI_MAHKEME`) ve Faz 4 QA (`AuditSummary`) çıktılarından normalize edilmiş
sayısal, zamansal ve hukuki değerler çıkarır; farklı maddeler arasındaki çelişkileri
her iki maddeyi referans (`clause_a`, `clause_b`) göstererek açıklar.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from src.hybrid_engine.schema import ClauseEntity, ClauseRef, Contradiction
from src.parser.models import Clause, ParsedContract
from src.parser.text_cleaner import turkish_lower

# --- Türkçe sayı kelimeleri ---
_TR_NUMBER_WORDS: Dict[str, int] = {
    "bir": 1,
    "iki": 2,
    "üç": 3,
    "dört": 4,
    "beş": 5,
    "altı": 6,
    "yedi": 7,
    "sekiz": 8,
    "dokuz": 9,
    "on": 10,
    "on iki": 12,
    "oniki": 12,
    "on beş": 15,
    "onbeş": 15,
    "yirmi": 20,
    "yirmi dört": 24,
    "yirmidört": 24,
    "otuz": 30,
    "otuz altı": 36,
    "kırk beş": 45,
    "altmış": 60,
    "doksan": 90,
}

# --- Süre kalıpları ---
_DURATION_RE = re.compile(
    r"\b(\d+|on\s+iki|yirmi\s+dört|otuz\s+altı|on\s+beş|kırk\s+beş|bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on|yirmi|otuz|altmış|doksan)\s*(yıl|sene|ay|gün)\b",
    re.IGNORECASE,
)
_CONTRACT_DURATION_CUES = (
    "sözleşme süresi",
    "kira süresi",
    "süre ile geçerlidir",
    "süreyle geçerlidir",
    "boyunca geçerlidir",
    "süresince geçerlidir",
    "yürürlükte kalır",
    "yürürlükte kalacaktır",
    "süresi boyunca",
    "süre olarak kararlaştırılmıştır",
    "müddetle",
)
_CONFIDENTIALITY_DURATION_CUES = (
    "gizlilik yükümlülüğü",
    "gizli tutulacak",
    "gizlilik süresi",
    "sona ermesinden itibaren",
    "sona ermesini takiben",
)
_DURATION_EXCLUDE_CUES = (
    "tüfe",
    "ortalama",
    "önce",
    "önceden",
    "ihbar",
    "bildirim",
    "iade",
    "imha",
    "gecikme",
    "depozito",
    "güvence bedeli",
)

# --- Tarih kalıpları ---
_DATE_RE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b")
_START_DATE_CUES = ("başlangıç", "başlamak üzere", "tarihinde başlar", "yürürlüğe girer", "itibaren geçerli")
_END_DATE_CUES = ("bitiş", "sona erer", "sona erecek", "tarihine kadar", "tarihinde biter")

# --- Tutar kalıpları ---
_MONEY_RE = re.compile(
    r"\b(\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?|\d+(?:,\d{1,2})?)\s*(tl|türk\s+lirası|₺|usd|dolar|\$|eur|euro|€)\b",
    re.IGNORECASE,
)
_CURRENCY_NORM = {
    "tl": "TRY",
    "türk lirası": "TRY",
    "₺": "TRY",
    "usd": "USD",
    "dolar": "USD",
    "$": "USD",
    "eur": "EUR",
    "euro": "EUR",
    "€": "EUR",
}
_INSTALLMENT_CUE_RE = re.compile(r"\b(?:\d+\.\s*taksit|taksit|ödeme\s+planı|peşinat)\b", re.IGNORECASE)

# --- Yetki / Hukuk kalıpları ---
_JURISDICTION_CONTEXT_CUES = (
    "mahkeme",
    "icra dairesi",
    "icra daireleri",
    "yetkilidir",
    "yetkili",
    "uyuşmazlık",
    "tahkim",
    "uygulanacak hukuk",
)
_TR_CITIES = (
    "istanbul",
    "ankara",
    "izmir",
    "bursa",
    "antalya",
    "adana",
    "konya",
    "kocaeli",
    "gaziantep",
    "mersin",
    "eskişehir",
    "kayseri",
    "trabzon",
    "samsun",
    "diyarbakır",
    "denizli",
    "muğla",
    "sakarya",
    "tekirdağ",
    "aydın",
    "balıkesir",
    "manisa",
    "hatay",
)
_FOREIGN_LAW_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("ingiliz hukuku", "İngiliz Hukuku"),
    ("amerikan hukuku", "Amerikan Hukuku"),
    ("isviçre hukuku", "İsviçre Hukuku"),
    ("alman hukuku", "Alman Hukuku"),
    ("fransız hukuku", "Fransız Hukuku"),
    ("yabancı hukuk", "Yabancı Hukuk"),
)
_ARBITRATION_CUES = ("tahkim", "istac", "icc tahkim", "hakem heyeti")

# --- Fesih kalıpları ---
_TERMINATION_CONTEXT_CUES = ("fesih", "feshedebilir", "feshedilebilir", "sona erdir", "ihbar")
_NOTICE_DURATION_RE = re.compile(
    r"(?:en\s+az\s+)?(\d+|bir|iki|üç|dört|beş|altı|on\s+beş|onbeş|otuz|kırk\s+beş|altmış|doksan)\s*(gün|ay)\s*(?:önce|önceden|öncesinden)\s*(?:yazılı\s+)?(?:bildirim|ihbar)",
    re.IGNORECASE,
)
_IMMEDIATE_NO_CAUSE_RE = re.compile(
    r"(?:bildirimsiz|ihbarsız|süre\s+beklemeksizin|herhangi\s+bir\s+(?:gerekçe|sebep|bildirim)\s+(?:göstermeksizin|olmaksızın)).{0,50}(?:derhal\s+)?(?:feshedebilir|fesih|sona\s+erdirebilir)",
    re.IGNORECASE,
)


def _tr_title(text: str) -> str:
    """Türkçe baş harf büyütme (`istanbul` -> `İstanbul`, `izmir` -> `İzmir`)."""
    if not text:
        return text
    first_map = {"i": "İ", "ı": "I", "ğ": "Ğ", "ü": "Ü", "ş": "Ş", "ö": "Ö", "ç": "Ç"}
    words = text.split()
    out: List[str] = []
    for w in words:
        first = first_map.get(w[0], w[0].upper())
        out.append(first + w[1:])
    return " ".join(out)


def _make_excerpt(text: str, max_len: int = 180) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


def _clause_ref(clause: Clause, excerpt: str | None = None) -> ClauseRef:
    return ClauseRef(
        madde_no=str(clause.madde_no),
        baslik=clause.baslik,
        excerpt=_make_excerpt(excerpt if excerpt is not None else clause.metin),
    )


def _split_sentences(text: str) -> List[str]:
    """Kısaltmaları (`T.C.`, `m.347`) bölmeden cümlelere ayırır."""
    protected = re.sub(r"\b([A-ZÇĞİÖŞÜa-zçğıöşü]{1,3})\.(?=\s*[A-ZÇĞİÖŞÜ0-9])", r"\1<DOT>", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _parse_tr_number(raw: str) -> int | None:
    low = turkish_lower(" ".join(raw.split()))
    if low.isdigit():
        return int(low)
    return _TR_NUMBER_WORDS.get(low)


def _duration_to_months(value: int, unit: str) -> float:
    u = turkish_lower(unit)
    if u in ("yıl", "sene"):
        return float(value * 12)
    if u == "ay":
        return float(value)
    if u == "gün":
        return round(value / 30.0, 2)
    return float(value)


def _duration_to_days(value: int, unit: str) -> int:
    u = turkish_lower(unit)
    if u in ("yıl", "sene"):
        return value * 365
    if u == "ay":
        return value * 30
    return value


def _parse_money_value(raw_num: str) -> float:
    cleaned = raw_num.strip()
    if "." in cleaned and "," in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    elif "." in cleaned:
        parts = cleaned.split(".")
        if all(len(p) == 3 for p in parts[1:]):
            cleaned = cleaned.replace(".", "")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    return float(cleaned)


def _normalize_currency(raw_cur: str) -> str:
    key = turkish_lower(" ".join(raw_cur.split()))
    return _CURRENCY_NORM.get(key, key.upper())


def _coerce_entities_map(
    entities_by_clause: Mapping[str, Sequence[ClauseEntity | Mapping[str, Any]]] | None,
) -> Dict[str, List[ClauseEntity]]:
    normalized: Dict[str, List[ClauseEntity]] = {}
    if not entities_by_clause:
        return normalized
    for madde_no, items in entities_by_clause.items():
        bucket: List[ClauseEntity] = []
        for ent in items:
            if isinstance(ent, ClauseEntity):
                bucket.append(ent)
            elif isinstance(ent, Mapping) and "label" in ent:
                bucket.append(
                    ClauseEntity(
                        text=str(ent.get("text", "")),
                        label=str(ent["label"]).upper(),
                        score=float(ent.get("score", 0.0)),
                        start=int(ent.get("start", 0)),
                        end=int(ent.get("end", 0)),
                    )
                )
        normalized[str(madde_no)] = bucket
    return normalized


def _iter_valid_qa_items(
    audit_summary: Mapping[str, Any] | None,
    clause_map: Mapping[str, Clause],
    *,
    min_score: float = 0.50,
) -> List[Tuple[str, str, Clause]]:
    """QA standart denetiminden yüksek güvenli `(question_id, answer, clause)` kayıtlarını döndürür."""
    if not audit_summary:
        return []
    out: List[Tuple[str, str, Clause]] = []
    for item in audit_summary.get("items", []):
        if not item.get("is_found"):
            continue
        if float(item.get("score", 0.0)) < min_score:
            continue
        answer = str(item.get("answer", "")).strip()
        m_no = item.get("madde_no")
        if not answer or m_no is None:
            continue
        clause = clause_map.get(str(m_no))
        if clause is None:
            continue
        out.append((str(item.get("question_id", "")), answer, clause))
    return out


# =====================================================================
# 1. Süre Çelişkisi (Kural + NER `SURE` + QA `kira_q05`/`nda_q03`)
# =====================================================================


@dataclass
class _DurationClaim:
    clause: Clause
    scope: str  # "contract" | "confidentiality"
    months: float  # -1.0 -> süresiz
    raw_text: str
    sentence: str


def _detect_duration_contradictions(
    clauses: Sequence[Clause],
    entities_map: Mapping[str, Sequence[ClauseEntity]],
    qa_items: Sequence[Tuple[str, str, Clause]],
) -> List[Contradiction]:
    claims: List[_DurationClaim] = []
    seen_claims: set[Tuple[str, str, float]] = set()

    def _add_claim(clause: Clause, scope: str, months: float, raw_text: str, sentence: str) -> None:
        key = (str(clause.madde_no), scope, round(months, 1))
        if key not in seen_claims:
            seen_claims.add(key)
            claims.append(_DurationClaim(clause, scope, months, raw_text, sentence))

    # A) Kural tabanlı metin taraması
    for clause in clauses:
        header_low = turkish_lower(clause.baslik)
        for sentence in _split_sentences(clause.metin):
            s_low = turkish_lower(sentence)
            if any(ex in s_low for ex in _DURATION_EXCLUDE_CUES):
                continue

            is_conf = any(cue in s_low for cue in _CONFIDENTIALITY_DURATION_CUES)
            is_contract = any(cue in s_low for cue in _CONTRACT_DURATION_CUES) or (
                any(k in header_low for k in ("süre", "yürürlük")) and ("sözleşme" in s_low or "kira" in s_low)
            )
            if not is_conf and not is_contract:
                continue

            scope = "confidentiality" if is_conf else "contract"
            if scope == "confidentiality" and any(w in s_low for w in ("süresiz", "ilelebet", "zaman sınırı olmaksızın")):
                _add_claim(clause, scope, -1.0, "süresiz", sentence)
                continue

            for m in _DURATION_RE.finditer(s_low):
                num = _parse_tr_number(m.group(1))
                unit = m.group(2)
                if num is None or num <= 0:
                    continue
                months = _duration_to_months(num, unit)
                if months < 1.0:
                    continue
                _add_claim(clause, scope, months, sentence[m.start() : m.end()], sentence)
                break

        # B) NER `SURE` varlık zenginleştirmesi
        clause_low = turkish_lower(clause.metin)
        if not any(ex in clause_low for ex in _DURATION_EXCLUDE_CUES):
            ner_scope = (
                "confidentiality"
                if any(cue in clause_low for cue in _CONFIDENTIALITY_DURATION_CUES)
                else ("contract" if any(k in header_low or k in clause_low for k in ("süre", "geçerli", "yürürlük")) else None)
            )
            if ner_scope:
                for ent in entities_map.get(str(clause.madde_no), ()):
                    if ent.label != "SURE" or ent.score < 0.55:
                        continue
                    m = _DURATION_RE.search(turkish_lower(ent.text))
                    if m:
                        num = _parse_tr_number(m.group(1))
                        if num and num > 0:
                            months = _duration_to_months(num, m.group(2))
                            if months >= 1.0:
                                _add_claim(clause, ner_scope, months, ent.text, clause.metin)

    # C) QA standart denetim yanıtları (`kira_q05` -> sözleşme süresi, `nda_q03` -> gizlilik süresi)
    for qid, answer, clause in qa_items:
        if qid not in ("kira_q05", "nda_q03"):
            continue
        scope = "confidentiality" if qid == "nda_q03" else "contract"
        ans_low = turkish_lower(answer)
        if scope == "confidentiality" and any(w in ans_low for w in ("süresiz", "ilelebet")):
            _add_claim(clause, scope, -1.0, answer, clause.metin)
            continue
        m = _DURATION_RE.search(ans_low)
        if m:
            num = _parse_tr_number(m.group(1))
            if num and num > 0:
                months = _duration_to_months(num, m.group(2))
                if months >= 1.0:
                    _add_claim(clause, scope, months, answer, clause.metin)

    contradictions: List[Contradiction] = []
    seen_pairs: set[Tuple[str, str, str]] = set()

    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            a, b = claims[i], claims[j]
            if a.scope != b.scope:
                continue
            if str(a.clause.madde_no) == str(b.clause.madde_no):
                continue
            if abs(a.months - b.months) <= 0.5:
                continue
            pair_key = (a.scope, str(a.clause.madde_no), str(b.clause.madde_no))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            scope_tr = "gizlilik süresi" if a.scope == "confidentiality" else "sözleşme süresi"
            a_desc = "süresiz" if a.months < 0 else f"'{a.raw_text}' ({a.months:g} ay)"
            b_desc = "süresiz" if b.months < 0 else f"'{b.raw_text}' ({b.months:g} ay)"
            contradictions.append(
                Contradiction(
                    contradiction_id=f"contra_duration_{len(contradictions) + 1}",
                    category="duration",
                    severity="high",
                    clause_a=_clause_ref(a.clause, a.sentence),
                    clause_b=_clause_ref(b.clause, b.sentence),
                    explanation=(
                        f"Madde {a.clause.madde_no} içinde belirtilen {scope_tr} {a_desc} ile "
                        f"Madde {b.clause.madde_no} içindeki {b_desc} birbiriyle çelişmektedir."
                    ),
                )
            )
    return contradictions


# =====================================================================
# 2. Tarih Çelişkisi (Kural + NER `TARIH` + QA `kira_q04`/`nda_q02`)
# =====================================================================


@dataclass
class _DateClaim:
    clause: Clause
    role: str  # "start" | "end"
    date_val: dt.date
    raw_text: str
    sentence: str


def _parse_date(day_s: str, month_s: str, year_s: str) -> dt.date | None:
    try:
        return dt.date(int(year_s), int(month_s), int(day_s))
    except ValueError:
        return None


def _detect_date_contradictions(
    clauses: Sequence[Clause],
    entities_map: Mapping[str, Sequence[ClauseEntity]],
    qa_items: Sequence[Tuple[str, str, Clause]],
) -> List[Contradiction]:
    claims: List[_DateClaim] = []
    seen_claims: set[Tuple[str, str, dt.date]] = set()

    def _add_claim(clause: Clause, role: str, d_val: dt.date, raw: str, sent: str) -> None:
        key = (str(clause.madde_no), role, d_val)
        if key not in seen_claims:
            seen_claims.add(key)
            claims.append(_DateClaim(clause, role, d_val, raw, sent))

    for clause in clauses:
        for sentence in _split_sentences(clause.metin):
            s_low = turkish_lower(sentence)
            has_start = any(c in s_low for c in _START_DATE_CUES)
            has_end = any(c in s_low for c in _END_DATE_CUES)
            if not has_start and not has_end:
                continue

            matches = list(_DATE_RE.finditer(sentence))
            if not matches:
                continue

            if has_start and has_end and len(matches) >= 2:
                d1 = _parse_date(*matches[0].groups())
                d2 = _parse_date(*matches[1].groups())
                if d1:
                    _add_claim(clause, "start", d1, matches[0].group(0), sentence)
                if d2:
                    _add_claim(clause, "end", d2, matches[1].group(0), sentence)
            else:
                role = "start" if has_start else "end"
                d = _parse_date(*matches[0].groups())
                if d:
                    _add_claim(clause, role, d, matches[0].group(0), sentence)

        # NER `TARIH` zenginleştirmesi
        clause_low = turkish_lower(clause.metin)
        role_hint = (
            "start"
            if any(c in clause_low for c in _START_DATE_CUES)
            else ("end" if any(c in clause_low for c in _END_DATE_CUES) else None)
        )
        if role_hint:
            for ent in entities_map.get(str(clause.madde_no), ()):
                if ent.label != "TARIH" or ent.score < 0.55:
                    continue
                m = _DATE_RE.search(ent.text)
                if m:
                    d = _parse_date(*m.groups())
                    if d:
                        _add_claim(clause, role_hint, d, ent.text, clause.metin)

    # QA başlangıç tarihi yanıtları (`kira_q04`, `nda_q02`)
    for qid, answer, clause in qa_items:
        if qid not in ("kira_q04", "nda_q02"):
            continue
        m = _DATE_RE.search(answer)
        if m:
            d = _parse_date(*m.groups())
            if d:
                _add_claim(clause, "start", d, answer, clause.metin)

    contradictions: List[Contradiction] = []
    seen: set[Tuple[str, str, str]] = set()

    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            a, b = claims[i], claims[j]
            if a.role == b.role and str(a.clause.madde_no) != str(b.clause.madde_no) and a.date_val != b.date_val:
                key = (f"same_{a.role}", str(a.clause.madde_no), str(b.clause.madde_no))
                if key not in seen:
                    seen.add(key)
                    role_tr = "başlangıç tarihi" if a.role == "start" else "bitiş tarihi"
                    contradictions.append(
                        Contradiction(
                            contradiction_id=f"contra_date_{len(contradictions) + 1}",
                            category="date",
                            severity="high",
                            clause_a=_clause_ref(a.clause, a.sentence),
                            clause_b=_clause_ref(b.clause, b.sentence),
                            explanation=(
                                f"Madde {a.clause.madde_no}'deki {role_tr} ({a.raw_text}) ile "
                                f"Madde {b.clause.madde_no}'deki {role_tr} ({b.raw_text}) çelişmektedir."
                            ),
                        )
                    )
            if {a.role, b.role} == {"start", "end"}:
                start_c = a if a.role == "start" else b
                end_c = b if a.role == "start" else a
                if start_c.date_val > end_c.date_val:
                    key = ("order", str(start_c.clause.madde_no), str(end_c.clause.madde_no))
                    if key not in seen:
                        seen.add(key)
                        contradictions.append(
                            Contradiction(
                                contradiction_id=f"contra_date_{len(contradictions) + 1}",
                                category="date",
                                severity="high",
                                clause_a=_clause_ref(start_c.clause, start_c.sentence),
                                clause_b=_clause_ref(end_c.clause, end_c.sentence),
                                explanation=(
                                    f"Başlangıç tarihi ({start_c.raw_text}, Madde {start_c.clause.madde_no}), "
                                    f"bitiş tarihinden ({end_c.raw_text}, Madde {end_c.clause.madde_no}) daha sonradır."
                                ),
                            )
                        )
    return contradictions


# =====================================================================
# 3. Para / Tutar Çelişkisi (Kural + NER `TUTAR`/`CEZAI_SART` + QA)
# =====================================================================


@dataclass
class _MoneyClaim:
    clause: Clause
    role: str  # "monthly_rent" | "annual_rent" | "total_amount" | "deposit" | "penalty"
    amount: float
    currency: str
    raw_text: str
    sentence: str


def _classify_money_role(sentence_low: str, header_low: str) -> str | None:
    if any(k in sentence_low for k in ("depozito", "güvence bedeli", "teminat")):
        return "deposit"
    if any(k in sentence_low for k in ("cezai şart", "ceza bedeli")):
        return "penalty"
    if any(k in sentence_low for k in ("aylık", "her ay")) and any(
        k in sentence_low or k in header_low for k in ("kira", "bedel")
    ):
        return "monthly_rent"
    if any(k in sentence_low for k in ("yıllık kira", "yıllık bedel", "bir yıllık kira")):
        return "annual_rent"
    if any(k in sentence_low for k in ("toplam bedel", "toplam tutar", "toplam sözleşme bedeli", "toplam ücret")):
        return "total_amount"
    return None


def _detect_amount_contradictions(
    clauses: Sequence[Clause],
    entities_map: Mapping[str, Sequence[ClauseEntity]],
    qa_items: Sequence[Tuple[str, str, Clause]],
) -> List[Contradiction]:
    claims: List[_MoneyClaim] = []
    seen_claims: set[Tuple[str, str, str, float]] = set()
    installment_totals: List[Tuple[Clause, str, float, str]] = []

    def _add_claim(clause: Clause, role: str, amount: float, currency: str, raw: str, sent: str) -> None:
        key = (str(clause.madde_no), role, currency, round(amount, 2))
        if key not in seen_claims:
            seen_claims.add(key)
            claims.append(_MoneyClaim(clause, role, amount, currency, raw, sent))

    for clause in clauses:
        header_low = turkish_lower(clause.baslik)
        clause_low = turkish_lower(clause.metin)

        # Ödeme tablosu / taksit toplamı kontrolü
        if _INSTALLMENT_CUE_RE.search(clause_low):
            inst_matches = list(_MONEY_RE.finditer(clause.metin))
            if len(inst_matches) >= 2:
                taksit_vals: Dict[str, List[float]] = {}
                for sent in _split_sentences(clause.metin):
                    if _INSTALLMENT_CUE_RE.search(turkish_lower(sent)) and "toplam" not in turkish_lower(sent):
                        for mm in _MONEY_RE.finditer(sent):
                            cur = _normalize_currency(mm.group(2))
                            taksit_vals.setdefault(cur, []).append(_parse_money_value(mm.group(1)))
                for cur, vals in taksit_vals.items():
                    if len(vals) >= 2:
                        installment_totals.append((clause, cur, sum(vals), clause.metin))

        for sentence in _split_sentences(clause.metin):
            s_low = turkish_lower(sentence)
            role = _classify_money_role(s_low, header_low)
            if not role:
                continue
            m = _MONEY_RE.search(sentence)
            if not m:
                continue
            amount = _parse_money_value(m.group(1))
            currency = _normalize_currency(m.group(2))
            if amount <= 0:
                continue
            _add_claim(clause, role, amount, currency, m.group(0), sentence)

        # NER `TUTAR` / `CEZAI_SART` zenginleştirmesi
        clause_role = _classify_money_role(clause_low, header_low)
        for ent in entities_map.get(str(clause.madde_no), ()):
            if ent.label not in ("TUTAR", "CEZAI_SART") or ent.score < 0.55:
                continue
            role = "penalty" if ent.label == "CEZAI_SART" else clause_role
            if not role:
                continue
            m = _MONEY_RE.search(ent.text)
            if m:
                amount = _parse_money_value(m.group(1))
                currency = _normalize_currency(m.group(2))
                if amount > 0:
                    _add_claim(clause, role, amount, currency, ent.text, clause.metin)

    # QA tutar yanıtları (`kira_q02` -> aylık kira, `kira_q06` -> depozito, `nda_q07` -> cezai şart)
    qa_role_map = {"kira_q02": "monthly_rent", "kira_q06": "deposit", "nda_q07": "penalty"}
    for qid, answer, clause in qa_items:
        role = qa_role_map.get(qid)
        if not role:
            continue
        m = _MONEY_RE.search(answer)
        if m:
            amount = _parse_money_value(m.group(1))
            currency = _normalize_currency(m.group(2))
            if amount > 0:
                _add_claim(clause, role, amount, currency, answer, clause.metin)

    contradictions: List[Contradiction] = []
    seen: set[Tuple[str, str, str]] = set()
    role_labels = {
        "monthly_rent": "aylık kira bedeli",
        "annual_rent": "yıllık kira bedeli",
        "total_amount": "toplam sözleşme bedeli",
        "deposit": "depozito / güvence bedeli",
        "penalty": "cezai şart tutarı",
    }

    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            a, b = claims[i], claims[j]
            if a.currency != b.currency:
                continue
            if str(a.clause.madde_no) == str(b.clause.madde_no):
                continue

            if a.role == b.role and abs(a.amount - b.amount) > 1.0:
                key = (a.role, str(a.clause.madde_no), str(b.clause.madde_no))
                if key not in seen:
                    seen.add(key)
                    label = role_labels.get(a.role, a.role)
                    contradictions.append(
                        Contradiction(
                            contradiction_id=f"contra_amount_{len(contradictions) + 1}",
                            category="amount",
                            severity="high",
                            clause_a=_clause_ref(a.clause, a.sentence),
                            clause_b=_clause_ref(b.clause, b.sentence),
                            explanation=(
                                f"Madde {a.clause.madde_no}'de belirtilen {label} ({a.raw_text}) ile "
                                f"Madde {b.clause.madde_no}'deki {label} ({b.raw_text}) birbiriyle çelişmektedir."
                            ),
                        )
                    )

            if {a.role, b.role} == {"monthly_rent", "annual_rent"}:
                m_c = a if a.role == "monthly_rent" else b
                y_c = b if a.role == "monthly_rent" else a
                expected_annual = m_c.amount * 12.0
                if abs(expected_annual - y_c.amount) > 1.0:
                    key = ("annual_vs_monthly", str(m_c.clause.madde_no), str(y_c.clause.madde_no))
                    if key not in seen:
                        seen.add(key)
                        contradictions.append(
                            Contradiction(
                                contradiction_id=f"contra_amount_{len(contradictions) + 1}",
                                category="amount",
                                severity="high",
                                clause_a=_clause_ref(m_c.clause, m_c.sentence),
                                clause_b=_clause_ref(y_c.clause, y_c.sentence),
                                explanation=(
                                    f"Madde {m_c.clause.madde_no}'deki aylık kira bedeli ({m_c.raw_text}) 12 ay üzerinden "
                                    f"{expected_annual:,.0f} {m_c.currency} ederken, Madde {y_c.clause.madde_no}'de yıllık "
                                    f"kira bedeli {y_c.raw_text} olarak belirtilmiştir."
                                ),
                            )
                        )

    for total_claim in [c for c in claims if c.role == "total_amount"]:
        for inst_clause, cur, inst_sum, inst_text in installment_totals:
            if cur != total_claim.currency:
                continue
            if abs(total_claim.amount - inst_sum) > 1.0:
                key = ("total_vs_installments", str(total_claim.clause.madde_no), str(inst_clause.madde_no))
                if key not in seen:
                    seen.add(key)
                    contradictions.append(
                        Contradiction(
                            contradiction_id=f"contra_amount_{len(contradictions) + 1}",
                            category="amount",
                            severity="high",
                            clause_a=_clause_ref(total_claim.clause, total_claim.sentence),
                            clause_b=_clause_ref(inst_clause, inst_text),
                            explanation=(
                                f"Madde {total_claim.clause.madde_no}'de toplam bedel {total_claim.raw_text} olarak "
                                f"belirtilirken, Madde {inst_clause.madde_no}'deki taksitlerin toplamı "
                                f"{inst_sum:,.0f} {cur} çıkmaktadır."
                            ),
                        )
                    )

    return contradictions


# =====================================================================
# 4. Yetkili Mahkeme / Tahkim / Hukuk Çelişkisi (Kural + NER + QA)
# =====================================================================


@dataclass
class _JurisdictionClaim:
    clause: Clause
    cities: Tuple[str, ...]
    has_court: bool
    has_arbitration: bool
    has_turkish_law: bool
    foreign_laws: Tuple[str, ...]
    sentence: str


def _parse_jurisdiction_text(text: str) -> Tuple[Tuple[str, ...], bool, bool, bool, Tuple[str, ...]]:
    s_low = turkish_lower(text)
    cities = tuple(city for city in _TR_CITIES if re.search(rf"\b{re.escape(city)}\b", s_low))
    has_court = "mahkeme" in s_low or "icra daire" in s_low
    has_arb = any(cue in s_low for cue in _ARBITRATION_CUES)
    has_tr_law = "türk hukuku" in s_low or "türkiye cumhuriyeti hukuku" in s_low
    foreign = tuple(label for pat, label in _FOREIGN_LAW_PATTERNS if pat in s_low)
    return cities, has_court, has_arb, has_tr_law, foreign


def _detect_jurisdiction_contradictions(
    clauses: Sequence[Clause],
    entities_map: Mapping[str, Sequence[ClauseEntity]],
    qa_items: Sequence[Tuple[str, str, Clause]],
) -> List[Contradiction]:
    claims: List[_JurisdictionClaim] = []
    seen_claims: set[Tuple[str, Tuple[str, ...], bool, bool, bool, Tuple[str, ...]]] = set()

    def _add_claim(
        clause: Clause,
        cities: Tuple[str, ...],
        has_court: bool,
        has_arb: bool,
        has_tr_law: bool,
        foreign: Tuple[str, ...],
        sentence: str,
    ) -> None:
        if not (cities or has_arb or has_tr_law or foreign):
            return
        key = (str(clause.madde_no), cities, has_court, has_arb, has_tr_law, foreign)
        if key not in seen_claims:
            seen_claims.add(key)
            claims.append(_JurisdictionClaim(clause, cities, has_court, has_arb, has_tr_law, foreign, sentence))

    for clause in clauses:
        header_low = turkish_lower(clause.baslik)
        for sentence in _split_sentences(clause.metin):
            s_low = turkish_lower(sentence)
            if not any(cue in s_low or cue in header_low for cue in _JURISDICTION_CONTEXT_CUES):
                continue
            _add_claim(clause, *_parse_jurisdiction_text(sentence), sentence)

        # NER `YETKILI_MAHKEME` varlık zenginleştirmesi
        for ent in entities_map.get(str(clause.madde_no), ()):
            if ent.label != "YETKILI_MAHKEME" or ent.score < 0.55:
                continue
            cities, has_court, has_arb, has_tr_law, foreign = _parse_jurisdiction_text(ent.text)
            if cities and not has_court and not has_arb:
                has_court = True
            _add_claim(clause, cities, has_court, has_arb, has_tr_law, foreign, clause.metin)

    # QA yetkili mahkeme / uygulanacak hukuk yanıtları (`kira_q12`, `nda_q11`, `nda_q12`)
    for qid, answer, clause in qa_items:
        if qid not in ("kira_q12", "nda_q11", "nda_q12"):
            continue
        cities, has_court, has_arb, has_tr_law, foreign = _parse_jurisdiction_text(answer)
        if qid in ("kira_q12", "nda_q12") and cities and not has_court and not has_arb:
            has_court = True
        _add_claim(clause, cities, has_court, has_arb, has_tr_law, foreign, clause.metin)

    contradictions: List[Contradiction] = []
    seen: set[Tuple[str, str, str]] = set()

    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            a, b = claims[i], claims[j]
            if str(a.clause.madde_no) == str(b.clause.madde_no):
                continue

            if a.has_court and b.has_court and a.cities and b.cities and not set(a.cities).intersection(b.cities):
                key = ("city", str(a.clause.madde_no), str(b.clause.madde_no))
                if key not in seen:
                    seen.add(key)
                    contradictions.append(
                        Contradiction(
                            contradiction_id=f"contra_jurisdiction_{len(contradictions) + 1}",
                            category="jurisdiction",
                            severity="high",
                            clause_a=_clause_ref(a.clause, a.sentence),
                            clause_b=_clause_ref(b.clause, b.sentence),
                            explanation=(
                                f"Madde {a.clause.madde_no}'de yetkili merci olarak '{_tr_title(a.cities[0])}' "
                                f"belirtilirken Madde {b.clause.madde_no}'de '{_tr_title(b.cities[0])}' gösterilmektedir."
                            ),
                        )
                    )

            if (a.has_court and not a.has_arbitration and b.has_arbitration and not b.has_court) or (
                b.has_court and not b.has_arbitration and a.has_arbitration and not a.has_court
            ):
                key = ("court_vs_arb", str(a.clause.madde_no), str(b.clause.madde_no))
                if key not in seen:
                    seen.add(key)
                    contradictions.append(
                        Contradiction(
                            contradiction_id=f"contra_jurisdiction_{len(contradictions) + 1}",
                            category="jurisdiction",
                            severity="high",
                            clause_a=_clause_ref(a.clause, a.sentence),
                            clause_b=_clause_ref(b.clause, b.sentence),
                            explanation=(
                                f"Madde {a.clause.madde_no} ve Madde {b.clause.madde_no} arasında devlet mahkemeleri "
                                "yetkisi ile tahkim şartı birbiriyle çakışmaktadır."
                            ),
                        )
                    )

            if (a.has_turkish_law and b.foreign_laws) or (b.has_turkish_law and a.foreign_laws):
                key = ("law", str(a.clause.madde_no), str(b.clause.madde_no))
                if key not in seen:
                    seen.add(key)
                    foreign_name = (b.foreign_laws or a.foreign_laws)[0]
                    contradictions.append(
                        Contradiction(
                            contradiction_id=f"contra_jurisdiction_{len(contradictions) + 1}",
                            category="jurisdiction",
                            severity="high",
                            clause_a=_clause_ref(a.clause, a.sentence),
                            clause_b=_clause_ref(b.clause, b.sentence),
                            explanation=(
                                f"Madde {a.clause.madde_no} ile Madde {b.clause.madde_no} arasında uygulanacak hukuk "
                                f"(Türk Hukuku vs. {foreign_name}) çelişmektedir."
                            ),
                        )
                    )

    return contradictions


# =====================================================================
# 5. Fesih Şartı Çelişkisi (Kural + QA `kira_q08`/`nda_q08`)
# =====================================================================


@dataclass
class _TerminationClaim:
    clause: Clause
    notice_days: int | None  # None -> bildirimsiz derhal fesih
    raw_text: str
    sentence: str


def _detect_termination_contradictions(
    clauses: Sequence[Clause],
    qa_items: Sequence[Tuple[str, str, Clause]],
) -> List[Contradiction]:
    claims: List[_TerminationClaim] = []
    seen_claims: set[Tuple[str, int | None]] = set()

    def _add_claim(clause: Clause, notice_days: int | None, raw: str, sent: str) -> None:
        key = (str(clause.madde_no), notice_days)
        if key not in seen_claims:
            seen_claims.add(key)
            claims.append(_TerminationClaim(clause, notice_days, raw, sent))

    for clause in clauses:
        header_low = turkish_lower(clause.baslik)
        for sentence in _split_sentences(clause.metin):
            s_low = turkish_lower(sentence)
            if not any(cue in s_low or cue in header_low for cue in _TERMINATION_CONTEXT_CUES):
                continue

            m_notice = _NOTICE_DURATION_RE.search(s_low)
            if m_notice:
                num = _parse_tr_number(m_notice.group(1))
                unit = m_notice.group(2)
                if num is not None and num > 0:
                    days = _duration_to_days(num, unit)
                    _add_claim(clause, days, sentence[m_notice.start() : m_notice.end()], sentence)
                    continue

            m_imm = _IMMEDIATE_NO_CAUSE_RE.search(s_low)
            if m_imm:
                _add_claim(clause, None, sentence[m_imm.start() : m_imm.end()], sentence)

    # QA fesih bildirim süresi yanıtları (`kira_q08`, `nda_q08`)
    for qid, answer, clause in qa_items:
        if qid not in ("kira_q08", "nda_q08"):
            continue
        m = _DURATION_RE.search(turkish_lower(answer))
        if m:
            num = _parse_tr_number(m.group(1))
            if num and num > 0:
                days = _duration_to_days(num, m.group(2))
                _add_claim(clause, days, answer, clause.metin)

    contradictions: List[Contradiction] = []
    seen: set[Tuple[str, str, str]] = set()

    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            a, b = claims[i], claims[j]
            if str(a.clause.madde_no) == str(b.clause.madde_no):
                continue

            if a.notice_days is not None and b.notice_days is not None and a.notice_days != b.notice_days:
                key = ("notice_diff", str(a.clause.madde_no), str(b.clause.madde_no))
                if key not in seen:
                    seen.add(key)
                    contradictions.append(
                        Contradiction(
                            contradiction_id=f"contra_termination_{len(contradictions) + 1}",
                            category="termination",
                            severity="high",
                            clause_a=_clause_ref(a.clause, a.sentence),
                            clause_b=_clause_ref(b.clause, b.sentence),
                            explanation=(
                                f"Madde {a.clause.madde_no}'deki fesih bildirim süresi ({a.notice_days} gün) ile "
                                f"Madde {b.clause.madde_no}'deki fesih bildirim süresi ({b.notice_days} gün) çelişmektedir."
                            ),
                        )
                    )

            if (a.notice_days is not None and b.notice_days is None) or (
                b.notice_days is not None and a.notice_days is None
            ):
                notice_c = a if a.notice_days is not None else b
                imm_c = b if a.notice_days is not None else a
                key = ("notice_vs_immediate", str(notice_c.clause.madde_no), str(imm_c.clause.madde_no))
                if key not in seen:
                    seen.add(key)
                    contradictions.append(
                        Contradiction(
                            contradiction_id=f"contra_termination_{len(contradictions) + 1}",
                            category="termination",
                            severity="high",
                            clause_a=_clause_ref(notice_c.clause, notice_c.sentence),
                            clause_b=_clause_ref(imm_c.clause, imm_c.sentence),
                            explanation=(
                                f"Madde {notice_c.clause.madde_no}'de fesih için {notice_c.notice_days} gün önceden "
                                f"yazılı bildirim şartı öngörülürken, Madde {imm_c.clause.madde_no}'de bildirimsiz/gerekçesiz "
                                "derhal fesih hakkı tanınmaktadır."
                            ),
                        )
                    )

    return contradictions


# =====================================================================
# Ana Giriş Noktası
# =====================================================================


def detect_contradictions(
    contract: ParsedContract,
    *,
    entities_by_clause: Mapping[str, Sequence[ClauseEntity | Mapping[str, Any]]] | None = None,
    audit_summary: Mapping[str, Any] | None = None,
) -> List[Contradiction]:
    """Sözleşme maddeleri, NER varlıkları ve QA çıktıları arasındaki mantıksal çelişkileri tespit eder."""
    clauses = contract.maddeler
    if len(clauses) < 2:
        return []

    entities_map = _coerce_entities_map(entities_by_clause)
    clause_map = {str(c.madde_no): c for c in clauses}
    qa_items = _iter_valid_qa_items(audit_summary, clause_map)

    findings: List[Contradiction] = []
    findings.extend(_detect_duration_contradictions(clauses, entities_map, qa_items))
    findings.extend(_detect_date_contradictions(clauses, entities_map, qa_items))
    findings.extend(_detect_amount_contradictions(clauses, entities_map, qa_items))
    findings.extend(_detect_jurisdiction_contradictions(clauses, entities_map, qa_items))
    findings.extend(_detect_termination_contradictions(clauses, qa_items))
    return findings
