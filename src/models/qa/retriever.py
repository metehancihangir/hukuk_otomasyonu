"""Uzun sözleşmeler için Türkçe hukuk madde getirici (Retriever - BM25 + kök/eşanlamlı eşleştirme).

BERT'in 512 token sınırını aşan uzun sözleşmelerde önce en ilgili `top_k` maddeyi
bulur; böylece QA Reader modeli hem daha hızlı hem daha isabetli yanıt üretir.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

from src.parser.models import Clause
from src.parser.text_cleaner import turkish_lower

_WORD_RE = re.compile(r"[a-zçğıöşü0-9]+", re.UNICODE)

# Türkçe yaygın durak kelimeler (soru kalıpları dahil)
_TURKISH_STOPWORDS: Set[str] = {
    "ve",
    "veya",
    "ile",
    "bir",
    "bu",
    "şu",
    "o",
    "da",
    "de",
    "ki",
    "mi",
    "mı",
    "mu",
    "mü",
    "ne",
    "nedir",
    "nelerdir",
    "neresidir",
    "kimlerdir",
    "hangi",
    "kaç",
    "nasıl",
    "kadar",
    "kadardır",
    "için",
    "göre",
    "olarak",
    "işbu",
    "olan",
    "var",
    "mıdır",
    "midir",
    "sözleşme",
    "sözleşmede",
    "sözleşmedeki",
    "sözleşmenin",
}

# Türkçe hukuk alanı eşanlamlı / kavramsal genişletme grupları
_LEGAL_SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("depozito", "güvence", "teminat"),
    ("kira", "bedel", "ücret", "ödeme"),
    ("artış", "tüfe", "zam", "oran"),
    ("ceza", "cezai", "faiz", "gecikme", "tazminat", "ihlal"),
    ("mahkeme", "yetki", "yetkili", "icra", "tahkim", "uyuşmazlık", "hukuk"),
    ("fesih", "bildirim", "ihbar", "sona", "feshed"),
    ("süre", "yıl", "ay", "gün", "dönem", "süresiz"),
    ("tarih", "başlangıç", "yürürlük", "akdedil", "imza"),
    ("taraf", "kiracı", "kiraya", "veren", "bilgi", "şirket"),
    ("gizli", "gizlilik", "ifşa", "sır", "üçüncü"),
    ("istisna", "kamuya", "aleniyet", "yasal"),
    ("iade", "imha", "kopya", "teslim"),
    ("fikri", "mülkiyet", "telif", "hak"),
    ("devir", "alt", "kiralama", "yasak"),
    ("kullanım", "amaç", "mesken", "konut", "taşınmaz"),
)


def _stem_turkish_token(token: str) -> str:
    """Türkçe eklemeli kelimelerde kaba ama deterministik kök yaklaşımı (ilk 5-6 harf)."""
    if token.isdigit() or len(token) <= 4:
        return token
    # Yaygın iyelik / durum eklerini sadeleştir
    for suffix in (
        "lerinden",
        "larından",
        "mektedir",
        "maktadır",
        "melidir",
        "malıdır",
        "lerinin",
        "larının",
        "indeki",
        "ındaki",
        "lerin",
        "ların",
        "inde",
        "ında",
        "nden",
        "ndan",
        "leri",
        "ları",
        "idir",
        "ıdır",
        "udur",
        "üdür",
        "dir",
        "dır",
        "dur",
        "dür",
        "tir",
        "tır",
        "tur",
        "tür",
        "den",
        "dan",
        "ten",
        "tan",
        "nin",
        "nın",
        "nun",
        "nün",
        "lik",
        "lık",
        "luk",
        "lük",
        "ler",
        "lar",
        "si",
        "sı",
        "su",
        "sü",
        "de",
        "da",
        "te",
        "ta",
        "in",
        "ın",
        "un",
        "ün",
    ):
        if len(token) >= len(suffix) + 3 and token.endswith(suffix):
            token = token[: -len(suffix)]
            break
    return token[:6] if len(token) > 6 else token


def tokenize_turkish_legal(text: str) -> List[str]:
    """Metni Türkçe durak kelimelerden arındırılmış kök token listesine çevirir."""
    lowered = turkish_lower(text)
    raw_tokens = _WORD_RE.findall(lowered)
    tokens: List[str] = []
    for tok in raw_tokens:
        if tok in _TURKISH_STOPWORDS or len(tok) < 2:
            continue
        tokens.append(_stem_turkish_token(tok))
    return tokens


def _expand_query_tokens(tokens: Sequence[str]) -> Dict[str, float]:
    """Soru token'larına hukuk eşanlamlılarını daha düşük ağırlıkla ekler."""
    weights: Dict[str, float] = {}
    for tok in tokens:
        weights[tok] = max(weights.get(tok, 0.0), 1.0)

    stemmed_groups = [tuple(_stem_turkish_token(w) for w in grp) for grp in _LEGAL_SYNONYM_GROUPS]
    for tok in tokens:
        for group in stemmed_groups:
            if any(tok.startswith(g[:4]) or g.startswith(tok[:4]) for g in group if len(tok) >= 4 and len(g) >= 4):
                for syn in group:
                    if syn not in weights:
                        weights[syn] = 0.45
    return weights


@dataclass
class RetrievedClause:
    """Soru ile eşleşen madde ve retriever skoru."""

    clause: Clause
    score: float
    rank: int


_MONEY_CUE_RE = re.compile(r"\b\d[\d.,]*\s*(?:tl|₺|usd|eur|dolar|euro|lira)\b|%\s*\d+|yüzde\s+\d+", re.IGNORECASE)
_DATE_CUE_RE = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{4}\b")
_DURATION_CUE_RE = re.compile(r"\b(?:\d+|bir|iki|üç|dört|beş|altı|on|on\s+beş|otuz)\s*(?:gün|hafta|ay|yıl|sene)\b", re.IGNORECASE)
_COURT_CUE_RE = re.compile(r"\b(?:mahkeme\w*|icra\s+daire\w*|tahkim|türk\s+hukuku)\b", re.IGNORECASE)


def _intent_cue_bonus(question_low: str, clause_low: str) -> float:
    """Sorunun hedeflediği bilgi türüne (tutar/tarih/süre/yetki) uygun maddeye küçük yapısal bonus verir."""
    bonus = 0.0
    if any(k in question_low for k in ("ne kadar", "bedel", "tutar", "oran", "faiz", "depozito", "cezai")):
        if _MONEY_CUE_RE.search(clause_low):
            bonus += 0.8
    if any(k in question_low for k in ("hangi tarih", "başlangıç tarihi", "yürürlüğe")):
        if _DATE_CUE_RE.search(clause_low):
            bonus += 0.8
    if any(k in question_low for k in ("kaç gün", "kaç yıl", "kaç ay", "süresi", "süre")):
        if _DURATION_CUE_RE.search(clause_low):
            bonus += 0.8
    if any(k in question_low for k in ("mahkeme", "tahkim", "uygulanacak hukuk", "yetkili")):
        if _COURT_CUE_RE.search(clause_low):
            bonus += 1.0
    return bonus


class ClauseRetriever:
    """Türkçe sözleşme maddeleri üzerinde BM25 + başlık + bigram + hedef tür ağırlıklı getirici."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        title_boost: float = 2.0,
        bigram_boost: float = 0.0,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.bigram_boost = bigram_boost

    def retrieve(
        self,
        question: str,
        clauses: Sequence[Clause],
        *,
        top_k: int = 3,
    ) -> List[RetrievedClause]:
        """Verilen soru için en ilgili `top_k` maddeyi azalan skor sırasıyla döndürür."""
        if not clauses:
            return []

        query_tokens = tokenize_turkish_legal(question)
        if not query_tokens:
            return [
                RetrievedClause(clause=c, score=0.0, rank=idx + 1)
                for idx, c in enumerate(clauses[:top_k])
            ]

        weighted_query = _expand_query_tokens(query_tokens)
        question_low = turkish_lower(question)
        query_bigrams = [
            (query_tokens[i], query_tokens[i + 1]) for i in range(len(query_tokens) - 1)
        ]

        doc_title_tokens: List[List[str]] = [tokenize_turkish_legal(c.baslik) for c in clauses]
        doc_body_tokens: List[List[str]] = [tokenize_turkish_legal(c.metin) for c in clauses]
        doc_all_tokens: List[List[str]] = [
            title_t + body_t for title_t, body_t in zip(doc_title_tokens, doc_body_tokens)
        ]
        doc_bigrams: List[Set[Tuple[str, str]]] = [
            {(toks[i], toks[i + 1]) for i in range(len(toks) - 1)} for toks in doc_all_tokens
        ]

        n_docs = len(clauses)
        avg_dl = sum(len(t) for t in doc_all_tokens) / max(n_docs, 1)

        # Belge frekansı (DF)
        df: Counter[str] = Counter()
        for toks in doc_all_tokens:
            for unique_tok in set(toks):
                df[unique_tok] += 1

        scored: List[Tuple[float, int, Clause]] = []
        for idx, clause in enumerate(clauses):
            body_counts = Counter(doc_body_tokens[idx])
            title_counts = Counter(doc_title_tokens[idx])
            dl = len(doc_all_tokens[idx]) or 1

            score = 0.0
            for q_tok, q_weight in weighted_query.items():
                # Tam kök eşleşmesi veya >=4 harfli önek eşleşmesi
                tf_body = body_counts.get(q_tok, 0)
                tf_title = title_counts.get(q_tok, 0)

                if tf_body == 0 and tf_title == 0 and len(q_tok) >= 4:
                    prefix = q_tok[:4]
                    tf_body = sum(cnt for tok, cnt in body_counts.items() if tok.startswith(prefix))
                    tf_title = sum(cnt for tok, cnt in title_counts.items() if tok.startswith(prefix))

                weighted_tf = tf_body + (self.title_boost * tf_title)
                if weighted_tf <= 0:
                    continue

                doc_freq = df.get(q_tok, 0)
                if doc_freq == 0 and len(q_tok) >= 4:
                    prefix = q_tok[:4]
                    doc_freq = sum(1 for toks in doc_all_tokens if any(t.startswith(prefix) for t in toks))
                idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = weighted_tf + self.k1 * (1.0 - self.b + self.b * (dl / max(avg_dl, 1.0)))
                score += q_weight * idf * ((weighted_tf * (self.k1 + 1.0)) / denom)

            if query_bigrams:
                matched_bg = sum(1 for bg in query_bigrams if bg in doc_bigrams[idx])
                score += matched_bg * self.bigram_boost

            clause_low = turkish_lower(f"{clause.baslik} {clause.metin}")
            score += _intent_cue_bonus(question_low, clause_low)

            scored.append((score, idx, clause))

        scored.sort(key=lambda item: (-item[0], item[1]))
        limit = max(1, min(top_k, len(scored)))
        return [
            RetrievedClause(clause=clause, score=round(score, 4), rank=rank)
            for rank, (score, _idx, clause) in enumerate(scored[:limit], start=1)
        ]


def chunk_long_text(
    text: str,
    *,
    max_chars: int = 1800,
    stride_chars: int = 400,
) -> List[Tuple[int, str]]:
    """Madde başlığı olmayan çok uzun metinleri örtüşen (sliding window) parçalara böler."""
    if not text:
        return []
    if len(text) <= max_chars:
        return [(0, text)]

    step = max(1, max_chars - stride_chars)
    chunks: List[Tuple[int, str]] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append((start, text[start:end]))
        if end >= len(text):
            break
        start += step
    return chunks


def evaluate_retriever_recall(
    retriever: ClauseRetriever,
    queries_with_gold_madde: Sequence[Tuple[str, str]],
    clauses: Sequence[Clause],
    *,
    ks: Sequence[int] = (1, 3, 5),
) -> Dict[str, float]:
    """Verilen `(soru, dogru_madde_no)` çiftleri üzerinde Recall@k ve MRR ölçer."""
    if not queries_with_gold_madde:
        return {f"recall@{k}": 0.0 for k in ks} | {"mrr": 0.0, "total": 0.0}

    max_k = max(ks)
    hits_at: Dict[int, int] = {k: 0 for k in ks}
    rr_total = 0.0

    for question, gold_madde in queries_with_gold_madde:
        retrieved = retriever.retrieve(question, clauses, top_k=max_k)
        ranked_maddeler = [item.clause.madde_no for item in retrieved]
        for k in ks:
            if gold_madde in ranked_maddeler[:k]:
                hits_at[k] += 1
        if gold_madde in ranked_maddeler:
            rr_total += 1.0 / (ranked_maddeler.index(gold_madde) + 1)

    n = len(queries_with_gold_madde)
    report = {f"recall@{k}": round(hits_at[k] / n, 4) for k in ks}
    report["mrr"] = round(rr_total / n, 4)
    report["total"] = float(n)
    return report
