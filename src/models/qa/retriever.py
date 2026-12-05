"""Uzun sözleşmeler için Türkçe hukuk madde getirici (Retriever - BM25 + kök/eşanlamlı eşleştirme).

BERT'in 512 token sınırını aşan uzun sözleşmelerde önce en ilgili `top_k` maddeyi
bulur; böylece QA Reader modeli hem daha hızlı hem daha isabetli yanıt üretir.
"""

from __future__ import annotations

import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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


DEFAULT_DENSE_MODEL = "intfloat/multilingual-e5-small"


class DenseClauseEncoder:
    """Çok-dilli yoğun vektör (Dense Embedding) kodlayıcı (`intfloat/multilingual-e5-small`).

    Sözleşme maddelerini belge başına tek seferde kodlayıp önbelleğe alır;
    CPU ortamında dinamik INT8 kuantizasyon ile ~0.2 sn/sözleşme maliyetle çalışır.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_DENSE_MODEL,
        *,
        max_length: int = 256,
        quantize_int8: bool = True,
        local_files_only: bool = False,
        device: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModel.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model.to(self.device)
        self.model.eval()
        self.is_quantized_int8 = False
        if quantize_int8 and self.device == "cpu":
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    warnings.simplefilter("ignore", UserWarning)
                    self.model = torch.ao.quantization.quantize_dynamic(
                        self.model,
                        {torch.nn.Linear},
                        dtype=torch.qint8,
                    )
                self.model.eval()
                self.is_quantized_int8 = True
            except Exception:
                self.is_quantized_int8 = False

        # Belge bazlı madde embedding önbelleği (en son 16 belge)
        self._clause_cache: Dict[Tuple[str, ...], Any] = {}
        self._query_cache: Dict[str, Any] = {}

    def _encode_texts(self, texts: Sequence[str]) -> Any:
        import torch
        import torch.nn.functional as F

        enc = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self.model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return F.normalize(emb, p=2, dim=-1).cpu()

    def encode_clauses(self, clauses: Sequence[Clause]) -> Any:
        passages = tuple(f"passage: {c.baslik}. {c.metin[:900]}" for c in clauses)
        cached = self._clause_cache.get(passages)
        if cached is not None:
            return cached
        embs = self._encode_texts(passages)
        if len(self._clause_cache) >= 16:
            self._clause_cache.pop(next(iter(self._clause_cache)))
        self._clause_cache[passages] = embs
        return embs

    def encode_query(self, question: str) -> Any:
        q_key = f"query: {question.strip()}"
        cached = self._query_cache.get(q_key)
        if cached is not None:
            return cached
        emb = self._encode_texts([q_key])[0]
        if len(self._query_cache) >= 128:
            self._query_cache.pop(next(iter(self._query_cache)))
        self._query_cache[q_key] = emb
        return emb

    def rank_clauses(self, question: str, clauses: Sequence[Clause]) -> List[Tuple[float, int]]:
        """Maddeleri soru ile kosinüs benzerliğine göre azalan `(skor, indeks)` listesi döner."""
        if not clauses:
            return []
        c_embs = self.encode_clauses(clauses)
        q_emb = self.encode_query(question)
        sims = (c_embs @ q_emb).tolist()
        ranked = [(float(sim), idx) for idx, sim in enumerate(sims)]
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return ranked


class ClauseRetriever:
    """Türkçe sözleşme maddeleri üzerinde BM25 + (opsiyonel) Dense Embedding RRF getirici."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        title_boost: float = 2.0,
        bigram_boost: float = 0.0,
        dense_encoder: Optional[DenseClauseEncoder] = None,
        rrf_k: int = 20,
        bm25_weight: float = 0.6,
        dense_weight: float = 0.4,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.bigram_boost = bigram_boost
        self.dense_encoder = dense_encoder
        self.rrf_k = max(1, int(rrf_k))
        self.bm25_weight = float(bm25_weight)
        self.dense_weight = float(dense_weight)

    @classmethod
    def with_dense_reranker(
        cls,
        model_name: str = DEFAULT_DENSE_MODEL,
        *,
        local_files_only: bool = True,
        quantize_int8: bool = True,
        rrf_k: int = 20,
        bm25_weight: float = 0.6,
        dense_weight: float = 0.4,
    ) -> "ClauseRetriever":
        """Yerel önbellekte çok-dilli yoğun kodlayıcı varsa BM25+Dense RRF getirici oluşturur; yoksa BM25 döner."""
        encoder: Optional[DenseClauseEncoder] = None
        try:
            encoder = DenseClauseEncoder(
                model_name=model_name,
                local_files_only=local_files_only,
                quantize_int8=quantize_int8,
            )
        except Exception:
            encoder = None
        return cls(
            dense_encoder=encoder,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
        )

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

        # Hibrit RRF (Reciprocal Rank Fusion): yoğun kodlayıcı aktifse BM25 + Dense sıralamalarını birleştir
        if self.dense_encoder is not None and len(clauses) > 1:
            bm25_rank_by_idx = {idx: rank for rank, (_s, idx, _c) in enumerate(scored, start=1)}
            dense_ranked = self.dense_encoder.rank_clauses(question, clauses)
            dense_rank_by_idx = {idx: rank for rank, (_sim, idx) in enumerate(dense_ranked, start=1)}

            fused: List[Tuple[float, int, Clause]] = []
            for idx, clause in enumerate(clauses):
                r_bm25 = bm25_rank_by_idx.get(idx, len(clauses))
                r_dense = dense_rank_by_idx.get(idx, len(clauses))
                rrf_score = (
                    self.bm25_weight / (self.rrf_k + r_bm25)
                    + self.dense_weight / (self.rrf_k + r_dense)
                )
                fused.append((rrf_score, idx, clause))
            fused.sort(key=lambda item: (-item[0], item[1]))
            return [
                RetrievedClause(clause=clause, score=round(score, 4), rank=rank)
                for rank, (score, _idx, clause) in enumerate(fused[:limit], start=1)
            ]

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
