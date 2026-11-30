"""Türkçe hukuk Extractive QA çıkarım servisi (Retriever + Sliding-Window Reader).

İki Reader arka ucu destekler:
1. `TransformerQAReader`: Hugging Face `AutoModelForQuestionAnswering` modeli
   üzerinde `max_length=512`, `doc_stride=128` kaydırmalı pencere ile gerçek
   `start_logits`/`end_logits` çıkarımı yapar.
2. `HeuristicQAReader`: Eğitilmiş model ağırlığı henüz yerelde yoksa veya çevrimdışı
   hızlı test gerekiyorsa kural + cümle eşleştirme tabanlı yedek çıkarıcı olarak çalışır.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Protocol, Sequence, Tuple, Union

import torch

from src.models.qa.dataset_utils import (
    postprocess_qa_predictions,
    prepare_validation_features,
)
from src.models.qa.models import QAAnswer
from src.models.qa.retriever import ClauseRetriever, tokenize_turkish_legal
from src.parser.clause_segmenter import segment_clauses
from src.parser.models import Clause, ParsedContract
from src.parser.text_cleaner import turkish_lower

ContractInput = Union[ParsedContract, Sequence[Clause], str]

# Çevrimdışı yedek extractive çıkarıcı için Türkçe hukuki varlık desenleri
_DATE_RE = re.compile(
    r"\b\d{1,2}[./]\d{1,2}[./]\d{4}\b|\bher ayın en geç \d{1,2}\.\s*günü\b|\bher ayın \d{1,2}\.\s*günü\b",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(
    r"(?:\b\d{1,3}(?:\.\d{3})+(?:,\d+)?|\b\d+(?:,\d+)?)\s*(?:TL|TRY|USD|EUR|Türk Lirası)\b"
    r"|%\s*\d+(?:[.,]\d+)?\s*(?:gecikme faizi|artış)?",
    re.IGNORECASE,
)
_DURATION_DAYS_RE = re.compile(r"\b\d+\s*gün\b", re.IGNORECASE)
_DURATION_MONTHS_RE = re.compile(r"\b\d+\s*ay\b", re.IGNORECASE)
_DURATION_YEARS_RE = re.compile(r"\b\d+\s*yıl\b", re.IGNORECASE)
_DURATION_RE = re.compile(
    r"\b\d+\s*(?:gün|hafta|ay|yıl)\b|\bsüresiz\b",
    re.IGNORECASE,
)
_COURT_RE = re.compile(
    r"(?:[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ]+(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ]+){0,3}\s+"
    r"(?:Mahkemeleri(?:\s+ve\s+İcra\s+Daireleri)?|Tahkim\s+Merkezi|Mahkemesi))",
)
_LAW_RE = re.compile(r"\bTürk\s+Hukuku(?:na)?\b|\byabancı\s+hukuk\b", re.IGNORECASE)
_RATE_RE = re.compile(
    r"TÜFE[^.,;]*|%\s*\d+(?:[.,]\d+)?|sınırsız artış|tek taraflı[^.,;]*oran[^.,;]*",
    re.IGNORECASE,
)
# Tarih (01.01.2026) ve sayı (25.000, 5. günü) içindeki noktaları cümle sonu sayma
_SENTENCE_BREAK_RE = re.compile(r"(?:(?<!\d)[.!?](?!\d)\s+|\n+)")


class QAReader(Protocol):
    """Tek bir soru + bağlam üzerinde extractive yanıt üreten okuyucu arayüzü."""

    def predict(self, question: str, context: str) -> Dict[str, Any]:
        """`{'text': str, 'score': float, 'char_start': int|None, 'char_end': int|None}` döndürür."""
        ...


class TransformerQAReader:
    """Hugging Face Extractive QA modeli üzerinde kaydırmalı pencere (sliding window) okuyucu."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_length: int = 512,
        doc_stride: int = 128,
        max_answer_length: int = 40,
        n_best_size: int = 20,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.doc_stride = doc_stride
        self.max_answer_length = max_answer_length
        self.n_best_size = n_best_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | Path,
        *,
        max_length: int = 512,
        doc_stride: int = 128,
        max_answer_length: int = 40,
        device: str | None = None,
    ) -> "TransformerQAReader":
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        model_ref = str(model_name_or_path)
        tokenizer = AutoTokenizer.from_pretrained(model_ref, use_fast=True)
        model = AutoModelForQuestionAnswering.from_pretrained(model_ref)
        return cls(
            model=model,
            tokenizer=tokenizer,
            max_length=max_length,
            doc_stride=doc_stride,
            max_answer_length=max_answer_length,
            device=device,
        )

    def predict(self, question: str, context: str) -> Dict[str, Any]:
        if not question.strip() or not context.strip():
            return {"text": "", "score": 0.0, "char_start": None, "char_end": None}

        example = {"id": "single", "question": question, "context": context}
        batch_inputs = {
            "id": ["single"],
            "question": [question],
            "context": [context],
        }
        prepared = prepare_validation_features(
            batch_inputs,
            self.tokenizer,
            max_length=self.max_length,
            doc_stride=self.doc_stride,
        )

        num_windows = len(prepared["input_ids"])
        features_meta: List[Dict[str, Any]] = [
            {
                "example_id": prepared["example_id"][i],
                "offset_mapping": prepared["offset_mapping"][i],
            }
            for i in range(num_windows)
        ]

        model_kwargs: Dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(prepared["input_ids"], dtype=torch.long, device=self.device),
            "attention_mask": torch.tensor(
                prepared["attention_mask"], dtype=torch.long, device=self.device
            ),
        }
        if "token_type_ids" in prepared:
            model_kwargs["token_type_ids"] = torch.tensor(
                prepared["token_type_ids"], dtype=torch.long, device=self.device
            )

        with torch.no_grad():
            outputs = self.model(**model_kwargs)
            start_logits = outputs.start_logits.detach().cpu().tolist()
            end_logits = outputs.end_logits.detach().cpu().tolist()

        decoded = postprocess_qa_predictions(
            examples=[example],
            features=features_meta,
            start_logits_list=start_logits,
            end_logits_list=end_logits,
            n_best_size=self.n_best_size,
            max_answer_length=self.max_answer_length,
        )
        return decoded["single"]


class HeuristicQAReader:
    """Çevrimdışı / model-ağırlıksız prototipleme için kural tabanlı extractive QA okuyucu.

    Eğitilmiş Transformer QA checkpoint'i yüklenmediğinde yedek okuyucu olarak çalışır
    ve her zaman kaynak metin içindeki gerçek karakter aralığını (`char_start`, `char_end`) döndürür.
    """

    @staticmethod
    def _iter_sentences(context: str) -> List[Tuple[str, int, int]]:
        spans: List[Tuple[str, int, int]] = []
        cursor = 0
        for brk in _SENTENCE_BREAK_RE.finditer(context):
            raw_chunk = context[cursor : brk.start() + (1 if context[brk.start()] in ".!?" else 0)]
            sent = raw_chunk.strip()
            if sent:
                s_start = cursor + raw_chunk.find(sent)
                spans.append((sent, s_start, s_start + len(sent)))
            cursor = brk.end()
        if cursor < len(context):
            raw_chunk = context[cursor:]
            sent = raw_chunk.strip()
            if sent:
                s_start = cursor + raw_chunk.find(sent)
                spans.append((sent, s_start, s_start + len(sent)))
        return spans

    def _find_best_sentence(self, question: str, context: str) -> Tuple[str, int, int, float]:
        q_tokens = set(tokenize_turkish_legal(question))
        best_span = ("", 0, 0, 0.0)
        for sent, sent_start, sent_end in self._iter_sentences(context):
            s_tokens = set(tokenize_turkish_legal(sent))
            if not s_tokens:
                continue
            overlap = len(q_tokens & s_tokens)
            # Kısmi kök önek eşleşmesini de say
            if overlap < len(q_tokens):
                unmatched = q_tokens - s_tokens
                overlap += sum(
                    1
                    for qt in unmatched
                    if len(qt) >= 4 and any(st.startswith(qt[:4]) for st in s_tokens)
                )
            score = overlap / max(len(q_tokens), 1)
            if score > best_span[3]:
                best_span = (sent, sent_start, sent_end, score)
        return best_span

    def _pick_pattern_match(
        self,
        pattern: re.Pattern[str],
        context: str,
        preferred_sentence_span: Tuple[int, int] | None,
    ) -> Tuple[str, int, int] | None:
        matches = list(pattern.finditer(context))
        if not matches:
            return None
        if preferred_sentence_span is not None:
            s_start, s_end = preferred_sentence_span
            for m in matches:
                if m.start() >= s_start and m.end() <= s_end:
                    text = m.group(0).strip()
                    offset = m.start() + m.group(0).find(text)
                    return text, offset, offset + len(text)
        m = matches[0]
        text = m.group(0).strip()
        offset = m.start() + m.group(0).find(text)
        return text, offset, offset + len(text)

    def predict(self, question: str, context: str) -> Dict[str, Any]:
        if not question.strip() or not context.strip():
            return {"text": "", "score": 0.0, "char_start": None, "char_end": None}

        q_low = turkish_lower(question)
        best_sent, sent_start, sent_end, sent_overlap = self._find_best_sentence(question, context)
        pref_span = (sent_start, sent_end) if best_sent else None

        # Soru niyetine göre öncelikli varlık deseni
        intent_patterns: List[Tuple[Tuple[str, ...], re.Pattern[str], float]] = [
            (("mahkeme", "tahkim", "yetkili", "merci"), _COURT_RE, 0.88),
            (("uygulanacak hukuk", "hangi hukuk"), _LAW_RE, 0.88),
            (("artış oranı", "artış"), _RATE_RE, 0.84),
            (("hangi tarihe", "ödeme", "başlangıç tarihi", "yürürlüğe", "tarih"), _DATE_RE, 0.86),
            (("kaç gün", "gündür"), _DURATION_DAYS_RE, 0.87),
            (("kaç yıl", "yıldır"), _DURATION_YEARS_RE, 0.87),
            (("kaç ay", "aydır"), _DURATION_MONTHS_RE, 0.87),
            (("kaç gün", "kaç yıl", "kaç ay", "süresi", "süre"), _DURATION_RE, 0.85),
            (("bedeli", "tutarı", "depozito", "cezai şart", "faiz", "ne kadar"), _AMOUNT_RE, 0.86),
        ]

        for keywords, pattern, base_score in intent_patterns:
            if any(kw in q_low for kw in keywords):
                picked = self._pick_pattern_match(pattern, context, pref_span)
                if picked is not None:
                    ans_text, start, end = picked
                    score = min(0.95, base_score + 0.08 * sent_overlap)
                    return {
                        "text": ans_text,
                        "score": round(score, 4),
                        "char_start": start,
                        "char_end": end,
                    }

        # Genel sorular (taraflar, yükümlülük, istisnalar vb.) için en yüksek örtüşmeli cümle
        if best_sent and sent_overlap > 0.0:
            score = min(0.82, 0.35 + 0.45 * sent_overlap)
            return {
                "text": best_sent,
                "score": round(score, 4),
                "char_start": sent_start,
                "char_end": sent_end,
            }

        return {"text": "", "score": 0.0, "char_start": None, "char_end": None}


def _build_snippet(context: str, char_start: int | None, char_end: int | None, window: int = 80) -> str:
    if char_start is None or char_end is None:
        return context[:160].strip()
    left = max(0, char_start - window)
    right = min(len(context), char_end + window)
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(context) else ""
    return f"{prefix}{context[left:right].strip()}{suffix}"


def _normalize_clauses(source: ContractInput) -> List[Clause]:
    if isinstance(source, ParsedContract):
        return list(source.maddeler)
    if isinstance(source, str):
        _title, _preamble, clauses = segment_clauses(source)
        return clauses
    return list(source)


class LegalQAService:
    """Uzun Türkçe sözleşmelerde Retriever + Sliding-Window Reader tabanlı QA servisi."""

    def __init__(
        self,
        reader: QAReader | None = None,
        retriever: ClauseRetriever | None = None,
    ) -> None:
        self.reader: QAReader = reader or HeuristicQAReader()
        self.retriever: ClauseRetriever = retriever or ClauseRetriever()

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | Path,
        *,
        max_length: int = 512,
        doc_stride: int = 128,
        device: str | None = None,
    ) -> "LegalQAService":
        """Eğitilmiş Hugging Face / yerel checkpoint ile QA servisini başlatır."""
        reader = TransformerQAReader.from_pretrained(
            model_name_or_path,
            max_length=max_length,
            doc_stride=doc_stride,
            device=device,
        )
        return cls(reader=reader)

    def answer_question(
        self,
        question: str,
        contract: ContractInput,
        *,
        top_k_clauses: int = 3,
        min_score: float = 0.05,
    ) -> QAAnswer:
        """Sözleşme üzerinde soruya en uygun madde ve karakter aralığıyla yanıt üretir."""
        clauses = _normalize_clauses(contract)
        if not question.strip() or not clauses:
            return QAAnswer(
                question=question,
                answer="",
                score=0.0,
                is_found=False,
            )

        retrieved = self.retriever.retrieve(question, clauses, top_k=top_k_clauses)
        max_ret_score = max((r.score for r in retrieved), default=0.0)

        best_answer: QAAnswer | None = None
        best_combined = -1.0

        for item in retrieved:
            clause = item.clause
            if not clause.metin.strip():
                continue

            pred = self.reader.predict(question, clause.metin)
            ans_text = str(pred.get("text") or "").strip()
            reader_score = float(pred.get("score") or 0.0)
            char_start = pred.get("char_start")
            char_end = pred.get("char_end")

            if not ans_text or reader_score < min_score:
                continue

            # Retriever ve Reader skorlarını birleştirerek en tutarlı maddeyi seç
            norm_ret = (item.score / max_ret_score) if max_ret_score > 0 else 0.0
            combined = (0.70 * reader_score) + (0.30 * norm_ret)

            if combined > best_combined:
                best_combined = combined
                best_answer = QAAnswer(
                    question=question,
                    answer=ans_text,
                    score=round(reader_score, 4),
                    char_start=int(char_start) if char_start is not None else None,
                    char_end=int(char_end) if char_end is not None else None,
                    madde_no=clause.madde_no,
                    madde_baslik=clause.baslik,
                    context_snippet=_build_snippet(clause.metin, char_start, char_end),
                    is_found=True,
                )

        if best_answer is None:
            return QAAnswer(
                question=question,
                answer="",
                score=0.0,
                is_found=False,
            )
        return best_answer
