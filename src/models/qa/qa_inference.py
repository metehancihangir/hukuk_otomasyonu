"""Türkçe hukuk Extractive QA çıkarım servisi (Retriever + Sliding-Window Reader).

İki Reader arka ucu destekler:
1. `TransformerQAReader`: Hugging Face `AutoModelForQuestionAnswering` modeli
   üzerinde `max_length=512`, `doc_stride=128` kaydırmalı pencere ile gerçek
   `start_logits`/`end_logits` çıkarımı yapar (`allow_unanswerable` destekli).
2. `HeuristicQAReader`: Eğitilmiş model ağırlığı henüz yerelde yoksa veya çevrimdışı
   hızlı test gerekiyorsa kural + cümle eşleştirme tabanlı yedek çıkarıcı olarak çalışır.
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Protocol, Sequence, Tuple, Union

import torch

from src.models.qa.dataset_utils import (
    postprocess_qa_predictions,
    prepare_validation_features,
)
from src.models.qa.models import QAAnswer
from src.models.qa.retriever import ClauseRetriever, chunk_long_text, tokenize_turkish_legal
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
    r"(?:\b\d{1,3}(?:\.\d{3})+(?:,\d+)?|\b\d+(?:,\d+)?)\s*(?:TL|TRY|USD|EUR|Türk Lirası|ABD Doları)\b"
    r"|%\s*\d+(?:[.,]\d+)?\s*(?:gecikme faizi|gecikme cezası|artış)?",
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
    r"(?:Mahkemeleri(?:\s+ve\s+İcra\s+(?:Daireleri|Müdürlükleri))?|Tahkim\s+Merkezi|Mahkemesi))",
)
_LAW_RE = re.compile(r"\bTürk\s+Hukuku(?:na)?\b|\byabancı\s+hukuk\b", re.IGNORECASE)
_RATE_RE = re.compile(
    r"TÜFE[^.,;]*|%\s*\d+(?:[.,]\d+)?|sınırsız artış|tek taraflı[^.,;]*oran[^.,;]*",
    re.IGNORECASE,
)
# Kısaltmalarda cümle bölmeyi engellemek için yaygın Türkçe hukuk kısaltmaları
_LEGAL_ABBREVIATIONS = frozenset(
    {"t.c.", "a.ş.", "ltd.", "şti.", "md.", "no.", "dr.", "av.", "sn.", "vd.", "vb.", "mad."}
)
_PUNCT_BREAK_RE = re.compile(r"(?:(?<!\d)[.!?](?!\d)\s+|\n+)")


class QAReader(Protocol):
    """Tek bir soru + bağlam üzerinde extractive yanıt üreten okuyucu arayüzü."""

    def predict(self, question: str, context: str) -> Dict[str, Any]:
        """`{'text': str, 'score': float, 'char_start': int|None, 'char_end': int|None}` döndürür."""
        ...


class TransformerQAReader:
    """Hugging Face Extractive QA modeli üzerinde kaydırmalı pencere (sliding window) okuyucu.

    Aşama 4 hızlandırmaları:
    - Uzunluk sıralı dinamik dolgulama (`padding=True` mini-batch bazında)
    - Toplu çıkarım (`predict_batch`, varsayılan `batch_size=16`)
    - CPU ortamında opsiyonel dinamik INT8 kuantizasyon (`quantize_int8=True`)
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_length: int = 512,
        doc_stride: int = 128,
        max_answer_length: int = 40,
        n_best_size: int = 20,
        allow_unanswerable: bool = False,
        null_score_diff_threshold: float = 0.0,
        batch_size: int = 16,
        quantize_int8: bool = True,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.doc_stride = doc_stride
        self.max_answer_length = max_answer_length
        self.n_best_size = n_best_size
        self.allow_unanswerable = allow_unanswerable
        self.null_score_diff_threshold = null_score_diff_threshold
        self.batch_size = max(1, int(batch_size))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.is_quantized_int8 = False
        self.model.to(self.device)
        self.model.eval()
        if quantize_int8 and self.device == "cpu":
            self._apply_cpu_int8_quantization()

    def _apply_cpu_int8_quantization(self) -> None:
        """CPU çıkarımını hızlandırmak için dinamik INT8 kuantizasyonu güvenle uygular."""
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

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | Path,
        *,
        max_length: int = 512,
        doc_stride: int = 128,
        max_answer_length: int = 40,
        allow_unanswerable: bool = True,
        null_score_diff_threshold: float | None = None,
        batch_size: int = 16,
        quantize_int8: bool = True,
        device: str | None = None,
    ) -> "TransformerQAReader":
        import json
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        model_ref = str(model_name_or_path)
        resolved_threshold = 0.0 if null_score_diff_threshold is None else float(null_score_diff_threshold)
        cfg_file = Path(model_ref) / "qa_inference_config.json"
        if null_score_diff_threshold is None and cfg_file.exists():
            try:
                inf_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                resolved_threshold = float(inf_cfg.get("null_score_diff_threshold", 0.0))
            except (ValueError, OSError):
                resolved_threshold = 0.0

        tokenizer = AutoTokenizer.from_pretrained(model_ref, use_fast=True)
        model = AutoModelForQuestionAnswering.from_pretrained(model_ref)
        return cls(
            model=model,
            tokenizer=tokenizer,
            max_length=max_length,
            doc_stride=doc_stride,
            max_answer_length=max_answer_length,
            allow_unanswerable=allow_unanswerable,
            null_score_diff_threshold=resolved_threshold,
            batch_size=batch_size,
            quantize_int8=quantize_int8,
            device=device,
        )

    def predict_batch(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        batch_size: int | None = None,
    ) -> List[Dict[str, Any]]:
        """Birden fazla `(soru, bağlam)` çiftini uzunluk sıralı dinamik mini-batch ile yanıtlar."""
        if not pairs:
            return []

        empty_res = {"text": "", "score": 0.0, "char_start": None, "char_end": None}
        results: List[Dict[str, Any]] = [dict(empty_res) for _ in range(len(pairs))]

        valid_indices: List[int] = []
        examples: List[Dict[str, Any]] = []
        ids_in: List[str] = []
        questions_in: List[str] = []
        contexts_in: List[str] = []

        for idx, (question, context) in enumerate(pairs):
            if question.strip() and context.strip():
                ex_id = f"ex_{idx}"
                valid_indices.append(idx)
                ids_in.append(ex_id)
                questions_in.append(question)
                contexts_in.append(context)
                examples.append({"id": ex_id, "question": question, "context": context})

        if not valid_indices:
            return results

        prepared = prepare_validation_features(
            {"id": ids_in, "question": questions_in, "context": contexts_in},
            self.tokenizer,
            max_length=self.max_length,
            doc_stride=self.doc_stride,
            padding=False,
        )

        num_windows = len(prepared["input_ids"])
        if num_windows == 0:
            return results

        pad_token_id = getattr(self.tokenizer, "pad_token_id", 0)
        if pad_token_id is None:
            pad_token_id = 0
        has_token_type_ids = "token_type_ids" in prepared

        # Pencereleri uzunluğa göre sıralayarak her mini-batch'te minimum padding kullan
        order = sorted(range(num_windows), key=lambda i: len(prepared["input_ids"][i]))
        eff_bs = max(1, int(batch_size or self.batch_size))

        start_logits_all: List[List[float]] = [[] for _ in range(num_windows)]
        end_logits_all: List[List[float]] = [[] for _ in range(num_windows)]

        with torch.inference_mode():
            for chunk_start in range(0, num_windows, eff_bs):
                chunk_indices = order[chunk_start : chunk_start + eff_bs]
                max_len_chunk = max(len(prepared["input_ids"][i]) for i in chunk_indices)

                padded_ids: List[List[int]] = []
                padded_mask: List[List[int]] = []
                padded_ttids: List[List[int]] = []
                for i in chunk_indices:
                    seq_ids = prepared["input_ids"][i]
                    seq_mask = prepared["attention_mask"][i]
                    pad_len = max_len_chunk - len(seq_ids)
                    padded_ids.append(seq_ids + [pad_token_id] * pad_len)
                    padded_mask.append(seq_mask + [0] * pad_len)
                    if has_token_type_ids:
                        padded_ttids.append(prepared["token_type_ids"][i] + [0] * pad_len)

                model_kwargs: Dict[str, torch.Tensor] = {
                    "input_ids": torch.tensor(padded_ids, dtype=torch.long, device=self.device),
                    "attention_mask": torch.tensor(padded_mask, dtype=torch.long, device=self.device),
                }
                if has_token_type_ids:
                    model_kwargs["token_type_ids"] = torch.tensor(
                        padded_ttids, dtype=torch.long, device=self.device
                    )

                outputs = self.model(**model_kwargs)
                s_batch = outputs.start_logits.detach().cpu().tolist()
                e_batch = outputs.end_logits.detach().cpu().tolist()
                for local_k, orig_i in enumerate(chunk_indices):
                    orig_len = len(prepared["input_ids"][orig_i])
                    start_logits_all[orig_i] = s_batch[local_k][:orig_len]
                    end_logits_all[orig_i] = e_batch[local_k][:orig_len]

        features_meta: List[Dict[str, Any]] = [
            {
                "example_id": prepared["example_id"][i],
                "offset_mapping": prepared["offset_mapping"][i],
            }
            for i in range(num_windows)
        ]

        decoded = postprocess_qa_predictions(
            examples=examples,
            features=features_meta,
            start_logits_list=start_logits_all,
            end_logits_list=end_logits_all,
            n_best_size=self.n_best_size,
            max_answer_length=self.max_answer_length,
            allow_unanswerable=self.allow_unanswerable,
            null_score_diff_threshold=self.null_score_diff_threshold,
        )

        for idx in valid_indices:
            results[idx] = decoded.get(f"ex_{idx}", dict(empty_res))
        return results

    def predict(self, question: str, context: str) -> Dict[str, Any]:
        if not question.strip() or not context.strip():
            return {"text": "", "score": 0.0, "char_start": None, "char_end": None}
        return self.predict_batch([(question, context)])[0]


class HeuristicQAReader:
    """Çevrimdışı / model-ağırlıksız prototipleme için kural tabanlı extractive QA okuyucu.

    Eğitilmiş Transformer QA checkpoint'i yüklenmediğinde yedek okuyucu olarak çalışır
    ve her zaman kaynak metin içindeki gerçek karakter aralığını (`char_start`, `char_end`) döndürür.
    """

    @staticmethod
    def _ends_with_abbreviation(chunk: str) -> bool:
        stripped = chunk.rstrip()
        if not stripped:
            return False
        last_token = turkish_lower(stripped.split()[-1].lstrip("([\"'"))
        if last_token in _LEGAL_ABBREVIATIONS:
            return True
        # Tek harfli kısaltma ("T." gibi)
        return len(last_token) == 2 and last_token[0].isalpha() and last_token[1] == "."

    @classmethod
    def _iter_sentences(cls, context: str) -> List[Tuple[str, int, int]]:
        spans: List[Tuple[str, int, int]] = []
        cursor = 0
        for brk in _PUNCT_BREAK_RE.finditer(context):
            is_newline = "\n" in brk.group(0)
            end_pos = brk.start() + (0 if is_newline else 1)
            raw_chunk = context[cursor:end_pos]
            if not is_newline and cls._ends_with_abbreviation(raw_chunk):
                continue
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

    @staticmethod
    def _has_any_signal(text_low: str, signals: Sequence[str]) -> bool:
        return any(sig in text_low for sig in signals)

    def predict(self, question: str, context: str) -> Dict[str, Any]:
        if not question.strip() or not context.strip():
            return {"text": "", "score": 0.0, "char_start": None, "char_end": None}

        q_low = turkish_lower(question)
        ctx_low = turkish_lower(context)
        best_sent, sent_start, sent_end, sent_overlap = self._find_best_sentence(question, context)
        pref_span = (sent_start, sent_end) if best_sent else None

        # Cevapsız soru koruması: belirli konu başlıklarında ilgili anahtar kelime bağlamda yoksa cevap uydurma
        topic_guards: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
            (
                ("gecikme faizi", "cezai şart", "ceza", "geç ödeme"),
                ("faiz", "ceza", "gecikme", "tazminat", "ihlal", "muaccel"),
            ),
            (
                ("alt kiralama", "devir yasağı", "devred"),
                ("alt kira", "devir", "devred", "üçüncü kişi", "üçüncü şahıs"),
            ),
            (
                ("depozito", "güvence bedeli"),
                ("depozito", "güvence", "teminat"),
            ),
            (
                ("uygulanacak hukuk", "hangi hukuk"),
                ("hukuku", "hukukuna", "yabancı hukuk", "türk hukuk"),
            ),
            (
                ("fikri mülkiyet",),
                ("fikri", "mülkiyet", "telif", "patent", "lisans"),
            ),
        )
        for q_signals, ctx_signals in topic_guards:
            if self._has_any_signal(q_low, q_signals) and not self._has_any_signal(ctx_low, ctx_signals):
                return {"text": "", "score": 0.0, "char_start": None, "char_end": None}

        # Soru niyetine göre öncelikli varlık deseni (ceza/faiz, tarih/ödeme'den önce gelir)
        intent_patterns: List[Tuple[Tuple[str, ...], re.Pattern[str], float]] = [
            (("mahkeme", "tahkim", "yetkili", "merci"), _COURT_RE, 0.88),
            (("uygulanacak hukuk", "hangi hukuk"), _LAW_RE, 0.88),
            (("gecikme faizi", "cezai şart", "gecikme cezası", "faiz"), _AMOUNT_RE, 0.87),
            (("artış oranı", "artış"), _RATE_RE, 0.84),
            (("hangi tarihe", "ödeme günü", "ödeme tarihi", "başlangıç tarihi", "yürürlüğe", "imzalan", "tarih"), _DATE_RE, 0.86),
            (("kaç gün", "gündür"), _DURATION_DAYS_RE, 0.87),
            (("kaç yıl", "yıldır"), _DURATION_YEARS_RE, 0.87),
            (("kaç ay", "aydır"), _DURATION_MONTHS_RE, 0.87),
            (("kaç gün", "kaç yıl", "kaç ay", "süresi", "süre"), _DURATION_RE, 0.85),
            (("bedeli", "tutarı", "depozito", "ne kadar"), _AMOUNT_RE, 0.86),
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

        # Taraflar sorusunda birden fazla satırda (Kiraya Veren + Kiracı / Bilgi Veren + Bilgi Alan) geçiyorsa kapsamlı dön
        if any(kw in q_low for kw in ("taraflar kimler", "tarafları kimler", "kiraya veren ve kiracı")):
            party_lines = [
                (s, st, en)
                for s, st, en in self._iter_sentences(context)
                if self._has_any_signal(
                    turkish_lower(s),
                    ("kiraya veren", "kiracı", "bilgi veren", "bilgi alan", "taraf"),
                )
            ]
            if len(party_lines) >= 2:
                first_start = party_lines[0][1]
                last_end = party_lines[-1][2]
                combined_text = context[first_start:last_end].strip()
                if combined_text:
                    return {
                        "text": combined_text,
                        "score": 0.82,
                        "char_start": first_start,
                        "char_end": first_start + len(combined_text),
                    }

        # Genel sorular için anlamlı kelime örtüşmesi (>= 0.35) gerektir; zayıf eşleşmede cevap uydurma
        if best_sent and sent_overlap >= 0.35:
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


def _normalize_clauses(source: ContractInput) -> Tuple[List[Clause], str | None]:
    """Sözleşme girdisini madde listesine çevirir; varsa belge tam metnini de döndürür."""
    if isinstance(source, ParsedContract):
        return list(source.maddeler), source.document.cleaned_text
    if isinstance(source, str):
        _title, _preamble, clauses = segment_clauses(source)
        # Madde başlığı bulunamayan çok uzun tek parça metinleri sliding-window chunk'lara böl
        if len(clauses) == 1 and len(clauses[0].metin) > 1800:
            chunks = chunk_long_text(clauses[0].metin, max_chars=1800, stride_chars=400)
            return [
                Clause(
                    madde_no=f"1.{idx}",
                    baslik=clauses[0].baslik or f"BÖLÜM {idx}",
                    metin=chunk_text,
                    char_start=clauses[0].char_start + chunk_start,
                    char_end=clauses[0].char_start + chunk_start + len(chunk_text),
                )
                for idx, (chunk_start, chunk_text) in enumerate(chunks, start=1)
            ], source
        return clauses, source
    return list(source), None


def _resolve_doc_offsets(
    clause: Clause,
    doc_text: str | None,
    char_start: int | None,
    char_end: int | None,
) -> Tuple[int | None, int | None]:
    """Madde içi karakter aralığını belge geneli (`cleaned_text`) karakter aralığına eşler."""
    if doc_text is None or char_start is None or char_end is None:
        return None, None
    search_from = max(0, clause.char_start) if clause.char_start else 0
    body_pos = doc_text.find(clause.metin, search_from)
    if body_pos == -1:
        body_pos = doc_text.find(clause.metin)
    if body_pos == -1:
        return None, None
    return body_pos + int(char_start), body_pos + int(char_end)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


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
        allow_unanswerable: bool = True,
        null_score_diff_threshold: float | None = None,
        batch_size: int = 16,
        quantize_int8: bool = True,
        use_hybrid_retriever: bool = True,
        device: str | None = None,
    ) -> "LegalQAService":
        """Eğitilmiş Hugging Face / yerel checkpoint ile QA servisini başlatır."""
        reader = TransformerQAReader.from_pretrained(
            model_name_or_path,
            max_length=max_length,
            doc_stride=doc_stride,
            allow_unanswerable=allow_unanswerable,
            null_score_diff_threshold=null_score_diff_threshold,
            batch_size=batch_size,
            quantize_int8=quantize_int8,
            device=device,
        )
        retriever = (
            ClauseRetriever.with_dense_reranker(local_files_only=True, quantize_int8=quantize_int8)
            if use_hybrid_retriever
            else ClauseRetriever()
        )
        return cls(reader=reader, retriever=retriever)

    def answer_questions_batch(
        self,
        questions: Sequence[str],
        contract: ContractInput,
        *,
        top_k_clauses: int = 3,
        min_score: float = 0.05,
    ) -> List[QAAnswer]:
        """Birden fazla soruyu aynı sözleşme üzerinde tek toplu çıkarım çağrısıyla yanıtlar."""
        if not questions:
            return []

        clauses, doc_text = _normalize_clauses(contract)
        if not clauses:
            return [
                QAAnswer(question=q, answer="", score=0.0, is_found=False)
                for q in questions
            ]

        # 1. Her soru için ilgili maddeleri getir ve tüm (soru, madde) çiftlerini topla
        per_q_candidates: List[Tuple[str, List[Any], float]] = []
        flat_pairs: List[Tuple[str, str]] = []
        pair_slices: List[Tuple[int, int]] = []

        for question in questions:
            if not question.strip():
                per_q_candidates.append((question, [], 0.0))
                pair_slices.append((len(flat_pairs), len(flat_pairs)))
                continue
            retrieved = self.retriever.retrieve(question, clauses, top_k=top_k_clauses)
            non_empty = [r for r in retrieved if r.clause.metin.strip()]
            max_ret_score = max((r.score for r in non_empty), default=0.0)
            start_idx = len(flat_pairs)
            for item in non_empty:
                flat_pairs.append((question, item.clause.metin))
            end_idx = len(flat_pairs)
            per_q_candidates.append((question, non_empty, max_ret_score))
            pair_slices.append((start_idx, end_idx))

        # 2. Tüm (soru, madde) çiftlerini toplu çıkarımla (veya yedek tekil predict ile) çalıştır
        if flat_pairs:
            predict_batch_fn = getattr(self.reader, "predict_batch", None)
            if callable(predict_batch_fn):
                flat_preds = predict_batch_fn(flat_pairs)
            else:
                flat_preds = [self.reader.predict(q, ctx) for q, ctx in flat_pairs]
        else:
            flat_preds = []

        # 3. Her soru için en yüksek bileşik skorlu yanıtı seç
        answers_out: List[QAAnswer] = []
        for (question, non_empty, max_ret_score), (s_idx, e_idx) in zip(per_q_candidates, pair_slices):
            preds = flat_preds[s_idx:e_idx]
            best_answer: QAAnswer | None = None
            best_combined = float("-inf")

            for item, pred in zip(non_empty, preds):
                clause = item.clause
                ans_text = str(pred.get("text") or "").strip()
                reader_score = float(pred.get("score") or 0.0)
                char_start = pred.get("char_start")
                char_end = pred.get("char_end")

                if not ans_text or reader_score < min_score or pred.get("is_unanswerable"):
                    continue

                norm_ret = (item.score / max_ret_score) if max_ret_score > 0 else 0.0
                if "null_score_diff" in pred and math.isfinite(float(pred["null_score_diff"])):
                    calibrated_reader = _sigmoid(float(pred["null_score_diff"]))
                    combined = (0.75 * calibrated_reader) + (0.25 * norm_ret)
                else:
                    combined = (0.70 * reader_score) + (0.30 * norm_ret)

                if combined > best_combined:
                    best_combined = combined
                    doc_start, doc_end = _resolve_doc_offsets(clause, doc_text, char_start, char_end)
                    best_answer = QAAnswer(
                        question=question,
                        answer=ans_text,
                        score=round(reader_score, 4),
                        char_start=int(char_start) if char_start is not None else None,
                        char_end=int(char_end) if char_end is not None else None,
                        doc_char_start=doc_start,
                        doc_char_end=doc_end,
                        madde_no=clause.madde_no,
                        madde_baslik=clause.baslik,
                        context_snippet=_build_snippet(clause.metin, char_start, char_end),
                        is_found=True,
                    )

            if best_answer is None:
                answers_out.append(
                    QAAnswer(question=question, answer="", score=0.0, is_found=False)
                )
            else:
                answers_out.append(best_answer)

        return answers_out

    def answer_question(
        self,
        question: str,
        contract: ContractInput,
        *,
        top_k_clauses: int = 3,
        min_score: float = 0.05,
    ) -> QAAnswer:
        """Sözleşme üzerinde soruya en uygun madde ve karakter aralığıyla yanıt üretir."""
        return self.answer_questions_batch(
            [question],
            contract,
            top_k_clauses=top_k_clauses,
            min_score=min_score,
        )[0]
