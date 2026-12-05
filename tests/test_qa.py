"""Faz 4: Türkçe hukuk QA metrikleri, sliding-window tokenization, retriever ve denetim testleri."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
from docx import Document
from transformers import BertConfig, BertForQuestionAnswering

from src.models.qa import (
    ClauseRetriever,
    LegalQAService,
    QATrainingConfig,
    TransformerQAReader,
    compute_exact_match,
    compute_token_f1,
    detect_contract_type,
    evaluate_qa_breakdown,
    evaluate_qa_predictions,
    evaluate_retriever_recall,
    load_squad_examples,
    load_standard_questions,
    normalize_turkish_answer,
    postprocess_qa_predictions,
    prepare_train_features,
    prepare_validation_features,
    run_standard_audit,
    split_qa_examples_by_document,
)
from src.data_prep.anonymizer import anonymize_contract_text
from src.data_prep.validate_dataset import validate_qa_dataset
from src.models.qa.dataset_utils import QAExample
from src.parser import Clause, parse_document

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
SQUAD_SAMPLE_PATH = ROOT_DIR / "data" / "annotated" / "sample_qa_squad.json"
LEGAL_QA_PATH = ROOT_DIR / "data" / "annotated" / "legal_qa_squad.json"
NOTEBOOK_PATH = ROOT_DIR / "notebooks" / "faz4_qa_colab_egitim.ipynb"


class _DummyBatchEncoding(dict):
    """Hugging Face BatchEncoding'in `sequence_ids(i)` arayüzünü taklit eden test yardımcısı."""

    def __init__(self, data: Dict[str, Any], seq_ids: List[List[int | None]]) -> None:
        super().__init__(data)
        self._seq_ids = seq_ids

    def sequence_ids(self, batch_index: int = 0) -> List[int | None]:
        return self._seq_ids[batch_index]


class _WhitespaceSlidingTokenizer:
    """Çevrimdışı testler için gerçekçi `max_length` + `doc_stride` kaydırmalı pencere tokenizer'ı."""

    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size

    def _token_id(self, token: str) -> int:
        return 3 + (sum(ord(ch) for ch in token) % (self.vocab_size - 4))

    @staticmethod
    def _tokenize_with_offsets(text: str) -> List[Tuple[str, Tuple[int, int]]]:
        return [(m.group(0), (m.start(), m.end())) for m in re.finditer(r"\S+", text)]

    def __call__(
        self,
        questions: List[str],
        contexts: List[str],
        *,
        truncation: str = "only_second",
        max_length: int = 32,
        stride: int = 8,
        return_overflowing_tokens: bool = True,
        return_offsets_mapping: bool = True,
        padding: str = "max_length",
    ) -> _DummyBatchEncoding:
        del truncation, return_overflowing_tokens, return_offsets_mapping, padding

        all_input_ids: List[List[int]] = []
        all_attention_masks: List[List[int]] = []
        all_token_type_ids: List[List[int]] = []
        all_offsets: List[List[Tuple[int, int]]] = []
        all_sample_map: List[int] = []
        all_seq_ids: List[List[int | None]] = []

        for sample_idx, (q_text, c_text) in enumerate(zip(questions, contexts)):
            q_toks = self._tokenize_with_offsets(q_text)
            c_toks = self._tokenize_with_offsets(c_text)

            # [CLS] + Q + [SEP] + C_chunk + [SEP]
            max_c = max(1, max_length - len(q_toks) - 3)
            step = max(1, max_c - stride)

            c_start = 0
            while True:
                c_chunk = c_toks[c_start : c_start + max_c]

                input_ids = (
                    [self.cls_token_id]
                    + [self._token_id(t) for t, _ in q_toks]
                    + [self.sep_token_id]
                    + [self._token_id(t) for t, _ in c_chunk]
                    + [self.sep_token_id]
                )
                seq_ids: List[int | None] = (
                    [None]
                    + [0] * len(q_toks)
                    + [None]
                    + [1] * len(c_chunk)
                    + [None]
                )
                offsets: List[Tuple[int, int]] = (
                    [(0, 0)]
                    + [off for _, off in q_toks]
                    + [(0, 0)]
                    + [off for _, off in c_chunk]
                    + [(0, 0)]
                )
                token_types = [0] * (len(q_toks) + 2) + [1] * (len(c_chunk) + 1)
                attn_mask = [1] * len(input_ids)

                pad_len = max_length - len(input_ids)
                if pad_len > 0:
                    input_ids += [self.pad_token_id] * pad_len
                    attn_mask += [0] * pad_len
                    token_types += [0] * pad_len
                    offsets += [(0, 0)] * pad_len
                    seq_ids += [None] * pad_len

                all_input_ids.append(input_ids)
                all_attention_masks.append(attn_mask)
                all_token_type_ids.append(token_types)
                all_offsets.append(offsets)
                all_sample_map.append(sample_idx)
                all_seq_ids.append(seq_ids)

                if c_start + max_c >= len(c_toks):
                    break
                c_start += step

        return _DummyBatchEncoding(
            {
                "input_ids": all_input_ids,
                "attention_mask": all_attention_masks,
                "token_type_ids": all_token_type_ids,
                "offset_mapping": all_offsets,
                "overflow_to_sample_mapping": all_sample_map,
            },
            all_seq_ids,
        )


def test_turkish_answer_normalization_and_em_f1_metrics() -> None:
    assert normalize_turkish_answer("  İSTANBUL Anadolu Mahkemeleri. ") == "istanbul anadolu mahkemeleri"
    assert compute_exact_match("İstanbul Anadolu Mahkemeleri", ["İSTANBUL ANADOLU MAHKEMELERİ"]) == 1.0
    assert compute_exact_match("25.000 TL", ["25.000 TL."]) == 1.0
    assert compute_exact_match("", [""]) == 1.0
    assert compute_exact_match("15 gün", [""]) == 0.0

    # Kısmi örtüşmede Token F1: pred=["25.000", "tl", "net"], gt=["25.000", "tl"] -> P=2/3, R=1 -> F1=0.8
    assert compute_token_f1("25.000 TL net", ["25.000 TL"]) == pytest.approx(0.8, abs=1e-4)

    summary = evaluate_qa_predictions(
        predictions={"q1": "25.000 TL", "q2": "25.000 TL net"},
        references={"q1": ["25.000 TL"], "q2": ["25.000 TL"]},
    )
    assert summary["exact_match"] == pytest.approx(0.5, abs=1e-4)
    assert summary["f1"] == pytest.approx(0.9, abs=1e-4)
    assert summary["em_percent"] == pytest.approx(50.0, abs=1e-2)
    assert summary["f1_percent"] == pytest.approx(90.0, abs=1e-2)


def test_load_and_split_squad_dataset_prevents_data_leakage() -> None:
    examples = load_squad_examples(SQUAD_SAMPLE_PATH)
    assert len(examples) == 10

    train, val, test = split_qa_examples_by_document(examples, seed=42)
    assert len(train) > 0 and len(val) > 0
    assert set(e.doc_id for e in train).isdisjoint(e.doc_id for e in val)

    # 6 belgeli sentetik veri setinde train/val/test arasında hiç belge sızıntısı olmamalı
    synthetic = [
        QAExample(
            id=f"doc{d}_q{q}",
            doc_id=f"doc_{d}",
            title=f"Doc {d}",
            context="Aylık kira bedeli 25.000 TL.",
            question="Kira bedeli nedir?",
            answers_text=["25.000 TL"],
            answers_start=[18],
        )
        for d in range(6)
        for q in range(3)
    ]
    s_train, s_val, s_test = split_qa_examples_by_document(synthetic, seed=7)
    train_docs = {e.doc_id for e in s_train}
    val_docs = {e.doc_id for e in s_val}
    test_docs = {e.doc_id for e in s_test}
    assert train_docs and val_docs and test_docs
    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)
    assert len(s_train) + len(s_val) + len(s_test) == len(synthetic)


def test_sliding_window_tokenization_and_postprocess_long_context() -> None:
    filler = " ".join(f"hukuki_kelime_{i}" for i in range(45))
    answer = "150.000 TL"
    context = f"{filler} Cezai şart tutarı {answer} olarak kararlaştırılmıştır. {filler}"
    ans_start = context.index(answer)

    tokenizer = _WhitespaceSlidingTokenizer()
    train_batch = {
        "question": ["Cezai şart tutarı nedir?"],
        "context": [context],
        "answers": [{"text": [answer], "answer_start": [ans_start]}],
    }
    train_feats = prepare_train_features(train_batch, tokenizer, max_length=24, doc_stride=6)
    # Uzun metin birden fazla pencereye bölünmeli
    assert len(train_feats["input_ids"]) >= 4
    # En az bir pencere cevabı içermeli (start_positions > 0), diğerleri CLS (0) olmalı
    positive_windows = [
        i for i, sp in enumerate(train_feats["start_positions"]) if sp > 0
    ]
    assert len(positive_windows) >= 1
    assert any(sp == 0 for sp in train_feats["start_positions"])

    # Doğrulama özellikleri + yapay logitler ile tam karakter aralığı geri çözülmeli
    val_batch = {
        "id": ["long_q1"],
        "question": ["Cezai şart tutarı nedir?"],
        "context": [context],
    }
    val_feats = prepare_validation_features(val_batch, tokenizer, max_length=24, doc_stride=6)

    num_windows = len(val_feats["input_ids"])
    target_win = positive_windows[0]
    target_start_tok = train_feats["start_positions"][target_win]
    target_end_tok = train_feats["end_positions"][target_win]

    start_logits = [[0.0] * 24 for _ in range(num_windows)]
    end_logits = [[0.0] * 24 for _ in range(num_windows)]
    start_logits[target_win][target_start_tok] = 10.0
    end_logits[target_win][target_end_tok] = 10.0

    features_meta = [
        {
            "example_id": val_feats["example_id"][i],
            "offset_mapping": val_feats["offset_mapping"][i],
        }
        for i in range(num_windows)
    ]
    decoded = postprocess_qa_predictions(
        examples=[{"id": "long_q1", "context": context}],
        features=features_meta,
        start_logits_list=start_logits,
        end_logits_list=end_logits,
    )
    pred = decoded["long_q1"]
    assert pred["text"] == answer
    assert pred["char_start"] == ans_start
    assert pred["char_end"] == ans_start + len(answer)
    assert context[pred["char_start"] : pred["char_end"]] == answer


def test_transformer_qa_reader_runs_real_pytorch_bert_sliding_window() -> None:
    tiny_cfg = BertConfig(
        vocab_size=512,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    tiny_model = BertForQuestionAnswering(tiny_cfg)
    tokenizer = _WhitespaceSlidingTokenizer(vocab_size=512)

    reader = TransformerQAReader(
        model=tiny_model,
        tokenizer=tokenizer,
        max_length=32,
        doc_stride=8,
        device="cpu",
    )

    long_context = (
        " ".join(f"madde_metni_{i}" for i in range(40))
        + " Aylık kira bedeli 25.000 TL olup her ayın beşinci günü ödenir."
    )
    result = reader.predict("Kira bedeli nedir?", long_context)

    assert result["text"]
    assert result["score"] > 0.0
    assert result["char_start"] is not None and result["char_end"] is not None
    assert long_context[result["char_start"] : result["char_end"]] == result["text"]


def test_clause_retriever_finds_correct_clause_in_long_50_clause_contract() -> None:
    clauses: List[Clause] = []
    for i in range(1, 51):
        if i == 12:
            clauses.append(
                Clause(
                    madde_no="12",
                    baslik="GÜVENCE BEDELİ (DEPOZİTO)",
                    metin="Kiracı 50.000 TL tutarında depozito bedelini vadeli hesaba yatıracaktır.",
                )
            )
        elif i == 27:
            clauses.append(
                Clause(
                    madde_no="27",
                    baslik="SÜRE VE FESİH ŞARTLARI",
                    metin="Kiracı sözleşme bitiminden en az 15 gün önce yazılı bildirimle sözleşmeyi feshedebilir.",
                )
            )
        elif i == 44:
            clauses.append(
                Clause(
                    madde_no="44",
                    baslik="YETKİLİ MAHKEME",
                    metin="İşbu sözleşmeden doğacak uyuşmazlıklarda İstanbul Anadolu Mahkemeleri yetkilidir.",
                )
            )
        else:
            clauses.append(
                Clause(
                    madde_no=str(i),
                    baslik=f"GENEL HÜKÜM {i}",
                    metin="Taraflar genel iyi niyet kurallarına ve dürüstlük ilkelerine uygun davranmayı kabul eder.",
                )
            )

    retriever = ClauseRetriever()
    top_dep = retriever.retrieve("Depozito tutarı nedir?", clauses, top_k=3)
    top_fesih = retriever.retrieve("Fesih bildirim süresi kaç gündür?", clauses, top_k=3)
    top_court = retriever.retrieve("Uyuşmazlıklarda yetkili mahkeme neresidir?", clauses, top_k=3)

    assert top_dep[0].clause.madde_no == "12"
    assert top_fesih[0].clause.madde_no == "27"
    assert top_court[0].clause.madde_no == "44"


def test_qa_service_answers_kira_and_nda_with_exact_clause_and_offsets() -> None:
    service = LegalQAService()

    kira_parsed = parse_document(RAW_DIR / "kira_ornek_01_temiz.txt")
    kira_cases = [
        ("Aylık kira bedeli ne kadardır?", "25.000 TL", "3"),
        ("Depozito (güvence bedeli) tutarı nedir?", "50.000 TL", "5"),
        ("Fesih bildirim süresi kaç gündür?", "15 gün", "6"),
        ("Uyuşmazlıklarda yetkili mahkeme neresidir?", "İstanbul Anadolu Mahkemeleri ve İcra Daireleri", "8"),
    ]
    clause_map_kira = {c.madde_no: c for c in kira_parsed.maddeler}
    for question, expected_ans, expected_madde in kira_cases:
        res = service.answer_question(question, kira_parsed)
        assert res.is_found
        assert res.madde_no == expected_madde
        assert expected_ans in res.answer
        assert res.char_start is not None and res.char_end is not None
        assert clause_map_kira[expected_madde].metin[res.char_start : res.char_end] == res.answer

    nda_parsed = parse_document(RAW_DIR / "nda_ornek_01_temiz.txt")
    clause_map_nda = {c.madde_no: c for c in nda_parsed.maddeler}
    nda_cases = [
        ("Gizlilik yükümlülüğü sözleşme bitiminden sonra kaç yıl devam eder?", "3 yıl", "5"),
        ("Gizlilik ihlali halinde uygulanacak cezai şart tutarı nedir?", "150.000 TL", "6"),
        ("Uyuşmazlıklarda yetkili mahkeme veya tahkim mercii neresidir?", "İstanbul Çağlayan Mahkemeleri ve İcra Daireleri", "7"),
    ]
    for question, expected_ans, expected_madde in nda_cases:
        res = service.answer_question(question, nda_parsed)
        assert res.is_found
        assert res.madde_no == expected_madde
        assert expected_ans in res.answer
        assert res.char_start is not None and res.char_end is not None
        assert clause_map_nda[expected_madde].metin[res.char_start : res.char_end] == res.answer


def test_standard_audit_end_to_end_with_docx_and_raw_contracts(tmp_path: Path) -> None:
    bank = load_standard_questions()
    assert len(bank["kira"]) == 12
    assert len(bank["nda"]) == 12

    # 1) Kira sözleşmesi otomatik tür tespiti + standart denetim
    kira_parsed = parse_document(RAW_DIR / "kira_ornek_01_temiz.txt")
    assert detect_contract_type(kira_parsed) == "kira"
    kira_audit = run_standard_audit(kira_parsed)
    assert kira_audit.contract_type == "kira"
    assert kira_audit.total_questions == 12
    assert kira_audit.answered_count >= 9
    by_id = {item.question_id: item for item in kira_audit.items}
    assert "25.000 TL" in by_id["kira_q02"].answer
    assert "50.000 TL" in by_id["kira_q06"].answer
    assert "İstanbul Anadolu" in by_id["kira_q12"].answer

    # 2) NDA sözleşmesi DOCX üzerinden Faz 2 -> Faz 4 uçtan uca entegrasyon
    nda_lines = (RAW_DIR / "nda_ornek_01_temiz.txt").read_text(encoding="utf-8").splitlines()
    docx_path = tmp_path / "nda_test.docx"
    doc = Document()
    for line in nda_lines:
        if line.strip():
            doc.add_paragraph(line)
    doc.save(str(docx_path))

    nda_parsed = parse_document(docx_path)
    assert detect_contract_type(nda_parsed) == "nda"
    nda_audit = run_standard_audit(nda_parsed)
    assert nda_audit.contract_type == "nda"
    assert nda_audit.total_questions == 12
    assert nda_audit.answered_count >= 9
    nda_by_id = {item.question_id: item for item in nda_audit.items}
    assert "150.000 TL" in nda_by_id["nda_q07"].answer
    assert "İstanbul Çağlayan" in nda_by_id["nda_q12"].answer


def test_expanded_legal_qa_dataset_is_valid_anonymized_and_splittable() -> None:
    payload = json.loads(LEGAL_QA_PATH.read_text(encoding="utf-8"))
    report = validate_qa_dataset(payload)
    assert report.is_valid, report.errors
    assert len(payload["data"]) >= 30
    assert report.total_records >= 180

    # KVKK kontrolü: hiçbir bağlamda maskelenmemiş kişisel veri (TCKN/IBAN/e-posta/tel) kalmamalı
    for doc in payload["data"]:
        for para in doc["paragraphs"]:
            pii_res = anonymize_contract_text(para["context"], strict_tckn_checksum=False)
            assert not pii_res.counts_by_label, (
                f"{doc['id']} içinde maskelenmemiş PII bulundu: {pii_res.counts_by_label}"
            )

    examples = load_squad_examples(LEGAL_QA_PATH)
    train, val, test = split_qa_examples_by_document(examples, seed=42)
    train_docs = {e.doc_id for e in train}
    val_docs = {e.doc_id for e in val}
    test_docs = {e.doc_id for e in test}
    assert train_docs and val_docs and test_docs
    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)
    assert len(train) + len(val) + len(test) == len(examples)


def test_training_config_and_colab_notebook_defaults() -> None:
    cfg = QATrainingConfig()
    assert cfg.max_length == 512
    assert cfg.doc_stride == 128
    assert cfg.per_device_train_batch_size == 16
    assert cfg.train_file.endswith("legal_qa_squad.json")

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    all_source = "\n".join("".join(c["source"]) for c in code_cells)
    assert "src.models.qa.train" in all_source
    assert "legal_qa_squad.json" in all_source
    assert "run_standard_audit" in all_source
    assert "-b main" in all_source


def test_prepare_train_features_last_token_boundary_does_not_overflow_to_pad() -> None:
    """Pencerenin en son tek-token cevabında start_positions [PAD]/[SEP]'e taşmamalı."""
    tokenizer = _WhitespaceSlidingTokenizer()
    batch = {
        "question": ["Süre kaç?"],
        "context": ["Kira süresi 5"],
        "answers": [{"text": ["5"], "answer_start": [12]}],
    }
    feats = prepare_train_features(batch, tokenizer, max_length=20, doc_stride=4)
    sp = feats["start_positions"][0]
    ep = feats["end_positions"][0]
    assert sp == ep
    assert sp > 0
    assert feats["attention_mask"][0][sp] == 1


def test_detect_contract_type_word_boundary_and_unknown() -> None:
    """Türkçe 'arasında' eki 'nda' sanılmamalı; eşleşme yoksa 'unknown' dönmeli."""
    unrelated = "İŞ SÖZLEŞMESİ Madde 1: İşveren ile İşçi arasında belirsiz süreli iş sözleşmesi akdedilmiştir."
    assert detect_contract_type(unrelated) == "unknown"
    assert detect_contract_type("") == "unknown"
    assert detect_contract_type("İşbu NDA taraflar arasında imzalanmıştır.") == "nda"
    with pytest.raises(ValueError):
        run_standard_audit(unrelated)


def test_normalize_turkish_answer_strips_trailing_period_after_digit() -> None:
    assert normalize_turkish_answer("25.000.") == "25.000"
    assert normalize_turkish_answer("100.000,50 TL.") == "100.000,50 tl"
    assert compute_exact_match("25.000.", ["25.000"]) == 1.0


def test_heuristic_reader_avoids_hallucination_and_resolves_doc_offsets() -> None:
    """Olmayan maddelere (gecikme faizi / alt kiralama) cevap uydurmamalı ve doc offset doğru olmalı."""
    parsed = parse_document(RAW_DIR / "kira_ornek_01_temiz.txt")
    audit = run_standard_audit(parsed)
    by_id = {item.question_id: item for item in audit.items}

    # kira_ornek_01_temiz.txt içinde gecikme faizi ve alt kiralama maddesi yoktur
    assert not by_id["kira_q09"].is_found
    assert not by_id["kira_q11"].is_found

    # Taraflar sorusu T.C. kısaltmasında kesilmemeli ve her iki tarafı içermeli
    assert "[TARAF_KIRAYA_VEREN_1]" in by_id["kira_q01"].answer
    assert "[TARAF_KIRACI_1]" in by_id["kira_q01"].answer

    # Belge-geneli karakter aralığı cleaned_text üzerinde birebir eşleşmeli
    rent_item = by_id["kira_q02"]
    assert rent_item.doc_char_start is not None and rent_item.doc_char_end is not None
    assert parsed.document.cleaned_text[rent_item.doc_char_start : rent_item.doc_char_end] == rent_item.answer


def test_qa_service_ranks_clauses_by_null_score_diff_and_skips_unanswerable() -> None:
    """Maddeler arası sıralama per-clause softmax yerine null_score_diff kullanmalı."""

    class _FakeTransformerReader:
        def predict(self, question: str, context: str) -> Dict[str, Any]:
            del question
            if "yanlış" in context:
                # Per-clause softmax yüksek (0.99) ama null_score_diff düşük (-0.5)
                return {
                    "text": "yanlış",
                    "score": 0.99,
                    "null_score_diff": -0.5,
                    "char_start": 0,
                    "char_end": 6,
                    "is_unanswerable": False,
                }
            if "boş" in context:
                return {
                    "text": "",
                    "score": 0.0,
                    "null_score_diff": -5.0,
                    "char_start": None,
                    "char_end": None,
                    "is_unanswerable": True,
                }
            return {
                "text": "15 gün",
                "score": 0.55,
                "null_score_diff": 6.0,
                "char_start": 0,
                "char_end": 6,
                "is_unanswerable": False,
            }

    clauses = [
        Clause(madde_no="1", baslik="FESİH", metin="yanlış madde fesih"),
        Clause(madde_no="2", baslik="FESİH", metin="15 gün önce fesih bildirimi"),
        Clause(madde_no="3", baslik="FESİH", metin="boş madde fesih"),
    ]
    svc = LegalQAService(reader=_FakeTransformerReader())
    ans = svc.answer_question("Fesih süresi nedir?", clauses, top_k_clauses=3)
    assert ans.is_found
    assert ans.madde_no == "2"
    assert ans.answer == "15 gün"


def test_expanded_qa_dataset_has_unanswerables_long_docs_and_breakdown_metrics() -> None:
    examples = load_squad_examples(LEGAL_QA_PATH)
    train, val, test = split_qa_examples_by_document(examples, seed=42)
    for split in (train, val, test):
        assert any(e.is_impossible for e in split), "Her split cevaplanamaz soru içermeli"
        assert any(len(e.context) >= 2000 for e in split), "Her split >512 token uzun sözleşme içermeli"

    breakdown = evaluate_qa_breakdown(
        predictions={"q1": "25.000 TL", "q2": "", "q3": "yanlış"},
        references={"q1": ["25.000 TL"], "q2": [""], "q3": [""]},
    )
    assert breakdown["has_answer"]["exact_match"] == pytest.approx(1.0)
    assert breakdown["no_answer"]["exact_match"] == pytest.approx(0.5)

    parsed = parse_document(RAW_DIR / "kira_ornek_01_temiz.txt")
    rec = evaluate_retriever_recall(
        ClauseRetriever(),
        [("Aylık kira bedeli ne kadardır?", "3"), ("Depozito tutarı nedir?", "5")],
        parsed.maddeler,
        ks=(1, 3),
    )
    assert rec["recall@1"] == pytest.approx(1.0)
    assert rec["mrr"] == pytest.approx(1.0)


def test_real_legal_qa_dataset_and_retriever_benchmark_meet_audit_criteria() -> None:
    """Gerçek sözleşmeli QA veri seti >=100 gerçek test sorusu, ~%20 cevaplanamaz ve 0 PII içermeli."""
    real_qa_path = ROOT_DIR / "data" / "annotated" / "real_legal_qa_squad.json"
    payload = json.loads(real_qa_path.read_text(encoding="utf-8"))
    report = validate_qa_dataset(payload)
    assert report.is_valid, report.errors

    examples = load_squad_examples(real_qa_path)
    train, val, test = split_qa_examples_by_document(examples, seed=42)
    assert len(test) >= 100, f"Test seti en az 100 gerçek soru içermeli, bulunan: {len(test)}"
    assert len(val) >= 50

    tr_docs = {e.doc_id for e in train}
    va_docs = {e.doc_id for e in val}
    te_docs = {e.doc_id for e in test}
    assert tr_docs.isdisjoint(va_docs)
    assert tr_docs.isdisjoint(te_docs)
    assert va_docs.isdisjoint(te_docs)
    # Test ve validation yalnızca gerçek sözleşmelerden (real_*) oluşmalı
    assert all(d.startswith("real_") for d in te_docs)
    assert all(d.startswith("real_") for d in va_docs)

    unans_ratio = sum(e.is_impossible for e in test) / len(test)
    assert 0.15 <= unans_ratio <= 0.30, f"Test cevaplanamaz oranı dengeli olmalı: {unans_ratio:.2%}"
    assert any(len(e.context) >= 2000 for e in test), "Test setinde >512 token uzun gerçek sözleşme olmalı"

    # KVKK PII kontrolü (test bağlamları)
    for ex in test:
        pii = anonymize_contract_text(ex.context, strict_tckn_checksum=False)
        assert not pii.counts_by_label, f"Maskelenmemiş PII ({ex.doc_id}): {pii.counts_by_label}"

    # Retriever benchmark raporu doğrulaması
    bench_path = ROOT_DIR / "reports" / "retriever_benchmark.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    assert bench["evaluated_docs"] >= 20
    assert bench["total_queries"] >= 50
    assert bench["recall@3"] >= 0.70


def test_batched_qa_and_standard_audit_call_predict_batch() -> None:
    """Aşama 4.1: run_standard_audit 12 soruyu tek predict_batch çağrısıyla yürütmeli."""

    class _SpyBatchReader:
        def __init__(self) -> None:
            self.batch_calls = 0
            self.total_pairs = 0
            self.single_calls = 0

        def predict(self, question: str, context: str) -> dict:
            self.single_calls += 1
            return {"text": "", "score": 0.0, "char_start": None, "char_end": None}

        def predict_batch(self, pairs: list[tuple[str, str]]) -> list[dict]:
            self.batch_calls += 1
            self.total_pairs += len(pairs)
            out = []
            for _q, ctx in pairs:
                if "25.000 TL" in ctx:
                    idx = ctx.index("25.000 TL")
                    out.append({"text": "25.000 TL", "score": 0.91, "char_start": idx, "char_end": idx + 9})
                else:
                    out.append({"text": "", "score": 0.0, "char_start": None, "char_end": None})
            return out

    spy = _SpyBatchReader()
    svc = LegalQAService(reader=spy, retriever=ClauseRetriever())
    parsed = parse_document(ROOT_DIR / "data" / "raw" / "kira_ornek_01_temiz.txt")
    summary = run_standard_audit(parsed, svc, top_k_clauses=3)
    assert spy.batch_calls == 1
    assert spy.single_calls == 0
    assert spy.total_pairs == summary.total_questions * 3
    assert summary.answered_count >= 1


def test_hybrid_rrf_retriever_fuses_bm25_and_dense_ranks() -> None:
    """Aşama 4.3: Dense kodlayıcı verildiğinde ClauseRetriever RRF ile iki sıralamayı birleştirmeli."""

    class _DummyDenseEncoder:
        def rank_clauses(self, question: str, clauses: list[Clause]) -> list[tuple[float, int]]:
            # Madde 2'yi semantik olarak 1. sıraya koy
            return [(0.95, 1), (0.20, 0), (0.10, 2)]

    clauses = [
        Clause(madde_no="1", baslik="KONU", metin="Kiralanan taşınmaz teslim edilmiştir."),
        Clause(madde_no="2", baslik="GİDERLER", metin="Elektrik, su ve apartman aidatı kullanıcıya aittir."),
        Clause(madde_no="3", baslik="SÜRE", metin="Sözleşme süresi 1 yıldır."),
    ]
    hybrid = ClauseRetriever(
        dense_encoder=_DummyDenseEncoder(),  # type: ignore[arg-type]
        rrf_k=10,
        bm25_weight=0.4,
        dense_weight=0.6,
    )
    results = hybrid.retrieve("Yan masrafları kim üstlenir?", clauses, top_k=3)
    assert len(results) == 3
    assert results[0].clause.madde_no == "2"
    assert results[0].score > results[1].score
