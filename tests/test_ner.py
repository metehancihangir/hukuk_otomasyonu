"""Faz 3 Türkçe Hukuk NER veri bölme, hizalama, metrik ve çıkarım testleri."""

import json
from pathlib import Path
from typing import List

import numpy as np

from src.models.ner.dataset import (
    align_labels_with_tokens,
    label_studio_to_bio,
    load_label_mappings,
    split_by_document,
)
from src.models.ner.evaluate_ner import (
    analyze_errors,
    compute_ner_metrics,
    decode_predictions_and_labels,
)
from src.models.ner.ner_inference import (
    EntityPrediction,
    annotate_clauses_with_predictor,
    merge_bio_spans,
)
from src.parser.pipeline import parse_document

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_split_by_document_prevents_data_leakage() -> None:
    records = [
        {"id": "doc1_m1", "doc_id": "sozlesme_1", "tokens": ["A"], "ner_tags": ["O"]},
        {"id": "doc1_m2", "doc_id": "sozlesme_1", "tokens": ["B"], "ner_tags": ["O"]},
        {"id": "doc2_m1", "doc_id": "sozlesme_2", "tokens": ["C"], "ner_tags": ["O"]},
        {"id": "doc3_m1", "doc_id": "sozlesme_3", "tokens": ["D"], "ner_tags": ["O"]},
        {"id": "doc4_m1", "doc_id": "sozlesme_4", "tokens": ["E"], "ner_tags": ["O"]},
        {"id": "doc5_m1", "doc_id": "sozlesme_5", "tokens": ["F"], "ner_tags": ["O"]},
        {"id": "doc6_m1", "doc_id": "sozlesme_6", "tokens": ["G"], "ner_tags": ["O"]},
    ]
    splits = split_by_document(records, seed=42)
    assert splits["train"] and splits["validation"] and splits["test"]

    train_docs = {r["doc_id"] for r in splits["train"]}
    val_docs = {r["doc_id"] for r in splits["validation"]}
    test_docs = {r["doc_id"] for r in splits["test"]}

    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)


def test_align_labels_with_tokens_masks_special_and_subwords() -> None:
    # Örnek: [CLS], "Ahmet", "Yıl", "##maz", "geldi", [SEP]
    word_ids = [None, 0, 1, 1, 2, None]
    word_label_ids = [1, 2, 0]  # B-TARAF=1, I-TARAF=2, O=0

    aligned = align_labels_with_tokens(word_ids, word_label_ids, label_all_tokens=False)
    assert aligned == [-100, 1, 2, -100, 0, -100]

    aligned_all = align_labels_with_tokens(word_ids, word_label_ids, label_all_tokens=True)
    assert aligned_all == [-100, 1, 2, 2, 0, -100]


def test_label_studio_to_bio_converts_spans_accurately() -> None:
    text = "Kiraya Veren Ahmet Yılmaz 25.000 TL ödeyecektir."
    ls_export = [
        {
            "id": 10,
            "data": {"filename": "kira_test.txt", "contract_type": "kira", "text": text},
            "annotations": [
                {
                    "result": [
                        {
                            "value": {
                                "start": text.index("Ahmet Yılmaz"),
                                "end": text.index("Ahmet Yılmaz") + len("Ahmet Yılmaz"),
                                "labels": ["TARAF"],
                            }
                        },
                        {
                            "value": {
                                "start": text.index("25.000 TL"),
                                "end": text.index("25.000 TL") + len("25.000 TL"),
                                "labels": ["TUTAR"],
                            }
                        },
                    ]
                }
            ],
        }
    ]
    bio_records = label_studio_to_bio(ls_export)
    assert len(bio_records) == 1
    assert bio_records[0]["doc_id"] == "kira_test.txt"
    tags = bio_records[0]["ner_tags"]
    assert "B-TARAF" in tags and "I-TARAF" in tags
    assert "B-TUTAR" in tags and "I-TUTAR" in tags


def test_decode_metrics_and_error_analysis() -> None:
    _, label2id, id2label = load_label_mappings()
    # 1 cümle, 4 token: [CLS], Ahmet, Yılmaz, [SEP]
    gold_ids = np.array([[-100, label2id["B-TARAF"], label2id["I-TARAF"], -100]])
    num_labels = len(id2label)
    logits = np.zeros((1, 4, num_labels), dtype=float)
    logits[0, 1, label2id["B-TARAF"]] = 10.0
    logits[0, 2, label2id["O"]] = 10.0  # kasıtlı yanlış tahmin

    true_seqs, pred_seqs = decode_predictions_and_labels(logits, gold_ids, id2label)
    assert true_seqs == [["B-TARAF", "I-TARAF"]]
    assert pred_seqs == [["B-TARAF", "O"]]

    metrics = compute_ner_metrics(true_seqs, pred_seqs)
    assert metrics["f1"] == 0.0  # tam span eşleşmediği için seqeval 0 döner

    report = analyze_errors([["Ahmet", "Yılmaz"]], true_seqs, pred_seqs)
    assert report["top_confusion_pairs"][0]["transition"] == "I-TARAF -> O"


def test_merge_bio_spans_and_parser_integration() -> None:
    text = "Kiracı Mehmet Kaya aylık 25.000 TL ödeyecektir."
    token_preds = [
        {"tag": "O", "score": 0.99, "start": 0, "end": 6},
        {"tag": "B-TARAF", "score": 0.95, "start": 7, "end": 13},
        {"tag": "I-TARAF", "score": 0.93, "start": 14, "end": 18},
        {"tag": "O", "score": 0.98, "start": 19, "end": 24},
        {"tag": "B-TUTAR", "score": 0.97, "start": 25, "end": 31},
        {"tag": "I-TUTAR", "score": 0.96, "start": 32, "end": 34},
        {"tag": "O", "score": 0.99, "start": 35, "end": 46},
    ]
    entities = merge_bio_spans(text, token_preds)
    assert len(entities) == 2
    assert entities[0].label == "TARAF" and entities[0].text == "Mehmet Kaya"
    assert entities[1].label == "TUTAR" and entities[1].text == "25.000 TL"

    # Faz 2 parser entegrasyonu testi (sahte predictor ile)
    class _DummyPredictor:
        def predict_text(self, clause_text: str) -> List[EntityPrediction]:
            if "25.000 TL" in clause_text:
                idx = clause_text.index("25.000 TL")
                return [EntityPrediction("25.000 TL", "TUTAR", 0.99, idx, idx + 9)]
            return []

    parsed = parse_document(ROOT_DIR / "data" / "raw" / "kira_ornek_01_temiz.txt")
    annotated = annotate_clauses_with_predictor(parsed.to_clauses_json(), _DummyPredictor())
    assert len(annotated) >= 5
    assert any(
        ent["label"] == "TUTAR" and ent["text"] == "25.000 TL"
        for clause in annotated
        for ent in clause["entities"]
    )


def test_colab_notebook_is_valid_json() -> None:
    nb_path = ROOT_DIR / "notebooks" / "faz3_ner_colab_egitim.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6


def test_expanded_ner_dataset_has_60_docs_and_zero_verbatim_leakage() -> None:
    from src.data_prep.validate_dataset import load_ner_labels, validate_ner_dataset

    expanded_path = ROOT_DIR / "data" / "annotated" / "expanded_ner_bio.json"
    records = json.loads(expanded_path.read_text(encoding="utf-8"))
    valid_labels = load_ner_labels(ROOT_DIR / "data" / "annotated" / "ner_schema.json")

    report = validate_ner_dataset(records, valid_labels)
    assert report.is_valid, report.errors
    assert len(records) == 300
    assert len({r["doc_id"] for r in records}) == 60
    assert len({r["text"] for r in records}) == 300, "Her kayıt benzersiz metin olmalıdır"
    assert any("%" in tok for r in records for tok in r["tokens"]), "% işareti korunmalıdır"

    splits = split_by_document(records, seed=42)
    train_docs = {r["doc_id"] for r in splits["train"]}
    val_docs = {r["doc_id"] for r in splits["validation"]}
    test_docs = {r["doc_id"] for r in splits["test"]}
    assert len(train_docs) == 42 and len(val_docs) == 9 and len(test_docs) == 9
    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)

    train_texts = {r["text"] for r in splits["train"]}
    val_texts = {r["text"] for r in splits["validation"]}
    test_texts = {r["text"] for r in splits["test"]}
    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)


# ---------------------------------------------------------------------------
# Faz 3 ek testleri: augment_ner, plot_metrics, dry_run
# ---------------------------------------------------------------------------


def test_augment_ner_increases_weak_class_support_and_validates_bio() -> None:
    """augment_ner: zayıf sınıf sayısını artırmalı ve validate_ner_dataset'ten geçmeli."""
    from src.data_prep.augment_ner import augment_dataset
    from src.data_prep.validate_dataset import load_ner_labels, validate_ner_dataset

    records = [
        {
            "id": "test_aug_doc1_m1",
            "doc_id": "test_aug_doc1",
            "contract_type": "kira",
            "tokens": ["herhangi", "bir", "neden", "göstermeksizin", "fesih"],
            "ner_tags": ["B-RISKLI_IFADE", "I-RISKLI_IFADE", "I-RISKLI_IFADE", "I-RISKLI_IFADE", "O"],
        },
        {
            "id": "test_aug_doc2_m1",
            "doc_id": "test_aug_doc2",
            "contract_type": "nda",
            "tokens": ["Ahmet", "Yılmaz", "taraf", "olarak"],
            "ner_tags": ["B-TARAF", "I-TARAF", "O", "O"],
        },
    ]
    augmented, report = augment_dataset(records, min_count=5, seed=42)
    assert report["original_count"] == 2
    assert report["augmented_count"] == 2
    assert report["total_count"] == 4
    assert report["entity_support_after"]["RISKLI_IFADE"] > report["entity_support_before"]["RISKLI_IFADE"]

    aug_docs = [r["doc_id"] for r in augmented if r["doc_id"].startswith("aug_")]
    assert len(aug_docs) == report["augmented_count"]

    valid_labels = load_ner_labels(ROOT_DIR / "data" / "annotated" / "ner_schema.json")
    val_report = validate_ner_dataset(augmented, valid_labels)
    assert val_report.is_valid, val_report.errors


def test_plot_metrics_runs_with_evaluate_ner_schema(tmp_path: Path) -> None:
    """plot_metrics: `analyze_errors()` çıktısı formatıyla grafikleri hatasız üretmeli."""
    import matplotlib

    matplotlib.use("Agg")
    from src.models.ner.plot_metrics import generate_plots

    error_data = {
        "overall": {"precision": 0.75, "recall": 0.70, "f1": 0.72},
        "weakest_entities": [
            {"entity": "SURE", "precision": 0.65, "recall": 0.55, "f1": 0.60, "support": 12},
            {"entity": "TUTAR", "precision": 0.75, "recall": 0.70, "f1": 0.72, "support": 10},
            {"entity": "TARAF", "precision": 0.90, "recall": 0.80, "f1": 0.85, "support": 14},
        ],
        "top_confusion_pairs": [
            {"transition": "B-TARAF -> O", "count": 3},
            {"transition": "I-SURE -> O", "count": 2},
        ],
    }
    ea_file = tmp_path / "error_analysis.json"
    ea_file.write_text(json.dumps(error_data), encoding="utf-8")

    produced = generate_plots(ea_file, tmp_path)
    assert "entity_f1_bar" in produced
    assert Path(produced["entity_f1_bar"]).exists()
    assert "confusion_heatmap" in produced
    assert Path(produced["confusion_heatmap"]).exists()


def test_dry_run_produces_checkpoint(tmp_path: Path) -> None:
    """dry_run: 2 adımlık eğitim config.json, summary ve error_analysis kaydetmeli."""
    from src.models.ner.train_ner import train_ner_model

    out_dir = tmp_path / "ner_dry_run"
    summary = train_ner_model(max_steps=2, epochs=1, output_dir=out_dir)

    assert (out_dir / "config.json").exists(), f"config.json bulunamadı: {out_dir}"
    assert (out_dir / "training_summary.json").exists()
    assert (out_dir / "error_analysis.json").exists()
    assert "split_sizes" in summary


def test_align_word_predictions_groups_subwords_masks_placeholders_and_filters_score() -> None:
    """Çıkarımda devam subword'leri kelimeyi bölmemeli, KVKK yer tutucuları ve düşük skorlar elenmelidir."""
    from src.models.ner.ner_inference import (
        _extract_word_spans,
        _find_placeholder_ranges,
        align_word_predictions,
    )

    text = "Bedel 25.000 TL olup [IBAN_1] hesabına ödenecektir."
    word_spans = _extract_word_spans(text)
    # word_spans: 0=Bedel, 1=25.000, 2=TL, 3=olup, 4=[, 5=IBAN_1, 6=], 7=hesabına, 8=ödenecektir, 9=.
    word_ids = [None, 0, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, None]
    # 25.000'in 2. ve 3. subword'leri kasıtlı gürültü (.000 -> B-CEZAI_SART),
    # [IBAN_1] içi kasıtlı B-TARAF, 'olup' düşük skorlu B-SURE (0.30)
    pred_tags = [
        "O", "O",
        "B-TUTAR", "B-CEZAI_SART", "I-CEZAI_SART",
        "I-TUTAR", "B-SURE",
        "O", "B-TARAF", "O",
        "O", "O", "O", "O",
    ]
    pred_scores = [
        1.0, 0.99,
        0.88, 0.35, 0.30,
        0.92, 0.30,
        0.95, 0.70, 0.95,
        0.99, 0.99, 0.99, 1.0,
    ]
    aligned = align_word_predictions(
        word_spans,
        word_ids,
        pred_tags,
        pred_scores,
        placeholder_ranges=_find_placeholder_ranges(text),
    )
    entities = merge_bio_spans(text, aligned, min_score=0.50)
    assert len(entities) == 1
    assert entities[0].label == "TUTAR"
    assert entities[0].text == "25.000 TL"
    assert entities[0].score == 0.9


def test_augmented_dataset_prevents_leakage_in_split_by_document() -> None:
    """augment_dataset + split_by_document: kaynak belge ile augmented kopya farklı kümelere düşmemeli."""
    from src.data_prep.augment_ner import augment_dataset

    base_records = [
        {
            "id": f"doc_{i}_m1",
            "doc_id": f"doc_{i}",
            "contract_type": "kira",
            "tokens": ["herhangi", "bir", "neden", "göstermeksizin", "fesih"],
            "ner_tags": ["B-RISKLI_IFADE", "I-RISKLI_IFADE", "I-RISKLI_IFADE", "I-RISKLI_IFADE", "O"],
        }
        for i in range(1, 8)
    ]
    augmented, _ = augment_dataset(base_records, min_count=20, seed=42)
    splits = split_by_document(augmented, seed=42)

    from src.models.ner.dataset import resolve_doc_group

    train_groups = {resolve_doc_group(r) for r in splits["train"]}
    val_groups = {resolve_doc_group(r) for r in splits["validation"]}
    test_groups = {resolve_doc_group(r) for r in splits["test"]}

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    assert not any(r.get("is_augmented") for r in splits["validation"])
    assert not any(r.get("is_augmented") for r in splits["test"])


def test_subword_budget_chunking_dedup_and_json_contract_input(tmp_path: Path) -> None:
    """Örtüşmeli subword chunking, tekrar silme ve .json sözleşme girdisi doğru çalışmalı."""
    from src.models.ner.ner_inference import (
        LegalNERPredictor,
        _build_word_chunks_by_subword_budget,
        _deduplicate_entities,
        _extract_word_spans,
    )

    class _DummyTok:
        def tokenize(self, word: str) -> List[str]:
            return [word[:3], word[3:]] if len(word) > 3 else [word]

    text = " ".join(f"kelime{i}" for i in range(40))
    spans = _extract_word_spans(text)
    chunks = _build_word_chunks_by_subword_budget(spans, _DummyTok(), max_subwords=20, overlap_words=4)
    assert len(chunks) >= 3
    # Her pencere <= 20 subword sınırında ve ardışık pencereler örtüşmeli
    assert chunks[0][-4:] == chunks[1][:4]

    deduped = _deduplicate_entities(
        [
            EntityPrediction("25.000 TL", "TUTAR", 0.92, 10, 19),
            EntityPrediction("25.000 TL", "TUTAR", 0.80, 10, 19),
            EntityPrediction("25.000", "TUTAR", 0.85, 10, 16),
        ]
    )
    assert len(deduped) == 1 and deduped[0].score == 0.92

    # JSON sözleşme girdisi testi (sahte predictor metodunu bağlayarak)
    pred = object.__new__(LegalNERPredictor)
    pred.predict_text = lambda metin, min_score=None: (
        [EntityPrediction("25.000 TL", "TUTAR", 0.95, metin.index("25.000 TL"), metin.index("25.000 TL") + 9)]
        if "25.000 TL" in metin
        else []
    )
    contract_json = tmp_path / "contract.json"
    contract_json.write_text(
        json.dumps(
            {
                "source_path": "ornek.pdf",
                "title": "Örnek Kira",
                "maddeler": [{"madde_no": "1", "baslik": "BEDEL", "metin": "Aylık 25.000 TL ödenir."}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    res = pred.annotate_contract_file(contract_json)
    assert res["clause_count"] == 1
    assert res["maddeler"][0]["entities"][0]["text"] == "25.000 TL"

    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{bozuk", encoding="utf-8")
    try:
        pred.annotate_contract_file(bad_json)
        assert False, "Bozuk JSON ValueError fırlatmalıydı"
    except ValueError:
        pass


def test_real_combined_ner_dataset_is_valid_anonymized_and_real_only_eval() -> None:
    """Gerçek+sentetik NER veri setinde val/test %100 gerçek sözleşme ve 0 sızıntılı olmalı."""
    from src.data_prep.anonymizer import anonymize_contract_text
    from src.data_prep.validate_dataset import load_ner_labels, validate_ner_dataset

    real_ner_path = ROOT_DIR / "data" / "annotated" / "real_combined_ner_bio.json"
    records = json.loads(real_ner_path.read_text(encoding="utf-8"))
    valid_labels = load_ner_labels(ROOT_DIR / "data" / "annotated" / "ner_schema.json")
    report = validate_ner_dataset(records, valid_labels)
    assert report.is_valid, report.errors

    splits = split_by_document(records, seed=42)
    assert len(splits["train"]) >= 350
    assert len(splits["validation"]) >= 25
    assert len(splits["test"]) >= 60
    assert all(r.get("source") == "real" for r in splits["validation"])
    assert all(r.get("source") == "real" for r in splits["test"])

    tr_docs = {r["doc_id"] for r in splits["train"]}
    va_docs = {r["doc_id"] for r in splits["validation"]}
    te_docs = {r["doc_id"] for r in splits["test"]}
    assert tr_docs.isdisjoint(va_docs)
    assert tr_docs.isdisjoint(te_docs)
    assert va_docs.isdisjoint(te_docs)

    tr_texts = {r["text"] for r in splits["train"]}
    te_texts = {r["text"] for r in splits["test"]}
    assert tr_texts.isdisjoint(te_texts)

    for rec in splits["test"]:
        pii = anonymize_contract_text(rec["text"], strict_tckn_checksum=False)
        assert not pii.counts_by_label, f"PII bulundu ({rec['id']}): {pii.counts_by_label}"

    # Aşama 3: Gerçek test kümesinde azınlık sınıflar (CEZAI_SART, RISKLI_IFADE) dahil 8 sınıf da temsil edilmeli
    test_entities = {
        tag[2:]
        for rec in splits["test"]
        for tag in rec["ner_tags"]
        if tag.startswith("B-")
    }
    assert {"CEZAI_SART", "RISKLI_IFADE", "YUKUMLULUK", "SURE", "YETKILI_MAHKEME"}.issubset(test_entities)


def test_compute_class_weights_boosts_rare_entities_and_keeps_o_unit() -> None:
    """Sınıf ağırlıkları O etiketini 1.0'da tutmalı ve nadir varlıkları [1.0, max_weight] bandında artırmalı."""
    from src.models.ner.train_ner import compute_class_weights

    # Label 0 = O (çok sık), Label 1 = sık varlık (16), Label 2 = nadir varlık (1), Label 3 = orta (4)
    train_items = [
        {"labels": [-100, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, -100]},
        {"labels": [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 2]},
    ]
    weights = compute_class_weights(train_items, num_labels=4, o_label_id=0, max_weight=3.5)
    assert weights.shape == (4,)
    assert float(weights[0]) == 1.0
    assert float(weights[1]) == 1.0
    assert abs(float(weights[3]) - 2.0) < 1e-5
    assert abs(float(weights[2]) - 3.5) < 1e-5  # sqrt(16/1)=4.0 -> capped at 3.5
