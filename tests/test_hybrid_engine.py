"""Faz 5 Hibrit Motor (Eksik Madde, Hibrit Risk, Mantıksal Çelişki, Orkestratör) testleri."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.hybrid_engine import (
    ClauseEntity,
    HybridContractAnalyzer,
    detect_contradictions,
    detect_missing_clauses,
    score_contract_risks,
    score_to_risk_level,
)
from src.hybrid_engine.analyzer import main as hybrid_cli_main
from src.hybrid_engine.schema import (
    VALID_CONTRACT_TYPES,
    VALID_CONTRADICTION_CATEGORIES,
    VALID_RISK_LEVELS,
    VALID_RISK_SOURCES,
)
from src.parser import parse_bytes, parse_document

ROOT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_KIRA_PATH = ROOT_DIR / "data" / "raw" / "kira_ornek_01_temiz.txt"
MOCK_REPORT_PATH = ROOT_DIR / "tests" / "fixtures" / "mock_analysis_report.json"


def _parse_inline(text: str, filename: str = "test_contract.txt"):
    return parse_bytes(text.encode("utf-8"), filename, enable_ocr=False)


# =====================================================================
# 1. Şema ve Mock Sözleşme Doğrulaması
# =====================================================================


def test_score_to_risk_level_boundaries() -> None:
    assert score_to_risk_level(0) == "low"
    assert score_to_risk_level(34) == "low"
    assert score_to_risk_level(35) == "medium"
    assert score_to_risk_level(64) == "medium"
    assert score_to_risk_level(65) == "high"
    assert score_to_risk_level(100) == "high"


def test_mock_fixture_conforms_to_shared_contract() -> None:
    payload = json.loads(MOCK_REPORT_PATH.read_text(encoding="utf-8"))
    required_top = {
        "session_id",
        "document",
        "overall_risk_score",
        "overall_risk_level",
        "risk_summary",
        "clauses",
        "missing_clauses",
        "risky_clauses",
        "contradictions",
        "audit_summary",
        "timings_ms",
        "warnings",
    }
    assert required_top.issubset(payload.keys())
    assert payload["document"]["contract_type"] in VALID_CONTRACT_TYPES
    assert payload["overall_risk_level"] in VALID_RISK_LEVELS
    assert 0 <= payload["overall_risk_score"] <= 100
    for r in payload["risky_clauses"]:
        assert r["risk_level"] in VALID_RISK_LEVELS
        assert r["source"] in VALID_RISK_SOURCES
    for c in payload["contradictions"]:
        assert c["category"] in VALID_CONTRADICTION_CATEGORIES
        assert c["severity"] in VALID_RISK_LEVELS


# =====================================================================
# 2. Eksik Madde Tespiti
# =====================================================================


def test_missing_clauses_standard_kira_has_no_high_missing() -> None:
    parsed = parse_document(SAMPLE_KIRA_PATH)
    missing = detect_missing_clauses(parsed, "kira")
    missing_ids = {m.rule_id for m in missing}
    # Standart kira örneğinde temel zorunlu maddeler tamdır
    assert "kira_taraflar" not in missing_ids
    assert "kira_bedeli_odeme" not in missing_ids
    assert "kira_depozito" not in missing_ids
    assert "kira_sure_fesih" not in missing_ids
    assert "kira_yetkili_mahkeme" not in missing_ids
    # Alt kiralama hükmü olmadığı için düşük önemde yakalanmalı
    assert "kira_alt_kiralama" in missing_ids
    assert all(m.severity != "high" for m in missing)


def test_missing_clauses_minimal_kira_detects_gaps() -> None:
    text = """KONUT KİRA SÖZLEŞMESİ
MADDE 1 - TARAFLAR
Kiraya Veren: [TARAF_1] ve Kiracı: [TARAF_2] arasında düzenlenmiştir.
MADDE 2 - KİRA BEDELİ
Aylık kira bedeli 20.000 TL olup banka hesabına ödenecektir.
"""
    parsed = _parse_inline(text)
    missing_ids = {m.rule_id for m in detect_missing_clauses(parsed, "kira")}
    assert "kira_depozito" in missing_ids
    assert "kira_yetkili_mahkeme" in missing_ids
    assert "kira_sure_fesih" in missing_ids
    assert "kira_artis_orani" in missing_ids


def test_missing_clauses_nda_detects_missing_exceptions_and_ip() -> None:
    text = """GİZLİLİK SÖZLEŞMESİ (NDA)
MADDE 1 - TARAFLAR
Bilgi Veren A.Ş. ile Bilgi Alan Ltd. Şti. arasında imzalanmıştır.
MADDE 2 - GİZLİ BİLGİ TANIMI
Her türlü ticari sır, teknik doküman ve mali veri gizli bilgi sayılır.
MADDE 3 - YETKİLİ MAHKEME
İşbu sözleşmeye Türk Hukuku uygulanır; uyuşmazlıklarda İstanbul Mahkemeleri yetkilidir.
"""
    parsed = _parse_inline(text)
    missing_ids = {m.rule_id for m in detect_missing_clauses(parsed, "nda")}
    assert "nda_istisnalar" in missing_ids
    assert "nda_iade_imha" in missing_ids
    assert "nda_fikri_mulkiyet" in missing_ids
    assert "nda_yetkili_mahkeme" not in missing_ids


def test_missing_clauses_qa_semantic_confirmation_suppresses_false_missing() -> None:
    text = """KONUT KİRA SÖZLEŞMESİ
MADDE 1 - TARAFLAR
Kiraya Veren ve Kiracı arasında yapılmıştır.
MADDE 2 - DİĞER HUSUSLAR
Anlaşmazlık halinde taraflar çözüm arayacaktır.
"""
    parsed = _parse_inline(text)
    fake_audit = {
        "contract_type": "kira",
        "items": [
            {
                "question_id": "kira_q12",
                "answer": "İstanbul Mahkemeleri",
                "score": 0.91,
                "is_found": True,
            }
        ],
    }
    missing_ids = {m.rule_id for m in detect_missing_clauses(parsed, "kira", audit_summary=fake_audit)}
    assert "kira_yetkili_mahkeme" not in missing_ids


def test_missing_clauses_unknown_type_returns_empty() -> None:
    parsed = _parse_inline("MADDE 1 - KONU\nGenel protokol metnidir.")
    assert detect_missing_clauses(parsed, "unknown") == []


# =====================================================================
# 3. Hibrit Risk Skorlama (Kural + NER)
# =====================================================================


def test_risk_scorer_clean_standard_kira_is_low_risk() -> None:
    parsed = parse_document(SAMPLE_KIRA_PATH)
    clause_scores, risky = score_contract_risks(parsed, "kira")
    assert risky == []
    assert all(level == "low" and score == 0 for score, level in clause_scores.values())


def test_risk_scorer_catches_rule_and_numeric_tbk_risks() -> None:
    text = """KONUT KİRA SÖZLEŞMESİ
MADDE 1 - DEPOZİTO VE FAİZ
Kiracı 5 aylık kira bedeli tutarında depozito ödeyecektir. Depozito hiçbir şartta iade edilmeyecektir.
Geç ödemede aylık %12 gecikme faizi uygulanır.
MADDE 2 - FESİH VE SORUMLULUK
Kiraya veren herhangi bir gerekçe göstermeksizin tek taraflı feshedebilir. Kiracı tüm zararlardan sınırsız sorumludur.
"""
    parsed = _parse_inline(text)
    clause_scores, risky = score_contract_risks(parsed, "kira")
    rule_ids = {r.rule_id for r in risky}

    assert "kira_excessive_deposit_tbk342" in rule_ids
    assert "kira_deposit_non_refundable" in rule_ids
    assert "excessive_monthly_delay_interest" in rule_ids
    assert "unilateral_termination_no_cause" in rule_ids
    assert "unlimited_liability" in rule_ids
    assert clause_scores["1"][1] == "high"
    assert clause_scores["2"][1] == "high"


def test_risk_scorer_hybrid_synergy_and_ner_only_detection() -> None:
    text = """GİZLİLİK SÖZLEŞMESİ
MADDE 1 - FESİH
Bilgi Veren herhangi bir gerekçe göstermeksizin tek taraflı feshedebilir.
MADDE 2 - ÖZEL YÜKÜMLÜLÜK
Bilgi Alan taraf gelecekteki tüm gelirlerinin yarısını paylaşmayı kabul eder.
"""
    parsed = _parse_inline(text)
    entities_by_clause = {
        "1": [
            ClauseEntity(
                text="herhangi bir gerekçe göstermeksizin tek taraflı feshedebilir",
                label="RISKLI_IFADE",
                score=0.92,
                start=12,
                end=72,
            )
        ],
        "2": [
            ClauseEntity(
                text="gelecekteki tüm gelirlerinin yarısını paylaşmayı kabul eder",
                label="RISKLI_IFADE",
                score=0.88,
                start=17,
                end=76,
            )
        ],
    }

    _, risky_rule_only = score_contract_risks(parsed, "nda")
    _, risky_hybrid = score_contract_risks(parsed, "nda", entities_by_clause=entities_by_clause)

    m1_rule = next(r for r in risky_rule_only if r.madde_no == "1")
    m1_hybrid = next(r for r in risky_hybrid if r.madde_no == "1")
    m2_ner = next(r for r in risky_hybrid if r.madde_no == "2")

    assert m1_rule.source == "rule"
    assert m1_hybrid.source == "hybrid"
    assert m1_hybrid.risk_score > m1_rule.risk_score
    assert m2_ner.source == "ner"
    assert m2_ner.rule_id is None
    assert m2_ner.risk_level == "high"


# =====================================================================
# 4. Mantıksal Çelişki Tespiti
# =====================================================================


def test_contradictions_clean_standard_kira_has_zero_false_positives() -> None:
    parsed = parse_document(SAMPLE_KIRA_PATH)
    assert detect_contradictions(parsed) == []


def test_contradiction_duration_mismatch_and_equivalent_no_false_positive() -> None:
    conflicting = _parse_inline(
        """KİRA SÖZLEŞMESİ
MADDE 3 - SÜRE
İşbu kira sözleşmesi 1 yıl süre ile geçerlidir.
MADDE 11 - ÖZEL ŞARTLAR
Sözleşme süresi 24 ay boyunca geçerlidir.
"""
    )
    found = detect_contradictions(conflicting)
    assert len(found) == 1
    assert found[0].category == "duration"
    assert found[0].clause_a.madde_no == "3"
    assert found[0].clause_b.madde_no == "11"

    # Eşdeğer ifadeler ("1 yıl" == "12 ay") çelişki sayılmamalı
    consistent = _parse_inline(
        """KİRA SÖZLEŞMESİ
MADDE 3 - SÜRE
İşbu kira sözleşmesi 1 yıl süre ile geçerlidir.
MADDE 11 - ÖZEL ŞARTLAR
Sözleşme süresi 12 ay boyunca geçerlidir.
"""
    )
    assert detect_contradictions(consistent) == []


def test_contradiction_date_conflict_and_reversed_order() -> None:
    text = """KİRA SÖZLEŞMESİ
MADDE 2 - BAŞLANGIÇ
Sözleşme 01.06.2026 tarihinde başlar.
MADDE 5 - BİTİŞ
Sözleşme 01.01.2026 tarihinde biter.
MADDE 9 - YÜRÜRLÜK
İşbu sözleşme 15.07.2026 tarihinde yürürlüğe girer.
"""
    parsed = _parse_inline(text)
    found = [c for c in detect_contradictions(parsed) if c.category == "date"]
    assert len(found) >= 2


def test_contradiction_amount_monthly_annual_and_installments() -> None:
    text = """KİRA VE ÖDEME SÖZLEŞMESİ
MADDE 2 - AYLIK KİRA
Aylık kira bedeli 25.000 TL olarak belirlenmiştir.
MADDE 4 - YILLIK TOPLAM
Bir yıllık kira bedeli 360.000 TL olarak ödenir.
MADDE 6 - TOPLAM HİZMET BEDELİ
Toplam bedel 100.000 TL olarak kararlaştırılmıştır.
MADDE 7 - ÖDEME PLANI
1. taksit 60.000 TL peşin ödenecektir. 2. taksit 60.000 TL teslimde ödenecektir.
"""
    parsed = _parse_inline(text)
    found = [c for c in detect_contradictions(parsed) if c.category == "amount"]
    assert len(found) == 2
    explanations = " ".join(c.explanation for c in found)
    assert "300,000" in explanations
    assert "120,000" in explanations


def test_contradiction_jurisdiction_city_arbitration_and_law() -> None:
    text = """GİZLİLİK SÖZLEŞMESİ
MADDE 8 - YETKİLİ MAHKEME
İşbu sözleşmeye Türk Hukuku uygulanır; uyuşmazlıklarda İstanbul Mahkemeleri yetkilidir.
MADDE 12 - ÖZEL HÜKÜM
Uyuşmazlıklarda Ankara Mahkemeleri ve İcra Daireleri yetkilidir.
MADDE 13 - TAHKİM VE HUKUK
Tüm ihtilaflar tahkim yoluyla ve İngiliz Hukuku çerçevesinde çözümlenir.
"""
    parsed = _parse_inline(text)
    found = [c for c in detect_contradictions(parsed) if c.category == "jurisdiction"]
    assert len(found) >= 3


def test_contradiction_termination_notice_and_immediate() -> None:
    text = """KİRA SÖZLEŞMESİ
MADDE 6 - FESİH BİLDİRİMİ
Taraflar sözleşmeyi en az 30 gün önceden yazılı bildirim ile feshedebilir.
MADDE 10 - ÖZEL FESİH
Kiraya veren herhangi bir bildirim olmaksızın derhal feshedebilir.
MADDE 11 - EK İHBAR
Fesih için en az 15 gün önce yazılı bildirim yapılması zorunludur.
"""
    parsed = _parse_inline(text)
    found = [c for c in detect_contradictions(parsed) if c.category == "termination"]
    assert len(found) >= 2


# =====================================================================
# 5. Uçtan Uca HybridContractAnalyzer & CLI
# =====================================================================


def test_hybrid_analyzer_end_to_end_demo_risky_contract() -> None:
    demo_contract = """KONUT KİRA SÖZLEŞMESİ (DEMO)

MADDE 1 - TARAFLAR
Kiraya Veren: [TARAF_1], Kiracı: [TARAF_2] arasında imzalanmıştır.

MADDE 2 - KİRA BEDELİ
Aylık kira bedeli 25.000 TL olup her ayın 5. günü ödenecektir.

MADDE 3 - SÜRE VE FESİH
İşbu kira sözleşmesi 01.01.2026 tarihinde başlamak üzere 1 yıl süre ile geçerlidir.
Kiracı en az 30 gün önceden yazılı bildirim ile sözleşmeyi feshedebilir.

MADDE 4 - YETKİLİ MAHKEME
Uyuşmazlıklarda İstanbul Mahkemeleri yetkilidir.

MADDE 5 - ÖZEL ŞARTLAR
Sözleşme süresi 24 ay boyunca geçerlidir. Kiraya veren herhangi bir gerekçe göstermeksizin tek taraflı feshedebilir.
Kiracı doğacak her türlü zarardan sınırsız sorumludur. Uyuşmazlıklarda Ankara Mahkemeleri yetkilidir.
"""
    analyzer = HybridContractAnalyzer(enable_ner=False, enable_qa=True, qa_model_dir=None)
    report = analyzer.analyze_text(demo_contract, filename="demo_kira.txt")
    data = report.to_dict()

    assert data["document"]["contract_type"] == "kira"
    assert data["overall_risk_level"] == "high"
    assert data["overall_risk_score"] >= 70
    assert len(data["contradictions"]) >= 2
    assert len(data["risky_clauses"]) >= 2
    assert len(data["missing_clauses"]) >= 1
    assert data["audit_summary"]["contract_type"] == "kira"
    assert data["timings_ms"]["total"] >= 0

    # Çelişen ve riskli olan Madde 5 sol panelde "high" olarak işaretlenmeli
    m5 = next(c for c in data["clauses"] if c["madde_no"] == "5")
    assert m5["risk_level"] == "high"
    # JSON serileştirilebilirlik doğrulaması
    serialized = json.dumps(data, ensure_ascii=False)
    assert "demo_kira.txt" in serialized


def test_hybrid_analyzer_clean_sample_file_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    analyzer = HybridContractAnalyzer(enable_ner=False, enable_qa=True, qa_model_dir=None)
    report = analyzer.analyze_file(SAMPLE_KIRA_PATH)
    assert report.overall_risk_level == "low"
    assert report.contradictions == []
    assert report.risky_clauses == []

    exit_code = hybrid_cli_main(["--input", str(SAMPLE_KIRA_PATH), "--no-ner"])
    assert exit_code == 0
    out = capsys.readouterr().out
    parsed_out = json.loads(out)
    assert parsed_out["document"]["contract_type"] == "kira"
    assert parsed_out["overall_risk_level"] == "low"


def test_missing_clauses_semantic_similarity_recognizes_paraphrase() -> None:
    from src.hybrid_engine import compute_semantic_similarity

    # Farklı çekim ekleriyle yazılmış (birebir anahtar kelime geçmeyen) bakım/aidat maddesi
    paraphrased = _parse_inline(
        """KONUT KİRA SÖZLEŞMESİ
MADDE 1 - GENEL KULLANIM
Taşınmazın olağan bakımı, esaslı onarımı ve apartman giderleri ile eşyaların teslimi kiracı tarafından üstlenilir.
"""
    )
    sim = compute_semantic_similarity(
        paraphrased.maddeler[0].metin,
        "taşınmazın olağan bakımı esaslı onarımı demirbaş eşyaların hasarsız teslimi apartman aidatı",
    )
    assert sim >= 0.28
    missing_ids = {m.rule_id for m in detect_missing_clauses(paraphrased, "kira")}
    assert "kira_bakim_onarim" not in missing_ids


def test_contradictions_use_ner_and_qa_structured_outputs() -> None:
    # Madde 1'de kural regex'inin yakalayamayacağı kısa/olağandışı ifade var, ama NER + QA yapısal değer çıkarıyor
    text = """KONUT KİRA SÖZLEŞMESİ
MADDE 1 - ÖZET
Taraflar kendi aralarında 12 ay ve İzmir konusunda mutabıktır.
MADDE 2 - ÖZEL HÜKÜMLER
Sözleşme süresi 24 ay boyunca geçerlidir. Uyuşmazlıklarda Ankara Mahkemeleri yetkilidir.
"""
    parsed = _parse_inline(text)

    # NER & QA olmadan Madde 1'deki kısa ifadeler yakalanmaz
    assert detect_contradictions(parsed) == []

    # NER `YETKILI_MAHKEME` + QA `kira_q05` ("12 ay") verildiğinde her iki çelişki yakalanmalı
    entities_by_clause = {
        "1": [ClauseEntity(text="İzmir", label="YETKILI_MAHKEME", score=0.92, start=35, end=40)]
    }
    audit_summary = {
        "contract_type": "kira",
        "items": [
            {
                "question_id": "kira_q05",
                "answer": "12 ay",
                "score": 0.94,
                "madde_no": "1",
                "is_found": True,
            }
        ],
    }
    found = detect_contradictions(parsed, entities_by_clause=entities_by_clause, audit_summary=audit_summary)
    categories = {c.category for c in found}
    assert "duration" in categories
    assert "jurisdiction" in categories


def test_hybrid_analyzer_invokes_ner_predict_text_interface() -> None:
    from src.models.ner.ner_inference import EntityPrediction

    class _DummyPredictor:
        def predict_text(self, text: str, *, min_score: float = 0.5):
            if "25.000 TL" in text:
                idx = text.index("25.000 TL")
                return [EntityPrediction(text="25.000 TL", label="TUTAR", score=0.99, start=idx, end=idx + 9)]
            return []

    analyzer = HybridContractAnalyzer(ner_extractor=_DummyPredictor(), enable_ner=True, enable_qa=False)
    report = analyzer.analyze_file(SAMPLE_KIRA_PATH)
    m3 = next(c for c in report.clauses if c.madde_no == "3")
    assert any(e.text == "25.000 TL" and e.label == "TUTAR" for e in m3.entities)


