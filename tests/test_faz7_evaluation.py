"""Faz 7 değerlendirme betiği, benchmark veri seti ve canlı demo sözleşmesi testleri."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_faz7_evaluation import (
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_DEMO_PATH,
    run_all,
)
from src.hybrid_engine import HybridContractAnalyzer


def test_faz7_benchmark_dataset_structure() -> None:
    payload = json.loads(DEFAULT_BENCHMARK_PATH.read_text(encoding="utf-8"))
    contracts = payload["contracts"]
    assert len(contracts) == 40
    standard = [c for c in contracts if c.get("difficulty") == "standard"]
    stress = [c for c in contracts if c.get("difficulty") == "stress"]
    assert len(standard) == 20
    assert len(stress) == 20
    positives = [c for c in contracts if c["expected_contradictions"]]
    negatives = [c for c in contracts if not c["expected_contradictions"]]
    assert len(positives) >= 20
    assert len(negatives) >= 14
    covered_cats = {cat for c in positives for cat in c["expected_contradictions"]}
    assert covered_cats == {"duration", "date", "amount", "jurisdiction", "termination"}


def test_stage1_ner_sure_filter_and_turkish_city_title() -> None:
    from src.hybrid_engine.contradiction_detector import _tr_title
    from src.models.ner.ner_inference import EntityPrediction, _filter_spurious_entities

    assert _tr_title("istanbul") == "İstanbul"
    assert _tr_title("izmir") == "İzmir"
    assert _tr_title("eskişehir") == "Eskişehir"

    raw = [
        EntityPrediction(text="beş", label="SURE", score=0.76, start=0, end=3),
        EntityPrediction(text="iki", label="SURE", score=0.95, start=4, end=7),
        EntityPrediction(text="1 yıl", label="SURE", score=0.99, start=8, end=13),
        EntityPrediction(text="15 gün", label="SURE", score=0.99, start=14, end=20),
    ]
    kept = _filter_spurious_entities(raw)
    assert [e.text for e in kept] == ["1 yıl", "15 gün"]


def test_human_stopwatch_trial_summary_and_markdown(tmp_path: Path) -> None:
    from scripts.run_human_timing_trial import (
        format_markdown_table,
        load_trials,
        save_trials,
        summarize_trials,
    )

    out = tmp_path / "trials.json"
    sample_trials = [
        {
            "participant": "Üye A",
            "filename": "real_kira_01.txt",
            "order": "manual-first",
            "manual_sec": 1200.0,
            "system_compute_sec": 12.0,
            "assisted_total_sec": 180.0,
            "manual_issues_found": 1,
            "assisted_issues_found": 2,
        }
    ]
    save_trials(sample_trials, out)
    loaded = load_trials(out)
    assert len(loaded) == 1
    summary = summarize_trials(loaded)
    assert summary["overall_reduction_percent"] == 85.0
    md = format_markdown_table(loaded)
    assert "real_kira_01.txt" in md
    assert "%85.0" in md


def test_demo_sunum_sozlesmesi_meets_roadmap_exact_spec() -> None:
    """YOL_HARITASI Faz 7: 2 çelişki, 1 eksik madde ve 2 yüksek riskli ifade."""
    assert DEFAULT_DEMO_PATH.exists()
    analyzer = HybridContractAnalyzer(enable_ner=False, enable_qa=True, qa_model_dir=None)
    report = analyzer.analyze_file(DEFAULT_DEMO_PATH, enable_ocr=False)

    assert report.document.contract_type == "kira"
    assert len(report.contradictions) == 2
    assert len(report.missing_clauses) == 1
    assert sum(1 for r in report.risky_clauses if r.risk_level == "high") == 2
    assert report.overall_risk_level == "high"
    assert report.overall_risk_score >= 85


def test_faz7_evaluation_pipeline_fast_mode_generates_summary_and_charts(tmp_path: Path) -> None:
    summary = run_all(fast=True, output_dir=tmp_path)

    assert (tmp_path / "faz7_evaluation_summary.json").exists()
    assert (tmp_path / "ablation_comparison.png").exists()
    assert (tmp_path / "time_reduction_chart.png").exists()
    assert (tmp_path / "model_performance_overview.png").exists()

    # Çelişki benchmark doğruluğu yüksek olmalı
    assert summary["contradiction_benchmark"]["document_level"]["accuracy"] >= 0.90
    assert summary["contradiction_benchmark"]["category_level_overall"]["f1"] >= 0.90

    # Hibrit motor makro F1'de hem rule_only hem dl_only'den >= olmalı
    abl = summary["ablation"]
    assert abl["hybrid"]["macro_f1"] >= abl["rule_only"]["macro_f1"]
    assert abl["hybrid"]["macro_f1"] >= abl["dl_only"]["macro_f1"]

    # Süre azaltma hedefi >= %70 sağlanmalı
    assert summary["time_reduction"]["contract_count"] >= 5
    assert summary["time_reduction"]["target_met_70_percent"] is True
