"""Faz 7: Değerlendirme, Ablation (Kural vs. DL vs. Hibrit), %70 Süre Azaltma Deneyi ve Grafik Üretici.

Kullanım:
  python scripts/run_faz7_evaluation.py                # Gerçek NER + QA checkpoint'leri ile tam deney
  python scripts/run_faz7_evaluation.py --fast         # Hızlı çevrimdışı mod (CI/test için)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.hybrid_engine.analyzer import HybridContractAnalyzer
from src.hybrid_engine.contradiction_detector import detect_contradictions
from src.hybrid_engine.missing_clauses import (
    DEFAULT_REQUIRED_CLAUSES_PATH,
    detect_missing_clauses,
    load_required_clause_rules,
)
from src.hybrid_engine.risk_scorer import score_contract_risks
from src.hybrid_engine.schema import ClauseEntity, MissingClause
from src.parser import parse_bytes

DEFAULT_BENCHMARK_PATH = ROOT_DIR / "data" / "annotated" / "faz7_benchmark_contracts.json"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "reports" / "faz7_evaluation"
DEFAULT_DEMO_PATH = ROOT_DIR / "data" / "raw" / "demo_sunum_sozlesmesi.txt"

TIME_BENCHMARK_FILES = [
    ("kira_ornek_01_temiz.txt", ROOT_DIR / "data" / "raw" / "kira_ornek_01_temiz.txt"),
    ("kira_ornek_02_riskli_celiskili.txt", ROOT_DIR / "data" / "raw" / "kira_ornek_02_riskli_celiskili.txt"),
    ("nda_ornek_01_temiz.txt", ROOT_DIR / "data" / "raw" / "nda_ornek_01_temiz.txt"),
    ("demo_sunum_sozlesmesi.txt", ROOT_DIR / "data" / "raw" / "demo_sunum_sozlesmesi.txt"),
    ("real_kira_01.txt", ROOT_DIR / "data" / "raw" / "real_kira" / "real_kira_01.txt"),
    ("real_kira_02.txt", ROOT_DIR / "data" / "raw" / "real_kira" / "real_kira_02.txt"),
    ("real_nda_01.txt", ROOT_DIR / "data" / "raw" / "real_nda" / "real_nda_01.txt"),
    ("real_nda_02.txt", ROOT_DIR / "data" / "raw" / "real_nda" / "real_nda_02.txt"),
]


def _binary_metrics(tp: int, fp: int, fn: int, tn: int) -> Dict[str, Any]:
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    error_rate = (fp + fn) / total if total > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "error_rate": round(error_rate, 4),
    }


def _dl_only_naive_contradictions(
    entities_by_clause: Mapping[str, Sequence[ClauseEntity]],
) -> Set[str]:
    """Sembolik kural/normalizasyon olmadan yalnızca ham NER metin farklılığına bakan saf DL baseline."""
    label_to_cat = {
        "SURE": "duration",
        "TARIH": "date",
        "TUTAR": "amount",
        "CEZAI_SART": "amount",
        "YETKILI_MAHKEME": "jurisdiction",
    }
    values_by_cat: Dict[str, Set[Tuple[str, str]]] = {}
    for m_no, ents in entities_by_clause.items():
        for e in ents:
            cat = label_to_cat.get(e.label)
            if cat and e.score >= 0.55:
                values_by_cat.setdefault(cat, set()).add((str(m_no), e.text.strip().lower()))

    predicted_cats: Set[str] = set()
    for cat, pairs in values_by_cat.items():
        clauses = {m for m, _ in pairs}
        texts = {t for _, t in pairs}
        if len(clauses) >= 2 and len(texts) >= 2:
            predicted_cats.add(cat)
    return predicted_cats


def _dl_only_missing_clauses(
    contract_type: str,
    audit_summary: Mapping[str, Any],
    rules_path: Path = DEFAULT_REQUIRED_CLAUSES_PATH,
) -> Set[str]:
    """Kural ve anahtar kelime olmadan yalnızca QA standart denetim yanıtlarına dayalı saf DL baseline."""
    rules_bank = load_required_clause_rules(rules_path)
    rules = rules_bank.get(contract_type, [])
    answered_ids = {
        str(item.get("question_id", ""))
        for item in audit_summary.get("items", [])
        if item.get("is_found") and float(item.get("score", 0.0)) >= 0.45
    }
    missing: Set[str] = set()
    for rule in rules:
        if not (rule.qa_question_ids and any(qid in answered_ids for qid in rule.qa_question_ids)):
            missing.add(rule.rule_id)
    return missing


def run_benchmark_and_ablation(
    analyzer: HybridContractAnalyzer,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
) -> Dict[str, Any]:
    """20 altın etiketli sözleşme üzerinde Çelişki Benchmark + 3-kollu Ablation çalıştırır."""
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    contracts = payload["contracts"]
    rules_bank = load_required_clause_rules(DEFAULT_REQUIRED_CLAUSES_PATH)

    # Sayaçlar: {"rule_only" | "dl_only" | "hybrid": {task: [tp, fp, fn, tn]}}
    modes = ("rule_only", "dl_only", "hybrid")
    tasks = ("contradiction", "risk", "missing")
    counts: Dict[str, Dict[str, List[int]]] = {
        m: {t: [0, 0, 0, 0] for t in tasks} for m in modes
    }
    split_counts: Dict[str, Dict[str, Dict[str, List[int]]]] = {
        diff: {m: {t: [0, 0, 0, 0] for t in tasks} for m in modes}
        for diff in ("standard", "stress")
    }
    # Belge düzeyinde çelişki var/yok doğruluğu (Hibrit)
    doc_contra_counts = [0, 0, 0, 0]  # tp, fp, fn, tn
    per_category_counts: Dict[str, List[int]] = {
        cat: [0, 0, 0, 0] for cat in ("duration", "date", "amount", "jurisdiction", "termination")
    }
    all_categories = tuple(per_category_counts.keys())

    for entry in contracts:
        ctype = entry["contract_type"]
        diff = entry.get("difficulty", "standard")
        if diff not in split_counts:
            diff = "standard"
        parsed = parse_bytes(entry["text"].encode("utf-8"), f"{entry['id']}.txt", enable_ocr=False)

        # Gerçek NER & QA çıkarımı (bir kez hesaplanır, ablation kolları arasında paylaşılır)
        entities_by_clause = analyzer._run_ner(parsed)
        audit_summary = analyzer._run_qa_audit(parsed, ctype)
        trusted_audit = audit_summary if analyzer.qa_transformer_loaded else None

        gold_contra_cats = set(entry["expected_contradictions"])
        gold_risky_clauses = {str(m) for m in entry["expected_risky_clauses"]}
        gold_missing_ids = set(entry["expected_missing_rule_ids"])
        all_clause_nos = {str(c.madde_no) for c in parsed.maddeler}
        all_rule_ids = {r.rule_id for r in rules_bank.get(ctype, [])}

        # --- 1. ÇELİŞKİ TESPİTİ ---
        pred_contra_rule = {c.category for c in detect_contradictions(parsed)}
        pred_contra_dl = _dl_only_naive_contradictions(entities_by_clause)
        pred_contra_hybrid = {
            c.category
            for c in detect_contradictions(
                parsed,
                entities_by_clause=entities_by_clause,
                audit_summary=trusted_audit,
            )
        }

        for mode, pred_set in (
            ("rule_only", pred_contra_rule),
            ("dl_only", pred_contra_dl),
            ("hybrid", pred_contra_hybrid),
        ):
            for cat in all_categories:
                in_gold = cat in gold_contra_cats
                in_pred = cat in pred_set
                idx = 0 if (in_gold and in_pred) else (1 if (not in_gold and in_pred) else (2 if (in_gold and not in_pred) else 3))
                counts[mode]["contradiction"][idx] += 1
                split_counts[diff][mode]["contradiction"][idx] += 1
                if mode == "hybrid":
                    per_category_counts[cat][idx] += 1

        # Belge düzeyinde çelişki var/yok (Hibrit)
        has_gold_c = len(gold_contra_cats) > 0
        has_pred_c = len(pred_contra_hybrid) > 0
        d_idx = 0 if (has_gold_c and has_pred_c) else (1 if (not has_gold_c and has_pred_c) else (2 if (has_gold_c and not has_pred_c) else 3))
        doc_contra_counts[d_idx] += 1

        # --- 2. RİSKLİ İFADE TESPİTİ ---
        _, risky_rule_list = score_contract_risks(parsed, ctype, entities_by_clause={})
        pred_risk_rule = {str(r.madde_no) for r in risky_rule_list}

        pred_risk_dl = {
            str(m_no)
            for m_no, ents in entities_by_clause.items()
            if any(e.label in ("RISKLI_IFADE", "CEZAI_SART") and e.score >= 0.55 for e in ents)
        }

        _, risky_hybrid_list = score_contract_risks(parsed, ctype, entities_by_clause=entities_by_clause)
        pred_risk_hybrid = {str(r.madde_no) for r in risky_hybrid_list}

        for mode, pred_set in (
            ("rule_only", pred_risk_rule),
            ("dl_only", pred_risk_dl),
            ("hybrid", pred_risk_hybrid),
        ):
            for m_no in all_clause_nos:
                in_gold = m_no in gold_risky_clauses
                in_pred = m_no in pred_set
                idx = 0 if (in_gold and in_pred) else (1 if (not in_gold and in_pred) else (2 if (in_gold and not in_pred) else 3))
                counts[mode]["risk"][idx] += 1
                split_counts[diff][mode]["risk"][idx] += 1

        # --- 3. EKSİK MADDE TESPİTİ ---
        pred_missing_rule = {
            m.rule_id
            for m in detect_missing_clauses(
                parsed,
                ctype,
                entities_by_clause={},
                audit_summary={},
                semantic_threshold=1.1,  # Yalnızca birebir anahtar kelime
            )
        }
        pred_missing_dl = _dl_only_missing_clauses(ctype, audit_summary)
        pred_missing_hybrid = {
            m.rule_id
            for m in detect_missing_clauses(
                parsed,
                ctype,
                entities_by_clause=entities_by_clause,
                audit_summary=trusted_audit,
            )
        }

        for mode, pred_set in (
            ("rule_only", pred_missing_rule),
            ("dl_only", pred_missing_dl),
            ("hybrid", pred_missing_hybrid),
        ):
            for rid in all_rule_ids:
                in_gold = rid in gold_missing_ids
                in_pred = rid in pred_set
                idx = 0 if (in_gold and in_pred) else (1 if (not in_gold and in_pred) else (2 if (in_gold and not in_pred) else 3))
                counts[mode]["missing"][idx] += 1
                split_counts[diff][mode]["missing"][idx] += 1

    def _summarize_counts(c_map: Dict[str, Dict[str, List[int]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for mode in modes:
            mode_res: Dict[str, Any] = {}
            f1s: List[float] = []
            errs: List[float] = []
            for task in tasks:
                m_dict = _binary_metrics(*c_map[mode][task])
                mode_res[task] = m_dict
                f1s.append(m_dict["f1"])
                errs.append(m_dict["error_rate"])
            mode_res["macro_f1"] = round(sum(f1s) / len(f1s), 4)
            mode_res["macro_error_rate"] = round(sum(errs) / len(errs), 4)
            out[mode] = mode_res
        return out

    ablation = _summarize_counts(counts)
    ablation_by_difficulty = {
        diff: _summarize_counts(split_counts[diff]) for diff in ("standard", "stress")
    }

    contradiction_benchmark = {
        "total_contracts": len(contracts),
        "standard_contracts": sum(1 for c in contracts if c.get("difficulty", "standard") == "standard"),
        "stress_contracts": sum(1 for c in contracts if c.get("difficulty") == "stress"),
        "positive_contracts": sum(1 for c in contracts if c["expected_contradictions"]),
        "negative_contracts": sum(1 for c in contracts if not c["expected_contradictions"]),
        "document_level": _binary_metrics(*doc_contra_counts),
        "category_level_overall": ablation["hybrid"]["contradiction"],
        "per_category": {cat: _binary_metrics(*vals) for cat, vals in per_category_counts.items()},
    }

    return {
        "contradiction_benchmark": contradiction_benchmark,
        "ablation": ablation,
        "ablation_by_difficulty": ablation_by_difficulty,
    }


def run_time_reduction_experiment(
    analyzer: HybridContractAnalyzer,
    files: Sequence[Tuple[str, Path]] = TIME_BENCHMARK_FILES,
) -> Dict[str, Any]:
    """8 sözleşme üzerinde gerçek sistem hesaplama süresi + şeffaf manuel/destekli inceleme kıyaslaması."""
    rows: List[Dict[str, Any]] = []

    for label, path in files:
        if not path.exists():
            continue
        raw_text = path.read_text(encoding="utf-8")
        word_count = len(raw_text.split())

        t0 = time.perf_counter()
        report = analyzer.analyze_file(path, enable_ocr=False)
        wall_sec = round(time.perf_counter() - t0, 3)

        clause_count = report.document.clause_count
        flagged_items = (
            len(report.contradictions)
            + len(report.risky_clauses)
            + len(report.missing_clauses)
        )

        # Şeffaf modelleme (raporda açıkça 'analitik/simüle insan inceleme modeli' olarak belirtilir):
        # Manuel inceleme: ~95 kelime/dk hukuki dikkatli okuma + 22 sn/madde çapraz kontrol ve checklist
        manual_sec = (word_count / 95.0) * 60.0 + clause_count * 22.0
        # Sistem destekli inceleme: gerçek sistem süresi + 45 sn özet kart tarama + 25 sn/bulgu avukat doğrulaması
        assisted_sec = wall_sec + 45.0 + flagged_items * 25.0
        reduction_pct = max(0.0, (1.0 - assisted_sec / manual_sec) * 100.0) if manual_sec > 0 else 0.0

        rows.append(
            {
                "filename": label,
                "contract_type": report.document.contract_type,
                "word_count": word_count,
                "clause_count": clause_count,
                "flagged_items": flagged_items,
                "system_compute_sec": wall_sec,
                "timings_ms": report.timings_ms.to_dict(),
                "manual_review_min": round(manual_sec / 60.0, 2),
                "system_assisted_min": round(assisted_sec / 60.0, 2),
                "reduction_percent": round(reduction_pct, 2),
            }
        )

    total_manual = sum(r["manual_review_min"] for r in rows)
    total_assisted = sum(r["system_assisted_min"] for r in rows)
    avg_compute_sec = round(sum(r["system_compute_sec"] for r in rows) / len(rows), 2) if rows else 0.0
    overall_reduction = round((1.0 - total_assisted / total_manual) * 100.0, 2) if total_manual > 0 else 0.0

    return {
        "methodology_note": (
            "system_compute_sec gerçek yerel CPU çalışma süresidir (Parser + BERTurk NER + BERTurk QA + Hibrit Motor). "
            "manual_review_min (~95 kelime/dk + 22 sn/madde çapraz kontrol) ve system_assisted_min "
            "(system_compute_sec + 45 sn özet + 25 sn/bulgu doğrulama) tekrarlanabilir analitik zaman modelidir."
        ),
        "contract_count": len(rows),
        "avg_system_compute_sec": avg_compute_sec,
        "total_manual_min": round(total_manual, 2),
        "total_system_assisted_min": round(total_assisted, 2),
        "overall_reduction_percent": overall_reduction,
        "target_met_70_percent": overall_reduction >= 70.0,
        "contracts": rows,
    }


def verify_demo_contract(
    analyzer: HybridContractAnalyzer,
    demo_path: Path = DEFAULT_DEMO_PATH,
) -> Dict[str, Any]:
    """Canlı demo sözleşmesini (`2 çelişki, 1 eksik madde, 2 yüksek risk`) doğrular."""
    report = analyzer.analyze_file(demo_path, enable_ocr=False)
    return {
        "filename": demo_path.name,
        "contract_type": report.document.contract_type,
        "overall_risk_score": report.overall_risk_score,
        "overall_risk_level": report.overall_risk_level,
        "contradictions_count": len(report.contradictions),
        "missing_clauses_count": len(report.missing_clauses),
        "risky_clauses_count": len(report.risky_clauses),
        "high_risky_clauses_count": sum(1 for r in report.risky_clauses if r.risk_level == "high"),
        "ner_entity_count": sum(len(c.entities) for c in report.clauses),
        "qa_answered_count": report.audit_summary.get("answered_count", 0),
        "timings_ms": report.timings_ms.to_dict(),
        "contradictions": [c.to_dict() for c in report.contradictions],
        "missing_clauses": [m.to_dict() for m in report.missing_clauses],
        "risky_clauses": [r.to_dict() for r in report.risky_clauses],
    }


def _load_existing_phase_metrics() -> Dict[str, Any]:
    ner_path = ROOT_DIR / "reports" / "faz3_ner" / "training_summary.json"
    qa_path = ROOT_DIR / "reports" / "faz4_qa_eval_metrics.json"
    ret_path = ROOT_DIR / "reports" / "retriever_benchmark.json"

    ner_data = json.loads(ner_path.read_text(encoding="utf-8")) if ner_path.exists() else {}
    qa_data = json.loads(qa_path.read_text(encoding="utf-8")) if qa_path.exists() else {}
    ret_data = json.loads(ret_path.read_text(encoding="utf-8")) if ret_path.exists() else {}

    return {
        "faz3_ner_real_test": {
            "test_records": ner_data.get("split_sizes", {}).get("test", 0),
            "precision_pct": round(ner_data.get("evaluation", {}).get("overall", {}).get("precision", 0.0) * 100, 2),
            "recall_pct": round(ner_data.get("evaluation", {}).get("overall", {}).get("recall", 0.0) * 100, 2),
            "f1_pct": round(ner_data.get("evaluation", {}).get("overall", {}).get("f1", 0.0) * 100, 2),
        },
        "faz4_qa_real_test": {
            "test_questions": qa_data.get("splits", {}).get("test_count", 0),
            "baseline_em_pct": qa_data.get("baseline", {}).get("test_metrics", {}).get("em_percent", 0.0),
            "baseline_f1_pct": qa_data.get("baseline", {}).get("test_metrics", {}).get("f1_percent", 0.0),
            "finetuned_em_pct": qa_data.get("test_metrics", {}).get("em_percent", 0.0),
            "finetuned_f1_pct": qa_data.get("test_metrics", {}).get("f1_percent", 0.0),
            "no_answer_f1_pct": qa_data.get("test_breakdown", {}).get("no_answer", {}).get("f1_percent", 0.0),
        },
        "faz4_retriever": {
            "queries": ret_data.get("total_queries", 0),
            "recall_at_1_pct": round(ret_data.get("recall@1", 0.0) * 100, 2),
            "recall_at_3_pct": round(ret_data.get("recall@3", 0.0) * 100, 2),
            "recall_at_5_pct": round(ret_data.get("recall@5", 0.0) * 100, 2),
            "mrr": round(ret_data.get("mrr", 0.0), 4),
        },
    }


def generate_charts(summary: Dict[str, Any], output_dir: Path) -> List[str]:
    """Faz 7 sunumu ve raporu için 3 yüksek çözünürlüklü grafik üretir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # 1. Ablation Comparison Chart
    abl = summary["ablation"]
    labels = ["Çelişki Tespiti", "Riskli İfade", "Eksik Madde", "Makro Ortalama"]
    rule_f1 = [
        abl["rule_only"]["contradiction"]["f1"] * 100,
        abl["rule_only"]["risk"]["f1"] * 100,
        abl["rule_only"]["missing"]["f1"] * 100,
        abl["rule_only"]["macro_f1"] * 100,
    ]
    dl_f1 = [
        abl["dl_only"]["contradiction"]["f1"] * 100,
        abl["dl_only"]["risk"]["f1"] * 100,
        abl["dl_only"]["missing"]["f1"] * 100,
        abl["dl_only"]["macro_f1"] * 100,
    ]
    hyb_f1 = [
        abl["hybrid"]["contradiction"]["f1"] * 100,
        abl["hybrid"]["risk"]["f1"] * 100,
        abl["hybrid"]["missing"]["f1"] * 100,
        abl["hybrid"]["macro_f1"] * 100,
    ]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar(x - w, rule_f1, w, label="Sadece Kural Tabanlı", color="#f59e0b")
    b2 = ax.bar(x, dl_f1, w, label="Sadece Derin Öğrenme (NER/QA)", color="#6366f1")
    b3 = ax.bar(x + w, hyb_f1, w, label="Hibrit Motor (Kural + DL)", color="#10b981")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.2), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("F1 Skoru (%)")
    ax.set_title("Faz 7 Ablation Karşılaştırması: Sadece Kural vs. Sadece DL vs. Hibrit", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")
    fig.tight_layout()
    p1 = output_dir / "ablation_comparison.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Time Reduction Chart
    tr = summary["time_reduction"]
    c_rows = tr["contracts"]
    short_names = [r["filename"].replace(".txt", "").replace("_", "\n") for r in c_rows]
    manual_m = [r["manual_review_min"] for r in c_rows]
    assisted_m = [r["system_assisted_min"] for r in c_rows]

    x2 = np.arange(len(short_names))
    w2 = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    m_bars = ax.bar(x2 - w2 / 2, manual_m, w2, label="Manuel İnceleme (dk)", color="#ef4444")
    a_bars = ax.bar(x2 + w2 / 2, assisted_m, w2, label="Sistem Destekli İnceleme (dk)", color="#2563eb")

    for bar in m_bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 0.3), ha="center", va="bottom", fontsize=8)
    for bar in a_bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 0.3), ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("İnceleme Süresi (Dakika)")
    ax.set_title(
        f"Sözleşme İnceleme Süresi Azaltma Deneyi (Genel Azalma: %{tr['overall_reduction_percent']:.1f} | Hedef: ≥ %70)",
        fontweight="bold",
    )
    ax.set_xticks(x2)
    ax.set_xticklabels(short_names, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")
    fig.tight_layout()
    p2 = output_dir / "time_reduction_chart.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Overall Model Performance Overview Chart
    pm = summary["model_performance"]
    cb = summary["contradiction_benchmark"]
    metric_names = [
        "NER F1\n(Gerçek Test)",
        "QA Zero-Shot\nEM",
        "QA Fine-Tuned\nEM",
        "QA Fine-Tuned\nF1",
        "QA No-Answer\n(Halüsinasyon)",
        "BM25\nRecall@5",
        "Çelişki\nTespit F1",
    ]
    metric_vals = [
        pm["faz3_ner_real_test"]["f1_pct"],
        pm["faz4_qa_real_test"]["baseline_em_pct"],
        pm["faz4_qa_real_test"]["finetuned_em_pct"],
        pm["faz4_qa_real_test"]["finetuned_f1_pct"],
        pm["faz4_qa_real_test"]["no_answer_f1_pct"],
        pm["faz4_retriever"]["recall_at_5_pct"],
        cb["category_level_overall"]["f1"] * 100,
    ]
    colors = ["#0ea5e9", "#94a3b8", "#2563eb", "#1d4ed8", "#10b981", "#8b5cf6", "#059669"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bars = ax.bar(metric_names, metric_vals, color=colors, width=0.58)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"%{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 1.5), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Skor (%)")
    ax.set_title("Hukukta YZ — Uçtan Uca Model ve Hibrit Motor Performans Özeti", fontweight="bold")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p3 = output_dir / "model_performance_overview.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def run_all(
    *,
    fast: bool = False,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Dict[str, Any]:
    analyzer = HybridContractAnalyzer(
        ner_model_dir=None if fast else None or (ROOT_DIR / "checkpoints" / "ner_turkish_legal"),
        qa_model_dir=None if fast else None or (ROOT_DIR / "checkpoints" / "qa_legal"),
        enable_ner=not fast,
        enable_qa=True,
    )
    bench = run_benchmark_and_ablation(analyzer)
    time_res = run_time_reduction_experiment(analyzer)
    demo_res = verify_demo_contract(analyzer)
    phase_metrics = _load_existing_phase_metrics()

    summary: Dict[str, Any] = {
        "models_used": {
            "ner_transformer_loaded": bool(analyzer.ner_loaded),
            "qa_transformer_loaded": bool(analyzer.qa_transformer_loaded),
            "fast_mode": bool(fast),
        },
        "model_performance": phase_metrics,
        "contradiction_benchmark": bench["contradiction_benchmark"],
        "ablation": bench["ablation"],
        "ablation_by_difficulty": bench["ablation_by_difficulty"],
        "time_reduction": time_res,
        "demo_contract_verification": demo_res,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    charts = generate_charts(summary, output_dir)
    rel_charts: List[str] = []
    for c in charts:
        cp = Path(c)
        try:
            rel_charts.append(str(cp.relative_to(ROOT_DIR)).replace("\\", "/"))
        except ValueError:
            rel_charts.append(str(cp).replace("\\", "/"))
    summary["charts"] = rel_charts

    out_json = output_dir / "faz7_evaluation_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Faz 7 Değerlendirme, Ablation ve Süre Azaltma Deneyi")
    parser.add_argument("--fast", action="store_true", help="Transformer checkpoint yüklemeden hızlı test modu")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Rapor ve grafik çıktı klasörü")
    args = parser.parse_args(argv)

    summary = run_all(fast=args.fast, output_dir=Path(args.output_dir))
    print("=== FAZ 7 DEĞERLENDİRME TAMAMLANDI ===")
    print("Modeller:", summary["models_used"])
    print("Çelişki Benchmark (Belge Düzeyi):", summary["contradiction_benchmark"]["document_level"])
    print("Çelişki Benchmark (Kategori Düzeyi):", summary["contradiction_benchmark"]["category_level_overall"])
    print("Ablation Makro F1:", {k: v["macro_f1"] for k, v in summary["ablation"].items()})
    print("Ablation Makro Hata Oranı:", {k: v["macro_error_rate"] for k, v in summary["ablation"].items()})
    print("Süre Azaltma:", summary["time_reduction"]["overall_reduction_percent"], "% (Hedef >=70%:", summary["time_reduction"]["target_met_70_percent"], ")")
    print("Demo Sözleşmesi:", {
        k: summary["demo_contract_verification"][k]
        for k in ("overall_risk_score", "contradictions_count", "missing_clauses_count", "high_risky_clauses_count")
    })
    print("Grafikler:", summary["charts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
