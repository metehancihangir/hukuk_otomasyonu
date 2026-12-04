"""Faz 7 — Aşama 2: Gerçek İnsan Kronometreli Süre Azaltma & Hata Yakalama Deneyi Aracı.

Kullanım:
  python scripts/run_human_timing_trial.py --participant "Üye A" --order manual-first
  python scripts/run_human_timing_trial.py --participant "Üye B" --order system-first
  python scripts/run_human_timing_trial.py --report-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.hybrid_engine import HybridContractAnalyzer

DEFAULT_TRIALS_PATH = ROOT_DIR / "reports" / "faz7_evaluation" / "human_stopwatch_trials.json"

TRIAL_CONTRACTS = [
    ("demo_sunum_sozlesmesi.txt", ROOT_DIR / "data" / "raw" / "demo_sunum_sozlesmesi.txt", 5),
    ("real_kira_01.txt", ROOT_DIR / "data" / "raw" / "real_kira" / "real_kira_01.txt", 2),
    ("real_kira_02.txt", ROOT_DIR / "data" / "raw" / "real_kira" / "real_kira_02.txt", 3),
    ("real_nda_01.txt", ROOT_DIR / "data" / "raw" / "real_nda" / "real_nda_01.txt", 0),
    ("real_nda_02.txt", ROOT_DIR / "data" / "raw" / "real_nda" / "real_nda_02.txt", 3),
]


def load_trials(path: Path = DEFAULT_TRIALS_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("trials", [])


def save_trials(trials: Sequence[Dict[str, Any]], path: Path = DEFAULT_TRIALS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_trials(trials)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "trials": list(trials),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def summarize_trials(trials: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not trials:
        return {
            "total_trials": 0,
            "participants": 0,
            "avg_manual_min": 0.0,
            "avg_assisted_min": 0.0,
            "overall_reduction_percent": 0.0,
        }
    manual_vals = [float(t["manual_sec"]) for t in trials if t.get("manual_sec") is not None]
    assisted_vals = [float(t["assisted_total_sec"]) for t in trials if t.get("assisted_total_sec") is not None]
    avg_m = (sum(manual_vals) / len(manual_vals) / 60.0) if manual_vals else 0.0
    avg_a = (sum(assisted_vals) / len(assisted_vals) / 60.0) if assisted_vals else 0.0
    reduction = ((1.0 - avg_a / avg_m) * 100.0) if avg_m > 0 else 0.0
    return {
        "total_trials": len(trials),
        "participants": len({t["participant"] for t in trials}),
        "avg_manual_min": round(avg_m, 2),
        "avg_assisted_min": round(avg_a, 2),
        "overall_reduction_percent": round(reduction, 2),
    }


def format_markdown_table(trials: Sequence[Dict[str, Any]]) -> str:
    if not trials:
        return "_Henüz kayıtlı kronometre deneyi bulunmuyor._"
    lines = [
        "| Katılımcı | Sözleşme | Sıra | Manuel (dk) | Sistem Destekli (dk) | Azalma (%) | Manuel Bulgu | Sistem Bulgu |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for t in trials:
        m_min = t["manual_sec"] / 60.0
        a_min = t["assisted_total_sec"] / 60.0
        red = ((1.0 - a_min / m_min) * 100.0) if m_min > 0 else 0.0
        lines.append(
            f"| {t['participant']} | `{t['filename']}` | {t['order']} | {m_min:.2f} | {a_min:.2f} | **%{red:.1f}** | {t['manual_issues_found']} | {t['assisted_issues_found']} |"
        )
    s = summarize_trials(trials)
    lines.append(
        f"| **GENEL ORTALAMA ({s['participants']} kişi)** | **{s['total_trials']} deneme** | — | **{s['avg_manual_min']:.2f}** | **{s['avg_assisted_min']:.2f}** | **%{s['overall_reduction_percent']:.1f}** | — | — |"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Faz 7 Gerçek İnsan Kronometre Deneyi Aracı")
    parser.add_argument("--participant", default="Katılımcı-1", help="Katılımcı kodu/adı")
    parser.add_argument("--order", choices=["manual-first", "system-first"], default="manual-first")
    parser.add_argument("--output", default=str(DEFAULT_TRIALS_PATH), help="Kayıt JSON dosyası")
    parser.add_argument("--report-only", action="store_true", help="Mevcut kayıtlardan Markdown tablosu yazdır")
    args = parser.parse_args(argv)

    out_path = Path(args.output)
    trials = load_trials(out_path)
    if args.report_only:
        print(format_markdown_table(trials))
        return 0

    analyzer = HybridContractAnalyzer()
    print(f"=== Kronometre Deneyi Başlıyor | Katılımcı: {args.participant} | Sıra: {args.order} ===")

    for fname, fpath, expected_issues in TRIAL_CONTRACTS:
        if not fpath.exists():
            continue
        print(f"\n--- Sözleşme: {fname} ({fpath}) ---")

        def _run_manual() -> tuple[float, int]:
            input("  [MANUEL] Sözleşmeyi açıp incelemeye hazır olduğunuzda ENTER'a basın...")
            t0 = time.perf_counter()
            input("  [MANUEL] İnceleme bittiğinde ENTER'a basın...")
            elapsed = round(time.perf_counter() - t0, 2)
            raw = input("  [MANUEL] Tespit ettiğiniz risk/çelişki/eksik madde sayısı (tam sayı): ").strip()
            return elapsed, int(raw) if raw.isdigit() else 0

        def _run_assisted() -> tuple[float, float, int]:
            print("  [SİSTEM] Hibrit analiz çalıştırılıyor...")
            t_sys0 = time.perf_counter()
            rep = analyzer.analyze_file(fpath, enable_ocr=False)
            sys_sec = round(time.perf_counter() - t_sys0, 2)
            print(
                f"  [SİSTEM] Tamamlandı ({sys_sec} sn) | Risk: {rep.overall_risk_score}/100 ({rep.overall_risk_level}) | "
                f"Çelişki: {len(rep.contradictions)} | Eksik: {len(rep.missing_clauses)} | Riskli: {len(rep.risky_clauses)}"
            )
            input("  [DESTEKLİ] Raporu okuyup doğrulamaya başlamak için ENTER'a basın...")
            t0 = time.perf_counter()
            input("  [DESTEKLİ] Doğrulama bittiğinde ENTER'a basın...")
            verify_sec = round(time.perf_counter() - t0, 2)
            raw = input("  [DESTEKLİ] Onayladığınız toplam bulgu sayısı (tam sayı): ").strip()
            return sys_sec, round(sys_sec + verify_sec, 2), int(raw) if raw.isdigit() else 0

        if args.order == "manual-first":
            manual_sec, manual_found = _run_manual()
            sys_sec, assisted_total_sec, assisted_found = _run_assisted()
        else:
            sys_sec, assisted_total_sec, assisted_found = _run_assisted()
            manual_sec, manual_found = _run_manual()

        trials.append(
            {
                "participant": args.participant,
                "filename": fname,
                "order": args.order,
                "expected_issues": expected_issues,
                "manual_sec": manual_sec,
                "system_compute_sec": sys_sec,
                "assisted_total_sec": assisted_total_sec,
                "manual_issues_found": manual_found,
                "assisted_issues_found": assisted_found,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        save_trials(trials, out_path)
        print(f"  Kaydedildi -> {out_path}")

    print("\n=== ÖZET MARKDOWN TABLOSU ===")
    print(format_markdown_table(trials))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
