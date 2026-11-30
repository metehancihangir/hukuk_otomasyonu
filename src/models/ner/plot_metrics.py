"""Faz 3 NER metrik görselleştirme modülü.

`evaluate_ner.analyze_errors()` / `train_ner.py` çıktısı olan
`error_analysis.json` dosyasından:
  - Entity bazlı F1 çubuk grafiği  -> entity_f1_bar.png
  - En sık karışım çiftleri ısısı   -> confusion_heatmap.png

Kullanım:
    python -m src.models.ner.plot_metrics
    python -m src.models.ner.plot_metrics \
        --error-analysis checkpoints/ner_turkish_legal/error_analysis.json \
        --output-dir checkpoints/ner_turkish_legal
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_CHECKPOINT_DIR = (
    Path(__file__).resolve().parents[3] / "checkpoints" / "ner_turkish_legal"
)


def _load_error_analysis(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_per_entity_scores(report: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """`weakest_entities` listesini veya `per_entity_metrics` sözlüğünü okur."""
    per_entity: Dict[str, Dict[str, float]] = {}

    if isinstance(report.get("weakest_entities"), list):
        for item in report["weakest_entities"]:
            name = item.get("entity")
            if name:
                per_entity[str(name)] = {
                    "f1": float(item.get("f1", item.get("f1-score", 0.0))),
                    "precision": float(item.get("precision", 0.0)),
                    "recall": float(item.get("recall", 0.0)),
                    "support": int(item.get("support", 0)),
                }

    if not per_entity and isinstance(report.get("per_entity_metrics"), dict):
        for name, vals in report["per_entity_metrics"].items():
            per_entity[str(name)] = {
                "f1": float(vals.get("f1", vals.get("f1-score", 0.0))),
                "precision": float(vals.get("precision", 0.0)),
                "recall": float(vals.get("recall", 0.0)),
                "support": int(vals.get("support", 0)),
            }

    return per_entity


def _extract_confusion_pairs(report: Dict[str, Any]) -> List[Tuple[str, str, int]]:
    """`top_confusion_pairs` listesini `(true, pred, count)` üçlülerine çevirir."""
    pairs: List[Tuple[str, str, int]] = []
    for item in report.get("top_confusion_pairs", []):
        count = int(item.get("count", 0))
        if "transition" in item and "->" in str(item["transition"]):
            true_lbl, pred_lbl = [part.strip() for part in str(item["transition"]).split("->", 1)]
            pairs.append((true_lbl, pred_lbl, count))
        elif "true" in item and "pred" in item:
            pairs.append((str(item["true"]), str(item["pred"]), count))
    return pairs


def plot_entity_f1_bar(
    per_entity: Dict[str, Dict[str, float]],
    output_path: Path,
) -> None:
    """Entity bazında F1 bar chart oluşturur ve kaydeder."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entities = sorted(per_entity.keys())
    f1_scores = [float(per_entity[e].get("f1", per_entity[e].get("f1-score", 0.0))) for e in entities]

    fig, ax = plt.subplots(figsize=(10, max(4, len(entities) * 0.6)))
    bars = ax.barh(entities, f1_scores, color="#4A90D9", edgecolor="white")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1 Score", fontsize=12)
    ax.set_title("NER Entity Bazlı F1 Skoru", fontsize=14, fontweight="bold")
    ax.axvline(x=0.8, color="green", linestyle="--", linewidth=1.2, label="Hedef: 0.80")
    ax.legend()

    for bar, score in zip(bars, f1_scores):
        ax.text(
            min(score + 0.02, 1.01),
            bar.get_y() + bar.get_height() / 2,
            f"{score:.2f}",
            va="center",
            fontsize=10,
        )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)
    print(f"[plot_metrics] F1 bar chart kaydedildi: {output_path}")


def plot_confusion_heatmap(
    confusion_pairs: List[Tuple[str, str, int]],
    output_path: Path,
    top_n: int = 15,
) -> None:
    """En sık karıştırılan etiket çiftlerinin heatmap'ini oluşturur."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if not confusion_pairs:
        print("[plot_metrics] Confusion pair verisi yok; heatmap atlandı.")
        return

    pairs = sorted(confusion_pairs, key=lambda x: x[2], reverse=True)[:top_n]
    true_labels = sorted({p[0] for p in pairs})
    pred_labels = sorted({p[1] for p in pairs})

    matrix = np.zeros((len(true_labels), len(pred_labels)), dtype=float)
    for true_lbl, pred_lbl, count in pairs:
        i = true_labels.index(true_lbl)
        j = pred_labels.index(pred_lbl)
        matrix[i, j] += count

    fig, ax = plt.subplots(
        figsize=(max(6, len(pred_labels) * 1.4), max(4, len(true_labels) * 0.7))
    )
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd")
    fig.colorbar(im, ax=ax, label="Hata Sayısı")

    ax.set_xticks(range(len(pred_labels)))
    ax.set_xticklabels(pred_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(true_labels)))
    ax.set_yticklabels(true_labels, fontsize=9)
    ax.set_xlabel("Tahmin Edilen Etiket", fontsize=11)
    ax.set_ylabel("Gerçek Etiket", fontsize=11)
    ax.set_title("NER Etiket Karışım Haritası (Top Hata Çiftleri)", fontsize=13, fontweight="bold")

    max_val = float(matrix.max()) if matrix.size else 0.0
    for i in range(len(true_labels)):
        for j in range(len(pred_labels)):
            val = int(matrix[i, j])
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black" if max_val == 0 or matrix[i, j] < max_val * 0.7 else "white",
                )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)
    print(f"[plot_metrics] Confusion heatmap kaydedildi: {output_path}")


def generate_plots(
    error_analysis_path: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    """`error_analysis.json` dosyasından tüm grafikleri üretir."""
    report = _load_error_analysis(error_analysis_path)
    if report is None:
        print(f"[plot_metrics] Dosya bulunamadı: {error_analysis_path}")
        print("[plot_metrics] Önce train_ner.py ile modeli eğitin.")
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    produced: Dict[str, Any] = {}

    per_entity = _extract_per_entity_scores(report)
    if per_entity:
        f1_path = output_dir / "entity_f1_bar.png"
        plot_entity_f1_bar(per_entity, f1_path)
        produced["entity_f1_bar"] = str(f1_path)
    else:
        print("[plot_metrics] Entity metrik verisi bulunamadı; F1 bar chart atlandı.")

    pairs = _extract_confusion_pairs(report)
    if pairs:
        heatmap_path = output_dir / "confusion_heatmap.png"
        plot_confusion_heatmap(pairs, heatmap_path)
        produced["confusion_heatmap"] = str(heatmap_path)
    else:
        print("[plot_metrics] top_confusion_pairs bulunamadı; heatmap atlandı.")

    return produced


def main() -> None:
    parser = argparse.ArgumentParser(description="NER metrik grafikleri üretici")
    parser.add_argument(
        "--error-analysis",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR / "error_analysis.json",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    args = parser.parse_args()

    produced = generate_plots(args.error_analysis, args.output_dir)
    if produced:
        print("[plot_metrics] Üretilen dosyalar:")
        for k, v in produced.items():
            print(f"  {k}: {v}")
    else:
        print("[plot_metrics] Hiçbir grafik üretilemedi.")


if __name__ == "__main__":
    main()
