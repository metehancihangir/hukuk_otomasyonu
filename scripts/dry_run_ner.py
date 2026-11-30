"""CPU dry-run: NER eğitim pipeline'ını 10 adımda doğrular.

Tam eğitim (Colab T4) yerine sadece 10 step çalıştırarak
  - tokenizer / model yükleme
  - veri ön işleme
  - Trainer kurulumu
  - forward/backward pass
  - checkpoint kaydetme
adımlarının hatasız çalıştığını teyit eder (~30-60 saniye).

Kullanım:
    python scripts/dry_run_ner.py
    python scripts/dry_run_ner.py --steps 3 --output-dir checkpoints/ner_dry_run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Proje kökünü sys.path'e ekle (script doğrudan çalıştırıldığında)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.ner.train_ner import train_ner_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="NER dry-run (CPU doğrulama)")
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Kaç adım çalıştırılacak (varsayılan: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "ner_dry_run",
    )
    args = parser.parse_args()

    print(f"[dry_run] {args.steps} adımlık CPU dry-run başlatılıyor…")
    print(f"[dry_run] Çıktı dizini: {args.output_dir}")

    summary = train_ner_model(
        max_steps=args.steps,
        epochs=1,
        output_dir=args.output_dir,
    )

    print("\n[dry_run] ✅ Dry-run tamamlandı!")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # Checkpoint kaydedildi mi?
    config_file = args.output_dir / "config.json"
    if config_file.exists():
        print(f"\n[dry_run] ✅ Model checkpoint kaydedildi: {args.output_dir}")
    else:
        print(f"\n[dry_run] ⚠️  config.json bulunamadı: {args.output_dir}")
        sys.exit(1)


if __name__ == "__main__":
    main()
