"""Bulut (Docker / Hugging Face Spaces) başlangıçta model ağırlıklarını indirme betiği.

Ortam değişkenleri:
- `QA_MODEL_REPO`: Eğitilmiş QA modelinin Hugging Face Hub depo adı
  (örn. `kullanici/hukuk-qa-bert` veya `savasy/bert-base-turkish-squad`).
- `NER_MODEL_REPO`: Eğitilmiş NER modelinin Hugging Face Hub depo adı
  (örn. `kullanici/hukuk-ner-bert`).
- `HF_TOKEN`: Model deposu private ise erişim token'ı (opsiyonel).

Model zaten `checkpoints/<hedef>/config.json` konumunda varsa indirme atlanır.
İndirme başarısız olursa konteyner çökmez; uygulama kural tabanlı yedek katmanla açılır.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | download_models | %(message)s",
)
logger = logging.getLogger("download_models")

ROOT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"


def _download_if_needed(repo_id: str, target_dir: Path, token: str | None) -> None:
    if not repo_id:
        return
    if (target_dir / "config.json").exists():
        logger.info("Model zaten mevcut, atlanıyor: %s", target_dir)
        return

    try:
        from huggingface_hub import snapshot_download

        target_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Hugging Face Hub'dan indiriliyor: %s -> %s", repo_id, target_dir)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_dir),
            token=token or None,
        )
        logger.info("Model başarıyla indirildi: %s", target_dir)
    except Exception as exc:
        logger.warning(
            "Model indirilemedi (%s): %s — Uygulama yedek katmanla başlatılacak.",
            repo_id,
            exc,
        )


def main() -> None:
    token = os.environ.get("HF_TOKEN") or None
    qa_repo = (os.environ.get("QA_MODEL_REPO") or "").strip()
    ner_repo = (os.environ.get("NER_MODEL_REPO") or "").strip()

    if not qa_repo and not ner_repo:
        logger.info(
            "QA_MODEL_REPO / NER_MODEL_REPO tanımlı değil; yerel checkpoints/ kontrol edilerek devam ediliyor."
        )
        return

    _download_if_needed(qa_repo, CHECKPOINTS_DIR / "qa_legal", token)
    _download_if_needed(ner_repo, CHECKPOINTS_DIR / "ner_turkish_legal", token)


if __name__ == "__main__":
    main()
