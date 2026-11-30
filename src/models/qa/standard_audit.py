"""Standart Hukuk Denetim Soruları entegrasyonu (Faz 4 - Kişi B görevi).

Sözleşme yüklendiğinde kullanıcı tek tek sormadan sözleşme türüne (kira / nda)
özgü standart denetim sorularını `data/annotated/qa_questions.yaml` dosyasından
okur, QA servisi üzerinden yanıtlar ve özet kart (`AuditSummary`) üretir.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import yaml

from src.models.qa.models import AuditItem, AuditQuestion, AuditSummary
from src.models.qa.qa_inference import ContractInput, LegalQAService
from src.parser.models import ParsedContract
from src.parser.pipeline import parse_document
from src.parser.text_cleaner import turkish_lower

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_QUESTIONS_PATH = ROOT_DIR / "data" / "annotated" / "qa_questions.yaml"

_KIRA_SIGNALS = (
    "kira sözleşmesi",
    "kiraya veren",
    "kiracı",
    "kiralanan taşınmaz",
    "kira bedeli",
    "depozito",
    "güvence bedeli",
    "tüfe",
)
_NDA_SIGNALS = (
    "gizlilik sözleşmesi",
    "nda",
    "gizli bilgi",
    "bilgi veren",
    "bilgi alan",
    "ifşa",
    "ticari sır",
    "iade veya imha",
)


def load_standard_questions(
    yaml_path: str | Path = DEFAULT_QUESTIONS_PATH,
) -> Dict[str, List[AuditQuestion]]:
    """`qa_questions.yaml` dosyasındaki standart soruları sözleşme türüne göre yükler."""
    path = Path(yaml_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    bank: Dict[str, List[AuditQuestion]] = {}

    for contract_type, entries in raw.items():
        if contract_type == "version" or not isinstance(entries, list):
            continue
        bank[contract_type] = [
            AuditQuestion(
                id=str(item["id"]),
                question=str(item["question"]).strip(),
                target_entity=str(item.get("target_entity", "")),
            )
            for item in entries
        ]
    return bank


def _signal_matches(signal: str, text_low: str) -> bool:
    """Kısa/kısaltma sinyallerde (`nda`) Türkçe eklerle (`arasında`) yanlış eşleşmeyi önler."""
    if " " not in signal and len(signal) <= 4:
        return re.search(rf"\b{re.escape(signal)}\b", text_low) is not None
    return signal in text_low


def detect_contract_type(contract: ContractInput) -> str:
    """Sözleşme içeriğinden sözleşme türünü (`kira`, `nda` veya `unknown`) tespit eder."""
    if isinstance(contract, ParsedContract):
        text = f"{contract.title}\n{contract.document.cleaned_text}"
    elif isinstance(contract, str):
        text = contract
    else:
        text = "\n".join(f"{c.baslik} {c.metin}" for c in contract)

    low = turkish_lower(text)
    kira_hits = sum(1 for kw in _KIRA_SIGNALS if _signal_matches(kw, low))
    nda_hits = sum(1 for kw in _NDA_SIGNALS if _signal_matches(kw, low))

    if kira_hits == 0 and nda_hits == 0:
        return "unknown"
    if nda_hits > kira_hits:
        return "nda"
    return "kira"


def run_standard_audit(
    contract: ContractInput,
    qa_service: LegalQAService | None = None,
    *,
    contract_type: str | None = None,
    questions_path: str | Path = DEFAULT_QUESTIONS_PATH,
    top_k_clauses: int = 3,
    min_score: float = 0.05,
) -> AuditSummary:
    """Sözleşme üzerinde standart hukuk denetim sorularını otomatik çalıştırır."""
    service = qa_service or LegalQAService()
    bank = load_standard_questions(questions_path)
    resolved_type = (contract_type or detect_contract_type(contract)).lower()

    if resolved_type not in bank:
        supported = ", ".join(sorted(bank.keys()))
        raise ValueError(
            f"Bilinmeyen sözleşme türü: '{resolved_type}'. Desteklenenler: {supported}"
        )

    questions = bank[resolved_type]
    items: List[AuditItem] = []

    for q in questions:
        ans = service.answer_question(
            q.question,
            contract,
            top_k_clauses=top_k_clauses,
            min_score=min_score,
        )
        items.append(
            AuditItem(
                question_id=q.id,
                question=q.question,
                target_entity=q.target_entity,
                answer=ans.answer,
                score=ans.score,
                madde_no=ans.madde_no,
                madde_baslik=ans.madde_baslik,
                char_start=ans.char_start,
                char_end=ans.char_end,
                doc_char_start=ans.doc_char_start,
                doc_char_end=ans.doc_char_end,
                context_snippet=ans.context_snippet,
                is_found=ans.is_found,
            )
        )

    answered_count = sum(1 for item in items if item.is_found)
    return AuditSummary(
        contract_type=resolved_type,
        total_questions=len(items),
        answered_count=answered_count,
        unanswered_count=len(items) - answered_count,
        items=items,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Türkçe sözleşme QA sorgulama ve Standart Hukuk Denetim aracı"
    )
    parser.add_argument("--input", type=Path, required=True, help="Sözleşme dosyası (.pdf/.docx/.txt)")
    parser.add_argument("--question", type=str, default=None, help="Sözleşmeye sorulacak serbest soru")
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Sözleşme türüne göre tüm standart denetim sorularını otomatik çalıştır",
    )
    parser.add_argument(
        "--contract-type",
        choices=["kira", "nda"],
        default=None,
        help="Sözleşme türü (belirtilmezse otomatik tespit edilir)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Eğitilmiş QA model yolu/HF adı (belirtilmezse çevrimdışı yedek okuyucu kullanılır)",
    )
    parser.add_argument("--output", type=Path, default=None, help="JSON çıktı dosya yolu")
    args = parser.parse_args()

    parsed = parse_document(args.input)
    service = (
        LegalQAService.from_pretrained(args.model_path)
        if args.model_path
        else LegalQAService()
    )

    if args.question:
        payload = service.answer_question(args.question, parsed).to_dict()
    else:
        payload = run_standard_audit(
            parsed,
            service,
            contract_type=args.contract_type,
        ).to_dict()

    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(f"QA çıktısı kaydedildi -> {args.output}")
    else:
        print(serialized)


if __name__ == "__main__":
    main()
