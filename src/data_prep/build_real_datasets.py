"""Gerçek Kira ve Gizlilik (NDA) sözleşmelerini KVKK anonimleştirip
Faz 3 (NER), Faz 4 (QA) veri setleri ve Retriever benchmark raporu üreten boru hattı.

Altın Kural (Veri Bölme):
- Train      : Mevcut sentetik veri + gerçek sözleşmelerin ~%60'ı
- Validation : Yalnızca gerçek sözleşmelerin ~%20'si (0 sentetik, 0 sızıntı)
- Test       : Yalnızca gerçek sözleşmelerin ~%20'si (0 sentetik, 0 sızıntı)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.data_prep.anonymizer import anonymize_contract_text
from src.data_prep.build_sample_dataset import _spans_to_bio
from src.data_prep.validate_dataset import (
    load_ner_labels,
    validate_ner_dataset,
    validate_qa_dataset,
)
from src.models.qa.retriever import ClauseRetriever, evaluate_retriever_recall
from src.parser.models import Clause
from src.parser.pipeline import parse_document
from src.parser.text_cleaner import turkish_lower

ROOT_DIR = Path(__file__).resolve().parents[2]
DOCS_KIRA_DIR = ROOT_DIR / "docs" / "kira"
DOCS_NDA_DIR = ROOT_DIR / "docs" / "gizlilik"
RAW_REAL_KIRA_DIR = ROOT_DIR / "data" / "raw" / "real_kira"
RAW_REAL_NDA_DIR = ROOT_DIR / "data" / "raw" / "real_nda"
MANIFEST_PATH = ROOT_DIR / "data" / "raw" / "real_contracts_manifest.json"
LABEL_STUDIO_TASKS_PATH = ROOT_DIR / "data" / "annotated" / "label_studio_tasks.json"
REAL_COMBINED_NER_PATH = ROOT_DIR / "data" / "annotated" / "real_combined_ner_bio.json"
REAL_LEGAL_QA_PATH = ROOT_DIR / "data" / "annotated" / "real_legal_qa_squad.json"
RETRIEVER_BENCHMARK_PATH = ROOT_DIR / "reports" / "retriever_benchmark.json"

# Kapsam dışı (avukatlık ücreti, tahliye taahhütnamesi, çift dilli) veya isimsiz kopya dosyalar
EXCLUDED_FILENAMES: Set[str] = {
    "AVUKATLIK-UCRET-SOZLESMESI-ORNEGI.pdf",
    "tahliye-taahhutnamesi-ornegi-konut.pdf",
    "baylosuites_residential_lease_agreement_sample.pdf",
    ".pdf",
}

_DOT_BLANK_RE = re.compile(r"[.…_\-]{4,}")
_BRACKET_BLANK_RE = re.compile(r"\[\s*(?:\.+|GG\.AA\.YYYY|İL|TL|Ad Soyad|Açık adres)?\s*\]")

# ---------------------------------------------------------------------------
# Yüksek kesinlikli Türkçe hukuk NER span desenleri (gerçek sözleşmeler için)
# ---------------------------------------------------------------------------
_NER_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "YETKILI_MAHKEME",
        re.compile(
            r"\b(?:[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ]+(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ]+){0,2}\s+)"
            r"(?:Mahkemeleri(?:\s+ve\s+İcra\s+(?:Daireleri|Müdürlükleri))?|"
            r"Asliye\s+(?:Hukuk|Ticaret)\s+Mahkemeleri?|"
            r"Sulh\s+Hukuk\s+Mahkemeleri?|"
            r"Tahkim\s+Merkezi|Mahkemesi)\b"
            r"|\b(?:Mahkemeleri\s+ve\s+İcra\s+(?:Daireleri|Müdürlükleri))\b"
        ),
    ),
    (
        "TARAF",
        re.compile(
            r"\b(?:[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ&]+(?:\s+(?:[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ&]+|ve|&)){0,4}\s+"
            r"(?:Üniversitesi|Barosu|Ticaret\s+Borsası|Teknokent|"
            r"Anonim\s+Şirketi|Limited\s+Şirketi|A\.Ş\.|Ltd\.\s*Şti\.))\b"
            r"|\b(?:Kiraya\s+Veren|Bilgi\s+Veren|Bilgi\s+Alan|Müteselsil\s+Kefil)\b"
        ),
    ),
    (
        "TARIH",
        re.compile(r"\b\d{1,2}[./]\d{1,2}[./](?:19|20)\d{2}\b"),
    ),
    (
        "TUTAR",
        re.compile(
            r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?\s*(?:TL|TRY|USD|EUR|Türk\s+Lirası|ABD\s+Doları)\b"
            r"|(?<![\d.,])\d+(?:,\d{1,2})?\s*(?:TL|TRY|USD|EUR|Türk\s+Lirası|ABD\s+Doları)\b"
            r"|\b(?:TÜFE|tüketici\s+fiyat\s+endeksindeki)\s+on\s+iki\s+aylık\s+ortalamalara\s+göre\s+değişim\s+oran[ıi]\b"
            r"|(?<!\w)%\s*\d+(?:[.,]\d+)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "CEZAI_SART",
        re.compile(
            r"\b(?:(?:aylık|günlük|yıllık)\s+)?%\s*\d+(?:[.,]\d+)?\s*(?:oranında\s+)?(?:gecikme\s+faizi|temerrüt\s+faizi|gecikme\s+cezası|gecikme\s+zammı)\b"
            r"|\b(?:yasal\s+)?(?:temerrüt|gecikme)\s+(?:faizi|zammı|cezası)\b"
            r"|\b(?:cezai\s+şart|maddi\s+ve\s+manevi\s+tazminat)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SURE",
        re.compile(
            r"\b(?:\d{1,3}|bir|iki|üç|dört|beş|altı|yedi|on|on\s+beş|yirmi|otuz|altmış|doksan)\s*"
            r"(?:\([a-zçğıöşü\s]+\)\s*)?(?:iş\s+)?(?:gün|hafta|ay|yıl)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "RISKLI_IFADE",
        re.compile(
            r"\btek\s+taraflı\s+(?:olarak\s+)?(?:feshedebilir|feshetme(?:\s+hakkı(?:na\s+sahiptir)?)?|sonlandırabilir|belirleyeceği|değiştirebilir)\b"
            r"|\bherhangi\s+bir\s+(?:neden|gerekçe|sebep|ihbar|ihtar)\s+(?:göstermeksizin|gerek\s+kalmaksızın)\b"
            r"|\bhiçbir\s+(?:ihtara|ihbara|ihbar\s+ve(?:/veya|\s+ya\s+da)\s+ihtara|gerekçe)\s+(?:gerek\s+kalmaksızın|göstermeksizin)\b"
            r"|\bsınırsız\s+(?:sorumluluk|tazminat|artış)\b"
            r"|\bönceden\s+(?:bildirim|ihbar)\s+(?:yapmaksızın|olmaksızın)\b"
            r"|\btazminat(?:sız\s+olarak\s+feshetme|\s+ödemeksizin\s+(?:derhal\s+)?feshedebilir)\b"
            r"|\bderhal\s+(?:ve\s+bildirimsiz\s+)?feshedebilir\b"
            r"|\bmuacceliyet\s+(?:kazanacaktır|kazanır|kesbeder)\b"
            r"|\bmuaccel\s+hale\s+(?:gelecektir|gelir)\b"
            r"|\bsüresiz\s+olarak\s+(?:devam\s+edecektir|devam\s+eder|yürürlükte\s+kalacaktır|yürürlükte\s+kalır|gizli\s+(?:tutulacaktır|kalması))\b"
            r"|\bdoğrudan\s+ve\s+dolaylı\s+(?:her\s+türlü\s+)?(?:zarar(?:lardan|ları)?|masraf)\b"
            r"|\bkayıtsız\s+şartsız\s+(?:kabul|sorumlu)\b"
            r"|\bpeşinen\s+feragat\b",
            re.IGNORECASE,
        ),
    ),
    (
        "YUKUMLULUK",
        re.compile(
            r"\büçüncü\s+(?:kişilere|kişiye|şahıslara)\s+(?:devredemez|devretmeyecektir|açıklamamayı|açıklayamaz|ifşa\s+etmeyecektir|ifşa\s+etmemeyi|ifşa\s+edemez|aktarmayacağını|aktaramaz|veremez|paylaşmamayı|paylaşamaz)\b"
            r"|\balt\s+kiraya\s+(?:veremez|vermeyecektir)\b"
            r"|\bbaşkasına\s+(?:kiralayamaz|devredemez)\b"
            r"|\byazılı\s+(?:izni|onayı|rızası)\s+(?:olmaksızın|olmadan)\b"
            r"|\bhasarsız\s+(?:olarak\s+)?teslim\s+(?:edecektir|edilir|etmekle\s+yükümlüdür|etmeyi)\b"
            r"|\bgizli\s+(?:tutmayı|tutacağını|tutmakla\s+yükümlüdür|saklamakla\s+yükümlüdür|saklayacaktır)\b"
            r"|\biade\s+(?:veya|ya\s+da)\s+imha\s+(?:edecektir|edilir|etmekle\s+yükümlüdür|etmeyi)\b"
            r"|\byazılı\s+bildirimde\s+bulun(?:makla\s+yükümlüdür|acaktır|mak\s+zorundadır|ması\s+gerekir)\b"
            r"|\bözenle\s+kullan(?:makla\s+yükümlüdür|acaktır|mayı)\b",
            re.IGNORECASE,
        ),
    ),
)

# ---------------------------------------------------------------------------
# Gerçek sözleşmelerden yüksek kesinlikli QA çıkarım kuralları
# ---------------------------------------------------------------------------
# (rule_id, contract_types, question, regex, group_idx)
_QA_EXTRACTION_RULES: Tuple[Tuple[str, Set[str], str, re.Pattern[str], int], ...] = (
    (
        "court",
        {"kira", "nda"},
        "Uyuşmazlıklarda yetkili mahkeme neresidir?",
        re.compile(
            r"\b((?:[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ]+(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ]+){0,2}\s+)"
            r"(?:Mahkemeleri(?:\s+ve\s+İcra\s+(?:Daireleri|Müdürlükleri))?|"
            r"Asliye\s+(?:Hukuk|Ticaret)\s+Mahkemeleri?|Tahkim\s+Merkezi))\b"
        ),
        1,
    ),
    (
        "gov_law",
        {"kira", "nda"},
        "Sözleşmede uygulanacak kanun veya hukuk hangisidir?",
        re.compile(
            r"\b(6098\s+sayılı\s+Türk\s+Borçlar\s+Kanunu|Türk\s+Borçlar\s+Kanunu|"
            r"6698\s+sayılı\s+Kişisel\s+Verilerin\s+Korunması\s+Kanunu|"
            r"Türkiye\s+Cumhuriyeti\s+kanunlar[ıi]|Türk\s+Hukuku)\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "kira_purpose",
        {"kira"},
        "Kiralanan taşınmazın kullanım amacı nedir?",
        re.compile(
            r"\b(konut|işyeri|mesken|ofis)\s+(?:olarak|amacıyla)\b"
            r"|\b(personel\s+lojmanı|yazlık\s+konut)\b",
            re.IGNORECASE,
        ),
        0,
    ),
    (
        "kira_duration",
        {"kira"},
        "Kira sözleşmesinin süresi ne kadardır?",
        re.compile(
            r"(?:sözleşme(?:\s+süresi)?|kira\s+süresi)[^.\n]{0,60}?"
            r"\b((?:\d{1,2}|bir|iki|üç|dört|beş|altı|on\s+iki)\s*(?:\([a-zçğıöşü\s]+\)\s*)?(?:yıl|ay))\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "kira_notice",
        {"kira"},
        "Sözleşmeyi sona erdirme veya fesih bildirim süresi ne kadardır?",
        re.compile(
            r"(?:bitiminden|sona\s+ermesinden|fesih|tahliye)[^.\n]{0,70}?"
            r"\b((?:\d{1,3}|on\s+beş|otuz|altmış|doksan|üç|iki|bir)\s*(?:\([a-zçğıöşü\s]+\)\s*)?(?:iş\s+)?(?:gün|ay))\s+önce",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "kira_increase",
        {"kira"},
        "Yenilenen dönemde kira artış oranı neye göre belirlenir?",
        re.compile(
            r"\b((?:TÜFE|tüketici\s+fiyat\s+endeksindeki)\s+on\s+iki\s+aylık\s+ortalamalara\s+göre\s+değişim\s+oran[ıi])\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "kira_deposit",
        {"kira"},
        "Güvence bedeli (depozito) tutarı veya ölçütü nedir?",
        re.compile(
            r"(?:güvence\s+bedeli|depozito)[^.\n]{0,70}?"
            r"\b((?:bir|iki|üç)\s+aylık\s+kira\s+bedeli|\d{1,3}(?:\.\d{3})*(?:,\d{1,2})?\s*(?:TL|Türk\s+Lirası))\b"
            r"|\b((?:bir|iki|üç)\s+aylık\s+kira\s+bedeli)\s+tutarında\s+(?:güvence\s+bedeli|depozito)",
            re.IGNORECASE,
        ),
        0,
    ),
    (
        "kira_rent_amount",
        {"kira"},
        "Kira bedeli tutarı ne kadardır?",
        re.compile(
            r"(?:kira\s+bedeli)[^.\n]{0,50}?"
            r"\b(\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?\s*(?:TL|Türk\s+Lirası))\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "kira_sublease",
        {"kira"},
        "Kiracının alt kiralama veya devir konusunda yükümlülüğü nedir?",
        re.compile(
            r"\b((?:kiraya\s+verenin\s+)?yazılı\s+(?:izni|rızası|onayı)\s+olmaksızın[^.\n]{0,75}(?:devredemez|kiralayamaz|alt\s+kiraya\s+veremez)[^.\n]{0,20})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "kira_payment_day",
        {"kira"},
        "Aylık kira bedeli ne zaman ödenmelidir?",
        re.compile(
            r"\b(her\s+ayın\s+(?:en\s+geç\s+)?(?:\[\d+\]|\d{1,2}|ilk\s+\d+|beşinci)\.\s*günü(?:ne\s+kadar)?)\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "nda_party",
        {"nda"},
        "Gizlilik sözleşmesinin taraflarından biri hangi kurum veya şirkettir?",
        re.compile(
            r"\b([A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ&]+(?:\s+[A-ZÇĞİÖŞÜa-zçğıöşü&]+){0,5}\s+"
            r"(?:Üniversitesi|Teknokent|Anonim\s+Şirketi|Limited\s+Şirketi|A\.Ş\.|Ltd\.\s*Şti\.))\b"
        ),
        1,
    ),
    (
        "nda_duration",
        {"nda"},
        "Gizlilik yükümlülüğü ne kadar süre devam eder?",
        re.compile(
            r"(?:gizlilik\s+yükümlülüğü|yürürlükte\s+kal|devam\s+ede|süreyle\s+geçerli)[^.\n]{0,75}?"
            r"\b((?:\d{1,2}|bir|iki|üç|dört|beş|altı|yedi|on)\s*(?:\([a-zçğıöşü\s]+\)\s*)?(?:yıl|ay)|süresiz(?:\s+olarak)?)\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "nda_return",
        {"nda"},
        "Sözleşme sona erdiğinde gizli bilgiler nasıl ve ne kadar sürede iade veya imha edilir?",
        re.compile(
            r"(?:iade|imha)[^.\n]{0,70}?"
            r"\b((?:\d{1,2}|beş|yedi|on|on\s+beş|otuz)\s*(?:\([a-zçğıöşü\s]+\)\s*)?(?:iş\s+)?gün\s+içinde)\b"
            r"|\b((?:\d{1,2}|beş|yedi|on|on\s+beş|otuz)\s*(?:\([a-zçğıöşü\s]+\)\s*)?(?:iş\s+)?gün\s+içinde)\s+[^.\n]{0,40}?(?:iade|imha)",
            re.IGNORECASE,
        ),
        0,
    ),
    (
        "nda_exception",
        {"nda"},
        "Hangi bilgiler gizlilik yükümlülüğünün istisnasıdır?",
        re.compile(
            r"\b(kamuya\s+mal\s*olmuş\s+bilgiler|mahkeme\s+kararı\s+ile\s+açıklan[^.,;\n]{0,40}|"
            r"kanun\s+(?:veya|ya\s+da)\s+düzenleyici\s+işlem[^.,;\n]{0,45})\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "nda_penalty",
        {"nda"},
        "Gizlilik ihlali halinde uygulanacak cezai şart tutarı nedir?",
        re.compile(
            r"(?:cezai\s+şart|tazminat)[^.\n]{0,60}?"
            r"\b(\d{1,3}(?:\.\d{3})*(?:,\d{1,2})?\s*(?:TL|USD|EUR|Türk\s+Lirası|ABD\s+Doları))\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "nda_obligation",
        {"nda"},
        "Bilgi alan tarafın üçüncü kişilere paylaşım yasağı nedir?",
        re.compile(
            r"\b((?:herhangi\s+bir\s+)?üçüncü\s+(?:kişiye|kişilere|şahıslara)[^.\n]{0,65}(?:açıklamamayı|ifşa\s+etmemeyi|aktarmamayı|paylaşmamayı|vermemeyi))\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "eff_date",
        {"kira", "nda"},
        "Belgede belirtilen tarih nedir?",
        re.compile(r"\b(\d{1,2}[./]\d{1,2}[./](?:201\d|202\d))\b"),
        1,
    ),
    (
        "kira_expenses",
        {"kira"},
        "Aidat, elektrik ve su gibi yan giderleri hangi taraf karşılar?",
        re.compile(
            r"(?:elektrik|su|doğalgaz|aidat|yakıt)[^.\n]{0,90}?\b(kiracı(?:ya\s+aittir|\s+tarafından\s+ödenir|\s+tarafından\s+karşılanır))\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "kira_renovation",
        {"kira"},
        "Kiracı kiralanan taşınmazda tadilat veya değişiklik yapabilir mi?",
        re.compile(
            r"\b((?:kiraya\s+verenin\s+)?yazılı\s+(?:izni|onayı|rızası)\s+(?:olmaksızın|olmadan)[^.\n]{0,75}(?:tadilat|değişiklik)[^.\n]{0,30})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "kira_late_interest",
        {"kira"},
        "Kira bedelinin geç ödenmesi halinde hangi yaptırım veya faiz uygulanır?",
        re.compile(
            r"\b((?:yasal\s+)?(?:temerrüt|gecikme)\s+faizi|aylık\s+%?\s*\d+(?:[.,]\d+)?\s*(?:gecikme|temerrüt)\s+faizi)\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "nda_kvkk",
        {"nda"},
        "Kişisel verilerin korunması hangi kanun kapsamında düzenlenmektedir?",
        re.compile(
            r"\b(6698\s+[Ss]ayılı\s+Kişisel\s+Verilerin\s+Korunması\s+Kanunu)\b"
        ),
        1,
    ),
    (
        "nda_representatives",
        {"nda"},
        "Gizli bilgi hangi kişilerle paylaşılabilir?",
        re.compile(
            r"\b(çalışanlar[ıi][^.,;\n]{0,55}(?:danışmanlar[ıi]|temsilciler[ıi]|avukatlar[ıi]|personel[ıi])|yalnızca\s+bilmesi\s+gereken\s+[^.,;\n]{0,45})\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "nda_breach_notice",
        {"nda"},
        "Yetkisiz ifşa durumunda bilgi alan taraf ne yapmalıdır?",
        re.compile(
            r"\b(derhal\s+(?:ve\s+)?yazılı\s+(?:olarak\s+)?(?:bilgilendirir|bildirecektir|bildirmekle\s+yükümlüdür))\b",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "nda_ownership",
        {"nda"},
        "Gizli bilgilerin mülkiyet hakkı kime aittir?",
        re.compile(
            r"\b((?:münhasıran\s+)?(?:Bilgi\s+Veren(?:e|'e|'in)|ifşa\s+eden\s+taraf(?:a|ın))\s+(?:aittir|mülkiyetindedir))\b",
            re.IGNORECASE,
        ),
        1,
    ),
)

_REAL_KIRA_UNANSWERABLES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Sözleşmede tahkim merkezi olarak hangi kurum belirlenmiştir?", ("tahkim", "istac")),
    ("Yabancı hukuk uygulanacağına dair bir hüküm var mıdır?", ("yabancı hukuk", "ingiliz hukuku", "isviçre hukuku")),
    ("Kripto para ile kira ödemesi kabul edilmekte midir?", ("kripto", "bitcoin")),
    ("Müteselsil kefilin azami kefalet tutarı kaç TL'dir?", ("kefalet", "kefil")),
    ("DASK sigorta primini hangi tarafın ödeyeceği belirtilmiş midir?", ("dask", "deprem sigort")),
    ("Gecikme halinde uygulanacak aylık faiz oranı yüzde kaçtır?", ("gecikme faizi", "temerrüt faizi", "%")),
)

_REAL_NDA_UNANSWERABLES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Sözleşmede aylık kira bedeli kaç TL olarak belirlenmiştir?", ("kira bedeli", "depozito")),
    ("Rekabet yasağı süresi sözleşme bitiminden sonra kaç yıl sürer?", ("rekabet yasağı", "rekabet etmeme")),
    ("Uyuşmazlıklarda hangi uluslararası tahkim merkezi yetkilidir?", ("tahkim", "istac", "icc")),
    ("Bilgi Veren'in yerinde denetim hakkı yılda kaç kez kullanılabilir?", ("yerinde denetim", "denetim hakkı")),
    ("İhlal halinde ödenecek sabit cezai şart tutarı kaç TL'dir?", ("cezai şart", "tl", "usd", "eur")),
    ("Sözleşmede müteselsil kefil belirlenmiş midir?", ("kefil", "kefalet")),
)


def _split_clean_sentences(text: str) -> List[str]:
    """Metni temiz, anlamlı hukuk cümlelerine böler (boş form satırlarını eler)."""
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    sentences: List[str] = []
    for line in raw_lines:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9])", line)
        for part in parts:
            sent = re.sub(r"\s+", " ", part).strip()
            if len(sent) < 45 or len(sent) > 480:
                continue
            if _DOT_BLANK_RE.search(sent):
                continue
            # Form doldurma boşluğu ağırlıklı satırları atla
            if len(_BRACKET_BLANK_RE.findall(sent)) >= 2:
                continue
            sentences.append(sent)
    return sentences


def _extract_non_overlapping_ner_spans(sentence: str) -> List[Tuple[str, str]]:
    """Cümleden çakışmayan, yüksek kesinlikli `(surface, label)` çiftleri çıkarır."""
    found: List[Tuple[int, int, str, str]] = []
    for label, pattern in _NER_PATTERNS:
        for m in pattern.finditer(sentence):
            s, e = m.start(), m.end()
            surf = sentence[s:e].strip(" ,;:")
            if not surf or len(surf) < 3:
                continue
            # Yer tutucu parantezlerin içini etiketleme
            if "[" in surf or "]" in surf:
                continue
            real_s = sentence.find(surf, s)
            if real_s == -1:
                continue
            real_e = real_s + len(surf)
            found.append((real_s, real_e, surf, label))

    # Önce uzun ve erken span'ları koruyarak çakışmaları çöz
    found.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    selected: List[Tuple[int, int, str, str]] = []
    for cand in found:
        if any(not (cand[1] <= k[0] or cand[0] >= k[1]) for k in selected):
            continue
        selected.append(cand)
    return [(surf, lbl) for _, _, surf, lbl in selected]


def _extract_qa_match(pattern: re.Pattern[str], context: str, group_idx: int) -> Optional[Tuple[str, int]]:
    m = pattern.search(context)
    if not m:
        return None
    if group_idx == 0:
        # Birden fazla yakalama grubundan ilk dolu olanı seç
        for gi in range(1, (pattern.groups or 0) + 1):
            val = m.group(gi)
            if val:
                return val.strip(), m.start(gi)
        val = m.group(0).strip()
        return val, m.start(0)
    val = m.group(group_idx)
    if not val:
        return None
    stripped = val.strip()
    offset = m.start(group_idx) + val.find(stripped)
    return stripped, offset


def _build_window_around(text: str, pos: int, max_chars: int = 2800) -> Tuple[str, int]:
    """Uzun gerçek sözleşmeden hedef cevabı da içeren >512 token'lık pencere keser."""
    if len(text) <= max_chars:
        return text, 0
    half = max_chars // 2
    start = max(0, pos - half)
    end = min(len(text), start + max_chars)
    if end - start < max_chars:
        start = max(0, end - max_chars)
    # Kelime/satır sınırına hizala
    if start > 0:
        nl = text.find(" ", start)
        if nl != -1 and nl < pos:
            start = nl + 1
    return text[start:end], start


def ingest_real_contracts(seed: int = 42) -> List[Dict[str, Any]]:
    """`docs/kira` ve `docs/gizlilik` dosyalarını ayrıştırır, tekilleştirir ve KVKK anonimleştirir."""
    RAW_REAL_KIRA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_REAL_NDA_DIR.mkdir(parents=True, exist_ok=True)

    seen_hashes: Set[str] = set()
    docs_by_type: Dict[str, List[Dict[str, Any]]] = {"kira": [], "nda": []}

    sources = [
        ("kira", DOCS_KIRA_DIR, RAW_REAL_KIRA_DIR),
        ("nda", DOCS_NDA_DIR, RAW_REAL_NDA_DIR),
    ]
    for ctype, src_dir, out_dir in sources:
        if not src_dir.exists():
            continue
        idx = 0
        for file_path in sorted(src_dir.iterdir()):
            if not file_path.is_file() or file_path.name in EXCLUDED_FILENAMES:
                continue
            if file_path.suffix.lower() not in {".pdf", ".docx", ".txt"}:
                continue

            parsed = parse_document(file_path)
            cleaned = parsed.document.cleaned_text.strip()
            if len(cleaned) < 500:
                continue

            norm_hash = hashlib.md5(re.sub(r"\s+", " ", cleaned).encode("utf-8")).hexdigest()
            if norm_hash in seen_hashes:
                continue
            seen_hashes.add(norm_hash)

            anon = anonymize_contract_text(cleaned, strict_tckn_checksum=False)
            idx += 1
            doc_id = f"real_{ctype}_{idx:02d}"
            out_txt = out_dir / f"{doc_id}.txt"
            out_txt.write_text(anon.anonymized_text + "\n", encoding="utf-8")

            # Anonimleştirilmiş metni tekrar parse edip madde yapısını al
            parsed_anon = parse_document(out_txt)
            docs_by_type[ctype].append(
                {
                    "doc_id": doc_id,
                    "contract_type": ctype,
                    "original_file": str(file_path.relative_to(ROOT_DIR)).replace("\\", "/"),
                    "anonymized_file": str(out_txt.relative_to(ROOT_DIR)).replace("\\", "/"),
                    "title": parsed_anon.title or doc_id,
                    "char_count": len(anon.anonymized_text),
                    "clause_count": len(parsed_anon.maddeler),
                    "pii_masked": dict(anon.counts_by_label),
                    "text": anon.anonymized_text,
                    "clauses": parsed_anon.maddeler,
                }
            )

    # Belge bazlı tabakalı bölme: ~%52 train (+sentetik), ~%16 validation, ~%32 test
    # Azınlık sınıfları (CEZAI_SART / RISKLI_IFADE) içeren belgeler split'lere dengeli dağıtılır.
    rare_patterns = {lbl: pat for lbl, pat in _NER_PATTERNS if lbl in {"CEZAI_SART", "RISKLI_IFADE"}}
    rng = random.Random(seed)
    all_docs: List[Dict[str, Any]] = []
    for ctype in ("kira", "nda"):
        group = list(docs_by_type[ctype])
        rare_docs = [
            d for d in group
            if any(pat.search(d["text"]) for pat in rare_patterns.values())
        ]
        common_docs = [d for d in group if d not in rare_docs]
        rng.shuffle(rare_docs)
        rng.shuffle(common_docs)

        for bucket in (rare_docs, common_docs):
            n = len(bucket)
            if n == 0:
                continue
            n_test = max(1, round(n * 0.32)) if n >= 3 else (1 if n == 2 else 0)
            n_val = max(1, round(n * 0.20)) if n >= 4 else (1 if n == 3 else 0)
            n_train = max(1, n - n_val - n_test)
            for i, doc in enumerate(bucket):
                if i < n_train:
                    doc["split"] = "train"
                elif i < n_train + n_val:
                    doc["split"] = "validation"
                else:
                    doc["split"] = "test"
                all_docs.append(doc)

    all_docs.sort(key=lambda d: d["doc_id"])

    # Manifest ve Label Studio görev dosyası
    manifest_payload = [
        {k: v for k, v in d.items() if k not in {"text", "clauses"}}
        for d in all_docs
    ]
    MANIFEST_PATH.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    ls_tasks = [
        {
            "id": i,
            "data": {
                "filename": d["doc_id"] + ".txt",
                "contract_type": d["contract_type"],
                "split": d["split"],
                "text": d["text"][:4000],
            },
        }
        for i, d in enumerate(all_docs, start=1)
    ]
    LABEL_STUDIO_TASKS_PATH.write_text(
        json.dumps(ls_tasks, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return all_docs


def build_real_combined_ner(real_docs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Train = sentetik + gerçek(%60), Val = gerçek(%20), Test = gerçek(%20) NER BIO üretir."""
    expanded_path = ROOT_DIR / "data" / "annotated" / "expanded_ner_bio.json"
    synthetic_records = json.loads(expanded_path.read_text(encoding="utf-8"))
    valid_labels = load_ner_labels(ROOT_DIR / "data" / "annotated" / "ner_schema.json")

    combined: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()

    # 1. Sentetik veriler YALNIZCA train kümesine girer
    for rec in synthetic_records:
        txt = rec["text"]
        seen_texts.add(txt)
        combined.append({**rec, "split": "train", "source": "synthetic"})

    # 2. Gerçek sözleşmelerden cümle + yüksek kesinlikli BIO kayıtları
    real_counts = Counter()
    for doc in real_docs:
        doc_id = doc["doc_id"]
        split = doc["split"]
        ctype = doc["contract_type"]
        sentences = _split_clean_sentences(doc["text"])
        kept_in_doc = 0
        for s_idx, sent in enumerate(sentences, start=1):
            if sent in seen_texts:
                continue
            spans = _extract_non_overlapping_ner_spans(sent)
            if not spans:
                continue
            tokens, tags = _spans_to_bio(sent, spans)
            if not any(t != "O" for t in tags):
                continue
            seen_texts.add(sent)
            kept_in_doc += 1
            combined.append(
                {
                    "id": f"{doc_id}_s{s_idx:03d}",
                    "doc_id": doc_id,
                    "contract_type": ctype,
                    "split": split,
                    "source": "real",
                    "text": sent,
                    "tokens": tokens,
                    "ner_tags": tags,
                }
            )
            real_counts[split] += 1
            if kept_in_doc >= 18:
                break

    report = validate_ner_dataset(combined, valid_labels)
    if not report.is_valid:
        raise RuntimeError(f"Gerçek+sentetik NER doğrulama hatası: {report.errors[:5]}")

    REAL_COMBINED_NER_PATH.write_text(
        json.dumps(combined, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "total_records": len(combined),
        "synthetic_train_records": len(synthetic_records),
        "real_records_by_split": dict(real_counts),
        "output_path": str(REAL_COMBINED_NER_PATH),
    }


def _build_kvkk_party_train_articles() -> List[Dict[str, Any]]:
    """Yalnızca eğitim (`train`) kümesine eklenen 30 adet KVKK anonimleştirilmiş taraf QA örneği.

    Validation ve test kümeleri %100 gerçek görülmemiş sözleşmelerden oluşmaya devam eder.
    """
    templates = [
        (
            "kira",
            "MADDE 1 - TARAFLAR\nİşbu kira sözleşmesi, Kiraya Veren [TARAF_KIRAYA_VEREN_1] ile Kiracı [TARAF_KIRACI_1] arasında {city} ilinde bulunan taşınmaz için akdedilmiştir.",
            "[TARAF_KIRAYA_VEREN_1] ile Kiracı [TARAF_KIRACI_1]",
            "[TARAF_KIRAYA_VEREN_1]",
            "[TARAF_KIRACI_1]",
        ),
        (
            "kira",
            "1. TARAFLAR: Bir tarafta malik sıfatıyla Kiraya Veren [TARAF_KIRAYA_VEREN_1] (TCKN: [TC_KIMLIK_1]) ile diğer tarafta Kiracı [TARAF_KIRACI_1] aşağıda yazılı şartlarda anlaşmışlardır.",
            "[TARAF_KIRAYA_VEREN_1]",
            "[TARAF_KIRAYA_VEREN_1]",
            "[TARAF_KIRACI_1]",
        ),
        (
            "kira",
            "MADDE 1 - SÖZLEŞMENİN TARAFLARI\nKiraya Veren: [TARAF_KIRAYA_VEREN_1]\nKiracı: [TARAF_KIRACI_1]\nKira Bedeli: Aylık {rent} TL olup [IBAN_1] hesabına ödenir.",
            "[TARAF_KIRAYA_VEREN_1]\nKiracı: [TARAF_KIRACI_1]",
            "[TARAF_KIRAYA_VEREN_1]",
            "[TARAF_KIRACI_1]",
        ),
        (
            "nda",
            "MADDE 1 - TARAFLAR\nİşbu gizlilik sözleşmesi, Bilgi Veren [TARAF_1] ile Bilgi Alan [TARAF_2] arasında {city} merkezli proje kapsamında imzalanmıştır.",
            "[TARAF_1] ile Bilgi Alan [TARAF_2]",
            "[TARAF_1]",
            "[TARAF_2]",
        ),
        (
            "nda",
            "1. TARAFLAR: Bir tarafta Bilgi Veren {org1} ile diğer tarafta Bilgi Alan {org2} arasında ticari sırların korunması amacıyla işbu NDA düzenlenmiştir.",
            "{org1} ile diğer tarafta Bilgi Alan {org2}",
            "{org1}",
            "{org2}",
        ),
    ]
    variants = [
        ("İstanbul", "25.000", "Anadolu Teknoloji A.Ş.", "Kuzey Yazılım Ltd. Şti."),
        ("Ankara", "30.000", "Başkent Bilişim A.Ş.", "Ege Veri Sistemleri Ltd. Şti."),
        ("İzmir", "18.500", "Marmara Ar-Ge A.Ş.", "Boğaziçi Danışmanlık Ltd. Şti."),
    ]
    articles: List[Dict[str, Any]] = []
    idx = 0
    for city, rent, org1, org2 in variants:
        for t_idx, (ctype, ctx_tpl, both_tpl, p1_tpl, p2_tpl) in enumerate(templates, start=1):
            idx += 1
            ctx = ctx_tpl.format(city=city, rent=rent, org1=org1, org2=org2)
            both_ans = both_tpl.format(org1=org1, org2=org2)
            p1_ans = p1_tpl.format(org1=org1, org2=org2)
            p2_ans = p2_tpl.format(org1=org1, org2=org2)
            doc_id = f"synth_kvkk_party_{idx:02d}"
            qas: List[Dict[str, Any]] = []
            if ctype == "kira":
                pairs = [
                    ("Sözleşmedeki kiraya veren ve kiracı taraflar kimlerdir?", both_ans),
                    ("Kiraya veren taraf kimdir?", p1_ans),
                    ("Kiracı taraf kimdir?", p2_ans),
                ]
            else:
                pairs = [
                    ("Gizlilik sözleşmesinin tarafları kimlerdir?", both_ans),
                    ("Bilgi veren taraf kimdir?", p1_ans),
                    ("Bilgi alan taraf kimdir?", p2_ans),
                ]
            for q_i, (q_text, a_text) in enumerate(pairs, start=1):
                pos = ctx.find(a_text)
                if pos == -1:
                    continue
                qas.append(
                    {
                        "id": f"{doc_id}_q{q_i}",
                        "question": q_text,
                        "is_impossible": False,
                        "answers": [{"text": a_text, "answer_start": pos}],
                    }
                )
            if qas:
                articles.append(
                    {
                        "id": doc_id,
                        "title": f"KVKK Taraf Örneği {idx}",
                        "split": "train",
                        "source": "synthetic",
                        "paragraphs": [{"context": ctx, "qas": qas}],
                    }
                )
    return articles


def build_real_combined_qa(real_docs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Train = sentetik + KVKK taraf + gerçek(%50), Val = gerçek(%20), Test = gerçek(%30, >=100 soru) SQuAD v2.0 üretir."""
    synth_qa_path = ROOT_DIR / "data" / "annotated" / "legal_qa_squad.json"
    synth_payload = json.loads(synth_qa_path.read_text(encoding="utf-8"))

    data: List[Dict[str, Any]] = []
    # 1. Tüm sentetik QA belgeleri + KVKK taraf eğitim örnekleri YALNIZCA train kümesine
    for article in synth_payload["data"]:
        data.append({**article, "split": "train", "source": "synthetic"})
    data.extend(_build_kvkk_party_train_articles())

    # 2. Gerçek sözleşmelerden çok maddeli + cevaplanabilir + cevaplanamaz QA örnekleri
    qa_counts = Counter()
    unans_counts = Counter()
    long_counts = Counter()

    for doc in real_docs:
        doc_id = doc["doc_id"]
        ctype = doc["contract_type"]
        split = doc["split"]
        full_text = doc["text"]
        clauses: List[Clause] = doc["clauses"]

        paragraphs_out: List[Dict[str, Any]] = []
        used_questions: Set[str] = set()

        # (a) Uzun bağlam (>2200 karakter => >512 token sliding window) üzerinde çoklu sorular
        # Sözleşmeyi 2800 karakterlik 2-3 anlamlı bölüme ayırarak her bölümden gerçek soru çıkar
        segments: List[Tuple[int, str]] = []
        if len(full_text) <= 3200:
            segments.append((0, full_text))
        else:
            step = 2400
            for start in range(0, min(len(full_text), 7500), step):
                chunk = full_text[start : start + 2800]
                if len(chunk) >= 600:
                    segments.append((start, chunk))

        doc_answerable_count = 0
        doc_unans_added = 0

        for seg_idx, (_seg_off, seg_text) in enumerate(segments, start=1):
            seg_qas: List[Dict[str, Any]] = []
            for rule_id, allowed_types, question, pattern, grp in _QA_EXTRACTION_RULES:
                if ctype not in allowed_types:
                    continue
                q_key = f"{rule_id}:{question}"
                if q_key in used_questions and seg_idx > 1:
                    continue
                match = _extract_qa_match(pattern, seg_text, grp)
                if match is None:
                    continue
                ans_text, ans_start = match
                if seg_text[ans_start : ans_start + len(ans_text)] != ans_text:
                    continue
                if len(ans_text) < 3 or "[" in ans_text or "]" in ans_text or "…" in ans_text:
                    continue
                used_questions.add(q_key)
                qa_id = f"{doc_id}_p{seg_idx}_{rule_id}"
                seg_qas.append(
                    {
                        "id": qa_id,
                        "question": question,
                        "is_impossible": False,
                        "answers": [{"text": ans_text, "answer_start": ans_start}],
                    }
                )
                qa_counts[split] += 1
                doc_answerable_count += 1
                if len(seg_text) >= 2000:
                    long_counts[split] += 1

            # Belge genelinde cevaplanamaz oranını ~%20-25 bandında tut (en fazla 2 / belge)
            if seg_idx == 1 or (doc_unans_added < 2 and doc_answerable_count >= 4):
                unans_pool = _REAL_KIRA_UNANSWERABLES if ctype == "kira" else _REAL_NDA_UNANSWERABLES
                low_seg = turkish_lower(seg_text)
                shift = (sum(ord(c) for c in doc_id) + seg_idx) % len(unans_pool)
                for u_idx, (u_q, forbidden) in enumerate(unans_pool[shift:] + unans_pool[:shift], start=1):
                    if doc_unans_added >= 2:
                        break
                    if u_q in used_questions:
                        continue
                    if any(term in low_seg for term in forbidden):
                        continue
                    used_questions.add(u_q)
                    seg_qas.append(
                        {
                            "id": f"{doc_id}_p{seg_idx}_unans_{u_idx}",
                            "question": u_q,
                            "is_impossible": True,
                            "answers": [],
                        }
                    )
                    qa_counts[split] += 1
                    unans_counts[split] += 1
                    doc_unans_added += 1
                    break

            if seg_qas:
                paragraphs_out.append({"context": seg_text, "qas": seg_qas})

        # (b) Çok maddeli sözleşmelerde ek madde-bazlı somut sorular (test kapsamını >=100 soruya taşır)
        extra_added = 0
        for clause in clauses:
            if extra_added >= 8:
                break
            c_text = clause.metin.strip()
            if len(c_text) < 70 or len(c_text) > 2200 or _DOT_BLANK_RE.search(c_text):
                continue
            clause_qas: List[Dict[str, Any]] = []
            for rule_id, allowed_types, question, pattern, grp in _QA_EXTRACTION_RULES:
                if ctype not in allowed_types:
                    continue
                q_variant = f"Madde {clause.madde_no} kapsamında: {question}"
                if q_variant in used_questions:
                    continue
                match = _extract_qa_match(pattern, c_text, grp)
                if match is None:
                    continue
                ans_text, ans_start = match
                if c_text[ans_start : ans_start + len(ans_text)] != ans_text:
                    continue
                if len(ans_text) < 3 or "[" in ans_text or "]" in ans_text or "…" in ans_text:
                    continue
                used_questions.add(q_variant)
                clause_qas.append(
                    {
                        "id": f"{doc_id}_m{clause.madde_no}_{rule_id}",
                        "question": q_variant,
                        "is_impossible": False,
                        "answers": [{"text": ans_text, "answer_start": ans_start}],
                    }
                )
                qa_counts[split] += 1
                doc_answerable_count += 1
                extra_added += 1
                if len(clause_qas) >= 2:
                    break
            if clause_qas:
                paragraphs_out.append({"context": c_text, "qas": clause_qas})

        if paragraphs_out:
            data.append(
                {
                    "id": doc_id,
                    "title": doc["title"],
                    "split": split,
                    "source": "real",
                    "paragraphs": paragraphs_out,
                }
            )

    payload = {"version": "3.0.0", "data": data}
    report = validate_qa_dataset(payload)
    if not report.is_valid:
        raise RuntimeError(f"Gerçek+sentetik QA doğrulama hatası: {report.errors[:5]}")

    REAL_LEGAL_QA_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "total_docs": len(data),
        "total_qas": report.total_records,
        "real_qas_by_split": dict(qa_counts),
        "real_unanswerable_by_split": dict(unans_counts),
        "real_long_ctx_qas_by_split": dict(long_counts),
        "output_path": str(REAL_LEGAL_QA_PATH),
    }


def run_retriever_benchmark(real_docs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Çok maddeli gerçek sözleşmeler üzerinde BM25 ve Hibrit RRF Recall@1/3/5 + MRR ölçer."""
    bm25_retriever = ClauseRetriever()
    hybrid_retriever = ClauseRetriever.with_dense_reranker(local_files_only=True, quantize_int8=True)
    active_retriever = hybrid_retriever if hybrid_retriever.dense_encoder is not None else bm25_retriever

    def _eval_one(ret: ClauseRetriever) -> Dict[str, Any]:
        per_doc_reports: List[Dict[str, Any]] = []
        agg_r1 = agg_r3 = agg_r5 = agg_mrr = 0.0
        total_queries = 0

        for doc in real_docs:
            clauses: List[Clause] = doc["clauses"]
            if len(clauses) < 5:
                continue
            ctype = doc["contract_type"]
            pairs: List[Tuple[str, str]] = []
            seen_q: Set[str] = set()
            for rule_id, allowed_types, question, pattern, grp in _QA_EXTRACTION_RULES:
                if ctype not in allowed_types or question in seen_q:
                    continue
                for clause in clauses:
                    if _extract_qa_match(pattern, clause.metin, grp) is not None:
                        pairs.append((question, clause.madde_no))
                        seen_q.add(question)
                        break

            if len(pairs) < 2:
                continue

            rep = evaluate_retriever_recall(ret, pairs, clauses, ks=(1, 3, 5))
            n = int(rep["total"])
            agg_r1 += rep["recall@1"] * n
            agg_r3 += rep["recall@3"] * n
            agg_r5 += rep["recall@5"] * n
            agg_mrr += rep["mrr"] * n
            total_queries += n
            per_doc_reports.append(
                {
                    "doc_id": doc["doc_id"],
                    "contract_type": ctype,
                    "clause_count": len(clauses),
                    **rep,
                }
            )

        return {
            "evaluated_docs": len(per_doc_reports),
            "total_queries": total_queries,
            "recall@1": round(agg_r1 / total_queries, 4) if total_queries else 0.0,
            "recall@3": round(agg_r3 / total_queries, 4) if total_queries else 0.0,
            "recall@5": round(agg_r5 / total_queries, 4) if total_queries else 0.0,
            "mrr": round(agg_mrr / total_queries, 4) if total_queries else 0.0,
            "per_doc": per_doc_reports,
        }

    overall = _eval_one(active_retriever)
    overall["mode"] = "hybrid_bm25_dense_rrf" if active_retriever.dense_encoder is not None else "bm25_only"
    if active_retriever.dense_encoder is not None:
        bm25_summary = _eval_one(bm25_retriever)
        overall["bm25_baseline"] = {
            k: bm25_summary[k] for k in ("evaluated_docs", "total_queries", "recall@1", "recall@3", "recall@5", "mrr")
        }

    RETRIEVER_BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    RETRIEVER_BENCHMARK_PATH.write_text(
        json.dumps(overall, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return overall


def main() -> None:
    real_docs = ingest_real_contracts(seed=42)
    split_counts = Counter((d["contract_type"], d["split"]) for d in real_docs)
    print(f"[ingest] Toplam {len(real_docs)} tekil gerçek sözleşme anonimleştirildi.")
    print(f"[ingest] Dağılım: {dict(sorted(split_counts.items()))}")

    ner_stats = build_real_combined_ner(real_docs)
    print("[ner]", json.dumps(ner_stats, ensure_ascii=False))

    qa_stats = build_real_combined_qa(real_docs)
    print("[qa]", json.dumps(qa_stats, ensure_ascii=False))

    ret_stats = run_retriever_benchmark(real_docs)
    print(
        f"[retriever] {ret_stats['evaluated_docs']} gerçek çok-maddeli sözleşme, "
        f"{ret_stats['total_queries']} soru -> "
        f"Recall@1={ret_stats['recall@1']}, Recall@3={ret_stats['recall@3']}, "
        f"Recall@5={ret_stats['recall@5']}, MRR={ret_stats['mrr']}"
    )


if __name__ == "__main__":
    main()
