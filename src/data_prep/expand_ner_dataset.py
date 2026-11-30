"""Faz 3 için çeşitlendirilmiş 60 sözleşmelik (30 Kira + 30 NDA) sentetik BIO veri üretici.

Her sözleşme ayrı bir `doc_id` ile etiketlenir ve her madde/cümle metni tüm veri
seti genelinde benzersizdir (0 verbatim tekrar). Böylece `split_by_document`
hem belge bazlı hem de metin bazlı veri sızıntısını (data leakage) önler.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from src.data_prep.build_sample_dataset import _spans_to_bio
from src.data_prep.validate_dataset import load_ner_labels, validate_ner_dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
ANNOTATED_DIR = ROOT_DIR / "data" / "annotated"
OUTPUT_PATH = ANNOTATED_DIR / "expanded_ner_bio.json"

LANDLORDS = [
    "Ahmet Yılmaz", "Fatma Demir", "Mustafa Çelik", "Zeynep Arslan",
    "Hüseyin Koç", "Ayşe Şahin", "Emre Aydın", "Elif Öztürk",
    "Kemal Korkmaz", "Hatice Yıldırım", "Serkan Karaca", "Gülşen Akın",
    "Murat Tuncer", "Derya Bulut", "İbrahim Keskin", "Nazan Soylu",
]
TENANTS = [
    "Mehmet Kaya", "Selin Yıldız", "Burak Aksoy", "Deniz Polat",
    "Caner Kurt", "Merve Özkan", "Oğuzhan Doğan", "Büşra Acar",
    "Tolga Sezer", "Ebru Taşkın", "Onur Güneş", "Gizem Çetin",
    "Kaan Yalçın", "Seda Başaran", "Umut Erdem", "Pınar Alkan",
]
COMPANIES_A = [
    "Alfa Yazılım A.Ş.", "Kuzey Teknoloji Ltd. Şti.", "Marmara Bilişim A.Ş.",
    "Anadolu Savunma Sanayi A.Ş.", "Vega Veri Sistemleri Ltd. Şti.",
    "Delta Enerji Üretim A.Ş.", "Poyraz Medikal Teknolojiler A.Ş.",
    "Sentez Yapay Zeka Ltd. Şti.", "Doruk Otomasyon A.Ş.", "Lider Fintech A.Ş.",
]
COMPANIES_B = [
    "Beta Danışmanlık Ltd. Şti.", "Yıldız Mühendislik A.Ş.",
    "Boğaziçi Finans Teknolojileri A.Ş.", "Ege Bulut Çözümleri Ltd. Şti.",
    "Atlas Lojistik A.Ş.", "Kıta Yatırım Ortaklığı A.Ş.",
    "Nova Biyoteknoloji Ltd. Şti.", "Ufkun Siber Güvenlik A.Ş.",
    "Miras Yapım Medya A.Ş.", "Trakya Tarım Sistemleri A.Ş.",
]
DATES = [
    "01.01.2026", "15.01.2026", "01.02.2026", "15.02.2026", "01.03.2026",
    "19.03.2026", "10.04.2026", "01.05.2026", "20.06.2026", "01.07.2026",
    "15.08.2026", "01.09.2026", "15.10.2026", "01.11.2026", "12.12.2026",
]
RENTS = [
    "14.500 TL", "18.500 TL", "22.000 TL", "25.000 TL", "29.500 TL",
    "32.000 TL", "38.000 TL", "45.000 TL", "55.000 TL", "68.000 TL",
    "85.000 TL", "110.000 TL", "145.000 TL", "190.000 TL",
]
DEPOSITS = [
    "29.000 TL", "37.000 TL", "44.000 TL", "50.000 TL", "59.000 TL",
    "64.000 TL", "76.000 TL", "90.000 TL", "120.000 TL", "150.000 TL",
    "220.000 TL", "300.000 TL",
]
KIRA_PENALTIES = [
    "aylık %5 gecikme faizi",
    "aylık %3,5 gecikme faizi",
    "aylık %4 temerrüt faizi",
    "günlük %0,2 gecikme cezası",
    "günlük binde iki gecikme cezası",
    "75.000 TL tutarında cezai şart",
    "100.000 TL cezai şart",
    "iki aylık kira bedeli tutarında cezai şart",
]
NDA_PENALTIES = [
    "150.000 TL cezai şart",
    "250.000 TL tutarında cezai şart",
    "400.000 TL sabit cezai şart",
    "600.000 TL ihlal tazminatı",
    "50.000 ABD Doları cezai şart",
    "80.000 EUR tutarında cezai şart",
    "1.000.000 TL cezai şart",
]
COURTS = [
    "İstanbul Anadolu Mahkemeleri ve İcra Daireleri",
    "İstanbul Çağlayan Mahkemeleri ve İcra Daireleri",
    "Ankara Mahkemeleri ve İcra Daireleri",
    "İzmir Karşıyaka Mahkemeleri",
    "Bursa Mahkemeleri ve İcra Daireleri",
    "Antalya Mahkemeleri ve İcra Müdürlükleri",
    "Kocaeli Mahkemeleri",
    "Eskişehir Mahkemeleri",
    "ISTAC Tahkim Merkezi",
]
DURATIONS = ["1 yıl", "2 yıl", "3 yıl", "4 yıl", "5 yıl", "6 ay", "10 ay", "12 ay", "18 ay", "24 ay"]
NOTICE_PERIODS = ["7 gün", "10 gün", "14 gün", "15 gün", "20 gün", "30 gün", "45 gün", "60 gün", "90 gün"]
DISTRICTS = [
    "Kadıköy", "Beşiktaş", "Üsküdar", "Çankaya", "Karşıyaka",
    "Nilüfer", "Muratpaşa", "Bornova", "Sarıyer", "Tepebaşı",
]
PROPERTIES = [
    "3+1 konut", "2+1 eşyalı daire", "ticari ofis katı", "cadde üzeri dükkan",
    "müstakil mesken", "stüdyo ofis", "lojistik depo", "plaza bağımsız bölümü",
]
KIRA_OBLIGATIONS = [
    "taşınmazı üçüncü kişilere devretmeyecektir",
    "kiralananı yalnızca konut amacıyla kullanacaktır",
    "apartman aidat ve fatura giderlerini zamanında ödeyecektir",
    "yazılı izin olmaksızın esaslı tadilat yapmayacaktır",
    "taşınmazı sözleşme sonunda hasarsız teslim edecektir",
    "alt kiralama yapmayacağını taahhüt eder",
    "tüm demirbaşları çalışır vaziyette koruyacaktır",
    "abonelik borçlarını tahliye öncesi kapatacaktır",
]
KIRA_RISKY_PAIRS = [
    ("tüm yılın kirası muaccel hale gelir", "tek taraflı olarak belirleyeceği oranda artış yapar"),
    ("hiçbir ihtara gerek kalmaksızın derhal tahliye hakkı doğar", "depozito bedelini irat kaydeder"),
    ("sınırsız kira artışı uygulama yetkisine sahiptir", "herhangi bir gerekçe göstermeksizin sözleşmeyi feshedebilir"),
    ("tüm yargılama ve avukatlık masraflarını peşinen üstlenir", "dilediği zaman tek taraflı değişiklik yapabilir"),
    ("makul süre tanımaksızın elektrik ve suyu kesebilir", "koşulsuz olarak cezai şart tahsil edebilir"),
    ("önceden bildirim yapmaksızın kira bedelini revize edebilir", "kiracının tüm itiraz haklarından feragat ettiği kabul edilir"),
]
NDA_TOPICS = [
    "kaynak kodları ve mimari dokümanları",
    "müşteri veri tabanları ve fiyat listelerini",
    "finansal projeksiyon ve bütçe tablolarını",
    "klinik araştırma verileri ve deney protokollerini",
    "üretim reçeteleri ve teknik çizimleri",
    "API güvenlik anahtarları ve sistem loglarını",
    "pazarlama stratejileri ve ticari sırları",
    "patent başvuruları ve Ar-Ge raporlarını",
]
NDA_OBLIGATIONS = [
    "üçüncü kişilere ifşa etmeyecektir",
    "yalnızca yetkili personel ile paylaşacaktır",
    "fiziksel ve dijital ortamda şifreli saklayacaktır",
    "amaç dışı ticari faaliyetlerde kullanmayacaktır",
    "tüm kopyaları eksiksiz iade veya imha edecektir",
    "yetkisiz erişim halinde derhal yazılı bildirim yapacaktır",
    "alt yüklenicilere aynı gizlilik taahhüdünü imzalatacaktır",
]
NDA_RISKY_PAIRS = [
    ("kusuru bulunmasa dahi sınırsız tazmin sorumluluğu taşır", "hiçbir gerekçe göstermeksizin tek taraflı feshedebilir"),
    ("süresiz olarak tüm ticari faaliyetlerden men edilir", "herhangi bir tavan olmaksızın tüm dolaylı zararları karşılar"),
    ("doğabilecek tüm fikri mülkiyet haklarını bedelsiz devreder", "önceden bildirim yapmaksızın sözleşmeyi sonlandırabilir"),
    ("ispat yükümlülüğü olmaksızın cezai şart ödemeyi kabul eder", "keyfi biçimde denetim ve el koyma yetkisi tanır"),
    ("kamuya açık veriler dahil tüm bilgileri süresiz saklamak zorundadır", "itiraz hakkı olmaksızın derhal tazminat öder"),
    ("üçüncü kişilerin siber saldırılarından dahi mutlak sorumlu tutulur", "koşulsuz ve tek taraflı tazminat belirleme hakkına sahiptir"),
]
NDA_EXCEPTIONS = [
    "kamuya mal olmuş bilgiler",
    "mahkeme kararı ile açıklanan veriler",
    "yasal mevzuat gereği resmi makamlara sunulan kayıtlar",
    "önceden yasal yollarla elde edilmiş dokümanlar",
    "bağımsız geliştirme sonucu üretilen çıktılar",
    "yazılı açık rıza ile paylaşılan raporlar",
]


def _build_kira_clauses(
    idx: int, rng: random.Random
) -> List[Tuple[str, str, str, List[Tuple[str, str]]]]:
    doc_id = f"kira_syn_{idx:03d}"
    landlord = LANDLORDS[(idx - 1) % len(LANDLORDS)]
    tenant = TENANTS[(idx * 3) % len(TENANTS)]
    if tenant == landlord:
        tenant = TENANTS[(idx * 3 + 1) % len(TENANTS)]
    start_date = DATES[(idx - 1) % len(DATES)]
    duration = DURATIONS[(idx - 1) % len(DURATIONS)]
    rent = RENTS[(idx - 1) % len(RENTS)]
    deposit = DEPOSITS[(idx - 1) % len(DEPOSITS)]
    notice = NOTICE_PERIODS[(idx * 2 - 1) % len(NOTICE_PERIODS)]
    penalty = KIRA_PENALTIES[(idx - 1) % len(KIRA_PENALTIES)]
    court = COURTS[(idx * 3 - 1) % len(COURTS)]
    district = DISTRICTS[(idx - 1) % len(DISTRICTS)]
    prop = PROPERTIES[(idx * 3 - 2) % len(PROPERTIES)]
    oblig1 = KIRA_OBLIGATIONS[(idx - 1) % len(KIRA_OBLIGATIONS)]
    oblig2 = KIRA_OBLIGATIONS[(idx * 3 + 1) % len(KIRA_OBLIGATIONS)]

    # Madde 1: 3 farklı cümle yapısı
    m1_style = idx % 3
    if m1_style == 0:
        m1_text = (
            f"Kiraya Veren {landlord} ile Kiracı {tenant} arasında {district} bölgesindeki {prop} için "
            f"{start_date} tarihinde {duration} süreli kira sözleşmesi akdedilmiştir."
        )
    elif m1_style == 1:
        m1_text = (
            f"{district} ilçesindeki {prop}, Malik {landlord} tarafından {tenant} kullanımına "
            f"{start_date} başlangıç tarihli ve {duration} geçerli olmak üzere tahsis edilmiştir."
        )
    else:
        m1_text = (
            f"İşbu sözleşme {landlord} ile {tenant} arasında {start_date} tarihinde imzalanmış olup "
            f"{district} sınırlarındaki {prop} {duration} boyunca kiralanmıştır."
        )

    # Madde 2: 3 farklı cümle yapısı
    pay_day = (idx % 10) + 1
    m2_style = (idx + 1) % 3
    if m2_style == 0:
        m2_text = (
            f"Aylık net kira bedeli {rent} olup kiracı her ayın {pay_day}. günü ödeme yapacak ve "
            f"başlangıçta {deposit} güvence bedeli yatıracaktır."
        )
    elif m2_style == 1:
        m2_text = (
            f"Taraflar aylık kira tutarını {rent} olarak kararlaştırmış, hasarlara karşı alınan "
            f"{deposit} depozito tutarının vadeli hesapta tutulmasını kabul etmiştir."
        )
    else:
        m2_text = (
            f"Her ayın en geç {pay_day}. gününe kadar {rent} kira bedeli havale edilecek; ayrıca "
            f"sözleşme imzasında {deposit} tutarında teminat bedeli ödenecektir."
        )

    # Madde 3: 3 farklı cümle yapısı
    m3_style = (idx + 2) % 3
    if m3_style == 0:
        m3_text = (
            f"Kiracı {oblig1} ve sözleşmeyi sonlandırmak isterse en az {notice} önce yazılı bildirim yapacaktır."
        )
    elif m3_style == 1:
        m3_text = (
            f"Sözleşme süresince kiracı {oblig1}; erken tahliye halinde {notice} önceden noter ihtarı göndermelidir."
        )
    else:
        m3_text = (
            f"Taşınmaz kullanımında {oblig1} kuralı geçerlidir ve yenilememe bildirimi {notice} önce iletilir."
        )

    # Madde 4: 3 farklı cümle yapısı (district/prop bağlamıyla benzersiz)
    m4_style = idx % 3
    if m4_style == 0:
        m4_text = (
            f"{district} konumundaki {prop} için kira ödemesinin gecikmesi halinde {penalty} uygulanacak "
            f"olup uyuşmazlıklarda {court} yetkilidir."
        )
    elif m4_style == 1:
        m4_text = (
            f"{district} taşınmazına ilişkin temerrüt durumunda {penalty} işletilir ve doğan ihtilaflara {court} bakar."
        )
    else:
        m4_text = (
            f"{district} ilçesindeki geciken {prop} kira borçları için {penalty} tahakkuk ettirilecek, "
            f"her türlü dava için {court} yetkili olacaktır."
        )

    # Madde 5: Her sözleşme için özgün riskli veya yükümlülük maddesi (0 verbatim tekrar!)
    if idx % 2 == 0:
        risk_a, risk_b = KIRA_RISKY_PAIRS[(idx // 2 - 1) % len(KIRA_RISKY_PAIRS)]
        grace_days = ((idx * 3) % 15) + 3
        m5_text = (
            f"Kira bedelinin {grace_days} gün gecikmesi halinde {district} taşınmazı bakımından "
            f"{risk_a} ve Kiraya Veren {risk_b}."
        )
        m5_spans = [(f"{grace_days} gün", "SURE"), (risk_a, "RISKLI_IFADE"), (risk_b, "RISKLI_IFADE")]
    else:
        renewal_period = DURATIONS[(idx + 3) % 5]
        m5_text = (
            f"{district} konumundaki {prop} için yenilenecek {renewal_period} döneminde TÜFE sınırı geçerlidir "
            f"ve kiracı {oblig2}."
        )
        m5_spans = [(renewal_period, "SURE"), (oblig2, "YUKUMLULUK")]

    clauses: List[Tuple[str, str, List[Tuple[str, str]]]] = [
        (f"{doc_id}_m1", m1_text, [(landlord, "TARAF"), (tenant, "TARAF"), (start_date, "TARIH"), (duration, "SURE")]),
        (f"{doc_id}_m2", m2_text, [(rent, "TUTAR"), (deposit, "TUTAR")]),
        (f"{doc_id}_m3", m3_text, [(oblig1, "YUKUMLULUK"), (notice, "SURE")]),
        (f"{doc_id}_m4", m4_text, [(penalty, "CEZAI_SART"), (court, "YETKILI_MAHKEME")]),
        (f"{doc_id}_m5", m5_text, m5_spans),
    ]
    return [(doc_id, cid, text, spans) for cid, text, spans in clauses]


def _build_nda_clauses(
    idx: int, rng: random.Random
) -> List[Tuple[str, str, str, List[Tuple[str, str]]]]:
    doc_id = f"nda_syn_{idx:03d}"
    party_a = COMPANIES_A[(idx - 1) % len(COMPANIES_A)]
    party_b = COMPANIES_B[(idx * 3 - 1) % len(COMPANIES_B)]
    start_date = DATES[(idx + 4) % len(DATES)]
    duration = DURATIONS[(idx + 1) % 6]
    return_days = NOTICE_PERIODS[(idx - 1) % len(NOTICE_PERIODS)]
    penalty = NDA_PENALTIES[(idx - 1) % len(NDA_PENALTIES)]
    court = COURTS[(idx + 2) % len(COURTS)]
    topic = NDA_TOPICS[(idx - 1) % len(NDA_TOPICS)]
    oblig1 = NDA_OBLIGATIONS[(idx - 1) % len(NDA_OBLIGATIONS)]
    oblig2 = NDA_OBLIGATIONS[(idx + 2) % len(NDA_OBLIGATIONS)]
    exc = NDA_EXCEPTIONS[(idx - 1) % len(NDA_EXCEPTIONS)]

    m1_style = idx % 3
    if m1_style == 0:
        m1_text = (
            f"İşbu Gizlilik Sözleşmesi {party_a} ile {party_b} arasında {topic} korunması amacıyla "
            f"{start_date} tarihinde yürürlüğe girmiştir."
        )
    elif m1_style == 1:
        m1_text = (
            f"{start_date} tarihinde akdedilen bu sözleşme ile {party_a} tarafından {party_b} tarafına "
            f"aktarılan {topic} gizli bilgi sayılır."
        )
    else:
        m1_text = (
            f"Bilgi Veren {party_a} ve Bilgi Alan {party_b}, {topic} hakkında {start_date} itibarıyla "
            f"gizlilik taahhüdü imzalamıştır."
        )

    m2_style = (idx + 1) % 3
    if m2_style == 0:
        m2_text = (
            f"Bilgi Alan kendisine paylaşılan {topic} bakımından {oblig1} ve gizlilik yükümlülüğü {duration} devam eder."
        )
    elif m2_style == 1:
        m2_text = (
            f"Taraflar arasında {duration} boyunca geçerli olan koruma kapsamında Bilgi Alan {oblig1}."
        )
    else:
        m2_text = (
            f"Sözleşme bitiminden itibaren {duration} süreyle {topic} konusunda Bilgi Alan {oblig1}."
        )

    m3_style = (idx + 2) % 3
    if m3_style == 0:
        m3_text = (
            f"Sözleşme sona erdiğinde {topic} içeren tüm belgeler {return_days} içinde {oblig2}."
        )
    elif m3_style == 1:
        m3_text = (
            f"Yazılı talep üzerine en geç {return_days} zarfında {topic} ile ilgili kayıtlar için Bilgi Alan {oblig2}."
        )
    else:
        m3_text = (
            f"İşbirliğinin bitimini izleyen {return_days} içinde Bilgi Alan {oblig2} ve imha tutanağı sunar."
        )

    m4_style = idx % 3
    if m4_style == 0:
        m4_text = (
            f"{topic} konusunda gizlilik ihlali durumunda {penalty} ödenir ve doğacak uyuşmazlıklarda {court} yetkilidir."
        )
    elif m4_style == 1:
        m4_text = (
            f"{party_b} sözleşmeye aykırılık halinde {penalty} ödemeyi kabul eder; yetkili merci {court} olarak belirlenmiştir."
        )
    else:
        m4_text = (
            f"{party_a} verilerinin yetkisiz paylaşımında {penalty} tahsil edilir ve ihtilafların çözümünde {court} görevlidir."
        )

    if idx % 2 == 0:
        risk_a, risk_b = NDA_RISKY_PAIRS[(idx // 2 - 1) % len(NDA_RISKY_PAIRS)]
        m5_text = (
            f"{party_b} tarafı {topic} özelinde {risk_a} ve {party_a} {risk_b}."
        )
        m5_spans = [
            (party_b, "TARAF"),
            (risk_a, "RISKLI_IFADE"),
            (party_a, "TARAF"),
            (risk_b, "RISKLI_IFADE"),
        ]
    else:
        audit_notice = NOTICE_PERIODS[(idx + 3) % len(NOTICE_PERIODS)]
        m5_text = (
            f"{exc} kapsam dışındadır; ancak {party_b} {audit_notice} önceden bildirimle {oblig2}."
        )
        m5_spans = [(party_b, "TARAF"), (audit_notice, "SURE"), (oblig2, "YUKUMLULUK")]

    m4_spans = [(penalty, "CEZAI_SART"), (court, "YETKILI_MAHKEME")]
    if m4_style == 1:
        m4_spans = [(party_b, "TARAF")] + m4_spans
    elif m4_style == 2:
        m4_spans = [(party_a, "TARAF")] + m4_spans

    clauses: List[Tuple[str, str, List[Tuple[str, str]]]] = [
        (f"{doc_id}_m1", m1_text, [(party_a, "TARAF"), (party_b, "TARAF"), (start_date, "TARIH")]),
        (f"{doc_id}_m2", m2_text, [(oblig1, "YUKUMLULUK"), (duration, "SURE")]),
        (f"{doc_id}_m3", m3_text, [(return_days, "SURE"), (oblig2, "YUKUMLULUK")]),
        (f"{doc_id}_m4", m4_text, m4_spans),
        (f"{doc_id}_m5", m5_text, m5_spans),
    ]
    return [(doc_id, cid, text, spans) for cid, text, spans in clauses]


def generate_expanded_ner_dataset(
    *,
    num_kira: int = 30,
    num_nda: int = 30,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Belge gruplu, doğrulanmış ve 0 verbatim tekrarlı genişletilmiş NER BIO veri setini üretir."""
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()

    for i in range(1, num_kira + 1):
        for doc_id, cid, text, spans in _build_kira_clauses(i, rng):
            if text in seen_texts:
                raise RuntimeError(f"Tekrarlayan cümle tespit edildi ({cid}): {text}")
            seen_texts.add(text)
            tokens, tags = _spans_to_bio(text, spans)
            records.append(
                {
                    "id": cid,
                    "doc_id": doc_id,
                    "contract_type": "kira",
                    "text": text,
                    "tokens": tokens,
                    "ner_tags": tags,
                }
            )

    for i in range(1, num_nda + 1):
        for doc_id, cid, text, spans in _build_nda_clauses(i, rng):
            if text in seen_texts:
                raise RuntimeError(f"Tekrarlayan cümle tespit edildi ({cid}): {text}")
            seen_texts.add(text)
            tokens, tags = _spans_to_bio(text, spans)
            records.append(
                {
                    "id": cid,
                    "doc_id": doc_id,
                    "contract_type": "nda",
                    "text": text,
                    "tokens": tokens,
                    "ner_tags": tags,
                }
            )

    return records


def main() -> None:
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    valid_labels = load_ner_labels(ANNOTATED_DIR / "ner_schema.json")
    records = generate_expanded_ner_dataset()
    report = validate_ner_dataset(records, valid_labels)
    if not report.is_valid:
        raise RuntimeError(f"Genişletilmiş NER veri doğrulaması başarısız: {report.errors[:5]}")

    OUTPUT_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    doc_count = len({r["doc_id"] for r in records})
    unique_count = len({r["text"] for r in records})
    print(
        f"Üretildi ve doğrulandı: {doc_count} sözleşme, {len(records)} madde/cümle "
        f"({unique_count} tekil) -> {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
