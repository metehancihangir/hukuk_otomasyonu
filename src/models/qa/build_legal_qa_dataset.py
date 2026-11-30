"""Faz 4: Genişletilmiş Türkçe Hukuk QA (SQuAD v2.0) veri seti üreticisi.

48 anonimleştirilmiş, dilsel olarak çeşitlendirilmiş Kira ve Gizlilik (NDA)
sözleşmesinden (12 adedi >512 token'lık çok maddeli uzun sözleşme) cevaplanabilir
ve cevaplanamaz (`is_impossible: true`) SQuAD v2.0 soru-cevap kayıtları üretir;
Faz 1 `validate_qa_dataset` doğrulayıcısından geçirerek
`data/annotated/legal_qa_squad.json` dosyasına yazar.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.data_prep.validate_dataset import validate_qa_dataset
from src.parser.text_cleaner import turkish_lower

ROOT_DIR = Path(__file__).resolve().parents[3]
OUTPUT_PATH = ROOT_DIR / "data" / "annotated" / "legal_qa_squad.json"

# Her kayıt: (doc_id, title, context, [(qa_id, question, answer_text | None), ...])
# answer_text is None => is_impossible=True (cevaplanamaz soru)
ContractQASpec = Tuple[str, str, str, List[Tuple[str, str, Optional[str]]]]


LEGAL_QA_SPECS: List[ContractQASpec] = [
    # ------------------------------------------------------------------
    # KİRA SÖZLEŞMELERİ (18 farklı anonimleştirilmiş sözleşme)
    # ------------------------------------------------------------------
    (
        "kira_doc_01",
        "Konut Kira Sözleşmesi - Kadıköy Standart",
        (
            "Kiraya Veren [TARAF_KV_01] ile Kiracı [TARAF_KR_01] arasında Kadıköy ilçesindeki 3+1 mesken, "
            "yalnızca konut olarak kullanılmak üzere kiraya verilmiştir. Aylık net kira bedeli 25.000 TL olup "
            "her ayın en geç 5. günü mesai bitimine kadar ödenecektir. Yeni kira döneminde artış oranı TÜİK "
            "tarafından açıklanan TÜFE on iki aylık ortalamalarını geçemez. Kiracı sözleşme imza tarihinde "
            "50.000 TL tutarında depozito yatıracaktır. İşbu sözleşme 01.01.2026 tarihinde başlamak üzere "
            "1 yıl süre ile geçerlidir. Kiracı, dönem sonundan en az 15 gün önce yazılı bildirimde bulunarak "
            "sözleşmeyi feshedebilir. Uyuşmazlıklarda İstanbul Anadolu Mahkemeleri ve İcra Daireleri yetkilidir."
        ),
        [
            ("kira_01_q1", "Aylık kira bedeli ne kadardır?", "25.000 TL"),
            ("kira_01_q2", "Kira bedeli hangi tarihe kadar ödenmelidir?", "her ayın en geç 5. günü"),
            ("kira_01_q3", "Depozito tutarı nedir?", "50.000 TL"),
            ("kira_01_q4", "Sözleşme başlangıç tarihi nedir?", "01.01.2026"),
            ("kira_01_q5", "Fesih bildirim süresi kaç gündür?", "15 gün"),
            ("kira_01_q6", "Uyuşmazlıklarda yetkili mahkeme neresidir?", "İstanbul Anadolu Mahkemeleri ve İcra Daireleri"),
        ],
    ),
    (
        "kira_doc_02",
        "Konut Kira Sözleşmesi - Çankaya Riskli",
        (
            "Ankara ili Çankaya ilçesindeki daire, Kiraya Veren [TARAF_KV_02] tarafından Kiracı [TARAF_KR_02] "
            "kullanımına mesken amacıyla tahsis edilmiştir. Aylık kira bedeli 20.000 TL olup her ayın 1. günü "
            "peşin ödenir. Ödemenin 5 gün gecikmesi halinde kalan tüm yılın kirası muaccel hale gelir ve aylık "
            "%10 gecikme faizi uygulanır. Yeni dönem kira bedeli Kiraya Veren'in tek taraflı olarak belirleyeceği "
            "oran üzerinden sınırsız artış ile güncellenecektir. Kiracı 100.000 TL güvence bedeli ödeyecektir. "
            "Sözleşme 01.03.2026 tarihinde yürürlüğe girer ve 1 yıl sürelidir. Uyuşmazlıklarda İzmir Mahkemeleri yetkilidir."
        ),
        [
            ("kira_02_q1", "Aylık kira ücreti kaç TL'dir?", "20.000 TL"),
            ("kira_02_q2", "Geç ödeme halinde uygulanacak gecikme faizi nedir?", "aylık %10 gecikme faizi"),
            ("kira_02_q3", "Kira artış oranı nasıl belirlenmiştir?", "Kiraya Veren'in tek taraflı olarak belirleyeceği oran"),
            ("kira_02_q4", "Güvence bedeli tutarı ne kadardır?", "100.000 TL"),
            ("kira_02_q5", "Kira sözleşmesi hangi tarihte yürürlüğe girer?", "01.03.2026"),
            ("kira_02_q6", "Yetkili yargı mercii neresidir?", "İzmir Mahkemeleri"),
        ],
    ),
    (
        "kira_doc_03",
        "İşyeri Kira Sözleşmesi - Beşiktaş Ofis",
        (
            "Malik [SIRKET_KV_03] ile Kiracı [SIRKET_KR_03] arasında Beşiktaş'ta bulunan 180 m2 bağımsız bölüm "
            "yazılım ofisi olarak kullanılmak üzere kiralanmıştır. Aylık brüt kira bedeli 75.000 TL olarak "
            "belirlenmiş olup her ayın 3. iş gününe kadar [IBAN_1] hesabına havale edilecektir. Sözleşme "
            "15.02.2026 tarihinde başlar ve 3 yıl boyunca yürürlükte kalır. Kiracı, kiralanan ofisi Kiraya Veren'in "
            "yazılı izni olmaksızın kısmen veya tamamen alt kiraya veremez ve devredemez. Depozito bedeli "
            "150.000 TL olarak vadeli hesapta tutulacaktır. Erken tahliye için 60 gün önceden noter ihtarı şarttır. "
            "İhtilaflarda İstanbul Çağlayan Mahkemeleri yetkilidir."
        ),
        [
            ("kira_03_q1", "Kiralanan taşınmazın kullanım amacı nedir?", "yazılım ofisi"),
            ("kira_03_q2", "Aylık brüt kira tutarı nedir?", "75.000 TL"),
            ("kira_03_q3", "Kira sözleşmesinin süresi ne kadardır?", "3 yıl"),
            ("kira_03_q4", "Alt kiralama veya devir yasağı var mıdır?", "yazılı izni olmaksızın kısmen veya tamamen alt kiraya veremez ve devredemez"),
            ("kira_03_q5", "Erken tahliye bildirim süresi kaç gündür?", "60 gün"),
            ("kira_03_q6", "İhtilaflarda hangi mahkeme yetkilidir?", "İstanbul Çağlayan Mahkemeleri"),
        ],
    ),
    (
        "kira_doc_04",
        "Eşyalı Konut Kira Sözleşmesi - Karşıyaka",
        (
            "İzmir Karşıyaka'da yer alan eşyalı 2+1 daire, Kiraya Veren [TARAF_KV_04] ile Kiracı [TARAF_KR_04] "
            "arasında 01.06.2026 başlangıç tarihli olarak 12 ay süreyle kiralanmıştır. Aylık kira tutarı "
            "32.500 TL'dir ve her ayın en geç 10. günü ödenir. Eşya hasarlarına karşı alınan depozito 65.000 TL "
            "tutarındadır. Kira ödemesinin gecikmesi durumunda günlük %0,2 gecikme cezası işletilir. Taraflar "
            "sözleşmeyi yenilemek istemezse 30 gün önce yazılı bildirim yapmalıdır. Uyuşmazlıkların çözümünde "
            "İzmir Karşıyaka Mahkemeleri ve İcra Müdürlükleri yetkilidir."
        ),
        [
            ("kira_04_q1", "Sözleşme ne zaman başlamaktadır?", "01.06.2026"),
            ("kira_04_q2", "Kira sözleşmesi kaç ay sürelidir?", "12 ay"),
            ("kira_04_q3", "Aylık kira tutarı ne kadardır?", "32.500 TL"),
            ("kira_04_q4", "Eşya depozitosu kaç TL'dir?", "65.000 TL"),
            ("kira_04_q5", "Ödeme gecikmesinde hangi ceza uygulanır?", "günlük %0,2 gecikme cezası"),
            ("kira_04_q6", "Yetkili mahkeme neresidir?", "İzmir Karşıyaka Mahkemeleri ve İcra Müdürlükleri"),
        ],
    ),
    (
        "kira_doc_05",
        "Mağaza ve Dükkan Kira Sözleşmesi - Nilüfer",
        (
            "Bursa Nilüfer ilçesindeki cadde üzeri dükkan, Kiraya Veren [TARAF_KV_05] tarafından Kiracı "
            "[SIRKET_KR_05] adına perakende satış mağazası olarak kullanılmak üzere kiraya verilmiştir. "
            "Sözleşme 01.09.2026 tarihinde başlayıp 5 yıl sürecektir. Aylık net kira 90.000 TL olup her ayın "
            "1'i ile 5'i arasında ödenir. Yıllık artış TÜFE on iki aylık ortalaması esas alınarak yapılır. "
            "Kiracı 180.000 TL banka teminat mektubu şeklinde güvence bedeli sunacaktır. Kiracı üçüncü kişilere "
            "devir yapamaz. Uyuşmazlıklarda Bursa Mahkemeleri yetkilidir."
        ),
        [
            ("kira_05_q1", "Dükkanın kullanım amacı nedir?", "perakende satış mağazası"),
            ("kira_05_q2", "Kira süresi kaç yıldır?", "5 yıl"),
            ("kira_05_q3", "Aylık net kira bedeli nedir?", "90.000 TL"),
            ("kira_05_q4", "Yıllık kira artışı neye göre yapılır?", "TÜFE on iki aylık ortalaması"),
            ("kira_05_q5", "Güvence bedeli tutarı nedir?", "180.000 TL"),
            ("kira_05_q6", "Uyuşmazlıklarda yetkili mahkeme hangisidir?", "Bursa Mahkemeleri"),
        ],
    ),
    (
        "kira_doc_06",
        "Depo ve Lojistik Alan Kira Sözleşmesi - Gebze",
        (
            "Kocaeli Gebze Organize Sanayi Bölgesi'ndeki 1.200 m2 kapalı depo, [SIRKET_KV_06] ile [SIRKET_KR_06] "
            "arasında depolama ve lojistik faaliyetleri amacıyla 2 yıl süreyle kiralanmıştır. Başlangıç tarihi "
            "01.04.2026 olarak belirlenmiştir. Aylık kira bedeli 240.000 TL + KDV olup her ayın 7. gününe kadar "
            "ödenir. Kiracı 480.000 TL tutarında depozito yatırır. Kira bedelinin zamanında ödenmemesi halinde "
            "aylık %4 gecikme faizi uygulanır. Sözleşme bitiminden 45 gün önce bildirim yapılmazsa sözleşme "
            "aynı koşullarla 1 yıl uzar. Yetkili merci Gebze Mahkemeleri ve İcra Daireleridir."
        ),
        [
            ("kira_06_q1", "Kiralanan deponun kullanım amacı nedir?", "depolama ve lojistik faaliyetleri"),
            ("kira_06_q2", "Sözleşme süresi ne kadardır?", "2 yıl"),
            ("kira_06_q3", "Aylık kira bedeli ne kadardır?", "240.000 TL"),
            ("kira_06_q4", "Depozito tutarı kaç TL'dir?", "480.000 TL"),
            ("kira_06_q5", "Geç ödeme faiz oranı nedir?", "aylık %4 gecikme faizi"),
            ("kira_06_q6", "Sözleşme yenilememe bildirim süresi kaç gündür?", "45 gün"),
        ],
    ),
    (
        "kira_doc_07",
        "Öğrenci Konut Kira Sözleşmesi - Eskişehir",
        (
            "Eskişehir Tepebaşı ilçesinde bulunan 1+1 daire, Kiraya Veren [TARAF_KV_07] tarafından Kiracı "
            "[TARAF_KR_07] kullanımına öğrenci konutu olarak 10 ay süreyle kiraya verilmiştir. Sözleşme "
            "15.09.2026 tarihinde yürürlüğe girecektir. Aylık kira 14.000 TL olup her ayın en geç 15. günü "
            "banka hesabına yatırılacaktır. Depozito bedeli 14.000 TL'dir ve hasarsız teslimde 7 gün içinde "
            "iade edilir. Kiracı daireyi başka bir öğrenciye devredemez veya alt kiraya veremez. Fesih için "
            "en az 20 gün önceden yazılı bildirim gerekir. Eskişehir Mahkemeleri yetkilidir."
        ),
        [
            ("kira_07_q1", "Kira sözleşmesinin süresi kaç aydır?", "10 ay"),
            ("kira_07_q2", "Sözleşme hangi tarihte yürürlüğe girecektir?", "15.09.2026"),
            ("kira_07_q3", "Aylık kira bedeli ne kadardır?", "14.000 TL"),
            ("kira_07_q4", "Depozito kaç gün içinde iade edilir?", "7 gün"),
            ("kira_07_q5", "Fesih bildirim süresi kaç gündür?", "20 gün"),
            ("kira_07_q6", "Yetkili mahkeme neresidir?", "Eskişehir Mahkemeleri"),
        ],
    ),
    (
        "kira_doc_08",
        "Sezonluk Villa Kira Sözleşmesi - Bodrum",
        (
            "Muğla Bodrum ilçesindeki müstakil villa, [TARAF_KV_08] ile [TARAF_KR_08] arasında yazlık konut "
            "amacıyla 01.05.2026 tarihinden itibaren 6 ay süreyle kiralanmıştır. Aylık kira bedeli 110.000 TL "
            "olup her ayın 1. günü ödenir. Kiracı girişte 110.000 TL güvenlik depozitosu öder. Villanın günlük "
            "veya haftalık olarak üçüncü kişilere alt kiralanması kesinlikle yasaktır; ihlal halinde 200.000 TL "
            "cezai şart uygulanır. Uyuşmazlıklarda Bodrum Mahkemeleri ve İcra Daireleri yetkilidir."
        ),
        [
            ("kira_08_q1", "Villa kira başlangıç tarihi nedir?", "01.05.2026"),
            ("kira_08_q2", "Kira süresi ne kadardır?", "6 ay"),
            ("kira_08_q3", "Aylık villa kira bedeli nedir?", "110.000 TL"),
            ("kira_08_q4", "Alt kiralama yasağı ihlalinde cezai şart tutarı nedir?", "200.000 TL"),
            ("kira_08_q5", "Ödeme hangi gün yapılmalıdır?", "her ayın 1. günü"),
            ("kira_08_q6", "Yetkili mahkeme hangisidir?", "Bodrum Mahkemeleri ve İcra Daireleri"),
        ],
    ),
    (
        "kira_doc_09",
        "Plaza Ofis Kira Sözleşmesi - Maslak",
        (
            "İstanbul Sarıyer Maslak bölgesindeki A sınıfı plaza ofisi, [SIRKET_KV_09] tarafından [SIRKET_KR_09] "
            "şirketine genel merkez ofisi olarak kullanılmak üzere kiraya verilmiştir. Kira başlangıcı 01.07.2026 "
            "olup sözleşme süresi 4 yıldır. Aylık kira bedeli 165.000 TL olarak kararlaştırılmış, ödeme günü "
            "her ayın en geç 2. iş günü olarak belirlenmiştir. Güvence bedeli üç aylık kira karşılığı 495.000 TL "
            "olarak tahsil edilmiştir. Yıllık kira artışı TÜFE on iki aylık ortalaması ile sınırlıdır. Erken fesih "
            "için 90 gün önce noter kanalıyla bildirim yapılmalıdır. İstanbul Merkez Mahkemeleri yetkilidir."
        ),
        [
            ("kira_09_q1", "Taşınmazın kullanım amacı nedir?", "genel merkez ofisi"),
            ("kira_09_q2", "Sözleşme başlangıç tarihi nedir?", "01.07.2026"),
            ("kira_09_q3", "Kira sözleşmesi kaç yıl sürelidir?", "4 yıl"),
            ("kira_09_q4", "Aylık kira tutarı ne kadardır?", "165.000 TL"),
            ("kira_09_q5", "Güvence bedeli kaç TL'dir?", "495.000 TL"),
            ("kira_09_q6", "Erken fesih bildirim süresi kaç gündür?", "90 gün"),
        ],
    ),
    (
        "kira_doc_10",
        "Konut Kira Sözleşmesi - Antalya Muratpaşa",
        (
            "Antalya Muratpaşa'daki 3+1 mesken, Kiraya Veren [TARAF_KV_10] ile Kiracı [TARAF_KR_10] arasında "
            "10.08.2026 tarihinde başlamak üzere 1 yıl süreyle akdedilmiştir. Aylık kira 28.000 TL olup her ayın "
            "en geç 8. günü ödenir. Depozito bedeli 56.000 TL'dir. Ödemenin 10 günden fazla gecikmesi durumunda "
            "aylık %3 gecikme faizi işletilir. Kira artış oranı TÜFE on iki aylık ortalamasını aşamaz. Kiracı "
            "taşınmazı konut dışı ticari amaçla kullanamaz. Uyuşmazlıklarda Antalya Mahkemeleri yetkilidir."
        ),
        [
            ("kira_10_q1", "Sözleşme başlangıç tarihi nedir?", "10.08.2026"),
            ("kira_10_q2", "Aylık kira tutarı ne kadardır?", "28.000 TL"),
            ("kira_10_q3", "Kira ödemesi en geç hangi gün yapılmalıdır?", "her ayın en geç 8. günü"),
            ("kira_10_q4", "Depozito tutarı nedir?", "56.000 TL"),
            ("kira_10_q5", "Gecikme faizi oranı nedir?", "aylık %3 gecikme faizi"),
            ("kira_10_q6", "Uyuşmazlıklarda yetkili mahkeme neresidir?", "Antalya Mahkemeleri"),
        ],
    ),
    (
        "kira_doc_11",
        "Atölye ve İmalathane Kira Sözleşmesi - İkitelli",
        (
            "İstanbul Başakşehir İkitelli Sanayi Sitesi'ndeki 450 m2 atölye, [TARAF_KV_11] ile [SIRKET_KR_11] "
            "arasında mobilya üretimi amacıyla 01.10.2026 tarihinde başlamak üzere 3 yıl süreyle kiralanmıştır. "
            "Aylık kira bedeli 62.000 TL'dir ve her ayın 4. günü ödenir. Kiracı 124.000 TL depozito ödeyecektir. "
            "Kira artışı her yıl Ekim ayında TÜİK TÜFE on iki aylık ortalaması oranında yapılır. Kiracı işyerini "
            "üçüncü şahıslara devredemez. Fesih ihbar süresi 30 gün olarak belirlenmiştir. Küçükçekmece Mahkemeleri yetkilidir."
        ),
        [
            ("kira_11_q1", "Atölyenin kullanım amacı nedir?", "mobilya üretimi"),
            ("kira_11_q2", "Sözleşme süresi kaç yıldır?", "3 yıl"),
            ("kira_11_q3", "Aylık kira bedeli ne kadardır?", "62.000 TL"),
            ("kira_11_q4", "Depozito bedeli kaç TL'dir?", "124.000 TL"),
            ("kira_11_q5", "Fesih ihbar süresi kaç gündür?", "30 gün"),
            ("kira_11_q6", "Yetkili mahkeme hangisidir?", "Küçükçekmece Mahkemeleri"),
        ],
    ),
    (
        "kira_doc_12",
        "Klinik ve Muayenehane Kira Sözleşmesi - Nişantaşı",
        (
            "İstanbul Şişli Nişantaşı'ndaki 220 m2 bağımsız bölüm, [TARAF_KV_12] tarafından [TARAF_KR_12] adına "
            "diş kliniği ve sağlık muayenehanesi olarak kullanılmak üzere kiraya verilmiştir. Sözleşme 01.11.2026 "
            "tarihinde başlar ve 5 yıl geçerlidir. Aylık kira tutarı 135.000 TL olup her ayın en geç 5. günü "
            "ödenir. Güvence bedeli 270.000 TL'dir. Ödemenin gecikmesi halinde aylık %2,5 gecikme faizi uygulanır. "
            "Kiracı en az 60 gün önce yazılı bildirimle sözleşmeyi feshedebilir. İstanbul Çağlayan Mahkemeleri yetkilidir."
        ),
        [
            ("kira_12_q1", "Bağımsız bölümün kullanım amacı nedir?", "diş kliniği ve sağlık muayenehanesi"),
            ("kira_12_q2", "Sözleşme kaç yıl geçerlidir?", "5 yıl"),
            ("kira_12_q3", "Aylık kira bedeli nedir?", "135.000 TL"),
            ("kira_12_q4", "Güvence bedeli tutarı ne kadardır?", "270.000 TL"),
            ("kira_12_q5", "Geç ödeme halinde uygulanacak faiz nedir?", "aylık %2,5 gecikme faizi"),
            ("kira_12_q6", "Fesih bildirim süresi kaç gündür?", "60 gün"),
        ],
    ),
    (
        "kira_doc_13",
        "Konut Kira Sözleşmesi - Üsküdar Riskli Tek Taraflı",
        (
            "İstanbul Üsküdar'daki 2+1 konut, Kiraya Veren [TARAF_KV_13] ile Kiracı [TARAF_KR_13] arasında "
            "01.12.2026 tarihinde başlamak üzere 1 yıl süreyle imzalanmıştır. Aylık kira bedeli 27.500 TL olup "
            "her ayın 2. günü ödenir. Kiracı 82.500 TL depozito ödeyecektir. Kiraya Veren hiçbir gerekçe "
            "göstermeksizin 7 gün içinde tek taraflı fesih ve tahliye talep edebilir. Gecikme halinde aylık "
            "%12 gecikme faizi ve 50.000 TL cezai şart uygulanır. Uyuşmazlıklarda İstanbul Anadolu Mahkemeleri yetkilidir."
        ),
        [
            ("kira_13_q1", "Aylık kira bedeli ne kadardır?", "27.500 TL"),
            ("kira_13_q2", "Depozito tutarı nedir?", "82.500 TL"),
            ("kira_13_q3", "Sözleşme başlangıç tarihi nedir?", "01.12.2026"),
            ("kira_13_q4", "Tek taraflı fesih bildirim süresi kaç gündür?", "7 gün"),
            ("kira_13_q5", "Gecikme halinde uygulanacak faiz ve ceza nedir?", "aylık %12 gecikme faizi ve 50.000 TL cezai şart"),
            ("kira_13_q6", "Yetkili mahkeme neresidir?", "İstanbul Anadolu Mahkemeleri"),
        ],
    ),
    (
        "kira_doc_14",
        "Kafe ve Restoran Kira Sözleşmesi - Moda",
        (
            "Kadıköy Moda'daki bahçeli zemin kat işyeri, [TARAF_KV_14] ile [SIRKET_KR_14] arasında kafe ve "
            "restoran işletmesi olarak kullanılmak üzere 01.05.2026 tarihinden itibaren 3 yıl süreyle kiralanmıştır. "
            "Aylık net kira bedeli 85.000 TL olup her ayın en geç 6. günü ödenir. Kiracı 170.000 TL depozito "
            "yatırmıştır. Kira artış oranı TÜFE on iki aylık ortalaması olarak uygulanır. Kiracı işletmeyi "
            "Kiraya Veren'in yazılı onayı olmadan devredemez. Sözleşme bitiminden 45 gün önce bildirim yapılmazsa "
            "yenilenir. Yetkili mahkeme İstanbul Anadolu Mahkemeleridir."
        ),
        [
            ("kira_14_q1", "İşyerinin kullanım amacı nedir?", "kafe ve restoran işletmesi"),
            ("kira_14_q2", "Aylık net kira bedeli nedir?", "85.000 TL"),
            ("kira_14_q3", "Kira ödemesi hangi güne kadar yapılır?", "her ayın en geç 6. günü"),
            ("kira_14_q4", "Depozito tutarı ne kadardır?", "170.000 TL"),
            ("kira_14_q5", "Bildirim süresi kaç gündür?", "45 gün"),
            ("kira_14_q6", "Uyuşmazlıklarda yetkili mahkeme neresidir?", "İstanbul Anadolu Mahkemeleri"),
        ],
    ),
    (
        "kira_doc_15",
        "Konut Kira Sözleşmesi - Trabzon Ortahisar",
        (
            "Trabzon Ortahisar'daki 3+1 daire, Kiraya Veren [TARAF_KV_15] ile Kiracı [TARAF_KR_15] arasında "
            "15.01.2026 başlangıç tarihli ve 1 yıl süreli olarak konut amacıyla kiralanmıştır. Aylık kira bedeli "
            "18.500 TL olup her ayın en geç 5. günü ödenecektir. Depozito bedeli 37.000 TL olarak banka hesabına "
            "bloke edilmiştir. Yeni dönem artışı TÜİK TÜFE on iki aylık ortalamasını geçemez. Kiracı tahliye "
            "talebinde en az 15 gün önce yazılı bildirim yapacaktır. Trabzon Mahkemeleri ve İcra Daireleri yetkilidir."
        ),
        [
            ("kira_15_q1", "Sözleşme başlangıç tarihi nedir?", "15.01.2026"),
            ("kira_15_q2", "Aylık kira tutarı kaç TL'dir?", "18.500 TL"),
            ("kira_15_q3", "Depozito bedeli ne kadardır?", "37.000 TL"),
            ("kira_15_q4", "Kira artış oranı nasıl belirlenmiştir?", "TÜİK TÜFE on iki aylık ortalamasını geçemez"),
            ("kira_15_q5", "Tahliye bildirim süresi kaç gündür?", "15 gün"),
            ("kira_15_q6", "Yetkili mahkeme neresidir?", "Trabzon Mahkemeleri ve İcra Daireleri"),
        ],
    ),
    (
        "kira_doc_16",
        "Paylaşımlı Ofis Kira Sözleşmesi - Teknopark Ankara",
        (
            "Ankara ODTÜ Teknokent yerleşkesindeki 60 m2 Ar-Ge ofisi, [SIRKET_KV_16] ile [SIRKET_KR_16] "
            "arasında yazılım ve yapay zeka Ar-Ge çalışmaları amacıyla 01.02.2026 tarihinden itibaren 2 yıl "
            "süreyle kiralanmıştır. Aylık kira bedeli 42.000 TL olup her ayın 10. gününe kadar ödenir. "
            "Güvence bedeli 84.000 TL'dir. Ödeme gecikmesinde aylık %3,5 gecikme faizi uygulanır. Taraflar "
            "30 gün önceden yazılı bildirimle sözleşmeyi sonlandırabilir. Uyuşmazlıklarda Ankara Mahkemeleri yetkilidir."
        ),
        [
            ("kira_16_q1", "Ofisin kullanım amacı nedir?", "yazılım ve yapay zeka Ar-Ge çalışmaları"),
            ("kira_16_q2", "Kira süresi kaç yıldır?", "2 yıl"),
            ("kira_16_q3", "Aylık kira bedeli nedir?", "42.000 TL"),
            ("kira_16_q4", "Güvence bedeli tutarı ne kadardır?", "84.000 TL"),
            ("kira_16_q5", "Geç ödeme faizi nedir?", "aylık %3,5 gecikme faizi"),
            ("kira_16_q6", "Yetkili mahkeme hangisidir?", "Ankara Mahkemeleri"),
        ],
    ),
    (
        "kira_doc_17",
        "Konut Kira Sözleşmesi - Gaziantep Şehitkamil",
        (
            "Gaziantep Şehitkamil'deki 4+1 mesken, [TARAF_KV_17] tarafından [TARAF_KR_17] kiracısına aile "
            "konutu olarak kullanılmak üzere 01.08.2026 tarihinden başlamak üzere 2 yıl süreyle kiraya verilmiştir. "
            "Aylık net kira 22.000 TL olup her ayın en geç 7. günü ödenir. Kiracı 44.000 TL depozito ödeyecektir. "
            "Kiracı taşınmazı üçüncü kişilere alt kiraya veremez. Yıllık kira artışı yasal TÜFE tavan oranına "
            "tabidir. Fesih bildirimi en az 30 gün önceden yapılır. Gaziantep Mahkemeleri yetkilidir."
        ),
        [
            ("kira_17_q1", "Sözleşme başlangıç tarihi nedir?", "01.08.2026"),
            ("kira_17_q2", "Kira sözleşmesi süresi ne kadardır?", "2 yıl"),
            ("kira_17_q3", "Aylık net kira bedeli nedir?", "22.000 TL"),
            ("kira_17_q4", "Depozito tutarı ne kadardır?", "44.000 TL"),
            ("kira_17_q5", "Alt kiralama yasağı var mıdır?", "taşınmazı üçüncü kişilere alt kiraya veremez"),
            ("kira_17_q6", "Yetkili mahkeme neresidir?", "Gaziantep Mahkemeleri"),
        ],
    ),
    (
        "kira_doc_18",
        "Tarım Arazisi ve Sera Kira Sözleşmesi - Mersin",
        (
            "Mersin Tarsus ilçesindeki 8 dönümlük modern sera alanı, [TARAF_KV_18] ile [SIRKET_KR_18] arasında "
            "tarımsal üretim amacıyla 01.03.2026 tarihinde başlamak üzere 5 yıl süreyle kiralanmıştır. Yıllık "
            "kira bedeli 360.000 TL olup iki eşit taksitte Mart ve Eylül aylarının 15. günü ödenir. Depozito "
            "bedeli 120.000 TL'dir. Erken fesih için en az 90 gün önce noter ihtarnamesi gönderilmelidir. "
            "Ödemelerin gecikmesi halinde aylık %4 gecikme faizi uygulanır. Mersin Tarsus Mahkemeleri yetkilidir."
        ),
        [
            ("kira_18_q1", "Kiralanan arazinin kullanım amacı nedir?", "tarımsal üretim"),
            ("kira_18_q2", "Kira sözleşmesi kaç yıl sürelidir?", "5 yıl"),
            ("kira_18_q3", "Yıllık kira bedeli ne kadardır?", "360.000 TL"),
            ("kira_18_q4", "Depozito bedeli kaç TL'dir?", "120.000 TL"),
            ("kira_18_q5", "Erken fesih bildirim süresi kaç gündür?", "90 gün"),
            ("kira_18_q6", "Uyuşmazlıklarda yetkili mahkeme neresidir?", "Mersin Tarsus Mahkemeleri"),
        ],
    ),
    # ------------------------------------------------------------------
    # GİZLİLİK SÖZLEŞMELERİ / NDA (18 farklı anonimleştirilmiş sözleşme)
    # ------------------------------------------------------------------
    (
        "nda_doc_01",
        "Gizlilik Sözleşmesi (NDA) - Yazılım İş Birliği",
        (
            "İşbu Gizlilik Sözleşmesi [SIRKET_A_01] ile [SIRKET_B_01] arasında 10.02.2026 tarihinde akdedilmiştir. "
            "Taraflar arasında paylaşılan kaynak kodlar, yazılım mimarisi, müşteri listeleri ve ticari sırlar "
            "Gizli Bilgi kapsamındadır. Kamuya mal olmuş bilgiler ile mahkeme kararı gereği açıklanması gereken "
            "veriler gizlilik istisnasıdır. Gizlilik yükümlülüğü sözleşmenin sona ermesinden itibaren 3 yıl "
            "süreyle devam eder. Sözleşme bitiminde tüm kopyalar 15 gün içinde iade veya imha edilecektir. "
            "İhlal halinde 150.000 TL cezai şart uygulanacaktır. İşbu sözleşme Türk Hukukuna tabi olup "
            "uyuşmazlıklarda İstanbul Çağlayan Mahkemeleri yetkilidir."
        ),
        [
            ("nda_01_q1", "Sözleşme hangi tarihte yürürlüğe girmektedir?", "10.02.2026"),
            ("nda_01_q2", "Gizli bilgi tanımı neleri kapsamaktadır?", "kaynak kodlar, yazılım mimarisi, müşteri listeleri ve ticari sırlar"),
            ("nda_01_q3", "Hangi bilgiler gizlilik yükümlülüğünün istisnasıdır?", "Kamuya mal olmuş bilgiler ile mahkeme kararı gereği açıklanması gereken veriler"),
            ("nda_01_q4", "Gizlilik yükümlülüğü sözleşme bitiminden sonra kaç yıl devam eder?", "3 yıl"),
            ("nda_01_q5", "Gizli belgeler kaç gün içinde iade veya imha edilmelidir?", "15 gün"),
            ("nda_01_q6", "Gizlilik ihlali halinde uygulanacak cezai şart tutarı nedir?", "150.000 TL"),
        ],
    ),
    (
        "nda_doc_02",
        "Gizlilik Sözleşmesi (NDA) - Riskli Tek Taraflı",
        (
            "İşbu sözleşme [SIRKET_A_02] ile [SIRKET_B_02] arasında 01.04.2026 tarihinde imzalanmıştır. "
            "Paylaşılan tüm teknik veriler gizli bilgi sayılır. Bilgi Veren hiçbir gerekçe göstermeksizin tek "
            "taraflı olarak bilgi paylaşımını durdurabilir ve paylaşılan geliştirme sonuçları üzerindeki tüm "
            "fikri mülkiyet hakları devredilmiş sayılır. Bilgi Alan gizli bilgileri süresiz olarak korumakla "
            "yükümlüdür ve kusuru bulunmasa dahi sınırsız tazmin sorumluluğu taşır. İhlal durumunda 250.000 TL "
            "cezai şart uygulanacaktır. Uyuşmazlıklarda ISTAC Tahkim Merkezi yetkilidir."
        ),
        [
            ("nda_02_q1", "Sözleşme hangi tarihte imzalanmıştır?", "01.04.2026"),
            ("nda_02_q2", "Fikri mülkiyet hakları konusunda nasıl bir düzenleme vardır?", "tüm fikri mülkiyet hakları devredilmiş sayılır"),
            ("nda_02_q3", "Gizlilik yükümlülüğü ne kadar süre devam eder?", "süresiz"),
            ("nda_02_q4", "Tazminat sorumluluğunun sınırı nedir?", "sınırsız tazmin sorumluluğu"),
            ("nda_02_q5", "Cezai şart tutarı ne kadardır?", "250.000 TL"),
            ("nda_02_q6", "Uyuşmazlıklarda yetkili merci neresidir?", "ISTAC Tahkim Merkezi"),
        ],
    ),
    (
        "nda_doc_03",
        "Karşılıklı Gizlilik Sözleşmesi - Yatırımcı Görüşmesi",
        (
            "Yatırımcı [FON_03] ile Girişim [SIRKET_03] arasında 20.01.2026 tarihinde karşılıklı gizlilik "
            "sözleşmesi imzalanmıştır. Finansal tablolar, büyüme projeksiyonları, değerleme raporları ve ürün "
            "yol haritası Gizli Bilgi sayılır. Bilgi Alan, gizli bilgileri yazılı onay olmaksızın üçüncü kişilere "
            "paylaşamaz. Gizlilik süresi sözleşme bitiminden sonra 5 yıl olarak belirlenmiştir. İade veya imha "
            "süresi 10 gün olup tarafların mevcut fikri mülkiyet hakları kendilerinde saklı kalır. İhlal halinde "
            "500.000 TL cezai şart ödenir. Sözleşme Türk Hukukuna tabidir ve Ankara Mahkemeleri yetkilidir."
        ),
        [
            ("nda_03_q1", "Sözleşme hangi tarihte imzalanmıştır?", "20.01.2026"),
            ("nda_03_q2", "Gizli bilgi neleri içerir?", "Finansal tablolar, büyüme projeksiyonları, değerleme raporları ve ürün yol haritası"),
            ("nda_03_q3", "Gizlilik süresi kaç yıldır?", "5 yıl"),
            ("nda_03_q4", "Belgelerin iade veya imha süresi kaç gündür?", "10 gün"),
            ("nda_03_q5", "Cezai şart tutarı nedir?", "500.000 TL"),
            ("nda_03_q6", "Uyuşmazlıklarda yetkili mahkeme neresidir?", "Ankara Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_04",
        "Tedarikçi Gizlilik Sözleşmesi - Otomotiv Yan Sanayi",
        (
            "Ana Sanayi [SIRKET_A_04] ile Tedarikçi [SIRKET_B_04] arasında 05.03.2026 tarihinde yürürlüğe giren "
            "işbu sözleşme kapsamındaki CAD çizimleri, kalıp tasarımları, üretim reçeteleri ve birim maliyet "
            "tabloları Gizli Bilgi olarak tanımlanır. Tedarikçi, gizli bilgileri yalnızca teklif hazırlama ve "
            "üretim amacıyla kullanabilir, alt yüklenicilere yazılı izin olmadan aktaramaz. Gizlilik yükümlülüğü "
            "7 yıl süreyle geçerlidir. Sözleşme feshinde 14 gün içinde tüm dijital ve basılı kopyalar imha "
            "edilecektir. İhlal halinde 750.000 TL cezai şart ödenir. Bursa Mahkemeleri yetkilidir."
        ),
        [
            ("nda_04_q1", "Sözleşme yürürlük tarihi nedir?", "05.03.2026"),
            ("nda_04_q2", "Gizli bilgi tanımına neler dahildir?", "CAD çizimleri, kalıp tasarımları, üretim reçeteleri ve birim maliyet tabloları"),
            ("nda_04_q3", "Gizlilik yükümlülüğü kaç yıl geçerlidir?", "7 yıl"),
            ("nda_04_q4", "Kopyalar kaç gün içinde imha edilecektir?", "14 gün"),
            ("nda_04_q5", "Gizlilik ihlalinde cezai şart tutarı nedir?", "750.000 TL"),
            ("nda_04_q6", "Yetkili mahkeme neresidir?", "Bursa Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_05",
        "Danışmanlık Gizlilik Sözleşmesi - Hukuk ve Finans",
        (
            "Müşteri [SIRKET_A_05] ile Danışman [DANISMAN_05] arasında 12.05.2026 tarihinde imzalanan gizlilik "
            "taahhütnamesi gereğince vergi kayıtları, denetim raporları ve personel ücret listeleri Gizli Bilgi "
            "niteliğindedir. Danışmanın sözleşme öncesinde hukuka uygun biçimde bildiği veriler gizlilik "
            "istisnasıdır. Gizlilik yükümlülüğü danışmanlık ilişkisinin bitiminden itibaren 4 yıl devam eder. "
            "Taraflar 30 gün önceden yazılı bildirimle sözleşmeyi feshedebilir. İhlal durumunda 100.000 TL "
            "cezai şart uygulanır. Türk Hukuku uygulanır ve İzmir Mahkemeleri yetkilidir."
        ),
        [
            ("nda_05_q1", "Sözleşme hangi tarihte imzalanmıştır?", "12.05.2026"),
            ("nda_05_q2", "Gizlilik yükümlülüğünün istisnası nedir?", "sözleşme öncesinde hukuka uygun biçimde bildiği veriler"),
            ("nda_05_q3", "Gizlilik yükümlülüğü kaç yıl devam eder?", "4 yıl"),
            ("nda_05_q4", "Fesih bildirim süresi kaç gündür?", "30 gün"),
            ("nda_05_q5", "İhlal halinde cezai şart tutarı nedir?", "100.000 TL"),
            ("nda_05_q6", "Sözleşmede uygulanacak hukuk hangisidir?", "Türk Hukuku"),
        ],
    ),
    (
        "nda_doc_06",
        "Yapay Zeka Veri Paylaşımı NDA - Sağlık Teknolojileri",
        (
            "Araştırma Merkezi [KURUM_A_06] ile Teknoloji Firması [SIRKET_B_06] arasında 18.06.2026 tarihinde "
            "akdedilen sözleşmede anonimleştirilmiş medikal veri setleri, model ağırlıkları ve eğitim protokolleri "
            "Gizli Bilgi sayılır. Bilgi Alan, verileri üçüncü taraf bulut servislerine aktaramaz. Gizlilik "
            "süresi 5 yıl olup fesih halinde tüm veri kopyaları 7 gün içinde güvenli şekilde silinecektir. "
            "Fikri mülkiyet hakları her iki tarafın kendi katkısı oranında saklı kalır. İhlal halinde 400.000 TL "
            "cezai şart ödenir. Uyuşmazlıklarda İstanbul Anadolu Mahkemeleri yetkilidir."
        ),
        [
            ("nda_06_q1", "Sözleşme hangi tarihte akdedilmiştir?", "18.06.2026"),
            ("nda_06_q2", "Gizli bilgi kapsamındaki unsurlar nelerdir?", "anonimleştirilmiş medikal veri setleri, model ağırlıkları ve eğitim protokolleri"),
            ("nda_06_q3", "Gizlilik süresi ne kadardır?", "5 yıl"),
            ("nda_06_q4", "Veri kopyaları kaç gün içinde silinecektir?", "7 gün"),
            ("nda_06_q5", "İhlal cezai şart tutarı nedir?", "400.000 TL"),
            ("nda_06_q6", "Yetkili mahkeme neresidir?", "İstanbul Anadolu Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_07",
        "Şirket Birleşme ve Devralma (M&A) NDA",
        (
            "Satıcı [HOLDING_A_07] ile Alıcı Adayı [YATIRIM_B_07] arasında 01.07.2026 tarihinde imzalanan işbu "
            "sözleşme, veri odasında (data room) paylaşılan ticari sözleşmeler, borç-alacak listeleri ve marka "
            "değerlemelerini kapsar. Kamu otoritelerinin bağlayıcı emriyle yapılan açıklamalar istisnadır. "
            "Gizlilik yükümlülüğü 5 yıl süreyle bağlayıcıdır. Görüşmelerin sonlanması halinde tüm belgeler "
            "10 gün içinde iade edilir. Gizlilik ihlali halinde 1.000.000 TL cezai şart ödenir. Uyuşmazlıklarda "
            "ISTAC Tahkim Merkezi münhasıran yetkilidir."
        ),
        [
            ("nda_07_q1", "Sözleşme ne zaman imzalanmıştır?", "01.07.2026"),
            ("nda_07_q2", "Hangi açıklamalar gizlilik istisnasıdır?", "Kamu otoritelerinin bağlayıcı emriyle yapılan açıklamalar"),
            ("nda_07_q3", "Gizlilik yükümlülüğü kaç yıl bağlayıcıdır?", "5 yıl"),
            ("nda_07_q4", "Belgeler kaç gün içinde iade edilir?", "10 gün"),
            ("nda_07_q5", "Gizlilik ihlali cezai şartı ne kadardır?", "1.000.000 TL"),
            ("nda_07_q6", "Yetkili uyuşmazlık çözüm mercii neresidir?", "ISTAC Tahkim Merkezi"),
        ],
    ),
    (
        "nda_doc_08",
        "Serbest Yazılımcı (Freelancer) Gizlilik Sözleşmesi",
        (
            "İşveren [SIRKET_A_08] ile Yüklenici [TARAF_B_08] arasında 25.02.2026 tarihinde yürürlüğe giren "
            "sözleşme kapsamında API anahtarları, veritabanı şemaları ve uygulama kaynak kodları Gizli Bilgi "
            "kabul edilir. Yüklenici gizli bilgileri proje bitiminden itibaren 2 yıl boyunca saklı tutacaktır. "
            "Proje tesliminden sonra en geç 5 gün içinde yerel bilgisayardaki tüm kopyalar silinecektir. "
            "Yüklenicinin fesih bildirim süresi 15 gün olarak kararlaştırılmıştır. İhlal halinde 75.000 TL "
            "cezai şart uygulanır. İstanbul Çağlayan Mahkemeleri yetkilidir."
        ),
        [
            ("nda_08_q1", "Sözleşme yürürlük tarihi nedir?", "25.02.2026"),
            ("nda_08_q2", "Gizli bilgi neleri kapsamaktadır?", "API anahtarları, veritabanı şemaları ve uygulama kaynak kodları"),
            ("nda_08_q3", "Gizlilik yükümlülüğü kaç yıl sürer?", "2 yıl"),
            ("nda_08_q4", "Yerel kopyalar kaç gün içinde silinecektir?", "5 gün"),
            ("nda_08_q5", "Fesih bildirim süresi kaç gündür?", "15 gün"),
            ("nda_08_q6", "Cezai şart tutarı nedir?", "75.000 TL"),
        ],
    ),
    (
        "nda_doc_09",
        "Üniversite-Sanayi Ar-Ge İş Birliği NDA",
        (
            "[UNIVERSITE_09] ile [SANAYI_09] arasında 14.09.2026 tarihinde imzalanan işbu gizlilik sözleşmesi "
            "TÜBİTAK destekli proje kapsamındaki laboratuvar deney sonuçları, patent taslakları ve prototip "
            "çizimlerini koruma altına alır. Bilimsel yayın onayı alınan akademik makaleler istisna kapsamındadır. "
            "Gizlilik yükümlülüğü proje kapanışından sonra 4 yıl geçerlidir. İade ve imha süresi 20 gün olarak "
            "belirlenmiştir. İhlal halinde 200.000 TL cezai şart ödenir. Türk Hukuku geçerli olup Ankara "
            "Mahkemeleri yetkilidir."
        ),
        [
            ("nda_09_q1", "Sözleşme hangi tarihte imzalanmıştır?", "14.09.2026"),
            ("nda_09_q2", "Hangi içerikler gizlilik istisnası kapsamındadır?", "Bilimsel yayın onayı alınan akademik makaleler"),
            ("nda_09_q3", "Gizlilik yükümlülüğü kaç yıl geçerlidir?", "4 yıl"),
            ("nda_09_q4", "İade ve imha süresi kaç gündür?", "20 gün"),
            ("nda_09_q5", "İhlal halinde uygulanacak cezai şart nedir?", "200.000 TL"),
            ("nda_09_q6", "Yetkili mahkeme neresidir?", "Ankara Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_10",
        "E-Ticaret Pazarlama Ajansı Gizlilik Sözleşmesi",
        (
            "Marka [SIRKET_A_10] ile Ajans [AJANS_B_10] arasında 03.04.2026 tarihinde imzalanan sözleşmede "
            "reklam bütçeleri, müşteri segmentasyonu, satış dönüşüm oranları ve kampanya stratejileri Gizli Bilgi "
            "olarak kabul edilir. Ajans bu bilgileri rakip firmalarla paylaşamaz. Gizlilik süresi sözleşme "
            "bitiminden itibaren 2 yıl devam eder. Sözleşme sona erdiğinde erişim yetkileri ve dosyalar 7 gün "
            "içinde teslim veya imha edilir. İhlal halinde 120.000 TL cezai şart uygulanır. Uyuşmazlıklarda "
            "İstanbul Anadolu Mahkemeleri yetkilidir."
        ),
        [
            ("nda_10_q1", "Sözleşme imza tarihi nedir?", "03.04.2026"),
            ("nda_10_q2", "Gizli bilgi kapsamındaki veriler nelerdir?", "reklam bütçeleri, müşteri segmentasyonu, satış dönüşüm oranları ve kampanya stratejileri"),
            ("nda_10_q3", "Gizlilik süresi kaç yıldır?", "2 yıl"),
            ("nda_10_q4", "Dosyalar kaç gün içinde teslim veya imha edilir?", "7 gün"),
            ("nda_10_q5", "Cezai şart miktarı nedir?", "120.000 TL"),
            ("nda_10_q6", "Yetkili mahkeme hangisidir?", "İstanbul Anadolu Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_11",
        "İnsan Kaynakları ve Çalışan Gizlilik Sözleşmesi",
        (
            "İşveren [SIRKET_A_11] ile Çalışan [TARAF_B_11] arasında 01.08.2026 tarihinde akdedilen işbu gizlilik "
            "eki uyarınca müşteri portföyü, fiyatlandırma algoritmaları ve şirket içi operasyonel kılavuzlar "
            "Gizli Bilgi sayılır. Çalışanın işten ayrılması halinde gizlilik yükümlülüğü 3 yıl süreyle devam eder. "
            "İş akdinin sona ermesiyle birlikte tüm kurumsal belgeler 3 gün içinde teslim edilmelidir. "
            "İhlal durumunda 90.000 TL cezai şart uygulanacaktır. Uyuşmazlıklarda Kocaeli Mahkemeleri yetkilidir."
        ),
        [
            ("nda_11_q1", "Sözleşme hangi tarihte akdedilmiştir?", "01.08.2026"),
            ("nda_11_q2", "Gizli bilgi olarak sayılan unsurlar nelerdir?", "müşteri portföyü, fiyatlandırma algoritmaları ve şirket içi operasyonel kılavuzlar"),
            ("nda_11_q3", "İşten ayrılma sonrası gizlilik kaç yıl devam eder?", "3 yıl"),
            ("nda_11_q4", "Kurumsal belgeler kaç gün içinde teslim edilmelidir?", "3 gün"),
            ("nda_11_q5", "İhlal cezai şart tutarı nedir?", "90.000 TL"),
            ("nda_11_q6", "Yetkili mahkeme neresidir?", "Kocaeli Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_12",
        "Savunma ve Havacılık Alt Yüklenici NDA",
        (
            "Ana Yüklenici [SIRKET_A_12] ile Alt Yüklenici [SIRKET_B_12] arasında 15.10.2026 tarihinde imzalanan "
            "sözleşme kapsamında teknik şartnameler, test verileri, elektronik devre şemaları ve yazılım kodları "
            "Gizli Bilgi olarak korunur. Gizlilik yükümlülüğü sözleşme bitiminden sonra 10 yıl boyunca geçerlidir. "
            "Sözleşme feshinde tüm materyaller 5 gün içinde tutanakla iade edilir. Gizlilik ihlali halinde "
            "2.000.000 TL cezai şart tahsil edilir. Türk Hukuku uygulanır ve Ankara Mahkemeleri münhasıran yetkilidir."
        ),
        [
            ("nda_12_q1", "Sözleşme imza tarihi nedir?", "15.10.2026"),
            ("nda_12_q2", "Gizlilik yükümlülüğü kaç yıl geçerlidir?", "10 yıl"),
            ("nda_12_q3", "Materyaller kaç gün içinde iade edilir?", "5 gün"),
            ("nda_12_q4", "Cezai şart tutarı ne kadardır?", "2.000.000 TL"),
            ("nda_12_q5", "Uygulanacak hukuk hangisidir?", "Türk Hukuku"),
            ("nda_12_q6", "Yetkili mahkeme neresidir?", "Ankara Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_13",
        "SaaS Müşteri Veri Gizliliği Sözleşmesi",
        (
            "Hizmet Sağlayıcı [SIRKET_A_13] ile Kurumsal Müşteri [SIRKET_B_13] arasında 02.11.2026 tarihinde "
            "yürürlüğe giren sözleşmede bulut sistemine yüklenen finansal kayıtlar, kullanıcı verileri ve işlem "
            "logları Gizli Bilgi kapsamındadır. Yasal düzenleyici kurumların yazılı talepleri istisnadır. "
            "Gizlilik süresi sözleşme bitiminden itibaren 3 yıl olup fesih bildirim süresi 30 gün olarak "
            "kararlaştırılmıştır. Fesih sonrasında müşteri verileri 15 gün içinde kalıcı olarak imha edilir. "
            "İhlal halinde 300.000 TL cezai şart ödenir. İstanbul Çağlayan Mahkemeleri yetkilidir."
        ),
        [
            ("nda_13_q1", "Sözleşme ne zaman yürürlüğe girmektedir?", "02.11.2026"),
            ("nda_13_q2", "Gizlilik istisnası nedir?", "Yasal düzenleyici kurumların yazılı talepleri"),
            ("nda_13_q3", "Fesih bildirim süresi kaç gündür?", "30 gün"),
            ("nda_13_q4", "Müşteri verileri kaç gün içinde imha edilir?", "15 gün"),
            ("nda_13_q5", "Cezai şart tutarı nedir?", "300.000 TL"),
            ("nda_13_q6", "Yetkili mahkeme hangisidir?", "İstanbul Çağlayan Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_14",
        "Uluslararası Distribütörlük NDA - Yabancı Hukuk Riskli",
        (
            "Üretici [SIRKET_A_14] ile Distribütör [SIRKET_B_14] arasında 22.07.2026 tarihinde imzalanan işbu "
            "gizlilik sözleşmesi bayilik fiyat listeleri, tedarikçi sözleşmeleri ve bölgesel satış hedeflerini "
            "kapsar. Distribütör gizli bilgileri yazılı izin almadan üçüncü kişilere aktaramaz. Gizlilik "
            "yükümlülüğü 5 yıl devam eder ve sözleşme bitiminde belgeler 30 gün içinde iade edilir. İhlal "
            "durumunda 350.000 TL cezai şart uygulanır. Sözleşmeye yabancı hukuk uygulanacak olup uyuşmazlıklarda "
            "ICC Tahkim Merkezi yetkilidir."
        ),
        [
            ("nda_14_q1", "Sözleşme hangi tarihte imzalanmıştır?", "22.07.2026"),
            ("nda_14_q2", "Gizlilik yükümlülüğü kaç yıl devam eder?", "5 yıl"),
            ("nda_14_q3", "Belgeler kaç gün içinde iade edilir?", "30 gün"),
            ("nda_14_q4", "Cezai şart tutarı nedir?", "350.000 TL"),
            ("nda_14_q5", "Sözleşmede uygulanacak hukuk hangisidir?", "yabancı hukuk"),
            ("nda_14_q6", "Yetkili tahkim mercii neresidir?", "ICC Tahkim Merkezi"),
        ],
    ),
    (
        "nda_doc_15",
        "Mimarlık ve İnşaat Projesi Gizlilik Sözleşmesi",
        (
            "Proje Sahibi [SIRKET_A_15] ile Mimarlık Ofisi [OFIS_B_15] arasında 08.05.2026 tarihinde akdedilen "
            "sözleşmede avan projeler, statik hesaplamalar, ihale keşif bedelleri ve arsa geliştirme planları "
            "Gizli Bilgi sayılır. Kamuya açık imar planları gizlilik istisnasıdır. Gizlilik yükümlülüğü proje "
            "tamamlandıktan sonra 3 yıl sürer. Proje iptali halinde tüm çizimler 10 gün içinde iade edilir. "
            "İhlal halinde 180.000 TL cezai şart ödenir. Uyuşmazlıklarda Antalya Mahkemeleri yetkilidir."
        ),
        [
            ("nda_15_q1", "Sözleşme hangi tarihte akdedilmiştir?", "08.05.2026"),
            ("nda_15_q2", "Gizli bilgi tanımı neleri kapsar?", "avan projeler, statik hesaplamalar, ihale keşif bedelleri ve arsa geliştirme planları"),
            ("nda_15_q3", "Hangi bilgiler gizlilik istisnasıdır?", "Kamuya açık imar planları"),
            ("nda_15_q4", "Gizlilik yükümlülüğü kaç yıl sürer?", "3 yıl"),
            ("nda_15_q5", "Çizimler kaç gün içinde iade edilir?", "10 gün"),
            ("nda_15_q6", "Yetkili mahkeme neresidir?", "Antalya Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_16",
        "Fintech Ödeme Sistemleri Entegrasyon NDA",
        (
            "Ödeme Kuruluşu [FINTECH_A_16] ile Üye İşyeri [SIRKET_B_16] arasında 19.03.2026 tarihinde imzalanan "
            "sözleşmede entegrasyon dokümanları, güvenlik sertifikaları, komisyon oranları ve işlem hacmi "
            "istatistikleri Gizli Bilgi kabul edilir. Gizlilik süresi sözleşme bitiminden itibaren 5 yıl boyunca "
            "devam eder. Fesih halinde taraflar 15 gün önceden bildirim yapar ve tüm dokümanlar 10 gün içinde "
            "imha edilir. İhlal halinde 500.000 TL cezai şart uygulanır. İstanbul Çağlayan Mahkemeleri yetkilidir."
        ),
        [
            ("nda_16_q1", "Sözleşme hangi tarihte imzalanmıştır?", "19.03.2026"),
            ("nda_16_q2", "Gizlilik süresi ne kadardır?", "5 yıl"),
            ("nda_16_q3", "Fesih bildirim süresi kaç gündür?", "15 gün"),
            ("nda_16_q4", "Dokümanlar kaç gün içinde imha edilir?", "10 gün"),
            ("nda_16_q5", "İhlal halinde cezai şart tutarı nedir?", "500.000 TL"),
            ("nda_16_q6", "Yetkili mahkeme hangisidir?", "İstanbul Çağlayan Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_17",
        "İlaç ve Biyoteknoloji Klinik Araştırma NDA",
        (
            "Sponsor [SIRKET_A_17] ile Araştırma Kuruluşu [KURUM_B_17] arasında 11.09.2026 tarihinde yürürlüğe "
            "giren sözleşmede formülasyon verileri, klinik deney protokolleri ve biyoeşdeğerlik raporları Gizli "
            "Bilgi kapsamındadır. Sağlık Bakanlığının zorunlu bildirim talepleri istisnadır. Gizlilik yükümlülüğü "
            "8 yıl süreyle geçerlidir. Sözleşme sona erdiğinde tüm örnekler ve kayıtlar 14 gün içinde iade veya "
            "imha edilir. İhlal halinde 900.000 TL cezai şart uygulanır. İzmir Mahkemeleri yetkilidir."
        ),
        [
            ("nda_17_q1", "Sözleşme yürürlük tarihi nedir?", "11.09.2026"),
            ("nda_17_q2", "Gizlilik istisnası nedir?", "Sağlık Bakanlığının zorunlu bildirim talepleri"),
            ("nda_17_q3", "Gizlilik yükümlülüğü kaç yıl geçerlidir?", "8 yıl"),
            ("nda_17_q4", "Kayıtlar kaç gün içinde iade veya imha edilir?", "14 gün"),
            ("nda_17_q5", "Cezai şart tutarı ne kadardır?", "900.000 TL"),
            ("nda_17_q6", "Yetkili mahkeme neresidir?", "İzmir Mahkemeleri"),
        ],
    ),
    (
        "nda_doc_18",
        "Medya ve Yapım Şirketi Senaryo Gizlilik Sözleşmesi",
        (
            "Yapım Şirketi [YAPIM_A_18] ile Senarist [TARAF_B_18] arasında 28.08.2026 tarihinde imzalanan işbu "
            "sözleşmede dizi senaryoları, karakter öyküleri, oyuncu kadrosu ve yayın bütçesi Gizli Bilgi olarak "
            "tanımlanır. Yapım yayına girdikten sonra kamuoyuna duyurulan tanıtım bilgileri istisnadır. Gizlilik "
            "yükümlülüğü 3 yıl devam eder. Sözleşme bitiminde taslak metinler 7 gün içinde teslim edilir. Fikri "
            "mülkiyet hakları ayrıca düzenlenecek eser sözleşmesine tabidir. İhlal halinde 160.000 TL cezai şart "
            "ödenir. İstanbul Anadolu Mahkemeleri yetkilidir."
        ),
        [
            ("nda_18_q1", "Sözleşme hangi tarihte imzalanmıştır?", "28.08.2026"),
            ("nda_18_q2", "Gizli bilgi tanımı neleri kapsamaktadır?", "dizi senaryoları, karakter öyküleri, oyuncu kadrosu ve yayın bütçesi"),
            ("nda_18_q3", "Hangi bilgiler gizlilik istisnasıdır?", "kamuoyuna duyurulan tanıtım bilgileri"),
            ("nda_18_q4", "Gizlilik yükümlülüğü kaç yıl devam eder?", "3 yıl"),
            ("nda_18_q5", "Taslak metinler kaç gün içinde teslim edilir?", "7 gün"),
            ("nda_18_q6", "Cezai şart tutarı nedir?", "160.000 TL"),
        ],
    ),
]


# ----------------------------------------------------------------------
# UZUN ÇOK MADDELİ SÖZLEŞMELER (>512 BERTurk token — sliding window testi)
# ----------------------------------------------------------------------
def _build_long_kira_specs() -> List[ContractQASpec]:
    """6 adet >550 token'lık çok maddeli Kira sözleşmesi üretir."""
    variants = [
        (
            "kira_long_01",
            "Uzun Konut Kira Sözleşmesi - Üsküdar Çok Maddeli",
            "[TARAF_KV_L01]",
            "[TARAF_KR_L01]",
            "İstanbul ili Üsküdar ilçesi Altunizade mahallesindeki 4+1 bahçe katı daire",
            "aile konutu",
            "38.000 TL",
            "her ayın en geç 5. günü",
            "76.000 TL",
            "01.02.2026",
            "2 yıl",
            "30 gün",
            "aylık %3,5 gecikme faizi",
            "İstanbul Anadolu Mahkemeleri ve İcra Daireleri",
        ),
        (
            "kira_long_02",
            "Uzun İşyeri Kira Sözleşmesi - Levent Ticari Plazası",
            "[SIRKET_KV_L02]",
            "[SIRKET_KR_L02]",
            "İstanbul ili Beşiktaş ilçesi Levent bölgesindeki 320 m2 ticari ofis katı",
            "hukuk ve danışmanlık bürosu",
            "185.000 TL",
            "her ayın ilk 3 iş günü içinde",
            "555.000 TL",
            "15.03.2026",
            "5 yıl",
            "90 gün",
            "aylık %4 gecikme faizi",
            "İstanbul Çağlayan Mahkemeleri ve İcra Daireleri",
        ),
        (
            "kira_long_03",
            "Uzun Konut Kira Sözleşmesi - Çayyolu Site İçi",
            "[TARAF_KV_L03]",
            "[TARAF_KR_L03]",
            "Ankara ili Çankaya ilçesi Çayyolu bölgesindeki 3+1 güvenlikli site dairesi",
            "mesken",
            "29.500 TL",
            "her ayın en geç 10. günü",
            "59.000 TL",
            "01.05.2026",
            "1 yıl",
            "45 gün",
            "günlük binde iki gecikme cezası",
            "Ankara Mahkemeleri ve İcra Müdürlükleri",
        ),
        (
            "kira_long_04",
            "Uzun Lojistik Depo Kira Sözleşmesi - Tuzla OSB",
            "[SIRKET_KV_L04]",
            "[SIRKET_KR_L04]",
            "İstanbul ili Tuzla Organize Sanayi Bölgesindeki 2.400 m2 yüksek tavanlı depo",
            "soğuk zincir depolama ve dağıtım merkezi",
            "310.000 TL",
            "her ayın 1. iş günü",
            "620.000 TL",
            "01.07.2026",
            "4 yıl",
            "60 gün",
            "aylık %5 gecikme faizi",
            "İstanbul Anadolu Mahkemeleri",
        ),
        (
            "kira_long_05",
            "Uzun Mağaza Kira Sözleşmesi - Bornova AVM",
            "[SIRKET_KV_L05]",
            "[SIRKET_KR_L05]",
            "İzmir ili Bornova ilçesindeki alışveriş merkezinin zemin katındaki 210 m2 mağaza",
            "hazır giyim perakende mağazası",
            "140.000 TL",
            "her ayın en geç 7. günü",
            "280.000 TL",
            "01.09.2026",
            "3 yıl",
            "60 gün",
            "aylık %2,5 gecikme faizi",
            "İzmir Mahkemeleri ve İcra Daireleri",
        ),
        (
            "kira_long_06",
            "Uzun Ofis Kira Sözleşmesi - Osmangazi İş Merkezi",
            "[TARAF_KV_L06]",
            "[SIRKET_KR_L06]",
            "Bursa ili Osmangazi ilçesindeki modern iş merkezinin 5. katındaki 160 m2 ofis",
            "mimarlık ve mühendislik stüdyosu",
            "54.000 TL",
            "her ayın en geç 4. günü",
            "108.000 TL",
            "15.10.2026",
            "2 yıl",
            "30 gün",
            "aylık %3 gecikme faizi",
            "Bursa Mahkemeleri ve İcra Daireleri",
        ),
    ]

    specs: List[ContractQASpec] = []
    for (
        doc_id, title, kv, kr, desc, purpose, rent, pay_day,
        deposit, start_date, duration, notice, penalty, court
    ) in variants:
        context = (
            f"MADDE 1 - TARAFLAR VE TANIMLAR: İşbu kira sözleşmesi, bir tarafta malik ve kiraya veren sıfatıyla "
            f"{kv} ile diğer tarafta kiracı sıfatıyla {kr} arasında aşağıda belirtilen hüküm ve şartlar dahilinde "
            f"karşılıklı rıza ile düzenlenmiş ve imzalanmıştır. Taraflar sözleşmede belirtilen tebligat adreslerinin "
            f"yasal ikametgahları olduğunu ve adres değişikliklerini en geç yedi iş günü içinde noter kanalıyla "
            f"bildirmedikleri takdirde mevcut adreslere yapılan tebligatların geçerli sayılacağını beyan ederler.\n"
            f"MADDE 2 - KİRALANAN TAŞINMAZIN NİTELİĞİ VE KULLANIM AMACI: {desc}, münhasıran {purpose} olarak "
            f"kullanılmak üzere teslim edilmiştir. Kiracı taşınmazı sözleşmede yazılı kullanım amacı dışında başka "
            f"bir ticari veya sınai faaliyet için kullanamaz, taşınmazın taşıyıcı sistemine zarar verecek herhangi "
            f"bir esaslı tadilat veya mimari değişiklik yapamaz. Boya, badana ve rutin bakım haricindeki tüm yapısal "
            f"düzenlemeler için malikin önceden yazılı muvafakati alınması zorunludur.\n"
            f"MADDE 3 - KİRA BEDELİ VE ÖDEME KOŞULLARI: Aylık net kira bedeli {rent} olarak kararlaştırılmıştır. "
            f"Kira ödemeleri {pay_day} mesai bitimine kadar Kiraya Veren'in bildirdiği banka hesabına eksiksiz "
            f"havale veya EFT yoluyla yapılacaktır. Elektrik, su, doğalgaz, apartman veya site yönetim aidatı, "
            f"çevre temizlik vergisi ve abonelik açma kapama masrafları kullanım dönemi boyunca tamamen Kiracı "
            f"tarafından karşılanacaktır. Ödeme makbuzları talep halinde elektronik ortamda paylaşılacaktır.\n"
            f"MADDE 4 - KİRA ARTIŞ ORANI VE GÜVENCE BEDELİ: Taraflar, yenilenecek kira dönemlerinde kira bedelinin "
            f"TÜİK tarafından ilan edilen TÜFE on iki aylık ortalamalara göre değişim oranını aşmamak kaydıyla "
            f"artırılacağını kabul ederler. Kiracı, sözleşmeden doğabilecek hasar ve ödenmemiş yan giderlere "
            f"karşılık olmak üzere imza sırasında {deposit} tutarında güvence bedelini vadeli mevduat hesabına "
            f"yatıracaktır. Taşınmazın sözleşme sonunda olağan yıpranma dışında hasarsız teslim edilmesi ve tüm "
            f"abonelik borçlarının kapatılması üzerine güvence bedeli yasal mevzuat çerçevesinde iade edilir.\n"
            f"MADDE 5 - DEMİRBAŞ, BAKIM VE DEVİR YASAĞI: Taşınmaz içindeki kombi, klima, ankastre cihazlar, "
            f"aydınlatma armatürleri ve kapı kilitleri çalışır vaziyette teslim tutanağı ile devredilmiştir. "
            f"Kiracı, kiralanan taşınmazı kısmen veya tamamen üçüncü kişilere alt kiraya veremez, kullanım hakkını "
            f"devredemez ve ortak alamaz. Taşınmazın tahliyesi sırasında tüm anahtarlar ve giriş kartları eksiksiz "
            f"biçimde tutanak karşılığında iade edilecektir.\n"
            f"MADDE 6 - SÜRE, FESİH VE GECİKME HÜKÜMLERİ: İşbu sözleşme {start_date} tarihinde yürürlüğe girmek "
            f"üzere {duration} süre ile geçerlidir. Taraflardan biri sözleşmeyi dönem sonunda yenilemek istemezse "
            f"bitim tarihinden en az {notice} önce yazılı ihtar göndermek zorundadır. Kira bedelinin kararlaştırılan "
            f"günde ödenmemesi ve yazılı ihtara rağmen temerrüdün sürmesi halinde {penalty} uygulanacaktır.\n"
            f"MADDE 7 - MÜCBİR SEBEP VE UYUŞMAZLIKLARIN ÇÖZÜMÜ: Deprem, sel, yangın ve idari makamların genel "
            f"kısıtlama kararları gibi tarafların kontrolü dışındaki mücbir sebeplerin otuz günü aşması halinde "
            f"taraflar sözleşmenin uyarlanmasını iyi niyetle müzakere ederler. İşbu sözleşmenin yorumundan veya "
            f"uygulanmasından doğabilecek her türlü uyuşmazlıkta Türk Hukuku uygulanır ve {court} yetkilidir."
        )
        specs.append(
            (
                doc_id,
                title,
                context,
                [
                    (f"{doc_id}_q1", "Kiralanan taşınmazın kullanım amacı nedir?", purpose),
                    (f"{doc_id}_q2", "Aylık net kira bedeli ne kadardır?", rent),
                    (f"{doc_id}_q3", "Kira bedeli hangi tarihe kadar ödenmelidir?", pay_day),
                    (f"{doc_id}_q4", "Güvence bedeli tutarı ne kadardır?", deposit),
                    (f"{doc_id}_q5", "Sözleşme hangi tarihte yürürlüğe girmektedir?", start_date),
                    (f"{doc_id}_q6", "Kira sözleşmesinin süresi ne kadardır?", duration),
                    (f"{doc_id}_q7", "Sözleşmeyi yenilememe bildirim süresi kaç gündür?", notice),
                    (f"{doc_id}_q8", "Temerrüt halinde uygulanacak gecikme yaptırımı nedir?", penalty),
                    (f"{doc_id}_q9", "Uyuşmazlıklarda yetkili mahkeme neresidir?", court),
                    (f"{doc_id}_q10", "Sözleşmede müteselsil kefil belirlenmiş midir?", None),
                    (f"{doc_id}_q11", "DASK ve konut sigortası primini hangi taraf ödeyecektir?", None),
                ],
            )
        )
    return specs


def _build_long_nda_specs() -> List[ContractQASpec]:
    """6 adet >550 token'lık çok maddeli Gizlilik (NDA) sözleşmesi üretir."""
    variants = [
        (
            "nda_long_01",
            "Uzun Karşılıklı Gizlilik Sözleşmesi - Bulut Bilişim Projesi",
            "[SIRKET_A_L01]",
            "[SIRKET_B_L01]",
            "12.01.2026",
            "mimari şemalar, kaynak kod depoları, müşteri veri tabanları ve fiyatlandırma modelleri",
            "5 yıl",
            "10 iş günü",
            "30 gün",
            "400.000 TL",
            "İstanbul Çağlayan Mahkemeleri ve İcra Daireleri",
        ),
        (
            "nda_long_02",
            "Uzun Tedarikçi Gizlilik Sözleşmesi - Savunma Elektroniği",
            "[SIRKET_A_L02]",
            "[TEDARIKCI_B_L02]",
            "04.03.2026",
            "devre tasarım dosyaları, test kalibrasyon raporları, bileşen listeleri ve üretim reçeteleri",
            "7 yıl",
            "7 gün",
            "15 gün",
            "1.000.000 TL",
            "Ankara Mahkemeleri ve İcra Daireleri",
        ),
        (
            "nda_long_03",
            "Uzun Yatırım İnceleme Gizlilik Sözleşmesi - Girişim Sermayesi",
            "[GIRISIM_A_L03]",
            "[FON_B_L03]",
            "20.04.2026",
            "finansal projeksiyon tabloları, ortaklık yapısı detayları, birim ekonomi verileri ve büyüme stratejileri",
            "4 yıl",
            "14 gün",
            "30 gün",
            "250.000 TL",
            "İstanbul Anadolu Mahkemeleri",
        ),
        (
            "nda_long_04",
            "Uzun Sağlık Veri İşleme Gizlilik Sözleşmesi - Klinik Yapay Zeka",
            "[HASTANE_A_L04]",
            "[YZ_SIRKET_B_L04]",
            "08.06.2026",
            "anonimleştirilmiş radyoloji görüntüleri, klinik etiketleme kılavuzları ve model performans raporları",
            "6 yıl",
            "5 iş günü",
            "20 gün",
            "600.000 TL",
            "İzmir Mahkemeleri ve İcra Daireleri",
        ),
        (
            "nda_long_05",
            "Uzun Ar-Ge İşbirliği Gizlilik Sözleşmesi - Enerji Depolama",
            "[ENERJI_A_L05]",
            "[ARGE_B_L05]",
            "15.08.2026",
            "batarya hücre kimyası formülleri, laboratuvar dayanım testleri ve prototip tasarım çizimleri",
            "8 yıl",
            "15 gün",
            "45 gün",
            "750.000 TL",
            "Kocaeli Mahkemeleri ve İcra Müdürlükleri",
        ),
        (
            "nda_long_06",
            "Uzun Kurumsal Yazılım Entegrasyon Gizlilik Sözleşmesi",
            "[BANKA_A_L06]",
            "[YAZILIM_B_L06]",
            "01.11.2026",
            "API güvenlik protokolleri, sızma testi bulguları, şifreleme anahtarı politikaları ve sistem logları",
            "5 yıl",
            "10 gün",
            "30 gün",
            "850.000 TL",
            "İstanbul Merkez Mahkemeleri",
        ),
    ]

    specs: List[ContractQASpec] = []
    for (
        doc_id, title, pa, pb, eff_date, scope, conf_dur,
        ret_days, notice_days, penalty, court
    ) in variants:
        context = (
            f"MADDE 1 - TARAFLAR VE AMAÇ: İşbu Gizlilik Sözleşmesi (NDA), {pa} (Bilgi Veren) ile {pb} (Bilgi Alan) "
            f"arasında yürütülecek ticari ve teknik değerlendirme görüşmeleri kapsamında paylaşılacak hassas "
            f"bilgilerin korunması amacıyla {eff_date} tarihinde yürürlüğe girmek üzere akdedilmiştir. Taraflar "
            f"işbu sözleşmenin tek başına herhangi bir ortaklık, acentelik veya ticari temsil yetkisi doğurmadığını "
            f"ve yalnızca bilgi güvenliği çerçevesini düzenlediğini karşılıklı olarak kabul ederler.\n"
            f"MADDE 2 - GİZLİ BİLGİNİN TANIMI VE KAPSAMI: Yazılı, sözlü, elektronik veya manyetik ortamda aktarılan "
            f"{scope} ile bunlardan türetilen tüm analiz, özet ve çalışma notları Gizli Bilgi kapsamındadır. "
            f"Bilgilerin üzerinde açıkça gizlidir ibaresi bulunmaması, niteliği gereği ticari sır sayılan verilerin "
            f"koruma kapsamı dışında kaldığı şeklinde yorumlanamaz.\n"
            f"MADDE 3 - GİZLİLİK YÜKÜMLÜLÜKLERİ VE ERİŞİM KISITLAMASI: Bilgi Alan, kendisine tevdi edilen Gizli "
            f"Bilgileri kendi ticari sırlarını korurken gösterdiği özenin en az aynısını göstererek saklamakla "
            f"yükümlüdür. Gizli Bilgiler yalnızca projenin icrası için bilmesi zorunlu olan çalışanlarla ve aynı "
            f"gizlilik taahhüdüne bağlı hukuk veya finans danışmanlarıyla paylaşılabilir. Bilgi Alan, çalışanlarının "
            f"ve alt yüklenicilerinin sözleşmeye aykırı davranışlarından müştereken sorumludur.\n"
            f"MADDE 4 - GİZLİLİK İSTİSNALARI: Bilgi Alan'ın herhangi bir kusuru bulunmaksızın kamuya mal olmuş "
            f"bilgiler, açıklama öncesinde Bilgi Alan'ın yasal yollarla elinde bulunduğu belgelenen veriler, bağımsız "
            f"çalışma sonucu Gizli Bilgiye başvurmaksızın geliştirilen çıktılar ve kesinleşmiş mahkeme kararı ya da "
            f"yetkili kamu otoritesinin emri gereği açıklanması zorunlu kayıtlar gizlilik yükümlülüğünün istisnasıdır.\n"
            f"MADDE 5 - SÜRE, İADE VE İMHA YÜKÜMLÜLÜĞÜ: İşbu sözleşmedeki gizlilik yükümlülüğü, taraflar arasındaki "
            f"ticari görüşmelerin veya ana sözleşmenin sona ermesinden itibaren {conf_dur} boyunca yürürlükte kalır. "
            f"Bilgi Veren'in yazılı talebi üzerine veya işbirliğinin sona ermesi halinde tüm fiziksel ve dijital "
            f"kopyalar en geç {ret_days} içinde Bilgi Veren'e iade edilecek veya geri döndürülemez biçimde imha "
            f"edilerek imha tutanağı paylaşılacaktır. Taraflar {notice_days} önceden yazılı bildirimle sözleşmeyi "
            f"feshedebilirler.\n"
            f"MADDE 6 - CEZAİ ŞART VE YETKİLİ MAHKEME: Bilgi Alan'ın işbu sözleşmedeki gizlilik yükümlülüklerini "
            f"ihlal etmesi halinde, Bilgi Veren'in ayrıca aşkın zararını talep etme hakkı saklı kalmak üzere "
            f"{penalty} tutarında cezai şart ödeyecektir. İşbu sözleşmeye Türk Hukuku uygulanacak olup doğabilecek "
            f"tüm uyuşmazlıklarda {court} yetkilidir."
        )
        specs.append(
            (
                doc_id,
                title,
                context,
                [
                    (f"{doc_id}_q1", "Sözleşme hangi tarihte yürürlüğe girmektedir?", eff_date),
                    (f"{doc_id}_q2", "Gizli bilgi tanımı neleri kapsamaktadır?", scope),
                    (f"{doc_id}_q3", "Gizlilik yükümlülüğü sözleşme bitiminden sonra kaç yıl yürürlükte kalır?", conf_dur),
                    (f"{doc_id}_q4", "Gizli belgeler en geç kaç gün içinde iade veya imha edilmelidir?", ret_days),
                    (f"{doc_id}_q5", "Sözleşmenin fesih bildirim süresi kaç gündür?", notice_days),
                    (f"{doc_id}_q6", "Gizlilik ihlali halinde uygulanacak cezai şart tutarı nedir?", penalty),
                    (f"{doc_id}_q7", "Uyuşmazlıklarda yetkili mahkeme neresidir?", court),
                    (f"{doc_id}_q8", "Sözleşmede rekabet yasağı süresi kaç yıl olarak belirlenmiştir?", None),
                    (f"{doc_id}_q9", "Bilgi Veren'in yerinde denetim hakkı yılda kaç kez kullanılabilir?", None),
                ],
            )
        )
    return specs


# Mevcut 36 kısa/orta sözleşme için bağlamda gerçekten YOKSA eklenecek cevaplanamaz sorular:
# (soru_metni, yasak_anahtar_kelimeler)
_KIRA_UNANSWERABLE_POOL: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Sözleşmede müteselsil kefil belirlenmiş midir?", ("kefil",)),
    ("DASK veya taşınmaz sigorta primini hangi taraf ödeyecektir?", ("dask", "sigorta")),
    ("Geç ödeme halinde uygulanacak gecikme faizi oranı nedir?", ("faiz", "gecikme", "ceza")),
    ("Alt kiralama veya devir yasağı var mıdır?", ("alt kira", "devir", "devred")),
    ("Depozito tahliyeden kaç gün içinde iade edilecektir?", ("iade",)),
    ("Sözleşmede tahkim şartı veya uygulanacak yabancı hukuk belirtilmiş midir?", ("tahkim", "yabancı hukuk")),
)

_NDA_UNANSWERABLE_POOL: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Sözleşmede rekabet yasağı süresi kaç yıl olarak belirlenmiştir?", ("rekabet",)),
    ("Bilgi Veren'in yerinde denetim hakkı yılda kaç kez kullanılabilir?", ("denetim",)),
    ("Fikri mülkiyet hakları konusunda nasıl bir düzenleme vardır?", ("fikri", "mülkiyet", "patent", "telif")),
    ("Uyuşmazlıklarda hangi tahkim merkezi yetkilidir?", ("tahkim", "istac")),
    ("Gizli belgeler kaç gün içinde iade veya imha edilmelidir?", ("iade", "imha", "teslim")),
    ("Fesih bildirim süresi kaç gündür?", ("fesih", "ihbar")),
)


def _select_unanswerables_for_doc(doc_id: str, context: str, count: int = 2) -> List[Tuple[str, str, None]]:
    """Belge bağlamında kesinlikle yer almayan `count` adet cevaplanamaz soru seçer."""
    low = turkish_lower(context)
    pool = _KIRA_UNANSWERABLE_POOL if doc_id.startswith("kira") else _NDA_UNANSWERABLE_POOL
    # Deterministik çeşitlilik için belge indeksine göre havuzu kaydır
    shift = sum(ord(ch) for ch in doc_id) % len(pool)
    rotated = pool[shift:] + pool[:shift]
    selected: List[Tuple[str, str, None]] = []
    for question, forbidden in rotated:
        if any(term in low for term in forbidden):
            continue
        selected.append((f"{doc_id}_unans_{len(selected) + 1}", question, None))
        if len(selected) >= count:
            break
    if len(selected) < count:
        raise RuntimeError(f"[{doc_id}] Yeterli sayıda geçerli cevaplanamaz soru bulunamadı.")
    return selected


def build_legal_qa_payload() -> Dict[str, Any]:
    """Kısa/orta + uzun (>512 token) sözleşmelerden SQuAD v2.0 JSON üretir."""
    all_specs: List[ContractQASpec] = []
    for doc_id, title, context, qa_items in LEGAL_QA_SPECS:
        augmented_qas: List[Tuple[str, str, Optional[str]]] = list(qa_items)
        augmented_qas.extend(_select_unanswerables_for_doc(doc_id, context, count=2))
        all_specs.append((doc_id, title, context, augmented_qas))

    all_specs.extend(_build_long_kira_specs())
    all_specs.extend(_build_long_nda_specs())

    data: List[Dict[str, Any]] = []
    for doc_id, title, context, qa_items in all_specs:
        qas: List[Dict[str, Any]] = []
        for qa_id, question, answer_text in qa_items:
            if answer_text is None:
                qas.append(
                    {
                        "id": qa_id,
                        "question": question,
                        "is_impossible": True,
                        "answers": [],
                    }
                )
                continue

            start = context.find(answer_text)
            if start == -1:
                raise ValueError(
                    f"[{qa_id}] Cevap metni bağlam içinde bulunamadı: {answer_text!r} ({doc_id})"
                )
            qas.append(
                {
                    "id": qa_id,
                    "question": question,
                    "is_impossible": False,
                    "answers": [{"text": answer_text, "answer_start": start}],
                }
            )
        data.append(
            {
                "id": doc_id,
                "title": title,
                "paragraphs": [{"context": context, "qas": qas}],
            }
        )
    return {"version": "2.1.0", "data": data}


def main(output_path: Path = OUTPUT_PATH) -> None:
    payload = build_legal_qa_payload()
    report = validate_qa_dataset(payload)
    if not report.is_valid:
        raise RuntimeError(f"QA doğrulama hatası: {report.errors}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    impossible_count = sum(
        1
        for doc in payload["data"]
        for p in doc["paragraphs"]
        for qa in p["qas"]
        if qa.get("is_impossible")
    )
    print(
        f"Üretildi ve doğrulandı: {len(payload['data'])} sözleşme, "
        f"{report.total_records} QA kaydı ({impossible_count} cevaplanamaz) -> {output_path}"
    )


if __name__ == "__main__":
    main()
