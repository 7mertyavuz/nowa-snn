"""T1 kapısı — SAYIM TUTARLILIĞI. Dokümandaki sayılar kanonik kaynaktan mı geliyor?

Neden var (ölçülmüş, tahmin değil): 2026-07-29'da depoda **altı** farklı sayı
dolaşıyordu ve biri makalenin **başlığındaydı**:

    docs/RETRACTIONS.json          7    makine-okunur kayıt
    docs/PREPRINT_DRAFT.md         8    üstü çizili iddia tablosu
    CHANGELOG.md:38                9    "dokuz geri çekme"
    docs/YOL_HARITASI.md:253       9    çalışma başlığı "Nine Retractions"
    docs/REPRODUCE_ALL.md §3      13    tablo satırı
    METODOLOJI_KATALOG + başlık   14    "Fourteen Retractions"

Sebep sayma hatası değil **terim karışıklığıydı**: üç ayrı şey ("geri çekme",
"daraltma", "vaka") tek kelimeyle sayılıyordu. Sayma disiplini üzerine yazılmış
bir makalede hakemin `RETRACTIONS.json`'ı açıp farklı bir sayı bulması makaleyi
bitirir.

Sözleşme (`docs/RETRACTIONS.json` → `_sayim_sozlesmesi`):

    geri çekme  iddia YANLIŞTI, geri alındı        → RETRACTIONS.json, kategori
    daraltma    iddia AYAKTA ama koşullandı        → RETRACTIONS.json, kategori
    vaka        katalogdaki hata-SINIFI kaydı      → METODOLOJI_KATALOG '## N ·'

⚠ Vaka sayısı geri çekme sayısından **türetilemez**: §7, §11 hiçbir iddiayı
düşürmedi, §14'ün sonucu ayakta kaldı (yalnız gerekçesi düzeltildi).

Kapı iki yönlüdür (J1b dersi — kontrolün ayırt ettiğini KANITLA):
  * `test_sabotaj_yanlis_sayiyi_yakalar`   — yanlış sayı yazılınca FAIL
  * `test_dogru_sayi_gecer`                — doğru sayı GEÇER
  * `test_istisna_listesi_dar`             — istisna listesi kapıyı susturamaz
"""
import bisect
import json
import os
import re
import subprocess

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_KAYIT = os.path.join(_ROOT, "docs", "RETRACTIONS.json")
_KATALOG = os.path.join(_ROOT, "docs", "METODOLOJI_KATALOG.md")

_MUAF = ("docs/RETRACTIONS.json", "tests/")

# Prompt dosyaları muaf: turun görev tanımı hatanın ESKİ hâlini alıntılamak
# zorundadır (T_GOREV_PROMPT.md tam olarak 7/8/12/14 tablosunu içeriyor).
_MUAF_DESEN = re.compile(r"^$")

_TR_KATLA = str.maketrans({"İ": "i", "I": "i", "ı": "i", "’": "'", "‘": "'"})


def _katla(s):
    return s.translate(_TR_KATLA).lower()


# ⚠ "bir" ve "one" KASTEN yok: ikisi de belirsiz artikel olarak kullanılıyor
# ("Bir vaka serisinin değeri…", "one retraction tag can mask another") ve
# sayım sanılırlarsa kapı sürekli yanlış alarm verir. Bedeli ölçülü: bu depoda
# hiçbir manşet "1 geri çekme" demiyor, diyecek olsa da rakamla yazılır.
_SAYI_SOZU = {
    "iki": 2, "üç": 3, "uc": 3, "dört": 4, "dort": 4, "beş": 5, "bes": 5,
    "altı": 6, "alti": 6, "yedi": 7, "sekiz": 8, "dokuz": 9, "on": 10,
    "on bir": 11, "on iki": 12, "on üç": 13, "on dört": 14, "on beş": 15,
    "on altı": 16, "on yedi": 17, "on sekiz": 18, "on dokuz": 19, "yirmi": 20,
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

# İsim → hangi sayıya bakılacak. 'karma' = geri çekme + daraltma toplamı.
_ISIM_TURU = [
    (r"geri ?çekme(?:den|si|nin|ler|leri)?", "geri_cekme"),
    (r"geri ?çekilen(?:ler)?", "geri_cekme"),
    (r"retractions? ?/ ?narrowings?", "karma"),
    (r"retractions?", "geri_cekme"),
    (r"narrowings?", "daraltma"),
    (r"daraltma(?:lar|sı|ları)?", "daraltma"),
    (r"vaka[a-zçğıöşü]{0,4}", "vaka"),
    (r"cases?", "vaka"),
    # T4: kapının kaçırdığı gerçek vaka — kataloğun BAŞLIĞI "on dört ölçüm hatası"
    # diyordu ve hiçbir sayım-ismi eşleşmiyordu. Desen DAR tutuldu ("hata" tek
    # başına prozada çok geçiyor); yalnız "ölçüm hatası" biçimi sayım sayılır.
    (r"ölçüm[- ]hata[a-zçğıöşü]{0,4}", "vaka"),
    (r"measurement[- ]failures?", "vaka"),
]

_SAYI_DESEN = "|".join(
    sorted((re.escape(k) for k in _SAYI_SOZU), key=len, reverse=True)
) + r"|\d{1,2}"
_ISIM_DESEN = "|".join(f"(?:{p})" for p, _ in _ISIM_TURU)
# Sayı ile isim arasında en fazla BİR sıfat sığsın ("14 ölçüm-hatası vakası").
# İki'ye çıkarmak bölüm başlıklarını yutuyordu ("### 2.2 The four cases" →
# yanlışlıkla "2 … cases"); sınır ölçülerek daraltıldı.
_ARA = r"(?:[a-zçğıöşü0-9'’\-]+ ){0,1}"
# Bölüm/madde referansları sayım değildir: "§2 cases 1, 5", "2.2 The four…",
# "#3 vaka". Sayının hemen öncesindeki işaret bunları eler.
_TARAMA = re.compile(rf"(?<![§.#\d]) ?\b({_SAYI_DESEN})\s+{_ARA}({_ISIM_DESEN})\b")


def _tur_coz(isim):
    for desen, tur in _ISIM_TURU:
        if re.fullmatch(desen, isim):
            return tur
    return None


# ---------------------------------------------------------------------------
# Kanonik sayılar — TÜRETİLİR, elle yazılmaz
# ---------------------------------------------------------------------------
def kanonik_sayilar():
    with open(_KAYIT, encoding="utf-8") as f:
        kayit = json.load(f)
    # 'ayni_iddia' olan kayıt AYNI iddianın başka söylenişidir → sayılmaz.
    birincil = [r for r in kayit["kayitlar"] if not r.get("ayni_iddia")]
    geri = sum(1 for r in birincil if r["kategori"] == "geri_cekme")
    dar = sum(1 for r in birincil if r["kategori"] == "daraltma")

    with open(_KATALOG, encoding="utf-8") as f:
        katalog = f.read()
    idler = [int(m) for m in re.findall(r"^## (\d+) ·", katalog, re.M)]
    assert idler == list(range(1, len(idler) + 1)), \
        f"katalog başlıkları ardışık değil: {idler}"

    return {
        "geri_cekme": geri,
        "daraltma": dar,
        "karma": geri + dar,
        "vaka": len(idler),
        "_kayit": len(kayit["kayitlar"]),
        "_taranan": sum(1 for r in kayit["kayitlar"] if r.get("kalinti_taramasi", True)),
    }


# ---------------------------------------------------------------------------
# İSTİSNALAR — kısmi / tarihsel sayımlar. Her birinin GEREKÇESİ zorunlu.
# ---------------------------------------------------------------------------
# ⚠ Bu liste kapıyı susturmanın en kolay yoludur (muafiyet listesiyle aynı
# risk). test_istisna_listesi_dar boyunu sınırlar; her giriş bir KISMI ya da
# TARİHSEL sayımdır — "sayı yanlış ama düzeltmeye üşendim" değil.
_ISTISNALAR = {
    ("docs/METODOLOJI_KATALOG.md", "dokuz vaka"):
        "KISMİ: §1–§9 alt kümesi ('Üstteki dokuz vaka §1–§9'da'), toplam değil.",
    ("docs/METODOLOJI_KATALOG.md", "dört vaka"):
        "KISMİ: §10–§13 alt kümesi ('Ek dört vaka'), toplam değil.",
    ("docs/PREPRINT_METODOLOJI.md", "four cases"):
        "KISMİ: §2.2 'The four cases a reader should take away' — seçilmiş alt küme.",
    ("CHANGELOG.md", "dokuz vaka"):
        "TARİHSEL: R3 turundaki katalog boyu. CHANGELOG geçmiş kaydıdır, "
        "bugünkü toplamı iddia etmez.",
    ("CHANGELOG.md", "dört vaka"):
        "TARİHSEL: R3'te eklenen §10–§13 ('Ek dört vaka').",
}


def md_dosyalari():
    p = subprocess.run(["git", "-c", "core.quotepath=false", "ls-files", "*.md"],
                       cwd=_ROOT, capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    assert p.returncode == 0, p.stderr
    return sorted(s.strip() for s in p.stdout.splitlines() if s.strip())


def _temizle(metin):
    """Markdown gürültüsünü at — '**14 vakada**' ile '14 vakada' aynı görünsün."""
    return _katla(re.sub(r"[*`~]", "", metin))


_CIZILI = re.compile(r"~~(.+?)~~", re.S)


def _cizili_sayimlar(metin):
    """satır_no → o satırı KAPSAYAN ~~üstü çizili~~ span'lerdeki sayım ifadeleri.

    Dürüstlük sözleşmesi eski iddiayı SİLMEYİ değil ETİKETLEMEYİ ister
    ("negatif sonuçlar silinmez"). Bu yüzden ~~*Nine Retractions*~~ gibi
    tarihsel bir başlık kapıyı kırmamalı — ama muafiyet DAR olmalı: yalnız
    çizginin içi. Satırda bir yerde "yanlış" geçmesi yetmez (kalıntı kapısının
    genel_izinli_baglam'ından bilerek daha dar; orada bir hücrenin hüküm sütunu
    bağlamdır, burada sayının KENDİSİ çizili olmak zorunda).

    ⚠ Span SATIR SONUNU aşabilir — K2'de gerçek vakaydı ve kalıntı kapısı da
    bu yüzden tüm dosyayı normalize ediyor. O yüzden tarama dosya genelinde,
    muafiyet ise yalnız span'in KAPSADIĞI satırlarda geçerli: aksi hâlde
    dosyanın başındaki tek bir çizili sayı, sonundaki canlı aynı sayıyı da
    affederdi.
    """
    satir_basi = [0]
    for i, ch in enumerate(metin):
        if ch == "\n":
            satir_basi.append(i + 1)
    kapsam = {}
    for m in _CIZILI.finditer(metin):
        # .strip(): desen baştaki boşluğu isteğe bağlı yutuyor, span başında o
        # boşluk yok → karşılaştırma normalize edilmeden eşleşmez.
        ifadeler = {x.group(0).strip() for x in _TARAMA.finditer(_temizle(m.group(1)))}
        if not ifadeler:
            continue
        l0 = bisect.bisect_right(satir_basi, m.start())
        l1 = bisect.bisect_right(satir_basi, m.end() - 1)
        for ln in range(l0, l1 + 1):
            kapsam.setdefault(ln, set()).update(ifadeler)
    return kapsam


def sayim_iddialari(kaynaklar):
    """kaynaklar: {yol: metin} → [{dosya, satir, sayi, tur, eslesme}]"""
    bulgular = []
    for yol, metin in sorted(kaynaklar.items()):
        if yol in _MUAF or _MUAF_DESEN.search(yol) or yol.startswith("tests/"):
            continue
        cizili_kapsam = _cizili_sayimlar(metin)
        for i, ham in enumerate(metin.split("\n"), 1):
            satir = _temizle(ham)
            cizili = cizili_kapsam.get(i, ())
            for m in _TARAMA.finditer(satir):
                sayi_soz, isim = m.group(1), m.group(2)
                tur = _tur_coz(isim)
                if tur is None or m.group(0).strip() in cizili:
                    continue
                sayi = int(sayi_soz) if sayi_soz.isdigit() else _SAYI_SOZU[sayi_soz]
                bulgular.append({
                    "dosya": yol, "satir": i, "sayi": sayi, "tur": tur,
                    "eslesme": m.group(0).strip(),
                })
    return bulgular


def uyusmayanlar(kaynaklar, kanonik=None):
    kanonik = kanonik or kanonik_sayilar()
    kotu = []
    for b in sayim_iddialari(kaynaklar):
        anahtar = (b["dosya"], b["eslesme"])
        if anahtar in _ISTISNALAR:
            continue
        if b["sayi"] != kanonik[b["tur"]]:
            kotu.append({**b, "beklenen": kanonik[b["tur"]]})
    return kotu


def _rapor(kotu):
    return "".join(
        f"\n  {b['dosya']}:{b['satir']}  \"{b['eslesme']}\""
        f"\n    tür {b['tur']}: yazılan {b['sayi']} ≠ kanonik {b['beklenen']}"
        for b in kotu)


# ---------------------------------------------------------------------------
# 1) Kanonik kaynağın kendisi sağlam mı
# ---------------------------------------------------------------------------
def test_kanonik_sayilar_tutarli():
    s = kanonik_sayilar()
    assert s["geri_cekme"] > 0 and s["daraltma"] > 0 and s["vaka"] > 0, s
    assert s["karma"] == s["geri_cekme"] + s["daraltma"]
    # Defterdeki KAYIT sayısı, İDDİA sayısından büyük olabilir (aynı iddianın
    # birden çok söylenişi ayrı desen ailesi gerektirir) — ama küçük olamaz.
    assert s["_kayit"] >= s["karma"], s


def test_vaka_sayisi_geri_cekmeden_turetilemez():
    """Bu iki sayı BAĞIMSIZ eksenlerdir; eşitlenmeleri bir hata sinyalidir.

    §7 (ölçüm çözünürlüğü) ve §11 (kalıntı kapısı) hiçbir iddiayı düşürmedi;
    §14'ün sonucu ayakta kaldı. Kapı, birinin diğerinden hesaplanmasına karşı
    bir REGRESYON testidir: eşitlerse biri yanlış tanımlanmış olabilir.
    """
    s = kanonik_sayilar()
    assert s["vaka"] != s["geri_cekme"], (
        "vaka sayısı geri çekme sayısına EŞİT çıktı — tesadüf olabilir ama "
        "taksonomiyi kontrol et: kataloğa geri çekme yaratmayan vaka (§7, §11, "
        "§14) girmeye devam ediyor mu?")


# ---------------------------------------------------------------------------
# 2) ASIL KAPI — dokümanlar kanonik kaynakla uyuşuyor mu
# ---------------------------------------------------------------------------
def test_dokumanlardaki_sayilar_kanonik():
    yollar = md_dosyalari()
    assert len(yollar) >= 10, f"tarama kapsamı şüpheli: {len(yollar)} .md"
    kaynaklar = {}
    for y in yollar:
        tam = os.path.join(_ROOT, y)
        if os.path.exists(tam):
            with open(tam, encoding="utf-8") as f:
                kaynaklar[y] = f.read()
    kotu = uyusmayanlar(kaynaklar)
    assert not kotu, (
        f"{len(kotu)} doküman sayısı kanonik kaynakla UYUŞMUYOR. Sayıyı elle "
        f"düzeltme — docs/RETRACTIONS.json'dan türet:" + _rapor(kotu))


# ---------------------------------------------------------------------------
# 3) İKİ YÖNLÜ KANIT
# ---------------------------------------------------------------------------
def test_sabotaj_yanlis_sayiyi_yakalar():
    """Her tür için yanlış bir sayı yazılınca kapı FAIL etmeli."""
    s = kanonik_sayilar()
    ornekler = {
        "geri_cekme": f"Bu depoda {s['geri_cekme'] + 1} geri çekme yaşandı.",
        "daraltma": f"Toplam {s['daraltma'] + 2} daraltma var.",
        "vaka": f"Katalog {s['vaka'] - 1} vakayı belgeliyor.",
        "karma": f"Timeline: {s['karma'] + 3} retractions/narrowings.",
    }
    for tur, metin in ornekler.items():
        kotu = uyusmayanlar({"docs/_sabotaj.md": metin})
        assert any(b["tur"] == tur for b in kotu), \
            f"{tur}: yanlış sayı YAKALANMADI → kapı bu tür için ölü.\n{metin}"


def test_dogru_sayi_gecer():
    """Kanonik sayı yazılınca GEÇMELİ — yoksa kapı 'her sayıyı yasakla'ya döner."""
    s = kanonik_sayilar()
    metin = (f"Bu depoda {s['geri_cekme']} geri çekme ve {s['daraltma']} daraltma "
             f"var; katalog {s['vaka']} vakayı belgeliyor.\n")
    assert not uyusmayanlar({"docs/_ornek.md": metin}), metin


def test_ingilizce_de_taraniyor():
    """N1 dersi: kapının ilk sürümü İngilizce dokümanları KAÇIRMIŞTI (dil kapsamı).

    Bu depoda İngilizce doküman var (PREPRINT_*, teknik_whitepaper, one_pager)
    ve makalenin BAŞLIĞI İngilizcedir — sayı hatası tam orada yaşandı.
    """
    s = kanonik_sayilar()
    kotu = uyusmayanlar({"docs/_en.md": f"# {s['geri_cekme'] + 3} Retractions from One Codebase\n"})
    assert kotu and kotu[0]["tur"] == "geri_cekme", kotu


def test_ustu_cizili_tarihsel_sayi_gecer_ama_ciplak_gecmez():
    """İKİ YÖNLÜ: çizili tarihsel sayı GEÇER, çıplak aynı sayı GEÇMEZ.

    Dürüstlük sözleşmesi eskisini silmeyi yasaklıyor; kapı bu yüzden çizili
    olanı affetmeli. Ama muafiyet tek yönlü olursa `~~` yazmak kapıyı kapatmanın
    yolu olur — o yüzden aynı cümlenin çizgisiz hâli YAKALANMAK zorunda.
    """
    s = kanonik_sayilar()
    yanlis = s["geri_cekme"] + 3
    cizili = f"Eski başlık ~~*{yanlis} Retractions from One Codebase*~~ → düzeltildi.\n"
    ciplak = f"Eski başlık *{yanlis} Retractions from One Codebase* → düzeltildi.\n"
    assert not uyusmayanlar({"docs/_a.md": cizili}), "çizili tarihsel sayı yakalandı"
    assert uyusmayanlar({"docs/_a.md": ciplak}), "çizgisiz yanlış sayı KAÇTI"


def test_istisna_listesi_dar():
    """İstisna listesi kapıyı susturmanın en kolay yolu — o yolu sınırla."""
    assert len(_ISTISNALAR) <= 8, (
        f"{len(_ISTISNALAR)} istisna — liste büyüyorsa sayılar değil TAKSONOMİ "
        f"yanlış demektir; terimleri ayır, istisna ekleme.")
    for anahtar, gerekce in _ISTISNALAR.items():
        assert gerekce.startswith(("KISMİ:", "TARİHSEL:")), \
            f"{anahtar}: gerekçe 'KISMİ:' ya da 'TARİHSEL:' ile başlamalı, yazan: {gerekce}"
    # İstisnalar gerçekten var olan satırlara mı ait? Ölü istisna, sessizce
    # genişleyen bir muafiyettir.
    kaynaklar = {}
    for dosya in {a[0] for a in _ISTISNALAR}:
        tam = os.path.join(_ROOT, dosya)
        with open(tam, encoding="utf-8") as f:
            kaynaklar[dosya] = f.read()
    canli = {(b["dosya"], b["eslesme"]) for b in sayim_iddialari(kaynaklar)}
    olu = [a for a in _ISTISNALAR if a not in canli]
    assert not olu, f"ölü istisna (dosyada böyle bir sayım yok): {olu}"
