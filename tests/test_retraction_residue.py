"""N1 kapısı — GERİ ÇEKME KALINTISI. Etiketsiz kalmış eski iddiaları yakalar.

Neden var (süreç açığı, tesadüf değil): bu oturumda aynı hata **üç kez** tekrarladı —
bir iddia geri çekildi, `docs/EVIDENCE.md` düzeltildi, ama eski hâli başka
dokümanlarda **etiketsiz** kaldı.

    K2         "BPTT'siz ssm2"                     → 3 dosya kaçtı
    M3 takip   "Senaryo 1 KESİNLEŞTİ"              → 4 dosya kaçtı
    M sonrası  "Senaryo 1 korunuyor" / "+0.030 LOO-dayanıklı" → 3 dosya kaçtı

`engineering methodology contract` dürüstlük sözleşmesi "bir sayı değiştiğinde TÜM dokümanlarda ara" diyor
ama bunu hiçbir şey **zorlamıyordu**; elle tarama her seferinde eksik kaldı. Bu kapı
zorlar.

Sözleşme (silmez, ETİKET ister): bir yasak desen bulunduğunda, bağlamında bir
geri-çekme işareti (`~~üstü çizili~~`, "geri çekildi", "protokole bağlı", ...) varsa
GEÇER. Yani eski iddia dosyada **kalmaya devam edebilir** — dürüstlük sözleşmesi
zaten bunu istiyor — yalnız **etiketsiz** kalamaz.

Bağlam çözünürlüğü: eşleşme bir **tablo satırındaysa** bağlam yalnız o **SATIRdır**
(komşu satırlar değil). Bu bilinçli ve iki yönü var:
  * komşu satır BAŞKA bir iddiadır — onun "🔴 GERİ ÇEKİLDİ"si yandaki satırı
    maskeleyemez. (İlk koşumda `docs/EVIDENCE.md:764`'te gerçek bir kalıntı tam da
    böyle yakalandı: I1 satırının geri-çekme etiketi, bir üstteki TAHSİS KALİTESİ
    satırının etiketsiz "Senaryo 1 korunuyor"unu gizliyordu.)
  * ama satırın **kendi hüküm sütunu** bağlamdır — `docs/NOWA_VS_MAMBA.md`'de yanlış
    cümle bir sütunda alıntılanıp yandaki sütunda "🔴 yanlış" diye etiketleniyor;
    hücre çözünürlüğü bunu yanlış-pozitif yapardı.
⚠ Bilinen sınır: aynı satırda iki iddia varsa birinin etiketi diğerini maskeleyebilir
(ör. `docs/YOL_HARITASI.md`'nin tek hücreye sıkışmış durum özeti) — kapı satır
çözünürlüğünden ince değildir.

İki yönlü kanıt (kapı vacuous olmasın — J1b dersi):
  * `test_sabotaj_her_kaydi_yakalar`  — her kayıt için yasak desen yazılınca FAIL
  * `test_gercek_tarihsel_metin_yakalanir` — geri çekmeden ÖNCEKİ gerçek doküman
    metni (git'ten alındı) yakalanıyor mu
  * `test_ustu_cizili_ayni_metin_gecer` — aynı metin ~~üstü çizili~~ + düzeltmeyle GEÇER
  * `test_izinli_baglam_vacuous_degil` — izinli işaret, yasak desenin İÇİNDE olamaz
"""
import bisect
import fnmatch
import json
import os
import re
import subprocess

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_KAYIT_YOLU = os.path.join(_ROOT, "docs", "RETRACTIONS.json")

# İ/I/ı → i: Python'ın .lower()'ı 'İ' için iki karakter (i + birleşen nokta) üretir
# ve "DÜZELTİLDİ".lower() ile "düzeltildi" eşleşmez. Türkçe için önce katlıyoruz.
_TR_KATLA = str.maketrans({
    "İ": "i", "I": "i", "ı": "i",
    "’": "'", "‘": "'", "´": "'",     # tipografik kesme işaretleri
    "“": '"', "”": '"',
})
# Markdown gürültüsü — desen eşleşmesinde GÖRÜNMEZ. `~` de atılır: böylece
# "~~Senaryo 1 korunuyor~~" desenle EŞLEŞİR (ve sonra bağlam kontrolü onu affeder);
# bağlam kontrolü HAM satırda yapıldığı için `~~` işareti orada hâlâ görünür.
_ATILAN = set("*~`\\")


def _katla(s):
    """Türkçe-güvenli büyük/küçük harf katlama."""
    return s.translate(_TR_KATLA).lower()


def _normalize(metin):
    """(norm, omap) — norm[i] karakteri orijinal metinde omap[i] ofsetinden gelir.

    Boşluklar tek boşluğa iner (satır sonu dahil) → bir yasak desen SATIR SONUNU
    aşsa bile yakalanır. (Gerçek vaka: BENCHMARKS.md'de "BPTT'siz + yerel kalarak
    BPTT bandında" iki satıra bölünmüştü.)
    """
    out, omap = [], []
    bekleyen = -1
    for i, ch in enumerate(metin):
        if ch in _ATILAN:
            continue
        if ch.isspace():
            if out:                       # baştaki boşlukları yut
                bekleyen = i
            continue
        if bekleyen >= 0:
            out.append(" "); omap.append(bekleyen); bekleyen = -1
        k = _katla(ch)
        out.append(k if len(k) == 1 else k[0])   # katlama 1:1 kalmalı (omap hizası)
        omap.append(i)
    return "".join(out), omap


def _satir_baslari(metin):
    baslar = [0]
    for i, ch in enumerate(metin):
        if ch == "\n":
            baslar.append(i + 1)
    return baslar


def _tablo_satiri(satir):
    """'> | a | b |' de bir tablo satırıdır (alıntı bloğu içindeki tablolar)."""
    s = satir.lstrip()
    while s.startswith(">"):
        s = s[1:].lstrip()
    return s.startswith("|")


def _baglam(metin, satirlar, baslar, s_off, e_off, pencere):
    """Eşleşmenin bağlamı: tablo satırıysa YALNIZ o satır, değilse ±pencere satır."""
    l0 = bisect.bisect_right(baslar, s_off) - 1
    l1 = bisect.bisect_right(baslar, e_off) - 1
    if l0 == l1 and _tablo_satiri(satirlar[l0]):
        return satirlar[l0], l0 + 1
    a, b = max(0, l0 - pencere), min(len(satirlar), l1 + pencere + 1)
    return "\n".join(satirlar[a:b]), l0 + 1


def kayitlari_yukle(yol=_KAYIT_YOLU):
    with open(yol, encoding="utf-8") as f:
        return json.load(f)


def taranan_kayitlar(kayit):
    """Kalıntı TARAMASINA giren kayıtlar.

    T1 (2026-07-29): RETRACTIONS.json artık aynı zamanda SAYIM defteridir ve
    tarama deseni yazılmamış kayıtlar da içerir (`kalinti_taramasi: false`).
    O kayıtlar sayıma girer, taramaya girmez — ve bu ayrım bilinçli olmak
    zorundadır: gerekçesiz susturmayı `test_tarama_disi_kayit_gerekce_ister`
    engeller.
    """
    return [r for r in kayit["kayitlar"] if r.get("kalinti_taramasi", True)]


def _muaf(yol, desenler):
    y = yol.replace("\\", "/")
    return any(fnmatch.fnmatch(y, d) for d in desenler)


def md_dosyalari():
    """git-izlenen *.md dosyaları (git yoksa elle yürüyerek)."""
    try:
        p = subprocess.run(
            ["git", "-c", "core.quotepath=false", "ls-files", "*.md"],
            cwd=_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60)
        if p.returncode == 0 and p.stdout.strip():
            return sorted(s.strip() for s in p.stdout.splitlines() if s.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    atla = {".git", "__pycache__", "node_modules", "data", ".venv", "figures"}
    bulunan = []
    for kok, dizinler, dosyalar in os.walk(_ROOT):
        dizinler[:] = [d for d in dizinler if d not in atla]
        for d in dosyalar:
            if d.endswith(".md"):
                bulunan.append(os.path.relpath(os.path.join(kok, d), _ROOT).replace("\\", "/"))
    return sorted(bulunan)


def kalintilari_bul(kaynaklar, kayit=None):
    """kaynaklar: {yol: metin}. Dönen: kalıntı sözlüklerinin listesi."""
    kayit = kayit or kayitlari_yukle()
    genel = [_katla(x) for x in kayit.get("genel_izinli_baglam", [])]
    muafiyet = kayit.get("muaf_dosyalar", [])
    bulgular = []

    for yol, metin in sorted(kaynaklar.items()):
        if _muaf(yol, muafiyet):
            continue
        norm, omap = _normalize(metin)
        satirlar = metin.split("\n")
        baslar = _satir_baslari(metin)

        for rec in taranan_kayitlar(kayit):
            izinli = genel + [_katla(x) for x in rec.get("izinli_baglam", [])]
            pencere = int(rec.get("baglam_satiri", 3))
            aday = []
            for d in rec.get("yasak_desenler", []):
                dn, _ = _normalize(d)
                if not dn:
                    continue
                i = norm.find(dn)
                while i >= 0:
                    aday.append((i, i + len(dn), d))
                    i = norm.find(dn, i + 1)
            for rx in rec.get("yasak_regex", []):
                for m in re.finditer(_katla(rx), norm):
                    if m.end() > m.start():
                        aday.append((m.start(), m.end(), rx))

            for a, b, desen in aday:
                s_off, e_off = omap[a], omap[b - 1] + 1
                bag, satir_no = _baglam(metin, satirlar, baslar, s_off, e_off, pencere)
                if any(x in _katla(bag) for x in izinli):
                    continue
                bulgular.append({
                    "dosya": yol, "satir": satir_no, "kayit": rec["id"],
                    "desen": desen, "bulunan": metin[s_off:e_off].replace("\n", " "),
                    "dogru_ifade": rec["dogru_ifade"],
                })
    return bulgular


def _rapor(bulgular):
    satirlar = []
    for b in bulgular:
        satirlar.append(
            f"\n  {b['dosya']}:{b['satir']}  [{b['kayit']}]"
            f"\n    bulunan : {b['bulunan'][:160]}"
            f"\n    desen   : {b['desen']}"
            f"\n    DOĞRUSU : {b['dogru_ifade']}")
    return "".join(satirlar)


# --------------------------------------------------------------------------
# 1) Kayıt dosyasının kendisi sağlam mı
# --------------------------------------------------------------------------
def test_kayit_semasi():
    kayit = kayitlari_yukle()
    idler = [r["id"] for r in kayit["kayitlar"]]
    assert len(idler) == len(set(idler)), f"tekrarlı id: {idler}"
    for r in kayit["kayitlar"]:
        for alan in ("id", "tur", "geri_cekildi", "iddia", "dogru_ifade", "izinli_baglam"):
            assert r.get(alan), f"{r.get('id')}: '{alan}' alanı boş"
        assert r.get("kategori") in ("geri_cekme", "daraltma"), \
            f"{r['id']}: 'kategori' geri_cekme|daraltma olmalı (T1 sayım sözleşmesi)"
        re_hata = [rx for rx in r.get("yasak_regex", []) if _derlenmiyor(rx)]
        assert not re_hata, f"{r['id']}: derlenmeyen regex {re_hata}"
    for r in taranan_kayitlar(kayit):
        assert r.get("yasak_desenler") or r.get("yasak_regex"), \
            f"{r['id']}: taranıyor ama hiç yasak desen yok — kayıt vacuous"


def test_tarama_disi_kayit_gerekce_ister():
    """`kalinti_taramasi: false` bir SUSTURMA yoludur — gerekçesiz olamaz.

    T1'de defter 7 → 17 kayda çıktı ve yeni kayıtların deseni yazılmadı. Bu
    meşru (sayım ile tarama ayrı eksenler) ama SESSİZ olamaz: aksi hâlde
    'kalinti_taramasi: false' yazmak kapıyı kapatmanın en kolay yolu olur —
    tıpkı `muaf_dosyalar`'a her şeyi eklemek gibi (test_muafiyet_listesi_dar).
    """
    for r in kayitlari_yukle()["kayitlar"]:
        if r.get("kalinti_taramasi", True):
            assert not r.get("tarama_yok_gerekcesi"), \
                f"{r['id']}: taranıyor ama 'tarama_yok_gerekcesi' yazılmış — çelişki"
            continue
        assert r.get("tarama_yok_gerekcesi"), \
            f"{r['id']}: kalinti_taramasi=false ama gerekçe yok"
        assert not (r.get("yasak_desenler") or r.get("yasak_regex")), \
            f"{r['id']}: taranmıyor ama desen yazılmış — desen ölü kalır"


def _derlenmiyor(rx):
    try:
        re.compile(_katla(rx)); return False
    except re.error:
        return True


def test_ucu_de_kayitli():
    """Prompt N1 md. 3: bu oturumdaki ÜÇ vaka kayıtlı olmalı (regresyon verisi)."""
    turler = {r["tur"] for r in kayitlari_yukle()["kayitlar"]}
    assert {"K2", "M3 takip", "M sonrası"} <= turler, turler


def test_muafiyet_listesi_dar():
    """Kapıyı susturmanın en kolay yolu her şeyi muaf etmektir — o yolu kapat."""
    muaf = kayitlari_yukle()["muaf_dosyalar"]
    korunan = ["README.md", "BENCHMARKS.md", "CHANGELOG.md", "engineering methodology contract",
               "docs/EVIDENCE.md", "docs/YOL_HARITASI.md", "docs/PREPRINT_DRAFT.md",
               "archived project plan", "archived project brief",
               "docs/NOWA_VS_MAMBA.md"]
    kacan = [k for k in korunan if _muaf(k, muaf)]
    assert not kacan, f"bu dosyalar muaf edilemez: {kacan}"


def test_izinli_baglam_vacuous_degil():
    """İzinli işaret yasak desenin İÇİNDE olursa kapı kendi kendini geçirir.

    J1b dersi: kimliğe eşit permütasyon vacuous kontrol üretir — kontrolün
    ayırt ettiğini KANITLA.
    """
    kayit = kayitlari_yukle()
    genel = [_katla(x) for x in kayit["genel_izinli_baglam"]]
    for r in taranan_kayitlar(kayit):
        izinli = genel + [_katla(x) for x in r["izinli_baglam"]]
        for d in r.get("yasak_desenler", []):
            dn, _ = _normalize(d)
            cakisan = [x for x in izinli if x and x in dn]
            assert not cakisan, f"{r['id']}: '{d}' deseni izinli işaret {cakisan} içeriyor"


# --------------------------------------------------------------------------
# 2) ASIL KAPI — depo temiz mi
# --------------------------------------------------------------------------
def test_depoda_etiketsiz_kalinti_yok():
    yollar = md_dosyalari()
    assert len(yollar) >= 10, f"tarama kapsamı şüpheli: yalnız {len(yollar)} .md bulundu"
    kaynaklar = {}
    for y in yollar:
        tam = os.path.join(_ROOT, y)
        if os.path.exists(tam):
            with open(tam, encoding="utf-8") as f:
                kaynaklar[y] = f.read()
    bulgular = kalintilari_bul(kaynaklar)
    assert not bulgular, (
        f"{len(bulgular)} ETİKETSİZ geri-çekme kalıntısı — eskisini SİLME, "
        f"~~üstü çizili~~ bırakıp düzeltmeyi yanına yaz:" + _rapor(bulgular))


# --------------------------------------------------------------------------
# 3) İKİ YÖNLÜ KANIT — kapı gerçekten kırılıyor mu, ve affetmesi gerekeni affediyor mu
# --------------------------------------------------------------------------
def test_sabotaj_her_kaydi_yakalar():
    """HER kayıt için etiketsiz bir kalıntı yazıldığında kapı FAIL etmeli.

    Tek bir kaydın çalışması yetmez: bir kayıt yanlış yazılmışsa (ör. desen
    normalize edilmiş metne hiç uymuyorsa) sessizce ölü kalır.
    """
    kayit = kayitlari_yukle()
    for r in taranan_kayitlar(kayit):
        ornek = _sabotaj_metni(r)
        bulgular = kalintilari_bul({"docs/_sabotaj.md": ornek}, kayit)
        assert any(b["kayit"] == r["id"] for b in bulgular), \
            f"{r['id']}: sabotaj metni YAKALANMADI → kayıt ölü.\n{ornek}"


def test_ustu_cizili_ayni_metin_gecer():
    """Aynı metin ~~üstü çizili~~ + düzeltme notuyla yazılınca GEÇMELİ.

    Bu olmadan kapı 'her geçişi yasakla'ya dönerdi ve dürüstlük sözleşmesinin
    'negatif sonuçlar SİLİNMEZ' kuralıyla çelişirdi.
    """
    kayit = kayitlari_yukle()
    for r in taranan_kayitlar(kayit):
        cizili = (f"Eski hâli ~~{_sabotaj_metni(r).strip()}~~ → "
                  f"**GERİ ÇEKİLDİ ({r['tur']})**: {r['dogru_ifade']}\n")
        bulgular = kalintilari_bul({"docs/_sabotaj.md": cizili}, kayit)
        assert not [b for b in bulgular if b["kayit"] == r["id"]], \
            f"{r['id']}: üstü çizili + etiketli metin YANLIŞ YERE yakalandı:\n{cizili}"


def _sabotaj_metni(rec):
    """Kaydın ilk yasak deseninden etiketsiz bir cümle üret."""
    if rec.get("yasak_desenler"):
        return f"Sonuç: {rec['yasak_desenler'][0]} ile doğrulandı.\n"
    return _REGEX_SABOTAJ[rec["id"]]


# Regex kayıtları için elle yazılmış, GERÇEK dokümanlardan alınmış örnekler.
_REGEX_SABOTAJ = {
    "senaryo1-korunuyor":
        "| fixed_discovered - fixed_prune | +0.041, null | Senaryo 1 korunuyor |\n",
    "tahsis-kalitesi-loo-dayanikli":
        "Birincil sayilar n=12: tahsis kalitesi +0.030 (null, LOO-dayanıklı).\n",
}


# --- Geri çekmeden ÖNCEKİ gerçek doküman metinleri (git'ten alındı) -----------
# Bu, kapının regresyon verisidir: kaçan dosyalardaki cümlelerin BİREBİR kendisi.
_TARIHSEL = {
    # K2 öncesi BENCHMARKS.md §C3 (dccb02f^)
    "k2-benchmarks": (
        "SNN'in doğruluk tavanı — \"BPTT'siz taban, BPTT tavanına ne kadar yakın?\" sorusu:\n"
        "\n"
        "| Model | SHD test | Öğrenme | Not |\n"
        "|---|---|---|---|\n"
        "| **NOW-A ssm2 (yerel taban)** | **0.774** | **BPTT'siz** (associative-scan + yerel) "
        "| cap=512, 40 ep, aug var |\n"),
    # K2 öncesi BENCHMARKS.md dürüst-çerçeve paragrafı — desen SATIR SONUNU aşıyor
    "k2-benchmarks-satirasan": (
        "İddia \"NOW-A BPTT'yi yener\" DEĞİL; **\"BPTT'siz + yerel\n"
        "kalarak BPTT bandında\"** — ki asıl tez bu (enerji/yerellik moat'ı).\n"),
    # K2 öncesi CHANGELOG.md:147
    "k2-changelog": (
        "  0.695 (aug yok); NOW-A ssm2 (BPTT'siz) 0.774 → aynı bantta, "
        "yerel-taban rekabetçi. C3.\n"),
    # K2 öncesi PREPRINT_DRAFT.md / teknik_whitepaper.md §3.10
    "k2-preprint": (
        "To place the BPTT-free base learner against a strong reference, we train a standard\n"
        "snnTorch network. It reaches 0.695 test; our BPTT-free ssm2 base reaches 0.774.\n"),
    # M3 öncesi BENCHMARKS.md:3242 (a2ac1a6^)
    "m3-benchmarks": (
        "| **tahsis kalitesi** discovered − prune | +0.030 | [−0.016, +0.076] ⚪ | 0.350 "
        "| 8/12 | temiz | ✅ **Senaryo 1 KESİNLEŞTİ** |\n"),
    # M3 öncesi YOL_HARITASI.md durum hücresi
    "m3-yol-haritasi": (
        "| Self-sizing | tahsis kalitesi **+0.030** (null, LOO-dayanıklı) → "
        "**Senaryo 1 KESİNLEŞTİ**; I1 manşeti **−0.045** |\n"),
    # M sonrası BENCHMARKS.md:3172 (ff43bfc^)
    "m-sonrasi-benchmarks": (
        "| fixed_discovered − fixed_prune | +0.037, null | **+0.041**, CI [−0.026, +0.110], "
        "null | ✅ Senaryo 1 **korunuyor** |\n"),
}


def test_gercek_tarihsel_metin_yakalanir():
    """Geri çekmeden ÖNCEKİ gerçek doküman metinleri — hepsi yakalanmalı.

    Sentetik sabotaj metni kapının kendi diliyle yazılmış olabilir; bu test
    kaçan dosyalardaki BİREBİR cümleleri kullanır (git dccb02f^ / a2ac1a6^ /
    ff43bfc^).
    """
    kayit = kayitlari_yukle()
    kacan = []
    for ad, metin in _TARIHSEL.items():
        if not kalintilari_bul({f"docs/{ad}.md": metin}, kayit):
            kacan.append(ad)
    assert not kacan, f"tarihsel kalıntı YAKALANMADI (kapı bu vakalar için ölü): {kacan}"


def test_satir_asan_desen_yakalanir():
    """Normalize etme gerçekten satır sonunu aşıyor mu (K2'de gerçek vakaydı)."""
    kayit = kayitlari_yukle()
    tek = kalintilari_bul({"docs/a.md": "İddia: BPTT'siz + yerel kalarak BPTT bandında.\n"}, kayit)
    bol = kalintilari_bul({"docs/a.md": "İddia: BPTT'siz + yerel\nkalarak BPTT bandında.\n"}, kayit)
    assert tek and bol, (len(tek), len(bol))


def test_komsu_tablo_satiri_maskeleyemez():
    """Komşu tablo satırının geri-çekme etiketi, yandaki satırı MASKELEYEMEZ.

    Gerçek vaka: EVIDENCE.md K1a tablosunda I1 satırının '🔴 GERİ ÇEKİLDİ'si,
    bir üstteki TAHSİS KALİTESİ satırının etiketsiz 'Senaryo 1 korunuyor'unu
    gizliyordu; ±satır pencereli bir kapı bunu kaçırırdı.
    """
    kayit = kayitlari_yukle()
    tablo = ("| Karşılaştırma | Okuma |\n"
             "|---|---|\n"
             "| TAHSİS KALİTESİ | ✅ **Senaryo 1 (null) korunuyor** |\n"
             "| I1 MANŞETİ | 🔴 **GERİ ÇEKİLDİ** — L3 (n=12) ile kesinleşti |\n")
    bulgular = kalintilari_bul({"docs/a.md": tablo}, kayit)
    assert [b["kayit"] for b in bulgular] == ["senaryo1-korunuyor"], bulgular


def test_ayni_satirdaki_hukum_sutunu_baglamdir():
    """Yanlış cümleyi ALINTILAYIP yandaki sütunda etiketleyen satır yanlış-pozitif olmamalı.

    Gerçek vaka: `docs/NOWA_VS_MAMBA.md` K2 bulgusunu bir tabloda anlatıyor —
    yasak cümle 2. sütunda alıntı, 3. sütunda '🔴 yanlış' hükmü.
    """
    kayit = kayitlari_yukle()
    satir = ("| Dosya | Yazan | Durum |\n"
             "|---|---|---|\n"
             "| `BENCHMARKS.md` | \"NOW-A ssm2 (**yerel taban**)\" | 🔴 **yanlış** |\n")
    assert not kalintilari_bul({"docs/a.md": satir}, kayit)


def test_muaf_dosya_taranmaz():
    kayit = kayitlari_yukle()
    metin = "Sonuç: BPTT'siz ssm2 ile doğrulandı.\n"
    assert kalintilari_bul({"docs/EVIDENCE.md": metin}, kayit)          # taranır
    assert not kalintilari_bul({"tests/fixture_example.md": metin}, kayit)  # muaf
