# Changelog

NOW-A'in tüm dikkate değer değişiklikleri bu dosyada belgelenir.
Biçim [Keep a Changelog](https://keepachangelog.com/tr/1.1.0/) esaslıdır;
sürümleme [Semantic Versioning](https://semver.org/lang/tr/) esaslıdır.

Bu bir **araştırma prototipidir**; sürüm numaraları resmi bir paket sürümünü değil,
kanıt turlarını işaretler. Kayıtlar depo git geçmişinden türetilmiştir (etiket yok).

## [Unreleased]

### 🧾 T4 — son tutarlılık geçişi + gönderim hazırlığı (2026-07-29)

**1 · Kalıntı + sayım kapıları tam koşum.** T1/T2/T3/T5'in değiştirdiği her sayı için.
Sayım kapısı bu turda toplam **26 bayat cümle** yakaladı — hiçbiri elle bulunmadı:
T1'de 8, T5'in defter kaydı eklenince 4, katalog vaka 15 eklenince 9, ve desen
genişletilince **5 tane daha** (aşağıda). Yakalanan dosyalar `archived project briefs`, `results/`,
`README.md` dahil — yani elle taramanın kaçıracağı yerler.

🔴 **Kapının kendi kör noktası bulundu ve kapatıldı.** Kataloğun **başlığı**
~~*"on dört ölçüm hatası"*~~ diyordu ve kapı bunu **kaçırıyordu**: sayım-ismi listesinde
`vaka`/`case` vardı ama `ölçüm hatası` yoktu. Desen dar biçimde genişletildi
(`ölçüm[- ]hata…`, `measurement failures?`) ve **4 kalıntı daha** çıktı
(`README.md` ×2, `PREPRINT_METODOLOJI.md` ×2 — biri **§2'nin başlığı**). ⇒ N1'in
dersinin tekrarı: **kapı, desen listesi kadar geniştir.**

**2 · Aile 5 sınırı — iki makalede de yazılı, ama YANLIŞ dört iş sayılıyordu.**
Her iki makale de *"DSD-SNN, SAFA-SNN, NORACL ve CPG erişilemedi"* diyordu; S1'in
kanonik tablosunda (`docs/LITERATUR_DELTA.md`) **DSD-SNN (satır 12), CPG (satır 6) ve
SAFA-SNN (satır 14) tam metin okunmuş**. Doğru liste: **Bu ve ark. (NeurIPS 2025),
SPEAR (2025), NORACL (2026), *Dynamic spatio-temporal pruning* (Front. Neurosci. 2025)**.
Kaynağı: R1'in *aile taraması* ile S1'in *Δ sayımı* iki ayrı taramaydı ve R1'in
listesi S1'in sayısıyla birlikte kopyalanmıştı. Düzeltildi; *"koşmamışlar"* değil
*"bu taramada doğrulanamadı"* ifadesi korundu, ve boşluğun **bizim kendi budama
kriterimizin ailesinde** olduğu iki makalede de açıkça yazıldı.

**3 · `docs/submission checklist` oluşturuldu** — **11 insan-kararı maddesi**
(3 kapanmış + 5 arXiv + 5 Zenodo, ayrıca 5 teknik geçiş + 6 bilerek açık sınır +
4 "yapılmayacak"). ⚠ Yazar maddesi **kapandı** (`1f41b94`); açık kalan **tek gerçek
bloker arXiv onaylayıcısıdır** ve o kod değil **kişi** gerektirir. İkinci sırada
Zenodo veri paketi **SHA-256**'sı — şu an yok ve yüklemeden önce üretilmeli.

**4 · `YOL_HARITASI.md` kategori değiştirdi.** F0/F1/F2 kapandı; kalan her şey
**"yapılacak iş"** listesinden **"dış kaynak / insan kararı bekleyen"** listesine
taşındı: F3 (donanım erişimi), F4 (saha verisi), gönderim, md. 2.8 (kalıntı taraması
kapsamı 8/18) ve md. 2.9 (R2 post-hoc replikasyonu, bilinçli ertelendi). ⚠ Bu bir
*"bitti"* ilanı **değil**, bir kategori değişimidir ve öyle yazıldı.

**5 · Kontrol listesi 15 → 19 madde.** Eklenenler: md. 17 (CI'ı yalnız kendi testiyle
kıyasla — T5), md. 18 (**iki protokol anlaşmıyorsa üçüncüsünü hakem olarak koşma** —
anlaşmazlığın kendisi ölçülmüş bir sonuçtur), md. 19 (bir sınır yazarken aynı veriden
karar-ilgili okumayı da çıkar — T2).

**CI tam yeşil:** `compileall` · `ruff` · `pytest` (0 fail) · `nowa_env` · `core.py` ·
sayım kapısı · kalıntı kapısı · eşleşen-test kapısı.

### 🔬 T5 — "CI ↔ p çelişkisi" bir PROSEDÜR KARIŞIMIYDI (katalog vaka 15) (2026-07-29)

**Yeni koşum YOK — mevcut `r2_crit_*.jsonl`, sıfır GPU.**

`docs/EVIDENCE.md` §C3 R2/H3'te bir karar satırı dört turdur şöyle etiketliydi:
~~*"Δ = −0.045 CI [−0.080, −0.010] 0-DIŞI ama p = 0.0522 → **CI ↔ p ÇELİŞKİSİ** →
kesinleştirilemez"*~~. **Çelişki yoktu.** İki sayı aynı istatistiği test etmiyordu:

| Prosedür | Ne test ediyor | p |
|---|---|---|
| bootstrap CI [−0.080, −0.010] | eşleşmiş farkın **ORTALAMASI** | — (birincil kanıt) |
| **işaret-çevirme permütasyonu** | **ortalama** — ⭐ CI'ın **eşleşen** testi | **0.0376** |
| Wilcoxon işaretli-sıra | **SIRALAR** (büyüklüğü atar) | 0.0522 |
| işaret testi (9/12) | yalnız işaret | 0.1460 |

Dördü de bağımsız yeniden üretildi. Kaynak kesin: `0.0522` =
`stats.wilcoxon_signed_rank`; CI = `stats.paired_bootstrap_diff`.

**Kanonik çift `engineering methodology contract`'ye yazıldı:** `paired_bootstrap_diff` +
`sign_flip_permutation` (yeni, n ≤ 20'de tam 2ⁿ). Wilcoxon **ikincil** ve öyle
etiketleniyor; raporlar iki p'yi **ayrı sütun** basıyor (`perm=` / `wilc=`).
`moat_aggregate.ci_p_notu` anlaşmazlığı üç duruma ayırıyor: gerçek çelişki /
prosedür farkı / uyum.

🔴 **Etiket kalktı ama satır GÜÇLENMEDİ — ve düzeltme bizim ALEYHİMİZE:** ayakta
duran bulgu, kör takvimde aktiviteye bağlı budamanın doğruluğu **0.045 DÜŞÜRDÜĞÜdür**;
prosedür karışımı apoptozun doğruluk maliyetini **gizliyordu**. Üç sınır yazıldı:
aynı yön **9/12** (12/12 değil), işaret testi **null** (0.146), etki
**tutarlılıktan değil BÜYÜKLÜKTEN** geliyor (negatifler −0.152/−0.125/−0.110,
pozitifler +0.061/+0.034/+0.011).

⭐ **Düzeltme VACUOUS DEĞİL — aynı araç bir satırı düşürdü, bir diğerini doğruladı:**

| Satır | Eşleşen test | Sonuç |
|---|---|---|
| R2 `act − mag` | perm **0.0376** ≤ 0.05 | ✅ etiket **kalktı** |
| M2 tahsis kalitesi (blok-ort.) | perm **0.047** ≤ 0.05 | çelişki gerekçesi düştü, ama **protokol bağımlılığı + 1/12 LOO** duruyor → sonuç **değişmedi** |
| O2c H3 `disc − prune` | perm 0.0273 / 0.0415 / 0.0019 | "n=24'te çelişki çözüldü" ifadesi düzeltildi: **hiç çelişki yoktu**, n=24'ün getirdiği **güç** |
| **M2 I1 manşeti** (blok-ort.) | perm **0.087 > 0.05** | 🔴 **GERÇEK çelişki** → L3'ün geri çekmesi **AYAKTA**, artık doğru gerekçeyle |

🔴 **İkinci transkripsiyon hatası (T2'nin kardeşi): `magk` budaması satırı "aynı yön
1/12" yazıyordu → doğrusu 11/12.** Sebep aynı: rapor yalnız *"pozitif"* sayısını
basıyordu ve Δ **negatif** olan satırlarda dönüştürme okuyucuya kalıyordu. Rapor artık
**"AYNI YÖN"** sayısını doğrudan basıyor. **Depo geneli tarandı** (Δ işareti ↔ kesir
tutarlılığı, tüm `.md`): bu iki satır dışında **üçüncü vaka çıkmadı**; yanlış-pozitif
dönen `live − all` satırı (1/12) **doğrudur** (12 tohumun 10'u bit-eş).

**Katalog vaka 15 eklendi** — *"bir CI'ı yanlış test ailesiyle kıyaslamak"*. §14'ün
**aynadaki görüntüsü**: orada gerçek bir sonuç yanlış **eksenden** alınmış gürültüyle
zayıflatıldı, burada yanlış **aileden** alınmış bir p ile bastırıldı. ⚠ İkisi de
**dış inceleme** tarafından yakalandı, kendi kapılarımızla değil — bu vaka serisinin
kendi kör noktasıdır ve yazıldı.

**Kanonik sayılar güncellendi:** 12 geri çekme + 4 daraltma = 16 iddia · **15 vaka** ·
18 defter kaydı. ⚠ T1'in kapısı bu değişimde **13 bayat cümleyi** yakaladı
(`archived project briefs`, `results/`, `README.md` dahil) — defterin canlı olduğunun kanıtı.

**Kapı:** `tests/test_matched_test_pair.py` (9 test, iki yönlü: gerçek çelişki
bildiriliyor · prosedür farkı çelişki diye bildirilmiyor · uyuşan satır susuyor ·
R2 regresyonu · I1 karşı örneği).

### 📐 T2 — `act − magk`'ın KARAR-İLGİLİ okuması + bir transkripsiyon hatası (2026-07-29)

**Eklenen sayı (yeni koşum YOK — mevcut `s2_criterion_sens.jsonl`, sıfır GPU).**
Dokümanlar S2'nin sınırını *"tek blok noktasında işaret güvenilir değil"* diye
yazıyordu; doğru, ama blok boyutunu kontrol **etmeyen** bir uygulayıcıya
*"bu kriter yazı-tura"* diye okunuyor. Aynı 120 koşumun **hücre düzeyi** bunu ölçer:

| Soru | Sayı |
|---|---|
| Blok seçimi üzerinden **ortalamada**? | **+0.107** CI [+0.075, +0.139], p = 0.0005, **12/12 tohum**, LOO temiz |
| **Tek, keyfi** bir blok noktasında? | **49/60 hücre = %82**, medyan **+0.098**, en kötü **−0.140**, beraberlik 0 |

Offset kırılımı: −4: 8/12 · −2: 9/12 · 0: 11/12 · +2: 9/12 · +4: 12/12.
⚠ **%82 bir ORAN, test DEĞİL** ve öyle raporlanıyor: 60 hücre bağımsız değil (tohum
başına 5), üzerine p kurulamaz; çıkarım tohum düzeyindeki eşleşmiş CI'da kalır.
İki sayı **birlikte** yazılır — yalnız birincisi over-claim, yalnız ikincisi
under-claim üretir.

🔴 **Ve bir transkripsiyon hatası bulundu: ~~5~~ → 6.** Beş doküman *"12 tohumun
5'inde bir offset negatife iniyor"* diyordu; ham log (`s2_criterion_sens.log`, aynı
turda commitli) **altı** tohum gösteriyor: **5, 6, 7, 8, 10, 11**. Sayı elle
aktarılmıştı — T1'in sayım hatasıyla **aynı sınıf**. Düzeltildi: `docs/EVIDENCE.md`,
`docs/METODOLOJI_KATALOG.md`, `docs/LITERATUR_KONUM.md`, `docs/PREPRINT_DRAFT.md`,
`docs/PREPRINT_METODOLOJI.md`, `engineering methodology contract`, `docs/YOL_HARITASI.md` — eskisi
`~~üstü çizili~~` bırakıldı.

**Kalıcı düzeltme:** sayı artık toplayıcıdan **türetiliyor**
(`run_s2_criterion_sens._cell_stats` → rapora "HÜCRE DÜZEYİ (T2)" bloğu). Elle
yazılan sayı yeniden kayar; bu maddenin asıl çıktısı `_cell_stats`'tir.
⚠ Mevcut hiçbir sayı değişmedi: G1 geçerlilik kapısı offset 0'da R2'yi hâlâ 12/12
birebir üretiyor, Δ +0.109 / +0.107 aynı, bütçe 1.0015 · havuz 1.0000 · okuma 0.

### 🔢 T1 — SAYIM TAKSONOMİSİ: depoda altı farklı sayı dolaşıyordu (2026-07-29)

**Ölçülen sorun.** Aynı olgu üç farklı isimle sayılıyordu ve **altı** farklı sayı
canlıydı: `RETRACTIONS.json` **7**, `PREPRINT_DRAFT.md` tablosu **8**, `CHANGELOG.md:38`
~~*"dokuz geri çekme"*~~, `YOL_HARITASI.md:253` çalışma başlığı ~~*"Nine Retractions"*~~,
`REPRODUCE_ALL.md` §3 tablosu **13 satır**, katalog + makale başlığı **14**. Sebep
sayma hatası değil **terim karışıklığıydı**.

**Yapılan.** Üç terim tanımlandı (`engineering methodology contract` dürüstlük sözleşmesi) ve
`docs/RETRACTIONS.json` kanonik **sayım defteri** hâline getirildi
(`_sayim_sozlesmesi`: terimler + dahil etme ölçütü + sayma kuralı):

| Terim | Kanonik sayı | Kaynak |
|---|---|---|
| **geri çekme** — iddia yanlıştı, geri alındı | **11** | `RETRACTIONS.json` `kategori` |
| **daraltma** — iddia ayakta ama koşullandı | **4** | `RETRACTIONS.json` `kategori` |
| **vaka** — katalogdaki hata-**sınıfı** kaydı | **14** | `METODOLOJI_KATALOG.md` `## N ·` |

Defter **7 → 17 kayda** çıktı (deftere girmemiş 10 iddia makine-okunur kayda taşındı);
**17 kayıt ≠ 15 iddia** çünkü aynı iddianın birden çok söylenişi ayrı kalıntı-deseni
ister (`ayni_iddia` alanı sayımdan düşer — M2'nin üç söylenişi tek iddiadır).

**Kapı** — `tests/test_count_consistency.py`: dokümanlardaki her sayım ifadesi kanonik
kaynakla karşılaştırılır (Türkçe **ve** İngilizce; N1'in dil-kapsamı dersi). İki yönlü:
yanlış sayı yazılınca kırılıyor (her tür için ayrı sabotaj), doğru sayı geçiyor,
`~~üstü çizili~~` tarihsel sayı muaf ama **çizgisiz hâli yakalanıyor**. Kapı ilk
koşumunda **8 canlı uyuşmazlık** buldu — ve yazım sırasında `engineering methodology contract`'ye eski başlığı
çizgisiz alıntılayan **kendi satırımı** da yakaladı.

🔴 **Başlıktan sayı ÇIKARILDI** — gerekçe: ~~*"Fourteen Retractions from One Codebase"*~~
katalogun **vaka** sayısını "retraction" diye sunuyordu; doğrusu 12 geri çekme + 4
daraltma. Sayının doğrusunu yazmak da mümkündü ama sayı **her turda kayıyor** ve
başlık kaymamalı. Yeni başlık: *"Measurement Failure Modes in Dynamic-Architecture
Continual Learning: A Case Series from One Codebase"*; kesin sayılar özette ve §2'de.

⚠ **Ölçülmüş kör nokta (yazılıyor, gizlenmiyor):** 17 kaydın yalnız **7'si** kalıntı
taramasına giriyor. Yeni 10 kayıt `kalinti_taramasi: false` + zorunlu gerekçe taşıyor
(`test_tarama_disi_kayit_gerekce_ister` gerekçesiz susturmayı engelliyor). Desen
yazmak her iddia için ayrı yanlış-pozitif taraması gerektiriyor — `0.774` ve `14×`
depoda **meşru** bağlamlarda da geçiyor. Açık iş: `YOL_HARITASI.md` md. 2.8.

### 🔴 R turu — mekanizma literatürde YENİ DEĞİL; katkı METODOLOJİYE kaydı (2026-07-28)

P turundan sonra ayakta kalan tek pozitif mekanizma iddiası (*kademeli büyütme +
aktiviteye bağlı budama*) ilk kez literatüre karşı konumlandı.

**R1 — literatür taraması** (`docs/LITERATUR_KONUM.md`, beş aile, 25 birincil referans;
koşum yok). İddia bileşenlerine ayrıldığında **her biri yayınlanmış**:
kademeli kapasite takvimi → Zhu & Gupta 2017 (arXiv:1710.01878) — üstelik *"kararı
takvimle değiştirmek"* onların **kurucu** fikri; aktivite/spike-oranı kriteri → Bu ve
ark. NeurIPS 2025 + SNN budama hattı; büyüt-sonra-buda sürekli öğrenmede → DSD-SNN 2023,
CPG 2019, Maile 2022. ⇒ **katkı sınıfı** *yeni yöntem* → **yeni bağlamda doğrulama**.

🔑 **Turun en önemli bulgusu:** J1b (karıştırma), P2 (kör takvim) ve P2b (şekil)
sonuçlarımızın **birebir karşılığı budama literatüründe ağırlık düzeyinde ZATEN
ölçülmüş** — Liu 2019 (1810.05270) sıfırdan-eğit ≙ `fixed_discovered`; **Frankle 2020
(2009.08576) maske karıştırma ≙ `fixed_shuffled`**; Liu 2022 (2202.02643) rastgele
budama ≙ `s5_blind_fixed`. Bağımsız yeniden keşif — yayında **kendimiz yazmalıyız**.

⭐ **İki gerçek boşluk kaldı, ikisi de metodolojik:** (B1) bütçe **ve havuz** eşleşmeli
kör takvim kontrolü bu taramada bulunamadı — Maile 2022 preset takvim koşuyor ama
bütçeyi eşleştirmediğini kendi yazıyor (*"Comparing the cost of growing networks to that
of static networks is difficult"*, deponun 2026-07 bütçe confound'unun literatürdeki
açık ifadesi); (B2) σ_konfig vs σ_tohum ayrıştırmasına karşılık bulunamadı.
⚠ Tarama sınırı yazıldı: DSD-SNN/SAFA/NORACL/CPG tam metinleri bu oturumda metne
çevrilemedi → *"koşmamışlar"* **denmedi**, *"bu taramada doğrulanamadı"* yazıldı.

**R3 — metodoloji kataloğu** (`docs/METODOLOJI_KATALOG.md`): dokuz vaka, her biri
bir hata sınıfı, ölçülen sapmasıyla — eşleşmemiş bütçe (2.03×/3.0×) · saman-adam
baseline · test kümesinde epoch seçimi (+0.035) · yanlış mekanizma etiketi ·
koşumlar-ARASI bütçe farkı (~%8) · aykırı-tohum duyarlılığı · ölçüm çözünürlüğü
(σ_konfig/σ_tohum 1.71×) · kararı etkisinden ayırmama (+0.005 null) · düzeltmeyi ablate
etmemek (4,1× bütçe). Ek dört vaka + 15 maddelik **taşınabilir kontrol listesi** (T'de 19'a çıktı) + araç
tablosu. Kalıntı kapısı **kataloğun kendisinde** 2 etiketsiz iddia yakaladı (`b711ab7`).

**R4 — metodoloji makalesi iskeleti** (`docs/PREPRINT_METODOLOJI.md`): altı bölüm, beş
figür, her bölüm için hangi log. En özgün parça §3 (ölçüm çözünürlüğü çerçevesi).

**R2 / R2b — budama KRİTERİ ölçüldü** (ön-kayıtlar `35f3686`, `b435e8f`; ikisi de
sonuçlardan **ayrı ve önce**). Ayıran kontrol: aynı kör takvim (80,112,64,48,48),
aynı bütçe (44k), aynı havuz (768), aynı eşik kuralı — tek değişen apoptoz skoru.
**G1 geçerlilik kapısı:** `act` kolu P2'nin `p2_blind_fixed`'ini **12/12 birebir**
üretti; budama yapmayan `fixed_large`/`fixed_small` tüm kollarda bit-eş.

- **Birincil metrik SAYIM:** boy-eşleşmeli örtüşme **%69,9** (rastgele %51,1 →
  κ = 0.39) ⇒ kriterler korele ama özdeş değil, kontrol **vacuous değil**.
- Aktivite için ayarlı eşik magnitüde uygulanınca **12/12 tohumda 0** nöron budandı
  → kol `no_prune`'a dejenere; sayı-eşleşmeli `magk` kolu tam bu yüzden ön-kayıtlıydı.
- ✅ **`act` − `magk` = +0.120 CI [+0.089, +0.153], p < 0.0001, 23/24, LOO temiz** —
  bağımsız tohumlarda **doğrulandı** (keşif 0–11 +0.109; doğrulama 12–23 **+0.132**,
  nokta tahmini daha büyük + CI daha dar) ve **spec'e dayanıklı** (ölü fan-in
  satırları sayılsın/sayılmasın: −0.001 null).
- 🔴 **Ama üç sınır iddiayı daraltıyor:** (a) **budamamak ikisinden de iyi** —
  `no_prune` 0.442@352 > `act` 0.397@172 > `magk` 0.289@171 ⇒ budama doğruluk için
  değil **parametre verimliliği** için ödenen bir bedeldir ve aktivite kriteri o bedeli
  **3.4× ucuzlatıyor** (−0.045 vs −0.153), kazanca çevirmiyor; (b) NOW-A'i
  literatürden **ayırmaz** (aktivite budaması yayınlanmış hat → katkı karşılaştırmalı);
  (c) ⚠ **S2 (2026-07-28) düzeltmesi:** ~~+0.120, M1'in tohum-içi yayılımıyla (0.123)
  **aynı mertebede**~~ — kıyas **yanlış eksendeydi** (0.123 eşleşmemiş tek kol, +0.120
  eşleşmiş kontrast); ~~blok-duyarlılık taraması **koşulmadı**~~ → **koşuldu**
  (120 koşum, ön-kayıt `77cd9bf`). Ölçülen eşleşmiş yayılım **0.205** (tek-kollu
  `act` 0.115'ten büyük) → uyarının sonucu ayakta, gerekçesi düzeltildi. Doğru ifade:
  tek blok noktasında işaret güvenilir değil, **blok-ortalamalı** fark güvenilir
  (+0.107 CI [+0.075, +0.139], 12/12, LOO temiz).
- ⚠ Ön-kayıtlı öngörülerin tutup tutmadığı **tek tek** yazıldı: H1/H2/H5 tuttu,
  **H3 (doğruluk NULL) yanlışlandı**, H4'ün *"daralacak"* yarısı tutmadı.

⇒ **Ayakta kalan iddianın son hâli:** *kademeli büyütme takvimi **doğruluğu** taşır;
aktiviteye bağlı budama **parametre verimliliği** mekanizmasıdır.* İki bileşen artık
ayrı ayrı ve **farklı metriklerle** savunulur.

**R5 — doküman hizalaması + kapı genişletmesi.** P2'nin geri çekmesi **dört canlı
kalıntı** bırakmıştı ve kapı onları **kaçırıyordu**, çünkü desen listesi iddianın tek bir
söylenişini içeriyordu:
`docs/EVIDENCE.md:1915` (*"hiperparametre ortadan kaldırma"*) · `docs/PREPRINT_DRAFT.md:95`
(*"hyperparameter elimination"*, **İngilizce**) · `companion project summary:60-62`
(*"gereken kapasitenin veriden bulunması"*) · `companion project summary:139`
(*"kapasiteyi çalışma-zamanında veriden bulur"* — **kapı genişletildikten SONRA**
yakalandı). Dördü de `~~üstü çizili~~` + düzeltmeyle etiketlendi; `RETRACTIONS.json`'a
5 yeni desen + 2 regex + İngilizce izinli bağlam eklendi.
⚠ **Ders (`senaryo1-kesinlesti` kaydının İngilizce notuyla aynı sınıf):** bir yasak desen
yazarken iddianın depoda geçen **tüm söylenişlerini** grep'le topla — kapı, desen listesi
kadar geniştir. Genişletme sonrası depo yeniden tarandı, yanlış-pozitif çıkmadı.
Ayrıca `docs/NOWA_VS_MAMBA.md` §3'te apoptoz satırındaki ~~"gerçek ve bize ait"~~ R1'e
göre düzeltildi (Mamba'ya karşı fark ≠ literatüre karşı yenilik) ve **FAZ 2 iki hatta
ayrıldı** (mekanizma / metodoloji; metodoloji öncelikli).

### 🔴 P turu — ARAMA KARARININ ölçülebilir değeri YOK (2026-07-28)

O turu rahatsız edici bir gözlem bırakmıştı: daha **az** arama → daha **küçük** ağ →
daha **iyi** sonuç (`s4_pass1`). P turu bunu bir kontrole çevirdi: aynı kademeli
büyütmeyi **karar almadan** koş.

**P1 — `s4`'te karar sinyali bozuldu mu? HAYIR.** Yeni koşum gerekmedi (bütçe-nötr,
sıfır GPU): mevcut O logları 240 iz taşıyor, eşleşme birimi (tohum, görev) → 120 çift.
Δ(ham std: `s4` − baseline) = **+0.022 CI [−0.010, +0.054] null** · Δ(yumuşak std) =
**+0.002 CI [−0.010, +0.014] null**; H1b eşiği (< 0.15) dört koşumda da tutuyor.
⇒ `GROW_PASSES` 3 → 1 sinyali **bozmuyor**; H1b'nin arama payını **4,1×** artıran
düzeltmesinin sinyal kalitesinde ölçülebilir karşılığı yok.

**P2 — kör takvim (`s5_blind_*`).** ⭐ Ön-kayıt sonuçlardan **ayrı ve önce** commitlendi
(`bc865e9` → `a2ceb2f`; P3'ün O2c'de düzelttiği eksik burada tekrarlanmadı).

- **G1 geçerlilik kapısı:** `s5_blind_matched`, `s4`'ü **12/12 tohumda birebir** üretti
  (ACC, bloklar, etkin nöron, döngü bütçesi). 🔑 **ARAMA KARARI BEDAVADIR** — karar
  okuması `learn=False`'tur; "arama payı" kararın değil, büyüme döngüsündeki **eğitim
  geçişlerinin** maliyetini ölçüyor (yeni: `engineering methodology contract` tuzak 13).
- **G2 karar (ön-kayıtlı öngörü NULL → TUTTU):** Δ(adaptive `s4` − `s5_blind_fixed`) =
  **+0.005 CI [−0.038, +0.052]** ⚪ null, p = 0.9097, 6/12, LOO-dayanıklı. Takvim
  **sızıntısız** türetildi (kaynak tohum 12–23, test 0–11).
- **G3 sayım:** kör kollarda karar okuması **0**, arama payı **%0** — ⚠ muhasebe
  ifadesidir, döngü bütçesi (7663) **duruyor** (`grow_loop` sütunu).

**P2b — takvimin ŞEKLİ önemli mi? Ölçülemiyor.** Üniform 70×5 vs 80,112,64,48,48 →
Δ = **+0.002 CI [−0.031, +0.039]** ⚪ null, LOO-dayanıklı. ⚠ Ama tek-hamlede-aç
protokolünde aynı soru 0-dışıydı (O2c H3: +0.065, n = 24) → **senaryo ataması
protokole bağlı, kesinleştirilmez.**

🔴 **`RETRACTIONS.json`: `self-sizing-arama-karari-deger-uretiyor`.**
~~"Self-sizing kapasiteyi hiperparametre olmaktan çıkarır / doğru boyutu veriden
bulur"~~ → çalışma-zamanı kararının ölçülebilir değeri yok; doğru boyut **çevrimdışı
bir kez** sabitlenebiliyor. Kapı **9 kalıntı** buldu (7 dosya) — ikisi (`docs/
DONANIM_KAPASITE.md`, `docs/EVIDENCE.md:291`) elle taramada kesinlikle kaçardı.

✅ **Ayakta kalan iddia: kademeli büyütme + aktiviteye bağlı budama** (~350 nöron
toplam, `fixed_prune`/`fixed_large`'a karşı ölçülmüş). Küçülen şey iddianın **kapsamı**,
gücü değil.

**P3 — O2c'nin "ön-kayıtlı" ifadesi yumuşatıldı (8 dosya, SAYILAR DEĞİŞMEDİ).**
`run_o2_confirm.sh` ve sonuçları aynı commit'te (`f374b68`) → ön-kayıt git geçmişinden
doğrulanamıyor. İfade **"bağımsız tohumlarda doğrulama (12–23)"** oldu + sınır notu.

### ⭐ O1/O2/O2b — ARAMA MALİYETİ: pay %69,8 → %2,6, ve boşluk bir takvimde kapandı (2026-07-28)

J2 "adaptive bütçesinin %69,8'i mimariyi ararken gidiyor" diyordu ve bu, dosyanın en
sağlam satırı olan −0.075'lik geriliği açıklıyordu. O turu bu payı **düşürdü** ve
düşürmenin ne işe yaradığını ölçtü. ⭐ **Birincil metrik SAYIMdır** (`learn=True`
çağrıları) → M1'in ölçüm-çözünürlüğü uyarısının **dışındadır**; doğruluk ikincildir.

**O1 — arama neden pahalı?** Yeni kol `fixed_disc_frac` (`--disc-budget-frac`): aynı
bulunan mimari, ama görev bütçesinin yalnız %30,2'si (kasten eşleşmesiz, ayrı raporlanır).

| Kol | bütçe | ACC (12 tohum) |
|---|---|---|
| `fixed_disc_frac` (%30,2 bütçe) | 13.607 | 0.210 ± 0.073 |
| **NOW-A_adaptive** (%100, %69,8'i aramada) | 44.299 | **0.328 ± 0.080** |
| `fixed_discovered` (%100, arama yok) | 44.299 | 0.403 ± 0.053 |

- Δ(adaptive − disc_frac) = **+0.118** CI [+0.080, +0.154] 🔴 p = 0.0010, LOO-dayanıklı
- **H-a (eskiyen eğitim) ELENDİ**; **H-b (yetersiz nihai eğitim) tek başına yetmiyor**;
  **H-c zayıf**. Doğru ifade: arama bütçesinin değeri **pozitif ama alt-doğrusal** —
  adaptive'in *etkin* eğitim bütçesi nominalin **≤ %73'ü** (~%27 ek yük). ⚠ Üst sınır.

**O2 — beş arama takvimi × 12 tohum** (`SearchPlan`; bütçe/apoptoz/plato ölçütü sabit):

| Takvim | arama % | okuma | bulunan cap | etkin | ACC adaptive |
|---|---|---|---|---|---|
| baseline | 69,8 | 30,8 | 492 | 243 | 0.328 ± 0.080 |
| `s1_coarse` | 24,0 | 10,0 | 640 | 375 | 0.341 ± 0.064 |
| `s2_exp` | 46,4 | 19,4 | 631 | 360 | 0.359 ± 0.051 |
| `s3_warm` | 10,6 | 8,0 | 640 | 386 | 0.279 ± 0.078 |
| `s3_s1` | **2,6** | 2,0 | 640 | 395 | 0.356 ± 0.069 |
| **`s4_pass1`** | 17,0 | 21,8 | **348** | **167** | **0.402 ± 0.039** |

- ✅ **Kabul ölçütü (<%40) 4/5 takvimde tuttu**; en düşük %2,6 (**26,8× düşüş**).
- 🔴 **~~"Pay düşerse boşluk doğrudan kapanır"~~ GERİ ÇEKİLDİ** (`RETRACTIONS.json`:
  `arama-payi-dusunce-dogrudan-kapanir`): boşluk −0.075/−0.051/−0.020/**−0.113**/
  −0.036/+0.024 ile **monoton değil**. `s3_warm` payı %10,6'ya indirdiği hâlde boşluğu
  **büyüttü** — sıcak başlangıç kapasiteyi monoton yukarı itip mimariyi `[128]×5`'e
  **dejenere** ediyor (aynı dejenerasyon `s1_coarse`/`s3_s1`'de de var).
- 📏 Bedava gürültü ölçümü: o üç takvim **aynı** mimariyi buluyor (`fixed_discovered`
  birebir 0.392) ama `adaptive`'leri 0.279/0.341/0.356 → **0.077 yayılım**, M1'in
  tohum-içi 0.123'üyle aynı mertebede.

**O2b — `s4`'ün kazancı nereden? Üç kontrol.**

1. **"Küçük ağ" açıklaması ELENDİ.** `ctrl_pat1` (sabır 2→1, pass 3) **daha küçük** ağ
   buluyor (321 < 348) ama ACC 0.335 (baseline düzeyi). Okuma (21,8 ≈ 20,1) ve mimari
   kalitesi (−0.015 null) eşitken, arama payı %17 vs %48,3 olan kol **Δ = +0.068**
   CI [+0.026, +0.112] p = 0.0244 (LOO temiz) önde → **kaldıraç arama payıdır**.
2. **M2 blok-ortalamalı protokol** (geçerlilik: offset 0 **12/12 birebir**): arama
   maliyeti +0.024 → **+0.016**, her iki protokolde de **null** → boşluğun kapanması
   **protokolden bağımsız**. ⚠ Tahsis kalitesi tek-noktalıda **CI ↔ p çelişkisi**
   taşıyor (CI 0-dışı, p = 0.0640) → kesinleştirilmez. ⚠ `adaptive` ortalanamadığı için
   O2'nin manşeti bu protokolle düzeltilemez.
3. **J1b karıştırma kontrolü `s4` için** (`run_alloc_control.py` artık `--pool-match`):
   Δ(karıştırılmış − bulunan) = **−0.011** CI [−0.048, +0.022] null, p = 0.7788 →
   **H-ŞEKİL yine geçerli**; tahsis kalitesi 0-dışına dönse bile *"talep-güdümlü
   eşleşme"* **desteklenmiyor**. J1b'nin n = 6 bulgusu n = 12'de tekrarlandı.

**O2c — BAĞIMSIZ TOHUMLARDA DOĞRULAMA (yeni tohumlar 12–23).** `s4` altı konfigürasyon
arasından **aynı** 12 tohumda seçildiği için seçim yanlılığı taşıyordu; hipotezler
sabitlenip yeni tohumda tekrarlandı (L3 deseni). ⚠ **P3 (2026-07-28) ifade
düzeltmesi:** burada önce ~~"ÖN-KAYITLI DOĞRULAMA"~~ yazıyordu — `run_o2_confirm.sh`
ile sonuçlar **aynı commit'te** (`f374b68`) olduğu için ön-kayıt git geçmişinden
doğrulanamıyor; hipotezler O2 commit'inde (`dcf57da`) kayıtlıydı ama ayrı bir
ön-kayıt artefaktı commitlenmedi. **Sayılar değişmedi.**

| | keşif (0–11) | doğrulama (12–23) | **birleşik n = 24** |
|---|---|---|---|
| arama payı `s4` / baseline | %17,0 / %69,8 | **%17,0** / %65,9 | — |
| **H1** adaptive − adaptive_baseline | +0.074 🔴 | **+0.082** 🔴 p=0.0010 | **+0.078 [+0.051,+0.105]** 🔴 p=0.0001, 21/24, LOO temiz |
| **H2** adaptive − `fixed_large` | +0.032 🔴 | **+0.048** 🔴 p=0.0210 | **+0.040 [+0.019,+0.059]** 🔴 p=0.0016, 20/24, LOO temiz |
| **H3** tahsis kalitesi | +0.069 ⚠ p=0.064 | +0.060 ⚠ p=0.052 | **+0.065 [+0.030,+0.099]** 🔴 p=0.0025, LOO temiz |
| arama maliyeti adaptive − `discovered` | +0.024 ⚪ | +0.035 ⚠ | +0.029 ⚠ p=0.119, **14/24** |

- ✅ **H1/H2 doğrulandı** (doğrulamada nokta tahmini daha büyük, CI daha dar);
  **H3'ün CI ↔ p çelişkisi n = 24'te çözüldü**.
- ⚠ **Arama maliyeti KESİNLEŞTİRİLMEZ:** boşluk **negatif olmaktan çıktı** ama
  *pozitif olduğu* gösterilemedi → "boşluk kapandı" denir, "adaptive kendi mimarisini
  geçiyor" **denmez**.
- 🔴 **~~"Self-sizing'in ölçülebilir doğruluk katkısı yok"~~ ARAMA TAKVİMİNE BAĞLI
  hâle geldi** (`RETRACTIONS.json`: `self-sizing-olculebilir-katki-yok`): `s4`
  takviminde adaptive `fixed_large`'ı **+0.040** ile geçiyor (n = 24, LOO temiz) ve
  bunu **166 etkin nöronla** yapıyor (fixed_large 320). ⚠ Ama karıştırma kontrolü
  hâlâ null → *talep-güdümlü eşleşme* iddiası **hâlâ desteklenmiyor**.
- 🔑 **Nedensel okuma:** %69,8'lik arama payı bir doğa yasası değil, **H1b'nin
  hiperparametre seçiminin** sonucuydu (blok başına 1 → 3 pass; H1b kendi notunda
  *"bu bütçeyi ARTIRIR"* diyordu). 30,8×3 / 21,8×1 = 4,24× ≈ 69,8/17,0 = 4,1×.

**Kapı kör noktası (dürüstlük).** `self-sizing-olculebilir-katki-yok` kaydı yazılırken
`tests/test_retraction_residue.py` iki gerçek kalıntıyı (`docs/NOWA_VS_MAMBA.md:120`,
`companion project summary:52`) **kaçırdı**: iddia, içinde **başka** bir geri-çekme etiketi
(`~~`) bulunan tek bir tablo hücresine sıkışmıştı → genel izinli bağlam kapıyı
maskeledi (N1'de öngörülen sınır, ilk kez canlı tekrarladı). Ayrıca kapı **Türkçe-only**
olduğu için `technical overview docs:332`'deki İngilizce *"Scenario 1 confirmed"*
kalıntısı (M2 turundan kalma) bugüne dek görülmemişti. İkisi de düzeltildi; kayıtlara
İngilizce desenler ve kör-nokta notları eklendi.

**İç geçerlilik:** `fixed_small`/`fixed_large` beş takvimde **bit-eş** (arama
takviminden bağımsız olmaları gerekiyordu); O1'in 5 ana kolu K1a/L3 sayılarını
**12/12 tohumda birebir** üretti; blok-duyarlılık offset 0 kapısı **12/12 birebir**.

Kapı: `tests/test_search_strategy.py` (11 test — `baseline` yolunun bit-eşliği,
okuma sayımları, sıcak sıçramanın kapasiteyi yukarı ittiği). Loglar: `o1_hb.log`,
`o2_report.log`, `o2_ctrl_report.log`, `o2_s4_block_avg.log`, `o2_s4_alloc_control.log`.

### 🔴 M1/M2 — ÖLÇÜM ÇÖZÜNÜRLÜĞÜ: konfigürasyon uçurumu GENEL, tohum 4'e özgü değil (2026-07-27)

L2 tohum 4'te ±2 nöronluk blok değişiminin doğruluğu 0.284 kaydırdığını ölçmüştü.
`benchmarks/run_block_sensitivity.py` bunu 12 tohuma genelleştirdi (her tohumun kendi
blok boyutu etrafında 5 nokta, bütçe ve havuz sabit; geçerlilik kapısı: offset 0
K1a/L3'ün kayıtlı değerini **12/12 tohumda birebir** üretti).

| | `fixed_prune` | `fixed_discovered` |
|---|---|---|
| medyan tohum-içi yayılım | **0.123** | **0.114** |
| aralık | 0.064 … 0.284 | 0.057 … 0.167 |
| **yayılım ≤ 0.05 olan tohum** | **0/12** | **0/12** |
| σ_KONFİGÜRASYON / σ_TOHUM | **1.71×** (0.0609 / 0.0355) | **2.09×** (0.0463 / 0.0221) |

- 🔴 **Senaryo "uçurum tohum 4'e özgü" ELENDİ:** arenanın en kararlı tohumu bile 0.064
  geziniyor (karar mertebesi ±0.05'in üstünde). Tohum 4 aykırı değil, dağılımın ucu.
- ⭐ **Tablolardaki "± tohum" yayılımının varyans olarak %75–81'i tohum farkı değil,
  deneycinin keyfi blok seçimi.** n artırmak σ_konfig'i azaltmaz — ayrı bir eksendir.
- **M2 blok-ortalamalı protokol** (`moat_aggregate.merge_block_points`): yalnız
  **ARAMA MALİYETİ** protokolden bağımsız (−0.075 → −0.073, p 0.0068 → **0.0024**,
  LOO'da çeviren yok) ✅. **TAHSİS KALİTESİ** senaryosu **protokole bağlı** (tek-noktada
  Senaryo 1, blok-ortalamalıda Senaryo 2; ikisi de p > 0.05 + LOO çeviriyor →
  kesinleştirilemez) → L3'ün "Senaryo 1 KESİNLEŞTİ" ifadesi **yumuşatıldı**.
  **I1** blok-ortalamalıda 0-dışına dönüyor ama **6/12 tohum** LOO'da çeviriyor ve
  p = 0.092 CI ile çelişiyor → **L3'ün geri çekmesi AYAKTA**.
- ⚠ **Spec düzeltmesi:** M promptu blok-ortalamalı CI'ların *genişleyeceğini* öngörüyordu;
  matematik tersini söyler ve ölçüm de öyle çıktı (×0.41…×1.00). Tek-noktalı değer
  μ_tohum + ε_konfig taşır (σ_t²+σ_k²); k nokta ortalanınca σ_t²+σ_k²/k → **CI daralır**.
  Blok-ortalamanın düzelttiği şey CI genişliği değil **nokta tahminidir**. Bu yüzden
  null → 0-dışı dönen satır "kanıt güçlendi" diye okunamaz; rapor artık LOO çevirme
  sayısını ve CI ↔ p çelişkisini otomatik basar.
- Kapı: `tests/test_moat_aggregate.py` +9 test (24 toplam). Loglar: `block_sens.log`,
  `block_sens_disc.log`, `m2_block_avg.log`.

### ⭐ L3 — n = 12 TOHUMA çıkıldı: birincil kanıt artık bu; L1'in askısı KALKTI (2026-07-27)

Kararlar ±0.05 mertebesinde, tek tohum işaret çeviriyordu (L1) ve L2 tohum-içi gürültüyü
0.284 ölçtü → n = 6 yetersiz. Tohum 6–11 havuz-eşleşmeli koşuldu ve 0–5 ile birleştirildi
(`k1_pool_12seed.jsonl`/`.log`, `k1_pool_seeds6_11.log`). Bütçe yayılımı **1.002×**,
havuz yayılımı **1.000×**, arama payı **%69,8**, TAVAN 1.25/5.

| Yöntem | ACC (12 tohum) | etkin |
|---|---|---|
| fixed_large | 0.371 ± 0.037 | 320 |
| fixed_prune | 0.373 ± 0.074 | 302 |
| **fixed_discovered** | **0.403 ± 0.053** | 300 |
| NOW-A_adaptive | 0.328 ± 0.080 | **243** |

- ✅ **ARAMA MALİYETİ KESİNLEŞTİ** (adaptive − discovered): −0.082 (n=6) → **−0.075
  CI [−0.115, −0.035]**, Wilcoxon **p = 0.0068** (n=12 tabanı 0.00049 → p artık bilgi
  taşıyor), 10/12 tohum, **LOO'da hiçbir tohum çevirmiyor** → dosyanın **en sağlam** satırı.
- ~~✅ **TAHSİS KALİTESİ / Senaryo 1 KESİNLEŞTİ**~~: +0.041 (n=6) → **+0.030
  CI [−0.016, +0.076]** null; n=6'da tohum 5 LOO'da çeviriyordu, **n=12'de çeviren yok**.
  ⚠ **M1/M2 (yukarıda) bu satırı yumuşattı:** LOO-dayanıklılık tek-noktalı protokol
  içinde doğru, ama **senaryonun kendisi protokole bağlı** (blok-ortalamalıda Senaryo 2)
  → *kesinleştirilemez*. Arama maliyeti satırı bundan **etkilenmedi**.
- 🔴 **I1 MANŞETİ GERİ ÇEKİLDİ, askı kalktı**: −0.042 (n=6) → **−0.045
  CI [−0.097, +0.005]**. L1'in endişesi çözüldü: tohum 4 artık **belirleyici değil**
  (n=12'de onu çıkarmak −0.053 CI [−0.106, +0.001] → hâlâ null) ve altı **yeni** tohum
  aynı null'u **bağımsız** üretti (−0.049). ⚠ Ama **"parite" de yazılamaz**: 9/12 tohum
  negatif ve tohum 10/11 çıkarılınca CI 0-dışına geçiyor — bu kez aykırılık **bizim
  kolumuzda**. Doğru ifade: *eşit bütçede fark tespit EDİLEMİYOR; adaptive bunu ~%20 daha
  az etkin nöronla (243 vs 302) ve kapasiteyi önceden bilmeden yapıyor.*
- 🔴 **n = 12 bir satırı DÜŞÜRDÜ:** `adaptive − fixed_large` K1a'da −0.064
  CI [−0.117, −0.010] (**0-dışı**) basılmıştı → **−0.043 CI [−0.095, +0.010] (null)**;
  yeni altı tohumda tek başına −0.022 (null). L4'ün LOO uyarısı bunu **önceden**
  işaretlemişti (4/6 tohum çeviriyordu) → uyarının işe yaradığının doğrudan kanıtı.
- Bağımsız tekrar (tohum 6–11 tek başına): arama maliyeti −0.068 **0-dışı** ✅,
  tahsis kalitesi +0.019 null ✅, I1 −0.049 null ✅ → üç karar satırı da tekrarlandı.

### 🔧 L4 — aykırı-tohum duyarlılığı (leave-one-out) araca gömüldü (2026-07-27)

L1 elle yakalandı, L2 bunun bu arenada kural olduğunu gösterdi (tohum-içi yayılım
0.284 ≫ ±0.05) → elle fark etmeye güvenmek protokol açığı.

- `moat_aggregate.leave_one_out(a, b, seeds)`: her karar satırı için n-tohum Δ, her
  tohum tek tek çıkarıldığında Δ **aralığı**, ve `excludes_zero`'yu **çeviren** tohumlar.
- `print_moat` / `print_ablation` / `ablation_budget.py` uyarıyı otomatik basar
  (`⚠ AYKIRI-TOHUM DUYARLI: tohum 4 çıkarılınca Δ=-0.058 CI[-0.118,-0.018] → 0-DIŞI`).
  J1'in **senaryo kararı** da işaretlenir (senaryo `d_alloc`'un excludes_zero'suna bağlı).
- Çevirmenin **yönü önemsiz** — lehimize çeviren tohum da uyarı üretir (`engineering methodology contract` md. 4).
  **n < 4'te atlanır** (n−1 ≤ 2'de bootstrap CI çöker → sahte çevirme).
- `engineering methodology contract` İstatistik sözleşmesine madde eklendi.
- Kapı: `tests/test_moat_aggregate.py` +8 test, **iki yönlü** (gerçek K1a verisinde
  tetikleniyor **ve** aykırısız veride tetiklenmiyor — yoksa test vacuous) + tohum
  etiketlerinin indeks değil gerçek tohum no olduğu.
- ⚠ **Araç kurulur kurulmaz bulduğu yeni şey:** havuz-eşleşmeli `adaptive − fixed_large`
  satırı log'da *"0 dışı ✓ (anlamlı)"* basılıyor ama **6 tohumun 4'ü** (0, 2, 4, 5) tek
  başına çıkarıldığında 0-içine düşüyor → I1'den bile kırılgan. Hiçbir dokümanda manşet
  değildi (geri çekilecek iddia yok) ama artık "0'ı dışlıyor" gerekçesiyle kullanılamaz.
  Kontrast: arama-maliyeti satırı altı LOO'nun **altısında** da 0-dışı → uyarı ayırt edici.

### 🔬 L2 — tohum-4 çöküşü teşhis edildi: **bug DEĞİL, gerçek kararsızlık** (2026-07-27)

L1'in askıya aldığı sonucun kaynağı (`fixed_prune` tohum 4'te 0.155) teşhis edildi.
Yeni araç `--verbose-train`: görev başına HER yöntem için train/test ACC, budanan
nöron, apoptoz aktivite dağılımı, ağırlıklarda NaN/inf. Bütçe-nötr (tüm okumalar
`learn=False`) ve RNG-nötr (`SpikingSSM2.rng` yalnız `grow()`'da çeker) →
**verbose koşum tohum 4'ü birebir yeniden üretti** (0.155 / 0.345 / 0.193).

- **NaN/inf = 0** — beş kolun, beş görevin tamamında. Taşma yok.
- **Apoptoz dejenere değil** — medyan 9.92 (0 değil), budama oranı %37,7; sağlam
  tohum 3'te %36,8. "@349 vs ~305 etkin" farkı budamadan değil kapasiteden
  (adaptive tohum 4'te en çok büyüyen koşum: 560 slot → üniform blok 112).
- **Çöküş geç görevde başlamıyor:** `fixed_prune` daha **görev 0'da** 0.688 test
  (aynı tohumda diğer üç kol ≥ 0.938). Son darbe task4'te **son-görev baskınlığı**:
  o göreve ait ACC kollar arasında en yüksek (0.444) ama `test(görülen)` 0.411 → 0.155
  → koşum son görevi öğrenip önceki sınıfları sildi (tek-head class-IL unutması).
- **Ayıran kontrol** (`run_l2_seed4_probe.py`, `l2_seed4_probe.log`): aynı tohum/bütçe/
  havuz/apoptoz, tek değişen üniform blok boyutu → 110: **0.439**, 111: 0.341,
  **112: 0.155**, 113: 0.227, 114: **0.439**. **±2 nöron (≤%2 kapasite) çöküşü geri
  alıyor** ⇒ kırılgan çekiliş, düzeltilecek bir hata değil.
- ⇒ **K1a yeniden koşulmadı, I1 daraltması geri alınmadı — ama L1'in askısı da
  KALKMADI** (sonuç hâlâ tek tohuma bağlı; karar L3'ün n = 12'sine kaldı).
- 🔴 **Kalibrasyon bulgusu:** tohum-İÇİ yayılım **0.284**, karar istatistiklerimiz
  **±0.05** → ~**6×**. J4a md. 2/3'ün uyarıları böylece nicelendi; ±0.05'lik etkiler
  için n = 6 yetersiz (L3'ün gerekçesi ölçümle sabit). → `engineering methodology contract` **tuzak 12**.
- Kapı: `tests/test_verbose_train.py` (7 test — bayrak sözleşmesi + eval'in model
  RNG'sini ilerletmediği + teşhisin bütçe/apoptoz kararına dokunmadığı).

### ⏸ L1 — I1 manşetinin daraltılması ASKIYA ALINDI (aykırı-tohum duyarlılığı, 2026-07-27)

K1a'nın I1 daraltması (`adaptive − fixed_prune` artık 0'ı içeriyor) **kesin biçimde**
yazılmıştı. `k1_poolmatched.log`'un tohum-tohum değerleriyle leave-one-out yapılınca
bu sonucun **tek bir aykırı tohuma** bağlı olduğu görüldü → statü **askıda**.

- `fixed_prune` her tohum: [0.417, 0.39, 0.345, 0.432, **0.155**, 0.42]. Tohum 4'te
  0.155 (@349 etkin); diğer beş tohumun ortalaması **0.401**, şans ≈ 0.09. Aynı
  tohumda `fixed_discovered` = 0.345 (@350 etkin) — neredeyse aynı boyut, aynı apoptoz
  kuralı, aynı bütçe, aynı havuz, **iki katı sonuç**.
- Karar satırları, 6 tohum → **tohum 4 hariç (n = 5)**:
  - arama maliyeti: −0.082 CI [−0.128, −0.024] → **−0.068 CI [−0.117, −0.005]**,
    ikisi de 0-dışı → ✅ **dayanıklı, DEĞİŞTİRİLMEDİ** (K1a'nın atfı ayakta).
  - tahsis kalitesi: +0.041 CI [−0.026, +0.110] → **+0.011 CI [−0.043, +0.058]**,
    ikisi de null → ✅ **dayanıklı, DEĞİŞTİRİLMEDİ** (~~J1 Senaryo 1 ayakta~~ → ⚠ **M2
    düzeltmesi:** senaryo ataması **protokole bağlı**, kesinleştirilemez; yukarıdaki
    M2 girdisine bakın. LOO dayanıklılığı bundan etkilenmez).
  - **I1 manşeti: −0.042 CI [−0.099, +0.004] (0 içinde) → −0.058 CI [−0.118, −0.018]
    (0 DIŞI)** → 🔴 **dayanıklı DEĞİL** ⇒ ⏸ **ASKIDA.** Daralma adaptive'in
    yaklaşmasından değil, **baseline'ın bir koşumda çökmesinden** geliyor.
- ⚠ Simetrik dürüstlük: tam LOO'da **tahsis kalitesi de** tohum 5 çıkarılınca
  +0.064 CI [+0.005, +0.132] ile 0-dışına çeviriyor. Lehimize bir çevirme olduğu için
  manşete taşınmadı; raporlanan sonuç 6-tohum null'dur. Arama maliyeti altı LOO'nun
  **altısında** da 0-dışı (−0.068…−0.108) → en dayanıklı satır.
- Statü değişen dosyalar: `docs/EVIDENCE.md` §C3 (I1 + K1a Sonuç 2), `docs/YOL_HARITASI.md`,
  `engineering methodology contract` tuzak 11, `CHANGELOG.md`, `companion project summary`, `BENCHMARKS.md`,
  `technical overview docs`.
- Karar L2 (tohum-4 teşhisi) ve L3 (n ≥ 12) sonrasına bırakıldı.

### 🔬 K1 — İKİNCİ protokol asimetrisi: INIT ÖLÇEĞİ havuza bağlıydı (2026-07-27)

`spiking_ssm2` blok-*i*>0'ın fan-in'ini **ön-tahsis havuzu** alır (`m_in = capacity`)
ve yeni kanalı `s_in = gin/√m_in` ile init eder. `run_adaptive` her zaman 768 slot
ayırırken `run_fixed` `sum(blocks)` ≈ 512 ayırıyordu → **aynı mimari %22,5 farklı
ağırlıkla** başlıyordu (√(768/512) = 1.2247). Eğitim-bütçesi confound'uyla **aynı
sınıftan**, daha küçük bir protokol asimetrisi; **tüm DVS moat ailesini** etkiliyordu.

- **K1a — ölçüm** (`--pool-match`, 6 tohum, N = 44.000, plato, gerçek DVS128;
  `k1_poolmatched.log`, bütçe yayılımı 1.000× **ve** havuz yayılımı 1.000×):
  - arama maliyeti (adaptive − `fixed_discovered`): −0.100 → **−0.082**,
    CI [−0.128, −0.024], 5/6 tohum → **atıf AYAKTA** (~~J1 Senaryo 1 sağlam~~ → ⚠ **M2
    düzeltmesi:** senaryo ataması **protokole bağlı**, kesinleştirilemez; yukarıdaki M2
    girdisine bakın. **Arama maliyeti satırı** her iki protokolde de dayanıklıdır —
    atıf bundan etkilenmez).
  - tahsis kalitesi (`fixed_discovered` − `fixed_prune`): +0.037 → **+0.041**,
    CI [−0.026, +0.110] → **null, sonuç değişmedi**.
  - ⏸ I1 manşeti (adaptive − `fixed_prune`): −0.064 CI [−0.135, −0.006] (0 dışı) →
    **−0.042 CI [−0.099, +0.004] (0 İÇERİYOR)**. İlk yazımda *"tespit edilebilir
    şekilde altında"* ifadesi **daraltılmıştı**; **L1 (aşağıda) bunu ASKIYA aldı.**
  - ⚠ Havuz eşleşmesi RNG çekiliş uzunluğunu da değiştirir → kayma "asimetri + yeni
    gürültü" toplamıdır; n = 6 ayıramaz (tohum 4: fixed_prune 0.413 → 0.155).
  - adaptive'in kendi sayıları **birebir aynı** kaldı (kontrolün doğru kurulduğunun kanıtı).
- **K1b — kalıcı düzeltme:** `NOWA_INIT_SCALE=pool|ref` (+ `--init-scale`).
  `pool` = **varsayılan, geriye uyumlu** (tüm geçmiş sayılar bu modda); `ref` = ölçek
  havuzdan bağımsız sabit referansa bağlı (`NOWA_INIT_REF`, varsayılan `NOWA_GROW_CAP`).
  Kapı: `tests/test_init_scale.py` (6 test — `ref`'te havuz ölçeğe sızmıyor, `pool`'da
  √ oranı korunuyor, varsayılan `pool`).
- Muhasebe: **havuz sütunu** artık bütçe sütunu gibi her moat tablosunda basılıyor.

### ⚪ K3 — "son göreve az nöron aç" hipotezi ELENDİ (null, 2026-07-27)

J1b'de post-hoc işaretlenen örüntü (tohum 4'te küçük bloğu son göreve taşımak
0.360 → 0.477) kontrollü sınandı (`run_tail_control.py`, `k3_tail_control.log`):
toplam kapasite, bütçe, apoptoz ve havuz sabit; tek değişen son görevin payı
([b,b,b,b,b] vs [b',b',b',b',~b'/2]).

- Δ (son-yarım − üniform) = **+0.047**, CI **[−0.039, +0.143]** → **null**;
  3/6 tohum pozitif (2 berabere), Wilcoxon n_etkin = 4 → p < 0.05 **imkânsız**.
- ⚠ Ortalamayı **tek tohum** taşıyor (tohum 4: +0.258); onsuz Δ = **+0.005**.
  Tohum 4 zaten üniform kolun 0.155'e çöktüğü tohum → gözlenen şey "tail kuralı
  kazandırıyor" değil, "üniform kol o tohumda çöküyor".
- ✅ Geçerlilik: üniform kol K1a'nın `fixed_prune`'unu **altı tohumda da birebir**
  üretti → kontrol doğru kurulmuş.
- **Hipotez elendi ⇒ self-sizing'in görünen tahsis etkisi basit bir sıralama
  kuralına indirgenemedi** (lehte bir negatif sonuç), ama null tablo değişmedi.

### 🟢 J1/J1b/J2 — I1'in ATFI DÜZELTİLDİ: kayıp "kötü tahsis" değil, ARAMA MALİYETİ (2026-07-26)

I1 eşit-bütçe kıyası iki soruyu karıştırıyordu: adaptive bütçesinin bir kısmını
mimariyi **aramaya** harcıyor, `fixed_*` ise %100'ünü nihai mimariyi eğitmeye.
Yeni `fixed_discovered` baseline'ı (adaptive'in **aynı tohumda** bulduğu görev-başı
dağılım **baştan** verilir; arama yok, apoptoz ve bütçe birebir aynı) ikisini ayırdı.
6 tohum, N = 44.000, plato, ssm2/thr = 0.5, gerçek DVS128, bütçe yayılımı **1.000×**:

- **J1 — tahsis kalitesi:** `fixed_discovered` 0.419 ± 0.033 vs `fixed_prune`
  0.382 ± 0.032 → Δ = **+0.037**, CI [−0.003, +0.073] (null, 5/6 tohum pozitif).
  ~~"Talep-güdümlü tahsis üniformdan daha kötü"~~ **YANLIŞTI, geri çekildi** —
  bulunan tahsis üniformun altında değil.
- **J1 — arama maliyeti:** adaptive − `fixed_discovered` = **−0.100**,
  CI [−0.141, −0.062], **6/6 tohum** (p = 0.031 = n = 6 tabanı). Adaptive **kendi
  bulduğu mimariye** karşı da geride → kaybı doğuran şey tahsis değil, onu bulmanın
  maliyeti.
- **J2 — o maliyet sayıyla:** adaptive bütçesinin **%69,6'sı** (30.841 / 44.301
  örnek) nihai mimari **belirsizken** harcanıyor; `fixed_*` için bu kalem %0.
- **J1b — kendi lehimize yorumu da kestik** (`engineering methodology contract` md. 4): `fixed_shuffled`
  (aynı blok çok-kümesi, **yanlış** görev ataması) = 0.427 ± 0.033, Δ = **+0.008**
  CI [−0.035, +0.060] (null, p = 1.0). Hangi görevin hangi bloğu aldığı **önemsiz**
  → "talep-güdümlü **eşleşme** değer üretiyor" **desteklenmiyor**.

**Nihai (en dar) ifade:** tahsis üniformdan **kötü değil**; talep-**eşleşmesinin**
ölçülebilir katkısı **yok**; adaptive'in eşit-bütçe dezavantajı **kapatılabilir bir
arama maliyetidir**. I1'in −0.064'ü ölçüm olarak geçerli, **atfı** düzeltildi.

Loglar: `fb_discovered.log` / `.jsonl`, `fb_alloc_control.log` / `.jsonl`.
Kapılar: `tests/test_search_budget.py`, `tests/test_moat_aggregate.py`.
Ayrıntı: `docs/EVIDENCE.md` §C3 (J1/J1b/J2).

### 🟡 Self-sizing: plato + sinyal onarımı KISMİ düzeltme — sabit bütçede parite YOK (2026-07-26, H1-H3+I1-I2)

DVS128 class-IL'de adaptive'in `fixed_prune`'un **altında** kaldığı bulgu incelendi.
~~**Senaryo A — plato self-sizing'i kurtardı, adaptive fixed_prune'a DENK.**~~ Bu iddia
**kendi kontrolümüzde (I1) geri çekildi**: "denk" sonucu bir koşumlar-arası bütçe
confound'uydu. Nihai durum:
- **H1** — büyüme kararı yakınsamamış ağdan (blok başına 1 pass) okunuyordu; sinyal
  ~0.6 salınıyordu. Teşhis (`growth_signal_diag.py`): ölçüm deterministik, öğrenme
  kararsız değil, sebep yakınsamama + replay-karışımı. Onarım: `NOWA_GROW_PASSES=3`
  + karar sinyaline EMA (`NOWA_GROW_SMOOTH=0.5`).
- **H2** (koşum-içi eşleşmeli) — `plateau` Δ=+0.017 (null) görünüyordu → "Senaryo A".
  AMA koşumlar-**arası** bütçe eşit değildi (plato az büyür→adaptive az harcar→fixed'lar
  da az eğitim); "iyileşmenin" ~%36'sı baseline'ın kötüleşmesiydi.
- **I1** (SABİT mutlak bütçe, `--fixed-budget`, koşumlar-arası spread 1.002) — `acc`
  Δ=−0.127, **`plateau` Δ=−0.064 (CI [−0.135,−0.006], 0 DIŞI)**. Plato modunda BİLE
  adaptive fixed_prune'un altında → **Senaryo A geri çekildi.** Ayakta kalan: plato
  dezavantajı YARIYA indiriyor, TAVAN'ı 3.5→1/5 düşürüyor, daha az nöron (238 vs 320)
  — ama **parite yok.**
- **I2** (N=60k ≈ ep=12 eğitim) — geri çekme yüksek bütçede de tutuyor, daha temiz
  (`plateau` Δ=−0.038, 6/6 tohum, p=0.031). Daha çok eğitim gap'i daraltıyor, kapatmıyor.
- **H3** — 2×2 ablation: replay'siz rejimde de grow-freeze doğruluk faydası yok
  (no_replay−no_replay_no_freeze Δ=−0.062, 0 dışı).
- **I3** — chunk birleştirme script'e taşındı (`--json`/`--aggregate` + test).
- **G1/H/I1** — DVS moat script'leri shell-bağımsız + `--fixed-budget`/`--epochs`.

Ayrıntı: `docs/EVIDENCE.md` §C3 (I1/I2) + F1.6 §5. Loglar: `dvs_moat_{acc,plateau}.log`,
`fb_{acc,plateau}.log`, `fb60_{acc,plateau}.log`, `growth_signal_diag.log`, `ablation_2x2.log`.

### 🔴 Geri çekildi / düzeltildi — 2026-07 kontrol turu

Üç iddia kendi kontrollerimizde çürütüldü. Hepsi 30 saniyelik bir kontrolle
düşürülebilirdi; hakemin bulmasındansa düzeltmeyi yayınlamayı seçtik.

- **C3 moat — "sabit kapasite hiçbir bütçede yakalayamıyor" GERİ ÇEKİLDİ.**
  `run_openended.py`'de kontrolsüz **eğitim-bütçesi confound'u**: `run_adaptive`
  büyüme döngüsünün her turunda fazladan bir eğitim geçişi yapıyor, `run_fixed`
  sabit `EPOCHS` alıyordu → adaptive **2.03×** gradyan adımı. Bütçe-eşleşmeli
  6 tohum: adaptive 0.934±0.042 @193 etkin; fixed_large(300) 0.918 ve
  fixed_xlarge(600) 0.953 ile **fark yok** (eşleşmiş CI sıfırı içeriyor);
  fixed_small(48) 0.598'e çöküyor. **Ayrıştırma:** `fixed_prune` (üniform
  aşırı-provizyon + aynı apoptoz) 0.961 ile adaptifi yakalıyor → taşıyıcı
  mekanizma **büyüt-sonra-buda (B2)**, talep-güdümlü büyüme değil.
  Aynı confound **SAFA head-to-head (+0.171, p=0.031)** sonucunu da geçersiz kılıyor;
  bütçe-eşleşmeli 6-tohum yeniden koşumda fark **+0.016**'ya düşüyor (CI [−0.032,
  +0.076], 0 içeriyor) — dürüst null. Ayakta kalan ayırt edici: **ACC/etkin nöron
  1.6–1.9×** (188 vs 304/360 nöron) ve kapasitenin önceden bilinmemesi.
  *Yan bulgu:* bu, dokümandaki açıklanamayan "600 nöron 300'den kötü" anomalisini
  de açıklıyor — 600 nöron 3 epoch'ta yakınsamıyordu.
- **DVS moat'a bütçe kontrolü uygulandı (2026-07-25).** `run_dvs_moat.py` aynı
  confound'u taşıyordu: sentetik yolda ölçülen fark **3.0×** (adaptive 3600 vs
  fixed 1200 gradyan adımı). `Budget`/`_learn()`/`task_budget=`/`fixed_prune`
  `run_openended.py`'den taşındı. 6 tohum gerçek DVS128 (bütçe yayılımı 1.004×):
  adaptive 0.359, fixed_large 0.384, **fixed_prune 0.411**, fixed_small 0.203.
  adaptive−fixed_large Δ=−0.026 (CI 0'ı içeriyor, null — değişmedi);
  **adaptive−fixed_prune Δ=−0.052, CI [−0.103, −0.004] → 0'ı DIŞLIYOR.**
  Yani gerçek olay verisinde üniform büyüt-sonra-buda, talep-güdümlü büyümeyi
  **geçiyor**. Sebep varyans: adaptive 6 tohumun 2'sinde çöküyor (std 0.062 vs
  fixed_prune 0.017). Log: `benchmarks/dvs_moat_matched.log`.
- **C1 "SNN gerekli" GERİ ÇEKİLDİ.** Eski kıyas yalnız zaman-toplamı alan bir
  baseline'a karşıydı (tanım gereği başarısız). Zamanı gören non-spiking
  baseline'lar — **düz lineer sınıflandırıcı dahil** — aynı görevi **1.000** ile
  çözüyor (`flat_linear`, `flat_mlp`, `conv1d`).
- **"Tamamen yerel" DARALTILDI.** Simetrik geri-besleme (B = W_out) **ağırlık
  taşıma** gerektirir. Feedback-alignment ablation'ı: son MSE 0.025 → 0.180
  (**7.08× bedel**, 6/6 tohum). "BPTT yok" doğru; "ağırlık taşıma yok" değil.
  **F1.4 güncellemesi (2026-07-25):** bedel büyük ölçüde KALDIRILABİLİR.
  `EpropNet`'e `feedback="sign"` (B = sign(W_out)ᵀ, sinaps başına **1 bit**) ve
  `fb_gain` eklendi. 6 AYRIK eval tohumunda (kazanç seçimi başka tohumlarda):
  symmetric 0.0274 | sign g=0.1 **0.0390 (1.42×, eşleşmiş CI [−0.0001,+0.0234] →
  0 İÇİNİ kapsıyor)** | random g=2.0 0.0671 (2.45×, CI 0 dışı) | random g=1.0
  0.0767 (2.80×, CI 0 dışı). Yani tam float taşıma ŞART DEĞİL; 1-bit işaret
  paylaşımı yetiyor (32× dar veri yolu). Script: `benchmarks/feedback_alignment_sweep.py`.
  Not: rastgele-B bedeli tohuma çok duyarlı — belgeli 7.08× bu tohumlarda 2.80×.
- **Enerji yorumu daraltıldı** (ölçüm sağlam, yorum cömertti). "~14×" FP32-vs-FP32
  varsayımından gelir; konuşlanmış int8 ANN'e karşı avantaj kalmaz, tutarlı
  int8-vs-int8'de geri gelir. Bellek trafiği ve iso-accuracy Pareto noktası eklendi.
  **Uçtan uca koşuldu (2026-07-25, `energy_full.log`):** ölçülen oranlar
  FP32/FP32 **14.0×**, FP32-SNN vs int8-MLP **0.7×**, int8/int8 **21.0×** (eski
  5.11 / 0.26 / 7.67 değerleri `tests/test_energy.py`'den gelen op-başına
  oranlardı). **İso-accuracy'de (h=32, ACC 0.932 ≥ SNN 0.930) oran 1.12×'e
  düşüyor** (int8-vs-int8 1.68×); bellek dahil gerçekçi ANN yeniden-kullanımında
  tersine dönüyor (0.53–0.66×). Sonuç: statik MNIST'te enerji avantajı pratikte
  yok; iddia yalnız event/zamansal arenada kurulmalı. Apoptozun %50 SynOps
  tasarrufu bu varsayımlardan bağımsız ve sağlam.
- **Wilcoxon çerçevesi düzeltildi.** n=6'da ulaşılabilir min iki-yönlü p = 0.031;
  yani p=0.031 "çok anlamlı" değil "6/6 tohum aynı yönde" demektir.

### Eklendi

- **F1.2 — YAYINLANMIŞ BASELINE'A PROTOKOL EŞİTLENMESİ (SHD, 2026-07-25).**
  `benchmarks/shd_published_protocol.py`. Referans: Cramer ve ark.
  (arXiv:1910.07407), sayilar makalenin PDF'inden okundu. Resmi bolme
  (konusmaci-holdout; 8156 train / 2264 test, 20 sinif, 700 kanal) birebir ayni.
  Onlarin ana RSNN tabani **0.714 ± 0.019**, biz **0.756**. Best-effort RSNN
  0.832 ve LSTM 0.857 hala ustumuzde — "yayinlanmis baseline'i yendik" DENMIYOR,
  kurulabilen cumle esitlenme cumlesidir.
  🔴 *Yol boyunca bulunan metodoloji hatasi:* dokumanlardaki **SHD 0.774**
  `train_shd_gpu`'nun `best = max(best, te)` satirindan geliyor — epoch secimi
  TEST kumesinde yapiliyor, yani iyimser yanli ve yayinlanmis sayilarla
  kiyaslanamaz. Temiz protokolde (train'den %10 validation, secim yalniz orada)
  **0.756**; ayni kosumda yanli yol 0.792 verdi → **+0.035 yanlilik olculdu**.
  0.774 silinmedi, eski protokolun sayisi olarak kayitta. Kalan farklar:
  100-adim binleme, kendi hiperparametrelerimiz, tek tohum.

- **F1.1 — BAĞIMSIZ DOĞRULAMA (Avalanche) YAPILDI (2026-07-25).**
  `benchmarks/avalanche_adapter.py`: NOW-A bir Avalanche `SupervisedTemplate`
  olarak sarıldı (çekirdek kod DEĞİŞMEDİ); benchmark ve metrikler tamamen
  Avalanche 0.6.0'ın. Split-MNIST class-IL (5 deneyim × 2 sınıf, tek head):
  GEM 0.9205 | ER 0.9009 | DER++ 0.8993 | **NOW-A 0.8184** | LwF 0.1971 |
  Naive 0.1967 | EWC 0.1967. NOW-A replay-tabanlı bandin içinde ama
  GEM/ER/DER++ altında — **kaybettik ve yayınladık**. Salt-düzenlileştirme
  (EWC/LwF) class-IL'de ~0.20'ye çöküyor. Ayrı `requirements-avalanche.txt`
  + opsiyonel CI job'ı; çekirdek NumPy kaldı, PyTorch ana bağımlılığa girmedi.
  *Adaptör bug'ı (kayda değer):* ilk koşumda NOW-A 0.181'e (forgetting 0.97)
  çöktü — sebep NOW-A değil adaptördü: `w_in_gain` 1.0 kalmış ve replay aynı
  batch'te `n_frozen` ile koşuluyordu. Doğrulanmış reçete replay'i AYRI adımda
  `n_frozen=0` + düşük lr ile koşar. Log: `benchmarks/avalanche_splitmnist.log`.

- **`.gitattributes` + LF normalizasyonu.** 24 dosya sessizce CRLF'e dönmüştü;
  `git diff` 4079/4079 gösterirken `git diff -w` boştu. Depo tek biçime çekildi.
- **`Budget` muhasebesi + `--json`/`--aggregate`** (`run_openended.py`): her
  yöntem harcadığı gradyan adımını raporlar; tohumlar ayrı koşulup birleştirilebilir.
- **`fixed_oracle` ve `fixed_prune` baseline'ları** — kapasite ve büyüt-sonra-buda
  etkilerini ayrıştıran kontroller.
- **`tests/test_energy.py`** — enerji muhasebesi (sabitler, formüller, lineerlik,
  bellek baskınlığı, `train_mlp`) veriden bağımsız olarak çivilendi.
- **`EpropNet(feedback="random")`** — feedback alignment; `python eprop.py --ablation`.
- **`flat_linear` / `flat_mlp` / `conv1d`** baseline'ları (`run_temporal.py`).
- **`docs/external audit notes`** — bu bulguların çıktığı dış değerlendirme.
- **SAFA head-to-head — gerçek koşum (`benchmarks/safa_style_baseline.py`, 3 seed):** SAFA-SNN'in
  mekanizma-ailesi (sabit omurga + seyrek-aktif-altküme readout gating + replay) aynı açık-uçlu
  arenada gerçekten koşuldu (kâğıttan sayı yerine). **NOW-A self-sizing 0.930±0.076 @ 188 etkin vs
  SAFA-tarzı 0.785 @ 297 vs fixed_large 0.795 @ 360** — ~2× ACC/etkin, kapasiteyi önceden bilmeden.
  Mekanizma yeniden-uygulaması (ICLR algoritmasının birebiri değil, dürüstçe etiketli).
- **Track E-1 — inter-blok enerji-seyrekleştirme (`benchmarks/energy_sparsify.py` +
  `spiking_ssm2.topk_inter`):** post-LN `u`'ya top-k gate → bloklar-arası yoğun projeksiyonu
  seyrekleştir. **Her iki arenada inter-blok enerji −%75 @ doğruluğun ~%97'si:** SHD (seyrek) post-hoc
  çöküyor → **STE eğitim-anı gate kurtarıyor** (0.685); DVS (yoğun) post-hoc **zaten çalışıyor** (0.633,
  temsil daha artık). Dataset-bağımlı ama çözüldü. E1 + `fig_energy_sparsify{,_dvs}.png`.
- **Bağımsız arena — Split-CIFAR-10 (`benchmarks/continual_cifar.py`, 3 seed):** BWT/FWT/drift
  CIFAR'da tekrarlandı. **FWT deseni geçerli** (NOW-A +0.000 vs MLP −0.100 — mimariye içkin); zor
  arenada NOW-A MLP'yi hafif geçiyor (0.187 vs 0.175). Mekanizma MNIST'e özgü değil.
- **DVS128 event-gürültü robustluğu (`robustness_noise.py` RN_DATASET=dvs, clean 0.640):** SHD'ye
  ZIT profil — DVS (yoğun) additif gürültüye DAYANIKLI (p0.2→%81), SHD (seyrek) KIRILGANdı (p0.02→%22).
  **Asimetri girdi-yoğunluğuna bağlı; "rate-SNN additife kırılgan" SHD'ye özgüymüş, evrensel değil.**
  Yoğun DVS için `in_scale` eklendi (LIF doygunluğunu önler; RecurrentSNN'e parametre).
- **Track C — event-gürültü dayanıklılığı (`benchmarks/robustness_noise.py`, GPU):** SHD'de
  eğitilmiş SNN'in 4 perturbasyon altında graceful-degradation eğrisi + figür. Dürüst bulgu:
  **asimetrik dayanıklılık** — düşürülen-event'e çok dayanıklı (p0.5→%79), ama eklenen-sahte-spike'a
  kırılgan (p0.02→%22, rate-readout doygunluğu; belgeli-açık zafiyet). Jitter/adversarial orta. C4.
- **Track E — nöromorfik donanım tahmini (`benchmarks/hardware_estimate.py`):** ölçülü SynOps →
  Loihi 2 / Akida enerji+gecikme tahmini (per-SOP + çekirdek/mesh/barrier; aralıklı, silikon-değil).
  Apoptozun %50 SynOps-azaltması donanımda da ~%50 enerji; ağlar tek çekirdeğe sığar (mesh-jitter
  yok). `reproduce.py` + CI'a CPU adımı. E.
- **Track C — sürekli-öğrenme metrikleri (`benchmarks/continual_metrics.py`):** Split-MNIST
  class-IL'de tam R[i][j] doğruluk matrisinden BWT/FWT/unutma (Lopez-Paz & Ranzato) + geri-drift
  toparlanma. 3-seed bulgu: NOW-A **FWT=+0.000 vs MLP+ER −0.136** (grow-protect ileri-girişim
  yapmıyor); geri-drift görev-0 tek epoch tazelemeyle 0.899→0.997. BENCHMARKS C1.
- **Track C — İHA gerçek-zaman KPI (`benchmarks/realtime_kpi.py`):** kontrol-döngüsü
  gecikme/jitter/en-kötü-durum profili → garanti frekans 8.7k–25k Hz; grow O(1) (~0.6µs,
  boyuttan bağımsız) ve apoptoz O(nnz) ampirik doğrulandı. `reproduce.py` + CI'a CPU adımı. C2.
- **Track B1 — dış baseline (`benchmarks/baseline_snntorch_shd.py`, GPU):** snnTorch
  surrogate-gradient recurrent-LIF **tam-BPTT** tavanı, gerçek SHD'de (aynı binleme). Sonuç:
  0.695 (aug yok); NOW-A ssm2 ~~(BPTT'siz)~~ 0.774 → aynı bantta, ~~yerel-taban~~ rekabetçi. C3.
  🔴 **K2 (2026-07-27) düzeltmesi:** "BPTT'siz / yerel-taban" nitelemesi YANLIŞTI — ssm2'nin
  backward'ı tam-dizi ters-zaman adjoint'idir (BENCHMARKS C3, `docs/locality_claim.md`).
  Sayı (0.774) geçerli; kıyas "nonlineer-RNN BPTT vs diagonal-lineer adjoint"tır.
- **Homeostaz yakınsama invaryantı (`core.py` self-test t5):** sinaptik ölçekleme
  ateşleme hızını `target_rate`'e DOĞRU taşıyor mu — AÇIK hatayı KAPALI kontrole göre
  ≥%30 düşürmeli VE ateşlemeyi hedefe taşımalı (ölçüldü: hata 0.273→0.067, ~4×). Eski t3
  yalnız "patlama yok"u test ediyordu; bu, homeostazın düzeltici yönde çalıştığının kanıtı.
- **B2 konsolide ablasyon matrisi (`benchmarks/ablation_matrix.py`):** 7 mekanizmanın
  (homeostaz/grow/replay/apoptoz/SSM-taban/G4-gecikme/seçici-Δ) AÇIK-KAPALI katkısı tek
  tabloda; homeostaz satırı CANLI ölçülür, diğerleri kaynak+üret-komutu atıflı (uydurma yok).
  `reproduce.py` ve CI'a CPU adımı olarak bağlandı. BENCHMARKS.md'ye B2 konsolide tablo.
- Sürekli-entegrasyon (CI) iş akışı: ruff (gerçek-hata kural kümesi) + gradyan-özdeşlik
  testi + iki yerellik-sertifikası + hızlı demoların smoke koşusu (Python 3.11 & 3.12).

### Düzeltildi
- **Windows unicode çökmesi (`core.py`):** `≥`/`≤`/`→` karakterleri Türkçe Windows
  konsolunda (cp1254) `UnicodeEncodeError` veriyordu; çıplak `python core.py` self-test'i
  t4'ten önce çöküyordu. stdout/stderr guard'lı utf-8 reconfigure eklendi — core'dan import
  eden tüm scriptler (apoptosis/homeostasis/merge demo) fix'i miras alır.
- **Çok-seed sürücü Windows uyumu (`run_multiseed.py` + `run_split_mnist.py`):** hardcoded
  POSIX `/tmp` yolu Windows'ta çöküyordu; `tempfile.gettempdir()` tabanlı çapraz-platform
  `cache_path()` (env `NOWA_CACHE_DIR` ile geçersiz kılınabilir). A3 5-seed artık Windows'ta koşar.
- **README stale-çerçeve hizası:** manşet hâlâ "taban öğrenici competitive değil (SHD 0.30,
  DVS 0.53)" diyordu; M3 gate'te (ssm2) SHD 0.774 / DVS 0.750'e çıkıldığı halde. Manşet + abstract
  + dürüst-sınırlar bölümleri güncellendi: e-prop rakamları yerel-kuralın belgeli tavanı olarak
  kalır, manşet sonuç SSM tabanıdır (silme değil, yeniden-çerçeveleme).
- `core.py` için gerçek omurga self-test'i (`python core.py` → PASS basar, çıkış 0).
- README'de kısa İngilizce **Abstract** bölümü; `CHANGELOG.md`, `VERSION`,
  `.editorconfig`, `ruff.toml`.
- **Geliştirme turu:** `benchmarks/reproduce.py` (tek-komut PASS/SKIP/FAIL kaynak
  tablosu); `benchmarks/test_bptt_gate.py` (AST — yerel-kural modüllerinde autodiff/
  backward() sızıntısı yok); `core.py`'a Dale-clamp self-testi; CI'a `test_ssm_bridge.py` +
  `test_bptt_gate.py` + `reproduce.py` eklendi; `docs/locality_claim.md` +
  `figures/fig_locality_spectrum.png` (yerellik spektrumu, over-claim düzeltmesi);
  `docs/verticals_status.md` (dört ürünleşme dikeyinin gerçek/dürüst durumu).
- G1 (DVS girdi-temsili) genişletildi: `OverlapConvEmbed` (örtüşen-conv) + voxel/time-surface
  varyantı + spike-oranı ölçümü (`dvs_encode.py`) — hâlâ NEGATİF, ek kanıtla.
- G2 (enerji-seyreklik): `benchmarks/run_energy_pareto.py` — TAM enerji Pareto eğrisi +
  naif-LN-kaldırma referans-noktası (`figures/fig_g2_energy_pareto.png`).
- `benchmarks/run_ood_baselines_ssm.py` + `region_ssm.py`'ye `msp`/`energy` router'ları —
  standart açık-küme baseline'ları gerçek DVS128/SHD'de (RegionSSM) NOW-A router'larıyla kıyaslı.

### Değiştirildi
- README iddiaları gerçekle hizalandı: `merge.py` sonucu 0.875 (≈%87.5) + sabit-büyük
  tavan 1.000 + script'in kendi `[FAIL]` kapısı dürüstçe anlatıldı; `BENCHMARKS.md`
  yol referansları düzeltildi; lisans bölümü fiili MIT dosyasıyla uyumlu hale getirildi.
- Kullanılmayan importlar temizlendi; dev bağımlılıkları test edilen sürümlerle sınırlandı.
- `NOW-A_one_pager.md` wedge bölümü gerçek ölçülmüş dikeylere göre güncellendi (EMG öncelikli;
  endüstriyel titreşim dikeyi kendi baseline-kapısını geçemediği için dürüstçe durduruldu).

### Düzeltildi
- `dvs_data.py`/`shd_data.py`: `DVS_DIR`/`SHD_DIR` import-zamanı yakalama tuzağı (env artık
  çağrı-zamanında okunuyor); loader'lar artık "GERÇEK DVS/SHD:" basıyor; `run_region_ssm.py`'nin
  sessiz sentetik-düşüşü gürültülü uyarıya çevrildi.
- BLAS/SIMD matmul'ün ürettiği yalancı-pozitif `RuntimeWarning` (divide/overflow/invalid)
  `np.errstate` ile susturuldu — sayısal sonuç değişmeden temiz PASS çıktısı.

## [0.4.0] — 2026-07-13 · v4 turu: moat, enerji, GPU, gerçek event-veri

- **C3 · Moat.** Kendini-boyutlandırma vs sabit kapasite: 0.95 @ ~200 nöron, sabit
  yöntemler hiçbir bütçede yakalayamıyor (`run_openended.py`).
  > 🔴 **Bu kayıt tarihseldir ve iddia sonradan GERİ ÇEKİLMİŞTİR** (eğitim-bütçesi
  > confound'u; bkz. `[Unreleased] → Geri çekildi/düzeltildi`). Silinmiyor: kanıt
  > dosyası kaybedilen turları da tutar.
- **C2 · Ölçülmüş enerji.** SynOps × pJ (45 nm): MLP'ye karşı ~14×, apoptozla %50↓
  (`energy.py`).
- **T7 · GPU backend.** Backend-agnostik çekirdek (CuPy/NumPy), numpy-fallback ile
  birebir eşdeğer (`snn_gpu.py`).
- **Gerçek event-veri (dürüst taban).** SHD ~0.30, DVS128 ~0.53 — base learner event
  benchmark'ta henüz competitive değil; naif BPTT-SSM denemesi de negatif.
- **E2 · Replaysiz yapısal izolasyon.** Bit-düzeyi izolasyon sertifikası + denetimsiz
  NCM/hibrit router; grow+ER Adam-momentum sızıntısı düzeltildi (4.3).
- Preprint taslağı ve strateji dokümanları (`docs/PREPRINT_DRAFT.md`,
  `docs/history/GELISTIRME_PLANI_v4.md`).

## [0.3.0] — 2026-07-04 · Standart benchmark turları

- Tam 28×28 MNIST ölçek kapısı (%92.8); Split-MNIST class-IL (tek head, görev-etiketsiz).
- A1 (CE readout), A2 (ham latent replay — dürüst negatif), B1 (sıkıştırılmış int4 latent
  replay, 12.4× bellek↓), B2 (apoptoz, yarı parametre), adaptif tetikleme, A4 bellek eğrisi.
- C1 sentetik zamansal görev: SNN 1.000 vs oran-MLP 0.32.
- İki-geçişli e-prop çekirdeği + gradyan-özdeşlik testi (`tests_equiv.py`); `BENCHMARKS.md`.

## [0.2.0] — 2026-07-01 · Ar-Ge çerçevesi + yaşam döngüsü

- Depo dürüst bir araştırma prototipi olarak yeniden çerçevelendi (dürüst README,
  koyu figür teması).
- Apoptoz yaşam döngüsü, homeostaz, kodlama çalışması, online akış döngüsü.

## [0.1.0] — 2026-06-29 · İlk prototip

- Kendini-kuran, sürekli-öğrenen SNN omurgası: `NeuronPool` (O(1) nörogenez/apoptoz),
  `SynapseStore` (slack-yazma / CSR-okuma), ALIF + e-prop yerel öğrenme, Dale + homeostaz.
- Prototip kanıt kapıları: çalışan bellek, e-prop vs BPTT, büyük birleşme (`merge.py`),
  C++ e-prop çekirdeği (`nowacore.cpp`).

[Unreleased]: https://github.com/7mertyavuz/NOW-A/compare/b675cfa...HEAD
