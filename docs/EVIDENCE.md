# NOW-A — Kanıt Dosyası

Bu dosya NOW-A'in **tüm kanıt turlarını** bir arada tutar: ne kanıtlandı, hangi
script'le, hangi figürle — ve **nerede kaybettik**. Ham sayıların tamamı
[`../BENCHMARKS.md`](../BENCHMARKS.md)'de; burası okunabilir özet.

Mimari ve modüllerin nasıl çalıştığı: [`ARCHITECTURE.md`](ARCHITECTURE.md).
Giriş ve hızlı başlangıç: [`../README.md`](../README.md).

> **Okuma sözleşmesi.** Buradaki her madde tekrarlanabilir bir script ve bir
> grafikle gelir. Benchmark deviren bir sonuç iddiası değildir. Kaybettiğimiz
> turlar silinmez — "dürüst negatif" etiketiyle aynen durur, çünkü çoğu bir
> sonraki turun yönünü onlar belirledi.

---

## Bölüm 1 — Prototip kanıt kapıları

Çekirdek mekanizmayı doğrulayan, her biri kendi script'i ve grafiğiyle gelen deneyler.

### Yerel öğrenme: BPTT'siz çalışan bellek (`alif_eprop.py`)

ALIF nöronları + üç-çarpanlı e-prop, **70 adım gecikmeli** ipucu görevini çözüyor —
yerel kuraldan çalışan bellek.

![çalışan bellek](../figures/alif_vs_lif.png)

### e-prop vs BPTT (`demos/bptt_compare.py`)

Aynı gecikmeli görevde yerel e-prop, altın-standart BPTT'nin **~%94'üne** ulaşıyor
(0.942 vs 1.000) — bu oyuncak görevde.

![bptt vs eprop](../figures/bptt_compare.png)

### Kararlılık (`demos/homeostasis_demo.py`)

Dale yasası + sinaptik ölçekleme ateşlemeyi hedefe çekiyor (**0.49 → 0.10**),
patlama yok.

![homeostaz](../figures/homeostasis.png)

### Öğrenme + büyüme + kararlılık tek döngüde (`merge.py`)

Şansta (%25) takılan 4-nöronlu ağ (son doğruluk 0.350) 32 nörona büyüyüp
**0.875'e (≈%87.5)** ulaşıyor — patlamadan (ateşleme hızı 0.15 < 0.5).

*Uyarı:* baştan 32-nöronlu eğitilen ağ **1.000** yapıyor; büyüme **yetersiz** ağa
yardım eder ama doğru-boyutlu tavana burada yetişemez. Nitekim script'in kendi son
kapısı bunu dürüstçe `[FAIL]` yazar: *"büyüyen, sabit-büyük tavana yaklaştı
(fark 0.12 < 0.12)"* — 0.125'lik açık eşiğin tam sınırında. Mesaj net: nörogenez
**kapasiteyi açar** (0.35 → 0.875), doğru-boyutlu ağı **yenmez**.

![merge](../figures/merge.png)

### Kodlama çalışması (`demos/coding_compare.py`)

Oran / gecikme / popülasyon kodlayıcıları. Bir görevde **gecikme (TTFS) kodlaması**
Poisson orana göre **~8× az spike** kullanıp daha da doğru çıktı.

![kodlama](../figures/coding_compare.png)

### Boyut-bağımsız gömü kodlaması (`encoder.zscore_topk`)

Yüksek-boyutlu bir gömü (embedding) vektörünü — metin gibi — spike'a çeviren
dördüncü kodlayıcı. EMBER'den ([arXiv:2604.12167](https://arxiv.org/abs/2604.12167))
uyarlanan **z-score standardize top-k popülasyon kodu**. Ham kosinüs benzerliğiyle
sabit eşikte üretilen kodun seyrekliği boyut arttıkça 0'a çökerken (concentration of
measure), z-score versiyonda **seyreklik tüm boyutlarda tam sabit** (CV≈0).

*Dürüst sınır:* saf sıralama için z-score top-k = naif top-k; kazanç eşik/seyreklik
stabilitesinde. Script: `benchmarks/zscore_topk_retention.py`.

![zscore top-k](../benchmarks/zscore_topk_retention.png)

### Apoptoz — yapısal yaşam döngüsü (`demos/apoptosis_demo.py`)

Büyüme + aktiviteye bağlı budama: hiç entegre olmayan nöronlar silinir, homeostaz
kurtarılabilir olanları geri kazanır ("kullan ya da kaybet"). Hayalet bağlantı yok.

![apoptoz](../figures/apoptosis.png)

### Online akış döngüsü (`demos/online.py`)

Akışta "surprise" (hareketli hata) dağılım kaymasında nörogenezi tetikler; büyüme
kendini sınırlar; ateşleme sınırlı kalır.

![online](../figures/online.png)

### C++ çekirdek (`nowacore.cpp`, `demos/cpp_bench.py`)

Tam e-prop adımı (uygunluk + Δw + Adam) C++'ta, sıfır-kopya ağırlıklar + OpenMP:
**birebir aynı sonuç, ~7–9× hız** (2 çekirdek). Temel bir kazanç değil — NumPy zaten
BLAS kullanıyor; çekirdek sayısıyla ölçeklenir.

![cpp hızlanma](../figures/cpp_speedup.png)

---

## Bölüm 2 — Standart benchmark'lara bağlanma

Prototip kapıları kendi-referanslıydı. Bu aşama **standart protokole** geçişin kanıt
dosyasıdır: tam 28×28 MNIST, class-incremental sürekli öğrenme, çoklu-seed, zamansal saha.

### Ölçek kapısı — tam MNIST geçildi

500 recurrent LIF nöron, gecikme kodlama, iki-geçişli e-prop → resmi 10k testte
**%92.8**. (SOTA değil — basit MLP ~%98 yapar; iddia: *yerel kural + spiking, gerçek
ölçekte artık öğreniyor.*)

### Split-MNIST class-IL (zor ayar)

Tek 10-yollu head, test'te görev etiketi yok (literatürün zor saydığı hal).
3 seed, ortalama ± std:

| Yöntem | Final ACC | Not |
|---|---|---|
| MLP + ER (ham replay) | **0.889 ± 0.002** | güçlü basit baseline |
| NOW-A hibrit (büyüme + replay, CE) | 0.771 ± 0.025 | **A1** ile 0.680'den yükseldi |
| NOW-A + B1 int4 latent replay | 0.711 ± 0.012 | **12.4× az bellek**, head-only |
| NOW-A + B2 apoptoz (p=0.5) | 0.789 ± 0.011 | **yarı parametre** (250 nöron) |
| NOW-A + adaptif tetikleme | 0.789 ± 0.010 | **220 nöron, otomatik** |

**Tur bulguları:**

- **A1 · CE readout.** SNN okuma kaybını MSE→cross-entropy'ye geçirmek hibridi
  0.680 → 0.771'e taşıdı; MLP+ER boşluğunu 0.20'den 0.12'ye indirdi.
- **A2 · Ham latent replay** — *dürüst negatif*. Donmuş devreyi ham replay'le
  güncellemek ACC'yi düşürdü; doğru biçim ham değil, sıkıştırılmış latent (B1).
- **B1 · Sıkıştırılmış latent replay.** Ham piksel yerine 1-bit/int4 spike özniteliği
  sakla, yalnız-head güncelle. int4 kuantizasyon **12.4× bellek↓** ile ~kayıpsız.
  **Kritik bulgu:** latent replay büyümeyle *çelişiyor* — büyüyen nöronlar eski
  örneklerde görünmez, kod çöker; yalnız *sabit çıkarıcı* rejiminde çalışıyor.
- **B2 · Apoptoz.** Yeni nöronların düşük-aktiviteli yarısını budamak doğruluğu
  **düşürmüyor, artırıyor** (0.773 → 0.789), parametreyi **yarıya** indiriyor,
  varyansı 3× azaltıyor — "büyüt-sonra-buda"nın saf büyümeye üstünlüğünün sayısal kanıtı.
- **Adaptif tetikleme.** Elle eşik yok: büyüme yetersizlikle tetikleniyor (kolay görev
  az, zor görev çok nöron), apoptoz aktivite eşiğiyle otomatik sayıyor → 0.789 @ 220
  nöron, tam otomatik.

### A4 — bellek bütçesi eğrisi (ürün metriği)

Sabit BAYT bütçesinde hangi replay kazanıyor? Ham piksel (784 B/örnek) vs int4 latent
(252 B/örnek):

![bellek eğrisi](../benchmarks/a4_memory_curve.png)

*Dürüst sonuç:* **MLP+ER ham replay bayt-başına baştan sona önde** (statik MNIST güçlü
MLP'yi kayırıyor). NOW-A içinde **int4 latent, ham hibride bayt-başına denk** ve onun
inemeyeceği çok sıkı bütçelere iniyor. Latent replay'in yeri "MLP'yi yen" değil —
**cihazda çok sıkı bellekte hâlâ çalışan tek SNN seçeneği.**

### C1 — Zamansal saha

MNIST statik bir görüntü; orada SNN doğal olarak dezavantajlı. Bilgi tümüyle
*zamansal* olduğunda oran-baseline çöküyor.

> #### 🔴 GERİ ÇEKİLDİ ve YENİDEN YAZILDI (2026-07)
>
> Eski tablo SNN=1.000'i yalnız **oran-MLP** (zaman-toplamı + lineer softmax) ≈0.32
> ile kıyaslayıp bundan *"SNN gerekli"* sonucunu çıkarıyordu. Ama `make_temporal`'da
> sınıf bilgisi tamamen "hangi kanal **ne zaman**" zamanlamasındadır ve kanal
> marjinali sınıflar arası ~özdeştir. **Zaman ekseninde toplam almak bilgiyi
> fiziksel olarak yok eder** — o baseline tanım gereği başarısız olmak zorundaydı.
> Tablo "SNN üstün" değil, "zaman-toplamı bilgiyi siler" diyordu.

Zamanı **gören ama spiking olmayan** baseline'lar eklendi (`run_temporal.py`,
hepsi saf NumPy). **Tam koşum** (2026-07-25, `per_class=500`, K=8, **3 tohum**
(0/1/2); ham log `benchmarks/c1_full.log`). Önceki tablo kısaltılmış koşumdandı
(tek tohum, rate_linear 0.331):

| Model | Spiking? | Zamanı görür? | Test ACC (3 tohum) |
|---|---|---|---|
| rate_linear (zaman-toplamı) | hayır | **HAYIR** | **0.320 ± 0.023** (0.290 / 0.325 / 0.345) |
| **flat_linear** ((T×C) düz + **lineer**) | hayır | evet | **1.000** (3/3 tohum) |
| flat_mlp ((T×C) düz + gizli katman) | hayır | evet | **1.000** (3/3 tohum) |
| conv1d (zamansal evrişim + max-pool) | hayır | evet | **1.000** (3/3 tohum) |
| NOW-A SNN (e-prop) | EVET | evet | **1.000** (3/3 tohum) |
| *şans* | — | — | *0.125* |

**`flat_linear` gerçekten 1.000** — kısaltılmış koşumun sonucu tam veriyle
doğrulandı ve tohuma duyarlı değil. Yani geri çekme kararı tam koşumda da geçerli.

**Dürüst sonuç:** görev bilgisi ham spatiotemporal tensörden **lineer olarak**
çözülebiliyor. Ne spiking, ne recurrence, ne zamansal model gerekiyor — yalnız
zaman eksenini toplamamak yeterli. **"SNN gerekli" iddiası bu arenada
desteklenmiyor** ve C1 o amaçla sunulmamalıdır.

**Geriye kalan doğru mesaj:** rate-baseline'ın düşmesi, statik/oran-tabanlı
işlemenin zamansal bilgiyi imha ettiğini gösterir — bu hâlâ anlamlı bir noktadır
(MNIST'te SNN'in neden dezavantajlı olduğunu açıklar). Ama SNN'in bu arenadaki
argümanı **doğruluk değil enerjidir**: aynı doğruluk, çok daha az SynOps.

#### ✅ F1.3 — ayırt edici arena kuruldu (`make_temporal_bind`, 2026-07-25)

Yukarıdaki "açık iş" kapatıldı. Yeni görev **zamansal bağlama (binding)**:
sınıf = **(A + B) mod 4**; A dizinin **başında**, B **sonunda** verilir.

Lineer okuyucunun neden çöktüğü **ampirik değil, kurgusaldır**: girdi A ve B'nin
one-hot kodlarının birleşimidir ve A her sınıf içinde **tam dengeli** dolaştırılır
(`per_class % n_classes == 0` zorunlu), dolayısıyla sınıfın marjinal bilgisi ne
A'da ne B'de vardır — yalnız **çarpımlarında**. Lineer model yalnız marjinalleri
görebildiği için tanım gereği şansta kalır. Çözüm A'yı **hatırlamayı** ve
**nonlineer birleştirmeyi** gerektirir.

Ölçülen (3 tohum, 4 sınıf, 40 kanal, T=40, per_class=252; şans = 0.250;
ham log `benchmarks/bind_full.log`):

| Model | Spiking? | Nonlineer? | Test ACC (3 tohum) |
|---|---|---|---|
| rate_linear (zaman-toplamı) | hayır | hayır | 0.333 ± 0.078 |
| **flat_linear** ((T×C) düz + lineer) | hayır | hayır | **0.271 ± 0.029** ≈ şans |
| flat_mlp ((T×C) düz + gizli katman) | hayır | **EVET** | **1.000 ± 0.000** |
| NOW-A SNN (e-prop) | EVET | EVET | **1.000 ± 0.000** |

**Kabul ölçütü karşılandı:** `flat_linear` şansta kalırken SNN 1.000.
`make_temporal`in aksine bu bir **yetenek kanıtıdır** — zamanı görmek yetmiyor.

⚠ **Ama yine "SNN gerekli" DEMİYOR.** `flat_mlp` de 1.000 yapıyor. Bu arenanın
ayırt ettiği şey **lineer vs nonlineer zamansal model**dir, spiking vs
non-spiking değil. SNN'in buradaki argümanı doğruluk değil **enerjidir**.
Bu, C1'in dürüst tavanıdır ve öyle sunulmalıdır.

⚠ **Ölçülmüş sınır:** bağlama sinyali örnek başına yalnız **iki spike**tır.
Jitter/gürültü/dağıtıcı kanal eklendiğinde görev "zor" olmuyor, bu örneklem
boyutunda **öğrenilemez** hale geliyor — ölçüldü: `noise=0.005` + 8 dağıtıcı →
flat_mlp 0.244 (şans). Varsayılanlar bu yüzden temiz rejimde sabitlendi;
zorlaştırmak isteyen önce `per_class`'ı büyütmeli.

Üret: `cd benchmarks && python run_temporal_bind.py 0 1 2`

---

## Bölüm 3 — v4 turu: moat, enerji, GPU, gerçek event-veri

Bu tur NOW-A'in **gerçek farklılaştırıcısını** izole etti, **enerjiyi ölçtü**, GPU'ya
taşıdı ve gerçek event benchmark'larda dürüstçe test etti.

### C3 — Kendini-boyutlandırma vs sabit kapasite (`run_openended.py`)

> #### 🔴 GERİ ÇEKİLDİ ve YENİDEN YAZILDI (2026-07)
>
> Bu bölümün ilk hali **kontrolsüz bir eğitim-bütçesi confound'una** dayanıyordu.
> `run_adaptive` büyüme döngüsünün **her turunda** bir eğitim geçişi yapıyor,
> `run_fixed` ise sabit `EPOCHS` geçiş yapıyordu. Yani deney "kapasite tahsisi"
> farkını ölçtüğünü iddia ederken fiilen **"kapasite tahsisi + ~2× epoch"**
> ölçüyordu.
>
> Ölçüldü (yayınlanan konfigürasyon, seed 0): adaptive **20.100** gradyan adımı,
> fixed_large **9.900** → **2.03×**.
>
> Bu confound, dokümandaki açıklanamayan anomaliyi de açıklıyordu: fixed_xlarge
> (600 nöron, 0.76) fixed_large'dan (300 nöron, 0.83) **kötü** çıkıyordu. Kapasite
> artarken doğruluğun düşmesi anlamsızdı; sebebi 600 nöronun 3 epoch'ta
> yakınsamamasıydı. Eşit bütçede 600 nöron 0.95+ yapıyor.
>
> **Eski iddia — "sabit kapasite bu arenada hiçbir bütçede yakalayamıyor" — YANLIŞTI.**
> Aşağıdaki tablo bütçe-eşleşmeli protokolün sonucudur. Eski protokol kodda
> `LEGACY` etiketiyle korunuyor (tarihsel karşılaştırma için) ama çıktıda
> "bilimsel olarak geçersiz" diye basılıyor.

**Bütçe-eşleşmeli protokol, 6 tohum** (`benchmarks/results_c3_openended_6seed.jsonl`).
Her sabit baseline, adaptive'in **görev başına** harcadığı gradyan adımının aynısını
alır → tek değişken kapasite tahsisi kalır.

| Yöntem | Etkin nöron | Final ACC | Δ (adaptive − X) | %95 eşleşmiş CI |
|---|---|---|---|---|
| **NOW-A (self-sizing)** | **193** (önceden bilinmeden) | **0.934 ± 0.042** | — | — |
| fixed_small | 48 | 0.598 ± 0.095 | **+0.337** | [+0.271, +0.414] ✅ 0 dışı |
| fixed_large | 300 | 0.918 ± 0.070 | +0.016 | [−0.042, +0.070] ⚪ 0 içinde |
| fixed_xlarge | 600 | 0.953 ± 0.076 | −0.019 | [−0.066, +0.037] ⚪ 0 içinde |
| fixed_oracle (üniform, budamasız) | 195 | 0.843 ± 0.107 | **+0.091** | [+0.015, +0.180] ✅ 0 dışı |
| **fixed_prune** (üniform + aynı apoptoz) | 191 | **0.961 ± 0.049** | −0.026 | [−0.069, +0.009] ⚪ 0 içinde |

![moat](../figures/fig1_moat.png)

**Ne desteklenip ne desteklenmiyor:**

1. ✅ **Yetersiz provizyon gerçekten çöküyor.** fixed_small (48 nöron) eşit bütçeyle
   bile 0.598'de kalıyor. Kapasite önemli.
2. ✅ **Parametre verimliliği gerçek.** ~193 etkin nöron, 300 ve 600 nöronlu sabit
   ağlarla **ACC'de istatistiksel olarak eşit** (CI 0'ı içeriyor) — 1.6–3.1× daha az
   nöron. İddia "daha yüksek doğruluk" değil, **"aynı doğruluk, daha az nöron"**.
3. ⚠ **AYRIŞTIRMA — asıl mekanizma büyüt-sonra-buda, self-sizing değil.**
   `fixed_prune` kontrolü (adaptive'in büyüdüğü toplam kapasiteyi **üniform** açıp
   **aynı apoptoz kuralını** uygulamak) adaptive'i **yakalıyor** (0.961 vs 0.934,
   CI 0'ı içeriyor). Yani bu arenada işi yapan şey **aşırı-provizyon + aktiviteye
   bağlı budama** (yani **B2**), talep-güdümlü non-üniform büyüme değil. C3'ün
   B2'den ayrı bir doğruluk katkısı **yok**.
4. 🔴 ~~**Adaptive'in kalan — ve savunulabilir — değeri:** `fixed_prune`'un çalışması
   için ona "görev başına 83 nöron aç" denmesi gerekir. Açık-uçlu akışta bu sayı
   **bilinmez**. Adaptive onu veriden bulur (ör. `[100, 60, 80, 120, 40, 100]`).
   İddia = **kapasite seçimini bir hiperparametreden çalışma-zamanı davranışına
   çevirmek**; doğruluk üstünlüğü değil, **hiperparametre ortadan kaldırma**.~~

   ⚠ **P2 (2026-07-28) KAPSAM DARALTMASI — bu satır artık niteliksiz okunamaz.** Kör takvim kontrolü ölçtü ki kapasiteyi veriden **karar alarak** bulmanın ölçülebilir bir değeri **yok**: Δ(karar veren `s4` − sabit `s5_blind_fixed`) = **+0.005 CI [−0.038, +0.052] null**, p = 0.9097, 6/12 tohum, LOO-dayanıklı (12 tohum, ön-kayıtlı). Üstelik arama **kararı bedavadır** — kör takvime `s4`'ün bulduğu kapasite verilince koşum `s4`'ü **12/12 tohumda birebir** üretti. Yani doğru boyut **çevrimdışı bir kez** sabitlenebiliyor; çalışma-zamanı kararı gerekmiyor. Ayakta kalan: *kademeli büyütme + aktiviteye bağlı budama*. Detay: `docs/EVIDENCE.md` §C3 (P2).

> **Donanım okuması — bu bulgu bir zayıflık değil.** Bir FPGA/ASIC'te silikon alanı
> zaten **önceden** tahsis edilir; "nörogenez"in oradaki karşılığı hücre üretimi değil
> **güç kapılamadır**. `fixed_prune` tam olarak o donanım rejimidir (üniform
> aşırı-provizyon + aktiviteye bağlı kapatma) — ve çalıştığını ölçtük. Yani mekanizmanın
> donanım karşılığı doğrulanmış oluyor. `fixed_oracle`'ın (aynı boyut, budama **yok**)
> belirgin şekilde kötü olması, kazancı verenin **kapatma** olduğunu gösteriyor.
> Tam tartışma, hakem itirazının birebir cevabı ve açık iş kalemleri:
> **[`DONANIM_KAPASITE.md`](DONANIM_KAPASITE.md)**.

#### ✅ F1.6 — bütçe-eşleşmeli ablation matrisi (`ablation_budget.py`, 2026-07-25)

`fixed_prune` bulgusundan sonra asıl soru şuydu: *döngüdeki her bileşen tek tek
çıkarıldığında ne kaybediyoruz?* Bu tablo onu **tek arenada, tek koşumda,
bütçe-eşleşmeli ve 6 tohumla** ölçer (bütçe yayılımı **1.000×**; her ablation
`full`'ün görev-başı gradyan adımının aynısını alır). Ham log
`benchmarks/ablation_budget.log`.

| Varyant | Etkin nöron | ACC (6 tohum) | Δ (full − X) | Eşleşmiş %95 CI |
|---|---|---|---|---|
| **full** (hepsi açık) | 181 | 0.905 ± 0.086 | — | — (referans) |
| no_grow (üniform kapasite) | 182 | 0.933 ± 0.087 | −0.028 | [−0.101, +0.038] ⚪ 0 içinde |
| **no_prune** (apoptoz yok) | 423 | 0.814 ± 0.141 | **+0.090** | **[+0.028, +0.155] ✅ 0 dışı** |
| no_freeze (izolasyon yok) | 135 | 0.977 ± 0.044 | −0.073 | [−0.158, +0.001] ⚪ 0 içinde |
| **no_replay** (ER yok) | 225 | 0.119 ± 0.032 | **+0.785** | **[+0.698, +0.860] ✅ 0 dışı** |
| no_replay_no_freeze (ikisi de yok) | 163 | 0.181 ± 0.021 | +0.723 | [+0.647, +0.793] ✅ 0 dışı |

**Okuma — hangi bileşen gerçekten taşıyor:**

1. 🥇 **Replay ezici biçimde birinci (+0.785).** ER tamponu kaldırıldığında tek-head
   class-IL **şansa çöküyor** (0.119; şans = 0.083). Bu arenada unutmayı önleyen
   şey büyük ölçüde replay'dir.
2. 🥈 **Apoptoz gerçek ve ölçülebilir (+0.090, CI 0'ı dışlıyor).** Üstelik nöron
   sayısını **yarıdan fazla** düşürüyor (181 vs 423). B2'nin taşıyıcı olduğu
   bulgusu bağımsız olarak doğrulanıyor.
3. ❌ **Talep-güdümlü nörogenezin ölçülebilir katkısı YOK.** `no_grow` (aynı toplam
   kapasiteyi üniform açmak) 0.933 ile full'ün (0.905) **üstünde**, CI 0'ı içeriyor.
   Bu, `fixed_prune` bulgusunun ayrıştırma tarafından bağımsız teyidi.
   ⚠ **Kapsam (O2c, 2026-07-28):** bu **sentetik** arenanın ablasyonudur ve burada
   arama takvimi bir değişken değildir (sabit bütçe altında arama/eğitim ayrımı yok).
   **Gerçek DVS** arenasında aynı yönlü sonuç **arama takvimine bağlı** çıktı:
   `s4_pass1` takviminde talep-güdümlü kol üniform kolun **üstüne** geçiyor
   (tahsis kalitesi +0.065, n = 24). İki arena çelişmiyor — protokolleri farklı;
   ayrıntı §C3 (O2/O2c).
4. ⚠ **Grow-freeze izolasyonunun bu arenada ölçülebilir faydası yok — işaret ters.**
   `no_freeze` 0.977 ile full'ün üstünde (Δ = −0.073, CI [−0.158, **+0.001**] sıfırı
   *kıl payı* içeriyor). Yani donma, replay zaten varken doğruluğa katkı sağlamıyor,
   muhtemelen kapasite kullanımını kısıtladığı için maliyet getiriyor. **Dikkat:**
   bu, izolasyon *sertifikalarını* çürütmez (onlar bit-düzeyi bir garantiyi
   kanıtlar, doğruluk faydası iddia etmez) — ama "donma doğruluğu artırır"
   demenin desteklenmediğini gösterir.
5. 🔬 **2×2 tamamlandı (H3, 2026-07-26): freeze'in katkısı replay'siz rejimde de YOK.**
   Tek-eksenli `no_freeze` ölçülürken replay AÇIKTI — "izolasyon gereksiz" mi yoksa
   "replay aynı işi yaptığı için gereksiz" mi ayırt edilemiyordu. Eksik hücre
   (`no_replay_no_freeze`: her ikisi kapalı) 6 tohumla eklendi:

   |  | replay AÇIK | replay KAPALI |
   |---|---|---|
   | **freeze AÇIK** | full 0.905 | no_replay 0.119 |
   | **freeze KAPALI** | no_freeze 0.977 | no_replay_no_freeze 0.181 |

   Kritik kıyas **no_replay − no_replay_no_freeze = Δ −0.062, CI [−0.097, −0.028]
   (0 dışı), Wilcoxon p = 0.031**: replay kapalıyken freeze'i AÇMAK doğruluğu
   düşürüyor (ikisi de ~şans 0.083 civarında çökmüş; freeze-KAPALI *hafif daha iyi*).
   Yani freeze'in doğruluk faydası **her iki replay rejiminde de yok** — "replay
   maskeliyordu" hipotezi elendi. Bu, izolasyon *sertifikalarını* (bit-düzeyi
   garanti, `test_locality_certificate.py`) **çürütmez**; yalnız "grow-freeze
   doğruluğu artırır" iddiasının bu arenada desteklenmediğini kesinleştirir.
   ⚠ E2 hattındaki bölge-routing izolasyonu **farklı bir mekanizma**; bu tablo onun
   hakkında bir şey söylemez. Ham log: `benchmarks/ablation_2x2.log`.

**Kapsam:** homeostaz bu matriste **yok** — `ScaledSNN` homeostatik ölçekleme
içermiyor (o `core.py`'de yaşıyor ve `ablation_matrix.py`'de canlı ölçülüyor).
Uydurma bir satır eklemektense eksikliği yazmak doğrusudur.

**Referansın doğruluğu testle çivili:** `tests/test_ablation_reference.py`,
`full` varyantının `run_openended.run_adaptive` ile **bit-aynı** (ACC, etkin nöron,
görev-başı bütçe) olduğunu doğrular. İlk yazımda bu sapmıştı (full 0.934 yerine
0.733 veriyordu, tüm ablation'lar "full'den iyi" görünüyordu) ve tablo kendi
içinde tutarlı durduğu için gözle yakalanmıyordu.

Üret: `cd benchmarks && python ablation_budget.py 0 1 2 3 4 5`

**SAFA head-to-head** (`benchmarks/safa_style_baseline.py`, 6 tohum, bütçe-eşleşmeli;
ham log `benchmarks/safa_6seed.log`): aynı bütçe confound'u bu kıyası da vuruyordu —
eski **"+0.171, Wilcoxon p = 0.031"** sonucu bütçe-eşleşmemiş protokoldendi ve
**geri çekilmiştir**. Script artık adaptive'i önce koşup SAFA'ya ve fixed_large'a
aynı **görev-başı** bütçeyi veriyor. Yeniden koşuldu (2026-07-25); bütçe sütunu üç
yöntemde de tohum bazında birebir eşit (ort. 17.950 örnek):

| Yöntem | ACC (6 tohum) | etkin nöron | ACC/etkin | önceden kapasite? |
|---|---|---|---|---|
| fixed_large | 0.953 ± 0.049 | 360 | 2.65e-3 | evet (sabit omurga) |
| safa_sparse | 0.925 ± 0.066 | 304 | 3.04e-3 | evet (sabit omurga) |
| **NOW-A_adaptive** | 0.941 ± 0.059 | **188** | **5.00e-3** | **HAYIR** |

- NOW-A − safa_sparse: Δ = **+0.016**, eşleşmiş CI **[−0.032, +0.076]** ⚪ 0 içinde
- NOW-A − fixed_large: Δ = **−0.012**, eşleşmiş CI **[−0.032, +0.012]** ⚪ 0 içinde

**Dürüst null:** bütçe eşitlenince ACC farkı **kayboluyor** (+0.171 → +0.016). Üç
yöntem aynı doğruluk bandında. Ayakta kalan iki ayırt edici: (a) **ACC/etkin nöron
1.6–1.9× daha iyi** — aynı doğruluk, 188 nörona karşı 304/360; (b) SAFA ve
fixed_large omurga boyutunu **baştan** almak zorunda, NOW-A onu akıştan buluyor
(tohuma göre 125–239 etkin). 6/6 tohumda tutarlı çıkan eski sonuç aslında şüphe
uyandırmalıydı: sistematik bir protokol farkı tam olarak böyle davranır, gerçek ama
küçük bir etki bu kadar tutarlı olmaz.

> ### ⚠ Gerçek olay verisinde tekrarlamıyor — ve bütçe kontrolünden sonra DAHA KÖTÜ
>
> **DVS128 sınıf-artımlıda moat tekrarlamıyor.** 3 tohumla olumlu görünen sonuç,
> 6 tohumlu eşleştirilmiş analizde tersine dönmüştü (adaptive − fixed_large
> = −0.015, CI [−0.102, 0.069], p = 1.0). Eşik taraması da kurtarmıyordu.
>
> **BÜTÇE KONTROLÜ UYGULANDI (2026-07-25).** `run_dvs_moat.py` gerçekten de
> sentetik arenadakiyle **aynı confound'u taşıyordu**: `run_adaptive` büyüme
> döngüsünün her turunda ekstra bir eğitim geçişi yapıyor, `run_fixed` sabit
> `epochs` alıyordu. Sentetik yolda ölçülen fark **3.0×** (adaptive 3600 vs fixed
> 1200 gradyan adımı) — kontrollü arenadaki 2.03×'ten bile büyük. `Budget`,
> `_learn()`/`_batch()`, `task_budget=` ve `fixed_prune` ayrıştırma kontrolü
> `run_openended.py`'den birebir taşındı.
>
> **6 tohum, bütçe-eşleşmeli, gerçek DVS128** (`benchmarks/dvs_moat_matched.log`;
> ssm2 tabanı, thr = 0.5, GPU). Bütçe yayılımı **1.004×** — eşleşme doğrulandı:
>
> | Yöntem | ACC (6 tohum) | etkin nöron | önceden kapasite? |
> |---|---|---|---|
> | fixed_small | 0.203 ± 0.083 | 60 | evet |
> | fixed_large | **0.384** [0.367, 0.400] | 320 | evet |
> | **fixed_prune** (üniform + aynı apoptoz) | **0.411** ± 0.017 | 318 | evet |
> | NOW-A_adaptive | 0.359 [0.308, 0.405] | 285 | HAYIR |
>
> - adaptive − fixed_large: Δ = **−0.026**, CI **[−0.087, +0.027]** ⚪ 0 içeriyor
>   → null (önceki bulgu **değişmedi**, artık bütçe-eşleşmeli olarak da geçerli)
> - adaptive − **fixed_prune**: Δ = **−0.052**, CI **[−0.103, −0.004]** 🔴 **0'ı
>   dışlıyor** (Wilcoxon p = 0.156, 4/6 tohum fixed_prune lehine)
>
> **BULGU (bu tablo = `acc` modu, ep = 12 referansı).** Sentetik arenada
> `fixed_prune` adaptive'e yalnız *denk* çıkıyordu; gerçek olay verisinde mutlak-eşik
> (`acc`) modunda **onu geçiyordu** (Δ = −0.052). 🔶 **AMA bu, bozuk durdurma
> kriterinin sonucuydu:** aşağıdaki KÖK-NEDEN + H1/H2 bölümü gösteriyor ki (i) mutlak
> eşik zor görevlerde hiç tetiklenmiyor ve (ii) büyüme sinyali yakınsamamış bir ağdan
> okunuyordu. **Göreli plato kriteri + sinyal onarımıyla dezavantaj YARIYA iniyor
> ama sabit bütçede parite YOK (aşağıdaki I1 kontrolü; "Senaryo A" geri çekildi).**
> Bu satır tarihsel `acc`-modu bulgusu olarak korunur.
>
> **Mekanizma: varyans.** fixed_prune tohumlar arası çok kararlı
> ([0.386–0.436], std 0.017); adaptive iki tohumda belirgin çöküyor
> ([0.394, 0.436, 0.386, **0.284**, 0.390, **0.261**], std 0.062). Fark
> ortalamadan değil, adaptive'in **6 tohumun 2'sinde başarısız olmasından**
> geliyor.
>
> #### 🔬 KÖK-NEDEN TEŞHİSİ (2026-07-25) — "gürültü" değil, **kriter mis-spesifikasyonu**
>
> Varyansın sebebi "DVS gürültüsü büyümeyi bozuyor" diye açıklanmamalıydı — bu
> ölçülmemiş bir nedensellikti. Logdaki büyüme desenleri asıl sebebi gösteriyor:
>
> ```
> [ 96, 112,  32, 128, 128] → 0.394     [ 80, 128,  16, 128, 128] → 0.284
> [112, 128,  32, 128, 128] → 0.436     [ 96,  48, 112, 128, 128] → 0.390
> [ 96, 128, 112, 128, 128] → 0.386     [112,  32, 128, 128, 128] → 0.261
> ```
>
> **Altı tohumun altısında da son iki görev büyüme tavanına (128) çarpıyor.**
> Durdurma kriteri `train_acc ≥ GROW_ACC = 0.90`, ama bu kurulumda ulaşılabilir
> en iyi **test** doğruluğu ~0.42. Yani kriter geç görevlerde **hiç tetiklenmiyor**;
> büyüme açık döngüde tavana kadar gidiyor.
>
> **Doğru ifade:** *"talep-güdümlü büyüme", zor görevlerde sessizce **"tavana kadar
> büyü"ye dejenere oluyor** — yani düzensiz, tohuma bağımlı bir aşırı-provizyona.*
> `fixed_prune`'un üstünlüğü tam da buradan geliyor: aynı aşırı-provizyonu **üniform**
> yapıyor, dolayısıyla tohum kaynaklı düzensizlik yok.
>
> **Mutlak eşik, yalnız o doğruluğun erişilebilir olduğu görevlerde anlamlıdır.**
> Sentetik arenada `GROW_ACC = 0.97` ve ulaşılabilir doğruluk 1.0 olduğu için kriter
> çalışıyordu; gerçek veride varsayım çöküyor. Bu, mekanizmanın kendisinin değil,
> **durdurma kriterinin** kusuru — ve düzeltilebilir.
>
> **Uygulanan düzeltme:** `run_dvs_moat.py` artık her görev için durma nedenini
> (`criterion` / `plateau` / `cap`) ve eğitim-doğruluğu izini basıyor; hepsi `cap`
> ise açık bir **TANI uyarısı** veriyor. Ayrıca mutlak eşiğe alternatif olarak
> **plato kriteri** eklendi (`--grow-mode plateau`, env `NOWA_GROW_MODE`): *"blok eklemek artık
> `PLATEAU_MIN_GAIN` kadar iyileştirmiyorsa dur"* — erişilebilir doğruluk
> varsayımı içermez, her zorlukta tetiklenir. Sentetik akıl-sağlığı koşumunda
> `acc` modu 1/5 görevde tavana çarparken `plateau` **0/5** ile hepsinde
> tetiklendi.
>
> #### 🟡 DARALTILDI — plato dezavantajı AZALTIYOR ama sabit bütçede PARİTE YOK (H1+H2 → I1 kontrolü, 2026-07-26)
>
> ~~**SENARYO A: plato kriteri + sinyal onarımı mekanizmayı KURTARIYOR.**~~ Bu iddia
> **kendi kontrolümüzde daraltıldı** (`engineering methodology contract` md. 4: "sonuç lehine çıktıysa bir kez
> daha şüphelen"). H2'nin "kurtardı" sonucu, koşumlar-**arası** bir bütçe farkını
> içeriyordu (aşağıda I1). Sabit mutlak bütçede plato **pariteyi sağlamıyor** — yalnız
> dezavantajı yarıya indiriyor. Aşağıda önce onarım (H1, geçerli), sonra H2 (koşum-içi
> eşleşmeli ama koşumlar-arası değil) ve düzeltici I1 kontrolü.
>
> Yukarıdaki ~~"plato henüz doğrulanmadı, büyüme kararı gürültülü bir tahmine
> bakıyor"~~ açık işi kapatıldı. İki katmanlı kusur bulundu ve onarıldı:
>
> **H1 — büyüme SİNYALİ de bozuktu** (`benchmarks/growth_signal_diag.log`). Büyüme
> kararı, yeni blok eklendikten sonra **yalnız 1 pass** eğitimin ardından okunuyordu
> → yarı-eğitilmiş ağın anlık görüntüsü; ardışık okumalar ~0.6 salınıyordu. Teşhis:
> (b) ölçüm deterministik (eğitimsiz 5 tekrar std = 0.000), (c) öğrenme kararsız
> değil (sabit mimaride sinyal biriken eğitimle 0.99'a oturuyor, geç |Δ| = 0.007);
> sebep (a) **yakınsamama** + geç görevlerde **replay-karışımı swing'i**. Onarım:
> blok başına `NOWA_GROW_PASSES = 3` eğitim pass'i + karar sinyaline EMA yumuşatma
> (`NOWA_GROW_SMOOTH = 0.5`). Yumuşatılmış karar-sinyali ardışık-fark std'si < 0.15
> (ham iz hâlâ raporlanıyor). ⚠ K pass bütçeyi artırır (2026-07 confound ailesi)
> ama `fixed_*` baseline'lar görev-başı bütçeyi aldığı için **eşleşme korundu**:
> her tohumda yayılım ~1.001 (≤1.05).
>
> **H2 — plato vs acc, 6 tohum, KOŞUM-İÇİ eşleşmeli, gerçek DVS128** (ssm2, thr = 0.5,
> ep = 6, GPU; `dvs_moat_acc.log` / `dvs_moat_plateau.log`). ⚠ Koşum-**içi** bütçe
> eşleşmeli (yayılım ~1.001) ama koşumlar-**arası** DEĞİL — plato az büyüdüğü için
> adaptive'in bütçesi düşük (~44.8k vs acc ~48.5k) ve fixed'lar ona eşitlendiği için
> **onlar da az eğitim aldı**. Bu yüzden aşağıdaki plato Δ'sı yanıltıcı:
>
> | Mod | adaptive | fixed_prune | adaptive−fixed_prune | TAVAN/5 |
> |---|---|---|---|---|
> | acc (mutlak eşik) | 0.307 | 0.388 | −0.081, CI [−0.116, −0.046] 🔴 0 dışı | 3.17 |
> | plateau (göreli) | 0.369 | 0.353 | +0.017, CI [−0.053, +0.098] ⚪ 0 içinde | 1.50 |
>
> **Δ ayrıştırması:** acc→plato'da adaptive−fixed_prune farkı +0.098 iyileşti; bunun
> **+0.062'si adaptive'in yükselmesinden, −0.035'i fixed_prune'un DÜŞMESİNDEN** geliyor.
> Yani "iyileşmenin" ~%36'sı baseline'ın kötüleşmesi — ve fixed_prune grow-mode
> kullanmaz, tek farkı devraldığı düşük bütçedir. Bu, sonucu şüpheli kıldı → I1.
>
> **I1 — SABİT MUTLAK BÜTÇE kontrolü (N = 44.000, her yönteme eşit), 6 tohum**
> (`benchmarks/fb_acc.log` / `fb_plateau.log`; `--fixed-budget`). Koşumlar-arası bütçe
> artık aynı: acc 44.279, plateau 44.302 → **spread 1.002 ✓**.
>
> | Mod | adaptive | fixed_prune | adaptive−fixed_prune | TAVAN/5 | etkin |
> |---|---|---|---|---|---|
> | acc | 0.291 ± 0.107 | 0.418 ± 0.036 | **−0.127, CI [−0.234, −0.022]** 🔴 0 dışı | 3.50 | 312 |
> | plateau | 0.318 ± 0.075 | 0.382 ± 0.032 | **−0.064, CI [−0.135, −0.006]** 🔴 **0 dışı** | 1.00 | 238 |
>
> 🔴 **STATÜ (L3, 2026-07-27): bu manşet GERİ ÇEKİLDİ — n = 12 ile kesinleşti.**
> Aşağıdaki −0.064, havuz eşleşmesiyle −0.042 CI [−0.099, +0.004] oluyordu (K1a) ve
> L1 bunu geçici olarak askıya almıştı (daralma tohum 4'ün çöküşünden geliyor olabilirdi).
> **12 tohumda çözüldü:** Δ = **−0.045 CI [−0.097, +0.005]** (0 içeriyor), altı yeni
> tohum aynı null'u bağımsız üretti ve tohum 4 artık belirleyici değil. Yani *"tespit
> edilebilir şekilde altında"* **geçerli değildir**. ⚠ Ama "parite/denk" de **denemez**
> (nokta tahmini −0.045, 9/12 tohum negatif). Detay: L3 bölümü.
>
> **SONUÇ (daraltıldı → 🔴 n = 12'de GERİ ÇEKİLDİ).** Sabit bütçede plato modunda bile adaptive fixed_prune'un
> **tespit edilebilir şekilde ALTINDA** (Δ = −0.064, eşleşmiş CI 0'ı dışlıyor;
> Wilcoxon p = 0.094, 5/6 tohum — 6/6 değil, sınırda). H2'deki plato Δ = +0.017 (null)
> → sabit bütçede Δ = −0.064; **kayan ~0.08, koşumlar-arası bütçe farkındandı.** Yani:
> - ❌ *"plato self-sizing'i kurtardı / adaptive fixed_prune'a denk"* — **geri çekildi.**
> - ✅ **Ayakta kalan:** plato dezavantajı **yarıya indiriyor** (−0.127 → −0.064),
>   TAVAN'a çarpmayı **3.50 → 1.00/5** düşürüyor ve adaptive'i **daha az nöronla**
>   çalıştırıyor (238 vs fixed 320) — ama gerçek olay verisinde **parite yok**.
>
> **Ek gözlem — fixed_prune bütçeye mi duyarlı?** 4 konfigürasyonda fixed_prune:
> 0.388 (acc ~48.5k), 0.353 (plato ~44.8k), 0.418 (acc-sabit 44k), 0.382 (plato-sabit
> 44k). Yayılım 0.065; ama her ölçümün std'si 0.03–0.05 ve daha çok bütçe monoton
> daha yüksek doğruluk **vermiyor** (0.418 < düşük-bütçe değil). Yani fixed_prune'un
> koşumdan koşuma oynaması **gürültü + blok-boyutu** düzeyinde, temiz bir bütçe etkisi
> değil — n = 6'nın gücü ikisini ayıramıyor. (H2'deki 0.353↔0.388 farkı da bu gürültüye
> düşüyor.)
>
> **Doğru ifade:** *self-sizing'in durdurma kriteri göreli (plato) olmalı ve
> yakınsamış/yumuşatılmış bir sinyalden okunmalı — bu, kriteri belirgin biçimde
> iyileştirir (daha az aşırı-provizyon, daha az tavan); ama bu arenada talep-güdümlü
> büyüme hâlâ üniform-aşırı-provizyon-artı-budamanın altında kalıyor.*
>
> ⚠ **ATIF DÜZELTİLDİ (J1, aşağıda).** Yukarıdaki −0.064 **ölçüm olarak geçerlidir**,
> ama *sebebi* burada yanlış ima edilmişti. Bu satır "talep-güdümlü **tahsis**
> üniformdan kötü" diye okunuyordu; J1 kontrolü bunun **yanlış** olduğunu gösterdi.
> Bulunan tahsis baştan verildiğinde üniformun altında değil (+0.037). Adaptive'in
> −0.064'ü **arama maliyetinden** geliyor: kendi bulduğu mimariye karşı bile
> −0.100 (6/6 tohum). Bu bloğu tarihsel kayıt olarak koruyoruz; geçerli atıf J1'dedir.
>
> **I2 — daha çok eğitimde de tutuyor mu? (N = 60.000, 6 tohum;** `fb60_*.log`**).**
> ⚠ `--fixed-budget` altında `--epochs` ATIL (bütçe eğitimi kapar); "ep = 12"nin
> confound-suz karşılığı daha yüksek bütçedir (doğal ep = 12 koşumlar-arası bütçe
> farkını geri getirir). N = 60k'da (koşumlar-arası spread 1.001):
>
> | Mod | adaptive | fixed_prune | adaptive−fixed_prune | TAVAN/5 |
> |---|---|---|---|---|
> | acc | 0.349 | 0.430 | −0.081, CI [−0.120, −0.039] 🔴 0 dışı | 3.33 |
> | plateau | 0.367 | 0.406 | **−0.038, CI [−0.060, −0.018]** 🔴 0 dışı, **6/6 tohum p = 0.031** | 2.00 |
>
> Geri çekme **yüksek bütçede de tutuyor, hatta daha temiz**: plato modunda adaptive
> 6/6 tohumda fixed_prune'un altında. Daha çok eğitim farkı **daraltıyor** (−0.064 @44k
> → −0.038 @60k) ama **kapatmıyor**. Senaryo A ep = 12 düzeyinde de kurtulmuyor.
>
> ⚠ **Sınırlar (dürüstlük):** (1) esas koşum ep = 6 (eski referans ep = 12; mutlak
> sayılar aşağı kaydı, adaptive 0.359 → 0.291); daha-çok-eğitim I2'de N = 60k ile
> sınandı (doğal ep = 12 confound geri getirdiği için koşulmadı). (2) Üç değişiklik birlikte
> uygulandı (K-pass + EMA + plato); grow-mode A/B'si **kontrollü** (K-pass ve EMA her
> iki kolda da aynı, tek fark durdurma kriteri — bu lehte bir nokta). (3) Koşumlar
> chunk'landı; 6-tohum CI'ları elle birleştirildi (I3 script'e taşıyor).
>
> Üret: `python run_moat_multiseed.py 0 1 2 3 4 5 --model ssm2 --thr 0.5 --gpu 1
> --dvs-dir C:/dvsdata --grow-mode {acc|plateau} --fixed-budget 44000 --out X.log`
>
> #### 📏 J2 — self-sizing'in ARAMA MALİYETİ, sayıyla (2026-07-26)
>
> Sabit bütçe altında adaptive'in bütçesi **tek kalem değildir**. Büyüme döngüsündeki
> geçişler (blok başına `NOWA_GROW_PASSES = 3`) nihai mimari **HENÜZ BELLİ DEĞİLKEN**
> harcanır; ancak büyüme durduktan sonraki geçişler nihai mimariyi eğitir.
> `run_adaptive` artık ikisini ayrı sayıp raporluyor (`benchmarks/fb_discovered.log`,
> satır `[adaptive] BÜTÇE AYRIMI`):
>
> | | örnek (learn=True) | pay |
> |---|---|---|
> | **arama** (büyüme döngüsü, mimari belirsizken) | 30.841 | **%69.6** |
> | **eğitim** (nihai mimari üzerinde) | 13.460 | %30.4 |
> | toplam | 44.301 | %100 |
>
> Tohum başına arama payı: 72.9 / 63.8 / 67.9 / 66.5 / 78.5 / 68.0 → **%63.8–78.5**,
> ortalama **%69.6**. `fixed_*` baseline'ları için bu kalem tanımı gereği **%0**:
> mimarileri baştan verilir, bütçenin tamamı eğitime gider.
>
> **Neden önemli.** Eşit-bütçe kıyası adaptive'e nihai mimarisini eğitmek için
> baseline'ın yaklaşık **üçte birini** bırakıyor. Yani I1'in ölçtüğü şey saf
> "kapasite tahsisi kalitesi" değil, **"tahsis kalitesi − arama maliyeti"**
> bileşkesidir. J1 (aşağıda) bu iki terimi ayırır.
>
> ⚠ Bu bir *ölçüm*, bir savunma değil: %69.6 arama payı yüksektir ve mevcut arama
> prosedürünün **verimsiz** olduğunu söyler (açık iş kalemi). Amortisman argümanı
> — "arama dağıtımda bir kez ödenir, çıkarım sonsuza kadar koşar" — ancak arama
> maliyeti **tek seferlik** olduğunda geçerlidir; sürekli-öğrenme akışında her yeni
> görevde yeniden ödenir, dolayısıyla bu payı düşürmek gerçek bir iş kalemidir.
>
> #### 🟢 J1 — ARAMA MALİYETİ mi, KÖTÜ TAHSİS mi? (`fixed_discovered`, 2026-07-26)
>
> **İKİ AYRI SORU — dosyada ayrı raporlanır.** I1 eşit-bütçe kıyası (yukarısı) bu
> ikisini birbirine karıştırıyordu ve yalnız birincisini ölçüp ikincisi hakkında
> konuşuyordu:
>
> > **(a) DAĞITIM sorusu** — *eşit toplam hesapta self-sizing değer mi?*
> > Ölçüldü: **hayır**, adaptive − fixed_prune = **−0.064** (CI [−0.135, −0.006]).
> >
> > **(b) MEKANİZMA sorusu** — *self-sizing'in BULDUĞU tahsis iyi mi?*
> > Ölçüldü (J1): **üniformdan kötü DEĞİL**, fixed_discovered − fixed_prune =
> > **+0.037** (CI [−0.003, +0.073], 0'ı kıl payı içeriyor).
>
> Bunlar **farklı sorulardır**; (a)'nın cevabı (b) hakkında hiçbir şey söylemez.
> Ayıran kontrol `fixed_discovered`: adaptive'in **aynı tohumda** bulduğu görev-başı
> blok dağılımı **baştan verilir** → arama maliyeti YOK, bütçenin %100'ü eğitime
> gider; apoptoz ve bütçe `fixed_prune` ile birebir. Böylece `fixed_prune`'dan tek
> farkı aynı toplam kapasitenin **üniform değil, bulunan dağılımla** açılmasıdır.
>
> **6 tohum, N = 44.000, plato, ssm2/thr = 0.5, gerçek DVS128** (`fb_discovered.log`;
> beş yöntem de 44.299 örnek, **bütçe yayılımı 1.000×**):
>
> | Yöntem | Mimari | Arama | ACC (6 tohum) | etkin |
> |---|---|---|---|---|
> | fixed_prune | üniform | yok | 0.382 ± 0.032 | 317 |
> | **fixed_discovered** | **bulunan, baştan verilir** | **yok** | **0.419 ± 0.033** | 318 |
> | NOW-A_adaptive | bulunan, çalışma-zamanında | **var (%69.6)** | 0.318 ± 0.075 | 237 |
>
> - **TAHSİS KALİTESİ** (fixed_discovered − fixed_prune) = **+0.037**,
>   CI **[−0.003, +0.073]** ⚪ 0'ı içeriyor (5/6 tohum pozitif, p = 0.219)
> - **ARAMA MALİYETİ** (adaptive − fixed_discovered) = **−0.100**,
>   CI **[−0.141, −0.062]** 🔴 **0 dışı, 6/6 tohum** (p = 0.031 = n = 6 tabanı)
>
> **SONUÇ — eski cümle YANLIŞTI, düzeltildi.**
>
> ~~"Gerçek olay verisinde talep-güdümlü non-üniform tahsis, üniform
> aşırı-provizyon-artı-budamadan **daha kötüdür**."~~ Bu ifade J1'de **çürütüldü**:
> bulunan tahsis baştan verildiğinde üniformun **altında değil, üstünde** çıkıyor
> (nokta tahmini +0.037; CI 0'ı kıl payı içerdiği için "denk" demek doğru, "kötü"
> demek yanlış). Adaptive'in ölçülen dezavantajı **kendi mimarisine karşı da**
> görülüyor (−0.100, 6/6 tohum) — yani kaybı doğuran şey tahsisin kalitesi değil,
> **onu bulmanın maliyeti**.
>
> #### 🔻 J1b — ama "talep-güdümlü" iddiası da desteklenmiyor (karıştırma kontrolü)
>
> +0.037 lehimize çıktığı için (`engineering methodology contract` md. 4) hakemden önce kendi kontrolümüzü
> koştuk: bu avantaj gerçekten **talep-EŞLEŞMESİNDEN** mi geliyor, yoksa yalnız
> dağılımın **ŞEKLİNDEN** mi? `fixed_shuffled` — aynı blok **çok-kümesi**, **yanlış**
> görev ataması (toplam kapasite, apoptoz, bütçe birebir aynı; permütasyon tohuma
> bağlı, deterministik ve kimliğe eşit olamaz):
>
> | Yöntem | ACC (6 tohum) |
> |---|---|
> | fixed_discovered (bulunan atama) | 0.419 ± 0.033 |
> | **fixed_shuffled** (aynı boyutlar, **yanlış** atama) | **0.427 ± 0.033** |
>
> Δ (karıştırılmış − bulunan) = **+0.008**, CI **[−0.035, +0.060]** ⚪ 0 içeriyor
> (p = 1.000). **Hangi görevin hangi bloğu aldığı ölçülebilir bir fark yaratmıyor**
> — hatta yanlış atama nokta tahmininde bir tık önde. Log: `fb_alloc_control.log`.
>
> **Bu yüzden nihai — ve en dar — ifade:**
>
> 1. ✅ *Bulunan tahsis üniformdan **kötü değil**.* (J1: +0.037, CI 0'ı içeriyor.)
>    Eski "daha kötü" cümlesi geri çekildi.
> 2. ❌ *Talep-güdümlü **eşleşmenin** ölçülebilir bir katkısı **yok**.* (J1b: atamayı
>    karıştırmak bedava.) "Self-sizing gerçek bir tahsis kazancı sağlıyor" **denemez**.
> 3. 🔴 *Adaptive'in eşit bütçedeki dezavantajı **arama maliyetidir*** (−0.100 kendi
>    mimarisine karşı, 6/6 tohum; bütçesinin %69.6'i aramada). Bu, kapatılabilir bir
>    **mühendislik** kalemidir — mekanizmanın kendisinin kusuru değil.
>
> ⚠ **Sınırlar (dürüstlük).** (1) J1'in CI'ı 0'ı **kıl payı** içeriyor (alt sınır
> −0.003) ve p = 0.219; "denk" okuması n = 6'nın gücüyle sınırlı. (2) `fixed_discovered`
> mimariyi **aynı tohumun** koşumundan alır; bu NAS-benzeri protokolün standardıdır
> (karar `train_acc`'den okunur, test seti kullanılmaz) ama tahsis bedava bilgi
> değildir — bedeli tam da J2'de ölçülen aramadır. (3) `adaptive − fixed_discovered`
> farkı saf arama maliyeti değildir: `SpikingSSM2.grow()` blok-*i*>0 init ölçeğini
> `1/√capacity` alır ve adaptive 6×128 = 768 slot ön-tahsis ederken fixed_discovered
> ~512 açar. Bu asimetri **önceden vardı** (I1 tablosunu da aynı şekilde etkiler,
> J1'in getirdiği bir şey değil); J1'in KARAR istatistiğini (discovered ~512 vs
> prune ~510, %0.4 fark) etkilemez. **→ ÖLÇÜLDÜ: K1a (aşağıda), havuz eşleşince
> −0.100 → −0.082; atıf ayakta, ama I1'in −0.064'ü 0-dışı olmaktan çıkıyor.** (4) J1b'de post-hoc bir örüntü göze çarpıyor:
> seed 4'te küçük bloğu (48) **son** göreve taşımak 0.360 → 0.477 yapıyor — kazanç
> "hangi görev ne kadar istiyor"dan değil, "**son göreve az yeni nöron aç**"tan
> geliyor olabilir (geç eklenen nöron az eğitim alır). n = 6'da post-hoc bir
> **hipotezdir, bulgu değil**; ayrı sınanmalı. **→ SINANDI (K3, aşağıda): ELENDİ.**
> Toplam kapasite sabit tutulup son göreve yarım blok verilince Δ = +0.047,
> CI [−0.039, +0.143] (null); tohum 4 çıkarılınca Δ = +0.005. Örüntü tekrarlanmıyor.
>
> Üret: `python run_moat_multiseed.py 0 1 2 3 4 5 --model ssm2 --thr 0.5 --gpu 1
> --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --json fb_discovered.jsonl
> --out fb_discovered.log` · kontrol: `python run_alloc_control.py --jsonl
> fb_discovered.jsonl --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata
> --fixed-budget 44000 --out fb_alloc_control.log`

> #### 📐 J4a — bu bölümdeki kanıtın GÜCÜ (kalibrasyon, 2026-07-26)
>
> Yukarıdaki Δ'ların hepsi eşit ağırlıkta değildir. Okuyucunun ve hakemin doğru
> ağırlığı verebilmesi için üç kalibrasyon notu:
>
> **1. I1'in kanıt gücü ORTA, güçlü değil.** I1'de `plateau` için Δ = −0.064, CI
> 0'ı dışlıyor **ama** Wilcoxon p = **0.094** ve **5/6 tohum** aynı yönde — n = 6
> tabanı olan 0.031'e (= 6/6) **ulaşmıyor**. "CI 0'ı dışlıyor" ile "6/6 tohum" aynı
> şey değildir; ilki tek bir tohumun ters dönmesine duyarlıdır. I2'nin N = 60k
> sonucu (Δ = −0.038, **6/6**, p = 0.031) bu anlamda I1'den **daha güçlü** kanıttır,
> mutlak Δ'sı küçük olmasına rağmen. J1'in −0.100'ü de **6/6**'dır (en güçlü satır);
> J1'in +0.037'si ise **5/6** ve CI 0'ı **kıl payı** içeriyor (alt sınır −0.003) →
> "üniformdan iyi" **denemez**, yalnız "üniformdan kötü değil" denebilir.
>
> **2. Chunk'lar arası oynama büyük — 3-tohum alt-kümelere manşet kurulmaz.** `acc`
> modunda 3-tohumluk iki chunk Δ = **−0.043** (tohum 0–2) ve Δ = **−0.211**
> (tohum 3–5) verdi; 6 tohum birleşince **−0.127**. Yani aynı deneyin yarısı,
> diğer yarısının **5×** büyüklüğünde bir etki gösterebiliyor. `fb_acc.log`'daki
> chunk özetleri bu yüzden **ara çıktıdır**, sonuç değil — yalnız birleştirilmiş
> 6-tohum tablosu (`--aggregate`) raporlanabilir. Aynı oynama tohum düzeyinde de
> var: J1'de `fixed_discovered − fixed_prune` tohum başına
> +0.083 / +0.026 / +0.030 / +0.034 / **−0.053** / +0.098.
>
> **3. n = 6 iki hipotezi ayıramaz.** Bu bölümdeki birkaç yerde (ör. `fixed_prune`
> bütçeye duyarlı mı, J1b'deki "son göreve az nöron" örüntüsü) veri iki açıklamayla
> da tutarlıdır. Bunlar **hipotez** olarak yazılmıştır, bulgu olarak değil; ayırmak
> için daha çok tohum ya da doğrudan bir kontrol gerekir.

> #### 🔬 K1a — İKİNCİ protokol asimetrisi: INIT ÖLÇEĞİ (havuz eşleşmesi, 2026-07-27)
>
> **Bulgu (kod okuması).** `spiking_ssm2` blok-*i*>0'ın fan-in'ini **ön-tahsis havuzu**
> olarak alır (`m_in = capacity`, satır 92) ve yeni kanalı `s_in = gin/√m_in` ile init
> eder (satır 132). `run_adaptive` her zaman `len(TASKS)·GROW_CAP + GROW_CAP` = **768**
> slot ayırır; `run_fixed` ise `sum(blocks)` ≈ **512**. Yani **aynı mimari %22,5 farklı
> ağırlıkla başlıyordu** (√(768/512) = 1.2247). Bu, eğitim-bütçesi confound'uyla **aynı
> sınıftan** bir protokol asimetrisidir, sadece daha küçüktür. J1'in sınırlar bölümünde
> (3) not edilmişti; K1'de **ölçüldü**. ⚠ Kapsam J1'den geniş: `run_fixed` her zaman
> böyle kurulur → asimetri **tüm DVS moat ailesinde** var (I1'in −0.064 ve −0.127'si dahil).
>
> **Ayıran kontrol `--pool-match`:** `fixed_*` baseline'lar adaptive'in havuzuyla kurulur.
> Mimari (blok dağılımı), apoptoz ve bütçe **aynen korunur**; yalnız init ölçeği eşitlenir.
> 6 tohum, N = 44.000, plato, ssm2/thr = 0.5, gerçek DVS128 (`benchmarks/k1_poolmatched.log`,
> `k1_poolmatched.jsonl`). **İki muhasebe kalemi de çıktıda: bütçe yayılımı 1.000×, havuz
> yayılımı 1.000×** (havuz sütunu artık bütçe sütunu gibi her tabloda basılıyor).
>
> | Yöntem | havuz EŞLEŞMEMİŞ (J1) | havuz EŞLEŞMİŞ (K1a) |
> |---|---|---|
> | NOW-A_adaptive | 0.318 | **0.318** *(tohum başına birebir aynı — `run_adaptive` değişmedi)* |
> | fixed_prune | 0.382 | 0.360 |
> | fixed_discovered | 0.419 | 0.400 |
> | fixed_large | 0.394 | 0.382 |
>
> **Karar satırları:**
>
> | Karşılaştırma | J1 (eşleşmemiş) | **K1a (havuz eşleşmiş)** | Okuma |
> |---|---|---|---|
> | **ARAMA MALİYETİ** adaptive − fixed_discovered | −0.100, CI [−0.141, −0.062], **6/6** | **−0.082, CI [−0.128, −0.024], 5/6** (p = 0.063) | ✅ **Atıf AYAKTA** (\|Δ\| > 0.07, CI hâlâ 0 dışı) — ama kanıt gücü düştü |
> | **TAHSİS KALİTESİ** fixed_discovered − fixed_prune | +0.037, CI [−0.003, +0.073], 5/6 | +0.041, CI [−0.026, +0.110], 4/6 | ⏸ ~~Senaryo 1 (null) korunuyor~~ → **M2: senaryo ataması PROTOKOLE BAĞLI** (tek-noktalı → Senaryo 1, blok-ortalamalı → Senaryo 2; ikisi de p > 0.05 ve LOO'da çeviriyor) → **kesinleştirilemez** |
> | **I1 MANŞETİ** adaptive − fixed_prune | −0.064, CI [−0.135, −0.006] **0 DIŞI** | **−0.042, CI [−0.099, +0.004] 0 İÇERİYOR** | 🔴 **GERİ ÇEKİLDİ** — L1'de askıya alındı, **L3 (n = 12) ile kesinleşti**: −0.045 CI [−0.097, +0.005] |
>
> **Sonuç 1 — arama-maliyeti atfı doğrulandı.** Adaptive, **kendi bulduğu mimariye karşı
> da** geride kalıyor (−0.082); nokta tahmini %18 küçüldü ama eşleşmiş CI hâlâ 0'ı dışlıyor.
> Yani J1'in "kayıp TAHSİS değil, ARAMA MALİYETİ" sonucu init asimetrisinin eseri **değil**.
> ⚠ Dürüst kalibrasyon (J4a md. 1): tutarlılık **6/6 → 5/6**'ya düştü (tohum 5'te işaret
> ters, +0.049), yani bu satır artık "0'ı dışlayan CI" gücünde, "6/6 tohum" gücünde değil.
>
> **Sonuç 2 — I1'in manşeti ⏸ ASKIDA (L1 düzeltmesi, 2026-07-27).** İlk yazım bu satırı
> *"daraltıldı"* diye **kesinleştirmişti**; bu erkendi. Doğru statü **askıda,
> aykırı-tohuma duyarlı**:
>
> > **I1 manşeti (adaptive − fixed_prune): ASKIDA.** Havuz eşleşmeli 6 tohumda
> > Δ = −0.042, CI [−0.099, +0.004] (0 içeriyor). **Ancak bu sonuç tek bir aykırı
> > tohuma duyarlı:** tohum 4'te `fixed_prune` 0.155'e çöküyor (diğer 5 tohumun
> > ortalaması 0.401, şans ≈ 0.09) ve o tohum çıkarılınca Δ = **−0.058**,
> > CI [−0.118, −0.018] ile **yeniden 0-dışı** oluyor. Yani daralma adaptive'in
> > yaklaşmasından değil, **baseline'ın bir koşumda başarısız olmasından** geliyor.
> > **Tohum 4 teşhis edilene (L2) veya n ≥ 12'ye çıkılana (L3) kadar "tespit
> > edilemiyor" denmemelidir.**
>
> **→ L2 (aşağıda) teşhisi yaptı: bug DEĞİL, gerçek kararsızlık** (NaN yok, apoptoz
> sağlam, ±2 nöron pertürbasyonu 0.155'i 0.439'a geri getiriyor). Dolayısıyla K1a
> yeniden koşulmadı ve daraltma **geri alınmadı**.
>
> **→ ✅ ASKI KALKTI (L3, n = 12).** Tohum 4 artık belirleyici değil: 12 tohumda onu
> çıkarmak I1'i −0.053 CI [−0.106, **+0.001**] yapıyor (hâlâ 0 içinde), ve altı **yeni**
> tohum aynı null'u bağımsız üretti (−0.049). n = 12 sonucu: Δ = **−0.045**
> CI [−0.097, +0.005] → **daraltma KESİNLEŞTİ**, ama "parite" de denemez (9/12 tohum
> negatif). Ayrıntı: L3 bölümü.
>
> Leave-one-out tablosu (aynı `k1_poolmatched.log` verisi, `stats.paired_bootstrap_diff`):
>
> | Karar satırı | 6 tohum | **tohum 4 hariç (n = 5)** | aykırı-tohuma dayanıklı? |
> |---|---|---|---|
> | ARAMA MALİYETİ (adaptive − discovered) | −0.082, CI [−0.128, −0.024] **0-dışı** | −0.068, CI [−0.117, −0.005] **0-dışı** | ✅ **evet** |
> | TAHSİS KALİTESİ (discovered − prune) | +0.041, CI [−0.026, +0.110] null | +0.011, CI [−0.043, +0.058] null | ✅ **evet** (ama bkz. ⚠ tohum 5) |
> | **I1 MANŞETİ (adaptive − prune)** | −0.042, CI [−0.099, **+0.004**] 0 içinde | **−0.058, CI [−0.118, −0.018] 0-DIŞI** | 🔴 **HAYIR → ASKIDA** |
>
> Yani havuz eşleşmesinin **arama-maliyeti** ve **tahsis kalitesi** sonuçları
> aykırı-tohuma dayanıklıdır (~~J1 Senaryo 1 ve K1a'nın arama-maliyeti atfı **ayakta**~~
> → ⚠ **M2 düzeltmesi:** LOO dayanıklılığı bu iki satır için ayakta, ama **tahsis
> kalitesinin senaryo ataması protokole bağlıdır** ve kesinleştirilemez; ayakta kalan
> tek protokol-bağımsız sonuç **arama maliyeti** satırıdır);
> yalnız I1 manşeti tek tohuma bağlıdır ve o yüzden askıya alındı.
>
> ⚠ **Simetrik dürüstlük — tahsis kalitesi de tam LOO'da kırılgan.** Altı tohumun
> **her biri** tek tek çıkarıldığında `fixed_discovered − fixed_prune`: −tohum0 +0.055,
> −tohum1 +0.033, −tohum2 +0.040, −tohum3 +0.039, −tohum4 +0.011, **−tohum5 +0.064
> CI [+0.005, +0.132] → 0-DIŞI**. Yani tohum 5 çıkarılınca bu satır "null"dan
> "üniformdan iyi"ye çeviriyor. Bu bizim **lehimize** bir çevirme olduğu için
> (`engineering methodology contract` md. 4) manşete taşınmıyor: raporlanan sonuç 6-tohum null'dur, ve bu
> satır da tıpkı I1 gibi n ≥ 12 ister. Arama maliyeti tek LOO'da bile çevirmiyor
> (6 çıkarmanın 6'sında 0-dışı, aralık −0.068…−0.108) → **en dayanıklı satır odur**.
>
> Ayakta kalan (I1 için): nokta tahmini hâlâ negatif ve 5/6 tohum aynı yönde, ama
> **ne "0'ı dışlıyor" ne de "tespit edilemiyor" denebilir** — statü askıda.
> I2'nin N = 60k sonucu (−0.038, 6/6) havuz eşleşmesiyle **tekrarlanmadı** —
> açık iş kalemi.
>
> ⚠ **Sınır (aşırı okumayı engeller).** Havuz eşleşmesi yalnız ölçeği değiştirmiyor:
> `rng.normal(0, s_in, m_in)` çağrısının **çekiliş uzunluğu da** `m_in`'dir, dolayısıyla
> `fixed_*` ağırlıkları **yeniden çekiliyor** (RNG akışı kayıyor). K1a'daki kayma bu
> yüzden "asimetrinin kalkması" + "yeni gürültü" toplamıdır ve **n = 6 bu ikisini
> ayıramaz** (J4a md. 3'ün aynısı). En açık işaret: tohum 4'te `fixed_prune` **0.413 →
> 0.155** çöküyor ve `adaptive − fixed_prune` satırındaki değişimin büyük kısmını tek
> başına taşıyor. Temiz ayrıştırma K1b'nin `ref` modudur (ölçek havuzdan bağımsız, çekiliş
> uzunluğu sabit); o mod **tüm** geçmiş sayıları kaydırdığı için ayrı bir tam koşum ister —
> **açık iş kalemi**.
>
> **Ne değişmedi:** adaptive'in tohum başına sayıları J1 koşumuyla **birebir aynı**
> ([0.242, 0.379, 0.326, 0.379, 0.193, 0.390]) ve bulunan mimariler aynı — `run_adaptive`
> kodu değişmediği için beklenen budur ve kontrolün doğru kurulduğunun kanıtıdır.
>
> Üret: `python run_moat_multiseed.py 0 1 2 3 4 5 --model ssm2 --thr 0.5 --gpu 1
> --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --pool-match
> --json k1_poolmatched.jsonl --out k1_poolmatched.log`
>
> #### 🔧 K1b — kalıcı düzeltme: `NOWA_INIT_SCALE=pool|ref` (2026-07-27)
>
> K1a bir **kontroldür**, düzeltme değil: `--pool-match` asimetriyi ölçmek için
> baseline'ı rakibin havuzuna taşır. Asıl tasarım hatası şudur: **ön-tahsis havuzu bir
> muhasebe parametresidir** (kaç slot ayrıldığı), modelin bir özelliği değil — init
> ölçeğine girmemeli. `SpikingSSM2` artık bunu bir bayrakla ayırıyor:
>
> | mod | i>0 init ölçeği | durum |
> |---|---|---|
> | **`pool`** | `gin/√capacity` (havuza bağlı) | **VARSAYILAN, geriye uyumlu** — bu dosyadaki **tüm** sayılar bu modda üretildi |
> | `ref` | `gin/√NOWA_INIT_REF` (havuzdan bağımsız; varsayılan `NOWA_GROW_CAP` = 128) | yeni koşumlar için |
>
> Blok 0 her iki modda da `n_in` kullanır — orası **gerçek** fan-in'dir, muhasebe değil.
> Seçim: `--init-scale ref` (CLI, her shell'de aynı) ya da `NOWA_INIT_SCALE=ref`;
> yapıcı argümanı `SpikingSSM2(..., init_scale="ref")`.
>
> ⚠ **Mod değiştirmek TÜM geçmiş sayıları kaydırır** — o yüzden varsayılan `pool` bırakıldı
> ve `ref` yalnız yeni koşumlarda kullanılmalı. **Bu dosyadaki hiçbir sayı `ref` modunda
> üretilmemiştir**; `ref` ile tam bir 6-tohum turu **açık iş kalemidir** (ve K1a'nın "ölçek
> mi, yeni gürültü mü" belirsizliğini de temizler: `ref` modunda çekiliş uzunluğu havuzla
> değişse de ölçek sabit kalır, dolayısıyla aynı havuzla koşulabilir).
>
> Kapı: `tests/test_init_scale.py` (6 test) — `ref` modunda aynı mimari + farklı havuz →
> init ölçeği **birebir aynı**; `pool` modunda **√(768/512) = 1.2247** oranı korunuyor
> (K1'in bulgusunun kendisi çivilendi); varsayılanın `pool` olduğu ayrıca test ediliyor,
> yani varsayılan bir gün değişirse test kırılır ve karar bilinçli verilir.

> #### 🔬 L2 — tohum-4 çöküşünün TEŞHİSİ: **bug DEĞİL, gerçek kararsızlık** (2026-07-27)
>
> **Soru (L1'in askısını çözen).** K1a'da `fixed_prune` tohum 4'te 0.155'e çöküyor
> (diğer beş tohum ort. 0.401) ve I1 manşetinin daralmasını tek başına taşıyor. Bu bir
> **bug** mu (o zaman düzeltilir, K1a yeniden koşulur, askı kalkar) yoksa **gerçek
> kararsızlık** mı (o zaman kendi başına bir bulgudur)?
>
> **Araç.** `--verbose-train` (yeni): görev başına **her yöntem için** train ACC,
> test ACC (bu görev **ve** görülen tüm sınıflar), budanan nöron sayısı, apoptoz
> aktivite dağılımı ve ağırlıklarda NaN/inf sayısı. ⚠ Teşhis modu ölçtüğü şeyi
> değiştirmemeli: tüm ek okumalar `learn=False` (bütçe-nötr) ve `SpikingSSM2.rng`
> yalnız `grow()`'da çekiliş yaptığı için RNG akışı da kaymaz. **Ampirik doğrulama:**
> verbose koşum tohum 4'ü **birebir** yeniden üretti (fixed_prune 0.155,
> fixed_discovered 0.345, adaptive 0.193; tohum 3: 0.432 / 0.481 / 0.379).
> Kapı: `tests/test_verbose_train.py` (7 test). Log: `benchmarks/l2_seed4_diag.log`.
>
> **Bulgu 1 — sayısal olarak sağlam.** `nan/inf = 0`, beş kolun ve beş görevin
> **tamamında**. Taşma yok.
>
> **Bulgu 2 — apoptoz dejenere DEĞİL.** Eşik max-referanslıdır (`0.15 × max`) ve
> çalışıyor: tohum 4'te medyan **9.92** (0 değil), budama oranı **%37,7** (211/560);
> sağlam tohum 3'te **%36,8** (171/465) — yani neredeyse aynı. "@349 etkin vs ~305"
> farkı **budamadan değil kapasiteden** geliyor: `grown_block = round(a_tot/5)` ve
> adaptive tohum 4'te en çok büyüyen koşum (560 slot → blok 112; tohum 3'te 464 → 93).
>
> **Bulgu 3 — çöküş geç bir görevde BAŞLAMIYOR, en başından geride.** `test(görülen)`
> yörüngeleri, tohum 4:
>
> | Kol | task0 | task1 | task2 | task3 | task4 |
> |---|---|---|---|---|---|
> | fixed_large | 1.000 | 0.865 | 0.625 | 0.422 | 0.364 |
> | fixed_discovered | 0.938 | 0.604 | 0.542 | 0.401 | **0.345** |
> | adaptive | 0.958 | 0.698 | 0.535 | 0.479 | 0.193 |
> | **fixed_prune** | **0.688** | 0.688 | 0.486 | 0.411 | **0.155** |
>
> `fixed_prune` **görev 0'da** (en kolay görev, 2 sınıf) train = 0.718 / test = 0.688
> alıyor; aynı tohumda diğer üç kol **≥ 0.938** test alıyor ve train'de ≥ 0.954'e
> çıkıyor. Yani koşum daha ilk görevde kötü bir optimizasyon havzasına düşüyor.
>
> **Bulgu 4 — son darbe: SON-GÖREV BASKINLIĞI (tek-head class-IL unutması).** task4'te
> `fixed_prune`'un **o göreve ait** test doğruluğu 0.444 — kollar arasında **en
> yükseği** (discovered 0.208, adaptive 0.319, large 0.292) — ama `test(görülen)`
> 0.411 → **0.155**. Test kümesinde task4 sınıfları ~%27 pay tutuyor ve 0.444 × 0.27
> ≈ 0.12; yani genel doğruluğun neredeyse **tamamı** son görevden geliyor: koşum son
> görevi öğrenip önceki sınıfları sildi. `fixed_discovered` ise **aynı** tohumda son
> görevi kötü öğrendi (0.208) ve eskiyi korudu (0.345). İkisinin arasındaki fark
> kapasite/apoptoz/bütçe/havuz değil (hepsi birebir aynı, toplam 560 slot) —
> plastisite ↔ unutma dengesinde nereye düştükleri.
>
> **Bulgu 5 (AYIRAN KONTROL) — kırılgan çekiliş.** "Tohum 4'te üniform tahsis yapısal
> olarak kötü" mü, yoksa 0.155 tek bir kırılgan çekiliş mi? Aynı tohum, aynı bütçe
> (44.299), aynı havuz (768), aynı apoptoz; **tek değişen üniform blok boyutu**
> (`benchmarks/run_l2_seed4_probe.py`, `l2_seed4_probe.log`):
>
> | blok | toplam | etkin | ACC |
> |---|---|---|---|
> | 110 | 550 | 331 | **0.439** |
> | 111 | 555 | 355 | 0.341 |
> | **112** (K1a'nın değeri) | 560 | 349 | **0.155** |
> | 113 | 565 | 341 | 0.227 |
> | 114 | 570 | 335 | **0.439** |
>
> **±2 nöron (≤ %2 kapasite) 0.155'i 0.439'a geri getiriyor.** 112 taramanın dibi ama
> çöküş tek bir noktaya da ait değil (111–113 baskılı) → doğruluğu belirleyen şey
> konfigürasyonun kendisi değil, o çekilişin düştüğü optimizasyon noktası.
>
> ### SONUÇ: **BUG DEĞİL — GERÇEK KARARSIZLIK.** (L1'in askısı KALKMIYOR.)
>
> Düzeltilecek bir muhasebe/kod hatası yok (bütçe 1.000×, havuz 1.000×, NaN yok,
> apoptoz sağlam, kontrol kolu aynı kuralla sağlam kalıyor). Dolayısıyla K1a yeniden
> koşulmaz ve **I1 daraltması geri alınmaz** — ama askı da kalkmaz, çünkü sonuç hâlâ
> tek tohuma bağlı. Karar n ≥ 12'ye (L3) kalıyor.
>
> 🔴 **Ve bu kendi başına, bu bölümün en önemli kalibrasyon bulgusu:**
> **tohum-İÇİ yayılım (0.284) bu arenada ölçtüğümüz etkilerden (±0.05) yaklaşık 6×
> büyük.** Yani `fixed_prune` gibi bir kolun tek-tohum sayısı ~0.1–0.28 mertebesinde
> "konfigürasyon gürültüsü" taşıyor. J4a md. 2'nin chunk-arası oynaması ve md. 3'ün
> "n = 6 iki hipotezi ayıramaz" uyarısı bu ölçümle **nicelenmiş** oldu. Pratik sonuç:
> - üniform + apoptoz rejimi bu arenada **kırılgan** (dürüst bir negatif — ve
>   `fixed_prune` bizim *baseline*'ımız olduğu için bu **lehimize** bir bulgu değil,
>   sadece gürültü tahminidir: aynı kırılganlık adaptive'de de var, tohum 4'te 0.193);
> - ±0.05'lik farklara **n = 6 ile manşet kurulamaz** → L3'ün gerekçesi ölçümle sabit;
> - `benchmarks/run_l2_seed4_probe.py` bu duyarlılığı tekrar ölçmek için korunuyor.
>
> Üret: `python run_moat_multiseed.py 4 3 --model ssm2 --thr 0.5 --gpu 1
> --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --pool-match
> --verbose-train --out l2_seed4_diag.log` · pertürbasyon: `python
> run_l2_seed4_probe.py --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata
> --grow-mode plateau --fixed-budget 44000 --out l2_seed4_probe.log`

> #### ⭐ L3 — **n = 12 TOHUM: bu bölümün BİRİNCİL kanıtı** (2026-07-27)
>
> **Neden gerekti.** Kararlar ±0.05 mertebesinde, tek tohum işaret çeviriyordu (L1) ve
> L2 tohum-içi gürültüyü **0.284** ölçtü. n = 6 yetersizdi. Tohum 6–11 **havuz eşleşmeli**
> olarak koşuldu (`k1_pool_seeds6_11.log`) ve 0–5 ile aynı JSONL'de birleştirildi
> (`k1_pool_12seed.jsonl` → `k1_pool_12seed.log`). Muhasebe: **bütçe yayılımı 1.002×**,
> **havuz yayılımı 1.000×** (hepsi 768), arama payı %69.8, TAVAN 1.25/5.
>
> | Yöntem | ACC (12 tohum) | etkin |
> |---|---|---|
> | fixed_large | 0.371 ± 0.037 | 320 |
> | **fixed_prune** | 0.373 ± 0.074 | 302 |
> | **fixed_discovered** | **0.403 ± 0.053** | 300 |
> | NOW-A_adaptive | 0.328 ± 0.080 | **243** |
>
> **ÜÇ KARAR SATIRI, n = 12** (birincil kanıt eşleşmiş bootstrap CI; p ikincil —
> n = 12'de Wilcoxon tabanı **0.00049**, yani p artık bilgi taşıyor):
>
> | Karar satırı | Δ | %95 CI | Wilcoxon p | aynı yön | LOO çevirme | Sonuç |
> |---|---|---|---|---|---|---|
> | **ARAMA MALİYETİ** adaptive − discovered | **−0.075** | **[−0.115, −0.035]** 🔴 0-dışı | **0.0068** | 10/12 | **yok** | ✅ **KESİNLEŞTİ** |
> | **TAHSİS KALİTESİ** discovered − prune | **+0.030** | [−0.016, +0.076] ⚪ null | 0.350 | 8/12 | **yok** | ~~✅ Senaryo 1 KESİNLEŞTİ~~ → ⚠ **M2: senaryo protokole bağlı** |
> | **I1 MANŞETİ** adaptive − prune | **−0.045** | [−0.097, **+0.005**] ⚪ null | 0.146 | 9/12 | tohum 10, 11 | ⚖ **askı KALKTI** (aşağı) |
>
> **BAĞIMSIZ TEKRAR — tohum 6–11 tek başına** (hiç görülmemiş altı tohum; K1a'nın
> sonucunun tekrarlanabilirlik testi):
>
> | Karar satırı | tohum 0–5 (K1a) | **tohum 6–11 (yeni)** | tekrarlandı mı |
> |---|---|---|---|
> | arama maliyeti | −0.082 [−0.128, −0.024] 0-dışı | **−0.068 [−0.136, −0.011] 0-dışı** | ✅ **evet** |
> | tahsis kalitesi | +0.040 null | **+0.019 null** | ✅ **evet** |
> | I1 manşeti | −0.042 [−0.099, +0.004] null | **−0.049 [−0.137, +0.042] null** | ✅ **evet** |
> | ⚠ adaptive − fixed_large | −0.064 [−0.117, −0.010] **0-dışı** | **−0.022 [−0.107, +0.064] null** | 🔴 **HAYIR** |
>
> #### ⚖ L1'in askısı: **KALKTI — I1 daraltması KESİNLEŞTİ** (ama "parite" de denemez)
>
> L1'in spesifik endişesi *"daralma adaptive'in yaklaşmasından değil, tohum 4'te
> baseline'ın çökmesinden geliyor"* idi. n = 12'de bu endişe **çözüldü**:
> - Tohum 4 artık **belirleyici değil**: n = 12'de onu çıkarmak I1'i −0.053
>   CI [−0.106, **+0.001**] yapıyor — **hâlâ 0'ı içeriyor** (n = 6'da 0-dışına çıkıyordu).
> - Altı **yeni** tohum aynı null'u bağımsız olarak üretti (−0.049) ve nokta tahmini
>   n = 6 → n = 12'de neredeyse hiç oynamadı (−0.042 → −0.045).
>
> Dolayısıyla:
> - ❌ *"Sabit bütçede adaptive fixed_prune'un **tespit edilebilir şekilde** altında"*
>   (I1'in −0.064'ü) — **12 tohumda da geçerli değil. Geri çekme KESİNLEŞTİ.**
> - ❌ *"adaptive fixed_prune'a **denk** / parite var"* — bu da **denemez**: nokta
>   tahmini −0.045, **9/12 tohum** aynı yönde ve iki tohumun (10, 11) çıkarılması CI'yı
>   0-dışına taşıyor. CI yarı-genişliği ~0.05 olan bir null "eşitlik kanıtı" değildir.
> - ✅ **Doğru ifade:** *n = 12'de eşit bütçede adaptive ile üniform+apoptoz arasındaki
>   doğruluk farkı **tespit edilemiyor** (Δ = −0.045, CI 0'ı içeriyor); fark varsa
>   yönü negatif ama büyüklüğü bu güçle ölçülemiyor. Adaptive bunu **~%20 daha az etkin
>   nöronla** (243 vs 302) ve kapasiteyi **önceden bilmeden** yapıyor.*
>
> ⚠ **Kalan LOO duyarlılığı dürüstçe:** tohum 10 ve 11 (adaptive'in en iyi iki koşumu:
> 0.439 ve 0.447) çıkarılınca I1 0-dışına geçiyor. Yani null'u ayakta tutan şey bu iki
> iyi adaptive koşumudur — bizim **lehimize** olan bir duyarlılık. Bu yüzden yukarıdaki
> "tespit edilemiyor" ifadesi **kesin bir eşitlik iddiası olarak kullanılamaz**
> (`engineering methodology contract` md. 4). Bu kez aykırılık baseline'da değil **bizim kolumuzda**.
>
> ✅ **Ne KAZANDI n = 12:** arama-maliyeti satırı artık yalnız "CI 0'ı dışlıyor"
> gücünde değil — **p = 0.0068** (taban 0.00049'un çok üstünde ama 0.05'in çok altında),
> 10/12 tohum aynı yönde ve **LOO'da hiçbir tohum çevirmiyor**. J1'in ana atfı
> (*kayıp tahsis kalitesi değil, arama maliyeti*) bu bölümün **en sağlam** satırıdır.
> ~~Senaryo 1 (tahsis nötr) de artık LOO-dayanıklı: n = 6'da tohum 5 çeviriyordu,
> n = 12'de çeviren yok.~~
>
> ⚠ **M2 DÜZELTMESİ (2026-07-27):** bu son cümle **yumuşatıldı**. Senaryo 1'in
> LOO-dayanıklılığı **tek-noktalı protokol içinde** doğrudur, ama senaryonun **kendisi
> protokole bağlıdır**: blok-ortalamalı veride tahsis kalitesi +0.030 (null) → **+0.023
> CI [+0.004, +0.042] (0-dışı)** olup **Senaryo 2**'ye geçiyor. İkisi de
> kesinleştirilemez (blok-ortalamalıda p = 0.064 > 0.05 ve 1/12 tohum LOO'da çeviriyor).
> Doğru ifade: *tahsis kalitesi bu arenanın çözünürlüğünde **ölçülemiyor**; işareti
> pozitif ama Senaryo 1 ile 2 arasındaki seçim veriyle değil protokol seçimiyle
> belirleniyor.* Arama-maliyeti satırı bundan **etkilenmez** — her iki protokolde de
> 0-dışı, LOO'da çeviren yok, p 0.0068 → 0.0024. Detay: M2 bölümü.
>
> 🔴 **Ve n = 12 bir satırı DÜŞÜRDÜ:** havuz-eşleşmeli `adaptive − fixed_large` K1a'da
> −0.064 CI [−0.117, −0.010] (**0-dışı**) basılmıştı; n = 12'de **−0.043 CI [−0.095,
> +0.010] (null)** ve yeni altı tohumda tek başına −0.022 (null). L4'ün LOO uyarısı
> (4/6 tohum çeviriyor) bunu **önceden** işaret etmişti — uyarının işe yaradığının
> doğrudan kanıtı.
>
> Üret: `python run_moat_multiseed.py 6 7 8 9 10 11 --model ssm2 --thr 0.5 --gpu 1
> --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --pool-match
> --json k1_pool_12seed.jsonl --out k1_pool_seeds6_11.log` ·
> `python run_moat_multiseed.py --aggregate k1_pool_12seed.jsonl --out k1_pool_12seed.log`
> (tohum 0–5 kayıtları `k1_poolmatched.jsonl`'den aynı JSONL'e kopyalandı; yeniden
> koşulmadı — `load_jsonl` dedup'ı son yazanı geçerli sayar.)

> #### 🔧 L4 — aykırı-tohum duyarlılığı artık ARAÇTA (leave-one-out, 2026-07-27)
>
> L1 elle yakalandı: `k1_poolmatched.log`'a bakıp tohum-tohum değerleri yeniden
> hesaplayarak. L2 bunun bu arenada **kural** olduğunu gösterdi (tohum-içi yayılım
> 0.284 ≫ ±0.05). Elle fark etmeye güvenmek bir protokol açığıdır → araca gömüldü.
>
> `moat_aggregate.leave_one_out(a, b, seeds)` her karar satırı için (a) n tohumla Δ,
> (b) her tohum tek tek çıkarıldığında Δ **aralığı**, (c) `excludes_zero` sonucunu
> **çeviren** tohumları döndürür. `print_moat` / `print_ablation` ve
> `ablation_budget.py` uyarıyı otomatik basar:
>
> ```
>   Δ(adaptive−prune) = -0.042 CI[-0.099,0.004] NULL p=0.2188
>     LOO Δ aralığı: [-0.058, -0.015] (6 tohumun her biri tek tek çıkarıldı)
>     ⚠ AYKIRI-TOHUM DUYARLI: tohum 4 çıkarılınca Δ=-0.058 CI[-0.118,-0.018] → 0-DIŞI
>       (sonuç tek tohuma bağlı; n artırılmadan KESİNLEŞTİRME — adaptive − prune)
> ```
>
> Sözleşme `engineering methodology contract` İstatistik bölümüne madde olarak eklendi. Tasarım kararları:
> - **Çevirmenin yönü önemsiz.** Lehimize çeviren tohum da uyarı üretir (md. 4).
> - **n < 4'te atlanır.** n−1 ≤ 2'de bootstrap CI çöker ve sahte çevirme üretir;
>   sessizce yanlış uyarmak yerine "LOO atlandı" basılır.
> - **Senaryo kararı da işaretlenir.** J1'in üç senaryosu `d_alloc`'un
>   `excludes_zero`'suna dayanır; o çeviriyorsa senaryo da kesinleştirilmez.
> - Kapı `tests/test_moat_aggregate.py`, **iki yönlü**: gerçek K1a verisinde
>   tetiklendiği **ve** aykırısız veride tetiklenmediği ayrı ayrı test edilir (aksi
>   halde her zaman uyaran bir uyarı bilgi taşımaz), + tohum etiketlerinin indeks
>   değil gerçek tohum numarası olduğu (chunk'lı koşumda tohumlar 6–11 olabilir).
>
> **Araç kurulur kurulmaz K1a verisinde ne buldu** (elle bakılmamış üçüncü satır):
>
> | Karar satırı | 6 tohum | LOO Δ aralığı | çeviren tohum |
> |---|---|---|---|
> | ARAMA MALİYETİ adaptive − discovered | −0.082 **0-dışı** | [−0.108, −0.068] | **yok** ✅ dayanıklı |
> | I1 adaptive − prune | −0.042 null | [−0.058, −0.015] | **4** (→ 0-dışı) |
> | TAHSİS KALİTESİ discovered − prune | +0.041 null | [+0.011, +0.064] | **5** (→ 0-dışı, lehimize) |
> | ⚠ adaptive − **fixed_large** | −0.064 **0-dışı** | [−0.084, −0.042] | **0, 2, 4, 5 → 4/6** |
>
> ⚠ **Yeni ve dürüstlük gereği yazılan bulgu:** havuz-eşleşmeli `adaptive − fixed_large`
> satırı `k1_poolmatched.log`'da *"0 dışı ✓ (anlamlı)"* diye basılıyor, ama **altı
> tohumun dördü** tek başına çıkarıldığında 0-içine düşüyor — yani bu satır I1'den
> **daha** kırılgandır. (Zaten Wilcoxon p = 0.125'ti, n_etkin = 5.) Bu satır hiçbir
> dokümanda manşet DEĞİLDİ, dolayısıyla geri çekilecek bir iddia yok; ama bundan sonra
> "0'ı dışlıyor" gerekçesiyle kullanılamaz. Kontrast, uyarının **ayırt edici**
> olduğunu da gösteriyor: arama-maliyeti satırı altı LOO'nun altısında da 0-dışı.

> #### ⚪ K3 — "SON GÖREVE AZ NÖRON AÇ" hipotezi: **ELENDİ (null)** (2026-07-27)
>
> **Hipotez (J1b'de post-hoc işaretlenmişti).** Tohum 4'te küçük bloğu (48) **son** göreve
> taşımak 0.360 → 0.477 yapmıştı. Belki de görünen tahsis kazancı "hangi görev ne kadar
> istiyor"dan değil, çok daha basit bir **sıralama** kuralından geliyordu: *"son göreve az
> yeni nöron aç"* (geç eklenen nöron az eğitim alır; tek-head class-IL'de yarı-eğitilmiş
> yeni kanallar eski sınıfların logit'lerini bozar). **Doğruysa self-sizing'in görünen
> faydası `fixed_*` baseline'larına bedavaya eklenebilirdi** — yani moat daralırdı.
>
> **Kontrol** (`benchmarks/run_tail_control.py`, `k3_tail_control.log`): iki kol, **toplam
> kapasite eşit**, bütçe ve apoptoz kuralı birebir aynı, havuz da eşleşmiş (768):
>
> | Kol | Dağılım (ör. tohum 4) | ACC (6 tohum) |
> |---|---|---|
> | `fixed_uniform` (= `fixed_prune`) | [112, 112, 112, 112, 112] | 0.360 ± 0.096 |
> | `fixed_tail_half` | [124, 124, 124, 124, **64**] | 0.407 ± 0.048 |
>
> Δ (son-yarım − üniform) = **+0.047**, CI **[−0.039, +0.143]** ⚪ **0 içeriyor**;
> **3/6 tohum pozitif** (2 tohumda tam berabere), Wilcoxon p = 0.625 (n_etkin = 4 →
> ulaşılabilir en küçük p = 0.125, yani bu tasarımda p < 0.05 **imkânsız**).
>
> **SONUÇ: hipotez ELENDİ.** Son görevin payını yarıya indirmek ölçülebilir bir fark
> yaratmıyor; J1b'deki tohum-4 örüntüsü n = 6'da **tekrarlanmıyor**, post-hoc bir gözlemdi.
> Bu, self-sizing için **lehte** bir sonuçtur (görünen tahsis etkisi basit bir sıralama
> kuralına indirgenemedi) ama zaten null olan bir tabloyu değiştirmez.
>
> ⚠ **Ortalamayı tek tohum taşıyor.** Tohum başına Δ: [0.000, +0.083, +0.064, −0.121,
> **+0.258**, 0.000]. **Tohum 4 çıkarılınca Δ = +0.005**, CI [−0.060, +0.063] — yani
> "etki" fiilen sıfır. Ve tohum 4 tam da K1a'da `fixed_prune`'un **0.155'e çöktüğü**
> tohumdur: son-yarım kolu o çöküşü yaşamıyor. Yani gözlenen şey "tail kuralı doğruluk
> kazandırıyor" değil, "üniform kol o tohumda çöküyor".
> **→ L2 bunu doğruladı ve mekanizmasını verdi:** `fixed_tail_half` blok boyutu 124'tür
> (üniform kolun 112'si değil) → farklı bir ağırlık çekilişi, ve L2'nin pertürbasyon
> taraması tam olarak bunu ölçüyor (blok 110/114 → 0.439, blok 112 → 0.155). Yani K3'ün
> tohum-4 "etkisi" ile L2'nin kırılgan çekilişi **aynı olgudur**.
>
> ⚠ **İkinci bir post-hoc gözlem — bulgu DEĞİL, hipotez.** Son-yarım kolunun tohumlar-arası
> yayılımı yarı yarıya küçük (± 0.048 vs ± 0.096) ve hiçbir tohumda çökmüyor. Bu **kararlılık**
> hakkında bir iddia olurdu, doğruluk hakkında değil — ve aynı veriden okunduğu için
> J1b'nin hatasını tekrarlamamak adına **ayrı bir kontrolle sınanmadan yazılmayacaktır**
> (varyans hipotezi n = 6'da zaten ölçülemez).
>
> ✅ **Geçerlilik.** `fixed_uniform` kolu K1a'nın `fixed_prune`'unu **birebir** üretti
> ([0.417, 0.390, 0.345, 0.432, 0.155, 0.420], altı tohumda da özdeş) → kontrol doğru
> kurulmuş, tek değişen son görevin payı.
>
> Üret: `python run_tail_control.py --jsonl k1_poolmatched.jsonl --model ssm2 --thr 0.5
> --gpu 1 --dvs-dir C:/dvsdata --fixed-budget 44000 --pool-match --json-out
> k3_tail_control.jsonl --out k3_tail_control.log`

> #### 🔴 M1 — **ÖLÇÜM ÇÖZÜNÜRLÜĞÜ: uçurum GENEL, tohum 4'e özgü DEĞİL** (2026-07-27)
>
> **⚠ Ölçüm çözünürlüğü.** Bu arenada, bütçe ve havuz sabitken tek bir tohumda ±2
> nöronluk konfigürasyon değişimi doğruluğu **0.284** kaydırıyor (L2 probe, tohum 4);
> **12 tohumluk taramada tohum-içi yayılımın medyanı 0.123**, ortalaması 0.137,
> aralığı **0.064 … 0.284**. Karar istatistikleri ±0.05 mertebesinde, yani **etki bu
> yayılımın ~1/2.5'i**. Tohum sayısını artırmak bunu çözmez: konfigürasyon-uçurumu
> varyansı tohum varyansından **ayrı bir eksendir** ve tek-noktalı protokolde
> raporlanan CI'lar onu içermez. Bu, `adaptive − fixed_prune` ve
> `adaptive − fixed_large` satırlarının neden askıda olduğunun **gerçek gerekçesidir** —
> "iki aykırı tohum" değil, **arena bu çözünürlükte ölçemiyor**.
>
> **Yöntem.** `benchmarks/run_block_sensitivity.py` L2 probe'unu her tohuma genelleştirir:
> tohum s için o tohumun KENDİ blok boyutu `b = round(a_tot/5)` etrafında beş nokta
> (`b−4, b−2, b, b+2, b+4`), **bütçe ve havuz SABİT** (K1a/L3 protokolü). Blok boyutu
> adaptive yeniden koşularak değil, K1a/L3'ün kaydedilmiş `discovered_blocks`'undan
> türetilir → merkez nokta **K1a'nın konfigürasyonunun kendisidir**. Bu bir
> **geçerlilik kapısı** verir: `offset = 0`, kayıtlı değeri birebir üretmelidir.
> ✅ **12/12 tohumda birebir üretti** (her iki kolda). Muhasebe: bütçe yayılımı
> **1.0000**, havuz yayılımı **1.0000** (60 + 60 koşum).
>
> | | `fixed_prune` (üniform) | `fixed_discovered` (bulunan) |
> |---|---|---|
> | medyan tohum-içi yayılım | **0.123** | **0.114** |
> | ortalama / aralık | 0.137 / 0.064 … 0.284 | 0.115 / 0.057 … 0.167 |
> | yayılım ≥ 0.15 olan tohum | 4/12 | 4/12 |
> | **yayılım ≤ 0.05 olan tohum** | **0/12** | **0/12** |
>
> 🔴 **Senaryo 2 ("uçurum tohum 4'e özgü") ELENDİ.** Arenanın **en kararlı** tohumu bile
> ±4 nöronluk bir seçim altında **0.064** geziniyor — karar mertebesinin (±0.05)
> üstünde. Tohum 4'ün 0.284'ü bir aykırı değer değil, dağılımın **uç noktasıdır**.
> Medyana göre resmî sonuç **Senaryo 3 (sınırda, 0.05–0.15)**: karar satırları
> raporlanır ama her birine yayılım notu eklenir, **kesinleştirme yapılmaz**.
> Ve uçurum **üniform kola özgü değil** — bulunan dağılım kolu da aynı mertebede.
>
> **⭐ Asıl karar sayısı — varyans ayrıştırması** (tek-yönlü, k = 5 nokta/tohum):
>
> | | σ_KONFİGÜRASYON | σ_TOHUM | oran | tek-noktalı sd | varyansın konfig. payı |
> |---|---|---|---|---|---|
> | `fixed_prune` | **0.0609** | 0.0355 | **1.71×** | 0.0705 | **%75** |
> | `fixed_discovered` | **0.0463** | 0.0221 | **2.09×** | 0.0513 | **%81** |
>
> Yani **tablolarımızda "± tohum" diye raporlanan yayılımın varyans olarak %75–81'i
> tohum farkı DEĞİL, deneycinin keyfi blok seçimidir.** n artırmak σ_konfig'i
> **azaltmaz** (yalnız ortalamanın hatasını küçültür); blok-ortalama azaltır
> (σ_k² → σ_k²/k). ⚠ **Model varsayımı dürüstçe:** offset ızgarası rastgele çekiliş
> değil sistematik bir taramadır; bu beş noktayı "deneycinin seçebileceği blok
> boyutları" uzayından değişilebilir örnekler saymak bir modelleme kararıdır. Savunması:
> seçim gerçekten keyfidir (`b` bir yuvarlamadır) ve komşular arasında sıralı yapı yok
> (tohum 4: 0.254 / 0.439 / **0.155** / 0.439 / 0.280).
>
> Üret: `python run_block_sensitivity.py 0 1 2 3 4 5 6 7 8 9 10 11 --model ssm2
> --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000
> --pool-match --json block_sens.jsonl` (+ `--arm discovered`) ·
> `python run_block_sensitivity.py --aggregate block_sens.jsonl --out block_sens.log`
> · loglar: `block_sens.log`, `block_sens_disc.log`

> #### 🔬 M2 — blok-ortalamalı karar satırları: **yalnız ARAMA MALİYETİ protokolden bağımsız** (2026-07-27)
>
> M1 tek blok noktasından okumanın keyfi olduğunu gösterdi. Düzeltme: aynı tohumun blok
> noktalarını **önce tohum içinde ortala**, sonra tohumlar-arası istatistiği kur
> (`moat_aggregate.merge_block_points` → mevcut CI/Wilcoxon/LOO makinesi aynen kullanılır;
> `load_jsonl`'in "son yazan kazanır" sözleşmesi **değişmedi**, çok-noktalılık ayrı
> yükleyicide).
>
> | Karar satırı | tek-nokta | **BLOK-ORTALAMALI** | p | LOO çeviren | Sonuç |
> |---|---|---|---|---|---|
> | **ARAMA MALİYETİ** adaptive − disc | −0.075 [−0.115, −0.035] 🔴 | **−0.073 [−0.111, −0.036]** 🔴 | 0.0068 → **0.0024** | **yok** | ✅ **DAYANIKLI** |
> | **TAHSİS KALİTESİ** disc − prune | +0.030 ⚪ null | **+0.023 [+0.004, +0.042]** 🔴 | wilc 0.350 → **0.064** · perm → **0.047** | 1/12 (tohum 1) | ⚠ **KESİNLEŞTİRİLEMEZ** (gerekçe T5'te değişti ↓) |
> | **I1 MANŞETİ** adaptive − prune | −0.045 ⚪ null | **−0.050 [−0.100, −0.002]** 🔴 | wilc 0.146 → **0.092** · perm → **0.087** | **6/12** | ⚠ **KESİNLEŞTİRİLEMEZ** |
> | adaptive − fixed_large | −0.043 ⚪ null | −0.043 (ortalanmadı) | 0.205 | 2/12 | ⚪ null |
>
> ⚠ **Düzeltme ASİMETRİKtir ve bu gizlenmemeli:** yalnız `fixed_prune` ve
> `fixed_discovered` ortalanır, çünkü **yalnız onların blok boyutu deneyci tarafından
> türetilmiştir**. `adaptive` kapasitesini kendi seçer (marjinalize edilecek keyfi eksen
> yok) ve `fixed_large` sabit bir tasarım noktasıdır (64). Rapor ortalanan ve
> ortalanmayan kolları açıkça basar.
>
> 🔴 **M2'nin asıl bulgusu — SENARYO ATAMASI PROTOKOLE BAĞLI.** Tek-noktalı veride
> **Senaryo 1** (tahsis nötr → kayıp arama maliyetidir), blok-ortalamalı veride
> **Senaryo 2** (bulunan tahsis üniformdan iyi). **İkisi de kesinleştirilemez** ve
> **bu sonuç T5'ten sonra da ayakta** — ama gerekçelerinden biri düzeltildi:
>
> | Satır | M2'nin gerekçesi | T5 sonrası |
> |---|---|---|
> | TAHSİS KALİTESİ | LOO 1/12 çeviriyor **+ CI ↔ p çelişkisi (0.064)** | LOO 1/12 çeviriyor **+ iki protokol anlaşmıyor** (null ↔ 0-dışı). ⚠ *CI ↔ p çelişkisi gerekçesi DÜŞTÜ*: eşleşen test **perm = 0.047 ≤ 0.05** → ortada prosedür farkı vardı, çelişki değil. **Sonuç değişmedi**, çünkü onu taşıyan şey protokol bağımlılığıydı. |
> | I1 MANŞETİ | LOO 6/12 çeviriyor + CI ↔ p çelişkisi (0.092) | **İkisi de ayakta.** Eşleşen testte **perm = 0.087 > 0.05** → bu **GERÇEK** çelişki. ✅ L3'ün geri çekmesi **AYAKTA**, üstelik artık **doğru** gerekçeyle. |
>
> ⭐ **Bu, T5 düzeltmesinin vacuous olmadığının kanıtıdır:** eşleşen teste geçmek her
> satırı kurtarmadı — bir satırın gerekçesini düşürdü (tahsis kalitesi), bir diğerini
> **doğruladı** (I1). Kapı: `tests/test_matched_test_pair.py`.
> Dolayısıyla L3'ün *"Senaryo 1 KESİNLEŞTİ"* ifadesi
> **yumuşatıldı** (aşağıda, L3 bölümünde) ve **L3'ün I1 geri çekmesi AYAKTA**:
> blok-ortalamalı "0-dışı" **6/12 tohumda** çeviriyor **ve** eşleşen test (perm 0.087)
> CI ile çelişiyor — yani bu bir kanıt değil, çözünürlük sınırındaki bir gürültü artefaktı.
>
> ⚠ **SPEC DÜZELTMESİ — CI'lar GENİŞLEMEDİ, DARALDI.** M görev promptu blok-ortalamalı
> CI'ların *"tek-noktalı CI'lardan GENİŞ olacağını"* öngörüyordu; matematik bunun
> **tersini** söyler ve ölçüm de öyle çıktı (×0.41 … ×1.00). Tek-noktalı değer
> μ_tohum + ε_konfig taşır → tohumlar-arası varyans σ_t² + σ_k²; k nokta ortalanınca
> σ_t² + σ_k²/k olur, yani **CI daralır**. Tek-noktalı CI konfigürasyon gürültüsünü
> *görmüyor* değil, **taşıyor**. Blok-ortalamanın düzelttiği şey CI genişliği **değil,
> NOKTA TAHMİNİdir** — ki 12 tohumda tohum-başı sapmalar birbirini götürdüğü için o da
> küçük kaldı (`fixed_prune` 0.3734 → 0.3780, **+0.0046**).
> 🔴 **Pratik sonuç:** null → 0-dışı dönen bir satır *"kanıt güçlendi"* diye
> **okunamaz**; daralmanın bir kısmı yalnızca gürültü ortalamasından gelir ve düzeltme
> asimetriktir. `print_block_averaged` bu yüzden LOO çevirme sayısını **ve** CI ↔ p
> çelişkisini otomatik basar.
>
> Kapı: `tests/test_moat_aggregate.py` (+9 test, 24 toplam) — tohum-içi ortalamanın
> doğruluğu, eksik tohumda **ortalamama**, kaynak kaydı mutasyona uğratmama, kolların
> ayrılması ve **CI'ın daraldığını** çivileyen test.
>
> Üret: `python run_block_sensitivity.py --block-avg k1_pool_12seed.jsonl
> --aggregate block_sens.jsonl --out m2_block_avg.log`

> #### 🧪 O1 — arama neden pahalı? **H-a elendi, H-b tek başına yetmiyor** (2026-07-27)
>
> J2 ölçtü: adaptive bütçesinin **%69,8'i** mimariyi *ararken* gidiyor. Ama sezgi
> tersini söyler — arama sırasında eğitilen ağırlıklar **atılmıyor**, nihai ağa
> taşınıyor. Öyleyse `fixed_discovered` neden 0.075 önde? Üç hipotez ayırt edildi.
>
> Ayıran kol `fixed_disc_frac` (`--disc-budget-frac`): **aynı** bulunan mimari, ama
> görev bütçesinin yalnız **%30,2'si** (= adaptive'e nihai eğitim için kalan pay).
> ⚠ Bu kol **kasten bütçe-eşleşmesizdir**, 5 ana kolun eşleşme kapısına girmez ve
> bütçesi ayrı raporlanır (13.607 vs 44.299) — protokol md. 2 gereği açıkça yazılır.
>
> | Kol | bütçe | ACC (12 tohum) |
> |---|---|---|
> | `fixed_disc_frac` (aynı mimari, **%30,2** bütçe) | 13.607 | 0.210 ± 0.073 |
> | **NOW-A_adaptive** (%100 bütçe, **%69,8'i aramada**) | 44.299 | **0.328 ± 0.080** |
> | `fixed_discovered` (%100 bütçe, **arama yok**) | 44.299 | 0.403 ± 0.053 |
>
> **Δ(adaptive − fixed_disc_frac) = +0.118, CI [+0.080, +0.154]** 🔴 0-dışı,
> p = 0.0010, **LOO-dayanıklı** (aralık [+0.107, +0.131]) — etki arena
> çözünürlüğünün ~2,4 katı, yani M1 uyarısının **üstünde**.
>
> - **H-a (eskiyen eğitim) ELENDİ.** Arama aktif zararlı değil; taşınan ağırlıklar
>   ölçülebilir değer taşıyor.
> - **H-b (yetersiz nihai eğitim) TEK BAŞINA YETMİYOR.** Sorun sadece "%30,2 kalması"
>   olsaydı adaptive ≈ 0.210 çıkardı; 0.328 çıktı.
> - **H-c (karar gürültüsü) ZAYIF** — tahsis kalitesi +0.030, tek-noktalı protokolde
>   null (⚠ M2: bu statü **protokole bağlıdır**, blok-ortalamalıda 0-dışına dönüyor →
>   kesinleştirilemez; yukarıdaki M2 bölümü).
> - ✅ **Doğru ifade:** arama bütçesinin değeri **pozitif ama alt-doğrusal**. İki-nokta
>   ara-değerlemesiyle adaptive'in *etkin* eğitim bütçesi nominalin **≤ %73'ü**
>   (kolektif 72,9; medyan 73,5) → **~%27 ek yük**; −0.075 buradan gelir.
>   ⚠ **Üst sınırdır:** bütçe→doğruluk eğrisi içbükeyse gerçek değer daha düşüktür.
>   ⚠ **Tohum-bazlı oranlar kullanılamaz** (payda küçük: %22 … %176) — yalnız
>   kolektif nokta tahmini raporlanır.
>
> Üret: `python run_moat_multiseed.py 0 1 2 3 4 5 6 7 8 9 10 11 --model ssm2 --thr 0.5
> --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --pool-match
> --disc-budget-frac 0.302 --json o1_hb.jsonl --out o1_hb.log` · log: `o1_hb.log`

> #### ⭐ O2 — ARAMA PAYI **%69,8 → %2,6**: birincil metrik SAYIMdır (2026-07-27/28)
>
> M1, bu arenanın ±0.05'lik **doğruluk** farklarını çözemediğini ölçtü. O turunun
> kurtardığı şey şu: **arama payı bir sayımdır** (`learn=True` çağrıları), tam sayıdır,
> tekrarlanabilirdir ve tohum/konfigürasyon gürültüsünden **bağımsızdır**. Bu yüzden
> O2'nin **kabul ölçütü doğruluk değil sayımdır**.
>
> `SearchPlan` (`benchmarks/run_dvs_moat.py`) yalnız **karar okuması sayısını**
> değiştirir; bütçe, apoptoz, plato ölçütü, EMA ve (s4 hariç) `GROW_PASSES` sabittir.
> 12 tohum, N = 44k, plato, ssm2/thr = 0.5, havuz eşleşmeli; her koşumda bütçe
> yayılımı ✓ ve `fixed_small`/`fixed_large` stratejiler arası **bit-eş** (iç geçerlilik).
>
> | Takvim | **arama %** | okuma | okuma/görev | **bulunan cap** | etkin | ACC adaptive |
> |---|---|---|---|---|---|---|
> | baseline (16'lık adım) | 69,8 | 30,8 | 6,15 | 492 | 243 | 0.328 ± 0.080 |
> | `s1_coarse` (kaba 64) | **24,0** | 10,0 | 2,00 | 640 | 375 | 0.341 ± 0.064 |
> | `s2_exp` (üstel 16→32→64) | 46,4 | 19,4 | 3,88 | 631 | 360 | 0.359 ± 0.051 |
> | `s3_warm` (sıcak başlangıç) | **10,6** | 8,0 | 1,60 | 640 | 386 | 0.279 ± 0.078 |
> | `s3_s1` (sıcak + kaba) | **2,6** | 2,0 | 0,40 | 640 | 395 | 0.356 ± 0.069 |
> | **`s4_pass1`** (`GROW_PASSES` 3→1) | **17,0** | 21,8 | 4,35 | **348** | **167** | **0.402 ± 0.039** |
>
> ✅ **KABUL ÖLÇÜTÜ TUTTU:** 4/5 strateji arama payını %40'ın altına indirdi; en düşük
> `s3_s1` ile **%2,6** (26,8× düşüş). Bu satır **kesindir** — sayımdır, CI'ı yoktur.
>
> 🔴 **Ama DOZAJ-YANIT YOK.** Arama payı %69,8 → %2,6 arasında gezerken arama-maliyeti
> boşluğu −0.075 / −0.051 / −0.020 / **−0.113** / −0.036 / **+0.024** — **monoton
> değil**. *"Arama payını düşür, boşluk doğrudan kapanır"* basit hipotezi
> **DESTEKLENMİYOR**; hangi mimarinin bulunduğu baskın çıkıyor.
>
> ⚠ **Promptun "en umut verici"si `s3_warm` EN KÖTÜSÜ çıktı:** arama payı %10,6'ya
> indi ama doğruluk −0.049 düştü ve boşluk **büyüdü** (−0.113, 0-dışı, p = 0.0029).
> Sebep ölçüldü: sıcak başlangıç kapasiteyi **monoton yukarı itiyor** (her görev bir
> öncekinin kapasitesinden başlıyor) → bulunan mimari `[128]×5`'e **dejenere** oluyor.
> `s1_coarse` ve `s3_s1` de aynı dejenerasyona düşüyor (kaba adım tavana 2 okumada
> varıyor) → o üç takvimde `fixed_discovered ≡ fixed_prune` ve tahsis kalitesi
> **tanım gereği 0**.
>
> 📏 **Arena gürültüsünün doğrudan ölçümü (bedava kontrol):** `s1_coarse`, `s3_warm`
> ve `s3_s1` **aynı** mimariyi buluyor (`[128]×5`) ve `fixed_discovered`'ları birebir
> **0.392**; ama `adaptive`'leri **0.279 / 0.341 / 0.356** arasında geziniyor. Yani
> *aynı mimari + aynı bütçe + yalnız farklı arama takvimi* **0.077** yayılım üretiyor —
> M1'in tohum-içi 0.123'üyle aynı mertebede. Doğruluk satırları bu yüzden ikincildir.
>
> Üret: `bash benchmarks/run_o2_all.sh` · rapor: `python run_o2_report.py --baseline
> o1_hb.jsonl s1_coarse=o2_s1_coarse.jsonl … --out o2_report.log` · kapı:
> `tests/test_search_strategy.py` (11 test; `baseline` yolunun bit-eşliği çivilenir)

> #### 🔬 O2b — `s4`'ün kazancı nereden geliyor? **Üç kontrol** (2026-07-28)
>
> `s4_pass1` tek strateji ki hem arama payını düşürüyor hem doğruluğu artırıyor
> (+0.074 CI [+0.026, +0.124], p = 0.0122, LOO temiz). `engineering methodology contract` md. 4 — *"sonuç
> lehine çıktıysa bir kez daha şüphelen"* — gereği üç ayıran kontrol koşuldu.
>
> **(1) ERKEN DURMA mı, UCUZ OKUMA mı?** `s4` iki şeyi birden yapıyor: okuma başına
> 1 pass (ucuz) **ve** gürültülü sinyal → plato erken tetikleniyor → **daha küçük ağ**
> (492 → 348). Kontrol `ctrl_pat1` ikincisini birincisi **olmadan** verir: pass = 3
> (baseline), sabır 2 → 1.
>
> | | arama % | okuma | bulunan cap | etkin | ACC |
> |---|---|---|---|---|---|
> | baseline | 69,8 | 30,8 | 492 | 243 | 0.328 |
> | **`s4_pass1`** | **17,0** | 21,8 | 348 | 167 | **0.402** |
> | `ctrl_pat1` | 48,3 | 20,1 | **321** | 139 | 0.335 |
>
> 🔴 **"Küçük ağ" açıklaması ELENDİ:** kontrol **daha da küçük** bir ağ buluyor (321 <
> 348) ama doğruluk baseline düzeyinde kalıyor. Okuma sayısı (21,8 ≈ 20,1) ve mimari
> kalitesi (`disc` farkı −0.015, null) eşitken, **arama payı %17 vs %48,3** olan kol
> **Δ = +0.068, CI [+0.026, +0.112]**, p = 0.0244, LOO temiz önde → **kaldıraç
> gerçekten arama payıdır**, ağ boyutu değil.
>
> **(2) M2 blok-ortalamalı protokol (`s4`).** Geçerlilik kapısı: offset 0, kayıtlı
> değeri **12/12 tohumda birebir** üretti.
>
> | Karar satırı | tek-nokta | BLOK-ORTALAMALI |
> |---|---|---|
> | arama maliyeti (adaptive − disc) | +0.024 [−0.009, +0.059] ⚪ | **+0.016 [−0.006, +0.037] ⚪** |
> | tahsis kalitesi (disc − prune) | +0.069 [+0.022, +0.118] 🔴 | +0.059 [+0.033, +0.080] 🔴 |
>
> ✅ **Boşluğun kapanması protokolden bağımsız** (baseline'da −0.075 / −0.073 **0-dışı**
> iken `s4`'te her iki protokolde de **null**). ~~⚠ Tahsis kalitesi satırı tek-noktalıda
> **CI ↔ p çelişkisi** taşıyor (CI 0-dışı ama p = 0.0640) → kesinleştirilmez.~~
> 🔧 **T5 DÜZELTMESİ:** çelişki değil, **prosedür farkıydı** — `0.0640` Wilcoxon'dan
> (sıralar), CI ise ortalama farktan geliyor; CI'ın **eşleşen** testi
> (işaret-çevirme) aynı veride **p = 0.0273** veriyor. ⇒ Satır 0-dışıdır. ⚠ Ama
> *"12/12 tohum"* diye **satılamaz**: aynı yön yalnız **8/12** ve etki
> **büyüklükten** geliyor. Post-hoc statüsü ve arena sınırı değişmedi.
> ⚠ `adaptive` **ortalanamaz** (türetilmiş blok boyutu yok) → O2'nin manşeti olan
> *strateji etkisi* satırı bu protokolle **düzeltilemez**.
>
> **(3) J1b karıştırma kontrolü, `s4` tahsisleri için** (`run_alloc_control.py`, artık
> `--pool-match` destekli; kolun `fixed_discovered`'ı s4 koşumunu **birebir** üretti):
>
> | | ACC (12 tohum) |
> |---|---|
> | `fixed_discovered` (bulunan atama) | 0.378 ± 0.040 |
> | `fixed_shuffled` (aynı boyutlar, **yanlış** atama) | 0.367 ± 0.042 |
>
> Δ = **−0.011, CI [−0.048, +0.022]** ⚪ null, p = 0.7788 → **H-ŞEKİL yine geçerli.**
> Tahsis kalitesi 0-dışına dönse bile **"talep-güdümlü EŞLEŞME" iddiası
> DESTEKLENMİYOR**: hangi görevin hangi bloğu aldığı ölçülebilir bir fark yaratmıyor.
> J1b'nin n = 6'daki bulgusu yeni konfigürasyonda n = 12 ile **tekrarlandı**.
>
> Üret: `bash benchmarks/run_o2_controls.sh` · loglar: `o2_ctrl_patience1.log`,
> `o2_s4_block_avg.log`, `o2_s4_alloc_control.log`

> #### ✅ O2c — BAĞIMSIZ TOHUMLARDA DOĞRULAMA: yeni tohumlar 12–23 (2026-07-28)
>
> ⚠ **İFADE DÜZELTMESİ (P3, 2026-07-28).** Bu bölüm önce ~~"ön-kayıtlı doğrulama"~~
> diye yazılmıştı. Doğru değil: `run_o2_confirm.sh` (hipotezleri taşıyan dosya) ve
> sonuçlar **aynı commit'tedir** (`f374b68`) → hipotezin koşumdan önce sabitlendiği
> **git geçmişinden doğrulanamıyor**. Lehine olan: H1/H2/H3 zaten O2 commit'inde
> (`dcf57da`) sayısal olarak kayıtlıydı ve O2c ondan **sonra** geldi — yani zayıf bir
> ön-kayıt var, ama "ön-kayıtlı" kelimesi bundan fazlasını ima ediyor. **Sayılar
> değişmedi; doğrulama gerçekten yapıldı ve değerlidir.** Sınır: *hipotez O2
> commit'inde sabitlenmişti; ayrı bir ön-kayıt artefaktı commitlenmedi.*
> (P turunda düzeltildi: `run_p2_blind.sh` ön-kaydı sonuçlardan **ayrı ve önce**
> commitlendi — `bc865e9`.)
>
> ⚠ **Neden gerekliydi:** `s4_pass1` **altı** konfigürasyon arasından **aynı 12 tohumda
> en iyi** diye seçildi. Seçim, gözlenen anlamlılığı şişirir (garden of forking paths):
> altı denemede en az birinin p < 0.05 vermesi tesadüfen bile olasıdır. Tek çözüm,
> hipotez **sabitlendikten sonra** yeni tohumda tekrardır (L3 deseni).
>
> **Sabitlenen hipotezler** (`run_o2_confirm.sh` başlığında; ⚠ o dosya sonuçlarla
> aynı commit'te — bkz. yukarıdaki ifade düzeltmesi): H1 strateji etkisi > 0 ·
> H2 adaptive − `fixed_large` > 0 · H3 tahsis kalitesi > 0 · ve sayım doğrulaması
> (arama payı ≈ %17 vs ≈ %70). Üçü de O2 commit'inde (`dcf57da`) yayımlanmış
> keşif sayılarıdır → yön ve büyüklük koşumdan önce biliniyordu.
>
> | | keşif (tohum 0–11) | **doğrulama (tohum 12–23)** | **birleşik n = 24** |
> |---|---|---|---|
> | arama payı `s4` / baseline | %17,0 / %69,8 | **%17,0 / %65,9** | — |
> | okuma `s4` / baseline | 21,8 / 30,8 | 21,7 / 29,2 | — |
> | bulunan cap `s4` / baseline | 348 / 492 | 347 / 468 | — |
> | **H1** adaptive − adaptive_baseline | +0.074 [+0.026,+0.124] 🔴 | **+0.082 [+0.058,+0.106]** 🔴 p=0.0010 | **+0.078 [+0.051,+0.105]** 🔴 p=0.0001, **21/24**, LOO temiz |
> | **H2** adaptive − `fixed_large` | +0.032 [+0.011,+0.052] 🔴 | **+0.048 [+0.011,+0.080]** 🔴 p=0.0210 | **+0.040 [+0.019,+0.059]** 🔴 p=0.0016, 20/24, LOO temiz |
> | **H3** `discovered` − `prune` | +0.069 (wilc 0.064 / **perm 0.0273**) | **+0.060 [+0.010,+0.107]** (wilc 0.0522 / **perm 0.0415**) | **+0.065 [+0.030,+0.099]** 🔴 wilc 0.0025 / **perm 0.0019**, 18/24, LOO temiz |
> | arama maliyeti adaptive − `discovered` | +0.024 ⚪ | +0.035 ⚠ p=0.241 | **+0.029 [+0.005,+0.056]** ⚠ p=0.119, **14/24** |
>
> ✅ **H1 ve H2 DOĞRULANDI** — üstelik doğrulamada nokta tahmini daha **büyük** ve CI
> daha **dar**; seçim yanlılığı sonucu üretmiş olsaydı tersi beklenirdi.
> ~~✅ **H3'ün CI ↔ p çelişkisi n = 24'te ÇÖZÜLDÜ** (p = 0.0025, LOO temiz).~~
> 🔧 **T5 DÜZELTMESİ:** H3'te **hiç çelişki yoktu** — `0.064` ve `0.0522` Wilcoxon'dan
> (sıralar), CI ise ortalama farktan geliyordu. CI'ın eşleşen testi her üç sütunda da
> CI ile **anlaşıyor**: perm **0.0273** (keşif) · **0.0415** (doğrulama) · **0.0019**
> (n = 24). n = 24'ün getirdiği şey bir çelişkinin çözülmesi değil, **güç**tür.
> ⚠ Ayakta kalan gerçek sınır aynı: aynı yön yalnız **18/24** ve satır post-hoc değil
> ama arena sınırı (M1) geçerli.
> ⚠ **Arama maliyeti satırı KESİNLEŞTİRİLMEZ:** boşluk artık **negatif değil**
> (−0.075 → +0.029) ama *pozitif olduğu* gösterilemedi — p = 0.119, yalnız 14/24 tohum
> aynı yönde, LOO çeviriyor. Doğru ifade: **boşluk kapandı**; "adaptive kendi
> mimarisini **geçiyor**" **denemez**.
>
> **n = 24 ortalamalar (`s4` konfigürasyonu):** adaptive **0.413** @166 etkin ·
> `fixed_discovered` 0.384 · `fixed_large` 0.373 @320 · `fixed_prune` 0.319 ·
> (baseline takvimde adaptive 0.335).
>
> 🔑 **Nedensel okuma — bu turun en önemli cümlesi.** Arama payının %69,8 olmasının
> baskın sebebi **H1b'nin kendi düzeltmesiydi**: H1b, büyüme sinyalindeki salınımı
> gidermek için blok başına eğitim geçişini 1 → 3 yapmıştı ve kendi notunda *"⚠ Bu
> bütçeyi ARTIRIR"* diyordu. Sabit bütçe altında bu artış **nihai eğitimden** çalınır.
> Sayılar tutarlı: arama maliyeti ≈ okuma × pass, ve 30,8×3 / 21,8×1 = **4,24×** ≈
> arama payı oranı 69,8/17,0 = **4,1×**. Yani **J2'nin ölçtüğü %69,8'lik arama payı bir
> doğa yasası değil, bir hiperparametre seçiminin sonucuydu** — ve o seçim geri
> alındığında (sinyal kalitesinden ödün vererek) takas **güçlü biçimde lehte**.
>
> Üret: `bash benchmarks/run_o2_confirm.sh` · loglar: `o2c_baseline_new.log`,
> `o2c_s4_new.log`, `o2c_report.log`, `o2c_s4_agg.log`

> #### 💰 O4 — AMORTİSMAN argümanı, artık ölçülmüş hâliyle (2026-07-28)
>
> J2 şunu yazıyordu: *"Amortisman argümanı — 'arama dağıtımda bir kez ödenir, çıkarım
> sonsuza kadar koşar' — ancak arama maliyeti **tek seferlik** olduğunda geçerlidir;
> sürekli-öğrenme akışında her yeni görevde yeniden ödenir."* O2'nin `s3_warm` /
> `s3_s1` takvimleri **tam da bu mekanizmayı** sınadı: görev *t*, görev *t−1*'in
> bulduğu kapasiteye **okumasız** sıçrar → masraf ilk görevde bir kez ödenir.
>
> **Ölçüldü — argümanın iki yarısı farklı sonuç veriyor:**
>
> 1. ✅ **Masraf GERÇEKTEN amortize edilebiliyor.** Görev başına karar okuması
>    baseline'da **6,15**; `s3_warm`'da **1,60**; `s3_s1`'de **0,40**. Arama payı
>    %69,8 → %10,6 → **%2,6**. Yani "her görevde yeniden ödeniyor" **artık zorunlu
>    değil** — bu bir sayımdır, tartışmaya kapalıdır.
> 2. 🔴 **Ama amortize etmek işe YARAMIYOR.** `s3_warm` doğruluğu **düşürdü**
>    (−0.049) ve arama-maliyeti boşluğunu **büyüttü** (−0.113, 0-dışı, p = 0.0029).
>    Arama fiilen bedava olan `s3_s1`'de bile (%2,6) `adaptive` 0.356 ile
>    `fixed_discovered`'ın (0.392) altında kalıyor (Δ = −0.036; ⚠ LOO çeviriyor →
>    kesinleştirilmez).
>
> **Neden:** sıcak başlangıç kapasiteyi **monoton yukarı** itiyor (görev *t* ≥ *t−1*)
> → bulunan mimari `[128]×5`'e dejenere oluyor. Aramayı ucuzlatmanın yolu, aramanın
> **karar verme yeteneğini** öldürüyor. Yani masrafı amortize etmek ile mekanizmayı
> korumak bu tasarımda **çelişiyor**.
>
> ✅ **Ayakta kalan ifade:** *"Arama maliyeti tek seferliğe indirilebilir (ölçüldü:
> görev başına 6,15 → 0,40 okuma), ama bu arenada indirmek self-sizing'i kârlı
> yapmıyor — çünkü ucuzlayan arama daha kötü/şişkin bir mimari buluyor. Boşluğu
> kapatan tek takvim (`s4_pass1`) amortismanla değil, karar başına eğitim payını
> düşürerek kazanıyor."*
>
> ⚠ Bu, amortisman argümanının **kullanılamayacağı** anlamına gelir: masrafın tek
> seferlik olduğu bir kurulumda mekanizmanın avantajı da kayboluyor.

> #### 🧪 P1 — `s4`'te karar sinyali bozuldu mu? **HAYIR** (2026-07-28)
>
> `s4_pass1`, H1b'nin sinyal onarımını **geri alıyor** (`GROW_PASSES` 3 → 1). H1b'nin
> kabul ölçütü *yumuşatılmış karar-sinyalinin ardışık-fark std'si < 0.15* idi. `s4`
> daha iyi sonuç verdiğine göre: sinyal ölçülebilir biçimde bozuk mu?
>
> **Yeni koşum gerekmedi** (bütçe-nötr, sıfır GPU): `run_adaptive` her görevde ham ve
> yumuşatılmış izi zaten basıyor. O turunun dört logu × 12 tohum × 5 görev = **240 iz**
> ayrıştırıldı (`p1_signal_std.py`); eşleşme birimi **(tohum, görev)** → 120 çift.
>
> | ardışık-fark std, medyan | baseline (pass=3) | `s4` (pass=1) |
> |---|---|---|
> | ham, tohum 0–11 / 12–23 | 0.236 / 0.189 | 0.210 / 0.209 |
> | yumuşak, tohum 0–11 / 12–23 | 0.096 / 0.078 | 0.089 / 0.093 |
>
> **Eşleşmiş (n = 120 çift):** Δ(ham std) = **+0.022 CI [−0.010, +0.054] null** ·
> Δ(yumuşak std) = **+0.002 CI [−0.010, +0.014] null**. H1b eşiği (< 0.15) **dört
> koşumda da** medyan bazında tutuyor.
>
> ✅ **Blok başına eğitim geçişini 3 → 1 indirmek karar sinyalini ölçülebilir biçimde
> BOZMUYOR.** Yani H1b'nin arama payını **4,1×** artıran düzeltmesinin sinyal
> kalitesinde ölçülebilir bir karşılığı yok. ⚠ Bu bir **sinyal** ölçümüdür — "karar
> hâlâ bilgi taşıyor olabilir" demektir, "karar değerlidir" demek **değil**. Onu P2
> ölçtü. ⚠ SINIR: `s4` izleri kısa (4,35 vs 6,15 okuma/görev) → std tahmini daha
> gürültülü; yine de fark iki yönde de 0-dışına çıkmıyor.
>
> Üret: `python p1_signal_std.py --out p1_signal.log`

> #### 🔴 P2 — KÖR TAKVİM: **arama kararının ölçülebilir değeri YOK** (2026-07-28)
>
> **Ön-kayıt `bc865e9`'da, sonuçlar `a2ceb2f`'te** — ayrı ve önce (P3'ün O2c'de
> düzelttiği eksik burada tekrarlanmadı). 12 tohum (0–11), sabit bütçe 44k, havuz
> eşleşmeli, plato, `GROW_PASSES = 1`.
>
> **Soru.** O turu rahatsız edici bir gözlem bıraktı: daha **az** arama → daha
> **küçük** ağ → daha **iyi** sonuç. Kazanç doğru **karardan** mı geliyor, yoksa
> karara az bütçe harcamaktan mı? Ayıran kontrol: aynı kademeli büyütmeyi **karar
> almadan** koş (`s5_blind_*`: plato ölçütü hiç çağrılmaz, görev-başı kapasite
> önceden sabit, karar okuması = 0).
>
> | kol | okuma | arama % | döngü bütçesi | cap | etkin | ACC adaptive |
> |---|---|---|---|---|---|---|
> | `s4_pass1` (KARAR VAR) | 21,8 | 17,0 | 7551 | 348 | 167 | 0.402 ± 0.039 |
> | `s5_blind_matched` | **0** | **0** | 7551 | 348 | 167 | 0.402 ± 0.039 |
> | `s5_blind_fixed` | **0** | **0** | 7663 | 352 | 172 | 0.397 ± 0.065 |
>
> **G1 — geçerlilik kapısı: `s5_blind_matched`, `s4`'ü 12/12 tohumda BİREBİR üretti**
> (ACC, bulunan bloklar, etkin nöron, döngü bütçesi). Sebep koddan öngörülmüştü: karar
> okuması `learn=False`'tur → ne bütçe ne RNG tüketir.
> 🔑 **Bu turun en önemli cümlesi: ARAMA KARARI BEDAVADIR.** "Arama payı" (%69,8 /
> %17,0) kararın maliyetini **ölçmüyor**; kademeli büyütmenin **döngü-içi eğitim
> geçişlerinin** maliyetini ölçüyor. Karar yalnız **durma noktasını** seçiyor.
> ⇒ `s5_blind_matched` tanım gereği **vacuous** bir kontroldür (tuzak 10 deseni:
> kontrol kimliğe eşitse kontrol boştur) ve karar `s5_blind_fixed` ile verilir.
>
> **G2 — P2'nin kararı (ön-kayıtlı öngörü: NULL → TUTTU):**
>
> > **Δ(adaptive `s4` − `s5_blind_fixed`) = +0.005, CI [−0.038, +0.052]** ⚪ **null**,
> > p = 0.9097, **6/12** tohum, **LOO-dayanıklı** (aralık [−0.008, +0.016]).
>
> Sabit kör takvim **80,112,64,48,48** (toplam 352) ve **sızıntısız** türetildi:
> kaynak tohumlar **12–23** (`o2c_s4_new.jsonl`), test kümesi **0–11**.
>
> 🔴 **Kapasiteyi veriden karar almadan sabit bir takvimle artırmak, karar veren
> aramayla ölçülemez farkta sonuç veriyor.** Ayakta kalan iddia: **kademeli büyütme +
> aktiviteye bağlı budama** — ki bu `fixed_prune`/`fixed_large`'a karşı zaten ölçülmüş
> ve daha dar ama **hâlâ doğru** bir iddiadır.
>
> **G3 — sayım (kesin).** Kör kollarda karar okuması **0**, arama payı **%0**.
> ⚠ Bu bir **muhasebe** ifadesidir: büyüme döngüsünün ham bütçesi **duruyor**
> (7663 vs `s4` 7551); kaybolan yalnız "arama" **etiketi**dir. Rapor bunu gizlemez
> (`grow_loop` alanı + "döngü" sütunu).
>
> **G4 — tohuma uyarlanma (öngörü: null → tuttu).** Δ(`blind_matched` −
> `blind_fixed`) = +0.005 (G1 gereği G2 ile aynı satır).
>
> **Yan sayılar (12 tohum).** `blind_fixed` 0.397 @**172 etkin**: `fixed_large`'a karşı
> +0.027 CI [−0.015, +0.062] ⚪ (320 etkine karşı), `fixed_prune`'a karşı +0.044
> CI [−0.013, +0.095] ⚪, kendi `fixed_discovered`'ına karşı −0.002 ⚪.
> ⚠ Karşılaştırma: `s4 − fixed_large` = +0.032 CI [+0.011, +0.052] 🔴 0-dışıydı —
> yani kör kol o satırı **tekrarlayamadı** (nokta tahmini benzer, CI daha geniş,
> std 0.065 vs 0.039). Bu, "kör kol daha kötü"nün kanıtı **değil** (Δ = +0.005 null),
> ama "kör kol `fixed_large`'ı geçiyor" da **denemez**.
>
> ⚠ **Ne DEMEK DEĞİL.** Sabit takvimin kendisi bir aramanın ürünüdür — yalnız
> **çevrimdışı** ve **bir kez** (12 bağımsız tohumda). P2 çalışma-zamanı kararının
> değerini reddediyor, "kapasite seçimi hiç önemli değil"i değil.
>
> Üret: `bash benchmarks/run_p2_blind.sh` (ön-kayıt aynı dosyanın başlığında) ·
> rapor: `p2_report.log` · loglar: `p2_blind_matched.log`, `p2_blind_fixed.log`

> #### 🔬 P2b — kör takvimin **şekli** önemli mi? **Ölçülemiyor** (2026-07-28)
>
> P2'nin sabit takvimi (80,112,64,48,48) `s4`'ün bulduğu **şekli** taşıyor. Hakemin
> soracağı şey: şekil mi işe yarıyor, yoksa yalnız **toplam kapasite** mi?
> Kontrol: aynı kör yol, **üniform** takvim **70,70,70,70,70** (toplam 350 vs 352).
> ⚠ **Post-hoc tasarlandı** (P2'nin sonucu görüldükten sonra) — ama hipotez yine
> koşumdan **önce**, ayrı commit'te sabitlendi (`01a03b3`).
>
> | kol | okuma | arama % | döngü | cap | etkin | ACC adaptive |
> |---|---|---|---|---|---|---|
> | `s4_pass1` (KARAR VAR) | 21,8 | 17,0 | 7551 | 348 | 167 | 0.402 ± 0.039 |
> | `s5_blind_fixed` (80,112,64,48,48) | 0 | 0 | 7663 | 352 | 172 | 0.397 ± 0.065 |
> | `s5_blind_fixed` (**üniform** 70×5) | 0 | 0 | 8855 | 350 | 169 | 0.395 ± 0.064 |
>
> **Δ(`blind_fixed` − `blind_uniform`) = +0.002, CI [−0.031, +0.039]** ⚪ null,
> p = 1.0000, 6/12, LOO-dayanıklı ([−0.007, +0.009]). Δ(`s4` − `blind_uniform`) =
> +0.007 ⚪ null.
>
> ⚠ **SENARYO ATAMASI PROTOKOLE BAĞLI** (İstatistik sözleşmesi, son madde).
> "Şeklin değeri" iki meşru protokolde farklı çıkıyor:
>
> | protokol | satır | sonuç |
> |---|---|---|
> | tek-hamlede-aç (O2c H3, n = 24) | `fixed_discovered` − `fixed_prune` | **+0.065 [+0.030, +0.099]** 🔴 |
> | kademeli-kör (P2b, n = 12) | `blind_fixed` − `blind_uniform` | +0.002 [−0.031, +0.039] ⚪ |
>
> ⚠ İki satır **birebir aynı karşılaştırma değildir** (n farklı; şekil kaynağı
> tohum-başı *bulunan* dağılım vs 12-tohum *ortalaması*) → *"şekil değersiz"*
> **kesinleştirilmez**; yalnız *"kademeli-kör protokolde ölçülemiyor"* denir.
>
> ⚠ **Muhasebe:** üniform takvim daha çok büyüme adımı kullanıyor (70 = 16×4+6 →
> görev başına 5 adım; toplam 25 vs 22) → döngü bütçesi 8855 vs 7663. Karar okuması
> yine **0**, arama payı yine **%0**.
>
> Üret: `bash benchmarks/run_p2b_uniform.sh` · rapor: `p2b_report.log`

> #### 📚 R1 — ayakta kalan iddia literatürde YENİ DEĞİL (2026-07-28)
>
> Tam belge: **`docs/LITERATUR_KONUM.md`** (beş aile, 25 birincil referans, koşum yok).
> P2'den sonra ayakta kalan tek pozitif mekanizma iddiası — *kademeli büyütme +
> aktiviteye bağlı budama* — ilk kez literatüre karşı konumlandı. Bileşenlerine
> ayrıldığında **her biri yayınlanmış**:
>
> | Bileşen | Birincil referans | Yeni mi |
> |---|---|---|
> | Kademeli kapasite takvimi | Zhu & Gupta 2017 ([1710.01878](https://arxiv.org/abs/1710.01878)) | ❌ hayır |
> | Aktivite / spike-oranı kriteri | Bu ve ark. NeurIPS 2025; SNN budama hattı | ❌ hayır |
> | Büyüt-sonra-buda, sürekli öğrenmede | DSD-SNN 2023; CPG 2019; Maile 2022 | ❌ hayır |
> | **Kararın takvimle değiştirilebilmesi** | Zhu & Gupta 2017'nin **kurucu** fikri | ❌ hayır |
>
> ⇒ **Katkı sınıfı** *yeni yöntem* → **yeni bağlamda doğrulama**.
>
> 🔑 **R1'in en önemli bulgusu.** Bu bölümdeki üç kontrolün **birebir karşılığı budama
> literatüründe zaten ölçülmüştür** — yalnız **ağırlık düzeyinde ve tek görevde**:
>
> | Bizim kontrol | Literatürdeki karşılığı | İki taraf da bulmuş |
> |---|---|---|
> | `fixed_discovered` (J1) | Liu ve ark. 2019 ([1810.05270](https://arxiv.org/abs/1810.05270)) — budanmış mimariyi sıfırdan eğit | değer **mimaride**, devralınan ağırlıkta değil |
> | `fixed_shuffled` (J1b/O2b) | Frankle ve ark. 2020 ([2009.08576](https://arxiv.org/abs/2009.08576)) — maskeyi katman içinde karıştır | karıştırmak **bedava**; taşınan bilgi *hangi birim* değil, *oran* |
> | `s5_blind_fixed` (P2/P2b) | Liu ve ark. 2022 ([2202.02643](https://arxiv.org/abs/2202.02643)) — rastgele budama | uygun oranla **rastgele/kör** seçim yakalıyor |
>
> Bu bir zayıflık değil **kanıttır**: aynı olgunun iki alt-alanda bağımsız yeniden
> keşfi, olgunun **yaygın** olduğunu gösterir. ⚠ Ama yayında **kendimiz yazmalıyız**.
>
> ⭐ **İki gerçek boşluk kaldı, ikisi de metodolojik.** (B1) trigger'ı kaldırıp aynı
> takvimi **bütçe VE havuz eşleşmeli** koşan kontrol bu taramada bulunamadı — Maile ve
> ark. 2022 ([2202.08539](https://arxiv.org/abs/2202.08539)) "preset growth schedules"
> koşuyor ama farklı amaçla ve bütçeyi eşleştirmediğini **kendi yazıyor**:
> *"Comparing the cost of growing networks to that of static networks is difficult."*
> (B2) σ_konfig vs σ_tohum ayrıştırmasına (M1) karşılık bulunamadı.
>
> ⚠ **Tarama sınırı (dürüstlük).** Tam-metin doğrulaması yalnız Maile 2022'de
> yapılabildi; DSD-SNN, SAFA-SNN, NORACL ve CPG'nin PDF gövdeleri bu oturumda metne
> çevrilemedi → onların ablation tasarımı hakkında *"koşmamışlar"* **denmemiştir**,
> *"bu taramada doğrulanamadı"* yazılmıştır.

> #### 🔬 R2 (turu 1) — BUDAMA KRİTERİ: aktivite mi, magnitüd mü? (2026-07-28)
>
> **Ön-kayıt `35f3686`'de, sonuçlar bu bölümde** — ayrı ve önce (P2 deseni).
> R1 ölçülmemiş tek aday farkı bıraktı: **kriter**. Literatürün taşıyıcı kriteri
> ağırlık magnitüdüdür (Han 2015; Li 2017; Zhu & Gupta 2017), NOW-A'inki nöron
> aktivitesi. Ayıran kontrol: **aynı kör takvim** (`s5_blind_fixed` 80,112,64,48,48),
> aynı bütçe (44k), aynı havuz (768), **aynı eşik kuralı** — tek değişen skor.
> 12 tohum (0–11), üç kol.
>
> **G1 — GEÇERLİLİK KAPISI: `act` kolu P2'nin `p2_blind_fixed`'ini BİREBİR üretti,
> 12/12** (ACC, etkin nöron, bulunan bloklar, bütçe, döngü bütçesi — beş alanın
> hepsinde). Yani eklenen magnitüd skoru ve örtüşme sayımı bütçe- ve RNG-nötrdür
> (kapı: `tests/test_prune_crit.py`). İç geçerlilik ikinci kanıt: budama yapmayan
> `fixed_large` ve `fixed_small` kolları üç arm'da da **bit-eş**.
>
> | kol | budama skoru | etkin | budandı | **ACC adaptive** |
> |---|---|---|---|---|
> | `act` | ortalama feature (mevcut) | **172** | 180 | 0.397 ± 0.065 |
> | `mag` | gelen-ağırlık L1, **aynı eşik kuralı** | **352** | **0** | **0.442 ± 0.030** |
> | `magk` | **sayı-eşleşmeli** magnitüd | 171 | 181 | 0.289 ± 0.076 |
>
> **⭐ H1 — BİRİNCİL METRİK (SAYIM, arena gürültüsünden bağımsız): iki kriter korele
> ama ÖZDEŞ DEĞİL.** 4224 aday nöron üzerinden, boy-eşleşmeli örtüşme
> **1508/2157 = %69,9**; rastgele beklenti **%51,1** → şans-düzeltilmiş uyum
> **κ = 0.39**. Ön-kayıtlı öngörü (*"şansın üstünde, %100'ün altında"*) **TUTTU**
> ⇒ kontrol **vacuous değil** ve kriter seçimi gerçek bir tasarım kararıdır.
>
> **H2 — `mag` kolu DEJENERE oldu (öngörülmüştü):** aktivite için ayarlanmış eşik
> (`< 0.15 × max`) magnitüde uygulanınca **12 tohumun 12'sinde 0 nöron** budandı →
> kol fiilen **`no_prune`**'dur. Bu yüzden ön-kayıtta `magk` (sayı-eşleşmeli) vardı.
>
> **H3 — DOĞRULUK (ön-kayıtlı öngörü NULL idi):**
>
> | Karar satırı | Δ | %95 CI | p | aynı yön | LOO | Statü |
> |---|---|---|---|---|---|---|
> | `act` − `magk` (**kapasite eşit**, tek fark hangi nöron) | **+0.109** | [+0.063, +0.161] 🔴 | perm **0.0010** / wilc 0.0010 | 11/12 | temiz | ⚠ **öngörü YANLIŞLANDI — kesinleştirilmedi** |
> | `act` − `mag` (= `no_prune`; ⚠ kapasite eşit değil) | **−0.045** | [−0.080, −0.010] 🔴 | perm **0.0376** / wilc 0.0522 | ~~3/12~~ **9/12** | temiz | ✅ **T5: "çelişki" PROSEDÜR KARIŞIMIYDI — etiket kalktı** |
>
> 🔧 **T5 (2026-07-29) — ikinci satırın "CI ↔ p ÇELİŞKİSİ" etiketi KALDIRILDI.** İki
> sayı aynı istatistiği test etmiyordu: CI `paired_bootstrap_diff`'ten geliyor ve
> **ORTALAMA fark** üzerinde kurulu; `0.0522` ise `wilcoxon_signed_rank`'tan geliyor ve
> **SIRALAR** üzerinde çalışıyor. Bootstrap CI'ın eşleşen hipotez testi **işaret-çevirme
> permütasyonudur** (`stats.sign_flip_permutation`, n = 12'de tam 2¹² = 4096 desen) ve o
> **p = 0.0376** veriyor. Yani ortada istatistiksel bir çelişki değil, bir **prosedür
> karışımı** vardı. Aynı veriden dört sayı (bağımsız yeniden üretildi):
>
> | Prosedür | Ne test ediyor | p | Not |
> |---|---|---|---|
> | bootstrap CI [−0.080, −0.010] | ortalama farkın bandı | — | **birincil kanıt** (engineering methodology contract) |
> | **işaret-çevirme permütasyonu** | **ortalama fark** | **0.0376** | ⭐ CI'ın **eşleşen** testi |
> | Wilcoxon işaretli-sıra | sıralar (büyüklüğü atar) | 0.0522 | ikincil, daha muhafazakâr |
> | işaret testi (9/12) | yalnız işaret | 0.1460 | en düşük güçlü |
>
> 🔴 **Ama etiketin kalkması satırı GÜÇLENDİRMİYOR, doğru yerine oturtuyor — ve üç şey
> yazılmak zorunda:** (a) tutarlılık **9/12**, 12/12 değil; (b) işaret testi **null**
> (0.146), yani yalnız işarete bakan bir okuyucu bu etkiyi göremez; (c) etki
> **tutarlılıktan değil BÜYÜKLÜKTEN** geliyor — negatifler büyük (−0.152, −0.125,
> −0.110), pozitifler küçük (+0.061, +0.034, +0.011). Sıra-tabanlı test tam da bu
> yüzden daha az güçlü. ⇒ Satır *"ölçülebilir"*dir ama *"12/12 tohum aynı yönde"* diye
> **satılamaz**.
> ⚠ **Ve bu düzeltme bizim ALEYHİMİZE olan sayıyı sağlamlaştırıyor:** ayakta duran
> bulgu, kör takvimde aktiviteye bağlı budamanın doğruluğu **0.045 DÜŞÜRDÜĞÜdür**.
> Prosedür karışımı apoptozun doğruluk maliyetini **gizliyordu**.
> ⚠ **Ayrıca bir transkripsiyon hatası:** "aynı yön" sütunu **3/12** yazıyordu; 3/12
> *pozitif* olanların sayısıdır ve Δ negatif olduğu için aynı yön **9/12**'dir
> (`YOL_HARITASI.md` zaten 9/12 diyordu). Rapor artık "AYNI YÖN" sayısını **doğrudan**
> basıyor — dönüştürmeyi okuyucuya bırakmak hatanın kaynağıydı.
> Kapı: `tests/test_matched_test_pair.py` · araç: `moat_aggregate.ci_p_notu`.
>
> ⚠ **Birinci satır bizim LEHİMİZE çıktı → `engineering methodology contract` md. 4 devreye girdi ve
> ön-kayıt bu durumda doğrulama şart koşuyordu.** İki ayrı şüphe R2b'de sınandı
> (ön-kayıt `b435e8f`): (1) **spec** — magnitüd skoru fan-in'i *budanmış* kanalların
> satırlarından da topluyor; magnitüd kolu bir **saman adam** olabilir (kendi
> kataloğumuzun 2. hata sınıfı); (2) **tohum** — +0.109 keşif tohumlarında ölçüldü.
>
> 🔴 **İkinci satır bu bölümün en rahatsız edici bulgusudur ve saklanmıyor:** kör
> takvimde **aktiviteye bağlı budama doğruluğu ARTIRMIYOR, ~0.045 DÜŞÜRÜYOR** —
> karşılığında nöron sayısını **2.05× azaltıyor** (352 → 172). Yani bu arenada
> apoptozun kazancı **doğruluk değil parametre verimliliğidir**. ⚠ Bu, F1.6'nın
> sentetik arenadaki *apoptoz +0.090* sonucuyla **çelişmez** — farklı arena, farklı
> takvim (orada karar veren adaptif takvim ve `GROW_PASSES=3`, burada kör takvim ve
> `GROW_PASSES=1`). ⚠ Ve CI ↔ p çelişkisi (p = 0.0522 > 0.05) yüzünden
> **kesinleştirilmez** (M2 deseni).
>
> **POST-HOC (ön-kayıtlı DEĞİL, öyle etiketleniyor) — taşıyıcı hangi bileşen?**
> Aynı koşumlardan okunan üç satır, `fixed_large`'a (320 nöron, tek hamlede açılmış,
> budamasız) karşı:
>
> | kol | Δ vs `fixed_large` | %95 CI | p (perm / wilc) | aynı yön | LOO |
> |---|---|---|---|---|---|
> | kör takvim + **budama YOK** | **+0.071** | [+0.043, +0.099] 🔴 | 0.0015 / 0.0015 | 11/12 | temiz |
> | kör takvim + aktivite budaması | +0.027 | [−0.015, +0.062] ⚪ | 0.2236 / 0.2036 | 9/12 | 1 çeviriyor |
> | kör takvim + magk budaması | −0.082 | [−0.134, −0.033] 🔴 | 0.0054 / 0.0088 | ~~1/12~~ **11/12** | temiz |
>
> ⚠ **T5 düzeltmesi (üçüncü satır):** *"aynı yön"* sütununda **1/12** yazıyordu; o,
> Δ **negatif** olan bir satırda *pozitif* olanların sayısıdır → aynı yön **11/12**.
> `act − mag` satırındaki (3/12 → 9/12) hatanın **ikinci** örneği; ikisi de aynı
> sebepten — rapor yalnız "pozitif" sayısını basıyordu ve dönüştürme okuyucuya
> kalıyordu. Rapor artık **"AYNI YÖN"** sayısını doğrudan basıyor. ⚠ Düzeltme bu
> satırı **güçlendiriyor** (1/12 zayıf görünüyordu, gerçek tutarlılık 11/12) ve bu
> satır **magnitüd kriterinin aleyhine** — yani düzeltme yine bizim lehimize değil.
> ⚠ **Depo geneli tarandı** (Δ işareti ile kesir tutarlılığı, tüm `.md`): bu iki satır
> dışında üçüncü bir vaka **çıkmadı**. Yanlış-pozitif olarak dönen `live − all` satırı
> (1/12) **doğrudur**: orada 12 tohumun **10'u bit-eş** (Δ = 0), 1 poz + 1 neg.
>
> 🔴 **Okuma — ÜÇÜNCÜ kapsam daraltması.** Bu arenada `fixed_large`'ı geçiren şey
> **kademeli büyütme takvimidir**, budama değil: budamasız kol en iyisi (+0.071,
> LOO temiz), aktivite budaması onu +0.027'ye (null) indiriyor. ⚠ **Post-hoc'tur ve
> kesinleştirilmez**; ama yönü, ön-kayıtlı `act − mag` satırıyla **tutarlıdır**.
> ⇒ Ayakta kalan iddianın iki bileşeni artık **ayrı ayrı** okunmalıdır:
> *kademeli büyütme* = doğruluk taşıyıcısı (bu arenada); *aktiviteye bağlı budama*
> = **parametre verimliliği** mekanizması, doğruluk mekanizması değil.
>
> Üret: `bash benchmarks/run_r2_prune_crit.sh` (ön-kayıt aynı dosyanın başlığında) ·
> rapor: `r2_report.log` · loglar: `r2_crit_act.log`, `r2_crit_mag.log`,
> `r2_crit_magk.log`

> #### 🧪 R2b/H4 — `act > magk` bir SPEC ARTEFAKTI mi? **HAYIR** (2026-07-28)
>
> **Ön-kayıt `b435e8f`'te, sonuç burada** — ayrı ve önce.
>
> **Şüphe.** `_neuron_magnitude` kanalın gelen-ağırlık L1 normunu **tüm** satırlardan
> topluyor; bu satırların bir kısmı önceki görevlerde **budanmış** kanallara ait.
> Budanmış kanalın çıkışı sıfırdır → *"o satırlar sayılmamalı"* denebilir ve o zaman
> magnitüd kolu kötü tanımlanmış bir rakip — yani **saman adam** (kendi kataloğumuzun
> 2. hata sınıfı) — olur.
> ⚠ Ama karşı argüman da geçerli: blok *i*≥1'in girişinde LayerNorm var ve sıfır bir
> kanal LN'den (0−μ)/σ·g+b ile **sıfır olmayan sabit** bir sinyal olarak çıkıyor →
> ölü satırlar gerçekten bir bias yolu taşıyor. **İkisi de meşru ⇒ bu bir SPEC
> KARARIdır** ve M2'nin dersi gereği sonucun ona dayanıklılığı **ölçülmelidir**.
>
> **Ayıran kontrol `--mag-rows live`** (yalnız budanmamış kanalların satırları),
> aynı 12 tohum, her şey sabit:
>
> | Karar satırı | Δ | %95 CI | p | aynı yön | LOO |
> |---|---|---|---|---|---|
> | `act` − `magk` (**spec `all`**, turu 1) | +0.109 | [+0.063, +0.161] 🔴 | 0.0010 | 11/12 | temiz |
> | `act` − `magk_live` (**spec `live`**) | **+0.109** | **[+0.064, +0.162]** 🔴 | 0.0010 | 11/12 | temiz |
> | spec ekseninin kendisi: `live` − `all` | **−0.001** | [−0.005, +0.003] ⚪ | 1.0000 | 1/12 | temiz |
>
> ✅ **ŞÜPHE 1 ELENDİ: sonuç spec'e TAMAMEN dayanıklı.** Ölü satırların skora
> katılıp katılmaması hiçbir şey değiştirmiyor (Δ = −0.001, etkin nöron 170 vs 171).
> Yani magnitüd kolu bu anlamda bir saman adam **değildir**.
> ⚠ Ön-kayıtlı öngörü *"kısmen daralacak ama 0-dışı kalacak (+0.05…+0.11)"* — **0-dışı
> kalma** kısmı tuttu, **daralma** kısmı tutmadı (hiç daralmadı, +0.109 → +0.109).
> Öngörünün yanlış olan yarısı da yazılır.
>
> ⚠ **Bu, `act − magk` satırını KESİNLEŞTİRMEZ** — yalnız bir alternatif açıklamayı
> eler. İkinci şüphe (aynı 12 tohumda ölçülmüş olması) H5'te sınandı (aşağıda).
>
> Üret: `bash benchmarks/run_r2b_confirm.sh` · log: `r2b_magk_live.log`

> #### ✅ R2b/H5 — BAĞIMSIZ TOHUMLARDA DOĞRULAMA: **kriter farkı GERÇEK** (2026-07-28)
>
> **Ön-kayıt `b435e8f`** (öngörü: *"tekrarlanacak, 0-dışı, aynı yön"*). Keşif
> tohumları **0–11**, doğrulama **12–23** — hiç görülmemiş on iki tohum. Konfigürasyon
> birebir aynı (kör takvim 80,112,64,48,48 · 44k · havuz eşleşmeli · `GROW_PASSES=1`).
>
> | | keşif (0–11) | **doğrulama (12–23)** | **birleşik n = 24** |
> |---|---|---|---|
> | `act` ACC | 0.397 ± 0.065 @172 etkin | **0.436 ± 0.043** @174 | — |
> | `magk` ACC | 0.289 ± 0.076 @171 | **0.304 ± 0.070** @169 | — |
> | **`act` − `magk`** | +0.109 [+0.063,+0.161] 🔴 p=0.0010, 11/12 | **+0.132 [+0.093,+0.173]** 🔴 **p=0.0005, 12/12** | **+0.120 [+0.089,+0.153]** 🔴 **p<0.0001, 23/24** |
> | LOO çeviren | yok | **yok** | **yok** |
>
> ✅ **DOĞRULANDI — üstelik doğrulamada nokta tahmini daha BÜYÜK ve CI daha DAR**
> (O2c'nin gerekçesi: seçim yanlılığı sonucu üretmiş olsaydı tersi beklenirdi).
> **G3 muhasebe kapısı:** her iki kolda bütçe **44.323 (yayılım 1.0000)**, havuz
> **768**, karar okuması **0**; budama yapmayan `fixed_large` / `fixed_small` iki kolda
> da **bit-eş** → kollar arasında budama skorundan başka değişen yok.
>
> ⇒ 🔑 **BUDAMA KRİTERİ GERÇEK BİR TASARIM KARARIDIR.** Aynı takvim, aynı bütçe, aynı
> sayıda budanan nöron altında **hangi** nöronun budandığı **+0.120** fark üretiyor.
> Bu, bu bölümdeki en güçlü karar satırlarından biridir: n = 24, 23/24 aynı yön,
> LOO temiz, spec'e dayanıklı, bağımsız tohumlarda doğrulanmış.
>
> ⚠ **ÜÇ SINIR — ve bunlar iddiayı belirgin biçimde daraltır:**
>
> 1. **Etki, arena çözünürlüğünün SINIRINDA.** ⚠ **S2 (2026-07-28) bu maddenin
>    GEREKÇESİNİ DÜZELTTİ, sonucunu değil.** ~~+0.120, M1'in ölçtüğü tohum-içi yayılım
>    medyanıyla (**0.123**) aynı mertebede~~ — bu kıyas **yanlıştı**: M1'in 0.123'ü
>    TEK kolun **eşleşmemiş** yayılımı, +0.120 ise **eşleşmiş** bir kontrast; eşleşmiş
>    tasarımda ortak gürültünün iptal olması beklenir, dolayısıyla iki sayı aynı
>    eksende değildi. ~~Ve bu karşılaştırma için **blok-duyarlılık taraması koşulmadı**~~
>    → **S2'de koşuldu** (120 koşum, ön-kayıtlı `77cd9bf`) ve **iptal OLMADI**:
>    eşleşmiş farkın tohum-içi yayılımı **0.205** (tek-kollu `act` 0.115'ten *büyük*),
>    çünkü `magk`'ın konfigürasyon duyarlılığı `act`'ınkinin 1.74×'i → varyanslar
>    iptal olmak yerine toplanıyor. ⇒ Uyarının **sonucu ayakta ve artık ÖLÇÜLMÜŞ**
>    (0.205 > 0.107), gerekçesi düzeltildi. Ayakta kalan doğru ifade: *tek bir blok
>    noktasında farkın işareti güvenilir değil; blok noktaları üzerinden ortalanmış
>    fark güvenilir* (**+0.107** CI [+0.075, +0.139], **12/12** tohum, LOO temiz).
>    ✅ **T3 (2026-07-29) doğrulama yarısını da taradı ve tuttu** → birincil sayı artık
>    **n = 24**: blok-ortalamalı **+0.104** CI [+0.083, +0.124], **24/24 tohum**, LOO
>    temiz; iptal olmaması bağımsız tohumlarda **aynı oranla** (0.77×) tekrarlandı.
>    Detay: **S2** ve **T3** bölümleri (aşağıda).
> 2. **Bu, NOW-A'i literatürden ayırmaz.** Aktiviteye bağlı budama **yayınlanmış bir
>    hattır** (R1, Aile 5). Ölçülen şey *"bizim kriterimiz yeni"* değil, *"iki
>    yayınlanmış kriter arasındaki seçim bu arenada önemli"*dir — yani katkı
>    **karşılaştırmalı**dır, yöntemsel değil.
> 3. 🔴 **Ve en önemlisi: budamamak ikisinden de İYİ.** `mag` kolu (= `no_prune`,
>    352 etkin) **0.442** ile hem `act`'ın (0.397 @172) hem `magk`'ın (0.289 @171)
>    üstünde. Yani doğru okuma şudur:
>
> > **Budama, doğruluk için değil PARAMETRE VERİMLİLİĞİ için ödenen bir bedeldir;
> > ve o bedeli ödemenin en ucuz yolu aktivite kriteridir.** Aktivite budaması
> > 2.05× nöron tasarrufunu **−0.045** doğrulukla alıyor; aynı tasarrufu magnitüd
> > kriteriyle almak **−0.153** (0.442 → 0.289) tutuyor. Kriter seçimi, budamanın
> > **maliyetini 3.4× düşürüyor** — kazancını değil.
>
> ⇒ **Ayakta kalan iddianın son hâli (R2 sonrası):** *kademeli büyütme takvimi
> doğruluğu taşır; aktiviteye bağlı budama ise doğruluk maliyeti en düşük parametre-
> verimliliği mekanizmasıdır.* İki bileşen artık **ayrı ayrı** ve **farklı metriklerle**
> savunulur.
>
> Üret: `bash benchmarks/run_r2b_confirm.sh` · raporlar: `r2b_spec.log`,
> `r2b_newseeds.log` · loglar: `r2b_act_new.log`, `r2b_magk_new.log`

#### S2 — `+0.120`'nin blok duyarlılığı: ön-kayıtlı öngörüm YANLIŞLANDI

> **Ön-kayıt:** `benchmarks/run_s2_criterion_sens.py` başlığı, commit **`77cd9bf`** —
> sonuçlardan **önce ve ayrı**. Koşum: 12 tohum × 5 blok noktası × 2 kriter = **120
> koşum**, R2 protokolü aynen (kör takvim `s5_blind_fixed`, 44k bütçe, `--pool-match`,
> `--grow-passes 1`); tek eklenen eksen kör takvimin **her bloğuna** offset.
> Log: `benchmarks/s2_criterion_sens.log`.
>
> **Sorulan soru.** R2'nin `+0.120`'si üç dokümanda *"M1'in tohum-içi yayılımıyla
> (0.123) aynı mertebede"* diye zayıflatılmıştı. Bu kıyas **aynı tasarım ekseninden
> gelmiyordu**: M1'in 0.123'ü TEK kolun **eşleşmemiş** yayılımı, +0.120 ise aynı blok
> noktasında koşan iki kolun **eşleşmiş** farkı. Eşleşmiş tasarımda ortak gürültünün
> iptal olması *beklenir*. Ön-kayıtlı öngörüm (H1) buydu: **eşleşmiş yayılım
> tek-kollunun en az yarısı kadar olacak.**
>
> 🔴 **ÖNGÖRÜ YANLIŞLANDI — ve ters yönde.** Eşleşmiş farkın tohum-içi yayılımı
> **medyan 0.205** (aralık 0.144 … 0.420); tek-kollu yayılımlar `act` **0.115**,
> `magk` **0.199**. İptal oranı **0.77×** — yani eşleşme gürültüyü azaltmıyor,
> **artırıyor**.
>
> | | σ_KONFİG | σ_TOHUM | oran | varyansın konfig. payı |
> |---|---|---|---|---|
> | tek kol `act` | 0.0496 | 0.0241 | 2.06× | %81 |
> | tek kol `magk` | **0.0864** | 0.0306 | 2.83× | %89 |
> | **eşleşmiş fark** | **0.1019** | 0.0381 | 2.68× | **%88** |
>
> **Neden iptal olmadı — ve bu genelleştirilebilir.** Ortak-mod iptali, iki kolun
> konfigürasyona **benzer** tepki vermesini gerektirir. Burada vermiyorlar: `magk`'ın
> konfigürasyon duyarlılığı `act`'ınkinin **1.74×**'i (0.0864 vs 0.0496). İki farklı
> uçurum yapısı çıkarıldığında varyanslar iptal olmak yerine **toplanıyor**. Yani
> *"eşleşmiş tasarımda gürültü iptal olur"* bir **varsayımdır**, bir teorem değil —
> ve ölçülmeden kullanılamaz. (Katalog vaka 14 bu yüzden iki yönlüdür.)
>
> ✅ **Ama karar satırı AYAKTA — ve blok-ortalamalıda DAHA güçlü:**
>
> | protokol | Δ(act − magk) | CI | p | tohum | LOO |
> |---|---|---|---|---|---|
> | tek-noktalı (offset 0 = R2) | **+0.109** | [+0.063, +0.161] | 0.0010 | 11/12 | temiz |
> | **blok-ortalamalı (5 nokta)** | **+0.107** | [+0.075, +0.139] | 0.0005 | **12/12** | temiz |
>
> ⚠ **Ve burada M2'nin asimetri uyarısı GEÇERLİ DEĞİL** — bu, iki protokol arasındaki
> asıl farktır ve yazılmalıdır. M2'de yalnız blok boyutu deneyci tarafından türetilmiş
> kollar ortalanabiliyordu (`adaptive` kendi gürültüsünü taşımaya devam ediyordu) →
> düzeltme asimetrikti. Burada **iki kol da aynı offset ızgarasında, aynı takvimle**
> koşuyor → ortalama **simetriktir**. CI'ın daralması yine de bir kanıt güçlenmesi
> diye okunamaz (σ_k² → σ_k²/k); okunacak şey **nokta tahmini** (+0.109 → +0.107,
> pratikte değişmedi) ve **işaret tutarlılığıdır** (11/12 → **12/12**).
>
> 🔑 **Doğru ifade (üç dokümana bu girdi):**
>
> > Tek bir blok noktasında `act − magk` farkının **işareti güvenilir değildir** —
> > ~~12 tohumun 5'inde~~ ⚠ **T1/T2 düzeltmesi: 6'sında** (5, 6, 7, 8, 10, 11) en az bir
> > offset'te sıfırın altına iniyor (ör. tohum 5 offset −4: **−0.140**; tohum 7 offset
> > −4: −0.072; tohum 11 offset +2: −0.049). Eski "5" ham logdan **yanlış aktarılmıştı**;
> > `s2_criterion_sens.log`'un tohum tablosu altı tohum gösteriyor ve sayı artık
> > toplayıcıdan **türetiliyor** (`_cell_stats`), elle yazılmıyor. **Güvenilir
> > olan, blok noktaları üzerinden ortalanmış farktır:** +0.107 CI [+0.075, +0.139],
> > **12/12 tohum pozitif**, LOO temiz. Yani iddia *"aktivite kriteri her
> > konfigürasyonda daha iyidir"* değil, *"blok seçimi üzerinden ortalamada ölçülebilir
> > biçimde daha ucuzdur"*dır.
>
> 🔧 **T2 — aynı verinin KARAR-İLGİLİ okuması: hücre düzeyi.** Yukarıdaki iki sayı
> *"blok seçimi üzerinden ortalamada"* sorusuna cevap verir. Ama blok boyutunu
> kontrol **etmeyen** bir uygulayıcı tek, keyfi bir konfigürasyonda koşar ve onun
> sorusu farklıdır: *"rastgele bir blok noktasında `act` seçersem ne olur?"* Aynı 120
> koşumdan, 60 eşleşmiş hücre:
>
> | Soru | Sayı | Kanıt profili |
> |---|---|---|
> | Blok seçimi üzerinden **ortalamada** hangisi daha iyi? | **+0.107** CI [+0.075, +0.139] | p = 0.0005, **12/12 tohum**, LOO temiz |
> | **Tek, keyfi** bir blok noktasında `act` kazanır mı? | **49/60 hücre = %82** | medyan **+0.098**, en kötü **−0.140**, en iyi +0.386, beraberlik 0 |
>
> Offset kırılımı: −4: 8/12 · −2: 9/12 · 0: 11/12 · +2: 9/12 · +4: 12/12 — yani
> kayıplar bir offset'e kümelenmiyor, **küçültme yönünde** (−4/−2) biraz yoğunlaşıyor.
> ⚠ **%82 bir ORANDIR, bir test değildir ve öyle raporlanmaz:** 60 hücre bağımsız
> değil (her tohum beşini paylaşıyor ve aynı tohum-içi uçurum yapısını taşıyor), bu
> yüzden üzerine p kurulamaz. Çıkarım hâlâ tohum düzeyindeki eşleşmiş CI'dan gelir;
> hücre oranı **uygulayıcı için** bir betimleyicidir. İkisi birbirinin yerine geçmez:
> biri *"ortalamada ne kazanırım"*, diğeri *"tek denemede ne riske girerim"*.
>
> **Eski notun statüsü.** *"+0.120 gürültü mertebesinde"* uyarısının **sonucu** ayakta
> (eşleşmiş yayılım 0.205 > etki 0.107) ama **gerekçesi yanlıştı** (eşleşmiş kontrastı
> eşleşmemiş yayılımla kıyaslıyordu). Notlar **silinmedi**, gerekçeleri düzeltildi ve
> yanına ölçülmüş sayı yazıldı. ⚠ Doğru gerekçe daha da güçlü bir uyarı üretiyor:
> gürültü tahmini artık **ölçülmüş** (0.205), tahmin edilmiş değil.
>
> **G1/G2 kapıları:** offset 0, R2'nin `r2_crit_act.jsonl` / `r2_crit_magk.jsonl`
> kayıtlarını **12/12 tohumda birebir** üretti ✓ · bütçe yayılımı 1.0015 ✓ ·
> havuz yayılımı 1.0000 ✓ · karar okuması max 0 ✓ (kör takvim).
>
> ~~⚠ **H4 (ön-kayıtta yazılı sınır):** tarama tohum **0–11**'de, yani R2'nin **keşif**
> yarısında koşuldu. Doğrulama tohumlarının (12–23) blok duyarlılığı **açık iş**
> olarak kalır ve `+0.120`'nin (n = 24) tamamı taranmış değildir; taranan `+0.109`
> (n = 12) yarısıdır.~~
> ✅ **H4 KAPANDI (T3, 2026-07-29)** — aşağıdaki bölüme bakınız.

#### T3 — S2'nin DOĞRULAMA yarısı (tohum 12–23): tarama TUTTU, açık iş kapandı

> **Spec `77cd9bf`'da sabit; hiçbir parametre değiştirilmedi** — yalnız tohum listesi
> ve `--ref` (doğrulama yarısının kayıtlı referansı `r2b_act_new.jsonl` /
> `r2b_magk_new.jsonl`). 12 tohum × 5 blok noktası × 2 kriter = **120 koşum**.
> ⚠ Not: T görev promptu bunu *"60 koşum"* diye yazıyordu; 60 olan **nokta** sayısıdır,
> koşum sayısı nokta başına iki kriterle **120**'dir (S2'nin keşif yarısıyla aynı).
> Log: `benchmarks/s2_validation.log` · birleşik: `s2_combined.log`.
>
> **G1/G2 kapıları (doğrulama yarısı):** offset 0, R2b'nin `r2b_*_new.jsonl`
> kayıtlarını **12/12 tohumda birebir** üretti ✓ · bütçe yayılımı 1.0015 ✓ · havuz
> 1.0000 ✓ · karar okuması max 0 ✓ (kör takvim).
>
> | | keşif (0–11) | **doğrulama (12–23)** | **birleşik n = 24** |
> |---|---|---|---|
> | tek-noktalı (offset 0) | +0.109 [+0.063, +0.161] 11/12 | **+0.132 [+0.093, +0.173]** 12/12 | **+0.120 [+0.089, +0.153]** 23/24 |
> | **blok-ortalamalı (5 nokta)** | **+0.107 [+0.075, +0.139]** 12/12 | **+0.101 [+0.075, +0.124]** 12/12 | **+0.104 [+0.083, +0.124]** **24/24** |
> | eşleşmiş yayılım (medyan) | 0.205 | **0.191** | **0.199** |
> | tek-kollu: `act` / `magk` | 0.115 / 0.199 | 0.121 / 0.174 | 0.116 / 0.188 |
> | **iptal oranı** | **0.77×** | **0.77×** | **0.76×** |
> | hücre düzeyi `act > magk` | 49/60 (%82) | **54/60 (%90)** | **103/120 (%86)** |
> | en kötü hücre | −0.140 | −0.163 | −0.163 |
> | ≥1 offset'te negatif olan tohum | 6/12 | 5/12 | 11/24 |
>
> ✅ **TARAMA TUTTU — üç bağımsız düzeyde.** (a) Karar satırı: blok-ortalamalı fark
> doğrulama yarısında da 0-dışı ve **12/12 tohum pozitif**; birleşikte **24/24**,
> LOO aralığı [+0.100, +0.107] (hiçbir tohum çevirmiyor). (b) **İptal olmaması
> tekrarlandı:** S2'nin en şaşırtıcı bulgusu — eşleşmenin gürültüyü *azaltmak yerine
> artırması* — bağımsız tohumlarda **aynı oranla** (0.77×) çıktı; yani bu bir
> keşif-yarısı artefaktı **değil**. (c) σ_konfig/σ_tohum oranı yine 3× mertebesinde
> (varyansın **%90'ı** konfigürasyon).
>
> ⇒ **`+0.120`'nin (n = 24) tamamı artık blok ekseninde taranmıştır** ve S2'nin bıraktığı
> açık iş **kapandı**. Birincil ifade n = 24'e genişletildi: *blok noktaları üzerinden
> ortalanmış fark* **+0.104** CI [+0.083, +0.124], p < 0.0001, **24/24 tohum**, LOO temiz.
>
> ⚠ **Ama iddia GENİŞLEMİYOR — üç sınır aynen duruyor:**
> 1. Eşleşmiş yayılım (**0.199**) hâlâ etkiden (**0.104**) **büyük** → tek bir blok
>    noktasında işaretin güvenilir olmadığı ifadesi **ayakta**; 24 tohumun **11'inde**
>    en az bir offset'te negatif, en kötüsü **−0.163** (keşif yarısının −0.140'ından
>    daha kötü).
> 2. Blok-ortalamalı nokta tahmini **düşüyor** (+0.107 → +0.104, doğrulama yarısında
>    +0.101). CI'ın daralması *kanıt güçlendi* diye okunamaz (σ_k² → σ_k²/k); okunacak
>    şey nokta tahmini ve işaret tutarlılığıdır — ikisi de sağlam ama **büyümedi**.
> 3. Bu, NOW-A'i literatürden **ayırmaz** (R2 sınır 2) ve **budamamak hâlâ ikisinden
>    de iyi** (R2 sınır 3). Ölçülen şey *"iki yayınlanmış kriter arasındaki seçim bu
>    arenada önemli"*dir.
>
> Üret: `cd benchmarks && python run_s2_criterion_sens.py 12 13 14 15 16 17 18 19 20 21
> 22 23 --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau
> --fixed-budget 44000 --pool-match --grow-passes 1 --search-strategy s5_blind_fixed
> --blind-blocks 80,112,64,48,48 --ref act=r2b_act_new.jsonl,magk=r2b_magk_new.jsonl
> --json s2_validation.jsonl --out s2_validation.log` · birleşik:
> `cat s2_criterion_sens.jsonl s2_validation.jsonl > s2_combined.jsonl && python
> run_s2_criterion_sens.py --aggregate s2_combined.jsonl --out s2_combined.log`
>
> Üret: `cd benchmarks && python run_s2_criterion_sens.py 0 1 2 3 4 5 6 7 8 9 10 11
> --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau
> --fixed-budget 44000 --pool-match --grow-passes 1 --search-strategy s5_blind_fixed
> --blind-blocks 80,112,64,48,48 --ref act=r2_crit_act.jsonl,magk=r2_crit_magk.jsonl
> --json s2_criterion_sens.jsonl --out s2_criterion_sens.log`

**Wilcoxon uyarısı (her yerde geçerli):** n = 6 eşleşmiş çiftte ulaşılabilir **en
küçük** iki-yönlü p **0.031**'dir. Yani `p = 0.031` "çok anlamlı" demek değil,
"**6/6 tohum aynı yönde**" demektir — testin tabanıdır, daha anlamlı olamaz.
`benchmarks/stats.py` bunu `min_two_sided_p` alanında zaten döndürüyor; raporlarda
p yerine "n/n tohum aynı yönde + eşleşmiş CI" tercih edin.

### C2 — Ölçülmüş enerji (`energy.py`)

SynOps × pJ, gerçek spike sayımından (tahmin değil). **Uçtan uca koşuldu**
(2026-07-25, `benchmarks/energy_full.log`; eğitilmiş SNN: 500 nöron, T=20,
test ACC = **0.930**, ölçülen 115.873 SynOps/örnek = 104.29 nJ):

- NOW-A-SNN, **FP32** statik MLP'ye karşı **14.0× az enerji** *(ama aşağıdaki
  iso-accuracy satırını okumadan bu sayıyı kullanmayın)*
- Apoptoz 500→250 nöronda **%50 çıkarım-enerjisi tasarrufu** (115.873 → 57.686 SynOps)
- TTFS kodlama, Poisson'a karşı **5.9×** (99.61 nJ vs 585.41 nJ)

![enerji](../figures/fig2_energy.png)

> #### ⚠ "14×" hangi varsayımdan geliyor — ÖLÇÜLMÜŞ kesinlik matrisi (2026-07)
>
> Eski tek sayı **FP32 SNN'i FP32 MLP'ye** karşı ölçüyordu. Bu SNN literatürünün
> geleneğidir ama **sahada konuşlanan hiçbir edge ANN'i FP32 koşmaz** — int8
> fiilen varsayılandır. 45 nm'de (Horowitz 2014) int8 MAC 0.23 pJ, FP32 MAC 4.6 pJ.
> Ayrıca tutarlılık gerekir: ANN'i kuantize ediyorsak SNN'i de kuantize etmeliyiz.
>
> Aşağıdaki oranlar artık **gerçek SynOps sayımıyla uçtan uca ölçülmüştür**
> (eski sürümde bu satırlar `tests/test_energy.py`'den gelen *op-başına* oranlardı:
> 5.11× / 0.26× / 7.67×):
>
> | SNN kesinliği | MLP kesinliği | SNN enerji | MLP enerji | **ölçülen oran** | not |
> |---|---|---|---|---|---|
> | FP32 | FP32 | 104.29 nJ | 1.46 µJ | **14.0×** | eski manşetin geldiği yer (literatür geleneği) |
> | FP32 | **int8** | 104.29 nJ | 73.05 nJ | **0.7×** | **sahadaki gerçek rakip — SNN avantajı YOK** |
> | int8 | int8 | 3.48 nJ | 73.05 nJ | **21.0×** | tutarlı/adil; oran geri gelir |
>
> **İkinci kusur — iso-accuracy değildi (artık ÖLÇÜLDÜ):** %93.0 yapan SNN, ~%95.3
> yapan 400-gizli MLP'ye karşı ölçülüyordu. Bu bir Pareto noktası karşılaştırması
> değil. `energy.py (1d)` MLP'yi küçültüp SNN'in doğruluğuna indiriyor:
>
> | MLP gizli h | ACC | MAC | FP32 enerji | int8 enerji |
> |---|---|---|---|---|
> | 8 | 0.889 | 6.352 | 29.22 nJ | 1.46 nJ |
> | 16 | 0.918 | 12.704 | 58.44 nJ | 2.92 nJ |
> | **32** | **0.932** | 25.408 | **116.88 nJ** | **5.84 nJ** | ← SNN'in 0.930'unu **ilk geçen** h |
> | 64 | 0.937 | 50.816 | 233.75 nJ | 11.69 nJ |
> | 400 | 0.953 | 317.600 | 1.46 µJ | 73.05 nJ |
>
> **ISO-ACCURACY'DE KALAN (bu turun en önemli sayısı):** h = **32** (ACC 0.932 ≥ SNN
> 0.930) noktasında oran **FP32-vs-FP32 için 14.0× → 1.12×**'e düşüyor;
> int8-MLP vs FP32-SNN **0.06×**; tutarlı int8-vs-int8 **1.68×**.
> Yani **statik MNIST'te enerji avantajı pratikte yoktur** — aynı doğruluğu veren
> küçük MLP zaten çok ucuzdur. Manşetteki 14×'in neredeyse tamamı, SNN'i kendinden
> ~7 kat büyük bir MLP ile kıyaslamaktan geliyordu.
>
> **Üçüncü kusur — bellek trafiği hiç sayılmıyordu (artık taranıyor).** Aritmetik
> genelde toplam enerjinin küçük parçasıdır; ağırlık/durum trafiği baskındır (45 nm'de
> 32-bit SRAM okuma ≈ 5 pJ, int8 MAC'ten ~20× pahalı). Yoğun ANN ağırlığı tile/batch
> içinde çok kez yeniden kullanır; olay-tetikli SNN seyrek eriştiği için daha az.
> `energy.py (1c)` yeniden-kullanım (R) taraması — ölçülen:
>
> | R_snn | R_ann | SNN toplam | MLP toplam | oran |
> |---|---|---|---|---|
> | 1 | 1 | 148.32 nJ | 470.05 nJ | 3.17× |
> | 1 | 16 | 148.32 nJ | 97.86 nJ | **0.66×** |
> | 1 | 64 | 148.32 nJ | 79.25 nJ | **0.53×** |
> | 4 | 64 | 39.69 nJ | 79.25 nJ | 2.00× |
>
> Bellek dahil edilince avantaj yeniden-kullanım oranına **çok** duyarlı ve gerçekçi
> ANN yeniden-kullanımında (R_ann ≥ 16) **tersine dönüyor**. Bu bir tahmindir
> (silikon ölçümü değil); gösterdiği şey "aritmetik-only" sayının bir **üst sınır**
> olduğu ve tek başına raporlanmaması gerektiğidir.
>
> **Dürüst ifade (ölçüme göre güncellendi):** *"eşdeğer topolojide FP32 yoğun ağa
> karşı 14.0× SynOps-enerji avantajı; ama **iso-accuracy'de bu 1.12×'e** (tutarlı
> int8'de 1.68×) düşüyor ve gerçekçi ANN bellek-yeniden-kullanımında tersine
> dönüyor (0.53–0.66×); on-silicon ölçüm yok."* Statik MNIST'te aynı doğruluğu veren
> küçük MLP zaten ucuzdur — SNN'in enerji argümanı **statik görüntüde durmuyor**,
> **olay-tetikli/seyrek zamansal girdide** durur: orada yoğun ANN'in MAC sayısı T ile
> çarpılırken SynOps seyrek kalır. Bu, C2'nin kapsamını daraltan ölçülmüş bir
> sonuçtur; enerji iddiası bundan sonra yalnız event/zamansal arenada kurulmalıdır.
>
> **Bağımsız kalan:** apoptozun SynOps'u yarıya indirmesi (%50) baseline seçiminden
> ve bellek varsayımından bağımsızdır — o sağlam.
>
> Muhasebe `tests/test_energy.py` ile çivilendi (sabitler, formüller, lineerlik,
> bellek baskınlığı) — sabitler değişirse test kırılır, doküman sessizce yanlışa düşmez.

### T7 — GPU backend (`snn_gpu.py`)

Backend-agnostik çekirdek: CuPy varsa GPU, yoksa NumPy — numpy-fallback CPU
çekirdeğiyle **birebir eşdeğer** doğrulandı. İki-geçişli e-prop matmul-ağırlıklı
olduğundan GPU'ya neredeyse bire bir taşınır (~1 s/epoch vs CPU 9 s).
Kurulum: `cupy-cuda13x[ctk]`.

### Gerçek event-veri — dürüst taban

Sahayı statik MNIST'ten SNN'in doğal olduğu event/zamansal arenaya taşıdık.

![taban](../figures/fig3_baseline.png)

- **SHD (konuşma):** e-prop ~0.30 tavanında (rate-MLP 0.50). Konuşmacı-holdout
  genellemesi + ince zamanlama e-prop'un kredi-ataması sınırını zorluyor. Dürüst negatif.
- **DVS128-Gesture:** e-prop ~0.53, **overfitting yok** (train≈test) — SHD tavanı büyük
  ölçüde SHD-özgüymüş, event-vision daha uygun arena. Yine de basit yöntemlerin
  (~0.7–0.9) altında.
- **SSM-BPTT denemesi** (`ssm_snn.py`, *dürüst negatif*): tam BPTT + öğrenilebilir decay,
  kontrollü görevde 1.0 ama DVS'de e-prop'tan **kötü** (~0.35, kararsız) — uzun spiking
  dizide naif BPTT kırılgan. Bu negatif, hakiki spiking-SSM (ssm2) rotasına yol açtı.
- **Spiking state-space taban (ssm2, M3 gate — çözüm):** e-prop tavanı aşıldı —
  **SHD 0.30 → 0.774, DVS128 0.53 → 0.750** (512 nöron, L=2, 40 ep, GPU). Her iki arena
  da güçlü SNN bandında (~0.7–0.9). Taban öğrenici artık darboğaz değil.
  ⚠ Bedeli: bu yol **BPTT'siz değildir** — aşağıdaki netlik notuna bakın.

> #### ⚖️ NETLİK NOTU — iki öğrenme yolu, tek gerilim (K2, 2026-07-27)
>
> Bu, projenin **gerçek araştırma boşluğunun adıdır** ve dokümanlarda üç yerde yanlış
> yazılmıştı (`BENCHMARKS.md`, `docs/PREPRINT_DRAFT.md`, `technical overview docs`
> ssm2'yi "BPTT'siz / yerel taban" diye tanıtıyordu; K2'de düzeltildi).
>
> | Yol | Gradyanın zamansal kapsamı | Bellek | Online? | En iyi sonuç |
> |---|---|---|---|---|
> | `eprop.py` (two-pass e-prop) | uygunluk izi + tek-geçiş broadcast — **zamanda geriye sarma YOK** | O(1) | ✅ evet | SHD **0.30** (tavan) |
> | `spiking_ssm2.py` (diagonal-lineer adjoint) | `g_t = dH_t + a·g_{t+1}` → **T'nin TAMAMINA** yayılan ters-zaman adjoint'i | O(T) cache | ❌ hayır | SHD **0.756** (temiz protokol), DVS **0.750** |
>
> **`eprop.py` gerçekten BPTT'sizdir ama SHD'de 0.30'da tavan yapar; `spiking_ssm2.py`
> rekabetçidir ama tam-dizi ters-mod gradyan kullanır. Şu an "rekabetçi doğruluk" ile
> "BPTT yok" AYNI ANDA kurulamıyor** — projenin açık araştırma problemi tam olarak budur.
>
> Bu bir başarısızlık değil, bir **konum**: ssm2'nin global gradyanı BPTT'nin dertlerini
> miras almaz (Jacobian tam `diag(a)`, `a∈(0,1)` → sınırlı; O(log T) paralel-tarama), ama
> **"yerel" ya da "online" DEĞİLDİR**. Ayrıca karıştırılmamalı: **yapısal plastisitenin**
> (grow/apoptoz) yerellik sertifikası bundan **bağımsızdır** ve zayıflatılmamıştır
> (`test_locality_certificate.py`, maxΔ = 0) — gradyan zamanda global olsa da kanallar
> arasında sızmıyor. Tam çerçeve: **`docs/locality_claim.md`** (yerellik spektrumu).
>
> Doğru cümle: *"Yol 2 (spiking-SSM) bilinçli olarak global gradyan kullanır — diagonal
> recurrence sayesinde her zaman kararlı ve ucuz (O(log T)), ama 'yerel' değildir."*
> Yasak cümle: *"NOW-A rekabetçi doğruluğa BPTT'siz ulaşıyor."*

**v4 stratejik sonucu:** temiz kanıt = moat (C3) + enerji (C2); e-prop tabanının
event-benchmark tavanı **ssm2 tabanıyla aşıldı**. Konumlandırma: *"edge için
kendini-boyutlandıran, enerji-verimli sürekli öğrenici"* — mekanizma kimlik.

---

## Bölüm 4 — Ek turlar

### Bağımsız arena — Split-CIFAR-10 (`benchmarks/continual_cifar.py`, 3 seed)

BWT/FWT/drift CIFAR'da tekrarlandı. **FWT deseni geçerli** (NOW-A +0.000 vs MLP −0.100 —
mimariye içkin); zor arenada NOW-A MLP'yi hafif geçiyor (0.187 vs 0.175).
**Mekanizma MNIST'e özgü değil.**

### Track C — sürekli-öğrenme metrikleri (`benchmarks/continual_metrics.py`)

Split-MNIST class-IL'de tam R[i][j] doğruluk matrisinden BWT/FWT/unutma
(Lopez-Paz & Ranzato) + geri-drift toparlanma. 3 seed: NOW-A **FWT = +0.000 vs
MLP+ER −0.136** — grow-protect ileri-girişimi önlüyor.

### Track C — event-gürültü dayanıklılığı (`benchmarks/robustness_noise.py`)

**Asimetrik dayanıklılık** (dürüst bulgu):

| Perturbasyon | SHD (seyrek) | DVS (yoğun) |
|---|---|---|
| Düşürülen event | p0.5 → %79 (dayanıklı) | dayanıklı |
| Eklenen sahte spike | p0.02 → %22 (**kırılgan**) | p0.2 → %81 (dayanıklı) |

**Asimetri girdi-yoğunluğuna bağlı;** "rate-SNN additife kırılgan" SHD'ye özgüymüş,
evrensel değil. Yoğun DVS için `in_scale` eklendi (LIF doygunluğunu önler).

### Track E — nöromorfik donanım tahmini (`benchmarks/hardware_estimate.py`)

Ölçülü SynOps → Loihi 2 / Akida enerji + gecikme tahmini (per-SOP + çekirdek/mesh/
barrier; **aralıklı, silikon-değil**). Apoptozun %50 SynOps-azaltması donanımda da
~%50 enerji; ağlar tek çekirdeğe sığar (mesh-jitter yok).

### Track E-1 — inter-blok enerji-seyrekleştirme (`benchmarks/energy_sparsify.py`)

Post-LN `u`'ya top-k gate → bloklar-arası yoğun projeksiyonu seyrekleştir.
**Her iki arenada inter-blok enerji −%75 @ doğruluğun ~%97'si.** SHD (seyrek) post-hoc
çöküyor → **STE eğitim-anı gate kurtarıyor** (0.685); DVS (yoğun) post-hoc **zaten
çalışıyor** (0.633). Dataset-bağımlı ama çözüldü.

### E2 — replay'siz yapısal izolasyon (bölge-routing)

Sürekli öğrenmeyi replay tamponuyla değil **yapısal izolasyonla** çözme hattı.
Bit-düzeyi izolasyon sertifikayla kanıtlı (`test_locality_certificate.py`,
`test_grow_er_isolation.py` — ikincisi gerçek bir bug'ı da belgeler: Adam momentumu
sıfırlanmazsa donmuş satırlar kayar, maxΔ = 1.78e-02 → düzeltildi, artık maxΔ = 0).

---

## Dürüst kapsam & sınırlar

Herhangi bir sayıyı ciddiye almadan önce bunu oku.

- **Statik görevde MLP'yi geçmiyoruz.** Tam MNIST'te %92.8 (MLP ~%98); Split-MNIST
  class-IL'de NOW-A en iyi 0.789, MLP+ER 0.889. NOW-A'in yeri statik-görüntü değil.
- **"Sıfır unutma" zor ayarda geçersiz.** Tek-head class-IL'de saf grow-protect çöküyor
  (0.18); replay/apoptoz gerekiyor. Bunu artık *biliyoruz* ve söylüyoruz.
- **B1 latent replay büyümeyle çelişiyor** — nörogenez ile latent replay aynı anda
  kullanılamıyor; bu bir tasarım kısıtı.
- **✅ Yayınlanmış bir baseline'a PROTOKOL EŞİTLENMESİ YAPILDI (2026-07-25, SHD).**
  Referans: Cramer, Stradmann, Schemmel, Zenke, *The Heidelberg spiking datasets…*
  ([arXiv:1910.07407](https://arxiv.org/abs/1910.07407); IEEE TNNLS 2020). Sayılar
  makalenin kendi PDF'inden okundu. Bölme **resmi** `shd_train.h5`/`shd_test.h5`
  (konuşmacı-holdout: 4 ve 5 numaralı konuşmacılar yalnız test'te); yüklenen veri
  makaledekiyle birebir: **8156 train / 2264 test, 20 sınıf, 700 kanal**.

  | Yöntem | SHD test ACC | Kaynak |
  |---|---|---|
  | lineer SVM (spike-sayımı) | ~0.55 | Cramer 2020 |
  | RBF SVM (spike-sayımı) | ~0.60 | Cramer 2020 |
  | **RSNN — makalenin ana SNN tabanı** | **0.714 ± 0.019** | Cramer 2020 |
  | **NOW-A ssm2 (temiz protokol)** | **0.756** | `shd_published_protocol.py` |
  | RSNN best-effort (1024 nöron + aug) | 0.832 ± 0.013 | Cramer 2020 |
  | LSTM (zamansal histogram, spiking değil) | 0.857 ± 0.014 | Cramer 2020 |

  **Kurulabilen cümle:** *"Cramer ve ark.'nın protokolünde, aynı resmi bölme ve
  aynı test kümesinde, onların ana RSNN tabanı 0.714; biz 0.756 alıyoruz."*
  Best-effort RSNN (0.832) ve LSTM (0.857) hâlâ **üstümüzde** — over-claim yok.

  🔴 **BU KOŞUM SIRASINDA BULUNAN METODOLOJİ HATASI (önemli).** Dokümanlardaki
  **SHD 0.774** sayısı `train_shd_gpu.train_once`'tan geliyor ve o fonksiyon
  `best = max(best, te)` yapıyor — yani **epoch seçimi TEST kümesinde**. Test
  kümesini doğrulama kümesi gibi kullanmak sonucu **iyimser yönde yanlı** kılar
  ve Cramer'ın sayılarıyla **kıyaslanamaz** hale getirir. Bu, deponun 2026-07'de
  bütçe confound'unda öğrendiği hata ailesinin aynısıdır: iki sayı farklı
  protokolden geliyordu.
  Temiz protokol (train'den %10 sınıf-dengeli validation, epoch seçimi **yalnız**
  validation'da, test seçimde hiç kullanılmıyor) uygulandığında:
  **seçilen epoch 34 → test 0.756**; aynı koşumda eski yanlı yol **0.792**
  verirdi, yani **+0.035 iyimser yanlılık** ölçüldü.
  ⚠ 0.774 silinmedi — eski protokolün sayısı olarak kayıtta duruyor; kıyaslanabilir
  olan 0.756'dır.

  **Kalan protokol farkları (dürüstçe):** (a) girdi 100 zaman-adımına binleniyor,
  (b) hiperparametreler bizim aramamızdan, (c) **tek tohum** — Cramer çok-tohum
  ortalama±std veriyor. Bunlar kapatılmadan "yendik" denmez.
  Üret: `SHD_DIR=<veri> NOWA_MODEL=ssm2 python benchmarks/shd_published_protocol.py`

- **✅ Bağımsız doğrulama (Avalanche) YAPILDI (2026-07-25).** Avalanche 0.6.0'ın
  **kendi** Split-MNIST class-IL benchmark'ı ve **kendi** metrikleriyle
  (`Top1_Acc_Stream`, `StreamForgetting`); 5 deneyim × 2 sınıf, tek head, test'te
  görev etiketi yok. Ham log `benchmarks/avalanche_splitmnist.log`:

  | Yöntem | Model | Final ACC | Forgetting |
  |---|---|---|---|
  | GEM | MLP-256 | **0.9205** | 0.0822 |
  | Replay (ER) | MLP-256 | 0.9009 | 0.1055 |
  | DER++ | MLP-256 | 0.8993 | 0.0993 |
  | **NOW-A (self-sizing SNN)** | SNN-500 | **0.8184** | 0.1814 |
  | LwF | MLP-256 | 0.1971 | 0.9942 |
  | Naive (kontrol) | MLP-256 | 0.1967 | 0.9939 |
  | EWC | MLP-256 | 0.1967 | 0.9942 |

  **Dürüst okuma:** NOW-A **replay-tabanlı bandın içinde** (0.818), ama
  GEM/ER/DER++'ın (0.90–0.92) **altında** — yani *kaybettik ve yayınlıyoruz*
  (yol haritası F1.1 bunu şart koşuyordu). Salt-düzenlileştirme yöntemleri
  (EWC, LwF) tek-head class-IL'de Naive ile birlikte ~0.20'ye çöküyor; bu
  literatürde bilinen bir sonuçtur ve NOW-A'in onların çok üstünde olması
  **replay + yapısal büyümenin** gerçekten iş yaptığını bağımsız bir hakemin
  hattında gösterir. Sonuç kendi harness'ımızdaki 0.771–0.789 ile de tutarlı.

  ⚠ **Bu bir SİSTEM karşılaştırmasıdır, izole strateji karşılaştırması değil:**
  baseline'lar MLP-256 üstünde torch autograd ile öğreniyor, NOW-A spiking +
  yerel e-prop kullanıyor; mimari de farklı. Ayrıca **bütçe eşleşmesi bu tabloda
  garanti edilmiş DEĞİL** — Avalanche stratejilerinin replay örnekleri bizim
  sayacımızdan geçmiyor (NOW-A: 322.248 örnek). Bu yüzden tablo bir *üstünlük*
  iddiasına dayanak yapılamaz; amacı "kendi harness'ınızda ölçmüşsünüz"
  itirazını kapatmaktır.

  🔎 **Yol boyunca bulunan adaptör bug'ı (kayda değer):** ilk koşumda NOW-A
  **0.181** (forgetting 0.97) ile Naive seviyesine çöktü — kendi harness'ımızın
  0.771'iyle çelişiyordu. Sebep NOW-A değil adaptördü: (a) `w_in_gain` varsayılan
  1.0 kalmıştı (reçete 5.0 istiyor), (b) replay örnekleri **aynı batch'te
  `n_frozen` ile** koşuluyordu — oysa doğrulanmış reçete replay'i **ayrı bir
  adımda `n_frozen=0`** ve düşük lr ile koşar, ki donmuş eski devre
  tazelenebilsin. Donmuş replay = onarılamayan eski bölge = felaket unutma.
  Adaptör `run_split_mnist.run_snn_hybrid`'in A2 reçetesine birebir hizalandı.
  **Ders:** bir dış framework'te "yöntemimiz kötü çıktı" sonucu, yöntem hakkında
  değil çoğu zaman adaptör hakkındadır; kendi harness'ımızla tutarsızlık
  görüldüğünde önce adaptörden şüphelenilmeli.
- **On-hardware enerji ölçümü yok.** C2 SynOps×pJ modeli (45 nm referans), Track E
  tahmini aralıklı ve silikon-değil.
- **Güçlü öğrenici açık araştırma problemi.** ssm2 tabanı bandı yükseltti
  (SHD 0.774 / DVS 0.750) ama hakiki spiking-SSM hâlâ açık. e-prop rakamları
  (SHD 0.30 / DVS 0.53) yerel-kuralın belgeli tavanı olarak kalıyor.
- **🔴 Moat (C3) doğruluk üstünlüğü olarak GERİ ÇEKİLDİ.** İlk sonuç kontrolsüz
  bir eğitim-bütçesi confound'undan geliyordu (adaptive 2.03× fazla gradyan adımı).
  Bütçe eşitlendiğinde sabit-kapasiteli baseline'lar adaptive'e **denk** çıkıyor.
  Dahası `fixed_prune` ayrıştırma kontrolü, işi yapan mekanizmanın **büyüt-sonra-buda
  (B2 apoptoz)** olduğunu, talep-güdümlü non-üniform büyüme olmadığını gösteriyor.
  Ayakta kalan: (a) yetersiz provizyon gerçekten çöküyor, (b) ~193 nöronla 300/600
  nöronlu ağlara denk = **parametre verimliliği**, ~~(c) doğru kapasiteyi **önceden
  bilmeden bulmak** = hiperparametre ortadan kaldırma~~ → 🔴 **(c) GERİ ÇEKİLDİ (P2,
  2026-07-28, kör takvim, 12 tohum, ön-kayıtlı):** kapasiteyi **çalışma-zamanında karar
  alarak** bulmanın ölçülebilir değeri yok — Δ(karar veren `s4` − sabit kör takvim) =
  **+0.005 CI [−0.038, +0.052] null**, p = 0.9097, 6/12, LOO-dayanıklı. Doğru boyut
  **çevrimdışı bir kez** sabitlenebiliyor. Ayakta kalan (c) yerine: *kademeli büyütme +
  aktiviteye bağlı budama*. Detay: §C3 (P2). Gerçek olay verisinde
  (DVS128) zaten tekrarlamıyordu — artık iki arena **tutarlı**.
  ⚠ **Ek (2026-07-25):** DVS koşumu da bütçe kontrolünden geçirildi — aynı confound
  oradaydı (**3.0×**). Bütçe eşitlenmiş gerçek veride `fixed_prune` adaptive'e denk
  değil, onu **geçiyor** (Δ = **−0.052**, CI **[−0.103, −0.004]**, 0'ı dışlıyor).
  Yani non-üniform büyümenin avantajsızlığı gerçek veride sentetik arenadan **daha
  güçlü** görünüyor. Sebep varyans: adaptive 6 tohumun 2'sinde çöküyor (0.284/0.261
  vs kendi 0.39–0.44 bandı), fixed_prune ise çok kararlı (std 0.017 vs 0.062).
- **🔴 C1 "SNN gerekli" iddiası GERİ ÇEKİLDİ.** Zamanı gören non-spiking baseline'lar
  (hatta düz **lineer** sınıflandırıcı) aynı görevi 1.000 ile çözüyor. Eski kıyas
  yalnız zaman-toplamı alan bir baseline'a karşıydı; o baseline tanım gereği
  başarısız olmak zorundaydı.
- **🔴 "Tamamen yerel" iddiası DARALTILDI.** e-prop simetrik geri-besleme (B = W_out)
  kullanıyor; bu **ağırlık taşıma** (weight transport) gerektirir — donanımda global
  veri yolu demektir. Feedback alignment (sabit rastgele B) ablation'ı ölçüldü:
  son MSE 0.025 → 0.180 (**7.08× bedel**, 6/6 tohum aynı yönde, eşleşmiş CI 0'ı
  dışlıyor; `python eprop.py --ablation`). **"BPTT yok" doğru; "ağırlık taşıma yok"
  DEĞİL.**
  🟢 **F1.4 ÇÖZÜMÜ (2026-07-25) — bedel büyük ölçüde kaldırıldı.** Bedelin önemli
  bir kısmı hizalanmadan değil, **geri-besleme işaretinin atılmasından** geliyormuş.
  **Sign-symmetric** geri-besleme (B = sign(W_out)ᵀ — yalnız işaret paylaşılır,
  sinaps başına **1 bit**, 32-bit float değil) 6 **ayrık** tohumda:

  | Varyant | Taşınan bit/sinaps | Son MSE | Bedel | Eşleşmiş %95 CI (− symmetric) |
  |---|---|---|---|---|
  | symmetric (B = W_out) | 32 | 0.0274 | 1.00× | — (referans) |
  | random g=1.0 (eski varsayılan) | 0 | 0.0767 | 2.80× | [+0.0085, +0.0965] ✅ 0 dışı |
  | random g=2.0 (kazanç ayarlı) | 0 | 0.0671 | 2.45× | [+0.0053, +0.0704] ✅ 0 dışı |
  | **sign g=0.1** | **1** | **0.0390** | **1.42×** | **[−0.0001, +0.0234] ⚪ 0 içinde** |

  Yani **1-bit işaret paylaşımı simetrik geri-beslemeden istatistiksel olarak
  ayrılamıyor.** Savunulabilir ifade: *"öğrenme readout ağırlıklarının DEĞERİNE
  değil, İŞARETİNE ihtiyaç duyuyor"* — donanımda global veri yolu 32 bit yerine
  1 bit (**32× daralma**). Kazançlar ayrı tohumlarda seçildi (tohum seçmekten
  ibaret olmasın diye); ham log `benchmarks/fa_sweep.log`, script
  `benchmarks/feedback_alignment_sweep.py`.
  ⚠ **Sınır:** tek bir regresyon görevinde (sinüs-toplamı) ölçüldü; sınıflandırma
  ve gerçek event verisinde tekrarlandığı **gösterilmedi**. Ayrıca rastgele-B
  bedeli tohuma çok duyarlı (belgeli 7.08× bu tohum kümesinde 2.80×) — bu da
  tek-sayı raporlamanın neden yanıltıcı olduğunun ayrı bir örneği.
- **Enerji (C2) ölçümü sağlam ama yorumu daraltıldı** — "~14×" FP32-vs-FP32
  varsayımından gelir; sahadaki int8 ANN'e karşı avantaj kalmaz (0.7×), tutarlı
  int8-vs-int8'de geri gelir (21.0×). **İso-accuracy'de 1.12×'e düşüyor.**
  Bellek trafiği ve iso-accuracy eklendi. Apoptozun SynOps'u yarıya indirmesi
  bunlardan bağımsız ve sağlam.
- **Eşleşmiş Wilcoxon p değerleri dikkatli okunmalı.** n = 6'da ulaşılabilir en
  küçük iki-yönlü p **0.031**'dir; bu değer "çok anlamlı" değil "**6/6 tohum aynı
  yönde**" demektir. Raporlarda p yerine eşleşmiş bootstrap CI kullanın.

> Bunu gerçek araştırma yapacak olan: **standart bir benchmark'ta yayınlanmış bir
> baseline'ı yenmek/eşitlemek.** Henüz orada değiliz — ama turlar o yola en kısa adımlar.

---

## İlgili çalışma

- Bellec ve ark., *A solution to the learning dilemma for recurrent networks of spiking
  neurons* (e-prop), Nature Comms 2020.
- Kirkpatrick ve ark., *Overcoming catastrophic forgetting* (EWC), PNAS 2017.
- *Compressed Latent Replays for Lightweight CL on SNNs*, arXiv 2407.03111 (B1).
- *Dynamic Structure Development of SNNs* (DSD-SNN), arXiv 2308.04749 (B2).
- Cramer ve ark., *The Heidelberg Spiking Data Sets* (SHD/SSC), arXiv 1910.07407 (C1).
- SAFA-SNN, *Sparsity-Aware On-Device Few-Shot CIL with Fast-Adaptive SNN*, ICLR 2026
  (arXiv 2510.03648) — sabit-omurga + seyrek alt-küme; NOW-A'in runtime grow+apoptoz farkı.
- Amir ve ark., *A low power, fully event-based gesture recognition system*
  (DVS128Gesture), CVPR 2017.
- Lopez-Paz & Ranzato, *Gradient Episodic Memory* (BWT/FWT metrikleri), NeurIPS 2017.
- Spiking state-space models (SpikingSSMs, SPikE-SSM, NeuronSpark) — güçlü öğrenici için yol.
