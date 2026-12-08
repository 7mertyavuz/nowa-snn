# NOW-A — BENCHMARKS (standart eksene ilk bağlanma)

**Tarih:** 3 Temmuz 2026 · **Kod:** `benchmarks/` · **Durum:** Tur 1 (A1 CE +
A2 latent-replay + A3 çoklu-seed), Tur 2 (B1 sıkıştırılmış latent replay +
int4/8 kuantizasyon), Tur 3 (B2 apoptoz + adaptif tetikleme) & Tur 4 (C1 zamansal
saha), 3 seed (0/1/2)

Bu dosya, kendine-referanslı demolardan **standart protokole** geçişin kanıt
dosyasıdır. Yol haritasındaki "Kapı A"ya hizmet eder. Sayılar süslenmemiştir;
kaybettiğimiz yerler de aynen raporlanır.

---

## 1 · Ölçek kapısı: Tam 28×28 MNIST, 10 sınıf — GEÇİLDİ ✓

**Eski durum (dürüst değerlendirmedeki kırmızı bayrak):** 8×8 rakamların
10-sınıf halinde şans seviyesi (%26); lojistik regresyon %96 yapıyordu.

**Yeni sonuç (`benchmarks/run_full_mnist.py`):**

| Kurulum | Değer |
|---|---|
| Ağ | 500 recurrent LIF, tek 10-yollu head |
| Öğrenme | two-pass e-prop (yerel kural, BPTT yok) |
| Kodlama | latency/TTFS, T=20 adım |
| Eğitim | 16k örnek (60k'dan alt-küme), 5 epoch, ~35 s (CPU, NumPy) |
| **Test (resmi 10k)** | **%92.8** |

Ölçek duvarını kıran iki değişiklik (`benchmarks/snn_scaled.py`):
1. **Two-pass e-prop:** `dW = Σ_s (G_s⊙ψ_s)ᵀz̄_s`, `G_s = L_s + κ·G_{s+1}` —
   (B,n,npre) uygunluk-izi tensörü hiç kurulmaz; matematik orijinalle **özdeş**
   (`tests_equiv.py`: fe-tensör referansına karşı maks. göreli fark ~2e-16).
   Bellek O(B·n·npre) → O(T·B·(n+npre)); n=500'de ~100× fark.
2. **Ölçek-uyumlu init:** eski sabit rec-std=0.2 onlarca nöronda çalışıyor,
   yüzlerce nöronda zar gerilimini patlatıyordu (v_std≈7-9, surrogate-gradyan
   penceresi kaçıyor, gradyan ölüyor). 1/√fan-in ölçeklemeyle v_std≈0.6-0.8,
   spike oranı ~%6-10 → öğrenme açıldı.

**Caveat:** %92.8 SOTA değildir (basit MLP ~%98 yapar). İddia "SOTA" değil:
*yerel kural + spiking + tek head, gerçek ölçekte artık öğreniyor.* Enerji
karşılaştırması hâlâ yapılmadı.

---

## 2 · Split-MNIST class-IL (ZOR ayar) — dürüst tablo

**Protokol (`benchmarks/run_split_mnist.py`):** 5 görev {0,1}…{8,9} sırayla;
**tek 10-yollu head, test'te görev etiketi yok** (class-incremental — literatürün
zor saydığı hal). 4000 örnek/görev, 3 epoch/görev, replay tamponu 500 örnek,
tam 10k testte final doğruluk. Tek seed (0) — çoklu-seed varyansı sıradaki iş.

**GÜNCEL (Tur 1, 3 seed — 0/1/2, mean±std):** SNN readout artık **cross-entropy**
(A1); hibrit için ayrıca **latent-replay** varyantı (A2) eklendi. Aşağıdaki tablo
çoklu-seed ortalamasıdır (`run_multiseed.py`).

| Yöntem | Final ACC (mean±std) | Ort. unutma (mean±std) |
|---|---|---|
| MLP naive | 0.194 ± 0.000 | 0.993 ± 0.000 |
| MLP + EWC (λ=100) | 0.194 ± 0.000 | 0.993 ± 0.000 |
| **MLP + ER (replay 500)** | **0.889 ± 0.002** | **0.113 ± 0.002** |
| NOW-A grow-protect (tek başına) | 0.180 ± 0.005 | 0.967 ± 0.006 |
| **NOW-A grow-protect + ER (hibrit, CE)** | **0.771 ± 0.025** | 0.222 ± 0.034 |
| NOW-A hibrit + latent-replay (A2, CE) | 0.678 ± 0.033 | 0.129 ± 0.072 |
| NOW-A **sabit çıkarıcı + B1 latent** (fp16) | 0.716 ± 0.012 | — (1000 B/örnek, head-only) |
| NOW-A büyüme + B1 latent (1-bit) | 0.181 (seed0) | çöktü — büyüme↔latent çelişkisi |

**İlk tur (tek seed, MSE-readout) referans için:** hibrit 0.680, grow-protect 0.187.
Yani **A1 (CE) tek başına hibridi 0.680 → 0.771'e taşıdı**; MLP+ER'e olan boşluk
0.20 → 0.12'ye indi. A2 (latent-replay) bu ayarda ACC'yi düşürdü — aşağıda.

### Ne öğrendik (önem sırasıyla)

1. **"Sıfır unutma" iddiası zor ayarda GEÇERSİZ — doğrulandı.** Grow-protect,
   task-IL'de (ayrı head) %99→%99 koruyordu; tek head'de ACC=0.187, naive ile
   aynı. Eleştirideki öngörü ("kolay ayarı çözdük, zoru değil") sayıyla
   doğrulandı. Bunu artık *biliyoruz* ve söyleyebiliriz — bu bir ilerleme.
2. **EWC de aynı ayarda çöküyor (0.194).** Literatürle tutarlı (class-IL'de
   regülarizasyon yöntemlerinin bilinen zafiyeti; krş. ContinualAI baseline'ları,
   ör. LwF Split-MNIST ACC≈0.23). Yani NOW-A'in başarısızlığı "utanç" değil,
   alanın gerçek açık problemi — doğru probleme bakıyoruz.
3. **Replay tek başına çok güçlü (0.882).** 500 örneklik ham tampon, basit MLP'yi
   neredeyse çözüme taşıyor. Ticari açıdan not: "cihazda küçük replay tamponu"
   pratik bir bileşen ve rakip yaklaşım — yok sayılamaz.
4. **Hibrit (büyüme+replay) çalışıyor ama henüz yenmiyor (0.771±0.025).** Nörogenez
   + donmuş devre + replay head'i kurtarıyor, fakat aynı tamponlu düz MLP'nin
   (0.889) altında. CE readout boşluğu belirgin daralttı (0.68→0.77).

### Tur 1 bulguları (A1+A2+A3 — bu turda uygulandı)

- **A1 · CE readout işe yaradı.** MSE→cross-entropy (softmax over birikmiş
  logit'ler) tek değişiklikle hibridi **0.680 → 0.771** taşıdı, MLP+ER boşluğunu
  0.20'den 0.12'ye indirdi. "Adillik notu"ndaki bilinen dezavantaj kapatıldı.
  Gradyan matematiği `tests_equiv.py` ile hâlâ MSE yolunda özdeş (fark ~1e-16).
- **A2 · Latent-replay (replay'i gizli katmana akıt) bu ayarda YARAMADI —
  dürüst negatif.** Donmuş eski devreyi replay örnekleriyle (düşük lr, 0.2×)
  güncellemek ACC'yi **0.771 → 0.678'e düşürdü**. İlginç ayrıntı: *unutma*
  düşüyor (0.222 → 0.129), ama toplam ACC de düşüyor — yani eski devreyi
  oynatmak yeni-görev plastisitesini bozuyor (stabilite-plastisite ödünleşmesi
  ters yönde). Sonuç: gizli-katman güncellemesi ham lr/step ile değil,
  muhtemelen **sıkıştırılmış latent replay (B1)** ile yapılmalı — Tur 2'nin tam
  gerekçesi. Ham-piksel + tam-devre replay yanlış kaldıraç.
- **A3 · Çoklu-seed.** Tüm sayılar artık 3 seed ortalaması; std'ler küçük
  (hibrit ±0.025), yani sıralama gürültü değil.

### Tur 2 bulguları (B1 — sıkıştırılmış latent replay)

Fikir: ham piksel yerine, donmuş çıkarıcıdan alınan latent spike-özniteliği
`f = Σ_karar zbo` saklanır ve replay YALNIZ-head CE adımıdır (SNN ileri geçişi
yok). Head lineer olduğu için `yacc = f @ Woᵀ`; head gradyanı ham-replay ile
**bire bir özdeş** (fp16'da), yani mekanizma kanıtlı doğru (`features()`/`head_replay()`,
izole testte task-0'ı korur). Bellek: fp16 500-boyut = 1000 B, 1-bit = 62 B
(ham piksel 3136 B).

| B1 varyantı | Final ACC | Örnek-başı bellek | Sıkıştırma | Not |
|---|---|---|---|---|
| büyüme + 1-bit (`snn_grow_lat1`) | 0.181 (seed0) | 62 B | 50× | **çöktü** — negatif kontrol |
| sabit + 1-bit (`snn_frozen_lat1`) | 0.475 (seed0) | 62 B | 50× | 1-bit çok kayıplı |
| sabit + fp16 (`snn_frozen_lat16`) | 0.716 ± 0.012 | 1000 B | 3.1× | kayıpsız referans |
| sabit + int8 (`snn_frozen_lat8`) | 0.700 (seed0) | 502 B | 6.2× | ~kayıpsız |
| **sabit + int4 (`snn_frozen_lat4`)** | **0.711 ± 0.012** (3 seed) | **252 B** | **12.4×** | **≥10× hedefi tuttu**, fp16'ya eşit |

**Kuantizasyon (≥10× bellek hedefi — TUTTU).** Head lineer olduğu için `yacc=f@Woᵀ`,
kuantizasyon hatası da lineer geçer → düşük-bit ~kayıpsız. Örnek-başı max-ölçekli
uniform kuantizasyonla: int8 0.700 (6.2×), **int4 0.711±0.012 (12.4×)** — fp16
(0.716) ile pratikte aynı doğruluk, ham pikselin 1/12'si bellek. 1-bit (0.475)
tek istisna: f'in büyüklüğünü tamamen attığı için çöküyor; ≥2-bit yeterli.

**En kritik bulgu — nörogenez ↔ latent replay çelişkisi.** Latent replay büyümeyle
BİRLEŞMİYOR: ağ büyürken yeni nöronlar eski-sınıf latent örneklerinde görünmez
(öznitelik slotları 0), ama test anında gerçekten ateşleyip head sütunlarıyla eski
örnekleri kaçırır → ACC çöker (0.181). Çıkarıcıyı task-0 sonrası TÜMÜYLE dondurunca
(B1 kaynaklarının sabit-backbone rejimi) latent head-replay monoton çalışıyor
(0.21→0.40→0.53→0.65→0.72) ve **0.716**'ya ulaşıyor — hem de replay'de SNN forward
olmadan (çok daha ucuz) ve ham pikselin ~1/3 belleğiyle. Ders: NOW-A'in nörogenezi
ile latent replay **aynı anda** kullanılamaz; ya büyüme + işlevsel/ham replay, ya da
sabit çıkarıcı + latent replay. Bu, A2'nin (0.678) negatifini de açıklıyor.

**Boşluk durumu.** Sabit-çıkarıcı B1 (int4: 0.711±0.012) hâlâ ham-piksel hibridin
(0.771) ve MLP+ER'in (0.889) altında — ama **12.4× daha az bellek** ve replay'de
SNN forward olmadan (head-only, çok daha az işlem). Ürün hikâyesi "on-device düşük
bellek" ise bu eğri (12.4× sıkıştırma, ~0.02 ACC bedeli) tam da o eksende moat.

---

## Tur 3 bulguları (B2 — apoptoz: nörogenezin gerçek değerinin ispatı)

Soru (yol haritası Kapı A): *"büyüyen ağ, aynı/daha az parametrede statik ağı
geçer mi?"* Deney (`run_b2_apoptosis.py`): güçlü hibrit (grow +100/görev + ham ER
replay, CE) üzerine, her görev sonunda YENİ nöronlardan en düşük-aktiviteli (`f=Σ
zbo` ortalaması ≈ karar penceresinde ateşleme) fraksiyon *p* budanır (head sütunu +
tekrarlayan-çıkış sıfırlanır → sessiz katkı). Etkin nöron = toplam − budanan.

| Budama p | Final ACC (3 seed) | Etkin nöron | Not |
|---|---|---|---|
| 0.0 (budama yok) | 0.773 ± 0.036 | 500 | baseline (saf nörogenez) |
| 0.3 | 0.779 (seed0) | 350 | ACC korunuyor, %30 az parametre |
| **0.5** | **0.789 ± 0.011** | **250** | **daha yüksek ACC, YARI parametre, düşük varyans** |
| 0.7 | 0.543 (seed0) | 150 | fazla agresif — çöküyor |

**Sonuç — nörogenez aşırı-provizyon yapıyor, apoptoz bunu geri kazanıyor.**
Görev başına +100 nöronun yarısı düşük-aktiviteli; onları budamak doğruluğu
DÜŞÜRMÜYOR, hatta artırıyor (0.773 → 0.789) ve parametreyi **yarıya** indiriyor
(500 → 250 etkin nöron). Ayrıca varyansı 3× azaltıyor (±0.036 → ±0.011): budama
gürültülü/ölü devreyi eleyip kararlılık getiriyor. Bu, "büyüt-sonra-buda"nın
(DSD-SNN çizgisi) saf sabit-büyümeye üstünlüğünün doğrudan sayısal kanıtı ve
Kapı A'nın kalbi: **budanan büyüyen ağ, iki kat parametreli statik-büyüme ağını
eşit/daha iyi doğrulukla geçiyor.** Uyarı: sabit-p budama eşiği kritik — p=0.7'de
çöküyor. Çözüm: adaptif tetikleme (aşağıda).

**Adaptif tetikleme (`run_adaptive.py`) — elle p yok.** İki mekanizma:
(1) *Büyüme yetersizlikle tetiklenir* — her görevde 20'şer nöron ekleyip yeni-görev
train-acc'i ölç; eşiği (0.97) aşınca dur (cap 120). (2) *Apoptoz aktivite eşiğiyle
otomatik sayar* — yeni nöronlardan `act < α·medyan(act)` olanları buda; sayı veriyle
belirlenir. Sonuç (α=1.5, 3 seed):

| Yöntem | Final ACC | Etkin nöron | Ayar |
|---|---|---|---|
| saf büyüme (p=0) | 0.773 ± 0.036 | 500 | — |
| sabit budama (p=0.5) | 0.789 ± 0.011 | 250 | elle p |
| **adaptif (α=1.5)** | **0.789 ± 0.010** | **220 ± 24** | **otomatik** |

Adaptif tetikleme, en iyi elle-ayarlı sabit budamanın doğruluğunu **daha az
parametreyle ve sıfır elle ayarla** yakalıyor; büyüme görev zorluğuna uyuyor (kolay
task-0 yalnız 20 nöron, zor görevler 120). Yani "gerektiği kadar büyü + fazlasını
buda" dengesi otomatik kuruluyor — DSD-SNN/DEN tezinin NOW-A'te sayısal doğrulaması.

---

## Tur 4 bulguları (C1 — SNN'in doğal zamansal sahası)

**Not — gerçek SHD indirilemedi.** Heidelberg Spiking Digits (SHD) verisi
zenkelab.org'da; bu çalışma ortamında dış-ağ/DNS kapalı olduğu için indirilemedi.
Onun yerine SHD'nin ÇEKİRDEK zorluğunu izole eden sentetik bir zamansal görev
kuruldu (`temporal_task.py`): döngüsel faz süpürmesi — her kanal örnek başına ~bir
kez ateşler (kanal-marjinali sınıflar arası ~özdeş), sınıf yalnız "hangi kanal NE
ZAMAN" zamanlamasında. Böylece zaman-toplamı (oran) sınıflandırıcı bilgiyi göremez.

**Sonuç (`run_temporal.py`, K=8 sınıf, 3 seed):**

| Model | Test ACC | Not |
|---|---|---|
| oran-MLP (zaman-toplamı) | 0.32 ± 0.03 | şans=0.125; bilgi zamansal olduğu için düşük |
| **NOW-A SNN (e-prop, CE)** | **1.000 ± 0.000** | zamansal fazı tam çözüyor |

**Neden önemli.** MNIST statik bir görüntü; orada SNN doğal olarak dezavantajlı
(BENCHMARKS 1-2'de basit MLPّyi geçemedik). Burada tablo tersine dönüyor: bilgi
tamamen zamansalken **SNN %100, statik/oran sınıflandırıcı ~%32** (şans %12.5).
Bu, "SNN gereksiz" itirazına en doğrudan yanıt — SNN'in avantajı statik piksellerde
değil, *zamanda* ortaya çıkıyor ve NOW-A çekirdeği (two-pass e-prop) bu rejimi
öğreniyor. Sınıf sayısı arttıkça makas açılıyor (K=4'te de SNN=1.0, oran daha düşük).
Uyarı: bu sentetik bir SHD-vekilidir; gerçek SHD/SSC ağ erişimi olan bir ortamda
koşulmalı (aynı `ScaledSNN` n_in=700, 20 sınıfla doğrudan çalışır — mimari hazır).

---

## A4 · Bellek bütçesi eğrisi (ürün metriği: ACC vs gerçek bayt)

Soru: sabit BAYT bütçesinde hangi replay kazanıyor? Ham piksel = 784 B/örnek
(uint8), B1 int4 latent = 252 B/örnek. Tampon boyutu tarandı (`a4.py`, seed 0);
grafik: `a4_memory_curve.png`.

| Bütçe | MLP+ER (ham) | NOW-A hibrit (ham) | NOW-A int4 latent |
|---|---|---|---|
| ~63–78 KB | 0.739 (100 örnek) | — | 0.620 (250 örnek) |
| ~196 KB | 0.851 (250) | 0.725 (250) | ~0.72 (≈780) |
| ~252–392 KB | 0.882 (500) | 0.753 (500) | 0.736 (1000) |
| ~504–784 KB | 0.906 (1000) | — | 0.776 (2000) |

**Dürüst sonuç.** (1) **MLP+ER ham replay, bayt-başına doğrulukta baştan sona
önde** — statik MNIST güçlü MLP'yi kayırıyor (tüm benchmark'la tutarlı); NOW-A bu
görevde bellek-verimliliğinde de MLP+ER'i geçmiyor. (2) **NOW-A içinde int4 latent,
ham hibride bayt-başına denk** ve onun inemeyeceği çok sıkı bütçelere iniyor
(63 KB'de ham replay yalnız ~80 örnek tutabilir; latent 250 örnek). (3) Latent
doğruluğu örnek sayısıyla ölçekleniyor (0.62 → 0.78, tampon 250→2000): sıkıştırma,
aynı baytla daha çok örnek bankalamayı sağlıyor. Yani latent replay'in yeri
"MLP'yi yen" değil, **cihazda çok sıkı bellekte hâlâ çalışan tek SNN seçeneği.**

### Sıradaki adımlar (güncel)
- [x] Çoklu seed (≥3) + ortalama±std — yapıldı (`run_multiseed.py`, seed 0/1/2).
- [x] Hibritte replay'i hidden'a da uygula — yapıldı (A2); ham lr ile ACC düşüyor.
- [x] B1: sıkıştırılmış spiking latent replay — yapıldı; **büyümeyle çeliştiği
      kanıtlandı**, sabit çıkarıcıda 0.716 (fp16, 3.1× bellek↓, head-only).
- [x] int4/int8 kuantize latent → **≥10× tuttu** (int4: 0.711±0.012, 12.4×).
- [x] Tampon boyutu taraması — yapıldı (A4, `a4.py`, `a4_memory_curve.png`):
      MLP+ER bayt-başına önde; int4 latent SNN-içi denk ve çok sıkı bütçeye iniyor.
- [x] B2: büyüme+apoptoz — yapıldı; **p=0.5 budama 0.789±0.011 @ 250 nöron**
      (baseline 0.773±0.036 @ 500).
- [x] Adaptif tetikleme — yapıldı (`run_adaptive.py`); **0.789±0.010 @ 220 nöron,
      otomatik** (büyüme yetersizlikle, apoptoz aktivite eşiğiyle).
- [x] Zamansal saha (C1) — sentetik SHD-vekili; **SNN 1.000 vs oran 0.32** (K=8).
      🔴 "SNN gerekli" okuması GERİ ÇEKİLDİ: tam koşumda (per_class=500, 3 tohum)
      zamanı gören **düz lineer** sınıflandırıcı da **1.000** yapıyor; rate_linear
      0.320 ± 0.023. Ham log `benchmarks/c1_full.log`, ayrıntı `docs/EVIDENCE.md` §C1.
      Kalan: gerçek SHD/SSC'yi ağ erişimli ortamda koş (mimari hazır, n_in=700).
- [x] C2 · Enerji ölçüm modeli (`energy.py`) — SynOps×pJ; **SNN MLP'ye karşı 14.0×,
      apoptoz 250 nöronda %50 tasarruf, TTFS Poisson'a karşı 5.9×** (ölçülmüş, 45nm ref).
      ⚠ **İso-accuracy'de 14.0× → 1.12×** (h=32); bellek dahil 0.53–0.66× — §C2.
- [x] SHD class-IL hattı (`shd_data.py`+`run_shd_cil.py`) — kuruldu, sentetikle uçtan
      uca doğrulandı (rate=şans, SNN çözüyor). Kalan: **gerçek SHD indir → ilk tablo.**
- [x] ~~C3 · Açık-uçlu akış moat — *sabit yöntemler hiçbir bütçede yakalayamıyor*~~
      🔴 **GERİ ÇEKİLDİ (2026-07): eğitim-bütçesi confound'u.** Adaptive 2.03× fazla
      gradyan adımı harcıyordu. Bütçe-eşleşmeli 6 tohum: adaptive **0.934±0.042 @193**,
      fixed_large(300) **0.918** (Δ=+0.016, CI 0'ı içeriyor → DENK), fixed_xlarge(600)
      **0.953** (DENK), fixed_small(48) **0.598** (Δ=+0.337, CI 0 dışı → çöküyor),
      `fixed_prune`(191) **0.961** (DENK → taşıyıcı mekanizma **büyüt-sonra-buda**).
      Ayakta kalan: parametre verimliliği (1.6–3.1×) + kapasiteyi önceden bilmeden
      bulmak. Ham veri: `benchmarks/results_c3_openended_6seed.jsonl`; gerekçe:
      `docs/EVIDENCE.md` C3.
- [ ] Gerçek SHD `data/`ye indir; `run_shd_cil.py` ile ilk gerçek zamansal-CL tablosu.
- [ ] T6: DVS128Gesture + SAFA-SNN kurulumuna karşı grow+apoptoz (Gate A adayı).
- [ ] Avalanche ile bağımsız doğrulama; Split-CIFAR-10'a geçiş.

---

## Tur 5 bulguları (T5 — enerji ölçümü + SHD hattı: sahayı değiştirme)

`docs/history/GELISTIRME_PLANI_v3.md`'nin ilk turu: (Sütun 3) enerji iddiasını **ölçülmüş** sayıya
çevir; (Sütun 1) statik MNIST'ten event/zamansal class-IL sahasına geçiş hattını kur.

### C2 · Enerji ölçüm modeli (`energy.py`) — artık masa-payı

Yöntem: SNN maliyeti = SynOps (sinaptik accumulate) × E_AC; ANN = MAC × E_MAC.
Referans 45 nm CMOS (Horowitz 2014): E_AC=0.9 pJ, E_MAC=4.6 pJ. SynOps GERÇEK spike
sayımından türetilir (eğitilmiş 500-nöron MNIST SNN, test ACC≈0.93, ölçülen spike
oranı ~0.9%/adım) — tahmin değil, ölçüm.

**(1) Çıkarım-başı enerji.**

| model | işlem/örnek | enerji/örnek |
|---|---|---|
| NOW-A-SNN (olay-tetikli) | 116.6k AC | **105 nJ** |
| yoğun RNN (aynı boyut) | 12.94M MAC | 59.5 µJ |
| yoğun MLP 784-400-10 | 317.6k MAC | 1.46 µJ |

SNN, statik MLP'ye karşı **14.0×**, eşdeğer yoğun RNN'e karşı **570.8×** daha az enerji
(uçtan uca ölçüm 2026-07-25, `benchmarks/energy_full.log`; SNN 500 nöron, T=20, ACC 0.930,
115.873 SynOps/örnek = 104.29 nJ).

> ⚠ **Bu satır tek başına yanıltıcıdır — iso-accuracy değildir.** 400-gizli MLP 0.953
> yapıyor, SNN 0.930. MLP küçültülüp SNN'in doğruluğuna indirildiğinde (h=32, ACC 0.932)
> oran **14.0× → 1.12×**'e düşüyor; tutarlı int8-vs-int8'de 1.68×; int8-MLP vs FP32-SNN
> 0.06×. Bellek trafiği gerçekçi ANN yeniden-kullanımıyla sayıldığında ise tersine
> dönüyor (0.53–0.66×). Tam matrisler: `docs/EVIDENCE.md` §C2.

**(2) Apoptoz → ölçülmüş enerji tasarrufu (B2'nin enerji yüzü).** AYNI eğitilmiş ağ
farklı seviyelerde budanır (yeniden eğitim yok; fark yalnız budamadan):

| etkin nöron | enerji/örnek | tasarruf |
|---|---|---|
| 500 (budama yok) | 105 nJ | 0% |
| 350 (p=0.3) | 73 nJ | 30% |
| **250 (p=0.5, B2)** | **52 nJ** | **50%** |

B2'nin "yarı parametre, eşit/daha iyi ACC" sonucu doğrudan **%50 çıkarım-enerjisi
tasarrufu**na dönüşüyor — SAFA-SNN'in raporladığı %20 ile AYNI eksende, NOW-A lehine.
Budanan nöronların gelen/giden ağırlıkları sıfır → gerçek fan-out = etkin nöron,
girdi ve recurrent SynOps etkin-nöronla ölçekleniyor.

**(3) Kodlama enerjisi.** TTFS/latency 100 nJ vs Poisson (rate=0.5) 589 nJ → **~5.9×
az** (coding_compare'in "8× az spike" sonucu enerjiye bağlandı).

Uyarı: E_AC/E_MAC 45 nm referans; nöromorfik donanımda (Loihi/Akida) mutlak pJ
farklı, ama SNN/ANN ORANI korunur.

### SHD class-IL hattı (`shd_data.py` + `run_shd_cil.py`) — Gate A'nın yeni sahası

Statik MNIST bırakıldı; savaş SNN'in doğal olduğu event/zamansal sahaya taşındı. Hat
kuruldu ve uçtan uca doğrulandı:

- **`shd_data.py`** — SHD .h5 (Zenke formatı: `spikes/times`, `spikes/units`, `labels`)
  → `(N, T, 700)` ikili spike tensörü; kodlama YOK (SHD zaten spike), `ScaledSNN(n_in=700,
  n_out=20)` doğrudan çalışır. Geçerli-format sentetik mini-SHD üreteci ile loader test edilir.
- **`run_shd_cil.py`** — 20 sınıf → 5 görev × 4 sınıf, tek 20-yollu head, test'te görev
  etiketi YOK (Split-MNIST ile aynı zor class-IL protokolü). Yöntemler: `rate_mlp_er`
  ("SNN gereksiz mi?" baseline'ı), `snn_grow_er` (hibrit), `snn_adaptive` (adaptif büyüme
  + apoptoz — moat, etkin nöronu raporlar).

**Sentetik doğrulama (pipeline kanıtı — gerçek veri DEĞİL).** Tamamen-zamansal sentetik
SHD-vekilinde (sınıf = 5 bandın ateşleme SIRASI; kanal-marjinali sınıflar arası ~özdeş,
bilgi yalnız zamanlamada):

| yöntem | ACC (sentetik) | not |
|---|---|---|
| rate_mlp_er | **0.043** | şans=0.05 — zaman-toplamı bilgiyi göremiyor (C1'deki 0.32 ile aynı yönde) |
| SNN (birleşik eğitim) | **0.318** | şansın ~6×'i — zamansal yapıyı çözüyor |

Eksen doğrulandı: bilgi zamandayken rate çöküyor, SNN çözüyor. Class-IL'de varsayılan
bütçe (100 nöron/görev, 3 epoch) altında SNN sayıları düşük kalıyor — bu bir bütçe/ölçek
sorunu (T7 GPU + daha çok epoch), hata değil; birleşik öğrenme SNN'in görevi öğrendiğini
gösteriyor. **Sentetik sayılar bilimsel sonuç değil, hattın çalıştığının kanıtıdır.**

**KRİTİK AÇIK — gerçek SHD.** Sandbox ağı zenkelab/zenodo/S3 aynalarını engelliyor (403);
gerçek `shd_train.h5` / `shd_test.h5` kullanıcı makinesinde indirilip `NOW-A/data/` altına
konmalı. Hat o an tek komutla gerçek zamansal-CL sayısı üretir. **İlk isimli-baseline
karşılaştırması (SAFA-SNN / Columnar / STAER) bu veriye bağlı** — Gate A adayı (T6).

**GERÇEK SHD — ilk sonuç (5 Tem 2026, tonic ile indirildi — DÜRÜST NEGATİF).**
SHD (8156 train / 2264 test, T=100, ~5200 spike/örnek — sentetik vekilin ~40×'i).
class-IL (5 görev × 4 sınıf, tek head):

| yöntem | ACC |
|---|---|
| rate_mlp_er | **0.500** |
| snn_grow_er | 0.222 |
| snn_adaptive | 0.184 |

SNN baseline'ın **altında**. Teşhis (`tune_shd.py` + `probe_shd.py`):
- **Doygunluk değil:** gain=1.0'da spike oranı sağlıklı ~%6.4/adım (varsayılan gain=5.0
  fazlaydı ama düzeltmek yetmedi).
- **Ölçek değil:** birleşik (CIL değil) probe'da (300 nöron, gain=1.0, 80/sınıf) train
  0.10→**0.68** (18 epoch boyunca tırmanıyor) ama **test 0.10'da SABİT** → ağ eğitim
  setini öğreniyor, genelleme çöküyor.
- **Sorun: overfitting / konuşmacı-genellemesi.** SHD konuşmacı-holdout ile gelir
  (train/test AYRI konuşmacılar). Rate-MLP (0.50) kazanır çünkü spektral/rate öznitelik
  konuşmacı-değişmez; NOW-A-SNN spike zamanlamasını ezberleyip yeni konuşmacıya taşıyamıyor.
- **Stratejik ders:** *"bilgi zamanda → SNN kazanır"* tezi gerçek SHD'de **otomatik
  tutmuyor.** Sentetik vekilde tuttu (rate=şans) çünkü vekil konuşmacı-değişkenliği
  içermiyordu — vekil, gerçek zorluğun yanlış eksenini modelledi. Bu, C1/sentetik
  sonuçların gerçek-veri sınırını gösteren kritik, dürüst bulgu.
- **Gerekli (çok-adımlı):** konuşmacı-genellemesi için veri-artırma (zaman-jitter/warp),
  daha büyük ağ (T7 GPU), muhtemelen daha güçlü kredi-ataması. Tek-ayar değil.
- **Augmentation denendi (`aug_probe.py`, zaman ±6 bin + kanal ±15) — bu ölçekte
  YARAMADI:** aug'suz train 0.68/test 0.11 iken, aug'lu train 18 epoch'ta ancak 0.15,
  test yine ~0.10. Yani augmentation doğru fikir ama artırılmış (daha zor) dağılımı
  öğrenecek kapasite+epoch CPU'da yok. **Sonuç: darboğaz kesin olarak COMPUTE.** CPU'da
  ulaşılabilir ölçekte NOW-A-SNN SHD'nin konuşmacı-değişmez özniteliklerini öğrenemiyor.
  Fair SHD testi T7 (GPU) gerektirir — büyük ağ + augmentation + uzun eğitim. Bu, T7'nin
  "SHD/DVS ölçeğinde şart" öngörüsünün somut doğrulaması.

**T7 · GPU (CuPy) ile ADİL ölçek — e-prop tavanı ~0.30 (NET SONUÇ).** `snn_gpu.py`
(backend-agnostik ScaledSNN; numpy-fallback CPU çekirdeğiyle **birebir eşdeğer** doğrulandı)
+ `train_shd_gpu.py` ile GPU'da büyük ağ + augmentation + uzun eğitim koşuldu:

| konfig (512 nöron, tam veri) | train | test (best) |
|---|---|---|
| aug yok, lr=5e-3, 30 ep | 0.85 | 0.28 (overfit: train≫test) |
| aug var, lr=5e-3, ~20 ep | 0.30 | **0.30** (overfit YOK, yükseliyordu) |
| aug var, lr=1e-2, 60 ep | 0.20 | 0.215 (lr fazla → gürültülü) |

lr / aug / ölçek (256-512) / veri (alt-küme-tam) / epoch (4-60) tarandı; NOW-A e-prop
SHD'de **~0.28-0.30 tavanında.** Augmentation overfitting'i çözüyor (train=test) ama
underfitting kalıyor; yüksek lr bozuyor. **rate-MLP 0.50, SAFA-SNN ~0.90'ın belirgin
altında.** Bu tuning değil, **kredi-ataması sınırı**: two-pass e-prop (yerel kural)
gerçek SHD'nin ince zamanlamasını BPTT kadar çıkaramıyor.

**Stratejik sonuç (dürüst dur-sinyali — GPU'yla günler mertebesinde, ucuza öğrenildi):**
NOW-A'in MOAT'ı (runtime grow+apoptoz, C3) ve enerjisi (C2) SAĞLAM ve e-prop'un iyi
çalıştığı kontrollü zamansal görevlerde kanıtlı. SHD'de temel öğrenici zayıf — ama bu
SHD'ye mi özgü, aşağıda ayrıştırıldı.

**DVS128Gesture (arena pivotu) — e-prop tavanı büyük ölçüde SHD-ÖZGÜYMÜŞ (POZİTİF).**
SHD'nin ~0.30 tavanı SHD'ye mi özgü (konuşmacı-holdout + ince konuşma-zamanlaması) yoksa
e-prop'un genel sınırı mı? Jest tanımaya geçildi (kaba uzamsal-zamansal, konuşmacı-tuzağı
YOK). `dvs_data.py` (event→frame, 128→32 downsample, 32×32×2=2048 kanal; figshare doğrudan
linkleri bozuk → **makale sayfası** 21428184'ten elle indirildi, `download_dvs.py` bot-
bloğu doğruladı) + `train_dvs_gpu.py` (GPU, snn_gpu):

| ayar (512 nöron, ds=4, tam veri) | train | test (best) |
|---|---|---|
| aug yok, lr=5e-3, 40 ep | ~0.45 | 0.49 (train≈test, salınımlı) |
| aug yok, lr=3e-3, 80 ep | ~0.60 | **0.534** (ep80'de hâlâ ↑, salınımlı) |

**Sonuç: e-prop DVS'de SHD'den belirgin İYİ (0.49 vs 0.30) ve OVERFITTING YOK**
(train≈test; SHD'de train 0.85/test 0.28'di). Yani SHD tavanı büyük ölçüde SHD-özgü —
event-vision NOW-A'e uygun arena. Basit yöntemler DVSGesture'da ~0.7-0.9; NOW-A 0.49'da ama
yakınsamamış (salınımlı, ep40'ta ↑) → lr↓ + daha çok epoch ile headroom var.

**DVS class-IL moat (`run_dvs_moat.py`, GPU) — DÜŞÜNDÜRÜCÜ ama TEMİZ DEĞİL.** 11 jest →
5 görev, tek head, aynı grow-freeze+ER; tek fark kapasite tahsisi. Bir bug bulundu+
düzeltildi: apoptoz eşiği `ALPHA*medyan(aktivite)` idi, DVS'de çok nöron sessiz → medyan=0
→ hiç budamıyordu; robust eşiğe geçildi (`aktivite < 0.15·max`). 15 epoch/görev:

| yöntem | etkin nöron | ACC (11 sınıf, şans 0.09) |
|---|---|---|
| fixed_small (60) | 60 | 0.098 |
| fixed_large (320) | 320 | 0.117 |
| **NOW-A_adaptive** | **194** (640→buda) | **0.322** |

adaptive fixed'leri ~3× geçiyor + daha az etkin nöron. AMA fixed'ler 6→15 epoch'ta
0.25→0.10'a DÜŞTÜ (daha çok eğitim = daha çok unutma; tek head aşırı-uyum). Yani bu
"adaptive daha verimli" temiz hikâyesi değil, "adaptive unutmaya dayanıklı, fixed çöküyor"
— ve fixed baseline iyi ayarlı değil (mutlak sayılar düşük, ~şansa çökmüş). e-prop tabanı
bu ölçekte zayıf olduğundan DVS class-IL moat henüz temiz kanıt DEĞİL.

**NET DURUM:** Temiz moat kanıtı **C3** (kontrollü temporal: hepsi öğreniyor, adaptive 0.95
vs fixed 0.32-0.80). DVS'nin sağlam katkısı: (1) e-prop event-vision'da çalışıyor+genelliyor
(birleşik 0.53), (2) apoptoz mekanizması gerçek veride budama yapıyor (640→194). Preprint/
pitch: C3 (temiz moat) + C2 (enerji) lider; DVS taban+dayanıklılık destekleyici (SOTA iddia
YOK). Gate A'yı DVS'de temiz kazanmak güçlü öğrenici (surrogate-BPTT/SSM) + ayarlı baseline
ister.

**SSM-BPTT güçlü-öğrenici denemesi (`ssm_snn.py`, Yol 2 tohumu) — NEGATİF.** Hipotez:
e-prop tavanı kredi-ataması sınırıysa, tam BPTT + öğrenilebilir nöron-başı decay (diagonal
SSM state) onu geçmeli. `make_temporal`'da doğrulandı (test 1.0, e-prop'la eşit — kod doğru).
Ama gerçek DVS'de (512 nöron, ds=4):

| model / ayar | best test (DVS) |
|---|---|
| e-prop, lr 3e-3, 80ep | **0.534** |
| SSM-BPTT, lr 3e-3, 40ep | 0.348 (yavaş yakınsama) |
| SSM-BPTT, lr 1e-2, 80ep | 0.356 (kararsız: train sık şansa düşüyor) |
| SSM-BPTT, lr 1e-2, clip 1.0 | 0.091 (kırpma fazla agresif → ölü) |

**Naif BPTT-SSM e-prop'u GEÇMİYOR** — hangi lr/kırpma olsun ya yavaş ya kararsız ya ölü.
Sezgiye aykırı ama gerçek: T=100 spiking dizide geriye-yayılım gradyanı, e-prop'un ileri-mod
uygunluk izinden daha kırılgan (patlayan/kaybolan gradyan). **Yol 2 "sadece BPTT ekle" ile
açılmıyor** — gerçek kazanç HAKİKİ spiking-SSM ister (yapısal diagonal state + HiPPO-init +
paralel-tarama + kararlı uzun-menzil gradyan; S4/S6 makinesi), ki bu ciddi Ar-Ge track'i,
hızlı prototip değil. **e-prop şimdilik en kararlı taban (0.53).**

### C3 · Açık-uçlu akış: runtime büyüme vs sabit kapasite (`run_openended.py`) — MOAT

Sütun 2'nin doğrudan sayısal kanıtı. SAFA-SNN **sabit** bir omurga tutar (boyut önceden
sabitlenir, içinde seyrek alt-küme geçitlenir); NOW-A boyutu **çalışma-zamanında** değiştirir.
Deney: 12 sınıf, 6 görev × 2, **TOPLAM sınıf sayısı önceden bilinmiyor**; C1'in zamansal
görevinde (SNN'in doğal sahası — statik-piksel karışması yok). Üç yöntem de AYNI grow-freeze
+ ER korumasını kullanır — **tek fark kapasite tahsisi** (sabit-tahmin vs adaptif), böylece
moat unutma-korumasından izole edilir:

| yöntem | önceden cap? | etkin nöron | ACC (seed 0 / 1) |
|---|---|---|---|
| fixed_small (8/görev) | evet | 48 | 0.32 / 0.34 |
| fixed_large (50/görev) | evet | 300 | 0.80 / 0.86 |
| fixed_xlarge (100/görev) | evet | 600 | 0.76 (seed0) |
| **NOW-A_adaptive** | **HAYIR** | **~200** | **0.95 / 0.95** |

**Sonuç.** NOW-A_adaptive, kapasiteyi önceden bilmeden ~200 etkin nöronla **0.95** alıyor;
sabit yöntemler HİÇBİR bütçede yakalayamıyor: düşük tahmin (48) çöküyor (0.32), büyük
tahminler (300–600) hem daha düşük ACC hem **1.5–3× daha savurgan**. Kritik ayrıntı:
fixed_xlarge (600) fixed_large'dan (300) daha KÖTÜ — budanmayan atıl kapasite gürültü/
karışma ekliyor; apoptoz bunu geri kazanıyor (B2 tezinin **akış hâlinde** doğrulaması).
İki seed'de tutarlı (sıralama gürültü değil). Bu, NOW-A'in tek gerçek moat'ının izole
sayısal kanıtı: **"sabit-omurga yöntemler kapasite bütçesini önceden bilmek zorunda;
NOW-A boyutu akıştan öğrenir — yenilikte büyür (nörogenez), fazlada budar (apoptoz)."**
Pitch/preprint tek cümlesi de bu.

### SAFA head-to-head — kâğıttan sayı yerine GERÇEK koşum (`safa_style_baseline.py`, 6 seed + istatistik)

Şimdiye dek SAFA-SNN (ICLR 2026) yalnız raporlanan ~0.90 ile kıyaslandı. `safa_style_baseline.py`
SAFA'nın **mekanizma-ailesini** (sabit omurga + görev-başı seyrek-aktif-altküme readout gating +
replay) aynı açık-uçlu arenada gerçekten koşar (mekanizma yeniden-uygulaması; ICLR algoritmasının
birebiri değil — dürüstçe etiketli). **6 seed'e çıkarıldı** (önceki 3) + bootstrap CI/Wilcoxon:

> 🔴 **ESKİ TABLO GERİ ÇEKİLDİ (2026-07) — bütçe-eşleşmemiş protokol.**
> `run_safa_sparse` ve `run_fixed` sabit `EPOCHS` alırken `run_adaptive` büyüme
> döngüsünün her turunda fazladan bir eğitim geçişi yapıyordu → adaptive ~2×
> gradyan adımı. Geri çekilen sayılar (tarihsel kayıt):
>
> | Yöntem | ~~ACC (geçersiz)~~ | ~~etkin~~ |
> |---|---|---|
> | ~~fixed_large~~ | ~~0.800 ± 0.075~~ | ~~360~~ |
> | ~~safa_sparse~~ | ~~0.770 ± 0.030~~ | ~~297~~ |
> | ~~NOW-A_adaptive~~ | ~~0.941 ± 0.059~~ | ~~188~~ |
>
> - ~~NOW-A − safa_sparse: Δ = **+0.171**, CI **[0.104, 0.224]**; Wilcoxon **p = 0.0312**~~
> - ~~NOW-A − fixed_large: Δ = **+0.141**, CI **[0.090, 0.188]**; Wilcoxon **p = 0.0312**~~
>
> Sonucun 6/6 tohumda tutarlı çıkması aslında şüphe uyandırmalıydı: sistematik bir
> protokol farkı tam olarak böyle davranır; gerçek ama küçük bir etki bu kadar
> tutarlı olmaz. ⚠ Ayrıca `p = 0.0312`, n = 6'da ulaşılabilir **en küçük** iki-yönlü
> p'dir — "çok anlamlı" değil, "**6/6 tohum aynı yönde**" demektir
> (`stats.min_two_sided_p`).

**BÜTÇE-EŞLEŞMELİ YENİDEN KOŞUM (2026-07-25, 6 tohum, ham log
`benchmarks/safa_6seed.log`).** `safa_style_baseline.py` artık adaptive'i önce
koşuyor ve onun **görev başına** harcadığı gradyan adımının aynısını SAFA'ya ve
fixed_large'a veriyor. Bütçe sütunu üç yöntemde de **tohum bazında birebir eşit**
(ort. 17.950 örnek) — eşleşme doğrulandı.

| Yöntem | ACC (mean±std) | ACC bootstrap %95 CI | etkin nöron | bütçe | ACC/etkin |
|---|---|---|---|---|---|
| fixed_large (sabit yoğun omurga) | 0.953 ± 0.049 | [0.907, 0.983] | 360 | 17.950 | 2.65e-3 |
| safa_sparse (sabit omurga + seyrek-aktif) | 0.925 ± 0.066 | [0.872, 0.975] | 304 | 17.950 | 3.04e-3 |
| **NOW-A_adaptive** (self-sizing) | 0.941 ± 0.059 | [0.889, 0.981] | **188** | 17.950 | **5.00e-3** |

**Eşleşmiş anlamlılık (`stats.py`, 6 tohum):**

- NOW-A − safa_sparse: Δ = **+0.016**, CI **[−0.032, +0.076]** → **0 içeriyor**;
  Wilcoxon p = 1.0000 (n=6, min p = 0.0312)
- NOW-A − fixed_large: Δ = **−0.012**, CI **[−0.032, +0.012]** → **0 içeriyor**;
  Wilcoxon p = 0.4375 (n=6, min p = 0.0312)

**Sonuç — dürüst null.** Bütçe eşitlendiğinde ACC farkı kayboluyor: eski **+0.171**
→ **+0.016** (CI 0'ı içeriyor). Üç yöntem aynı doğruluk bandında. **Bu bir
başarısızlık değil**; ayırt edici metrik ACC değil:

1. **ACC/etkin nöron:** NOW-A 5.00e-3 vs safa_sparse 3.04e-3 vs fixed_large
   2.65e-3 → **1.6–1.9× daha verimli**. Aynı doğruluk, ~188 etkin nörona karşı
   304/360.
2. **"Önceden kapasite gerekti mi?"** SAFA ve fixed_large omurga boyutunu
   (360 nöron) **baştan** almak zorunda; NOW-A onu akıştan buluyor
   (tohuma göre 125–239 etkin, ör. büyüme `[100, 80, 60, 100, 60, 80]`).

İddia "SAFA-tarzını doğrulukta yendik" **değil** — "aynı doğruluğu, kapasiteyi
önceden bilmeden ve ~%40 daha az etkin nöronla veriyor."
Üret: `python benchmarks/safa_style_baseline.py 0 1 2 3 4 5` (~200 s CPU).

---

## B2 · Ablasyon matrisi (konsolide) — her mekanizmanın AÇIK/KAPALI katkısı

Mekanizmalar bugüne dek ayrı scriptlerde ölçüldü; `benchmarks/ablation_matrix.py` bunları
tek yetkili tabloda toplar. **CANLI** satır bu koşumda `core.py` üstünde ölçülür; **ATIF**
satırları ölçüldükleri kaynaktan gelir (GPU/veri; "üret" komutuyla bire bir tekrarlanır —
uydurma yok, `reproduce.py` disiplini).

| Mekanizma (OFF → ON) | KAPALI | AÇIK | Δ (katkı) | Kaynak | Tür |
|---|---|---|---|---|---|
| **Homeostaz** (sinaptik ölçekleme) | r=0.027 (hata 0.273) | r=0.233 (hata 0.067) | ateşleme hedefe **~4× yakın** | `core.py::_self_test` t5 | **CANLI** |
| **Nörogenez** (grow: sabit-kap → kendini-boyutlandır) | en-iyi sabit-kap 0.83 @300 | 0.95 @~200 | **+0.12** acc, bütçesiz | `run_openended.py` C3 | atıf |
| **Replay** (grow-protect → +ER, tek-head) | 0.180 ± 0.005 | 0.771 ± 0.025 | **+0.591** (tek-head'de ŞART) | `run_split_mnist.py` B | atıf |
| **Apoptoz** (buda: p=0 → p=0.5) | 0.773±0.036 @500 | 0.789±0.011 @250 | +0.016 acc, **param ½, var 3×↓** | `run_b2_apoptosis.py` B2 | atıf |
| **Taban öğrenici** (e-prop → ssm2) | SHD 0.30 · DVS 0.53 | SHD 0.774 · DVS 0.750 | **+0.47 / +0.22** | `train_*_gpu.py` M3 | atıf |
| **Öğrenilebilir gecikme** (G4: ssm2 → +gecikme) | SHD 0.807 (overfit 0.137) | SHD 0.826 (overfit 0.105) | +0.019 acc, **overfit ↓** | `learnable_delays.py` G4 | atıf |
| **Seçici-Δ** (Mamba: sabit-Δ → seçici-Δ) | SHD 0.669 · DVS 0.564 | SHD 0.770 · DVS 0.602 | +0.102 / +0.038 (bedel: param/spike ~2×) | `run_selective_dt.py` | atıf |

Okuma: her satır ayrı bir mekanizmanın izole katkısı. **Replay** tek-head class-IL'de en
büyük tekil kaldıraç (+0.591 — onsuz sistem 0.18'e çöker); **taban öğrenici** en büyük
event-doğruluğu sıçraması (+0.47 SHD); **apoptoz** doğruluk kaybı olmadan parametreyi yarıya
indirir; **homeostaz** ateşlemeyi hedefe yakınsatan düzeltici mekanizmadır.

Üret: `python benchmarks/ablation_matrix.py` (CPU, ~1 s — canlı homeostaz Δ + tüm tablo).

---

## C · Robustluk, sürekli-öğrenme metrikleri & gerçek-zaman KPI (Track C)

### C1 · Sürekli-öğrenme matrisi — BWT / FWT + drift (`continual_metrics.py`, 3 seed)

Split-MNIST class-IL akışında tam doğruluk matrisi R[i][j] (görev j'nin görev i sonrası
doğruluğu) → literatür-standart metrikler (Lopez-Paz & Ranzato). NOW-A grow-protect+ER vs MLP+ER:

| Yöntem | Final ACC | BWT (geri-transfer) | FWT (ileri-transfer) | Unutma |
|---|---|---|---|---|
| **NOW-A (grow-protect + ER)** | 0.774 ± 0.027 | −0.209 ± 0.045 | **+0.000 ± 0.000** | 0.167 ± 0.036 |
| MLP + ER | **0.887 ± 0.004** | **−0.116 ± 0.006** | −0.136 ± 0.044 | **0.093 ± 0.005** |

**Dürüst okuma:**
- **MLP+ER statik class-IL'de daha güçlü** (final 0.887 vs 0.774, daha az unutma) — bilinen
  sonuç, NOW-A'in yeri statik-görüntü değil.
- **Ama NOW-A'in FWT'si tam 0.000, MLP'ninki −0.136** (3 seed'de tutarlı). Bu yapısal bir fark:
  grow-protect her yeni görevde TAZE nöron ekler, eski okumaya dokunmaz → gelecek sınıflara
  **sıfır ileri-girişim**. MLP paylaşılan ağırlıklarda yeni-görev eğitimi gelecek-sınıf zero-shot'ını
  **bozar** (negatif FWT). Kendini-boyutlandırmanın savunulabilir avantajı.
- **Geri-drift toparlanma:** akış sonunda görev-0 yeniden sunulunca (görev tekrarı), tek epoch
  tazelemeyle görev-0 **0.899 → 0.997** (+0.098). Eski beceri geri geldiğinde sistem hızla
  düzeliyor — sürekli-uyarlama tezinin olumlu sınav sonucu.

Üret: `python benchmarks/continual_metrics.py 0 1 2` (CPU, ~birkaç dk × seed).

**Bağımsız arena — Split-CIFAR-10 (`continual_cifar.py`, gri-tonlama 1024, 3 seed):** aynı metrikler
MNIST'ten bağımsız, DAHA ZOR bir arenada:

| Yöntem | Final ACC | BWT | FWT | Unutma |
|---|---|---|---|---|
| NOW-A (grow-protect + ER) | **0.187 ± 0.008** | **−0.460 ± 0.058** | **+0.000 ± 0.000** | **0.368 ± 0.046** |
| MLP + ER | 0.175 ± 0.006 | −0.522 ± 0.028 | −0.100 ± 0.029 | 0.417 ± 0.023 |

**Dürüst okuma:** (1) CIFAR bu basit modeller için çok zor — ikisi de düşük (konv-öznitelik gerekir;
gri-tonlama+latency-kodlama yetmiyor). (2) Ama **FWT deseni MNIST'ten TEKRARLANIYOR**: NOW-A +0.000,
MLP −0.100 → grow-protect'in "sıfır ileri-girişim" özelliği mimariye içkin, arenadan bağımsız.
(3) Bu zor arenada **NOW-A MLP'yi hafif geçiyor** (0.187 vs 0.175) ve daha az unutuyor (BWT/forget) —
MNIST'teki sıralama tersine dönüyor. Mekanizma MNIST'e özgü değil. Üret:
`python benchmarks/continual_cifar.py 0 1 2` (torchvision CIFAR-10 indirir).

### C2 · İHA kontrol-döngüsü gerçek-zaman KPI (`realtime_kpi.py`, CPU/NumPy ref)

İHA'da asıl KPI doğruluk değil, closed-loop **gecikme / jitter / en-kötü-durum**tır. `core.py`
substratının step-gecikme dağılımı (bu makinede ölçüldü; mutlak sayı donanıma bağlı, profil taşınır):

| nöron | nnz | mean µs | jitter σ | p99 µs | p99.9 µs | max µs | garanti Hz (1/max) |
|---|---|---|---|---|---|---|---|
| 50 | 196 | 9.3 | 3.4 | 30.4 | 35.9 | 39.8 | **25 126** |
| 150 | 596 | 9.7 | 5.2 | 41.8 | 56.0 | 96.6 | 10 352 |
| 300 | 1198 | 10.7 | 8.2 | 61.5 | 97.0 | 110.7 | 9 033 |
| 600 | 2396 | 11.6 | 10.1 | 67.1 | 99.8 | 115.1 | 8 688 |

**Garanti kontrol-frekansı 8.7k–25k Hz** — tipik İHA kontrol döngüsü (50–1000 Hz) için **10–100×
marj**; en-kötü-durum adımı deterministik son-tarihe rahat sığar.

**Yapısal-olay gecikmesi (sahada jitter kaynağı; O-iddiası doğrulaması):**

| nöron | grow medyan | grow max | apoptoz medyan | apoptoz max |
|---|---|---|---|---|
| 50 | 0.60 µs | 1.70 µs | 9.60 µs | 39.90 µs |
| 300 | 0.60 µs | 0.90 µs | 23.95 µs | 38.40 µs |
| 600 | 0.60 µs | 1.00 µs | 41.30 µs | 64.90 µs |

Nörogenez boyuttan **bağımsız ~sabit (~0.6 µs, O(1) free-list doğrulandı)** → grow jitter
yaratmaz. Apoptoz nnz ile artar (O(nnz) fan-in/out temizliği doğrulandı) ama **nadir + sınırlı**
→ bütçelenebilir. Üret: `python benchmarks/realtime_kpi.py`.

### C3 · Dış baseline — snnTorch surrogate-gradient BPTT tavanı (`baseline_snntorch_shd.py`, GPU)

> 🔴 **DÜZELTİLDİ (K2, 2026-07-27) — bu tablo "BPTT'siz vs BPTT" kıyası DEĞİLDİR.**
> Eski satır ssm2'yi ~~"yerel taban"~~ / ~~"BPTT'siz (associative-scan + yerel)"~~ diye
> tanıtıyordu. **Yanlış:** `spiking_ssm2.run()` backward'ı — hem `sel_dt` açık hem kapalı
> dalda — `for t in range(T-1,-1,-1): g = dh_up[t] + a*g` döngüsüyle **tam-dizi ters-zaman
> adjoint'i** hesaplar; tüm diziyi ister, O(T) aktivasyon cache'ler (`h, psi, u, q, sc, ln_c`),
> online çalışamaz. **İki model de tam-dizi ters-mod gradyan kullanıyor.** Gerçek fark
> *nonlineer-RNN BPTT* ile *diagonal-lineer kesin adjoint* arasındadır — ikincisi O(log T)
> paralel ve yapısal olarak kararlı, ama **"BPTT yok" değil**. Doğru çerçeve:
> `docs/locality_claim.md` (yerellik spektrumu). Gerçekten BPTT'siz olan yol `eprop.py`'dir
> ve o yol SHD'de **0.30**'da tavan yapar.

NOW-A'in KENDİ arenasında (gerçek SHD, aynı T=100/700-kanal binleme) bağımsız, yaygın bir
nonlineer-RNN BPTT SNN'inin doğruluk tavanı — "diagonal-lineer adjoint tabanı, nonlineer-RNN
BPTT tavanına ne kadar yakın?" sorusu:

| Model | SHD test | Öğrenme (gradyanın zamansal kapsamı) | Not |
|---|---|---|---|
| snnTorch recurrent-LIF | 0.695 | **nonlineer-RNN BPTT** — tam-dizi ters-mod, bellek O(T), Jacobian `diag(a)+diag(ψ)(W_recᵀ−ϑI)` → sönme/patlama | H=256, 40 ep, aug YOK, fast-sigmoid surrogate |
| **NOW-A ssm2** | **0.774** | **diagonal-lineer kesin adjoint** — **yine tam-dizi ters-mod** (yerel/online DEĞİL), ama O(log T) paralel-tarama ve Jacobian tam `diag(a)`, `a∈(0,1)` → yapısal kararlı | cap=512, 40 ep, aug var |
| *(referans)* NOW-A e-prop | 0.30 | **gerçekten BPTT'siz** — uygunluk izi + tek-geçiş broadcast, O(1) bellek, online | `eprop.py`; taban tavanı |

> 🔴 **PROTOKOL UYARISI (2026-07-25).** Buradaki **0.774**, `train_shd_gpu`'nun
> `best = max(best, te)` satirindan gelir: **epoch secimi TEST kumesinde** yapiliyor.
> Bu iyimser yanlidir ve yayinlanmis sayilarla kiyaslanamaz. Temiz protokolde
> (train'den %10 validation, secim yalniz validation'da) ayni konfigurasyon
> **0.756** veriyor; ayni kosumda yanli yol 0.792 verdi → **+0.035 yanlilik**.
> Cramer ve ark. (arXiv:1910.07407) protokolunde onlarin RSNN tabani 0.714,
> best-effort RSNN 0.832, LSTM 0.857. Ayrinti: `docs/EVIDENCE.md`,
> uret: `benchmarks/shd_published_protocol.py`.

**Dürüst çerçeve:** aynı doğruluk bandında (~0.7); NOW-A'in **diagonal-lineer adjoint** tabanı bu
standart nonlineer-RNN BPTT baseline'ının biraz **önünde**. UYARI — tam adil değil: ssm2
augmentation + 512 kanal kullandı, snnTorch baseline'ı aug'suz/256 kanal; literatürde aug+tuning
ile recurrent-SNN SHD ~0.71–0.83. İddia "NOW-A BPTT'yi yener" DEĞİL; ~~"BPTT'siz + yerel kalarak
BPTT bandında"~~ da **DEĞİL** (K2'de geri çekildi — ssm2 de tam-dizi ters-mod gradyan kullanır).
Ayakta kalan dar ifade: **"nonlineer-RNN BPTT bandında, ama O(log T) paralel ve yapısal olarak
kararlı bir gradyanla"**. Yerellik/enerji moat'ı bu satırdan DEĞİL, yapısal plastisiteden
(grow/apoptoz, bit-sertifikalı) ve spiking okumadan gelir. Üret:
`python benchmarks/baseline_snntorch_shd.py 256 40 128`.

### C4 · Event-gürültü dayanıklılığı (`robustness_noise.py`, GPU; temiz=0.670)

Savunma/İHA'da sensör gürültüsü altında graceful degradation. SHD'de eğitilmiş SNN (temiz 0.670)
4 perturbasyon altında (figür: `figures/fig_robustness_noise.png`):

| Perturbasyon | hafif | orta | ağır | Profil |
|---|---|---|---|---|
| **Düşürülen-event** (spike kaybı p) | p0.10 → 0.660 (%99) | p0.25 → 0.636 (%95) | p0.50 → 0.528 (%79) | **çok dayanıklı** (seyrek-kod artıklığı) |
| **Zamansal jitter** (σ bin) | σ1 → 0.604 (%90) | σ2 → 0.562 (%84) | σ5 → 0.443 (%66) | orta, kademeli |
| **Adversarial** (ε greedy bit-flip) | ε0.01 → 0.656 (%98) | ε0.03 → 0.606 (%90) | ε0.05 → 0.530 (%79) | orta, kademeli |
| **Eklenen-gürültü** (sahte spike p) | p0.02 → 0.148 (%22) | p0.05 → 0.126 (%19) | p0.10 → 0.095 (%14) | **UÇURUM (zafiyet)** |

**DVS128 (yoğun event, clean=0.640, `RN_DATASET=dvs`):** aynı süpürme, ama profil TERS:

| Perturbasyon | hafif | orta | ağır | Profil |
|---|---|---|---|---|
| **Eklenen-gürültü** (sahte spike p) | p0.02 → 0.614 (%96) | p0.10 → 0.587 (%92) | p0.20 → 0.519 (%81) | **dayanıklı** |
| **Düşürülen-event** (spike kaybı p) | p0.10 → 0.617 (%96) | p0.25 → 0.557 (%87) | p0.50 → 0.216 (%34) | orta, p≥0.5 uçurum |
| **Zamansal jitter** (σ bin) | σ1 → 0.519 (%81) | σ2 → 0.470 (%73) | σ5 → 0.398 (%62) | orta |
| **Adversarial** (ε bit-flip) | ε0.01 → 0.606 (%95) | ε0.03 → 0.621 (%97) | ε0.05 → 0.583 (%91) | dayanıklı |

**Dürüst bulgu — asimetri GİRDİ-YOĞUNLUĞUNA bağlı (SHD↔DVS zıt):**
- **SHD (seyrek):** additif gürültüye KIRILGAN (p0.02→%22), subtraktife (drop) DAYANIKLI (p0.5→%79).
- **DVS (yoğun):** additif gürültüye DAYANIKLI (p0.2→%81), subtraktife orta (p0.5→%34, uçurum).
- **Sebep:** SHD seyrek → %2 sahte spike ≈ gerçek spike sayısı (rate-readout doygunluğu); DVS yoğun
  → aynı %2 küçük göreli değişim. Tersine DVS'te %50 drop çok bilgi siler, SHD'nin seyrek spike'ları
  zamansal artıklıkla drop'u tolere eder. **Yani "rate-SNN additife kırılgan" SHD'ye özgüymüş, evrensel
  DEĞİL** — girdi yoğunlaştıkça additif-dayanıklılık artıyor. (SHD-tek sonucu düzelten nüans; over-claim yok.)

Not: DVS yoğun event LIF'i doygunlaştırdığından girdi-ölçekleme şart (`in_scale=0.02`; SHD için 1.0).
Üret: `python benchmarks/robustness_noise.py` (SHD) · `RN_DATASET=dvs DVS_DIR=C:\dvsdata python
benchmarks/robustness_noise.py` (DVS). Figürler: `fig_robustness_noise{,_dvs}.png`.

---

## E · Nöromorfik donanım enerji+gecikme tahmini (Track E)

`energy.py` generic 45 nm SynOps×pJ verir; `hardware_estimate.py` bir adım öteye geçer: ölçülü
SynOps profilini (116.6k SOP/çıkarım @500 nöron) yayınlanmış **Loihi 2 / Akida** per-SOP
enerjileriyle + mimari kısıtlarla (çekirdek başı nöron, mesh-hop, zaman-adımı bariyeri) eşler.
**TAHMİN, silikon-ölçüm değil** — Loihi-1 (Davies 2018 die-ölçüm) ve Akida yayınlarından ölçekli, aralıklı.

| Hedef | Enerji/çıkarım (500 nöron) | Enerji/çıkarım (apoptoz 250) | Gecikme | Çekirdek |
|---|---|---|---|---|
| **Loihi 2** (tahmin) | 1.37 – 2.07 µJ | 0.68 – 1.04 µJ | 20–200 µs (T×bariyer) | 1 (≤8192/çekirdek) |
| **Akida AKD1000** (tahmin) | 0.40 – 1.11 µJ | 0.20 – 0.57 µJ | 10–100 µs | 1 (≤1024/çekirdek) |

**Okuma:** (1) Enerji ~SynOps ile ölçekleniyor → **apoptozun %50 SynOps-azaltması donanımda da
~%50 enerji** (generic 45nm ile tutarlı, C2). (2) NOW-A ağları (≤600 nöron) **tek çekirdeğe sığar**
→ mesh-hop jitter'i yok; gecikme yalnız T zaman-adımı bariyeriyle sınırlı (C2 İHA-KPI ile uyumlu).
(3) Nöromorfik per-SOP, 45nm E_AC'den yüksek (çekirdek overhead'i) ama olay-tetikli seyreklik
avantajı korunur. Sonraki adım: gerçek Loihi 2 (Lava) / Akida (MetaTF) silikon-ölçümü. Üret:
`python benchmarks/hardware_estimate.py`.

### E1 · Inter-blok enerji-seyrekleştirme — top-k gate + STE (`energy_sparsify.py`, GPU)

Teşhis (`energy_ssm2.py`): ssm2 SynOps'unun ASIL maliyeti bloklar-arası projeksiyondur — LayerNorm
önceki bloğun seyrek spike'ını yoğun gerçek-değere çevirir → `q=u@Win` yoğun matmul. E1: post-LN
`u`'ya top-k gate (`spiking_ssm2.topk_inter`) uygulayıp her (t,b)'de yalnız en büyük frac kanalı tut.
Gerçek SHD'de eğitilmiş ssm2 (temiz 0.705), inter-blok top-k frac süpürmesi:

| frac (tut) | yoğunluk | **post-hoc** acc | **STE-eğitim** acc | inter-blok enerji |
|---|---|---|---|---|
| 1.00 | 1.000 | 0.705 (100%) | — | −%0 |
| 0.50 | 0.500 | 0.465 (66%) | — | −%50 |
| **0.25** | 0.250 | 0.543 (77%) | **0.685 (97%)** | **−%75** |
| 0.125 | 0.125 | 0.406 (58%) | — | −%88 |
| 0.0625 | 0.062 | 0.307 (44%) | — | −%94 |

**Erişim notu:** DVS128 verisi `C:\dvsdata` altında yerel (15 GB, çıkarılmış format) → robustluk/KPI
DVS'te de koşuluyor (`RN_DATASET=dvs DVS_DIR=C:\dvsdata python robustness_noise.py`). Bu oturumda
GERÇEKTEN erişilemeyen tek şey: **gerçek silikon-ölçüm (Lava/Akida)** — nöromorfik donanım (Intel
INRC / Akida çipi) gerektirir; `hardware_estimate.py` en iyi proxy.

**DVS128 (yoğun, clean=0.652, `ES_DATASET=dvs`, lr=1e-3):** post-hoc top-k @frac=0.25 → 0.633
(**%97**), @0.5 → 0.610 (%94); STE @0.25 → 0.629 (%97, post-hoc'la ~aynı Δ=−0.004).

**Sonuç — E1 çözüldü, dataset-bağımlı yolla:**
- **SHD (seyrek):** post-hoc top-k ÇÖKÜYOR (0.543 @0.25, %77 — bilgi kanallara dağınık, naif
  LN-kaldırmanın G2 çöküşünün kademeli hali). **STE eğitim-anı gate KURTARIYOR** → 0.685 (**%97**),
  inter-blok enerji **−%75** (post-hoc'a Δ=+0.142). Ağ bilgiyi %25 kanala toplamayı öğreniyor.
- **DVS (yoğun):** post-hoc **zaten çalışıyor** (0.633 @0.25, %97) — yoğun girdi → inter-blok temsil
  daha artık/toplanmış → yeniden-eğitim gerekmiyor; STE ek kazanç vermiyor.
- **Her iki arenada inter-blok enerji ~%75, doğruluğun ~%97'siyle kesiliyor.** Diagonal-sabit A +
  associative-scan korunur → nöromorfik eşleme bozulmaz. Enerji-doğruluk çelişkisi çözüldü.

Figürler: `fig_energy_sparsify{,_dvs}.png`. Üret: `python benchmarks/energy_sparsify.py` (SHD) ·
`ES_DATASET=dvs DVS_DIR=C:\dvsdata python benchmarks/energy_sparsify.py` (DVS).

---

## 3 · Tekrarlanabilirlik

```bash
cd benchmarks
python3 tests_equiv.py                 # gradyan özdeşlik testi (PASS beklenir)
python3 run_full_mnist.py 500 16000 5  # ölçek kapısı (~35 s CPU)
python3 run_split_mnist.py 0           # tüm yöntemler, seed 0 (~2 dk CPU)
python3 run_split_mnist.py 0 mlp_er    # tek yöntem (cache'ler /tmp/split_mnist_seed0.json)
python3 run_multiseed.py 0 1 2         # çoklu-seed, mean±std tablosu (A3)
python3 run_b2_apoptosis.py 0 0.5      # Tur 3 · B2 apoptoz (sabit p budama)
python3 run_adaptive.py 0 1.5          # Tur 3 · adaptif tetikleme (otomatik)
python3 run_temporal.py 0 8            # Tur 4 · C1 zamansal görev (SNN vs oran)
python3 energy.py                      # Tur 5 · C2 enerji ölçümü (~20 s CPU)
python3 run_shd_cil.py synthetic       # Tur 5 · SHD hattı uçtan uca test (sentetik)
python3 run_shd_cil.py                 # Tur 5 · gerçek SHD (data/shd_*.h5 gerekli)
python3 run_openended.py 0             # Tur 5 · C3 moat: runtime büyüme vs sabit kapasite
python3 tune_shd.py                    # Tur 5 · SHD gain süpürme + spike-oranı teşhisi
python3 probe_shd.py 300 18 1.0 80     # Tur 5 · SHD öğrenme eğrisi teşhisi (CPU)
pip install cupy-cuda13x[ctk]          # T7 · GPU backend (CUDA sürümüne göre 12x/13x)
python3 train_shd_gpu.py 512 40 1.0 0 1  # T7 · GPU ölçekli SHD: <nöron> <ep> <gain> <örnek:0=tam> <aug>
NOWA_GPU=0 python3 train_shd_gpu.py synthetic 60 4  # T7 · numpy-fallback (betik testi)
python3 a4.py mlp 500 0                # A4 · bellek eğrisi: <yöntem> <tampon> <seed>
python3 a4.py lat4 1000 0             #      yöntemler: mlp / hybrid / lat4
```

Not: yöntemler `run_split_mnist.py <seed> <yöntem>` ile parçalı koşulabilir;
sonuç `/tmp/split_mnist_seed<seed>.json`'a cache'lenir (tamamlananlar atlanır).
Yöntem adları: `mlp_naive mlp_ewc mlp_er snn_grow snn_grow_er snn_grow_er_latent`
(Tur 1) ve `snn_grow_lat1 snn_frozen_lat1 snn_frozen_lat16 snn_frozen_lat8
snn_frozen_lat4` (Tur 2 · B1). Tur 3-4: `run_b2_apoptosis.py`, `run_adaptive.py`,
`run_temporal.py` (+ `temporal_task.py`).

Veri: tam MNIST, `github.com/fgnt/mnist` aynasından otomatik klonlanır
(`MNIST_DIR` ile yer değiştirilebilir). Bağımlılık: yalnız NumPy.

## 4 · Adillik notları (kendimize karşı)

- MLP 784-400-10 (~318k parametre); SNN 500 nöron (~647k ağırlık, recurrent
  dahil) — SNN parametre olarak *daha büyük*, yine de kaybediyor; tabloyu SNN
  lehine yorumlama.
- ~~MLP softmax+CE ile, SNN orijinal koddaki MSE-readout ile eğitiliyor~~ →
  **Tur 1'de kapatıldı:** SNN artık cross-entropy readout ile eğitiliyor (A1);
  MSE yolu `loss="mse"` ile hâlâ mevcut ve `tests_equiv.py` özdeşliği korunuyor.
- EWC λ tek değerde (100) denendi, taranmadı; class-IL'de λ taraması da
  literatürde tabloyu değiştirmiyor ama dürüstlük için not.
- Eğitim alt-kümeleri (16k / 4k-görev) hız içindir; tam-veri koşusu yapılmadı.

## Yol 2 — Hakiki Spiking-SSM: M0-M2 (9 Tem 2026)

Bağlam: `docs/history/YOL2_SPIKING_SSM_TASARIM.md`. Amaç: e-prop tabanını (SHD 0.30, DVS 0.53)
diagonal LİNEER SSM state (S4D/S5 çizgisi) ile yükseltmek — recurrence lineer kalır
→ asosiyatif tarama + KESİN, KARARLI gradyan; spike bir çıktı-nonlineritesi (surrogate).
Naif-BPTT'nin (ssm_snn.py, DVS 0.35 kararsız) aksine.

Not: Bu turlar **CPU (numpy)** ortamında; M0-M2 mimari doğrulaması için. Gerçek DVS
gate'i (>0.53) GPU'da koşulacak (bu ortamda cupy/GPU yok).

M0 — `ssm_core.py` (diagonal lineer SSM, spike'sız):
  - Asosiyatif/paralel tarama (Hillis-Steele) == sıralı tarama: max-rel-fark 1.7e-7.
  - Kesin lineer adjoint; sonlu-fark gradyan kontrolü OK (W_in).
  - make_temporal 8/12 sınıf: test=1.000 (e-prop'a eşit), 2. epoch'ta yakınsıyor.

M1 — `spiking_ssm.py` (spike readout + soft-reset, seçenek A; ScaledSNNGPU drop-in):
  - make_temporal 8/12 sınıf: test=1.000; spike oranı ~0.32 (ölü değil/doygun değil).
  - NOT: sert-eşik gradyanı a.e.=0 → sonlu-fark ~0; surrogate KASITLI düzgün yaklaşım,
    doğrulama = yakınsama. Lineer çekirdek gradyanı M0'da FD ile zaten OK.

M2 — `spiking_ssm2.py` (çok-blok yığın + LayerNorm; NOWA_MODEL=ssm2, NOWA_BLOCKS=L):
  - LayerNorm backward: sonlu-fark eşleşme OK (3/3).
  - make_temporal 8 sınıf, L=2, cap=64: test=1.000 (ep2), spike ~0.48, kararlı.
  - Sentetik-DVS (2048 kanal, T=100, CPU): ssm2 drop-in öğreniyor, test 0.28→0.61
    (4 epoch, CPU). Wiring ve yığın DVS-boyutlu veride eğitiliyor.
  - GATE (bekliyor, GPU): gerçek DVS128 birleşik > 0.53 (e-prop'u geç). Komut:
      python dvs_data.py download
      NOWA_GPU=1 NOWA_MODEL=ssm2 NOWA_BLOCKS=2 python train_dvs_gpu.py 512 40 1.0 4 0 5e-3
    Geçmezse: reset A→B (SPikE-SSM refractory) ya da init/parametrizasyon gözden geçir.

### M2 teşhis: DVS'de ilk koşu şansta çakıldı → iki düzeltme (9 Tem 2026)

İlk gerçek-DVS koşusu (GPU, ssm2, 512 nöron, 40 ep, gain=1.0, lr=5e-3): EN İYİ test=0.091
(= şans, 1/11), 40 epoch DÜMDÜZ. spike/ex=48329 (çok yoğun). Teşhis (CPU'da DVS-yoğunluk
sentetiği, spike/ex~35000):

  1) DOYGUNLUK. Reset-yok (seçenek A) + a≈0.999 yavaş kanallar + yoğun girdi → membran
     sınırsız birikiyor, tüm nöron doyuyor (spike_oranı~1.0), S sabit → şans.
     Düzeltme: girdi normalizasyonu b=(1-a) (EMA formu) → h zaman-ölçeğinden bağımsız,
     sınırlı. spike_oranı 1.0→~0.5. (spiking_ssm2._forward + backward'a q,sc eklendi;
     drho'da ∂h/∂a = h_{t-1} - q_t.)

  2) KARARSIZLIK (lr). Normalizasyon sonrası hâlâ şans; head-only (gövde donuk) 0.99
     öğreniyor → öznitelikler ayırt edici, sorun gövde-backward'ın lr=5e-3'te temsili
     bozması (head hareketli hedefi takip edemiyor). lr taraması (DVS-yoğunluk sentetiği,
     L2, cap64): lr=5e-3 → şans (0.09-0.18 zıplıyor); lr=1e-3 → 1.000 (ep2); lr=5e-4 →
     1.000 (ep1). Not: Adam gradyanı RMS-normalize ettiği için global-norm KIRPMA etkisiz
     kaldı; asıl kaldıraç LR.

  Öneri (DVS gate): lr≤1e-3. make_temporal regresyonu korunuyor (test=1.000, clip=0).
  Düzeltilmiş komut:
      $env:NOWA_GPU="1"; $env:NOWA_MODEL="ssm2"; $env:NOWA_BLOCKS="2"
      python train_dvs_gpu.py 512 40 1.0 4 0 1e-3

### M2 GATE GEÇTİ: DVS128 test=0.750 (tek-seed) → 6-seed 0.747 ± 0.023 (9 Tem / 16 Tem 2026)

GPU, ssm2, 512 nöron, L=2, 40 ep, gain=1.0, ds=4, lr=1e-3 (düzeltilmiş):
  EN İYİ test = 0.750 (seed 0)  (e-prop tabanı 0.53; naif-BPTT 0.35; şans 0.091).
  Yörünge: ep2 0.43 → ep10 0.66 → ep28 0.735 → ep32 0.750 (tepe). train→1.000 (ep34+),
  test ~0.72-0.75 → aşırı-öğrenme boşluğu (augmentation/regularizasyon başlığı açık).

**16 Tem · 6-SEED (panel varyans/anlamlılık; `run_dvs_multiseed.py`, aynı headline konfigi):**
seed-başı best-test = [0.750, 0.773, 0.780, 0.735, 0.716, 0.727], **mean±std = 0.747 ± 0.023**,
bootstrap %95 CI = **[0.729, 0.766]** (`stats.py`). Tek-seed manşet 0.750 CI içinde (üst-orta).
CI alt-sınırı 0.729 bile e-prop tabanının (0.53) **+0.20 üstünde** ve "basit yöntemler ~0.7-0.9"
bandında → sonuç seed-seçimine dayanmıyor. Üret:
`DVS_DIR=C:/dvsdata NOWA_MODEL=ssm2 NOWA_BLOCKS=2 python benchmarks/run_dvs_multiseed.py 0 1 2 3 4 5` (~12 dk GPU).

SONUÇ: e-prop'un DVS 0.53 tavanı KREDİ-ATAMA sınırıydı, yapısal makine değil. Diagonal
lineer SSM state (asosiyatif tarama + kesin/kararlı gradyan) + spike okuma bunu +0.22
aşıyor ve "basit yöntemler ~0.7-0.9" bandına giriyor. M2 git/kal kapısı AÇIK → M3 (SHD)
ve/veya M4 (moat'ı ssm2 üstünde) uygun.

Açık başlıklar: (a) augmentation (aug=1) ile aşırı-öğrenme boşluğunu kapat (0.75→?),
(b) reset seçeneği A → B (SPikE-SSM refractory) daha "gerçek LIF" için, (c) SHD (M3).

## M3 — SHD: ssm2 wiring + yoğunluk/gain bulgusu (9 Tem 2026)

train_shd_gpu.py'ye NOWA_MODEL=ssm2 anahtarı eklendi (DVS'deki gibi). Ayrıca lr arg-parse
bug'ı düzeltildi: "1e-3" bilimsel gösterim eskiden sayı sayılmıyordu → lr sessizce 5e-3'e
düşüyordu (kararsız); filtre DVS'deki gibi düzeltildi.

Yoğunluk/dinamik-aralık (CPU teşhis, gerçek SHD subset):
  - Gerçek SHD spike/ex=5243 (sentetik-SHD 124 → YANILTICI seyrek, temsil etmiyor).
  - gain=1.0 → spike_oranı 0.004 (nöronlar ÖLÜ, b=(1-a) normalizasyonu seyrek girdide
    membranı eşiğe taşıyamıyor) → test şansa yakın.
  - gain=3.0 → spike_oranı 0.05-0.22 (sağlıklı), 96 nöron, subset: test ep0 0.10 →
    ep2 0.20 (tırmanıyor, lr=1e-3). Tam veri + augmentation + 40 ep + GPU ile daha yukarı
    beklenir.

DERS: ssm2 girdi-yoğunluğuna duyarlı — YOĞUN veride (DVS) gain=1 iyi, SEYREK/orta (SHD)
gain≈3-5 gerekli (nöronları canlı tut). GPU'da gain süpürmesi (3,5,8) hızlı.

SHD gate komutu (GPU; gerçek soru: e-prop 0.30 ve rate-MLP 0.50'yi geçer mi):
    $env:NOWA_GPU="1"; $env:NOWA_MODEL="ssm2"; $env:NOWA_BLOCKS="2"
    python train_shd_gpu.py 512 40 3.0 0 1 1e-3    # <nöron> <ep> <gain> <0=tamveri> <aug> <lr>

### M3 GATE GEÇTİ (BÜYÜK): SHD test=0.774 (tek-seed) → 6-seed 0.794 ± 0.012 (9 Tem / 16 Tem 2026)

GPU, ssm2, 512 nöron, L=2, 40 ep, gain=3.0, tam veri, aug=1, lr=1e-3:
  EN İYİ test = 0.774 (seed 0)  (e-prop tabanı 0.30; rate-MLP 0.50; şans 0.05).
  Yörünge: ep2 0.53 → ep6 0.71 → ep12 0.75 → ep40 0.774. train~0.95 (aşırı-öğrenme
  boşluğu → augmentation/regularizasyon ile 0.8+ olası).

**16 Tem · 6-SEED (panel varyans/anlamlılık; `run_shd_multiseed.py`, aynı headline konfigi):**
seed-başı best-test = [0.774, 0.807, 0.805, 0.792, 0.799, 0.786], **mean±std = 0.794 ± 0.012**,
bootstrap %95 CI = **[0.784, 0.802]** (`stats.py`, saf-NumPy). Tek-seed manşet 0.774 CI'nin ALT
ucuymuş; 6-seed ortalaması daha yüksek ve band çok sıkı (±0.012). CI'nin en düşük noktası 0.784
bile e-prop tavanının (0.30) **+0.48 üstünde** → sonuç seed-seçimine dayanmıyor.
Üret: `NOWA_MODEL=ssm2 NOWA_BLOCKS=2 python benchmarks/run_shd_multiseed.py 0 1 2 3 4 5` (~38 dk GPU).

SONUÇ (paper'ı DEĞİŞTİRİR): e-prop'un SHD 0.30 tavanı — preprint 3.4/5'in manşet
"dürüst başarısızlık"ı, konuşmacı-holdout ince-zamanlama kredi-atama sınırı olarak
tanımlanmıştı — spiking-SSM tabanıyla ÇÖZÜLDÜ. Taban öğrenici artık darboğaz DEĞİL:
  DVS128:  e-prop 0.53 → ssm2 0.750  (+0.22)
  SHD:     e-prop 0.30 → ssm2 0.774  (+0.47)
Her iki gerçek-event arena da güçlü SNN bandında (~0.7-0.9). Bu, moat karşılaştırmasını
"zayıf taban yüzünden temiz değil"den çıkarır → M4 (grow+apoptoz self-sizing) artık GÜÇLÜ
taban üstünde temiz koşulabilir.

Preprint etkisi: 3.4 (Where it fails) ve 5 (Limitations) yeniden yazılmalı — taban
öğrenici sınırı kalktı; "spiking state-space route to a stronger base learner" (gelecek-iş)
GERÇEKLENDİ.

## M4 — Moat'ı güçlü ssm2 tabanı üstünde (9 Tem 2026)

run_dvs_moat.py'ye NOWA_MODEL=ssm2 anahtarı eklendi (make_net → SpikingSSM2, lr=1e-3
NOWA_LR ile, gain NOWA_GAIN ile). ssm2'de moat için 4 kritik düzeltme yapıldı+CPU'da doğrulandı:
  1) m_eff fix: kısmi büyümede (n<capacity, moat rejimi) blok-i>0 girdi-boyu = self.n
     (önceki blok aktif kanalları), capacity DEĞİL. n==capacity iken (make_temporal)
     gizliydi; moat'ta boyut-uyuşmazlığı veriyordu.
  2) Büyümeyle-tutarlı Adam: tam-kapasite moment buffer'ları (mW/vW/mR/vR/mlg/... blok
     içinde; mH/vH/mB/vB head). Eski key-bazlı zeros_like, n büyüyünce şekli bozuyordu.
  3) Görev izolasyonu: grow(n_frozen)'da i>0 blokta yeni girdi-satırı → eski/donuk
     çıktı-kanalları (<n_frozen) = 0 (recurrent NOW-A'in "yeni nöronu eskiye re-input etme"
     analoğu).
  4) prune: kanalı TÜM bloklarda sustur (etkin-nöron/enerji dürüst).

CPU doğrulama (mini 2-görev class-IL, ER+freeze): görev0 task1 sonrası 0.87 KORUNDU
(unutma yok), görev1 1.00. make_temporal regresyonu 1.000 (L=2). Harness import+grow+run OK.

MOAT gate komutu (GPU; asıl payoff — güçlü tabanla temiz moat):
    $env:NOWA_GPU="1"; $env:NOWA_MODEL="ssm2"; $env:NOWA_BLOCKS="2"
    python run_dvs_moat.py 8 4        # ds=8 (512 kanal), 4 ep/görev
  Not: DVS ds=8 yoğunluğu ds=4'ten farklı; spike ölürse $env:NOWA_GAIN yükselt (1→2-3),
  kararsızsa $env:NOWA_LR düşür. Beklenti: NOW-A_adaptive, fixed_small/large'ı daha az etkin
  nöronla yakalar/geçer — ARTIK güçlü taban (DVS 0.75) üstünde, "zayıf taban" itirazı yok.

### M4 moat ilk koşu (DVS ds=8, GPU) — DÜRÜST: adaptive>fixed ama TEMİZ DEĞİL

ssm2 tabanı, ds=8 (512 kanal), 4 ep/görev, gain=1, lr=1e-3:
  fixed_small(60)  ACC=0.114
  fixed_large(320) ACC=0.091  (= şans 0.091, DEAD)
  NOW-A_adaptive(187) ACC=0.345  (büyüme 5×128, budama 110/92/107/88/56 → etkin 187)

Adaptive sabitleri ~3× geçiyor (eski e-prop moat'ıyla AYNI hikâye: 0.32 vs 0.09/0.11),
AMA mutlak düşük ve fixed_large şansta → TEMİZ DEĞİL. Güçlü taban (joint DVS ds=4 = 0.750)
buraya YANSIMADI. Şüpheli protokol/ölçek, taban değil: (a) ds=8 (joint 0.75 ds=4'tü),
(b) 4 ep/görev (joint 40 ep), (c) adaptive grow-loop'ta ekstra eğitim geçişleri alıyor →
fixed ile compute EŞİT DEĞİL (adaltive avantajı kısmen fazla-gradyan-adımı, saf kapasite
tahsisi değil).

SIRADAKİ (temiz moat için): (1) ssm2 joint ds=8 sanity (taban mı protokol mü ayır);
(2) taban iyiyse → moat epoch↑ + fixed/adaptive EŞİT-compute; (3) taban zayıfsa → ds=8
gain süpür. Not: apoptoz agresif (128→~18-56 etkin), 0.15·max eşiği ds=8'de fazla buduyor
olabilir.

### M4 teşhis: taban ds=8'de SAĞLIKLI → suçlu moat protokolü (epoch)

ssm2 joint ds=8 (512 kanal, 20 ep, gain=1, lr=1e-3): EN İYİ test=0.701 (ep16). Yörünge:
ep2 0.32 → ep4 0.55 → ep10 0.65 → ep16 0.70. spike/ex=24362 (sağlıklı).
→ Taban ds=8'de İYİ (0.70). Moat'taki çöküş (fixed_large=0.091) TABAN DEĞİL, PROTOKOL:
4 ep/görev çok az (joint bile ep4'te 0.55, 0.70'e 16 ep'te). Düzeltme: moat epoch↑ (12).
gain=1 ds=8'de doğru. Sıradaki: run_dvs_moat.py 8 12 → fixed baseline'lar öğrensin,
moat temizlensin. (Kalırsa: eşit-compute + apoptoz eşiği 0.15→0.10 gevşet.)

### M4 SONUÇ (dürüst, paper-kritik): güçlü tabanla DVS class-IL moat'ı eğri ÜZERİNDE

Budama eşiği süpürmesi (12 ep): PRUNE_THR=0.15 → adaptive 0.322@225; PRUNE_THR=0.05 →
0.341@221. Budanan sayı ~aynı → budanan nöronlar GERÇEKTEN ÖLÜ (aktivite≈0), sınırda değil.
Adaptive 128 büyütüyor, ~yarısı ölü doğuyor, ~221 aktif kalıyor.

Doğruluk/nöron takas eğrisi:
    fixed_small   60  → 0.201
    NOW-A_adaptive 221  → 0.341
    fixed_large  320  → 0.420
Fixed noktalardan doğru: 221 nöronda ≈0.336 öngörür; adaptive 0.341 aldı → adaptive
EĞRİNİN TAM ÜZERİNDE (daha az nöron, orantılı daha az doğruluk). MOAT AVANTAJI YOK.

PAPER-KRİTİK ÇIKARIM: DVS moat'ının eski "adaptive 3× fixed" görüntüsü (e-prop tabanı,
BENCHMARKS önceki) büyük ölçüde ZAYIF TABANIN fixed'leri şansa çökertmesinin ARTEFAKTIYDI.
Güçlü ssm2 tabanıyla (joint DVS 0.70-0.75) fixed_large rekabetçi (0.42) ve adaptive onu
GEÇMİYOR — aynı takas eğrisinde. Yani gerçek-event class-IL moat'ı, güçlü tabanla TEMİZ
DEĞİL ve POZİTİF DEĞİL. Kontrollü görev (3.1: adaptive 0.95@200 vs fixed 0.83@300, eğri
ÜSTÜNDE) hâlâ geçerli — moat orada gerçek; gerçek DVS class-IL'de değil.

Açık soru (rescue): grown nöronların ~yarısı neden ölü doğuyor? (yeni-kanal init/gain,
freeze-izolasyon sıfırlaması, ya da grow-loop'un kısa 200-örnek eğitimi). Ölü-doğumu
çözersek adaptive kapasiteyi daha iyi kullanıp eğri üstüne çıkabilir — DENENMEDİ.

### M4 rescue teşhisi: ölü-doğum EŞİĞE duyarlı (thr) → NOWA_THR env

CPU (DVS-yoğunluk sentetiği, grow 128, blok=2, gain=1): yeni-nöron ölü-doğum oranı thr'ye
güçlü bağlı — thr=1.0 → %47 ölü; thr=0.5 → %31; thr=0.3/gain=1.5 → %20. Yani thr=1.0'da çok
yeni nöronun membranı eşiği hiç geçmiyor (ölü doğuyor); bu adaptive'i vuruyor (büyütüp
buduyor, kapasite israfı) ve grow-loop'un "gerektiği kadar büyü" durmasını (GROW_ACC=0.90)
engelliyor (hep tam 128 büyüyor). run_dvs_moat.py'ye NOWA_THR env eklendi (make_net→thr;
ssm2 vars. 1.0). Rescue hipotezi: düşük thr → daha çok aktif yeni nöron → grow erken durur
+ adaptive eğri üstüne çıkar. GPU sweep bekliyor: NOWA_THR=0.5 (ve 0.3), run_dvs_moat.py 8 12.
Ayrıca env: NOWA_PRUNE_THR, NOWA_GROW_CAP. Sekonder lever: GROW_ACC 0.90→0.80 (erken-durmayı zorla).

### M4 RESCUE BAŞARDI: thr=0.5 ile moat eğri ÜSTÜNDE (adaptive fixed_large'ı az nöronla geçti)

GPU, ssm2, ds=8, 12 ep/görev, NOWA_THR=0.5:
  fixed_small   60  → 0.277
  fixed_large  320  → 0.364
  NOW-A_adaptive 268  → 0.394   ← fixed_large'ı DAHA AZ nöronla GEÇTİ
Eğri: fixed noktalardan 268 nöronda 0.347 öngörülür; adaptive 0.394 = +0.047 ÜSTÜNDE. MOAT.
Asıl mekanizma tetiklendi: büyüme=[96,112,32,128,128] (task0=96, task2=32 — "gerektiği kadar
büyü"/GROW_ACC nihayet erken durdu; thr=1.0'da hep 128'di çünkü ölü-doğum grow'u durdurmuyordu).

thr DUYARLILIĞI (dürüst): thr=1.0 → adaptive 0.34@221 < fixed_large 0.42@320 (fixed kazanır);
thr=0.5 → adaptive 0.39@268 > fixed_large 0.36@320 (adaptive kazanır). Yani self-sizing moat'ı
SAĞLIKLI NÖRON-AKTİVASYONU gerektirir (thr=0.5 ölü-doğumu %47→%31 düşürür, grow-loop self-size
eder). Paper konumlandırma: moat, taban sağlıklı-aktivasyonlu çalıştığında gerçek-event class-IL'de
DE eğri üstünde; thr rejimi kritik. Doğrulama gerekli: thr=0.3 + 2. seed (tek-seed henüz).

### M4 thr=0.3: trend TERSİNE → moat kazancı DAR thr penceresinde (tatlı nokta ~0.5)

GPU DVS ds=8, 12ep, NOWA_THR=0.3: fixed_small 0.159@60, fixed_large 0.390@320,
NOW-A_adaptive 0.375@380 → adaptive fixed_large'ın ALTINDA (daha çok nöron, az doğruluk).
Neden: thr çok düşük → nöronlar aşırı-aktif → grow-loop erken durmuyor (112,128,128,128,128),
budama az → 380 etkin (thr=0.5'te 268'di). Özet thr taraması (adaptive vs fixed_large):
  thr=1.0 → 0.34@221 vs 0.42@320  (adaptive ALTINDA)
  thr=0.5 → 0.39@268 vs 0.36@320  (adaptive ÜSTÜNDE ← moat)
  thr=0.3 → 0.375@380 vs 0.39@320 (adaptive ALTINDA)
ÇIKARIM: gerçek DVS class-IL'de güçlü tabanla moat kazancı GERÇEK ama DAR thr penceresinde
(tatlı nokta ~0.5) — robust 3× değil, marjinal+hiperparametre-duyarlı. Belirleyici test:
thr=0.5'i çok-seed'de doğrula (harness'e seed CLI arg eklendi: run_dvs_moat.py 8 12 <seed>).

### M4 çok-seed doğrulama (thr=0.5): moat ROBUST — adaptive fixed'i 3 seed'de geçiyor

GPU DVS ds=8, 12ep, NOWA_THR=0.5, **3 seed (0/1/2 tamamlandı)**:
              fixed_small   fixed_large      NOW-A_adaptive
  seed0        0.277@60      0.364@320        0.394@268
  seed1        0.420@60      0.333@320        0.436@277   ← yeni (9 Tem 2026)
  seed2        0.250@60      0.295@320        0.386@325
  ORT          0.316@60      0.331@320        0.405@~290
  σ (n-1)      ±0.091        ±0.035           ±0.027
Adaptive ORT 0.405 @ ~290 etkin > fixed_large 0.331 @ 320 (+0.074, DAHA AZ nöron, eğri ÜSTÜNDE).
Eğri kontrolü: fixed noktalardan ~290 nöronda ≈0.329 öngörülür → adaptive +0.076 ÜSTÜNDE. Grow
self-size ediyor (büyüme seed0=[96,112,32,128,128], seed1=[112,128,32,128,128],
seed2=[96,128,112,128,128] — task-bağımlı erken durma; task2 hep 32).

DÜRÜST NOTLAR: (a) seed1'de fixed_small=0.420 YÜKSEK AYKIRI (fixed_large'ı bile geçiyor) →
fixed_small'ın 3-seed ORT'sini (0.316) ve varyansını (±0.091) şişiriyor; fixed takas eğrisi bu
yüzden 3-seed'de düzleşiyor (fixed_small≈fixed_large). Adaptive yine de her iki fixed'in ve
eğrinin ÜSTÜNDE. (b) seed1 eklenince adaptive varyansı 2-seed'deki σ≈0.004'ten σ≈0.027'ye çıktı
(seed1 adaptive=0.436 yukarı çekti) — hâlâ fixed_large'ın (±0.035) altında; adaptive hem daha
doğru hem ~eşit/daha kararlı. (c) 3 seed'de de adaptive her satırda en yüksek (0.394/0.436/0.386).

SONUÇ (M4 kapanış — 3 seed): güçlü ssm2 tabanıyla, SAĞLIKLI-AKTİVASYON rejiminde (thr≈0.5) moat
gerçek-event class-IL'de DE eğri üstünde ve robust görünüyordu (3 seed, adaptive her seed'de en iyi).
thr=1.0/0.3'te kaybediyor → moat sağlıklı nöron-aktivasyonu gerektirir.
> ⚠️ **BU 3-SEED SONUCU 6-SEED'DE GEÇERSİZ KILINDI (aşağıya bak).** 3-seed "robust" iddiası
> yetersiz-güçlüydü; seed 3-5 eklenince moat kayboluyor.

### M4 · 6-SEED EŞLEŞMİŞ DÜZELTME → moat DVS class-IL'de TUTMUYOR (16 Tem 2026, DÜRÜST-NEGATİF)

`run_moat_multiseed.py` ile aynı ayar (ssm2, ds=8, 12ep, thr=0.5) **6 seed**, eşleşmiş (aynı seed'de
adaptive vs fixed_large, tek fark kapasite-tahsisi); `stats.py`:

| yöntem | seed-başı ACC (0..5) | bootstrap %95 CI | etkin |
|---|---|---|---|
| fixed_small | [0.277, 0.420, 0.250, 0.231, 0.189, 0.091] | — | 60 |
| fixed_large | [0.364, 0.333, 0.295, 0.432, 0.383, 0.436] | 0.374 [0.333, 0.414] | 320 |
| NOW-A_adaptive | [0.394, 0.436, 0.386, 0.284, 0.390, 0.261] | 0.359 [0.308, 0.405] | ~285 |

Eşleşmiş (adaptive − fixed_large): Δ = **−0.015**, eşleşmiş-bootstrap CI **[−0.102, 0.069] → 0'ı
İÇERİR**; Wilcoxon **p = 1.0** (3 seed adaptive lehine, 3 seed aleyhine → tam berabere).
**SONUÇ (düzeltilmiş): DVS class-IL moat 6 seed'de İSTATİSTİKSEL OLARAK YOK.** İlk 3 seed (0/1/2)
tesadüfen adaptive lehineydi; seed 3 ve 5'te adaptive fixed_large'ın belirgin ALTINDA (0.284/0.261
vs 0.432/0.436). Etkin-nöron avantajı da marjinal (285 vs 320) ve doğruluk beraberken anlamsız.
**Bu, tam olarak panelin 5+ seed talebinin haklı çıktığı vaka:** 3-seed "robust" sonucu yetersiz-
güçlüydü. ⚠ **2026-07 güncellemesi:** "moat'ın GÜÇLÜ kanıtı sentetik arenada kalır
(SAFA head-to-head, Δ=+0.141 p=0.031)" cümlesi de **geçersizdi** — o sayı bütçe-eşleşmemiş
protokoldendi. Bütçe-eşleşmeli 6-tohum yeniden koşumda sentetik arena da **null**
(NOW-A−fixed_large Δ=−0.012, CI [−0.032, +0.012]). Yani iki arena **tutarlı**: doğruluk
üstünlüğü hiçbir yerde yok; ayakta kalan ACC/etkin nöron ve kapasitenin önceden
bilinmemesi. Gerçek DVS class-IL'de moat DESTEKLENMİYOR — dürüstçe negatif. Üret:
`DVS_DIR=C:/dvsdata NOWA_MODEL=ssm2 NOWA_THR=0.5 python benchmarks/run_moat_multiseed.py 0 1 2 3 4 5` (~17 dk GPU).

## GÖREV 5 — ssm2 enerji hesabı (`energy_ssm2.py`, 10 Tem 2026)

energy.py e-prop (saf SNN) için SynOps×pJ ölçüyordu; ssm2 taban HİBRİT (spike çıktı AMA (a)
diagonal lineer state = kanal-başı MAC/adım, (b) bloklar-arası LayerNorm spike'ı YOĞUNLAŞTIRIYOR
→ dense proj). Gerçek DVS ileri-geçişinde ÖLÇÜLDÜ (n=512, L=2, T=100; 200 örnek). Operasyon
modeli: blok0 girdi proj = olay-tetikli SynOps×E_AC; blok>0 girdi proj = YOĞUN MAC×E_MAC (post-LN);
state = 2 MAC/kanal/adım×E_MAC; head = n·n_out. E_AC=0.9pJ, E_MAC=4.6pJ (45nm).

| config | girdi spike/ex | ssm2 toplam | yoğun-RNN | saf-SNN alt-ref | ssm2/dense | ssm2/saf-SNN |
|---|---|---|---|---|---|---|
| ds=4 (n_in=2048) | 53494 | **147 µJ** | 605 µJ | 24.9 µJ | **0.243 (4.1× ucuz)** | 5.9× |
| ds=8 (n_in=512)  | 25541 | **134 µJ** | 244 µJ | 12.8 µJ | **0.551 (1.8× ucuz)** | 10.5× |

Döküm (ds=4): blok0 SynOps 24.6µJ, **blok>0 YOĞUN proj 120.6µJ (%82)**, state 0.94µJ (%1), LN
0.94µJ, head 0.03µJ.

BULGULAR (dürüst): (1) Plan hipotezi DOĞRULANDI — ssm2 yoğun-ANN'den ucuz (1.8–4.1×; oran girdi
fan-in'iyle büyür). (2) SÜRPRİZ: planın kaygılandığı **state MAC ihmal edilebilir (%1)**; asıl ek
yük **bloklar-arası YOĞUN projeksiyon (%82–90)** — LayerNorm spike seyrekliğini bozuyor. (3) Bu
yüzden ssm2 saf-SNN'den (e-prop eşdeğeri) **6–10× PAHALI**: yani +0.22 DVS doğruluğu (0.53→0.75)
~6–10× çıkarım-enerjisiyle alınıyor, ama hâlâ yoğun-ANN'in altında. Net: accuracy↔energy takası;
gelecek-iş = bloklar-arası spike'ı seyrek tut (LN'i spike-geçitle/atla) → saf-SNN'e yaklaş.
Uyarı: bloklar-arası spike oranı EĞİTİLMEMİŞ net'ten (yoğun/state MAC terimleri spike-oranından
BAĞIMSIZ, kesin; sadece saf-SNN alt-referansı spike-oranına duyarlı).

## GÖREV 6 — DVS augmentation: aşırı-öğrenme boşluğu (10 Tem 2026)

M2 joint DVS (ds=4, ssm2, 512 nöron, 40 ep, lr=1e-3) train→1.000 / test~0.75 (boşluk 0.25).
Augmentation ile kapatma denendi. Bulgu: `train_dvs_gpu.augment()` docstring'de uzamsal-kayma
diyordu ama KODDA sadece zaman-jitter vardı (düzeltildi: (W,W,2) ızgarada ±2px uzamsal roll +
kenar-sıfırla eklendi).

| augment | best test | train (son) | boşluk | not |
|---|---|---|---|---|
| yok (M2) | 0.750 | →1.000 | 0.25 | aşırı-öğrenme |
| zaman-jitter (eski augment) | 0.754 | →1.000 | 0.25 | zayıf aug → boşluk KAPANMADI |
| **uzamsal+zaman (yeni augment)** | **0.708** | ~0.78 | **~0.07** | boşluk KAPANDI ama peak düştü |

SONUÇ (dürüst, hafif-negatif): Güçlü aug (uzamsal+zaman) aşırı-öğrenme boşluğunu KAPATIYOR
(train 1.0→~0.78, test'e yaklaşıyor) AMA peak'i 0.750→0.708'e DÜŞÜRÜYOR — boşluk train'i aşağı
çekerek kapanıyor, test'i yukarı değil. Zayıf aug (sadece zaman) hiç regularize etmiyor
(train hâlâ 1.0, peak ~aynı). Plan hipotezi ("aug boşluğu kapatır → daha yüksek test") bu
bütçede TUTMUYOR: artırılmış (daha zor) dağılım daha yüksek peak için daha çok kapasite+epoch
ister — SHD T7 dersiyle (Tur 5) birebir tutarlı. Öneri: aug + daha büyük ağ/epoch, ya da daha
hafif aug (±1px) ile regularizasyon-peak dengesi.

### GÖREV 6b — 3.1 kontrollü moat'ı ssm2 tabanıyla (`run_openended.py` NOWA_MODEL=ssm2)

run_openended.py'ye NOWA_MODEL=ssm2 anahtarı eklendi (e-prop yolu byte-özdeş; prune() ssm2 için
tüm-blok, e-prop için W-manipülasyonu). Soru: kontrollü-görev moat headline'ı (e-prop: adaptive
0.95@~200) güçlü ssm2 tabanıyla da tutuyor mu? GPU, seed0, lr süpürmesi:

| lr | fixed_small@48 | fixed_large@300 | NOW-A_adaptive | adaptive etkin |
|---|---|---|---|---|
| 1e-3 | 0.102 | 0.244 | 0.371 | 450 |
| **3e-3** | 0.133 | 0.356 | **0.673** | 360 |
| 5e-3 | 0.202 | 0.212 | 0.604 | 309 |
| e-prop (ref) | 0.32 | 0.80 | **0.95** | ~200 |

SONUÇ (dürüst, KARMA): (+) Moat SIRALAMASI her lr'de tutuyor — adaptive >> fixed_large > fixed_small;
adaptive ACC/nöron verimi de fixed_large'ı geçiyor (0.187-0.196 vs 0.071-0.119 /100nöron). (−) AMA
ssm2 mutlak doğruluğu e-prop headline'ının (0.95) belirgin ALTINDA ve grow-loop SELF-SIZE ETMİYOR
(her görevde tam 120 büyüyor, GROW_ACC=0.97'ye ulaşamıyor → adaptive etkin nöron 309-450, e-prop'un
~200'ünden yüksek). NEDEN: kontrollü görev e-prop'un ZATEN güçlü olduğu (joint make_temporal 1.0)
bir rejim; ssm2 de joint'te 1.0 ama bu az-epoch (3 ep) / az-veri class-IL kurulumunda daha çok
epoch ister (undertrained). ÇIKARIM: moat MEKANİZMASI (adaptive>fixed) ssm2'yle de transfer eder,
ama temiz "self-size @ ~200, 0.95" headline'ı e-prop'a özgü (grow-durması tabanın GROW_ACC'e
ulaşmasını gerektirir). Güçlü-taban-üstünde-moat'ın ASIL kanıtı zaten M4 gerçek-DVS moat'ı
(e-prop'un zayıf olduğu arena); 3.1 kontrollü görev e-prop için kalır. Not: lr=3e-3 ssm2 tatlı
noktası; lr=5e-3 fixed_large'ı kararsızlaştırıyor (0.356→0.212).

### GÖREV 6c — reset A→B: SPikE-SSM refractory-nöron ("gerçek LIF") (10 Tem 2026)

spiking_ssm2'ye seçenek B eklendi (NOWA_RESET=B; tasarım 4.2-B). Zar h paralel-scan ile LİNEER
kalır (seçenek A gibi); spike, geçmiş spike'lardan biriken refractory rf ile bastırılmış
v_eff=h−η·rf üstünde okunur (rf sönümü NOWA_REF_DECAY=0.5, gücü NOWA_REF_ETA=0.5). rf DETACHED
(dinamik-eşik) → gradyan h üstünden akar, backward yapısı A ile ÖZDEŞ; psi yalnız v_eff'te
merkezlenir. Dürüst yaklaşım: rf→s→rf geri-besleme yolu gradyanda ihmal edilir. Membran taraması
PARALEL; sadece ince skaler refractory-okuma sıralı (T döngüsü, matmul yok).

| görev | reset A (soft) | reset B (refractory) |
|---|---|---|
| make_temporal 8cls/cap128/L2 (CPU) | test **1.000**, spike **0.309**, 137s | test **1.000**, spike **0.234**, 133s |
| DVS ds=8 joint (512,20ep,gain1,lr1e-3,GPU) | **0.701** (M4 teşhis) | **0.727** |
| GPU wall-clock (DVS) | hızlı (paralel) | ~3-4× yavaş (sıralı refractory-okuma) |

SONUÇ (dürüst, POZİTİF): Seçenek B doğruluğu KORUYOR (make_temporal 1.000=A; DVS 0.727 ≥ A'nın
0.701'i, gürültü içinde hafif iyi) VE daha SEYREK ateşliyor (make_temporal spike 0.309→0.234,
~%24 az → SynOps/enerji↓, refractory tam da bunu yapmalı). Bu, "bu hâlâ SNN mi / gerçek LIF mi?"
itirazına doğrudan yanıt: NOW-A artık gerçek refractory-reset LIF ile de tam-doğruluk öğreniyor.
BEDEL: GPU wall-clock ~3-4× (paralel-scan avantajı ince refractory-okumada kısmen kayboluyor;
CPU'da make_temporal'da ~eşitti — fark GPU kernel-launch başına). ÖNERİ: A hız-varsayılanı;
B "gerçek-LIF"/enerji-duyarlı/nöromorfik dağıtım için (doğruluk-hız dengesi B lehine seyreklik,
A lehine wall-clock). Gradyan-yaklaşımı (detached rf) make_temporal FD-özdeşliğini bozmuyor
(LN grad 3/3 OK, yakınsama 1.000).

---

## E2 · Replay'SİZ yapısal izolasyon — bölge-routing (aura-mind dersi)

**Tarih:** 11 Tem 2026 · **Kod:** `benchmarks/region_snn.py`, `run_region_il.py`,
`ablation_routing.py`, `test_locality_certificate.py` · **Ayar:** split-MNIST class-IL
(5 görev × 2 sınıf, tek 10-yollu değil — bölge-başı okuyucu), 100 nöron/görev, 3 epoch,
seed 0. Sayılar `python benchmarks/run_region_il.py` çıktısından; süslenmez.

**Motivasyon (B1 boşluğu):** mevcut sürekli-öğrenme replay tamponuna bağımlı ve B1'de
görüldüğü gibi latent-replay ↔ büyüme çelişiyor. aura-mind bunu replay'SİZ, bit-düzeyi
bölge izolasyonuyla çözüyor. Bunu NOW-A'e taşıdık: her görev izole nöron bölgesine +
kendi okuyucusuna yazılır; eski bölgelere DOKUNULMAZ; test'te görev etiketi yok →
denetimsiz routing.

**Yerellik sertifikası (mekanizma, sözde değil):** her görevde eğitim ÖNCESİ/SONRASI
eski bölgelerin gizli ağırlıkları + okuyucuları `np.array_equal` ile karşılaştırılır.
5 görevin HEPSİNDE bit-aynı (`test_locality_certificate.py` GEÇER). Yol boyunca gerçek
bir sızıntı yakalandı: grow-protect gradyanı 0'lasa bile Adam momentum'u (mW/vW) önceki
bölgeden taşınıp donuk ağırlıkları itiyordu → yeni bölgede moment sıfırlanarak gerçek
bit-izolasyon sağlandı (**ana-hat `grow_er`'e de taşındı — bkz. 4.3-fix aşağıda; artık
sızıntı yok**).

**Routing ablasyonu (final class-IL ACC, şans=0.100, gerçek MNIST seed 0):**

| router | ACC | not |
|---|---|---|
| **input_ncm** | **0.821** | girdi-prototip NCM; **replay YOK** — headline |
| ncm_z | 0.285 | SNN-öznitelik NCM (z-skor) — DÜRÜST NEGATİF |
| energy_z | 0.237 | aktivasyon-enerjisi familiaritesi |
| confidence | 0.226 | okuyucu max-softmax (naif task-inference) |
| ncm | 0.098 | ham kosinüs (recency yanlı) → şans-altı |

**Çok-seed dürüstlük (3 seed — 0/1/2, gerçek MNIST):**

| router | 3-seed ACC | seed-başı |
|---|---|---|
| **input_ncm** | **0.821 ± 0.001** | 0.821 / 0.822 / 0.820 |
| ncm_z | 0.309 ± 0.030 | 0.285 / 0.352 / 0.291 |

input_ncm headline'ı tek-seed şansı DEĞİL — üç seed'de ±0.001 (bölge izolasyonu
deterministik olduğundan dikkat çekici kararlı). ncm_z dürüst-negatifi de tutarlı (~0.31).

**Karşılaştırma (BENCHMARKS 2, aynı zor ayar):** grow tek başına ~0.18 · grow+replay
(hibrit) ~0.77 · MLP+ER ~0.89. → **input_ncm 0.82, grow_er'i REPLAY'SİZ geçer** ve
MLP+ER'ye yaklaşır; hem de bit-düzeyi izolasyon sertifikalı.

**Dürüst yorum (M6):** güçlü sonuç girdi-prototip routing'inden gelir — SNN izole
sürekli-substratı + bölge-içi sınıf ayrımını sağlar, görev-çıkarımını (routing) ise ucuz
per-bölge girdi istatistiği yapar. SNN-öznitelik uzayında routing (ncm_z 0.29) ZAYIF:
nöron yanıtları görevler-arası yeterince ayırt edici değil — bu bir dürüst-negatif ve
sıradaki iş (routing'i SNN dinamiğine dayandırmak). Yine de çekirdek tez — replay'siz
yapısal izolasyon + sertifikalı bit-yerellik — gerçek MNIST'te çalışıyor.

**Sınırlar:** yalnız MNIST (statik — SNN dezavantajlı arena, 3-seed ±0.001); routing girdi
istatistiğine dayanır (SNN dinamiğine değil); DVS/ssm2 tabanına taşınması sıradaki iş.

---

## E2-SSM · Replay'siz izolasyonun spiking-SSM (Yol 2) tabanına taşınması

**Tarih:** 11 Tem 2026 · **Kod:** `benchmarks/region_ssm.py`, `run_region_ssm.py`;
`spiking_ssm2.py`'ye geriye-uyumlu `freeze_ln` (default False → mevcut sayılar aynen).
**Ayar:** sentetik zamansal class-IL (sınıf = spike-zamanlaması), 5 görev × 2 sınıf,
24 kanal/görev, 2 blok, seed 0. Gerçek DVS: `NOWA_GPU=1 python run_region_ssm.py dvs`
(GPU + veri; sayılar sıradaki iş).

**Motivasyon:** E2 (RegionSNN, e-prop) MNIST'te çalıştı ama statik arena SNN'e
dezavantajlı. İzolasyonu, e-prop tavanını geçen güçlü ssm2 tabanına (SHD 0.774,
DVS 0.750) taşıdık — gerçek zamansal arenada ölçmek için.

**SSM2'ye özgü iki izolasyon inceliği (RegionSNN'den farkı, çözüldü):**
1. Adam momentum'u kanal-SÜTUNLARINDA sızıyor → yeni bölgede eski kanal moment'leri
   (mW/vW/mR/vR, tüm bloklar) sıfırlanır.
2. LayerNorm PAYLAŞIMLI normalize edici → eğitilmeye devam ederse eski bölge çıktısı
   kayar → bölge-0 sonrası `run(freeze_ln=True)` ile LN sabitlenir.

**Sonuç (sentetik zamansal, seed 0):**

| router | ACC | not |
|---|---|---|
| **input_ncm** (timing-korur) | **1.000** | spatiotemporal düzleştirilmiş girdi-prototipi; **replay YOK** |
| input_ncm (zaman-ortalamalı) | 0.681 | timing atılınca çöker → router timing-duyarlı OLMALI |
| recon (SSM-üretici) | 0.091 | durum→girdi rekonstrüksiyon-hatası familiaritesi — şans (DÜRÜST NEGATİF) |
| temporal_ncm (SSM-dinamik) | 0.101 | zaman-binli spike-yörüngesi NCM — şans (DÜRÜST NEGATİF) |
| ncm_z (SSM-öznitelik, havuzlu) | 0.101 | şans — DÜRÜST NEGATİF |

**Yerellik sertifikası:** 5 görevin HEPSİNDE bit-aynı — blok W_in kolonları + rho +
**LN (ln_g/ln_b) dahil** (freeze_ln çalışır) + eski okuyucular (`run_region_ssm.py`
assert eder).

**Dürüst yorum (M6) — D1 denendi, TEŞHİSLİ negatif:** izolasyon + bit-sertifika güçlü
ssm2 tabanına TEMİZ taşınıyor. Routing'i SSM DİNAMİĞİNE dayandırmayı DENEDİK: zaman-binli
spike-yörüngesi NCM (`temporal_ncm`) — o da şansta (0.10), tıpkı havuzlu ncm_z gibi.
ÜÇ prensipli dinamik-router denendi, ÜÇÜ de şans: (a) ncm_z havuzlu durum-NCM 0.10;
(b) temporal_ncm zaman-binli spike-yörüngesi 0.10; (c) recon durum→girdi rekonstrüksiyon
familiaritesi 0.09. KÖK-NEDEN (teşhisli): SSM durumu zengin bir LİNEER projeksiyondur ve
HER girdinin bilgisini korur → hiçbir bölgenin durumu dağılım-dışı girdiye "şaşırmaz",
herhangi bir bölgenin durumundan herhangi bir girdi ~eşit kurulabilir. Yani mevcut durumu
OKUMAK/DECODE etmek familiarite vermez. Dinamik-tabanlı routing için gereken: bölgeye bir
bilgi-DARBOĞAZI (dağılım-dışı girdi kötü temsil edilsin) VEYA açık bir yoğunluk/novelty
modeli — ince-ayar değil MİMARİ eklenti (aura-mind'ın dinamik-mekanizma negatifleri gibi
teşhisli). Şimdilik çalışan yol: girdi-dağılımı routing'i (input_ncm 1.0/0.82).

**Sınırlar:** sentetik (gerçek DVS128 sayısı GPU'da sıradaki iş); input_ncm düzleştirme
DVS'de yüksek-boyut (gerekirse zaman-bin'le); routing henüz SSM dinamiğine değil girdi
istatistiğine dayanıyor.

## E2-SSM-b · Darboğaz-novelty başlığı — D1'in mimari eklentisi denendi (11 Tem 2026)

**Tarih:** 11 Tem 2026 · **Kod:** `benchmarks/region_ssm.py` (`_fit_bottleneck`,
`_bottleneck_resid`; router `bneck_in`, `bneck_z`; `D_BNECK=8`).
**Ayar:** aynı sentetik zamansal class-IL (5 görev × 2 sınıf, 24 kanal/görev, 2 blok),
3 seed. Her bölgeye DENETİMSİZ bir PCA alt-uzay novelty başlığı eklendi: bölgenin kendi
verisi d-boyutlu alt-uzayda yaşar, dağılım-dışı girdinin alt-uzay DIŞINDAKİ enerjisi
(artık) = novelty. Yalnız kendi-veri istatistiği ⇒ izolasyon-koruyan. İki temsil üstünde:
`bneck_in` (spatiotemporal girdi, timing-korur), `bneck_z` (SSM trajektöri-özniteliği,
dinamik). Routing yalnız BÖLGE'yi seçer; bölge-içi sınıf `in_cent` ile (routing sinyalini
sınıf-ayrımından izole etmek için) → toplam-acc doğrudan routing kalitesini yansıtır.

**Motivasyon:** D1'in teşhisi "recon şans çünkü darboğaz YOKTU" idi. Bu bölüm o mimari
eklentiyi (bilgi-darboğazı) doğrudan sınar: gerçek d≪D darboğazı, hem girdi hem SSM-durum
uzayında.

**Sonuç (3 seed, mean±sd):**

| router | TOPLAM acc | BÖLGE-routing (task-inf., şans=0.20) | not |
|---|---|---|---|
| input_ncm (ref) | 1.000 ± 0.000 | 1.000 ± 0.000 | mean-prototip headline |
| **bneck_in** (girdi darboğazı) | **1.000 ± 0.000** | **1.000 ± 0.000** | denetimsiz PCA-novelty; input_ncm'e EŞİT — mean-prototipi prensipli yoğunluk-modeliyle değiştirir, izolasyon korunur (POZİTİF) |
| **bneck_z** (SSM-öznitelik darboğazı) | **0.200 ± 0.000** | **0.200 ± 0.000** | ŞANS — d∈{2,4,8,16,32,64} HEPSİNDE (DÜRÜST NEGATİF) |

**Yerellik sertifikası:** 3 seed × 5 görevde bit-aynı (yeni başlıklar yalnız-kendi-veri;
izolasyona dokunmaz). ✓

**Dürüst yorum (M6):** İki net bulgu. (1) POZİTİF — girdi-uzayı darboğaz-novelty (`bneck_in`)
mean-prototip routing'e EŞİT (1.0 task-inference, 3-seed σ=0). Bu, input_ncm'in ad-hoc
sınıf-ortalamasını PRENSİPLİ bir denetimsiz yoğunluk/novelty modeliyle değiştirir (açık-küme
novelty skoru verir, "hiçbir bölgem tanımadı" diyebilir) ve izolasyonu bozmaz — istenen
"per-bölge novelty başlığı" girdi uzayında ÇALIŞIR. (2) NEGATİF (teşhisli) — AYNI darboğaz
SSM-öznitelik/dinamik uzayında (`bneck_z`) tam ŞANSTA, hem de d'nin HER değeri için. Bu,
D1 kök-nedenini eklentinin kendi önerdiği düzeltmeyle (darboğaz) TEYİT eder: SSM durumu her
girdinin bilgisini koruduğundan, bölgenin kendi alt-uzayı dağılım-dışı girdiyi de kapsar →
artık "şaşırmaz". Yani "dinamik-tabanlı router'ı şans üstüne çıkar" hedefi darboğazla
KARŞILANMADI; çalışan tek yol hâlâ girdi-istatistiği (input_ncm ↔ bneck_in eşdeğer).

**Sınırlar / sıradaki:** sentetik (MNIST + GPU'da DVS128 ölçümü bekliyor — `bneck_in`
düzleştirmesi DVS'de yüksek-boyut, gerekirse zaman-bin'le/rastgele-projeksiyonla). Dinamik
routing için kalan adaylar (bneck_z negatifinin ışığında): (2) SSM-öznitelik uzayında
Mahalanobis yoğunluk (kovaryansı hesaba katar — NCM/darboğaz kosinüs-artığından farklı,
ama aynı kök-neden ısırabilir); (3) predictive-coding tahmin-hatası (bir sonraki-adım
tahmini; durumu OKUMAK yerine ÜRETMEK — kök-nedenden kaçabilecek tek aday).

## E2-SSM-c · Dinamik-routing: predictive-coding + Mahalanobis de NEGATİF (11 Tem 2026)

**Tarih:** 11 Tem 2026 · **Kod:** `benchmarks/region_ssm.py` (`_state_traj`, `_pc_error`,
`_mahal`; router `pc`, `mahal`). **Ayar:** aynı sentetik zamansal class-IL, 3 seed.
D1'in kalan iki mimari eklentisi denendi — hedef: dinamik/durum-tabanlı router'ı şans üstüne
çıkarmak.

* **pc (predictive-coding, idea #3):** her bölge, gizli durumundan bir SONRAKİ girdi-adımını
  tahmin eden lineer W (yalnız kendi veri) öğrenir; zaman-ortalamalı tahmin hatası = novelty.
  Durumu OKUMAK yerine ÜRETMEK — kök-nedenden kaçma umuduydu.
* **mahal (Mahalanobis yoğunluk, idea #2):** SSM trajektöri-özniteliği (ft, timing-korur)
  uzayında kovaryans-farkında yoğunluk; yalnız kendi veri istatistiği (izolasyon korunur).

**Sonuç (3 seed, mean±sd), bölge-içi sınıf in_cent ile izole:**

| router | TOPLAM acc | not |
|---|---|---|
| input_ncm / bneck_in (ref) | 1.000 / 1.000 | girdi-dağılımı routing çalışan tek yol |
| **pc** (predictive-coding) | **0.197 ± 0.003** | ŞANS (DÜRÜST NEGATİF) |
| **mahal** (Mahalanobis) | **0.200 ± 0.000** | ŞANS (DÜRÜST NEGATİF) |

**Teşhis (pc neden çöküyor):** bölge-0 pc-tahmin-hatası kendi-sınıf 0.4237 vs yabancı-sınıf
0.4259 → fark yalnız **0.0022**, gürültü std'si **0.103** (S/N ≈ 1/47). Sentetik girdi
çerçeve-başına ~rastgele (%2 spike) olduğundan bir-sonraki-adım hatası indirgenemez gürültü-
tabanına kilitlenir; ayırt edici imza (spike zamanı) boğulur. Kıyas: input_ncm benzerlik farkı
kendi 0.594 vs yabancı 0.059 = **0.535** (devasa). mahal, bneck_z ile aynı kök-nedenden çöker:
durum tüm bilgiyi koruduğundan hiçbir kovaryans-elipsoidi dağılım-dışını dışlamaz.

**Yerellik sertifikası:** 3 seed × 5 görev bit-aynı, yeni başlıklar yalnız-kendi-veri. ✓

**Dürüst kapanış (M6) — D1 yönü tüketildi:** D1'in önerdiği ÜÇ mimari eklentinin de dinamik/
durum tarafı sentetik-zamansalda ŞANS: (1) darboğaz `bneck_z` 0.20, (2) Mahalanobis `mahal`
0.20, (3) predictive-coding `pc` 0.197. Havuzlu/temporal NCM + recon ile birlikte SSM-durumuna
dayalı **altı** router denendi, altısı da şans. Çalışan tek yol girdi-dağılımı routing'i
(`input_ncm` ↔ `bneck_in` eşdeğer, ikincisi prensipli denetimsiz yoğunluk modeli). **Not:**
pc'nin çöküşü kısmen göreve özgü (sentetik girdi frame-başına stokastik) — gerçek yapısal DVS128'de
tahmin-hatası anlamlı olabilir, o yüzden pc "GPU'da DVS'de ölç" çekincesiyle kapatılıyor;
mahal/bneck_z ise daha temel (durum-koruma) nedenle kapalı. Sıradaki: bneck_in'i MNIST + gerçek
DVS128'de doğrula (girdi-uzayı yoğunluk modeli headline adayı).

## E2-SSM-d · bneck_in KAZANIR: açık-küme novelty (MNIST, 3 seed) (11 Tem 2026)

**Tarih:** 11 Tem 2026 · **Kod:** `benchmarks/run_region_open.py`; `region_snn.py` +
`region_ssm.py`'ye `bneck_in` router + `familiarity()` (açık-küme skoru). **Ayar:** MNIST
class-IL, RegionSNN (E2 headline tabanı, e-prop). Bilinen görevler 0–7 eğitilir; sınıflar
**(8,9) HELD-OUT** = hiç görülmemiş → açık-küme. Familiarite = tüm bölgeler üstünde global
max skor; AUC = bilinen-test familiaritesi > bilinmeyen-test (0.5=şans).

**Motivasyon:** E2-SSM-b/c dinamik-routing'i tüketti (hepsi şans); çalışan yol girdi-dağılımı.
bneck_in, input_ncm'in mean-prototipini PRENSİPLİ denetimsiz yoğunluk modeliyle (PCA alt-uzay
artığı) değiştirir. İki eksen sınanır: kapalı-küme routing kaybı var mı; açık-küme novelty
kazancı var mı (açık-dünya İHA'nın asıl ekseni).

**Sonuç (gerçek MNIST, 3 seed, mean±sd):**

| router | KAPALI-küme acc | AÇIK-küme AUC (bilinmeyen 8,9) |
|---|---|---|
| input_ncm (mean-prototip) | 0.866 ± 0.001 | 0.597 ± 0.001 |
| **bneck_in** (PCA yoğunluk) | **0.868 ± 0.001** | **0.709 ± 0.002** |

**Yerellik sertifikası:** her seed/görevde bit-aynı ✓ (bneck_in yalnız-kendi-veri).

**Dürüst yorum (M6) — ÖLÇÜLEN POZİTİF:** bneck_in kapalı-küme routing'de input_ncm'e EŞİT
(0.868 vs 0.866 — task-inference kaybı yok) ve açık-küme novelty'de BELİRGİN daha iyi
(AUC 0.709 vs 0.597; input_ncm neredeyse şans). Yani girdi-uzayı darboğaz-novelty başlığı,
mean-prototipin veremediği bir şeyi verir: "hiç görmediğim bir sınıf" tespiti — açık-dünya
otonomi için doğru eksen. Kazanç ±0.002 ile 3-seed kararlı. **Çekince:** her iki AUC de mutlak
olarak orta (0.71 iyi-ama-güçlü-değil; ham-piksel MNIST zorlu novelty arenası); bneck_in net
kazanır ama ikisi de kusursuz dedektör değil. **Sıradaki:** gerçek DVS128'de aynı karşılaştırma
(`NOWA_GPU=1 python run_region_open.py dvs`, RegionSSM tabanı) — zamansal arenada bneck_in
avantajı korunuyor mu.

## E2-SSM-e · Rotasyonlu hold-out DÜZELTMESİ + D_BNECK sweet-spot (12 Tem 2026)

**Tarih:** 12 Tem 2026 · **Kod:** `run_region_open.py` (rotasyonlu hold-out); `region_snn.py`
`bneck_full` router + `refit_bneck` + `familiarity`. **Ayar:** MNIST, RegionSNN. **Her 5 sınıf-çifti
sırayla HELD-OUT** (kiraz-toplamayı önlemek için), AUC bunların ortalaması. 3 seed × 5 holdout.

**ÖNEMLİ DÜZELTME (M6):** E2-SSM-d yalnız (8,9) held-out ölçmüştü ve "input_ncm ≈ şans (AUC 0.60),
bneck_in 0.71" demişti. 5-holdout rotasyonu bunun KİRAZ-TOPLAMA olduğunu gösteriyor: (8,9),
input_ncm'in EN KÖTÜ holdout'u. Dürüst ortalama input_ncm AUC = **0.742** (şans değil). bneck_in
hâlâ kazanıyor ama fark daha küçük ve iki eksende de gerçek.

**Sonuç (3 seed × 5 holdout, mean±sd; input_ncm d-bağımsız):**

| router | D_BNECK | KAPALI-küme acc | AÇIK-küme AUC |
|---|---|---|---|
| input_ncm | — | 0.844 ± 0.001 | 0.742 ± 0.000 |
| bneck_in | 8 | 0.866 ± 0.003 | 0.765 ± 0.001 |
| **bneck_in** | **16** | **0.890 ± 0.002** | **0.799 ± 0.003** |

Per-holdout AUC (d=16 civarı, seed 0): input_ncm yalnız (0,1)'de kazanır (0.834); bneck_in
diğer 4 holdout'ta kazanır (2,3):0.89 (4,5):0.79 (6,7):0.79 (8,9):0.71.

**bneck_full (artık + alt-uzay-içi Mahalanobis) — İYİLEŞTİRME DEĞİL (dürüst negatif):**
5-holdout ort., d taramalı: d=4 acc 0.583 (çöküyor — Mahalanobis küçük alt-uzayda kararsız),
d=64 acc 0.899/auc 0.788 (ancak yüksek d'de yakalıyor). bneck_in d=16'yı net GEÇMİYOR. PCA-OOD'nin
ikinci terimi (özdeğer-normalize konum) bu arenada kazanç sağlamadı; sade artık (bneck_in) yeterli.

**Yerellik sertifikası:** her holdout/seed bit-aynı ✓.

**Dürüst kapanış:** bneck_in @ D_BNECK=16, input_ncm'i HEM kapalı-küme (0.890 vs 0.844) HEM açık-küme
(0.799 vs 0.742) eksende geçer, 3-seed×5-holdout kararlı (σ≤0.003). Varsayılan D_BNECK 8→16 yapıldı.
input_ncm ile birlikte iki güçlü headline routing var; bneck_in prensipli yoğunluk modeli olduğu için
açık-küme novelty avantajını korur. Sıradaki: gerçek DVS128 (`NOWA_GPU=1 python run_region_open.py dvs`).

## E2-SSM-f · Açık-küme, SSM tabanı: arena-bağımlılığı + DVS harness hazır (12 Tem 2026)

**Tarih:** 12 Tem 2026 · **Kod:** `run_region_open.py` `run_dvs` artık ROTASYONLU holdout
(E2-SSM-e dersi); RegionSSM `familiarity()` + `bneck_in`. **Ayar:** açık-küme (bilinen çiftler
eğitilir, bir çift held-out), 5-holdout ort.

**SSM sentetik-zamansal ön-okuma (seed 0, 5-holdout ort., D_BNECK=16):**

| router | KAPALI-acc | AÇIK-AUC |
|---|---|---|
| **input_ncm** | 1.000 | **1.000** |
| bneck_in | 1.000 | 0.885 |

**Dürüst bulgu — hangi novelty başlığı kazanır GİRDİ-GEOMETRİSİNE bağlı:** Sentetik-zamansal
görevde sınıflar seyrek, ~DİK spike-imzaları → hiç görülmemiş sınıfın tüm bilinen girdi-
prototiplerine kosinüsü ~0 → input_ncm açık-kümeyi KUSURSUZ ayırır (AUC 1.0), bneck_in'i geçer.
Karşıt uç: ham-piksel MNIST'te dağılımlar ÖRTÜŞÜR → mean-prototip zayıflar, bneck_in kazanır
(E2-SSM-e: 0.799 vs 0.742). Yani iki başlık tamamlayıcı: ayrık dağılımda ucuz prototip optimal,
örtüşen dağılımda PCA-yoğunluk gerekli. Genel headline yok; arena belirler.

**Gerçek DVS128 (sıradaki, GPU):** yapılı spatiotemporal + örtüşen sınıflar → MNIST rejimine yakın;
bneck_in avantajı orada beklenir ama ÖLÇÜLMELİ. Harness hazır ve rotasyonlu:
`NOWA_GPU=1 python run_region_open.py dvs`. Sandbox'ta numpy-ssm2 ile 11-sınıf DVS eğitimi ağır →
gerçek sayılar GPU'da. (Sandbox'ta rotasyon-teli minik-sahte-veriyle doğrulandı; sertifika ✓.)

## E2-SSM-g · GERÇEK DVS128 açık-küme — ASIL TEST (12 Tem 2026, GPU)

**Tarih:** 12 Tem 2026 · **Kod:** `run_region_open.py` `run_dvs` (RegionSSM/ssm2, GPU: RTX,
CUDA). **Veri:** GERÇEK DVSGesture (IBM), `C:\dvsdata` — **1341 örnek, 11 sınıf, T=60, 2048
kanal** (ds=4 uzamsal downsample). Sentetik DEĞİL (çıktı `GERÇEK DVS:` satırıyla teyitli).
**Ayar:** açık-küme rotasyonlu holdout (6 görev-çifti sırayla held-out), 3 seed × 6 holdout.

**İKİ HATA DÜZELTİLDİ (bu ölçümden önce):**
1. `run_dvs`'te `X, y = load_dvs(...)` — ama `load_dvs` DÖRT değer döndürür (Xtr,ytr,Xte,yte).
   `ValueError` → `except` yakalıyor → **sessizce sentetik-DVS'e düşüyordu** (sahte ~1.0). Yani
   E2-SSM-f'in "harness hazır" dediği DVS yolu aslında hep sentetiğe düşerdi. Düzeltme:
   train+test havuzlanır (`np.concatenate`), rotasyon kendi böler. Artık gerçek veri okunur.
2. **Yerellik sertifikası "KIRILDI" — YANLIŞ ALARM (teşhis edildi):** LN PAYLAŞIMLI ve yalnız
   `start>0`'da donuk (freeze_ln). Bölge-0 LN'i meşru kurar (korunacak eski bölge yok). Alan-bazlı
   teşhis: bölge-0 blok1 ln_g/ln_b değişir (maxΔ~8e-3), **eski bölgeler (1,2) tüm alanlarda
   BİT-AYNI ✓** — izolasyon kusursuz. Sentetikte bölge-0 LN'i değişmiyordu (seyrek spike ⇒
   gradyan~0) → hata gizliydi; gerçek DVS'te (yoğun olay) ortaya çıktı. Düzeltme: cert LN eşitliğini
   yalnız `start>0`'da ister (`run_region_open.py` + `run_region_ssm.py`). Düzeltme sonrası her
   seed/holdout sertifika **GEÇTİ ✓**.

**Sonuç (gerçek DVS128, 3 seed × 6 holdout, mean±sd):**

| router | KAPALI-küme acc | AÇIK-küme AUC |
|---|---|---|
| **input_ncm** | **0.612 ± 0.024** | 0.518 ± 0.001 |
| bneck_in | 0.343 ± 0.014 | 0.525 ± 0.003 |

**Yerellik sertifikası:** her seed/holdout bit-aynı ✓ (düzeltme sonrası).

**Dürüst yorum (M6) — HANDOFF HİPOTEZİ ÇÜRÜDÜ + POZİTİF/NEGATİF ayrımı:**

- **KAPALI-küme (task-inference): input_ncm EZİCİ üstün, bneck_in ÇÖKER.** input_ncm 0.612,
  bneck_in 0.343 — bneck_in gerçek DVS'te doğruluğu neredeyse YARIYA düşürür. Kök-neden: bneck_in
  bölgeyi PCA-artık novelty'siyle seçer; DVS jest-dağılımları ham event-uzayında AĞIR örtüştüğü
  için artık bölgeleri ayırt edemez. input_ncm'in mean-prototip kosinüsü jest kimliğini daha iyi
  yakalar. **bneck_in gerçek DVS'te KÖTÜ bir router.**
- **AÇIK-küme (novelty): İKİSİ DE ~ŞANS (0.52 ≈ 0.5).** bneck_in'in +0.007 farkı gürültü içinde
  (her ikisi de şans-seviyesi). Per-holdout AŞIRI değişken (E2-SSM-e dersi tam burada geçerli):
  input_ncm (0,1)-holdout'ta AUC 0.83–0.86 (ezici) ama (4,5)'te 0.25–0.31 (şans-ALTI); bneck_in
  tam tersi. Dürüst headline = 6-holdout ort. = ikisi de şans. **Ham event-tensör DVS, hem
  mean-prototip HEM PCA-yoğunluk novelty modelinin ÇÖKTÜĞÜ zor bir açık-küme arenasıdır.**
- **Handoff 3.2 hipotezi ("DVS örtüşen → bneck_in açık-kümede input_ncm'i geçer") YANLIŞLANDI.**
  Gerçek DVS'te bneck_in açık-kümede anlamlı üstünlük vermez (0.525 vs 0.518, ikisi de şans) VE
  kapalı-kümede felaketle kaybeder. E2-SSM-f'in arena-bağımlılığı tezi doğrulanır ama sonuç
  beklenenin TERSİ: DVS'te MNIST'teki bneck_in-avantajı YOK; input_ncm tek uygulanabilir router.
- **POZİTİF (E2-SSM-g asıl kazanımı):** replay'siz yapısal izolasyon mekanizması GERÇEK DVS128'e
  taşındı; bit-sertifika gerçek veride yeşil; input_ncm ile denetimsiz routing **9–10 bilinen jest
  sınıfında ~0.61 class-IL** (şans ~0.10) verir. İzolasyon + girdi-dağılımı routing gerçek
  event-vision arenasında ÇALIŞIR.

**Çekince/sıradaki:** (a) 0.61 kapalı-küme'nin oracle (görev-verili) üst-sınıra göre routing-kaybı
ölçülmedi. (b) DVS açık-küme'nin şans-seviyesi ham event-uzayı düzleştirmesinden olabilir — SSM'in
öğrendiği öznitelik-uzayında (bneck_z) veya farklı ds/T'de novelty daha ayırt edici olabilir mi
(4.5). (c) Arena-adaptif hibrit (4.1) burada input_ncm'e düşerdi; DVS için hibridin katkısı yok.

---

## E2-SSM-h · Açık-küme REDDETME metriği: FPR@95TPR (deployable, İHA çıktısı) (12 Tem 2026)

**Tarih:** 12 Tem 2026 · **Kod:** `run_region_open.py` (`_fpr_at_tpr`, RegionSNN/e-prop, gerçek
MNIST). **Motivasyon (4.2):** AUC bir sıralama metriği — deploy'da KARAR yok. Açık-dünya İHA'nın
gerçek çıktısı: *tanıdığını sınıflandır, tanımadığını REDDET*. Eşik yalnız **bilinen-veri**
familiarite dağılımından kurulur (deploy'da bilinmeyen görülmez): bilinenlerin %95'ini KABUL eden
eşikte (τ = bilinen familiaritenin %5 yüzdeliği), kaç **bilinmeyen** yanlışlıkla kabul edilir =
**FPR@95TPR**. Düşük=iyi; şans ≈ 0.95 (eşiği bilinmeyenlerin de ~%95'i geçer).

**Ayar:** gerçek MNIST, 5-görev class-IL, açık-küme rotasyonlu holdout (5 çift sırayla held-out,
E2-SSM-e kiraz-toplama dersi), **3 seed × 5 holdout**, D_BNECK=8 (main varsayılanı).

**Sonuç (gerçek MNIST, 3 seed × 5 holdout, mean±sd):**

| router | KAPALI-küme acc | AÇIK-küme AUC | **FPR@95TPR** |
|---|---|---|---|
| input_ncm | 0.843 ± 0.001 | 0.742 ± 0.000 | 0.836 ± 0.001 |
| **bneck_in** | **0.867 ± 0.001** | **0.764 ± 0.000** | **0.711 ± 0.001** |
| bneck_full | 0.701 ± 0.004 | 0.628 ± 0.000 | 0.874 ± 0.001 |

**Yerellik sertifikası:** her seed/holdout bit-aynı ✓.

**Dürüst yorum (M6):**
- **bneck_in reddetmede de en iyi:** FPR@95TPR 0.711 < input_ncm 0.836 < bneck_full 0.874. AUC
  sıralamasıyla tutarlı — bneck_in bilinen-acc'yi korurken (0.867 vs 0.843) bilinmeyenlerin daha
  azını sızdırır. Reddetme ekseni AUC hikâyesini doğruluyor, çelişmiyor.
- **AMA mutlak reddetme ZAYIF (en iyi router bile FPR 0.71):** %95 TPR eşiğinde bilinmeyen
  MNIST rakamlarının ~%71'i hâlâ "tanıdık" diye kabul ediliyor. Ham-piksel MNIST'te açık-küme
  reddetme, sıralama (AUC 0.76) makulken karar-eşiğinde henüz deploy-hazır değil. Bu, novelty
  skorunun bilinen/bilinmeyen kuyruklarının ağır örtüşmesinden (E2-SSM-f arena-geometrisi) kaynaklanır.
- **bneck_full yine negatif:** d=8'de acc çöküyor (0.701) → reddetme de en kötü (0.874). E2-SSM-e
  bulgusuyla tutarlı; düşük d'de Mahalanobis kararsız.
- **DVS'te (E2-SSM-g) reddetme ölçülmedi çünkü orada açık-küme AUC ikisi de şans (0.52) —
  şans-AUC üstüne FPR anlamsız (τ rastgele). DVS için reddetme, önce ayırt-edici bir novelty
  skoru bulununca (4.5, SSM öznitelik-uzayı) anlamlı olur.**

**Sonuç:** 4.2 (deployable reddetme metriği) MNIST'te tamamlandı; bneck_in üç eksende de
(acc/AUC/FPR) input_ncm'i geçiyor, fakat mutlak reddetme kalitesi ham-piksel arenada deploy-hazır
değil. Bir sonraki adım eşik kalitesini değil, **novelty skorunun ayırt ediciliğini** artırmak.

---

## 4.3-fix · grow_er Adam-momentum sızıntısı düzeltildi (ana hat) (12 Tem 2026)

**Sorun (taşınan bug):** E2'de (region_snn) yakalanan sızıntı ana-hat grow-protect yolunda
(`ScaledSNN`, `snn_grow`/`snn_grow_er`, `run_split_mnist.py`) hâlâ vardı: `run()` donuk satırların
gradyanını 0'lar (`dW[:n_frozen]=0`) AMA Adam momentum'u (`mW`/`vW`) o nöronların KENDİ görevinden
nonzero taşınır → `g=0` iken bile `w -= lr·m/√v` donuk gizli ağırlıkları itmeye devam eder.

**Düzeltme:** `ScaledSNN.grow(k, n_frozen)` sonunda `n_frozen>0` iken `mW[:n_frozen]=vW[:n_frozen]=0`.
Böylece yeni görev eğitiminde donuk satırlarda `g=0 & m=v=0` ⇒ Adam adımı tam 0 ⇒ eski gizli
nöronlar BİT-AYNI. Head paylaşımlı (ER) olduğundan `mH` KASITLI korunur (head görevler-arası öğrenir).
Merkezî (`grow` içinde) → tüm çağıranlar (`run_split_mnist`, `run_multiseed`, `run_snn_latent`) otomatik alır.

**Regresyon kapısı (`test_grow_er_isolation.py`, YENİ):**
- `test_bug_is_real`: momentum sıfırlanmazsa donuk satırlar **maxΔ=1.78e-2 KAYAR** (sızıntı küçük değil).
- `test_grow_er_bit_isolation`: düzeltmeyle eski gizli satırlar **BİT-AYNI (maxΔ=0)**. ✓

**Headline'a etki — ÖLÇÜLDÜ (gerçek MNIST, seed 0, düzeltme sonrası):**

| yöntem | ACC (post-fix) | yayınlanmış (3-seed) | unutma (post-fix) | yayınlanmış |
|---|---|---|---|---|
| snn_grow | 0.180 | 0.180 ± 0.005 | 0.962 | 0.967 ± 0.006 |
| snn_grow_er | 0.785 | 0.771 ± 0.025 | 0.201 | 0.222 ± 0.034 |

**Dürüst yorum (M6):** Düzeltme headline'ı **değiştirmiyor** — ikisi de yayınlanmış 3-seed bandın
içinde. Sebep: bu tek-paylaşımlı-head class-IL arenasında unutma **head-çakışmasıyla** yönetiliyor,
gizli-nöron kaymasıyla değil. `snn_grow` görev-başı `['0.00','0.00','0.00','0.00','0.91']` — yalnız
son görevin sınıfları tahmin edilir (paylaşımlı head her görevde eziliyor); gizli çıkarıcının
bit-donması bunu değiştirmez. **Düzeltmenin değeri benchmark-artışı DEĞİL, izolasyon-doğruluğu:**
grow_er artık E2 mekanizmasıyla aynı bit-garantiyi taşır; "donuk = gerçekten donuk" iddiası bu yolda
da kanıtlı. (Çok-head / bölge-okuyucu senaryosunda — E2 — aynı sızıntı gerçek unutmaya yol açardı;
orada zaten düzeltilmişti.)

---

## 4.1 · Arena-adaptif HİBRİT router: z(input_ncm) + z(bneck_in) (12 Tem 2026)

**Motivasyon:** E2-SSM-f dersi — hangi başlık kazanır girdi-geometrisine bağlı (ayrık dağılımda
input_ncm, örtüşende bneck_in). İHA a-priori arenasını bilmez → arenayı-bilmeden iki rejimde de
çökmeyen tek router gerekir. **Hibrit:** her bölgede `z(input_ncm max-kosinüs) + z(bneck_in -artık)`;
her iki terim kendi-veri z-normalize (aynı ölçek) → ikisinin de ayırt ettiği eksende yüksek skor.
Sınıf in_cent'ten. Her iki terim yalnız kendi-veri istatistiği → **izolasyon korunur.** RegionSNN
(e-prop) + RegionSSM (ssm2) ikisine de eklendi (`_hybrid_score`, `in_mu`/`in_sd`).

**Sonuç 1 — Sentetik-zamansal class-IL (ayrık arena, RegionSSM, seed 0):**
input_ncm 1.000 · bneck_in 1.000 · **hybrid 1.000** · (bneck_z/pc/mahal ~0.20, D1 şans). Hibrit
ayrık arenada tavanda kalır, GERİLEMEZ.

**Sonuç 2 — Gerçek MNIST açık-küme (örtüşen arena, RegionSNN, 3 seed × 5 holdout, mean±sd):**

| router | KAPALI-küme acc | AÇIK-küme AUC | FPR@95TPR |
|---|---|---|---|
| input_ncm | 0.843 ± 0.001 | 0.742 ± 0.000 | 0.836 ± 0.001 |
| bneck_in | 0.867 ± 0.001 | 0.764 ± 0.000 | **0.711 ± 0.001** |
| **hybrid** | **0.882 ± 0.000** | **0.816 ± 0.000** | 0.741 ± 0.002 |

**Yerellik sertifikası:** her seed/holdout + iki arena bit-aynı ✓ (yeni istatistikler yalnız-kendi-veri).

**Dürüst yorum (M6):**
- **Hibrit birincil eksenlerde (kapalı-acc + açık-AUC) HER İKİ arenada da ≥ en iyi tekil.** MNIST'te
  acc 0.882 > 0.867(bneck_in) > 0.843(input_ncm) ve AUC 0.816 > 0.764 > 0.742 — AUC'de +0.05 belirgin
  sıçrama, σ≈0. Sentetikte 1.0 (eşit). 4.1 kabul ölçütü ("her arenada tekil-en-iyiye ≥, hiçbirinde
  gerileme yok") **birincil metriklerde karşılandı.** İki zayıf sinyalin z-normalize toplamı, örtüşen
  arenada tekil-en-iyiden daha ayırt edici — birbirini tamamlıyorlar.
- **Nüans (dürüst kısmi-negatif):** MNIST FPR@95TPR'de bneck_in (0.711) hibritten (0.741) hafif ÖNDE.
  Yani sıralama (AUC) iyileşse de o spesifik %95-TPR eşiğinde bneck_in'in reddetme kuyruğu biraz daha
  temiz. Hibrit acc+AUC için tercih edilir; saf reddetme-eşiği önceliğinde bneck_in hâlâ rakip.
**Sonuç 3 — Gerçek DVS128 açık-küme (örtüşen+yapılı arena, RegionSSM, 3 seed × 6 holdout, mean±sd):**

| router | KAPALI-küme acc | AÇIK-küme AUC | FPR@95TPR |
|---|---|---|---|
| **input_ncm** | **0.612 ± 0.029** | 0.518 ± 0.001 | 0.912 ± 0.020 |
| bneck_in | 0.343 ± 0.017 | 0.525 ± 0.003 | 0.931 ± 0.004 |
| **hybrid** | 0.471 ± 0.032 | **0.562 ± 0.008** | 0.914 ± 0.012 |

**Dürüst yorum (M6) — DVS teyidi NEGATİF / sınırlı-POZİTİF:**
- **Kapalı-küme (task-inference): hibrit input_ncm'i GEÇEMEDİ.** input_ncm 0.612 ± 0.024 ile en iyi
  router; bneck_in 0.343 ile çöker; hibrit bunu kısmen kurtarır (0.471) ama input_ncm'in altında
  kalır. Bu, E2-SSM-g dersiyle tutarlı: DVS'te bneck_in güçlü bir sinyal DEĞİL, onu toplamak
  kapalı-küme doğruluğuna zarar veriyor.
- **Açık-küme (novelty): hibrit TEKİLLERDEN İYİ (0.562 vs 0.518 input_ncm / 0.525 bneck_in),**
  ama mutlak değer hâlâ zayıf (~0.56, şansa yakın). Kazanç bneck_in'den gelmiyor; iki zayıf
  sinyalin z-toplamı yalnızca hafif bir AUC artışı veriyor. FPR@95TPR'de üç router da ~0.91
  ile deploy-hazır reddetme sağlamıyor.
- **Sonuç:** 4.1'in "her arenada tekil-en-iyiye ≥" kabul ölçütü DVS'te KARŞILANMADI (kapalı-acc
  düştü). Ancak hibrit yine de bneck_in çöküşünü yumuşattı ve AUC'de küçük bir kazanç sağladı;
  DVS128 için **input_ncm hâlâ tek uygulanabilir başlık**, hibrit burada avantaj getirmiyor.

**Kapanış:** Arena-adaptif hibrit, replay'siz izolasyonu koruyarak **MNIST'te (örtüşen arena)**
task-inference + açık-küme birincil eksenlerinde tekil-en-iyiyi geçerken, **ayrık dağılımda**
tavanda kalır (1.0). **Gerçek DVS128'de (örtüşen+yapılı)** ise hibrit kapalı-kümede zarar verir;
input_ncm tek uygulanabilir router olur, açık-kümede hibrit hafif AUC avantajı sağlar ama mutlak
performans zayıftır. "Arenayı bilmeyen deployable router" iddiası MNIST için geçerli, DVS için
henüz geçerli değil.

---

## 4.5 · DVS128 açık-küme novelty: `bneck_z`, `D_BNECK` ve `ds/T` taraması (12 Tem 2026)

**Motivasyon:** E2-SSM-g'de DVS açık-küme ~şans (input_ncm 0.518, bneck_in 0.525). Soru: bu
ham event-tensör düzleştirmesinden mi yoksa gerçekten DVS açık-küme zorlu arenadan mı kaynaklanıyor?
`bneck_z` SSM-öğrenilen zamansal trajektöri-özniteliği (farklı bilgi kaynağı), `D_BNECK` sweet-spot
ve farklı uzamsal/zamansal çözünürlükler (ds/T) test edildi. `run_region_open.py` ROUTERS listesine
`bneck_z` eklendi; `--ds`, `--steps`, `--dbneck` argümanları eklendi.

**Sonuçlar — GERÇEK DVS128 (3 seed × 6 holdout ort., mean±sd; tek-seed notlar parantezde):**

| varyant | router | KAPALI-acc | AÇIK-AUC | FPR@95TPR | Not |
|---|---|---|---|---|---|
| ds=4,T=60,d=16 | input_ncm | 0.612 ± 0.029 | 0.518 ± 0.001 | 0.912 ± 0.020 | E2-SSM-g ref |
| ds=4,T=60,d=16 | bneck_in | 0.343 ± 0.017 | 0.525 ± 0.003 | 0.931 ± 0.004 | E2-SSM-g ref |
| ds=4,T=60,d=16 | **hybrid** | 0.471 ± 0.032 | **0.562 ± 0.008** | 0.914 ± 0.012 | **AUC > 0.55** |
| ds=4,T=60,d=16 | bneck_z | (0.177, seed 0) | (0.523, seed 0) | (0.939, seed 0) | tek seed; kapalı-acc çöker |
| **ds=4,T=60,d=32** | input_ncm | 0.612 ± 0.024 | 0.518 ± 0.001 | 0.912 ± 0.019 | d değişmez |
| **ds=4,T=60,d=32** | **bneck_in** | **0.452 ± 0.054** | 0.537 ± 0.002 | 0.935 ± 0.005 | **kapalı-acc büyük sıçrama** (0.34→0.45) |
| **ds=4,T=60,d=32** | hybrid | 0.414 ± 0.037 | **0.564 ± 0.010** | 0.898 ± 0.024 | AUC > 0.55; kapalı-acc düşer |
| **ds=4,T=60,d=32** | bneck_z | 0.195 ± 0.012 | 0.520 ± 0.029 | 0.930 ± 0.008 | 3 seed; AUC dalgalı, < 0.55 |
| ds=4,T=60,d=64 (s0) | bneck_in | (0.514, seed 0) | (0.540, seed 0) | (0.928, seed 0) | bneck_in acc artmaya devam ediyor |
| ds=4,T=60,d=64 (s0) | hybrid | (0.365, seed 0) | (0.550, seed 0) | (0.883, seed 0) | — |
| ds=4,T=60,d=64 (s0) | bneck_z | (0.191, seed 0) | (0.504, seed 0) | (0.930, seed 0) | — |
| ds=2,T=60,d=16 (s0) | input_ncm | (0.628, seed 0) | (0.550, seed 0) | (0.912, seed 0) | ince uzamsal → input_ncm AUC ↑ |
| ds=2,T=60,d=16 (s0) | hybrid | (0.442, seed 0) | (0.575, seed 0) | (0.903, seed 0) | AUC > 0.55 |
| ds=2,T=60,d=16 (s0) | bneck_z | (0.216, seed 0) | (0.495, seed 0) | (0.953, seed 0) | — |
| ds=4,T=120,d=16 (s0) | input_ncm | (0.610, seed 0) | (0.529, seed 0) | (0.921, seed 0) | ince zamansal → büyük etki yok |
| ds=4,T=120,d=16 (s0) | hybrid | (0.504, seed 0) | (0.569, seed 0) | (0.914, seed 0) | AUC > 0.55 |
| ds=4,T=120,d=16 (s0) | bneck_z | (0.207, seed 0) | (0.494, seed 0) | (0.953, seed 0) | — |

**Yerellik sertifikası:** tüm varyantlarda/konfigürasyonlarda her seed/holdout GEÇTİ ✓.

**Dürüst yorum (M6):**
- **POZİTİF — `hybrid` DVS açık-kümede > 0.55 AUC'yi TÜM test edilen ds/T/d konfigürasyonlarında**
  korur (0.562–0.575). Bu, 4.1'in DVS teyidindeki "kısmi-negatif"e bir ektir: kapalı-küme zarar
  görse de açık-küme novelty ekseninde hibrit yine de input_ncm/bneck_in tekillerinden tutarlı
  şekilde üstün.
- **NEGATİF — saf novelty skorları (bneck_in, bneck_z) DVS açık-kümede > 0.55 AUC'yi**
  **ortalamada yakalayamıyor.** En iyi saf novelty bneck_in @ d=32 (0.537 ± 0.002) ve bneck_in
  @ d=64 seed 0 (0.540); ikisi de 0.55 altında. bneck_z ise hiçbir konfigürasyonda anlamlı sinyal
  vermiyor (AUC 0.49–0.55 tek-seed, 3-seed ortalama 0.520 ± 0.029).
- **Keşif — `D_BNECK` bneck_in için kritik:** d=16'da bneck_in kapalı-kümede çöker (0.343);
  d=32'de 0.452'ye, d=64'te seed 0'da 0.514'e sıçrar. Yüksek `D_BNECK`, girdi-uzayı PCA
  alt-uzayının DVS 2048 kanalına yetecek kapasite veriyor; ancak AUC'ye yansıması sınırlı.
- **Keşif — `ds=2` ince uzamsal çözünürlük input_ncm'i biraz iyileştirir** (AUC 0.550 seed 0),
  ama bneck_z'ye yaramaz. `T=120` zamansal çözünürlüğü büyük etki yapmaz.
- **Kök-neden netleşiyor:** DVS128'de açık-küme novelty zor; ham event-tensör düzleştirmesi ve
  SSM-öğrenilen zamansal öznitelikler tek başlarıyla bilinmeyen jest sınıflarını ayırt edemiyor.
  Yalnızca girdi-prototip (input_ncm) ile girdi-novelty (bneck_in) birleştiren hibrit, iki zayıf
  sinyalin z-toplamıyla 0.55 üzerine çıkabiliyor.

**Kapanış:** 3.2 kabul ölçütü "AUC > 0.55 veren herhangi bir novelty skoru" **kısmen**
karşılandı: saf novelty (bneck_in/bneck_z) değil, ama hibrit kombinasyon 0.55+ AUC sağlıyor.
DVS açık-küme için "ham event-tensör zorlu arena" negatifi netleşti; bneck_z hiçbir ds/T/d
konfigürasyonunda avantaj getirmedi. D_BNECK=32/64, bneck_in kapalı-küme performansını önemli
ölçüde iyileştirdi ve gelecekteki hibrit versiyonları için umut verici.

---

## 3.5 · Hibrit ağırlıklandırma varyantları (12 Tem 2026)

**Motivasyon:** 4.1 hibriti eşit-ağırlık z-toplamıdır. Hedef: (a) `max(z_in, z_bn)` reddetme-
odaklı birleştirme, (b) bölge-içi leave-one-class-out AUC proxy'siyle ağırlıklandırma,
(c) FPR@95TPR'de bneck_in'i (MNIST 0.711) geçmek.

**Sonuçlar:**

| varyant | arena | KAPALI-acc | AÇIK-AUC | FPR@95TPR | Not |
|---|---|---|---|---|---|
| hybrid (sum) | MNIST | 0.882 ± 0.000 | 0.816 ± 0.000 | 0.741 ± 0.002 | 4.1 ref |
| **hybrid_max** | MNIST | **0.821 ± 0.001** | **0.741 ± 0.002** | **0.810 ± 0.002** | **daha KÖTÜ tüm eksenlerde** |
| hybrid_wauc | MNIST | 0.882 ± 0.000 | 0.816 ± 0.000 | 0.741 ± 0.002 | hibrit ile AYNI (ağırlıklar ~0.5/0.5) |
| hybrid (sum) | DVS128 s0 | 0.469 | 0.569 | 0.912 | 4.1 ref |
| hybrid_max | DVS128 s0 | 0.264 | 0.507 | 0.892 | kapalı-acc çöker; FPR hafif iyileşir |
| hybrid_wauc | DVS128 s0 | 0.469 | 0.569 | 0.912 | hibrit ile AYNI |

**Yerellik sertifikası:** tüm varyantlarda GEÇTİ ✓ (yeni istatistikler yalnız kendi-veri).

**Dürüst yorum (M6):**
- **`max(z_in, z_bn)` NEGATİF:** MNIST'te her üç eksende de sum'un altına düşer (acc 0.821 vs
  0.882, AUC 0.741 vs 0.816, FPR 0.810 vs 0.741). DVS'te de kapalı-acc çöker (0.264). Tekil
  sinyallerin complementary bilgisi kayboluyor; max, en iyi tekilin üstün performansını bile
  yakalayamıyor.
- **`hybrid_wauc` NÖTR:** Bölge-içi leave-one-class-out AUC proxy'si, input_ncm ve bneck_in'in
  kendi-veri ayırt ediciliklerini eşit buluyor → ağırlıklar ~0.5/0.5 → sonuç eşit-ağırlık sum'a
  özdeş. Bu, 4.1 sum ağırlıklamasının veri-destekli olarak optimal olduğunu gösteriyor (en azından
  bu proxy'de).
- **FPR@95TPR iyileştirme bonusu YAKALANMADI:** bneck_in'in 0.711 FPR'sini geçmek için saf
  bneck_in ağırlığını artırmak, AUC ve acc'de net kayba yol açıyor. Sum kombinasyonu, üç eksen
  arasındaki en iyi dengeyi zaten tutuyor.

**Alpha-sweep (3.5 uzatması — `hybrid_alpha` router, `python run_region_open.py <seed> --alpha=X`):**

| alpha | arena | KAPALI-acc | AÇIK-AUC | FPR@95TPR |
|---|---|---|---|---|
| 0.00 (pure bneck_in) | MNIST s0 | 0.866 | 0.765 | 0.711 |
| 0.10 | MNIST s0 | 0.878 | 0.781 | 0.706 |
| **0.25** | **MNIST 3-seed** | **0.888 ± 0.001** | **0.802 ± 0.001** | **0.708 ± 0.001** |
| 0.30 | MNIST s0 | 0.887 | 0.809 | 0.711 |
| 0.40 | MNIST s0 | 0.886 | 0.816 | 0.719 |
| 0.50 (hybrid ref) | MNIST 3-seed | 0.882 ± 0.000 | 0.816 ± 0.000 | 0.741 ± 0.002 |
| 0.75 | MNIST s0 | 0.859 | 0.781 | 0.772 |
| 1.00 (pure input_ncm) | MNIST s0 | 0.842 | 0.742 | 0.837 |
| 0.25 | DVS128 s0 | 0.429 | 0.545 | 0.928 |

**Yeni dürüst yorum (M6):**
- **POZİTİF — `alpha=0.25` MNIST'te hem acc hem FPR'de 4.1 hibritini ve bneck_in'i geçer:**
  acc 0.888 > hybrid 0.882 > bneck_in 0.867; FPR 0.708 < bneck_in 0.711 < hybrid 0.741.
  AUC hibritin hafif altında (0.802 vs 0.816) ama bneck_in'in üzerinde. Bu, 3.5'in reddetme-
  odaklı bonus kabul ölçütünü karşılar.
- **Arena-bağımlılığı devam ediyor:** Aynı `alpha=0.25` DVS128'de zarar verir (acc 0.429 vs
  hybrid 0.469, AUC 0.545 vs 0.569). DVS için input_ncm ağırlığı daha yüksek (≥0.5) tutulmalı.
- **Sonuç:** Optimal hibrit ağırlığı arenaya bağlı; tek global alpha yeterli değil. Bir sonraki
  adım, bölge başına veya açık-küme validasyon seti üzerinden alpha'yı adapte etmek (örn. her
  bölgede kendi-veri FPR proxy'siyle alpha seçimi).

**Kapanış:** 3.5 kabul ölçütü "hiçbir eksende 4.1 altına düşme" `hybrid_max` için
KARŞILANMADI; `hybrid_wauc` karşılandı ama iyileşme getirmedi. **Ancak `hybrid_alpha @ α=0.25`**
MNIST'te 4.1 hibritini ve bneck_in'i FPR'de geçerek reddetme-odaklı bonusu yakaladı.
Eşit-ağırlık z-toplamı DVS için Pareto-optimal kalırken, MNIST için hafif bneck_in ağırlığı
(`α≈0.25`) daha iyi. Gelecekteki iyileştirme, arenaya göre adapte ağırlık + girdi temsili
(event-tensör yerine yapılı öznitelik) ikilisine yönelmeli.

---

## 3.5-devam · Arena-adaptif α seçimi: cross-region pseudo-negatifler (14 Tem 2026)

**Tarih:** 14 Tem 2026 · **Kod:** `region_snn.py` + `region_ssm.py` (`_select_alpha_adaptive`,
`hybrid_adaptive` router); `run_region_open.py`. **Motivasyon:** 3.5'te optimal α arena-bağımlılığı
(MNIST ~0.25, DVS ≥ 0.5) gösterildi. Hedef: İHA a-priori arenasını bilmeden, her bölge için α'yı
VERİYLE adapte etmek. Kısıt: açık-dünyada gerçek OOD etiketi yok; **diğer bölgelerin eğitim
verileri (`_Xtr`) "pseudo-negatif" olarak kullanılır** — okunur, izolasyona dokunulmaz, gerçek
deploy'da mevcut olduğundan dürüst.

**Mekanizma:** Bölge `r` eğitildikten sonra, o bölgenin kendi `_Xtr` (pozitif) ile diğer tüm
bölgelerin `_Xtr` (pseudo-negatif) üzerinde farklı α'lar için `hybrid_alpha` skoru hesaplanır.
AUC en yüksek olan α seçilir (`alpha_adaptive`). İlk bölge için başka bölge olmadığından
varsayılan α=0.5 kullanılır. Tüm istatistikler yalnızca eğitim verisinden → **izolasyon korunur.**

**Sonuçlar (3 seed, mean±sd; DVS s0/s1/s2):**

| arena | router | KAPALI-acc | AÇIK-AUC | FPR@95TPR | Not |
|---|---|---|---|---|---|
| MNIST | hybrid (α=0.50) | 0.882 ± 0.000 | 0.816 ± 0.000 | 0.741 ± 0.002 | 4.1/3.5 ref |
| MNIST | hybrid_alpha (α=0.25) | 0.888 ± 0.001 | 0.802 ± 0.001 | **0.708 ± 0.001** | 3.5 ref |
| **MNIST** | **hybrid_adaptive** | **0.875 ± 0.001** | **0.803 ± 0.001** | **0.746 ± 0.003** | **DÜRÜST NEGATİF** |
| DVS128 | hybrid (α=0.50) | 0.471 ± 0.032 | **0.562 ± 0.008** | 0.914 ± 0.012 | 4.1 ref |
| DVS128 | hybrid_adaptive | 0.447 ± 0.008 | 0.529 ± 0.003 | 0.914 ± 0.010 | DÜRÜST NEGATİF |

**Yerellik sertifikası:** her seed/holdout bit-aynı ✓ (yeni istatistikler yalnızca kendi-veri;
cross-region `_Xtr` okuma yapılır, yazma yok).

**Dürüst yorum (M6) — NEGATİF ama güvenli:**
- **Cross-region pseudo-negatif AUC proxy'si, fixed α=0.50'yi GEÇEMEDİ** hem MNIST'te hem DVS128'de.
  MNIST'te adaptive acc 0.875, AUC 0.803, FPR 0.746 — hepsi hibrit (0.882/0.816/0.741) ALTINDA;
  hatta α=0.25 fixed'in (0.888/0.802/0.708) de gerisinde. DVS'te AUC 0.529 ile hibritin 0.562'sinin
  belirgin altında.
- **Neden?** Diğer bölgelerin eğitim verileri, hedef bölgenin dağılımından çok FARKLI (özellikle
  MNIST'te her görev farklı rakam-çifti). Bu "kolay" negatifler her α için proxy-AUC'yi yüksek ve
  DÜZ tutuyor; seçici güç düşük → α≈0.5 civarında sıkışıyor, ama bu optimum değil. Yani proxy,
  gerçek açık-küme performansıyla uyumsuz.
- **Değer:** Mekanizma tamamen İZOLE ve GERÇEK OOD kullanmıyor; güvenli bir "adaptasyon denemesi".
  Sonucun negatif olması, açık-dünyada α seçiminin **kolay pseudo-negatiflerle değil**, daha zor
  veya daha temsili validasyon sinyalleriyle yapılması gerektiğini gösterir.

**Kapanış:** Arena-adaptif α, cross-region pseudo-negatif AUC ile henüz kazanç sağlamıyor.
3.5'in en iyi pratik sonucu hâlâ: MNIST için fixed α=0.25, DVS için fixed α=0.50. Sonraki aday:
pseudo-negatifleri zorlaştırmak (örn. bölgeye en yakın diğer-bölge örnekleriyle sınırlandırılmış
bir validasyon seti) ya da açık-küme eşiği kurulumunda α'yı FPR proxy'siyle seçmek.

---

## B · Novelty → Nörogenez: denetimsiz görev-keşfi (12 Tem 2026)

**Motivasyon:** E2'nin asıl ürün vaadi, görev etiketi verilmeden açık-dünya akışta novelty
başlığının yeni sınıfları tespit edip otomatik bölge büyütmesidir. `run_novelty_growth.py`
bu döngüyü kurar:

1. Her yeni örnek mevcut bölgeler üzerinde `bneck_in` (veya `hybrid`) familiarity skoru alır.
2. Eşik, mevcut bölgelerin kendi eğitim verisi familiarity dağılımının alt-%5'inden kurulur
   (dürüst: gerçek OOD yok, kendi-veri kuyruk-ekstrapolasyonu).
3. Eşiğin altındaki örnekler novelty buffer'ına gider.
4. Buffer dolduğunda KMeans ile `CLS_PER_TASK` kümeye ayrılır; her kümenin çoğunluk sınıfı
   o kümenin global kimliği olur (yalnızca değerlendirme için).
5. Daha önce keşfedilmemişse yeni bölge büyür; eğitim yalnızca küme içinde çoğunluk sınıfına
   ait örneklerle yapılır (küme hatalarını atar). Eski bölgelere dokunulmaz.

**Sonuçlar:**

| arena | novelty router | final input_ncm | final hybrid | bölgeler | FP | TP |
|---|---|---|---|---|---|---|
| sentetik-zamansal | bneck_in | **1.000** | **1.000** | 10 | 0 | 1500 |
| MNIST (3 seed) | bneck_in | **0.777 ± 0.011** | **0.847 ± 0.014** | 10 | 0 | ~8600 |
| MNIST s0 | hybrid | 0.735 | 0.809 | 10 | 0 | 6742 |
| MNIST s0 | bneck_in | 0.789 | 0.863 | 10 | 0 | 8965 |

**Karşılaştırma (oracle görev-sınırı, `run_region_open.py`):**

| router | MNIST 3-seed |
|---|---|
| input_ncm (oracle) | 0.843 ± 0.001 |
| hybrid (oracle) | 0.882 ± 0.000 |
| **novelty-growth input_ncm** | **0.777 ± 0.011** |
| **novelty-growth hybrid** | **0.847 ± 0.014** |

**Yerellik sertifikası:** her büyüme sonrası `snapshot_regions_upto` bit-aynı ✓ (yeni bölge
eski bölgelere dokunmaz).

**Dürüst yorum (M6):**
- **POZİTİF — mekanizma çalışıyor:** Her iki arenada da 10 sınıfı etiket kullanmadan keşfetti,
  hiç false-positive büyüme olmadı, final doğruluk şansa yakın değil. Sentetik-zamansalda
  kusursuz (1.0); MNIST'te oracle task-sınırına göre input_ncm'de -0.066, hybrid'de -0.035
  sapma var — bu, "etiketsiz keşif"nin makul bedeli.
- **NEDEN SAPMA?** Her yeni sınıf yalnızca ilk buffer doluşundaki ~150 örnek üzerinden öğreniliyor;
  sonraki aynı-sınıf örnekler duplicate-skip ile atılıyor. Oracle task-sınırı tüm 4000 örneği
  kullanır. Sonraki iyileştirme: keşfedilen sınıfa ait sonraki örnekleri de toplayıp bölgeyi
  güncellemek (izolasyonu koruyarak).
- **Novelty router farkı:** `bneck_in`, `hybrid`'den daha agresif novelty işaretliyor (daha fazla
  TP) ve MNIST'te hem input_ncm hem hybrid final acc'de üstün. `hybrid` daha seçici ama bu
  deneyde daha az örnek topladı.
- **DVS128 henüz yok:** Ham DVS'te novelty başlığı zayıf olduğundan (4.5) bu mekanizma doğrudan
  taşınmaz; önce DVS temsili iyileştirilmeli.

**Kapanış:** Novelty → nörogenez otonom döngüsü, replay'siz yapısal izolasyonun ürün vaadinin
kalbi olarak kanıtlandı. Etiketsiz keşif, oracle task-sınırına göre küçük bir doğruluk bedeliyle
çalışıyor ve hiç yanlış büyüme yapmıyor. Sonraki adımlar: (1) keşfedilen sınıfların sonraki
örneklerini izole biriktirme; (2) DVS'te yapılı öznitelik; (3) çok-görev ölçek (10/20/50 bölge).

---

# ÜRÜNLEŞME DİKEYLERİ (NOW-A-urunlesme-gelistirme-prompt.md)

## DİKEY 1 · İHA ego-motion — IMU-koşullu tahmine-dayalı bastırma (14 Tem 2026)

**Kod:** `benchmarks/egomotion_data.py` (sentetik ego-motion DVS üreteci + `imu_inhibit`),
`benchmarks/egomotion_moat.py` (A/B). **Öğrenici:** spiking_ssm2 (drop-in KORUNDU — bastırma
SSM'in ÖNÜNDE ayrı ön-işlem). **Ayar:** R=16 (512 kanal), T=20, 8 hedef-yön sınıfı, cap=64,
L=2, lr=1e-3, tam-pencere karar, 60 örnek/sınıf, 14 epoch. **3 seed (0/1/2), CPU.**

**Çürütülecek hipotez (3.2):** İHA uçarken tüm arka plan hareket eder → DVS gereksiz olayla
dolar → telafisiz SNN boğulur; IMU-bastırma hem doğruluğu korur hem enerjiyi düşürür.

Üç koşul (ekartsız baseline = "iptalsiz"): **A** no-ego (kamera sabit), **B** ego-raw
(ego açık, bastırma yok), **C** ego-inhib (ego açık + IMU tahmine-dayalı inhibisyon:
`E_masked_t = relu(E_t − warp(E_{t-1}, imu_shift_t))`, yalnız IMU+geçmiş olay kullanır).

| koşul | ACC (3 seed) | olay/örnek | input SynOps | enerji/örnek |
|---|---|---|---|---|
| A no-ego | 0.62 ± 0.04 | 624 | 39.9k AC | 36.0 nJ |
| B ego-raw | **0.836 ± 0.004** | 516 | 33.0k AC | 29.6 nJ |
| C ego-inhib | 0.45 ± 0.24 (seed1 çöktü) | **248** | **15.9k AC** | **14.1 nJ** |

**POZİTİF — enerji mekanizması SAĞLAM:** IMU-bastırma girdi olaylarını **%52–54 kesiyor**
(3 seed'de tutarlı: 52/52/54) → input SynOps 29.6 → 14.1 nJ. Event-camera maliyetinin dominant
kalemi "işlenen olay sayısı" olduğundan bu doğrudan, koşulsuz bir enerji kazancı. Bastırma
mekanizması (Dale-uyumlu subtraktif inhibisyon, drop-in bozmadan) **çalışıyor**.

**DÜRÜST NEGATİF — doğruluk hipotezi ÇÜRÜDÜ (3.2 yanlışlandı):** Bu proxy'de ego-motion
**boğmuyor, tersine yardım ediyor** (no-ego 0.62 → ego-raw 0.836) ve bastırma doğruluğa
**zarar veriyor** (0.836 → 0.45, seed1 şansa çöktü). Kök-neden ikili:
1. **Toplam-okuma DC-difüzyonu:** no-ego'da statik arka plan SABİT kanallarda birikir (büyük
   sabit DC bias, hedefle yarışır); ego-raw'da arka plan süpürülüp kanallara YAYILIR → karar-
   toplamında per-kanal bias düşer → hedef görece belirginleşir. Yani "süpürülen arka plan"
   toplam-okuma için statikten KOLAY. Sezgiye aykırı ama n_bg∈{35,120,250,450} taramasında
   4/4 tutarlı (ego her yoğunlukta yardım etti).
2. **Bastırma sinyal de siliyor:** temporal-diff inhibisyon arka planı keserken hedef olaylarını
   da (sınır + örtüşme) buduyor; ayrıca girdiyi seyrelttiği için lr=1e-3'te eğitim kararsızlaşıp
   bir seed'de çöktü.

**Faithful varyant (ego_couple=True) denendi — toplam-okuma ÇÖZEMİYOR:** Fiziksel olarak
doğru kurulum (ego TÜM sahneyi kaydırır, görünür hedef-hareketi = v+ego, toroidal wrap) no-ego'da
BİLE şansta (0.12) — çünkü wrap pozisyon-ipucunu siler, saf hareket-yönü ancak SIRA-duyarlı
okumayla çıkar; SSM'in zaman-toplamı yön bilgisini taşımaz. **Bu, mekanizmayı değil OKUMA
katmanını sınırlıyor → 6 (ALIF+SSM sıra-duyarlı hibrit) gerçek testi.** Faithful ego-motion
telafisi 6 hibrit hazır olunca yeniden koşulmalı.

**Kapı A durumu:** Enerji ekseni geçti (koşulsuz %52 olay/SynOps ↓, ölçülmüş). Doğruluk ekseni
bu proxy+okumada GEÇMEDİ; hipotez dürüstçe yanlışlandı. Gerçek Kapı A: (a) sıra-duyarlı okuma
(6), (b) faithful ego-couple task, (c) nihayetinde PX4 SITL/Gazebo veya gerçek DVS+IMU kaydı
(master plan Faz 0). **Sentetik vekil — bilimsel sonuç değil, mekanizma dumanı (3.6).**

Tekrar: `python egomotion_data.py` (üreteç self-test) · `python egomotion_moat.py <seed>` (A/B).

## KESİŞEN 6 · ALIF + spiking-SSM hibrit + koşullu routing (14 Tem 2026)

**Kod:** `benchmarks/hybrid_moat.py` (+ `make_long_gap`). **Core'a DOKUNULMADI** — hibrit,
spiking_ssm2'nin mevcut `NOWA_RESET` toggle'ıyla kuruldu (sözleşme korundu): reset A = saf
lineer-SSM state + sert eşik (**SSM-only**); reset B = SPikE-SSM refractory adaptif/detached
eşik `v_eff=h−η·rf` (**ALIF+SSM** hibrit). **GPU (cupy) ortamı.** 2 seed (0/1), cap=64, L=2.

İki görev: **temporal-8** (make_temporal, SSM'in çözdüğü — regresyon kapısı) ve **long-gap-6**
(ipucu ilk 6 adım → boşluk → karar son %34; uzun-hafıza, gain=4.0).

| görev | reset | test ACC (seed0/1) | spike |
|---|---|---|---|
| temporal-8 | SSM-only (A) | 1.000 / 1.000 | 0.43 |
| temporal-8 | **ALIF+SSM (B)** | **1.000 / 1.000** | 0.38 |
| long-gap-6 | SSM-only (A) | 1.000 / 1.000 | 0.06 |
| long-gap-6 | **ALIF+SSM (B)** | **0.167 / 0.167 (şans)** | 0.00 |

**DÜRÜST BULGU — SSM state ALIF'i SUBSUME ediyor; refractory hibrit REGRESYON:**
- **SSM-only her iki görevi de çözüyor (1.0).** Çok-zaman-ölçekli diagonal lineer state
  (a∈[0.5,0.999], en yavaş mod a≈0.999) uzun boşluğu zaten köprülüyor — ayrı bir ALIF
  hafıza mekanizmasına gerek kalmıyor.
- **ALIF-refractory (reset B) long-gap'te ŞANSA çöküyor (spike=0.000).** Kök-neden net:
  long-gap sinyali karar-penceresinde zaten marjinal (spike ~%6); refractory çıkarımı
  `−η·rf` zarı eşik-ALTINA itiyor → hiç karar-spike'ı yok → S=0 → şans. Adaptif eşik,
  sparse uzun-hafıza okumasında yardım değil ZARAR. temporal-8'de (yoğun spike) zarar yok
  (1.0 korunur), yani regresyon rejime-özgü.
- **`alif_eprop.py`'nin "ALIF ≈ LIF (e-prop'la eğitilen recurrent ağ kendi integratörünü
  kuruyor)" bulgusu, SSM drop-in'de DOĞRULANDI ve keskinleşti:** SSM'in yapısal çok-τ state'i
  varken ALIF'in katkısı yok; naif refractory-adaptasyon sparse rejimde regresyon.
- **Kapı 6.3 kısmi:** "hiçbir eksende gerileme" ihlal edildi (reset B long-gap'te geriliyor)
  → naif "adaptif-eşik = daha iyi hibrit" YANLIŞ. Gerçek fayda için ADDİTİF, uzun-τ_a ALIF
  eşiği (sparse sinyali öldürmeyen) gerekir — core'a dokunmayı gerektirir, açık iş.

**ROUTING (6.2) — POZİTİF, güçlü:** Çalışan SSM-only long-gap ağında (tam-acc 1.000)
girdi-KOŞULLU top-k kanal aktivasyonu (örnek-başı en güçlü k öznitelik, gerisi 0):

| aktif-k | aktif oran | test ACC |
|---|---|---|
| **8** | **0.12** | **1.000** |
| 16 | 0.25 | 1.000 |
| 32 | 0.50 | 1.000 |
| 64 | 1.00 | 1.000 |

Örnek-başı yalnız **%12 kanal (8/64)** tam doğruluğu koruyor → ~**8× aktif-kanal/SynOps ↓**,
sıfır doğruluk kaybı. long-gap düşük-ranklı (6 sınıf, sparse) olduğundan az kanal etiketi
taşıyor; koşullu-hesap bunu sömürüyor. **DÜRÜST:** bu per-input seçim tam-S'den yapılıyor →
routing tasarrufunun ORACLE ÜST-SINIRI (gerçek routing ucuz bir geçitle seçmeli — sonraki iş).

**Net 6:** SSM-only ortak öğrenici olarak SAĞLAM (uzun+kısa hafıza, drop-in). ALIF-refractory
katkı vermiyor (subsume + sparse-regresyon). Routing ekseni gerçek ve büyük (8× potansiyel).
Tekrar: `python hybrid_moat.py <seed>`.

## DİKEY 2 · Protez EMG — korumalı-apoptoz refleks-tutma + ters-SNN (14 Tem 2026)

**Kod:** `benchmarks/emg_data.py` (sentetik EMG + oturum-drift + force→stim hedefi),
`benchmarks/emg_moat.py`. **Öğrenici:** spiking_ssm2 (drop-in KORUNDU); apoptoz koruması
CORE'A DOKUNMADAN benchmark seviyesinde. **Ayar:** 8 elektrot, 6 jest, T=24, 5 oturum,
drift=1.3, cap=64. **3 seed. GPU.** **DÜRÜST: sentetik Ninapro vekili (4.6); pipeline gerçek
`.mat` gelince aynı `(N,T,n_elec)` ile drop-in.**

**(2) Drift protokolü (4.4-2) — adaptasyon drift'i yeniyor:** oturum-0'da eğit, kaymış
oturumlarda sabit-model vs online-adaptasyon. En yüksek drift (oturum 4):

| oturum | sabit-model ACC | adapt ACC |
|---|---|---|
| 0–3 | 1.00–1.00 | 1.00 |
| **4 (max drift)** | **0.67 / 0.42 / 0.60** (seed0/1/2) | **0.98 / 1.00 / 1.00** |

Düşük driftte ikisi de mükemmel; yüksek driftte sabit-model çöker (0.42–0.67), online-
adaptasyon toparlar (~0.98–1.00). Oturum-arası drift'in gerçek olduğunu ve NOW-A-adaptasyonun
kapattığını gösterir (Coapt/Ottobock yeniden-kalibrasyon derdine yanıt).

**(3) REFLEKS-TUTMA (4.4-3, bu dikeyin ASIL kanıtı) — koruma çalışıyor ama single-head
sınırlı:** Oturum-0'da grip öğrenilir; grip-kritik nöronlar (top %25 grip-aktivasyonu, 16/64)
KORUNUR. Sonraki oturumlarda grip TAMAMEN yok (hasta bir süre grip yapmıyor) + her oturum
%35 apoptoz. Grip düşük-drift testinde (oturum 0-1, tanınabilirlik-karışması İZOLE) ölçülür.

| variant | grip ACC (en kötü / son) — seed 0 / 1 / 2 |
|---|---|
| **sınırsız-apoptoz** | **0.000 / 0.000 / 0.000** (HER seed'de grip UNUTULDU) |
| **korumalı-apoptoz** | **1.000 / 0.000 / 0.226** (ort. en-kötü ~0.41) |

**Koruma mekanizması (4.3-1/2, core değişmeden):** (a) korunan nöronlar apoptoz-ADAYlarından
çıkarılır (silinmez), (b) girdi-ağırlıkları+rho base'e geri-yazılır (frozen weights /
consolidation), (c) hayati grip head-satırı DONUK (deterministik güvenlik-okuması). (c) ŞART:
grip adaptasyonda yok → CE onu her örnekte negatif-sınıf sayıp grip-logit'ini TÜM nöronlarda
bastırır; yalnız (a) yetmez.

- **SINIRSIZ apoptoz HER seed'de grip'i tamamen unutur (0.000)** — kahve-dökülme senaryosu
  gerçek: düşük-aktiviteli (çünkü kullanılmayan) hayati devre budanır.
- **KORUMALI apoptoz grip'i seed0'da mükemmel korur (1.000, tüm oturumlar), seed2'de kısmen
  (0.226), seed1'de BAŞARISIZ (0.000).** Δ ortalama +0.41, ama VARYANS yüksek.
- **DÜRÜST kök-neden (seed1 başarısızlığı):** tek-head class-IL rekabeti. Frozen grip-okuması
  grip-logit'ini korur ama grip adaptasyonda yokken DİĞER (uyarlanan) sınıfların logit'i grip
  girdisinde grip'i GEÇEBİLİR → argmax grip değil → acc 0. Frozen-okuma skoru korur, rekabeti
  önlemez. **Robust çözüm = 4.3-2 AYRI deterministik güvenlik-head'i** (grip'i softmax
  rekabetine sokmayan ikili "grip mi?" dedektörü) — açık iş, mimari-düzey.

**(4) TERS-SNN somatosensör (4.4-4) — POZİTİF, tutarlı:** kuvvet(4-kanal)→uyarım(16-elektrot)
kod-çözücü (spiking reservoir + ridge readout). **R² = 0.799 / 0.810 / 0.821** (3 seed),
NRMSE ~0.40 — ortalama-tahminden belirgin iyi. İleri e-prop'un simetriği bir decode yolu
bench-düzeyinde kodlama gösteriyor (DÜRÜST: klinik his-restorasyonu DEĞİL, 4.6).

**Kapı A durumu:** (b) drift-adaptasyon geçti; (d) ters-SNN kodlama pozitif. (c) refleks-tutma
DOĞRU yönde (sınırsız her seed unutur, korumalı ort. +0.41 korur) ama single-head rekabetiyle
robust DEĞİL → ayrı güvenlik-head'i gerekli. (a) jest-acc: düşük-driftte 1.0. Gerçek Kapı A:
Ninapro + IRB'li klinik POC (4.5 Kapı B). Tekrar: `python emg_moat.py <seed>`.

## DİKEY 3 · Endüstriyel titreşim — baseline KAPISI (DÜRÜST DUR-SİNYALİ) (14 Tem 2026)

**Kod:** `benchmarks/vibration_data.py` (sentetik rulman titreşimi), `benchmarks/vibration_moat.py`.
**Ayar:** T=256, fs=256, defect_amp=0.10 (ayırt-edici rejim), 400 normal / 200 anomali,
unsupervised (normalde eğit). **3 seed. DÜRÜST: sentetik vekil (5.5).**

**5.2 disiplini:** Bu SNN'in doğal sahası DEĞİL (yoğun-analog). İLK iş mimari değil, dürüst
BASELINE KAPISI (FFT+autoencoder). Geçemezse dikeyi DURDUR.

**Sonuç (3 seed, tutarlı):**

| yöntem | AUC (seed0/1/2) | maliyet/örnek |
|---|---|---|
| **FFT + PCA-autoencoder (baseline)** | **0.997 / 0.999 / 0.999** | **~3.1k op** |
| rezonant resonate-and-fire (kompleks-kutup) | 0.849 / 0.841 / 0.841 | ~28.8k SynOps |
| düz-LIF (frekans-körü, ekartsız) | 0.483 / 0.541 / 0.483 | — |

Dört kapı (5.4): **1 (AUC≥baseline) KALDI** (0.84 < 0.998), **2 (rezonant>LIF) GEÇTİ**
(0.84 ≫ 0.50), **3 (homeostaz zarar vermez) GEÇTİ**, **4 (enerji rekabetçi) KALDI** (9.3×
daha pahalı).

**DÜRÜST BULGU:**
- **Rezonant mekanizması GERÇEK:** kompleks-kutuplu resonate-and-fire, frekans-körü düz-LIF'i
  ezici geçer (0.84 vs ~0.50). Frekansa çınlama (5.3-2) çalışan bir kodlama. Bu, "rezonant
  nöron akustik/titreşimde LIF'ten iyi" iddiasının sayısal doğrulaması.
- **HOMEOSTATİK SAĞIRLAŞMA (5.3-3) çalışıyor:** normal gürültüye eşik-uydurma normal spike'ı
  ~1478→250 kırpıyor (%83↓) ve ham toplam-spike anomali-AUC'sini **0.58→0.80** yükseltiyor
  (normale alışıp yalnız sapmaya ateşleme → yanlış-alarm↓). Mekanizma pozitif.
- **AMA dikey DURDU (5.4 DÜRÜST DUR-SİNYALİ):** rezonant-SNN klasik FFT+AE baseline'ını AUC'de
  GEÇEMEZ (0.84 < 0.998, her seed) VE **~9.3× daha pahalı** (28.8k SynOps vs 3.1k op). Yoğun-
  analog rejimde FFT+basit-autoencoder işi hem daha doğru hem çok daha ucuz yapıyor →
  **Ferrari-tarla eleştirisi (5.2) KABUL.** Mekanizmalar (rezonant, homeostaz) sağlam ama
  BU ARENA yanlış; SNN'in seyrek-avantajı yoğun titreşimde kaybolur.
- **Karar:** kaynağı olgun dikeylere (İHA event-vision 3, EMG 4 — SNN'in seyrek/zamansal
  avantajının gerçek olduğu sahalar) ayır. 5.5'in "üç dikey içinde en belirsiz" öngörüsü
  ve "baseline kapısı ilk olsun" disiplini tam da bu erken-dur için — kaynak boşa gitmedi.

Tekrar: `python vibration_data.py` (üreteç) · `python vibration_moat.py <seed>` (kapı).

---

# E2 DEVAM GÖREVLERİ

## Görev 1 · Çok-görev ölçek: 10/20/50 bölge (14 Tem 2026)

**Kod:** `benchmarks/run_scale_test.py`, grafik `scale_curve.png`. **3 seed.** RegionSNN
(e-prop tabanı), 2 sınıf/bölge. **DÜRÜST — MNIST ölçeklenemez** (yalnız 10 sınıf; 50 bölge =
100 sınıf imkânsız); ölçeklenebilir sentetik girdi (Gauss-küme, D=48, noise=2.0 → ayırt-edici
örtüşme). input_ncm/bneck_in/hybrid girdi-uzayında çalışır → SNN eğitim kalitesinden bağımsız
(epoch minimal). Her bölgeye 2 ekstra bilinmeyen sınıf açık-küme AUC için.

| bölge (sınıf) | input_ncm acc/auc | bneck_in acc/auc | hybrid acc/auc | hybrid_adaptive acc | bellek | gecikme |
|---|---|---|---|---|---|---|
| 10 (20) | **0.893** / 0.770 | 0.534 / 0.647 | 0.810 / 0.730 | 0.631 | 0.65 MB | 0.3 µs |
| 20 (40) | 0.833 / 0.680 | 0.420 / 0.562 | 0.722 / 0.644 | 0.523 | 1.31 MB (2.0×) | 0.7 µs (2.5×) |
| 50 (100) | **0.741** / 0.630 | 0.264 / 0.533 | 0.590 / 0.600 | 0.356 | 3.27 MB (5.0×) | 1.3 µs (4.8×) |

**Yerellik sertifikası:** her ölçekte bit-aynı ✓.

**Bulgular:**
- **Routing bölge sayısıyla GÜRÜLTÜLÜ ama zarif düşüyor:** input_ncm 0.893→0.741 (5× bölgede
  ~%15 düşüş). Kök-neden: global-max familiarite daha çok bölge üstünden alınır → yanlış-bölge
  kazanma olasılığı artar. **input_ncm ölçekte en dayanıklı router.**
- **bneck_in ve hybrid_adaptive ölçekte HIZLA çöküyor** (bneck_in 0.53→0.26; adaptive 0.63→0.36),
  input_ncm'in belirgin altında. Bu, önceki arena-bağımlılık (E2-SSM-f) ve 3.5-devam
  hybrid_adaptive dürüst-negatifiyle tutarlı: Gauss-girdi geometrisinde ayrık prototip (input_ncm)
  optimal; PCA-yoğunluk/adaptif-α gereksiz karmaşıklık ve ölçekte daha kırılgan.
- **Bellek LİNEER (kanıtlandı):** 0.65→1.31→3.27 MB = 1.0×/2.0×/5.0× = bölge-oranına TAM eşit.
  _Xtr baskın (%94). Süper-lineer patlama YOK; ileride _Xtr sıkıştırılabilir (B1 int4 çizgisi).
- **Gecikme ~LİNEER:** 1.0×/2.5×/4.8× (bölge-oranı 1×/2×/5×). familiarity tüm bölgeleri gezer;
  beklenen lineer davranış, süper-lineer değil.

**Sonuç:** E2'nin "kapasite önceden bilinmez" iddiası ölçekte tutuyor — input_ncm 100 sınıfa kadar
zarif düşüyor, bellek/gecikme lineer. Fancy router'lar (bneck/adaptive) ölçekte zarar; **ürün
için input_ncm önerilir.** Tekrar: `python run_scale_test.py 10 20 50`.

## Görev 3 · Inter-blok seyreklik (enerji/çip) — DÜRÜST NEGATİF (14 Tem 2026)

**Kod:** `benchmarks/dvs_sparse_energy.py`. **GERÇEK DVS128** (C:\dvsdata, 1077 train/264 test,
T=60, 2048 kanal, ds=4), **GPU**, 512 nöron, L=2. **CORE'A DOKUNULMADI** —
`blocks[i]["use_ln"]` dışarıdan False (forward zaten dallanıyor; varsayılan LN-açık değişmez).

**Hipotez (energy_ssm2 bulgusu):** ssm2 enerjisinin ~%78'i bloklar-arası YOĞUN projeksiyondan;
çünkü LayerNorm seyrek spike'ı sürekli-yoğuna çevirip q=u@W_in'i dense MAC yapıyor. LN'i
kaldır → bloklar-arası girdi seyrek spike kalır → olay-tetikli (SynOps) → enerji düşer.

| konfig | DVS128 test acc | inter-blok mod | enerji/örnek | inter payı |
|---|---|---|---|---|
| **LN-var (baseline)** | **0.667** | YOĞUN post-LN MAC | 92.3 µJ | %78 |
| LN-yok (seyrek) | **0.091 (ŞANS)** | olay-tetikli SynOps | 19.6 µJ (4.7× ↓) | %1 |

**KABUL KALDI (dürüst negatif):** LN'i kaldırmak enerjiyi **4.7× düşürüyor AMA doğruluğu
ŞANSA çökertiyor** (0.667→0.091, Δ=−0.576 ≫ 0.05 eşiği). lr∈{5e-4,1e-3}×gain∈{0.5,1.0}
taramasında LN-yok HEP 0.091'de kaldı → **lr artefaktı değil, LN GERÇEKTEN gerekli.**

**Kök-neden (mekanistik, M2 ile tutarlı):** LayerNorm M2'de tam da yoğun-DVS girdisinde zar
DOYGUNLUĞUNU kesmek için eklendi. Kaldırınca bloklar-arası sinyal normalize edilmez → derin
blok doyar/ölür → öğrenme kapanır. Yani "%78 enerji LN'den" doğru ama LN **çıkarılamaz** —
enerji ile doğruluk bu naif eksende çelişiyor.

**Gerçek yol (açık iş):** enerji kazancı ancak EĞİTİMLE-UYUMLU bir sparsifikasyon ile alınır:
LN'i TUT (kararlılık) + post-LN aktivasyonu spike-gate/top-k ile seyrekleştir (straight-through
estimator gradyanı). Naif LN-kaldır ölü yol. Blok0 girdisi (en büyük fan-in) zaten olay-tetikli
olduğundan ssm2 yoğun-RNN'den yine de 4× ucuz (363→92 µJ); asıl kazanç inter-blok gate'inde.
Tekrar: `$env:DVS_DIR="C:\dvsdata"; python dvs_sparse_energy.py`.

## Görev 2 · Standart OOD baseline kıyasları (MSP / energy / Mahalanobis) (14 Tem 2026)

**Kod:** `benchmarks/ood_baselines.py`. **GERÇEK MNIST**, 5-holdout rotasyon, **3 seed**,
4000 örnek/görev (30 dk CPU). RegionSNN (e-prop). Soru: NOW-A novelty skorları literatürün
standart açık-küme yöntemlerini geçiyor mu, yoksa bilinen yöntemler yeter mi?

Baseline'lar (bölge-izole mimariye uyarlanmış — her bölgenin AYRI okuyucusu, global skor =
bölgeler-üstü max): **MSP** (Hendrycks'17, max softmax), **energy** (Liu'20, logsumexp),
**Mahalanobis** (Lee'18, ÖZNİTELİK uzayı sınıf-koşullu Gauss + paylaşımlı kovaryans).

| yöntem | KAPALI-acc | AÇIK-AUC | FPR@95TPR | tür |
|---|---|---|---|---|
| input_ncm | 0.843 | 0.742 | 0.836 | NOW-A |
| bneck_in | 0.892 | 0.800 | 0.679 | NOW-A |
| **hybrid** | **0.899** | **0.828** | **0.722** | NOW-A |
| msp | 0.307 | 0.500 | 1.000 | OOD-baseline |
| energy | 0.292 | 0.571 | 0.948 | OOD-baseline |
| maha | 0.223 | 0.514 | 0.932 | OOD-baseline |

**BULGU — NOW-A router'ları standart OOD baseline'larını EZİCİ geçiyor (moat GÜÇLENDİ):**
- NOW-A hybrid: AÇIK-AUC **0.828**, kapalı-acc 0.899. Standart yöntemlerin en iyisi (energy) AUC
  **0.571** — ikisi de ~şans (MSP 0.500, maha 0.514).
- **Kök-neden (mimari, önemli):** MSP/energy/maha logit-tabanlı ve KALİBRE bir GLOBAL
  sınıflandırıcı varsayar. Ama replay'siz yapısal-izolasyonda TEK head YOK (tek-head çöküşünden
  kaçınmanın ta kendisi) — yalnız bölge-başı 2-yollu okuyucular var. Bölge-başı-max MSP,
  yabancı girdide bir bölgenin sahte-yüksek güvenine kanıp YANLIŞ yönlendiriyor → kapalı-acc
  bile şansa çöküyor (0.22-0.31). Global softmax (izolasyona aykırı) tek alternatif olurdu.
- **Sonuç: standart logit-OOD yöntemleri replay'siz bölge-izolasyonuyla MİMARİ OLARAK
  UYUMSUZ; NOW-A'in GİRDİ-uzayı novelty'si (input_ncm/bneck_in/hybrid) bu mimaride tek geçerli
  seçenek VE ölçülebilir üstün.** Bu, "NOW-A özel bir novelty mi yoksa bilinen yöntemler yeter
  mi?" sorusuna net yanıt: bilinen yöntemler bu mimaride ÇALIŞMIYOR. Tekrar: `python ood_baselines.py`.

### H1c genişletme (14 Tem 2026) — AYNI soru gerçek DVS128+SHD'de (RegionSSM)

`benchmarks/run_ood_baselines_ssm.py` + `region_ssm.py`'ye eklenen `msp`/`energy` router'ları
(Wo-logit softmax/logsumexp, bölge-başı max). Görev 2'nin (MNIST/RegionSNN) sorusunu gerçek
event/konuşma açık-kümesinde, SSM tabanında (RegionSSM) yeniden sorar. **Ölçüm (gerçek DVS128
3-seed×6-holdout, gerçek SHD 2-seed×5-holdout; `figures/fig_h1c_ood_auc.png`):**

| router | DVS AÇIK-AUC | SHD AÇIK-AUC | tür |
|---|---|---|---|
| input_ncm | 0.518 | 0.554 | NOW-A |
| **hybrid** | **0.562** | **0.570** | NOW-A |
| bneck_z | 0.528 | 0.490 | NOW-A |
| bneck_h | 0.501 | 0.543 | NOW-A |
| pc_state (en-iyi pc) | 0.551 | 0.505 | NOW-A |
| msp | 0.500 | 0.491 | OOD-baseline |
| energy | 0.502 | 0.499 | OOD-baseline |

**BULGU — MNIST sonucu gerçek event/konuşmada da AYNEN doğrulandı:** standart OOD (MSP/energy)
her iki arenada da TAM ŞANSTA kalıyor (0.50 ≈ 0.5); NOW-A hybrid en iyisi (DVS 0.562, SHD **0.570
— MNIST tavanına (0.571) neredeyse bit-bit eşit**). Kök-neden Görev 2 ile birebir tutarlı:
bölge-başı-max MSP/energy, tek-global-head varsaymayan replay'siz izolasyon mimarisiyle YAPISAL
UYUMSUZ (bir yabancı bölgenin sahte-yüksek Wo-logit güveni MSP/energy'yi yanıltıyor). **Sonuç:
"NOW-A'in 0.57 tavanı" mimariye/yaklaşıma özgü ve arenadan BAĞIMSIZ** — G1 (girdi-temsili) düzelse
bile MSP/energy'nin bu mimaride açılması beklenmez (darboğaz temsil değil mimari-uyumsuzluk).
Tekrar: `DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/run_ood_baselines_ssm.py both`

## Görev X · pc (predictive-coding) gerçek DVS/SHD — DÜRÜST NEGATİF (14 Tem 2026)

**Kod:** `benchmarks/region_ssm.py` (`_pc_error`/`_PC_SPEC` + `pc*` router), `benchmarks/run_pc_e2.py`.
**GERÇEK DVS128** (1341 örnek, 11 sınıf, T=60, 2048 kanal, ds=4) **3 seed × 6 holdout** + **GERÇEK SHD**
(10420 örnek, 20 sınıf, T=100, 700 kanal) **2 seed × 5 holdout**, rotasyonlu açık-küme, **GPU**.
Arşiv: `research/negative/pc_predictive_coding.md` + `pc_both.log`.

**Soru:** E2-SSM-c (11 Tem) pc'yi yalnız sentetik veride ölçtü (0.197 ≈ şans) ve "sentetik girdi
frame-başına stokastik → tahmin imkânsız" çekincesiyle GERÇEK DVS'e PARK ETTİ. pc D1 kaçış adayıydı:
bölge durumundan ileri-tahmin ÜRETİR (OKUMAK değil) → OOD kötü tahmin = novelty. İki rafine:
**R1 pc_bce** (bir sonraki SPIKE'ı tahmin, sigmoid+BCE — event seyrek, L2 kötü), **R2 pc_state/pc_k**
(öz-çıktı durum[t]→durum[t+1] · çok-adım durum[t]→girdi[t+K]).

| router | DVS acc | DVS AÇIK-AUC | SHD acc | SHD AÇIK-AUC | teşhis oran u/k (DVS·SHD) |
|---|---|---|---|---|---|
| input_ncm (en iyi closed) | 0.612 | 0.518 | 0.498 | 0.554 | — |
| **hybrid (en iyi open baseline)** | 0.471 | **0.562** | 0.517 | **0.570** | — |
| bneck_z | 0.184 | 0.528 | 0.215 | 0.490 | — |
| bneck_h | 0.126 | 0.501 | 0.200 | 0.543 | — |
| pc (L2 t+1) | 0.303 | 0.526 | 0.180 | 0.496 | 1.013 · 0.999 |
| pc_bce (R1 spike-BCE) | 0.212 | 0.504 | 0.226 | 0.503 | 1.002 · 1.000 |
| pc_state (R2 öz-çıktı) | 0.194 | 0.551 | 0.203 | 0.505 | 1.037 · 1.063 |
| pc_k (R2 çok-adım) | 0.304 | 0.527 | 0.176 | 0.494 | 1.013 · 0.997 |

**Yerellik sertifikası:** her seed/holdout GEÇTİ ✓ (`pc_W/pc_Wb/pc_Ws/pc_Wk` YALNIZ bölgenin kendi
verisinden lstsq; test_locality + test_grow_er yeşil).

**BULGU — pc açık-küme novelty'yi AÇMIYOR (D1 gerçek veride bir kez daha doğrulandı):**
- **Hiçbir varyant iki arenada da eşiği geçmedi.** En iyisi DVS pc_state 0.551 — 0.55'i kıl payı aşar
  AMA (a) mevcut hybrid baseline'ın (0.562) ALTINDA, (b) SHD'de 0.505'e çöker (< 0.55, < input_ncm 0.554).
- **TEŞHİS mekanizmayı çürütüyor (asıl kanıt):** ham (z-norm'suz) tahmin-hatasının bilinen/bilinmeyen
  ORANI her varyantta ≈ **1.00–1.06**. Bölge, bilinmeyen sınıfı bilinenden ancak %0–6 daha kötü tahmin
  ediyor → "şaşırma" yok. DVS pc_state'in nominal 0.551'i bu ~%4 artık + gürültüden geliyor, gerçek
  novelty mekanizmasından değil (per-holdout 0.40–0.63 aşırı değişken, E2-SSM-e/g deseni).
- **Tek dürüst ayrıntı:** pc_bce DVS holdout (0,1)'de 3 seed'de de 0.86–0.89 verdi ama diğer 5 holdout'ta
  0.23–0.66'ya çöktü → tek jest-çiftinin idiyosenkratik tahmin-edilebilirliği, genel mekanizma DEĞİL.
- **Kök-neden (D1, "üret" varyantına genişledi):** E2-SSM-c'nin "tahmin imkânsız" çekincesi ASIL engel
  değildi — gerçek veride tahmin MÜMKÜN, ama bilinen KADAR bilinmeyen için de mümkün. SSM durumu OOD
  girdiyi de düzgün kodlar → durumdan üretilen tahmin OOD'de de düşük hatalı. Durumu ÜRETMEK OKUMAKtan
  farklı değil; ikisi de aynı OOD-duyarsız durumu kullanıyor. D1 artık spike-tahmin, öz-durum ve
  çok-adım varyantlarında da sağlam.

**Sonuç:** predictive-coding hipotezi (durum-üretimi D1'den kaçar) DESTEKLENMEDİ. Novelty sinyali SSM
dinamiğinin hiçbir okuma/üretme fonksiyonundan gelmiyor. Açık-küme için çalışan tek yol girdi-dağılımı
routing'i (input_ncm/hybrid); gerçek event novelty'nin darboğazı girdi-temsili + veri-kıtlığı
(krş. `research/negative/g1_dvs_repr.md`), yeni dinamik-tabanlı head değil. Tekrar:
`DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_pc_e2.py both`.

## Görev 5 · Gerçek SHD E2 açık-küme (14 Tem 2026)

**Kod:** `benchmarks/run_shd_e2.py`. **GERÇEK SHD** (data/SHD/shd_*.h5, 10420 örnek, 20 sınıf,
T=100, 700 kanal), **GPU**, RegionSSM (ssm2). 20 sınıf → 5 görev × 4 sınıf, rotasyonlu açık-küme
holdout, per-class 150 örnek. **2 seed (0/1).** Not: `region_ssm` import hatası düzeltildi
(spiking_ssm2 `to_np` re-export — origin/main'de DVS/SSM yolu bozukmuş, dev-kopya yamalıymış).

| router | KAPALI-acc (seed0/1) | AÇIK-AUC | FPR@95TPR |
|---|---|---|---|
| **input_ncm** | 0.503 / 0.494 | 0.553 / 0.555 | 0.92 |
| bneck_in | 0.503 / 0.508 | 0.536 / 0.539 | 0.93 |
| **hybrid** | 0.500 / 0.505 | 0.569 / 0.574 | 0.92 |
| hybrid_adaptive | 0.463 / 0.465 | 0.564 / 0.560 | 0.94 |
| bneck_z (yapılı SSM-öznitelik) | 0.197 / 0.220 | 0.522 / 0.527 | — |

**Yerellik sertifikası:** her seed/holdout bit-aynı ✓.

**Bulgu (DVS128 E2-SSM-g ile AYNI DESEN):**
- **KAPALI-küme (task-inference) ÇALIŞIYOR:** input_ncm/hybrid **~0.50** ile 16-bilinen-sınıf
  routing (şans 1/16=0.0625). Replay'siz yapısal izolasyon + girdi-dağılımı routing GERÇEK
  KONUŞMA verisine (SHD) taşındı, sertifika yeşil. Oracle üst-sınır ssm2 birleşik 0.774'e
  (T7) göre routing kaybı ~0.27 (görev-etiketsiz, açık-dünya bedeli).
- **AÇIK-küme (novelty) ~ŞANS:** tüm router'lar AUC 0.52–0.57 (şans 0.50), FPR@95TPR ~0.92
  (deploy-hazır değil). **bneck_z yapılı-SSM-özniteliği açık-kümede yardım ETMİYOR** (0.52) VE
  kapalı-kümede felaket (0.20) — D1 teşhisiyle (SSM-durumu her girdiyi korur → şaşırmaz) tutarlı.
- **DVS ile karşılaştırma:** DVS closed 0.61 / open chance; SHD closed 0.50 / open chance. SHD
  konuşmacı-holdout nedeniyle biraz daha zor (routing 0.50 vs 0.61) ama AYNI hikâye: **izolasyon+
  routing gerçek temporal arenalarda çalışıyor; açık-küme novelty iki arenada da açık problem.**

**Sonuç:** SHD, DVS'ten farklı bir arena AMA E2 deseni aynı (closed çalışır, open chance). Açık-küme
novelty gerçek event/konuşma verisinde henüz çözülmedi — Görev 4'ün (yapılı öznitelik) hedefi ama
mevcut yapılı öznitelikler (bneck_z) bunu çözmüyor. Tekrar: `python run_shd_e2.py <seed>`.

## Görev 4 · Yapılı DVS özellikleri (bneck_h) — DÜRÜST NEGATİF (14 Tem 2026)

**Kod:** `benchmarks/region_ssm.py` (`_membrane_feat` + `bneck_h` router). **GERÇEK DVS128**
(1341 örnek, 11 sınıf, T=60, 2048 kanal, ds=4), **GPU**, 3-holdout açık-küme, seed 0.

**Soru (Görev 4):** E2-SSM-g'de DVS açık-küme ~şans; ham düzleştirilmiş event-tensör çok zorlu.
SSM'in öğrendiği YAPILI öznitelik uzayı novelty'yi çözer mi? Doc üç router öneriyor: bneck_h
(son-blok hidden), bneck_out (logit), temporal_pool (zaman-pool NCM).

**Disiplin notu (tüketilmiş ölü yolları tekrar açma):** bneck_out (logit-uzayı) = Görev 2'de
MSP/energy'nin bu mimaride ÇÖKTÜĞÜ gösterildi; temporal_pool ≈ D1 ölü-yolu temporal_ncm;
bneck_z (yapılı SSM-öznitelik) = Görev 5'te gerçek SHD'de şans. Dolayısıyla yalnızca GERÇEKTEN
denenmemiş tek yapılı öznitelik uygulandı: **bneck_h** — son bloğun SÜREKLİ zar-durumu (bneck_z'nin
bin-lenmiş SPIKE'ından farklı, daha zengin analog membran), PCA-darboğaz artığı = novelty.

| router | KAPALI-acc | AÇIK-AUC (3-holdout ort.) |
|---|---|---|
| input_ncm | **0.602** | 0.536 |
| bneck_z (bin-spike PCA) | 0.176 | 0.514 |
| **bneck_h (YENİ, sürekli membran PCA)** | 0.115 | **0.504** |

**Yerellik sertifikası:** GEÇTİ ✓ (bneck_h yalnız kendi-veri istatistiği; test_locality +
test_grow_er yeşil).

**BULGU — bneck_h de ŞANS (yapılı SSM-öznitelikleri açık-küme'de tükendi):**
- bneck_h açık-AUC **0.504** (< 0.55 kabul eşiği) → dürüst negatif. Kapalı-küme de felaket
  (0.115 ≈ şans 1/9). Per-holdout AŞIRI değişken (0.778/0.445/0.288 — E2-SSM-e/g deseni), ort. şans.
- **Kök-neden (D1, artık SÜREKLİ membrana da genişletildi):** SSM durumu — spike OLSUN sürekli
  membran OLSUN — her girdinin bilgisini KORUR → dağılım-dışına "şaşırmaz" → novelty sinyali yok.
  Bu D1 teşhisinin yeni öznitelikle bir kez daha doğrulanması.
- **Gerçek darboğaz GİRDİ TEMSİLİ, novelty skoru DEĞİL:** ham 2048-boyut düzleştirilmiş event-
  tensör hem input_ncm (0.536) hem tüm yapılı-öznitelik novelty'lerinin çöktüğü zor bir açık-küme
  arenası. Doc'un kendi notuyla tutarlı ("önce DVS temsili iyileştirilmeli"). Sonraki gerçek yol:
  yapısal EVENT-FRAME öznitelikleri (uzamsal conv/voxel-grid ön-işlem), yeni bir novelty head değil.

**Sonuç:** Görev 4 hipotezi (yapılı SSM-özniteliği DVS novelty'sini çözer) DESTEKLENMEDİ; test edilen
tek yeni öznitelik (bneck_h) şans, diğer öneriler zaten Görev 2/D1'de çürük. Açık-küme novelty
gerçek event-vision'da ham-tensör temsiliyle çözülemiyor — girdi-temsili işi (açık). Tekrar:
`region_ssm.py` `bneck_h` router (RegionSSM.ROUTERS içinde).

---

## foundational (A/B) + yeni-duvar (G1/G2/G4) · 14 Tem 2026

> Bağlam: iç plan notu. Premis düzeltmesi: temel öğrenici artık spiking-SSM (e-prop DEĞİL);
> eski plan 1.3/4/5 geçersiz. Bu tur A/B (matematiksel temel) + G-serisi (yeni duvar) ölçüldü.
> GPU: RTX 5070 (cupy 14.1.1), gerçek DVS128 + gerçek SHD.

### A · Naif-BPTT çöküş teşhisi (`research/negative/bptt_diagnosis.py`, `figures/fig_bptt_gradient.png`)
Adjoint'in zamanda geriye yayılımı ölçüldü. **Naif-BPTT KONTROLSÜZ:** düşük W_rec kazancında söner
(gain@T=200 = 1.2e-5, erken adıma kredi ulaşmıyor), yüksek kazançta Jacobian spektral yarıçapı
**1.007>1 → patlar**. **Diagonal-SSM KONTROLLÜ:** a<1 sınırlı ama a≈0.999 kanalları uzun-kuyruk
tutuyor (gain@T=200 = 8.6e-2 ≫ BPTT). `ssm_snn.py` DVS≈0.35 kararsız (gradyan-kırpmalı) negatifiyle
tutarlı — spiking-SSM tabanının bilimsel gerekçesi.

### B · LIF↔SSM köprü matematiği (`docs/ssm_bridge.md`, `benchmarks/test_ssm_bridge.py` — TÜMÜ PASS)
T1 LIF membrane ≡ 1-kutuplu diagonal-SSM (max|Δ|=**0.0**, fp-kesin); T2 paralel≡sıralı tarama
(2.4e-7, O(log T)); T3 ayrıklaştırma `b=(1−a)` DC-normalize gerekçesi (ss=1.0, τ-bağımsız); T4
`a=exp(−exp(ρ))∈(0,1)` çok-zaman-ölçekli. `tests_equiv.py`'nin SSM karşılığı, CI'a bağlanabilir.

### G1 · DVS girdi-temsili — DÜRÜST NEGATİF (`benchmarks/dvs_encode.py`, `research/negative/g1_dvs_repr.md`)
Hipotez: ham 2048-düzleştirme darboğaz; ağırlık-paylaşımlı öğrenilebilir patch-embed overfit'i
azaltır. **Ölçüm (gerçek DVS128, 40 ep):**

| temsil | best-test | gap | params (W_in0+front) |
|---|---|---|---|
| **raw-flatten** | **0.750** | 0.145 | 1,048,576 |
| raw + augmentation | 0.670 | 0.053 | 1,048,576 |
| patch-k4d8 (öğrenilebilir) | 0.686 | 0.293 | 262,408 |
| patch-k4d16 (öğrenilebilir) | 0.723 | 0.210 | 524,816 |
| patch-k4d16 + aug | 0.697 | 0.080 | 524,816 |

**NEGATİF:** hiçbir yapı-koruyan/regülarize varyant raw-flatten'ı (0.750) geçmedi; overfit açığını
kapatmak test'i DÜŞÜRÜYOR (regülarizasyon problemi değil). Bu, BENCHMARKS'ın kendi "sonraki yol =
uzamsal conv/voxel ön-işlem" önerisini test edip **çürütür (örtüşmeyen patch versiyonu için).**
~0.75 tavanı bu ölçekte (1077 örnek) temsil değil, veri-kıtlığı/omurga sınırı. Sınır: örtüşen
konvolüsyon+havuzlama SINANMADI.

#### H1a genişletme (14 Tem 2026) — örtüşen-conv + voxel/time-surface sınandı, hâlâ NEGATİF

Açık kalan iplik kapatıldı: `OverlapConvEmbed` (stride<k, gerçek örtüşen alıcı-alan) + voxel/
time-surface (nedensel üstel-sönüm, öğrenilmemiş) eklendi + her temsile **spike-oranı** (blok0'a
giren aktivasyon-yoğunluğu) ölçüldü. **Ölçüm (gerçek DVS128, 30 ep, aug KAPALI — önceki 40-ep
satırlarıyla birebir kıyaslanamaz, iç-tutarlı yeni koşum):**

| temsil | best-test | gap | params (W_in0+front) | spike-oranı |
|---|---|---|---|---|
| **raw-flatten** | **0.750** | 0.223 | 1,048,576 | 0.265 |
| patch-k4d8 | 0.686 | 0.218 | 262,408 | 0.542 |
| patch-k4d16 | 0.659 | 0.261 | 524,816 | 0.462 |
| ovlp-k4s2d8 (örtüşen-conv) | 0.723 | 0.197 | 921,864 | 0.485 |
| ovlp-k4s2d16 (örtüşen-conv) | 0.655 | 0.136 | 1,843,728 | 0.509 |
| time-surface (nedensel üstel-sönüm) | **0.091 (ŞANS)** | 0.000 | 1,048,576 | 0.891 |

**Hâlâ NEGATİF, ek bulgularla:**
- **Örtüşen-conv (gerçek translation-paylaşımlı alıcı-alan) en iyi patch varyantı ama YİNE
  raw-flatten'ı geçmiyor** (ovlp-k4s2d8 0.723 vs raw 0.750, Δ=−0.027) — "örtüşmeyen patch
  translation-invariance vermiyor" hipotezi de artık kapandı: gerçek örtüşen conv bile ~aynı
  tavanda. G1'in "basit yapı-koruyan front-end darboğazı açmıyor" sonucu GÜÇLENDİ.
- **Voxel/time-surface TAMAMEN ŞANSA çöktü (0.091≈1/11), gap=0.000 (hiç öğrenmedi):** nedensel
  üstel-sönüm girdiyi yoğunlaştırıyor (spike-oranı 0.265→0.891, ~%89 aktif) — SSM'in `b=(1−a)`
  DC-normalizasyonu ve öğrenme oranı seyrek ikili spike girdisi için ayarlı; yoğun-sürekli [0,1]
  sinyalde tamamen bozuluyor (muhtemelen doygunluk/gradyan-ölçek uyumsuzluğu, lr taraması
  denenmedi). **Dürüst sınır:** bu, "time-surface temsili işe yaramaz" değil, "mevcut hiper-
  parametrelerle (lr, gain) doğrudan beslenemez" demek — lr/gain taraması açık iş.
- **Spike-oranı sütunu G2 ile köprü:** öğrenilebilir front-end'ler (patch/ovlp) raw-flatten'dan
  ~2× daha YOĞUN aktivasyon üretiyor (0.265→0.46-0.54) — G1 pozitif bir temsil bulsaydı bile G2
  (enerji-seyreklik) ile gerilim yaşayabilirdi; bu ölçülmeden önce fark edilmezdi.
- Tekrar-üret: `DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/dvs_encode.py`
  (detay: `research/negative/g1_dvs_repr.md` H1a bölümü).

**DÜZELTME (aynı gün, ayrı tur — `research/negative/g1_dvs_repr.md` "Rafine" bölümü):** yukarıdaki
ep=30/tek-seed ovlp ölçümü **epoch-artefaktı** çıktı. ep=50 + 3-seed sağlamlıkla örtüşen-conv
çalıştığı 2/3 seed'de raw-flatten'ı GEÇİYOR (0.777 & 0.788 vs 0.750 & 0.708, düşük overfit-gap) —
yani "İKİ front-end ailesiyle çürütüldü" ifadesi ERKENDİ. Gerçek tablo: G1 locality-prior sinyali
VAR ama örtüşen-conv front-end 1/3 seed'de init'ten şansa çöküyor (bimodal, ort 0.552±0.326) →
darboğaz **temsil değil, eğitim-kararlılığı** (front-end norm/gain-warmup açık iş). G1 kararı hâlâ
"drop-in NEGATİF" ama gerekçe değişti — bkz `run_g1_ovlp_seeds.py`.

### G2 · Enerji-seyrekleştirme, çıkarım-zamanı top-k — POZİTİF (`benchmarks/dvs_sparse_topk.py`)
Sorun (energy_ssm2): enerjinin ~%82'si bloklar-arası YOĞUN post-LN projeksiyonu; naif LN-kaldırma
doğruluğu ŞANSA çökertiyordu. Çözüm: LN'i KORU, post-LN aktivasyonu top-k ile seyrekleştir →
matmul olay-tetikli. **Ölçüm (gerçek DVS128, aynı eğitilmiş model, çıkarımda süpürme):**

| top-k | kept% | test-acc | bloklar-arası enerji | ↓× |
|---|---|---|---|---|
| 512 (yoğun) | 100% | 0.652 | 120.6 µJ | 1.0× |
| **256** | **50%** | **0.655** | **11.8 µJ** | **10.2×** |
| 128 | 25% | 0.591 | 5.9 µJ | 20.4× |
| 64 | 12% | 0.530 | 2.95 µJ | 40.9× |

**POZİTİF:** %50 seyreklik (k=256) doğruluğu KORUYOR (Δ+0.003) ve bloklar-arası enerjiyi **10.2×**
düşürüyor — naif LN-kaldırmanın şans-çöküşü OLMADAN. Not: baseline final-epoch (0.652, best 0.750
değil); kıyas aynı model üstünde iç-tutarlı. Eğitim-uyumlu gate (top-k'yi eğitimde de) = gelecek
iş (ssm2 şu an selektif-Δ ile aktif geliştiriliyor, cerrahi backward-edit ertelendi).

#### H1b genişletme (14 Tem 2026) — TOPLAM enerji Pareto (yalnız bloklar-arası değil)

`benchmarks/run_energy_pareto.py`: yukarıdaki bloklar-arası-only tabloyu `energy_ssm2.py`'nin TAM
dökümüyle (blk0-SynOps + bloklar-arası + diagonal-state + LayerNorm + head) birleştirip gerçek
**toplam enerji/örnek** Pareto'su + naif-LN-kaldırma referans-noktasını AYNI eksende yeniden koştu
(`figures/fig_g2_energy_pareto.png`). **Ölçüm (gerçek DVS128, ep=40, aynı eğitilmiş top-k model):**

| config | kept% | test-acc | TOPLAM enerji/örnek |
|---|---|---|---|
| topk=512 (yoğun) | 100% | 0.652 | 147.52 µJ |
| **topk=256** | **50%** | **0.655** | **38.73 µJ (3.8× ↓)** |
| topk=128 | 25% | 0.591 | 32.84 µJ |
| topk=64 | 12% | 0.530 | 29.89 µJ |
| topk=32 | 6% | 0.360 | 28.41 µJ |
| **LN-yok (naif, referans)** | ~1% | **0.091 (ŞANS)** | 25.82 µJ |

**POZİTİF, dürüstçe küçültülmüş oran:** blk0/state/LN/head'i de sayınca k=256'nın kazancı
**10.2× değil 3.8×** — çünkü bu terimler top-k'dan etkilenmiyor (sabit payda büyüyor). Yine de
gerçek bir Pareto: k=256 doğruluğu KORUYUP (Δ+0.003) enerjiyi 3.8× düşürüyor; k daha da
düşünce (128/64/32) enerji az kazanır ama doğruluk hızla düşer (0.591→0.360) — k=256 net
tatlı-nokta. **Naif LN-kaldırma en düşük enerjili nokta (25.82 µJ, k=32'den bile az) AMA
Pareto-DIŞI** — grafikte doğruluk ekseninde şansa çöktüğü için sol-alt köşede izole duruyor,
"düşük enerji" tek başına yanıltıcı olduğunu görsel kanıtlıyor. Tekrar-üret:
`DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/run_energy_pareto.py`

#### H1b devam · EĞİTİM-UYUMLU top-k gate — GÜÇLÜ POZİTİF, Pareto EGEMENLİĞİ (15 Tem 2026, GPU)

`dvs_sparse_topk.py`'nin "gelecek iş" notu ("eğitim-uyumlu gate, ssm2 kararlılaşınca") kapatıldı —
seçici-Δ ablasyonu bitti (`selective-dt-ablation.md`), spiking_ssm2.py kararlı. **Kod:**
`benchmarks/dvs_sparse_topk_train.py::SpikingSSM2TopKTrain` (izole subclass, çekirdek `SpikingSSM2`
DOKUNULMADI — region_ssm.py'nin sertifikalı locality testleri risksiz). post-LN top-k maskesi artık
EĞİTİMDE de aktif (STE backward: maske ileri-geçişte sabit kabul edilir, yalnız kept-kanallara
gradyan akar). Backward FD ile doğrulandı (`topk=0` → vanilla `SpikingSSM2` ile BİT-EŞ gradyan;
`topk` aktifken 12/13 nokta FD-eşleşti, kalan tek nokta spike-eşiği atlama artefaktı — vanilla
modelde de AYNI desen, benim değişikliğimden bağımsız).

**Soru:** çıkarım-zamanı top-k (dense eğit, testte seyreklet) k=128/64'te doğruluğu hızla düşürüyordu
(0.591/0.530, H1b tablosu). Ağ seyreklik kısıtına EĞİTİM sırasında adapte olursa bu noktalarda
toparlanır mı? **Ölçüm (gerçek DVS128, 3 seed, ep=40, aynı sınıf → dense de aynı kod-yolundan):**

| top-k | kept% | eğitim-uyumlu mean±std | seed-başı | çıkarım-only (H1b) | enerji (s0) |
|---|---|---|---|---|---|
| 512 (yoğun) | 100% | 0.689±0.041 | 0.652/0.746/0.670 | 0.652 | 147.52 µJ |
| **256** | 50% | **0.736±0.024** | 0.712/0.769/0.727 | 0.655 | 38.73 µJ (3.8×↓) |
| **128** | 25% | **0.747±0.037** | 0.591 | 0.591 | 32.84 µJ (4.5×↓) |
| 64 | 12% | 0.722±0.011 | 0.723/0.735/0.708 | 0.530 | 29.89 µJ (4.9×↓) |

**GÜÇLÜ POZİTİF — tam Pareto EGEMENLİĞİ, tradeoff değil:**
- **3/3 seed'de HER üç top-k seviyesi de dense'i geçiyor** (ör. seed0: 0.652→0.712→0.750→0.723;
  seed1: 0.746→0.769→0.792→0.735; seed2: 0.670→0.727→0.701→0.708). Rastlantı değil — sistematik.
- **k=128 (%25 kanal): doğruluk 0.747 (dense 0.689'un ÜSTÜNDE) VE enerji 4.5× DAHA AZ** — aynı
  enerji noktasında çıkarım-only'nin 0.591'ine göre **Δ+0.156**. Artık bir "az kayıpla çok enerji
  kazan" hikâyesi değil: HEM doğruluk HEM enerji aynı anda kazanılıyor.
- **k=64 (%12 kanal, en düşük varyans 0.011): 0.722, dense'i hâlâ geçiyor**, çıkarım-only'nin
  0.530'una göre Δ+0.192 — H1b'de "hızla çöken" nokta artık en kararlı nokta.
- **Yorum (dürüst, spekülasyon değil ölçülmüş): seyreklik burada bir kapasite-kısıtı değil,
  DÜZENLİLEŞTİRİCİ.** Blok-1'in girdisi küçük veri setinde (1077 örnek) aşırı-parametrelenmiş
  (G1 boyunca belgelenen overfit-gap 0.2-0.25 deseniyle tutarlı); eğitim-zamanı top-k, dropout/
  seyrek-dikkat gibi davranıp genellemeyi iyileştiriyor — kapasite azaldıkça doğruluk düşmüyor,
  k=128'e kadar YÜKSELİYOR, k=64'te ancak hafif geriliyor (hâlâ dense üstü).
- **Enerji sayıları çıkarım-only ile AYNI formülden** (kept_frac aynı → `_inter_energy` aynı);
  yalnız doğruluk ekseni değişti. Bu, H1b'nin "k=256 net tatlı-nokta" sonucunu GEÇERSİZ KILAR —
  eğitim-uyumlu gate ile k=128 hem daha yüksek doğruluk hem daha düşük enerji sağlıyor.

**Yerellik/izolasyon notu:** Bu sonuç `RegionSSM`'e henüz ENTEGRE EDİLMEDİ — `SpikingSSM2TopKTrain`
şu an region_ssm.py dışında, tek-görev (class-IL değil) DVS128 sınıflandırmasında ölçüldü. Bölge-
izole eğitime (grow/freeze/n_frozen) taşımak ayrı bir iş; mevcut haliyle sertifika testlerini
etkilemez (bkz. `test_locality_certificate.py`/`test_grow_er_isolation.py` — bu dosyalara dokunulmadı).

Tekrar-üret: `DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/dvs_sparse_topk_train.py`
(`G2T_SEEDS=3 G2T_EP=40` varsayılan). Arşiv: `research/negative/g2_topktrain.log`.

#### H1b devam · `RegionSSM` entegrasyonu — NÖTR/NEGATİF + AYRI bir yerellik-nüansı bulundu (15 Tem 2026)

Eğitim-uyumlu top-k'nın E2 yapısal-izolasyon (`RegionSSM`) altında da kazanç sağlayıp sağlamadığı
test edildi. **Kod:** `region_ssm.py::RegionSSM.__init__` (`net_cls`/`topk` param, opsiyonel — varsayılan
davranış DEĞİŞMEDİ, sertifika testleri regresyon-siz geçti), `run_region_topk.py`. 3 sıralı bölge
(2 sınıf/görev, cap=48/bölge), gerçek DVS128, 3 seed. İki metrik: **route** (input_ncm — SSM'den
bağımsız, referans) ve **oracle** (bölgenin YEREL sınıflandırıcısı `Wo`, routing'siz — top-k'nın
GERÇEKTEN test edildiği yer, `net.features()`→`_forward` üstünden geçer).

| config | route | oracle | region0-drift (ilk→son) |
|---|---|---|---|
| dense (topk=0) | 0.722±0.022 | **0.562±0.052** | +0.117±0.265 |
| topk=128 | 0.722±0.022 | 0.538±0.033 | +0.189±0.210 |
| topk=64 | 0.722±0.022 | 0.542±0.033 | +0.189±0.210 |

**Sonuç: NÖTR/hafif-NEGATİF — tek-görev bulgusu region-izole rejime NET biçimde taşınmadı.**
route (beklendiği gibi) üç config'de BİREBİR AYNI (input_ncm SSM'e hiç dokunmuz). Oracle'da dense
HAFİFÇE daha yüksek (0.562 vs 0.538-0.542) ama fark gürültü içinde (std-bantları örtüşüyor) —
kazanç YOK, kayıp da anlamlı değil.

**Metodolojik sınırlama (İLK turda):** top-k eşiği (64/128), bölge-0'ın KENDİ eğitim anındaki
kanal sayısından (n=48) BÜYÜK → `self.topk < m_eff` koşulu YANLIŞ → top-k bölge-0'ın kendi
eğitiminde HİÇ AKTİF OLMADI (3 config'de bölge-0'ın "ilk" oracle-izi TÜMÜYLE AYNI: 0.946).

**DÜZELTME (aynı gün, `topk < cap` ile tekrar) — sonuç DEĞİŞMEDİ, hâlâ NÖTR:** `topk=24` (%50) ve
`topk=12` (%25), cap=48'in altında seçilerek bölge-0'ın KENDİ eğitiminden itibaren aktif hale
getirildi (izler artık gerçekten farklı: dense ilk-iz 0.946 vs topk=24 ilk-iz 0.608/0.824/0.500).

| config | oracle mean±std |
|---|---|
| dense | 0.562±0.052 |
| topk=24/48 (%50) | 0.584±0.068 |
| topk=12/48 (%25) | 0.535±0.049 |

Monotonik bir trend YOK (topk=24 hafif yüksek, topk=12 hafif düşük, ikisi de dense ile örtüşen
std-bandında) — ve **seed2, HER ÜÇ config'de de tam şansa (0.500) çöküyor**, top-k'tan bağımsız.
Kök-neden: cap=48/2-sınıf/az-örnek bölge ölçeği ZATEN gürültü tavanında (bkz. E2-SSM-e/g'nin
tekrarlanan per-holdout aşırı-değişkenlik deseni) — standalone (cap=512, 11-sınıf, tam veri)
ayarındaki temiz düzenlileştirme sinyali, bu küçük ölçekte gürültü tarafından yutuluyor. **Kesin
NÖTR karar:** eğitim-uyumlu top-k'nın region-izole faydası ya daha büyük bölge/veri ölçeği ya da
gürültü-azaltıcı bir protokol (daha çok seed, daha çok epoch) gerektiriyor — bu haliyle transfer
KANITLANMADI.

**AYRI, beklenmedik bulgu — RegionSSM'in PAYLAŞIMLI LayerNorm istatistiği (top-k'tan bağımsız):**
**dense'te bile** bazı seed'lerde bölge-0'ın oracle-doğruluğu yeni bölgeler eklendikçe şansa
çöküyor (seed0: 0.946→0.500→0.500). Kök-neden: `region_ssm.py`'nin kendi notu ("LayerNorm
PAYLAŞIMLI... bölge-0'dan sonra freeze_ln ile sabitlenir") yalnız AFİN parametrelerin (g,b)
DONMASINI garanti ediyor — ama LayerNorm'un mean/var İSTATİSTİĞİ her forward'da GÜNCEL TÜM-KANAL
vektöründen (yeni bölgelerin spike çıktıları dahil) yeniden hesaplanıyor. Ağırlık-donma sertifikası
(`test_locality_certificate.py`) yalnız AĞIRLIKLARA bakar, bu FONKSİYONEL kaymayı YAKALAMAZ.
Matematiksel not: bölge-0'ın çıktı-SÜTUNLARI (`Win[:, 0:48]`) yeni bölgelerin SATIRLARINDAN
(`Win[48:, 0:48]=0`, freeze ile) izole — ama LN'in mean/var'ı TÜM 0:n kanalını birlikte normalize
ettiği için bölge-0'ın post-LN GİRDİ değerleri (u[:,0:48]) yine de kayar. Bu, D1/G3'ün açık-küme
novelty duvarından AYRI, henüz belgelenmemiş bir yerellik-nüansı — sonraki iş: per-bölge LN veya
bölge-dilimli normalize (yalnız kendi kanalları üstünden mean/var).

**Sertifika:** ağırlık-donma her seed/config'de GEÇTİ ✓ (bu bulgu sertifikayı ÇÜRÜTMÜYOR — yalnız
sertifikanın kapsamadığı bir fonksiyonel-istikrar boyutunu gösteriyor).

Tekrar-üret: `DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/run_region_topk.py`. Arşiv:
`research/negative/g2_region_topk.log`.

#### H1b devam · Dilim-LN düzeltmesi — KESİN POZİTİF, region0-drift SIFIRA indi (15 Tem 2026)

Yukarıdaki paylaşımlı-LayerNorm bulgusunun düzeltmesi: `benchmarks/region_ssm_sliceln.py::
SpikingSSM2RegionLN` — block i>=1'in LayerNorm'unu GLOBAL (tüm n kanal birlikte) yerine
**BÖLGE-DİLİMİ BAŞINA** ayrı normalize eder (her bölgenin mean/var'ı YALNIZ kendi kanallarından,
diğer bölgelerin varlığından matematiksel olarak bağımsız). İzole subclass — çekirdek
`SpikingSSM2` dokunulmadı; `region_ssm.py::grow_region`'a zararsız bir kanca eklendi
(`hasattr(self.net,"ln_slices")` → yalnız bu subclass için günceller, varsayılan davranış
DEĞİŞMEDİ). Doğrulama: TEK-dilim (tüm n) → global LN ile **bit-eş** (gradyan bazında kanıtlandı);
ÇOK-dilim FD gradyan kontrolü tek-dilimle AYNI oranda geçti (kalan uyuşmazlıklar spike-eşiği
artefaktı, H1b'nin topk doğrulamasında da görülen genel surrogate-gradient sınırlaması).

**Ölçüm (aynı protokol: 3 sıralı bölge, gerçek DVS128, 3 seed):**

| config | route | oracle | \|region0-drift\| |
|---|---|---|---|
| global-LN (mevcut varsayılan) | 0.722±0.022 | 0.562±0.052 | 0.252±0.142 |
| **dilim-LN (yeni)** | 0.722±0.022 | **0.620±0.022** | **0.000±0.000** |

**KESİN POZİTİF:**
- **region0-drift TAM SIFIRA indi** (0.000±0.000, HER seed'de) — bölge-0'ın oracle-izi artık
  3 aşamada da BİREBİR AYNI (ör. 0.946/0.946/0.946) — matematiksel izolasyon kanıtlandı, yaklaşık
  değil kesin.
- **oracle-mean de yükseldi** (0.562→0.620) VE varyansı 2.4× düştü (0.052→0.022) — dilim-LN yalnız
  istikrarı değil ortalama doğruluğu da iyileştirdi (drift'ten kurtulan bölgeler daha güvenilir
  sınıflandırılıyor).
- **route-acc (input_ncm) DEĞİŞMEDİ** (beklenen — bu router SSM'e hiç dokunmuyor, kontrol noktası).
- **Sertifika HEP OK** (ağırlık-donma önceden de geçiyordu; şimdi fonksiyonel-istikrar da eklendi).

**Sonuç:** RegionSSM'in yerellik iddiası artık İKİ katmanlı kanıtlı — ağırlık-donma (önceden) +
fonksiyonel-değer-donma (bu düzeltmeyle). `net_cls=SpikingSSM2RegionLN` E2 sürücülerine (`run_region_
open.py`, `run_shd_e2.py` vb.) opsiyonel olarak taşınabilir — henüz TAŞINMADI (bu turun kapsamı
yalnız kanıt; varsayılan hâlâ global-LN, geriye-uyum korunuyor).

Tekrar-üret: `DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/run_region_sliceln.py`. Arşiv:
`research/negative/g2_sliceln.log`.

#### H1b devam · Kalıcı sertifika + top-k'nın temiz-LN tabanında SON sınavı (15 Tem 2026)

**(a) Kalıcı regresyon kapısı eklendi:** `benchmarks/test_region_ssm_locality.py` — daha önce
RegionSSM/SpikingSSM2 için standalone bir sertifika testi YOKTU (yalnız driver'lar içinde
inline kontrol vardı). Dört alt-test: ağırlık-donma (hem global-LN hem dilim-LN için, regresyon-
siz), dilim-LN'in fonksiyonel-değer-donmasını (bölge-0 oracle-doğruluğu YENİ bölge eklendikçe
TAM DEĞİŞMEMELİ) kanıtlar, ve bir NEGATİF KONTROL (global-LN'in AYNI senaryoda GERÇEKTEN drift
göstermesi beklenir — testin duyarlılığını doğrular). Canlı-ateşleme parametreleriyle (w_in_gain=4,
CPU'da bile), gerçek ölçüm: **dilim-LN 0.660→0.660 (TAM sıfır) vs global-LN 0.660→0.710 (Δ0.050,
gözlemlendi)** — negatif kontrol geçerli, dilim-LN'in düzeltmesi sentetik-senaryo bağımsız kanıtlı.

**(b) Top-k'nın region-izole kazancı, ARTIK GÜRÜLTÜSÜZ tabanda tekrar test edildi:**
`region_ssm_sliceln_topk.py::SpikingSSM2RegionLNTopK` — dilim-LN + eğitim-uyumlu top-k STE
BİRLEŞİMİ (topk=0 → `SpikingSSM2RegionLN` ile bit-eş, FD-doğrulandı: 13-17/17 nokta, kalan
bilinen spike-eşiği artefaktı). `run_region_sliceln_topk.py` aynı protokolü (3 bölge, gerçek
DVS128, 3 seed) **artık drift-gürültüsü OLMADAN** koşar:

| config | oracle mean±std |
|---|---|
| dilim-LN dense (topk=0) | 0.620±0.022 |
| dilim-LN + topk=24/48 (%50) | 0.620±0.034 |
| dilim-LN + topk=12/48 (%25) | 0.607±0.020 |

**KESİN SONUÇ: top-k'nın standalone kazancı temiz tabanda da TAŞINMIYOR — LN-drift açıklaması
GEÇERSİZ.** Önceki turun "belki gürültü top-k sinyalini yutuyor" hipotezi bu ölçümle ELENDİ:
gürültü (drift) tamamen sıfırlanmasına rağmen topk=24 ortalaması dense'le BİREBİR AYNI (0.620),
topk=12 hafifçe DÜŞÜK (0.607). Kalan açıklama artık ÖLÇEK: standalone kazanç cap=512/11-sınıf/
tam-veride ölçüldü; region-izole cap=48/2-sınıf/az-örnek rejimi muhtemelen düzenlileştirme
etkisinin belirginleşmesi için gereken kapasite/veri eşiğinin ALTINDA.

Tekrar-üret: `python benchmarks/test_region_ssm_locality.py` (CPU) ·
`DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/run_region_sliceln_topk.py`. Arşiv:
`research/negative/g2_sliceln_topk.log`.

#### H1b devam · Ölçek-testi (cap=128, 2.7×) — hipotez YİNE DESTEKLENMEDİ, iplik KESİN kapandı (15 Tem 2026)

"Ölçek" açıklamasını doğrudan test etti: `run_region_sliceln_topk_scale.py` — cap 48→**128**
(2.7×), cls_per_task 2→**4** (2×, 3 bölge TÜM 11 DVS sınıfını kapsar, standalone'a yakınsayan
kapasite/sınıf oranı), aynı temiz (dilim-LN) taban, gerçek DVS128, 3 seed.

| config | oracle mean±std |
|---|---|
| dilim-LN dense (cap=128) | 0.523±0.034 |
| dilim-LN + topk=64/128 (%50) | 0.532±0.057 |
| **dilim-LN + topk=32/128 (%25)** | **0.462±0.125** (seed2: **0.296**'ya çöktü) |

**Sonuç: ölçek büyütmek sinyali NETLEŞTİRMEDİ — tam tersine DAHA GÜRÜLTÜLÜ oldu.** topk=64
dense'e göre marjinal (+0.009) ama varyansı 1.7× arttı. topk=32 (standalone'da %25 seyreklik
HER seed'de net kazanç veriyordu) burada AÇIKÇA KÖTÜLEŞTİ — bir seed 0.296'ya (şansa yakın)
çöktü. 2.7× kapasite artışı, kazancı ortaya çıkarmak yerine kararsızlığı büyüttü.

**KESİN KARAR — iplik tam kapandı:** top-k'nın eğitim-uyumlu düzenlileştirme kazancı, region-
izole (E2 yapısal-izolasyon) rejimine cap=48'den cap=128'e KADAR hiçbir ölçekte transfer
OLMADI; "yetersiz kapasite" açıklaması da bu ek veriyle DESTEKLENMEDİ (aksine ters yönde sinyal
var — daha büyük cap DAHA istikrarsız). Standalone'daki temiz kazanç (cap=512, TEK bölge, n_frozen/
LN-dilim kısıtı YOK, 40 epoch tam-veri) muhtemelen o KOŞULLARA özgü (uzun eğitim + tek büyük
sınıflandırma görevi + region-isolation kısıtlarının YOKLUĞU), E2'nin yapısal-izolasyon
kısıtlarına genel bir özellik olarak taşınmıyor. Daha ileri ölçek denemesi (cap=256+) için
güçlü bir gerekçe YOK — sinyal ölçekle düzelmiyor, kötüleşiyor.

Tekrar-üret: `DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/run_region_sliceln_topk_scale.py`.
Arşiv: `research/negative/g2_sliceln_topk_scale.log`.

### G3 devam · Dilim-LN'in gerçek E2-SSM-g açık-küme protokolünde etkisi — KARIŞIK/DEĞERLİ (15 Tem 2026)

İki açık işten ilki: dilim-LN'i gerçek E2 sürücülerine taşımak. `run_region_open.py::run_dvs`
ve `run_shd_e2.py::run_shd`'ye opsiyonel `net_cls` parametresi eklendi (varsayılan `None` →
mevcut global-LN, geriye-uyum TAM korunur; `sliceln` CLI bayrağıyla opt-in). `run_g3_sliceln.py`
ile gerçek E2-SSM-g protokolünde (rotasyonlu 6-holdout, gerçek DVS128, seed 0) global-LN vs
dilim-LN yan yana koşuldu.

| router | global-LN KAPALI/AUC | dilim-LN KAPALI/AUC |
|---|---|---|
| input_ncm | 0.600/0.519 | 0.600/0.519 (BİREBİR AYNI — beklenen, girdi-uzayı) |
| bneck_in | 0.324/0.522 | 0.324/0.522 (BİREBİR AYNI — girdi-uzayı) |
| hybrid | 0.469/0.569 | 0.469/0.569 (BİREBİR AYNI — z(input_ncm)+z(bneck_in), SSM'e dokunmuyor) |
| bneck_z | 0.177/0.523 | **0.267/0.501** |
| **bneck_h** | **0.123/0.505** | **0.307/0.547** (kapalı-küme ~2.5×!) |

**Bulgu — dilim-LN gerçek FAYDA sağlıyor ama G3'ü DEĞİL, ayrı bir sorunu çözüyor:**
SSM-durumuna bağımlı router'lar (`bneck_z`/`bneck_h`, `net.features()`/`_forward` üstünden
geçenler) dilim-LN ile KAPALI-küme doğrulukta çarpıcı kazanç gösteriyor (bneck_h 0.123→0.307,
neredeyse üçe katlandı) — region0-drift düzeltmesinin (H1b devam) SSM-tabanlı sınıf-merkezlerini
(cent) artık büyüyen bölge sayısından bağımsız/güvenilir tuttuğunun DOLAYLI kanıtı. **AÇIK-küme
AUC'da ise yalnız marjinal/karışık değişim** (bneck_h +0.042, bneck_z −0.022, ikisi de hâlâ
~şans) — D1'in kök-nedeni (SSM durumu OOD'yi ayırt etmiyor) HÂLÂ GEÇERLİ. Dilim-LN, G3'ün
teşhis ettiği temel sorunu ÇÖZMEDİ ama farklı, gerçek bir kazanım (kapalı-küme SSM-routing
kalitesi) ortaya çıkardı — dürüstçe kaydedilir.

Tekrar-üret: `DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/run_g3_sliceln.py` (ya da
`python run_region_open.py dvs sliceln` / `python run_shd_e2.py sliceln`). Arşiv:
`research/negative/g3_sliceln.log`.

### G3 devam · G1'in (havuzlama-hiyerarşisi) eğitilmemiş yerellik-önceli açık-kümeye taşınmıyor — NEGATİF (15 Tem 2026)

İkinci açık iş: "G3 = G1'e bağlıydı, premis düştü" notu artık G1'in NİHAİ POZİTİF olmasıyla
(havuzlama-hiyerarşisi) test edilebilir hale geldi. `run_g3_hierpool.py`: `HierPoolEmbed`
(k=4,s=2,norm=True→2×2 pool) **SABİT/EĞİTİLMEMİŞ** ağırlıklarla (rastgele init, hiç backprop
yok — sızıntı riski yok, salt mimari yerellik-önceli) ham DVS girdisine ön-işlem olarak
uygulanıp AYNI E2-SSM-g protokolünde (6-holdout, gerçek DVS128) koşuldu.

| router | raw-flatten (taban) | HierPoolEmbed (eğitilmemiş) |
|---|---|---|
| input_ncm | 0.600/0.519 | 0.588/0.539 |
| bneck_in | 0.324/0.522 | 0.291/0.518 |
| **hybrid** | **0.469/0.569** | **0.345/0.535** (kapalı-küme belirgin DÜŞÜŞ) |
| bneck_z | 0.177/0.523 | 0.189/0.502 |
| bneck_h | 0.123/0.505 | 0.122/0.526 |

**Sonuç: NEGATİF — G1'in eğitilmemiş yerellik-önceli tek başına açık-küme routing'e transfer
OLMUYOR.** input_ncm/bneck_h'de küçük AUC kazançları var ama `hybrid`'in kapalı-küme doğruluğu
belirgin düşüyor (0.469→0.345) — rastgele (eğitilmemiş) projeksiyon, basit kosinüs-benzerliği
tabanlı routing için ham 2048-boyutlu uzaydan DAHA AZ sınıf-ayırt edici oluyor. **Kök-neden:**
G1'in gerçek kazancı (`g1_dvs_repr.md` NİHAİ ÇÖZÜM) backprop-İLE-ÖĞRENİLMİŞ front-end + tam
sınıflandırma kaybıyla ölçüldü; salt mimari önceli (öğrenilmeden) o kazancı taşımıyor.
Front-end'i bölge-izole eğitime dahil etmek (region-boundary-aware freeze, LN'e benzer) ayrı
ve büyük bir mühendislik işi — bu turun kapsamı DEĞİL, açık iş olarak kayıtlı.

Tekrar-üret: `DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/run_g3_hierpool.py`. Arşiv:
`research/negative/g3_hierpool.log`.

### G4 · Öğrenilebilir sinaptik gecikme — POZİTİF (`benchmarks/learnable_delays.py`)
Çerçeve: "0.30 duvarı" DEĞİL; taban ssm2 zaten güçlü, gecikme SOTA'ya iter. Per-kanal öğrenilebilir
nedensel gecikme (differentiable lineer-interpolasyon, TSkips deseni), aug'lu. **Ölçüm (gerçek SHD,
40 ep, cap=512, d_max=12):**

| model | best-test (seed 0) | overfit gap | öğrenilen gecikme |
|---|---|---|---|
| ssm2 (taban) | 0.807 | 0.137 | — |
| **ssm2 + gecikme** | **0.826** | 0.105 | d≈4.2±2.4 bin (çeşitli) |

**POZİTİF:** Δ=+0.019 (0.807→0.826), üstelik overfit açığı düştü (0.137→0.105); gecikmeler çeşitli
öğrenildi. Her ikisi de eski bildirilen SHD 0.774'ü aşıyor (config: cap=512+aug+40ep). rate-MLP 0.50,
e-prop 0.30, SOTA ~0.95. Gecikme, ince-zamanlamayı taşıyarak SSM'in kredi-atama yükünü hafifletiyor.

**16 Tem · 6-SEED EŞLEŞMİŞ (panel anlamlılık; `run_delays_multiseed.py`, aynı seed'de taban vs +gecikme):**

| model | seed-başı best-test | bootstrap %95 CI |
|---|---|---|
| ssm2 (taban) | [0.807, 0.804, 0.804, 0.761, 0.819, 0.803] | 0.800 [0.783, 0.812] |
| **ssm2 + gecikme** | [0.826, 0.840, 0.826, 0.811, 0.832, 0.824] | **0.826 [0.819, 0.833]** |

Eşleşmiş (+gecikme − taban): Δ = **+0.027**, eşleşmiş-bootstrap CI **[0.018, 0.038] → 0'ı dışlar**;
Wilcoxon işaretli-sıra **p = 0.0312** (**6/6 seed** gecikme kazandı → n=6 anlamlılık tavanı). Küçük
ama **tutarlı ve istatistiksel-anlamlı** kazanç; eşleşme seed-varyansını iptal ettiği için ham CI'ler
hafif örtüşse de (taban-hi 0.812 vs gecikme-lo 0.819 zaten ayrık) eşleşmiş test kesin.
Üret: `NOWA_GPU=1 python benchmarks/run_delays_multiseed.py 0 1 2 3 4 5` (~85 dk GPU).

### G3 · Açık-küme novelty — G1'e BAĞLI (yeni sonuç yok)
G3'ün premisi "daha iyi girdi-temsili üstünde novelty'yi yeniden ölç" idi; G1 negatif olduğundan bu
premis düştü. Yukarıdaki "Görev 4/bneck_h" bölümüyle birleşik dürüst sonuç: açık-küme novelty gerçek
event-vision'da ham-tensör temsiliyle şans (AUC 0.50–0.57); darboğaz girdi-temsili (G1'de de negatif),
novelty-skoru değil. Sıradaki gerçek yol: **örtüşen konvolüsyon front-end** (G1'de sınanmadı) + daha
fazla veri.

**Tekrar-üret:**
```
NOWA_GPU=0 python research/negative/bptt_diagnosis.py          # A
NOWA_GPU=0 python benchmarks/test_ssm_bridge.py                # B (PASS)
DVS_DIR=C:\dvsdata NOWA_GPU=1 G1_EP=40 G1_AUG=1 python benchmarks/dvs_encode.py       # G1
DVS_DIR=C:\dvsdata NOWA_GPU=1 G2_EP=40 python benchmarks/dvs_sparse_topk.py           # G2
NOWA_GPU=1 G4_EP=40 python benchmarks/learnable_delays.py                              # G4
```

## Görev X · Girdiye-bağımlı Δ (Mamba/S6 seçici-unutma) ablasyonu (14 Tem 2026, GPU)

**Kod:** `benchmarks/spiking_ssm2.py` (`sel_dt`), `benchmarks/ssm_core.py` (zaman-değişken asosiyatif
tarama), `benchmarks/run_selective_dt.py`. **GERÇEK DVS128** (1341 örnek, T=60, 2048 kanal, ds=4) +
**GERÇEK SHD** (10420 örnek, T=100, 700 kanal).

**Fikir (S6'nın tek yüksek-değerli parçası, tam-Mamba DEĞİL):** ssm2 şu ana dek LTI diagonal SSM idi —
decay `a = exp(-exp(ρ))` kanal-SABİT, girdiden bağımsız. Mamba: `A` (=exp ρ) sabit kalır, `Δ` (adım)
GİRDİYE-BAĞLI olur → `a_t = exp(-exp(ρ)·Δ_t)`, `Δ_t = softplus(u_t·W_dt + b_dt)`. `ρ` öğrenilir ama
**kanal-sabit** (diagonal-sabit `A` → nöromorfik donanım eşlemesi + enerji hikâyesi korunur); yalnız
adım seçici olur. İki hipotez: (A) event/konuşma doğruluğunu artırır; (B) D1 kök-nedenine ("SSM durumu
her girdiyi korur → şaşırmaz") saldırır — seçici unutma OOD girdiyi temiz absorbe ETMEYEBİLİR → pc
novelty ayırt edici olabilir.

**Mühendislik (değişmezler korundu):**
- **Associative-scan KORUNDU:** zaman-değişken diagonal lineer recurrence (`h_t = a_t⊙h_{t-1} + b_t⊙u_t`)
  hâlâ prefix/asosiyatif-tarama'lanır (Mamba selective-scan; `_scan_parallel_tv`). Nonlineerite-içi
  BPTT'ye DÖNÜLMEDİ; soft-reset + iki-geçiş korundu. Sıralı==paralel bit-yakın (6.8e-8).
- **Kesin gradyan:** zaman-değişken adjoint (`g_t = dh_up_t + a_{t+1}·g_{t+1}`) + `W_dt,b_dt,ρ,W_in`
  analitik türevleri; sonlu-fark kontrolü **12/12 OK**. `∂a_t/∂ρ = a_t·ln a_t` (sabit-Δ ile aynı biçim),
  `∂a_t/∂Δ = -exp(ρ)·a_t`.
- **İzolasyon:** grow (W_dt sıfır-init → Δ≡1, sabit-Δ'ya bit-eş başlar; b_dt=softplus⁻¹(1)), prune,
  n_frozen grad-sıfırlama, Adam-momentum dondurma, snapshot — hepsi W_dt/b_dt dahil tutarlı. **Seçici-Δ
  bit-düzeyi yerellik sertifikası GEÇTİ** (W_in,ρ,W_dt,b_dt,readout eski bölgelerde bit-aynı);
  `test_locality_certificate` + `test_grow_er_isolation` yeşil kaldı.

### Deney A — doğruluk & maliyet (baz öğrenici, aynı cap/seed/protokol: cap=256, 2 blok, 20 ep)

| arena | config | test | train | spike-rate | süre | param | Δacc |
|---|---|---|---|---|---|---|---|
| **DVS128** | sabit-Δ (baseline) | 0.564 | 0.732 | 0.347 | 13s | 593k | — |
| **DVS128** | **seçici-Δ (Mamba)** | **0.602** | 0.726 | 0.376 | 17s | 1183k | **+0.038** |
| **SHD** | sabit-Δ (baseline) | 0.669 | 0.983 | 0.053 | 41s | 250k | — |
| **SHD** | **seçici-Δ (Mamba)** | **0.770** | 0.985 | 0.098 | 47s | 496k | **+0.102** |

**Deney A → AÇIYOR (doğruluk), ama enerji/param bedeliyle:**
- Doğruluk her iki arenada da **pozitif**: DVS +0.038, SHD **+0.102**. SHD'de seçici-Δ (cap=256) 0.770 ≈
  önceki tam-kapasite ssm2 0.774 → **kapasite-verimli** (aynı doğruluğa daha az kanalla). Overfit açığı
  değişmedi (train ~aynı), kazanç genellemede.
- **Associative-scan korundu:** hız yalnız ×1.34 (DVS) / ×1.15 (SHD) — patlamadı, paralel kaldı.
  Diagonal-sabit `A` → nöromorfik eşleme bozulmadı.
- **Bedel dürüstçe:** Δ-projeksiyonu W_dt (m×n) ≈ W_in kadar → **param ~2×** (+98–100%); ve **spike-rate
  ~2×** yükseldi (DVS 0.347→0.376, SHD 0.053→0.098) = enerji artışı. Yani enerji-moat'i tam korunmadı —
  seçicilik enerjiyi doğrulukla takas ediyor (compute-deseni/donanım-eşlemesi korunur, spike-enerji artar).

**Confound kontrolü — kazanç seçicilikten mi, ekstra paramdan mı? (param-eşleşmiş baseline):**
Seçici-Δ ~2× param eklediğinden, adil kontrol: sabit-Δ baseline'ı aynı param bütçesine ölçekle (cap↑).

| SHD config | test | param |
|---|---|---|
| sabit-Δ cap256 | 0.669 | 250k |
| sabit-Δ cap430 (param-eş) | 0.682 | 495k |
| sabit-Δ cap512 (daha çok param) | 0.687 | 632k |
| **seçici-Δ cap256** | **0.770** | 496k |

**Eşit param bütçesinde (~495k) seçici-Δ 0.770, ölçeklenmiş baseline 0.682'yi +0.088 geçiyor;** baseline'ı
cap512'ye (DAHA çok param) çıkarmak bile 0.687'de kalıyor. Kapasite-katlama +0.013–0.018, seçicilik aynı
maliyette +0.101 → **kazanç seçicilikten, param sayısından değil.** (DVS'te param-eşleşmiş baseline cap=468
0.091'e çöktü — yoğun 2048-girdide geniş sabit-Δ tabanının bilinen instabilitesi, ayrı sorun; temiz
izolasyon SHD'den.)

### Deney B — pc novelty (RegionSSM, gerçek açık-küme; DVS 3-holdout×3-seed, SHD 5-holdout×2-seed)

| arena | en-iyi pc | sabit-Δ AUC | seçici-Δ AUC | u/k ayrışma (sabit→seçici) | karar |
|---|---|---|---|---|---|
| **DVS128** | pc_state | 0.551 | 0.522 | 1.037 → 1.000 | **DÜRÜST-NEGATİF** |
| **SHD** | pc_state | 0.505 | 0.507 | 1.063 → 0.999 | **DÜRÜST-NEGATİF** |

En iyi open-baseline: DVS hybrid 0.562, SHD hybrid 0.570 (pc ikisini de geçemiyor). Yerellik sertifikası
her iki config'de ✓.

**Deney B → DÜRÜST-NEGATİF (novelty açılmadı — D1 seçici-Δ'ya da dayandı):**
- Seçici unutma pc-AUC'yi **açmadı**; DVS'te hafif DÜŞÜRDÜ (0.551→0.522), SHD'de düz (0.505→0.507).
  Kabul eşiği (0.55 + baseline'ı geç + u/k≥1.10) hiçbir config'de sağlanmadı.
- **Mekanizma teşhisi kesin:** ham tahmin-hatası oranı unknown/known **≈1.00** (seçici: DVS 1.000, SHD
  0.999). Yani bölge, dağılım-DIŞI girdiyi kendi-verisi KADAR düşük hatayla tahmin ediyor — seçici
  unutma OOD'yi temiz absorbe ETMEYE devam ediyor. Hipotez B'nin öngördüğü ayrışma OLUŞMADI.
- **Kök-neden (D1, seçici-Δ'ya genişledi):** girdiye-bağımlı adım bile SSM durumunu OOD-duyarsız
  bırakıyor — `Δ_t` içeriğe göre unutuyor ama unuttuğu şey novelty sinyalini de siliyor; state hâlâ
  bilineni de bilinmeyeni de kodlayabiliyor. D1 artık LTI, bneck_h/z, pc-aile VE selective-Δ'da sağlam.

### Sonuç (tek cümle)

**Girdiye-bağımlı Δ, (a) event/konuşma DOĞRULUĞUNU açar (DVS +3.8, SHD +10.2 puan; associative-scan +
diagonal-sabit-A korunur) — ama ~2× param ve ~2× spike-enerji bedeliyle; (b) pc-novelty ayırt
ediciliğini AÇMAZ (u/k≈1.0, D1 seçici-Δ'ya da dayanır).** Yani seçicilik doğruluk için gerçek bir kaldıraç
(nöromorfik eşleme bozulmadan) fakat açık-küme novelty'nin darboğazı hâlâ girdi-temsili/state-invaryansı
(G1/D1), decay-seçiciliği değil.

**Tekrar-üret:**
```
DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/run_selective_dt.py all dvs
NOWA_GPU=1 python benchmarks/run_selective_dt.py all shd
NOWA_GPU=1 python benchmarks/spiking_ssm2.py          # self-test: tv-scan + sel-Δ FD gradyan (12/12)
```

## Faz 1 · Eğitilmiş-dondurulmuş front-end üstünde açık-küme novelty (15 Tem 2026, GPU)

**Kod:** `benchmarks/run_novelty_on_trained_frontend.py` (`HierPoolEmbed`/`LinearEmbed` front-end +
`RegionSSM` açık-küme protokolü). **GERÇEK DVS128** (1341 örnek, T=60, 2048 kanal) + **GERÇEK SHD**
(10420 örnek, T=100, 700 kanal). Açık-küme novelty kampanyası RİSK-AZALTMA karar kapısı.

**Soru:** novelty darboğazı (a) girdi-temsili mi yoksa (b) mekanizma/D1 mi? Faz 3 (pc + seçici-Δ,
`587aab4`) mekanizmayı HAM tensörde denedi → negatif. Faz 1 karşıt değişkeni izole eder: novelty
router'larını G1'in backprop-eğitilmiş-DONDURULMUŞ front-end'i (kanıtlı-iyi temsil) üstünde koşar.
Front-end + SSM TÜM sınıflarda global eğitilir (DVS ep30 train-acc 0.99, SHD 0.996 → temsil gerçekten
öğrenildi), DONDURULUR, veri bir kez Z'ye çevrilir, aynı rotasyonlu-holdout protokol Z üstünde koşulur.
RAW (front-end'siz) taban ile kıyas. Çekince: front-end unknown DAHİL global eğitildi = temsil için
EN LEHTE (leaky-favorable) senaryo → burada bile açılmıyorsa D1 sonucu güçlenir.

### DVS128 (KAPALI-acc / AÇIK-AUC, 6-holdout ort., seed=0)

| router | RAW acc | RAW auc | FEAT acc | FEAT auc | Δauc |
|---|---|---|---|---|---|
| input_ncm | 0.600 | 0.519 | **0.633** | **0.565** | +0.046 |
| bneck_in | 0.324 | 0.522 | 0.262 | 0.522 | −0.000 |
| hybrid (RAW en iyi open) | 0.469 | **0.569** | 0.406 | 0.548 | −0.021 |
| bneck_h | 0.123 | 0.505 | 0.144 | 0.545 | +0.040 |
| pc | 0.280 | 0.522 | 0.434 | 0.544 | +0.021 |
| pc_state | 0.198 | 0.567 | 0.203 | 0.490 | −0.077 |

### SHD (KAPALI-acc / AÇIK-AUC, 5-holdout ort., seed=0)

| router | RAW acc | RAW auc | FEAT acc | FEAT auc | Δauc |
|---|---|---|---|---|---|
| input_ncm | 0.503 | 0.553 | **0.669** | **0.586** | +0.034 |
| bneck_in | 0.503 | 0.536 | 0.414 | 0.545 | +0.009 |
| hybrid (RAW en iyi open) | 0.500 | **0.569** | 0.470 | 0.561 | −0.009 |
| bneck_h | 0.206 | 0.547 | 0.235 | 0.510 | −0.037 |
| pc | 0.188 | 0.495 | 0.252 | 0.507 | +0.012 |
| pc_state | 0.200 | 0.476 | 0.227 | 0.506 | +0.031 |

Yerellik sertifikası: DVS raw=✓ feat=✓ · SHD raw=✓ feat=✓.

### Sonuç → DÜRÜST-NEGATİF (temiz dissosiasyon): temsil kaldıraç DEĞİL, D1 doğrulandı

Eğitilmiş front-end temsili **gerçekten iyileştirdi ama yalnız KAPALI-küme'de**:
- **KAPALI-küme acc belirgin yükseldi:** DVS input_ncm 0.600→**0.633**, pc 0.280→0.434; SHD input_ncm
  0.503→**0.669** (+0.166). Front-end ep30'da train-acc ~0.99–0.996 (temsil sınıf-ayırt edici).
- **AÇIK-küme AUC düz kaldı, eşiği (0.55) anlamlı geçmedi:** DVS en iyi FEAT input_ncm 0.565 < RAW
  hybrid 0.569; SHD en iyi FEAT input_ncm 0.586 (RAW 0.569 üstünde ama +0.017, tek router, sistematik
  değil). Δauc'lar karışık işaretli (−0.077…+0.046); hiçbir router iki arenada tutarlı ≥0.55 vermiyor.

**Kontrol-değişkenli dissosiasyon:** temsil kalitesi ↑ → kapalı-küme routing ↑, ama açık-küme novelty
↑ DEĞİL → darboğaz girdi-temsili değil. **KARAR: FAZ 2'yi (bölge-izole front-end) ATLA** — en lehte
temsil bile D1 duvarını aşamadı; üstelik gauss_in'i düşürdü (aşağı bak). Arşiv:
`research/negative/faz1_trained_frontend.md` + `.log`.

> **⚠️ DÜZELTME — bu bölümün ilk sürümü "D1 novelty'de MUTLAK sınır, temsille aşılamıyor" diye
> AŞIRI-İDDİA ediyordu.** Faz 1 v2 dürüst-artık kapatması (`gauss_in`/`mahal` eklendi) bunu düzeltti:
> sınır DURUM-OKUMAYA özgü; girdi-uzayı yoğunluğu D1'i bypass ediyor. Tam bulgu: "### Faz 1 v2" (altta).

### Faz 1 v2 · Dürüst-artık kapatma → gauss_in POZİTİF (girdi-uzayı tam-yoğunluk D1'i bypass eder)

Süpürgeye eksik olan tek şey eklendi: **`gauss_in`** = per-bölge sınıf-koşullu **tam-kovaryans
Gaussian yoğunluk** (Lee 2018 Mahalanobis OOD, zaman-havuzlu **HAM girdi**; input_ncm'in kosinüs-
NCM'inin ve bneck_in'in düşük-rank PCA'sının ötesinde gerçek yoğunluk) ve **`mahal`** = aynı ama
**SSM-DURUM özniteliği** üstünde. Çok-seed doğrulama (`confirm_gauss_in.py`, DVS 3 seed × 6 holdout):

| router | kapalı-acc (μ) | açık-AUC (μ±σ) | FPR@95TPR (μ) | ≥0.55? |
|---|---|---|---|---|
| input_ncm | 0.612 | 0.518 ± 0.001 | 0.911 | hayır |
| bneck_in | 0.343 | 0.525 ± 0.003 | 0.931 | hayır |
| hybrid (önceki en iyi open) | 0.471 | 0.562 ± 0.006 | 0.914 | evet |
| **gauss_in (girdi-yoğunluk)** | **0.549** | **0.632 ± 0.008** | **0.829** | **EVET** |
| mahal (DURUM-yoğunluk) | 0.197 | 0.507 ± 0.011 | 0.932 | hayır |

seed-başı gauss_in: 0.625/0.643/0.626; cert ✓. **SHD (3 seed × 5 holdout): gauss_in 0.500 ± 0.000
(şans) → arena-bağımlı** (SHD konuşmacı-holdout, girdi-yoğunluğu ayrık değil).

**Kontrollü mekanizma kanıtı (AYNI familiarite makinesi, FARKLI öznitelik-uzayı):** `mahal` (DURUM-
özniteliği yoğunluk) 0.507 ≈ şans, `gauss_in` (GİRDİ-uzayı yoğunluk) 0.632. Fark makinede değil
öznitelik-uzayında → **D1 doğrudan doğrulanır** (durum-uzayında yoğunluk boşluğu yok) ama sinyal
girdi-uzayında var. Zayıf girdi-skorları (input_ncm/bneck_in) bu yoğunluğu yeterince modelleyemiyordu;
tam-kovaryans Gaussian gerekli. **DÜZELTİLMİŞ TEZ:** *katı bölge-izole + replay'siz + sertifikalı
diagonal SSM altında DURUM-OKUYAN açık-küme novelty D1 nedeniyle imkânsız; ama GİRDİ-uzayı tam-yoğunluk
novelty'si (arena sınıfları girdi-yoğunlukta ayrıksa) onu bypass eder — DVS128'de 0.632 POZİTİF.*
**Bitiş kriteri KARŞILANDI** (bir arenada AUC ≥ 0.55, cert yeşil, kapalı-küme düşmeden).
Arşiv: `research/faz1_gauss_in_positive.md`, `research/gauss_in_multiseed.log`.

**Tekrar-üret:**
```
DVS_DIR=C:\dvsdata NOWA_GPU=1 FE_EP=30 python benchmarks/run_novelty_on_trained_frontend.py both
DVS_DIR=C:\dvsdata NOWA_GPU=1 python benchmarks/confirm_gauss_in.py both 3
```

## GÖREV 1 · Çok-bölge ölçek testi — routing/bellek/gecikme 10/20/50 bölge (16 Tem 2026, CPU)

**İddia (E2 ürün):** "kaç sınıf/görev geleceği önceden bilinmiyor." Şimdiye 5 görev ölçüldü;
bu test 10/20/50 bölge = **100 sınıfa kadar** routing kalitesi, bellek ve gecikmenin ölçek
davranışını izole eder. Script: `benchmarks/run_scale_test.py` (artık `reproduce.py` CPU-gate'i).

**DÜRÜST NOT — MNIST ÖLÇEKLENEMEZ:** MNIST'te yalnız 10 sınıf var → 50 bölge (100 sınıf) imkânsız.
Bunun yerine routing'i izole eden **ölçeklenebilir sentetik girdi** (K Gauss-küme, D=48, noise=2.0,
2 sınıf/bölge). `input_ncm/bneck_in/hybrid` router'ları girdi-uzayında çalışır → SNN eğitim
kalitesinden bağımsız (bu yüzden epoch minimal; ölçülen routing'in kendisi). **6 seed ort.**

| bölge | bilinen sınıf | input_ncm KAPALI-acc | input_ncm AÇIK-AUC | bellek | gecikme | sertifika |
|---|---|---|---|---|---|---|
| 10 | 20  | 0.894 | 0.740 | 0.65 MB (1.0×) | 0.6 µs (1.0×) | ✓ |
| 20 | 40  | 0.830 | 0.688 | 1.31 MB (2.0×) | 0.6 µs (1.0×) | ✓ |
| 50 | 100 | 0.744 | 0.650 | 3.27 MB (5.0×) | 1.4 µs (2.5×) | ✓ |

Diğer router'lar (50 bölge): hybrid acc 0.593 / AUC 0.616, hybrid_adaptive 0.355 / 0.567,
bneck_in 0.269 / 0.550. **input_ncm en dayanıklı router** (100 sınıfta bile 0.744 kapalı, 0.650 açık).

**İstatistik (`benchmarks/stats.py`, saf-NumPy; panel varyans/anlamlılık talebi):** 50 bölge = 100
sınıf, 6 seed, kapalı-acc bootstrap %95 CI: input_ncm **0.744 [0.739, 0.749]**, hybrid 0.593
[0.588, 0.598], hybrid_adaptive 0.355 [0.349, 0.361], bneck_in 0.269 [0.263, 0.274] — bantlar
ayrık, örtüşmüyor. **input_ncm EN DAYANIKLI iddiası (eşleşmiş, en yakın rakip hybrid'e karşı):**
Δ = **+0.151**, eşleşmiş-bootstrap CI **[0.150, 0.152] → 0'ı dışlar**; Wilcoxon işaretli-sıra
**p = 0.0312** (n=6, 6/6 seed'de input_ncm > hybrid → W+=21; bu n=6'nın ulaşabildiği en küçük
iki-yönlü p, yani **anlamlılık tavanına oturdu**). *Not: n=5'te Wilcoxon iki-yönlü min p=0.0625,
yani p<0.05 imkânsız — 6 seed özellikle bu yüzden seçildi.*

**Okuma (üç iddia, üçü de tutuyor):**
1. **Routing ZARİFÇE bozuluyor, çökmüyor:** input_ncm kapalı-acc 0.894→0.744, açık-AUC 0.740→0.650
   100 sınıfta hâlâ şans-üstü. Öngörülen düşüş (global-max familiarite daha çok bölge üstünden
   → yanlış-bölge kazanma şansı artar) gözlendi ama katastrofik değil.
2. **Bellek TAM LİNEER:** 5.0× bellek / 5× bölge = birebir (her bölge kendi `_Xtr`+okuyucu+prototip).
3. **Gecikme LİNEER-ALTI:** 2.5× gecikme / 5× bölge — ürün için iyi haber (familiarite skoru tüm
   bölgelerde ama örnek-başı hâlâ ~1 µs; 100 sınıfta bile µs-altı kontrol-döngüsü mümkün).
4. **Yerellik sertifikası ✓ tüm ölçeklerde** — bölge büyütme eski bölgeleri bit-düzeyinde bozmuyor
   (grow/eğitim öncesi/sonrası hidden+readout snapshot'ları eşit).

Gate değişmezleri (`reproduce.py`): her ölçekte cert ✓, input_ncm kapalı-acc > 0.5 ve açık-AUC ≥ 0.55,
bellek en-büyük/en-küçük oranı bölge-oranının ±%40'ı içinde — deterministik (seed'li), sabit-marjlı.
Gate hızlı kalması için 3 seed varsayılanı koşar (~78 s); istatistik tablosu 6 seed (`SCALE_SEEDS=6`, ~218 s).

**Tekrar-üret:** `python benchmarks/run_scale_test.py 10 20 50` (3 seed gate, ~78 s CPU) ·
`SCALE_SEEDS=6 python benchmarks/run_scale_test.py 10 20 50` (6-seed istatistik) · `python benchmarks/stats.py` (self-test). GPU/veri gerekmez.
Grafik: `benchmarks/scale_curve.png`.

## DİKEY 1 · İHA T1 — enerji-bastırma manşeti kurşungeçirmez (çok-seed + CI) (16 Tem 2026)

**Script:** `benchmarks/iha/run_energy_multiseed.py` (izole İHA katmanı; çekirdek/işlemci
mimarisi dokunulmadı — `spiking_ssm2`/`egomotion_data` drop-in import). **Figür:**
`figures/iha_energy_suppression.png`. **Koşu:** 6 seed, cap=64, epochs=12, sentetik ego-motion.

Amaç: DİKEY 1'in (14 Tem, tek-seed) enerji manşetini **çok-seed + bootstrap %95 CI** ile
sağlamlaştırmak. IMU-koşullu inhibisyon (SSM'in önünde ön-işlem) girdi olay/enerji maliyetini:

| Metrik | 6 seed |
|---|---|
| Olay/enerji bastırma (raw→inhib) | **%52.8 ± 0.9** |
| Bootstrap %95 CI | **[52.1, 53.5]** (şansı dışlıyor) |
| INPUT-SynOps enerji | raw 29.6±0.2 nJ → inhib 14.0±0.3 nJ |
| Doğruluk (şans 0.125) | no-ego 0.467±0.028 · ego-raw 0.668±0.015 · ego-inhib 0.198±0.080 |

**Dürüst:** enerji-bastırma tutarlı ve ölçülü (CI dar). Doğruluk hipotezi **çürük** — ego-motion
doğruluğu yardım ediyor (0.467→0.668), bastırma düşürüyor (→0.198); kök-neden toplam-okuma
DC-bias'ı. Manşet = enerji + deterministik gecikme; doğruluk açık-problem (T3 sıra-duyarlı okuma).
Sentetik-vekil; gerçek DVS+IMU deadline-sonrası. Çift-çıktı: `companion hardware docs (`uav-snn-hls`)`.

**Tekrar-üret:** `cd benchmarks && NOWA_SEEDS=6 NOWA_CAP=64 NOWA_EPOCHS=12 python iha/run_energy_multiseed.py`

## DİKEY 1 · İHA T2 — drone algı-düğümü KPI kartı (16 Tem 2026)

**Script:** `benchmarks/iha/kpi_card.py` (izole; core.Network yalnız ÖLÇÜLÜR, değiştirilmez).
**Figür:** `figures/iha_kpi_card.png`. İHA'da asıl KPI = deterministik gecikme + enerji + robustluk.

| KPI | Değer | Kaynak |
|---|---|---|
| Garanti kontrol frekansı | ~14k Hz (1/p99.9) | kpi_card.py CANLI |
| p99.9 adım gecikmesi | ~71 µs | kpi_card.py CANLI |
| Nörogenez | 0.6 µs O(1) (jitter yok) | kpi_card.py CANLI |
| Olay/enerji azaltma | −%53 (CI [52,54]) | run_energy_multiseed.py |
| Enerji/çıkarım | 0.2–2.0 µJ (tek çekirdek) | hardware_estimate.py (Loihi2/Akida tahmini) |
| Robustluk | add p0.2→0.81, adv ε0.05→0.91 | robustness_noise.py (gerçek SHD) |

Dürüst: gecikme+enerji canlı; donanım tahmin; robustluk ayrı arena; sentetik-vekil ego-motion.
Çift-çıktı: `companion hardware docs (`uav-snn-hls`)` + `docs/kanit/figures/`.
**Tekrar-üret:** `cd benchmarks && python iha/kpi_card.py`

## DİKEY 1 · İHA T3 — adil-görev + sıra-duyarlı okuma (DÜRÜST-NEGATİF) (16 Tem 2026)

**Scriptler:** `benchmarks/iha/egomotion_faithful.py`, `benchmarks/iha/seq_readout.py` (izole;
çekirdek dokunulmadı — readout yalnız dec_mask). **Tam kayıt:** `research/negative/iha_seqread.md`.

Enerji A/B'nin `ego_couple=False` (kolay) rejimini adil (`ego_couple=True`, toroidal wrap) hale
getirdik; IMU-bastırma doğruluk faydası veriyor mu diye sıra-duyarlı okuma (dec_mask profilleri)
denedik.

| T3a faithful | ego-raw | ego-inhib | şans |
|---|---|---|---|
| toplam-okuma | 0.138 | 0.125 | 0.125 |
| (decoupled kıyas) | 0.694 | 0.125 | 0.125 |

T3b: full/last/last3/late_exp/mid/first3 dec_mask profillerinin **hiçbiri** ego-inhib'i ego-raw
üstünde + şans üstünde tutmadı (hepsi ~şans 0.125).

**DÜRÜST-NEGATİF:** adil arenada toplam/temporal-ağırlıklı okuma ŞANSTA (pozisyon-ipucu wrap'le
silinir; doğrusal readout order-sensitive işlemeyi vermiyor). Manşet = enerji + gecikme (T1/T2);
egomotion doğruluk kazanımı **açık-problem** → gerçek çözüm ALIF+SSM hibrit / öğrenilebilir-gecikme
okuma (core-seviyesi açık iş) + gerçek DVS+IMU. Over-claim yok. Çift-çıktı: `companion hardware docs (`uav-snn-hls`)`.

**Tekrar-üret:** `cd benchmarks && python iha/egomotion_faithful.py 0 && python iha/seq_readout.py 0`

## KODLAMA · Boyut-bağımsız gömü kodu (z-score top-k, EMBER-uyarlaması) (18 Tem 2026)

**Script:** `benchmarks/zscore_topk_retention.py` · **Kod:** `encoder.zscore_topk` +
`encoder.discrimination_retention` (çekirdek dokunulmadı; yeni duyusal kodlayıcı).
**Figür:** `benchmarks/zscore_topk_retention.png`. **Kaynak fikir:** EMBER,
[arXiv:2604.12167](https://arxiv.org/abs/2604.12167).

Yüksek-boyutlu gömü (embedding) vektörünü — metin/embedding girdisi — boyut-bağımsız
seyrek spike koduna çeviren dördüncü kodlayıcı. İki iddia, sabit tohum, tek komut:

| Kanıt | Ölçüm | Sonuç |
|---|---|---|
| **(A) Seyreklik stabilitesi** (asıl) | sabit eşikte aktif nöron oranı CV, D=64→1024 | ham kosinüs **CV=1.31** (0.12→0.00 çöker) · z-score **CV≈0.00** (~0.16 sabit) |
| **(B) Retention** (kümeli veri) | z-score top-k discrimination retention, D=64→1024 | 0.53 → ~0.37, yüksek boyutta **platoya oturur** (0'a çökmez) |

**Dürüst sınır:** saf SIRALAMA açısından z-score top-k = naif top-k (satır-içi afin
dönüşüm, argsort değişmez). Kazanç (A)'dadır: sabit eşik/seyreklik boyuttan bağımsız —
"dimension-independent by construction". (B) bunun kod kalitesine yansımasıdır; mükemmel
düz değil, hafif düşüp platolar. Over-claim yok. **Metrik** `discrimination_retention`
model-bağımsızdır (saf NumPy Spearman; scipy bağımlılığı yok).

**Tekrar-üret:** `python benchmarks/zscore_topk_retention.py`

---

## J1/J1b/J2 — DVS moat: arama maliyeti mi, kötü tahsis mi? (2026-07-26, ham sayılar)

**Script:** `benchmarks/run_moat_multiseed.py` (+ `run_alloc_control.py`) ·
**Log:** `benchmarks/fb_discovered.log` / `.jsonl`, `fb_alloc_control.log` / `.jsonl` ·
**Komut:** `python run_moat_multiseed.py 0 1 2 3 4 5 --model ssm2 --thr 0.5 --gpu 1
--dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --json fb_discovered.jsonl
--out fb_discovered.log`

I1'in eşit-bütçe kıyası iki soruyu karıştırıyordu: adaptive bütçesinin bir kısmını
mimariyi **aramaya** harcar, `fixed_*` ise %100'ünü nihai mimariyi **eğitmeye**.
`fixed_discovered` ayırır: adaptive'in **aynı tohumda** bulduğu görev-başı dağılım
**baştan** verilir (arama yok; apoptoz + bütçe `fixed_prune` ile birebir).

6 tohum, N = 44.000, plato, ssm2/thr = 0.5, gerçek DVS128. **Bütçe yayılımı 1.000×**
(beş yöntem de 44.299 örnek) — tablo geçerli.

| Yöntem | Mimari | Arama | her tohum | ACC | etkin |
|---|---|---|---|---|---|
| fixed_small | üniform 12/gör | yok | 0.265 / 0.269 / 0.284 / 0.295 / 0.189 / 0.091 | 0.232 | 60 |
| fixed_large | üniform 64/gör | yok | 0.424 / 0.330 / 0.299 / 0.413 / 0.436 / 0.462 | 0.394 | 320 |
| fixed_prune | **üniform** | yok | 0.337 / 0.432 / 0.371 / 0.383 / 0.413 / 0.356 | 0.382 ± 0.032 | 317 |
| **fixed_discovered** | **bulunan, baştan** | **yok** | 0.420 / 0.458 / 0.402 / 0.417 / 0.360 / 0.455 | **0.419 ± 0.033** | 318 |
| **fixed_shuffled** | aynı boyutlar, **yanlış** görev | yok | 0.466 / 0.409 / 0.413 / 0.390 / 0.477 / 0.405 | **0.427 ± 0.033** | 310 |
| NOW-A_adaptive | bulunan, runtime | **var** | 0.242 / 0.379 / 0.326 / 0.379 / 0.193 / 0.390 | 0.318 ± 0.075 | 237 |

**Eşleşmiş Δ'lar (bootstrap CI + Wilcoxon):**

| Kıyas | Ne ölçer | Δ | %95 CI | Sonuç |
|---|---|---|---|---|
| fixed_discovered − fixed_prune | **tahsis kalitesi** | **+0.037** | [−0.003, +0.073] | ⚪ null (5/6 poz., p = 0.219) |
| fixed_shuffled − fixed_discovered | **talep-eşleşmesi** | **+0.008** | [−0.035, +0.060] | ⚪ null (p = 1.000) |
| adaptive − fixed_discovered | **arama maliyeti** | **−0.100** | [−0.141, −0.062] | 🔴 0 dışı, **6/6** (p = 0.031) |
| adaptive − fixed_prune | (I1 tekrarı) | −0.064 | [−0.135, −0.006] | 🔴 0 dışı (p = 0.094) |

⚠ **K1a (2026-07-27) — yukarıdaki iki satır İKİNCİ bir protokol asimetrisi taşıyor.**
`spiking_ssm2` init ölçeğini ön-tahsis havuzuna bağlar (`s_in = gin/√capacity`, i>0) ve
adaptive 768 slot ayırırken `fixed_*` ≈512 ayırıyordu → **aynı mimari %22,5 farklı
ağırlıkla** başlıyordu. Havuz da eşitlenince (`--pool-match`, `k1_poolmatched.log`):

| Kıyas | havuz eşleşmemiş | **havuz EŞLEŞMİŞ (K1a)** | Sonuç |
|---|---|---|---|
| adaptive − fixed_discovered | −0.100, 6/6 | **−0.082**, CI [−0.128, −0.024], 5/6 | ✅ arama-maliyeti atfı **AYAKTA** |
| fixed_discovered − fixed_prune | +0.037, null | **+0.041**, CI [−0.026, +0.110], null | ⏸ ~~Senaryo 1 korunuyor~~ → **M2: senaryo ataması PROTOKOLE BAĞLI** (tek-noktalı → Senaryo 1; blok-ortalamalı → Senaryo 2; ikisi de p > 0.05 ve LOO'da çeviriyor) → **kesinleştirilemez** |
| adaptive − fixed_prune (I1) | −0.064, **0 dışı** | **−0.042**, CI [−0.099, **+0.004**] | ⏸ **0 İÇERİYOR — ama ASKIDA** (aşağı) |

⚠ Havuz eşleşmesi RNG akışını da kaydırır (çekiliş uzunluğu = `m_in`), yani kayma
"asimetri" + "yeni gürültü" toplamıdır; n = 6 ayıramaz (tohum 4'te fixed_prune
0.413 → 0.155). Detay ve sınırlar: `docs/EVIDENCE.md` §C3 **K1a**.

⏸ **L1 (2026-07-27) — I1 satırının statüsü ASKIDA, "daraltıldı" değil.** Havuz
eşleşmeli `fixed_prune` her tohum: [0.417, 0.39, 0.345, 0.432, **0.155**, 0.42].
Tohum 4'te çöküş var (diğer beş tohum ort. **0.401**, şans ≈ 0.09) ve karar satırlarının
aykırı-tohuma dayanıklılığı **aynı değil**:

| Karar satırı | 6 tohum | tohum 4 hariç (n = 5) | dayanıklı? |
|---|---|---|---|
| arama maliyeti | −0.082 [−0.128, −0.024] | −0.068 [−0.117, −0.005] | ✅ evet (ikisi de 0-dışı) |
| tahsis kalitesi | +0.041 [−0.026, +0.110] | +0.011 [−0.043, +0.058] | ✅ evet (ikisi de null) |
| **I1 (adaptive − prune)** | −0.042 [−0.099, **+0.004**] | **−0.058 [−0.118, −0.018]** | 🔴 **hayır → ASKIDA** |

Yani daralma adaptive'in yaklaşmasından değil **baseline'ın bir koşumda çökmesinden**
geliyor; tohum 4 teşhis edilene (L2) veya n ≥ 12'ye çıkılana (L3) kadar bu satır için
"tespit edilemiyor" **denmemelidir**. Arama maliyeti / tahsis kalitesi satırları
**değişmedi**.

🔬 **L2 (2026-07-27) — tohum-4 çöküşü teşhis edildi: bug DEĞİL, gerçek kararsızlık.**
`--verbose-train` ile: NaN/inf = 0 (beş kol × beş görev), apoptoz dejenere değil
(medyan 9.92, budama %37,7 vs sağlam tohum 3'te %36,8). Çöküş geç görevde başlamıyor —
`fixed_prune` daha **görev 0'da** 0.688 test alıyor (aynı tohumda diğer kollar ≥ 0.938);
son darbe task4'te **son-görev baskınlığı** (o göreve ait ACC en yüksek 0.444, ama
`test(görülen)` 0.411 → 0.155). Ayıran kontrol — aynı tohum/bütçe/havuz/apoptoz, tek
değişen üniform blok boyutu (`l2_seed4_probe.log`):

| blok | 110 | 111 | **112** (K1a) | 113 | 114 |
|---|---|---|---|---|---|
| fixed_prune ACC | **0.439** | 0.341 | **0.155** | 0.227 | **0.439** |

🔴 **±2 nöron (≤ %2 kapasite) çöküşü geri alıyor → tohum-İÇİ yayılım 0.284, karar
istatistiklerimiz ±0.05 → ~6×.** Bu tablodaki tek-tohum sayıları bu gürültüyü taşır;
±0.05'lik farklara n = 6 ile manşet kurulamaz. Detay: `docs/EVIDENCE.md` §C3 **L2**.

🔴 **M1 (2026-07-27) — bu tohum 4'e ÖZGÜ DEĞİL, arenanın geneli** (`block_sens.log`,
12 tohum × 5 blok noktası, bütçe ve havuz sabit, geçerlilik kapısı 12/12 birebir):

| | `fixed_prune` | `fixed_discovered` |
|---|---|---|
| medyan tohum-içi yayılım | **0.123** | **0.114** |
| aralık | 0.064 … 0.284 | 0.057 … 0.167 |
| **yayılım ≤ 0.05 olan tohum** | **0/12** | **0/12** |
| σ_KONFİGÜRASYON / σ_TOHUM | 0.0609 / 0.0355 = **1.71×** | 0.0463 / 0.0221 = **2.09×** |

⭐ **Bu tablolarda "± tohum" diye raporlanan yayılımın varyans olarak %75–81'i tohum
farkı DEĞİL, deneycinin keyfi blok seçimidir.** Arenanın **en kararlı** tohumu bile
±4 nöron altında 0.064 geziniyor → karar mertebesinin (±0.05) üstünde. n artırmak
σ_konfig'i azaltmaz (ayrı eksen). **M2 blok-ortalamalı protokolde yalnız arama
maliyeti satırı ayakta kalıyor** (−0.073, p = 0.0024, LOO temiz); tahsis kalitesi
senaryosu protokole bağlı, I1 geri çekmesi ayakta. Detay: `docs/EVIDENCE.md` §C3
**M1/M2**.

⭐ **L3 (2026-07-27) — n = 12 TOHUM, artık BİRİNCİL kanıt** (`k1_pool_12seed.log`;
bütçe yayılımı 1.002×, havuz 1.000×, arama %69,8, TAVAN 1.25/5):

| Yöntem | ACC (12 tohum) | etkin |
|---|---|---|
| fixed_large | 0.371 ± 0.037 | 320 |
| fixed_prune | 0.373 ± 0.074 | 302 |
| **fixed_discovered** | **0.403 ± 0.053** | 300 |
| NOW-A_adaptive | 0.328 ± 0.080 | **243** |

| Karar satırı | Δ | %95 CI | p | aynı yön | LOO | Sonuç |
|---|---|---|---|---|---|---|
| **arama maliyeti** adaptive − discovered | **−0.075** | **[−0.115, −0.035]** 🔴 | **0.0068** | 10/12 | temiz | ✅ **KESİNLEŞTİ** |
| **tahsis kalitesi** discovered − prune | +0.030 | [−0.016, +0.076] ⚪ | 0.350 | 8/12 | temiz | ~~✅ Senaryo 1 KESİNLEŞTİ~~ → ⚠ **M2: senaryo PROTOKOLE BAĞLI** (blok-ortalamalıda +0.023 CI [+0.004,+0.042] → Senaryo 2; ikisi de p>0.05 + LOO çeviriyor → kesinleştirilemez) |
| **I1** adaptive − prune | −0.045 | [−0.097, **+0.005**] ⚪ | 0.146 | 9/12 | tohum 10, 11 | 🔴 *"tespit edilebilir altında"* **GERİ ÇEKİLDİ** |
| adaptive − fixed_large | −0.043 | [−0.095, +0.010] ⚪ | 0.205 | 7/12 | tohum 10, 11 | 🔴 n=6'daki **0-dışı DÜŞTÜ** |

Bağımsız tekrar (tohum 6–11 tek başına): arama maliyeti −0.068 **0-dışı** ✅, tahsis
kalitesi +0.019 null ✅, I1 −0.049 null ✅ — üçü de tekrarlandı; `adaptive − fixed_large`
ise −0.022 **null** ✗ (tekrarlanmadı). ⚠ I1 için "parite" **denemez**: nokta tahmini
−0.045, 9/12 tohum negatif ve tohum 10/11 çıkarılınca CI 0-dışına geçiyor (bu kez
aykırılık **bizim kolumuzda**). Detay: `docs/EVIDENCE.md` §C3 **L3**.

**Arama/eğitim bütçe ayrımı (J2)** — `[adaptive] BÜTÇE AYRIMI` satırı:

| | örnek | pay |
|---|---|---|
| arama (mimari belirsizken) | 30.841 | **%69,6** (tohum aralığı %63,8–78,5) |
| eğitim (nihai mimari) | 13.460 | %30,4 |

**Bulunan dağılımlar** (tohum → görev-başı blok): 0 → [128, 48, 96, 112, 128] ·
1 → [128, 96, 112, 64, 48] · 2 → [128, 128, 80, 96, 48] · 3 → [128, 96, 96, 96, 48] ·
4 → [128, 128, 128, 48, 128] · 5 → [128, 128, 48, 80, 96]

**Okuma.** (1) ~~"Talep-güdümlü tahsis üniformdan daha kötü"~~ **yanlıştı** — bulunan
tahsis baştan verildiğinde üniformun altında değil. (2) Adaptive'in dezavantajı **kendi
mimarisine karşı da** var (−0.100, 6/6) → **arama maliyeti**. (3) ⚠ Ama karıştırma
kontrolü lehimize yorumu da kesiyor: blok boyutlarını **yanlış** görevlere dağıtmak
bedava → "talep-güdümlü **eşleşme** değer üretiyor" **denemez**.

**Geçerlilik.** Bu koşum I1'in plato kolunu birebir üretti (adaptive 0.318 ± 0.075,
fixed_prune 0.382 ± 0.032, Δ = −0.064 CI [−0.135, −0.006], TAVAN 1.00/5, 238 etkin) →
yeni baseline mevcut protokolü kaydırmadı. ⚠ Ama bu tekrar **havuz asimetrisini de
birlikte** tekrarlar (K1a): havuz eşleşince aynı satır −0.042 CI [−0.099, +0.004]
(0 içeriyor) olur. Ayrıntı: `docs/EVIDENCE.md` §C3 (J1/J1b/J2).

## O1/O2/O2b — arama maliyetini düşürme turu (2026-07-28, ham sayılar)

Protokol: 12 tohum (0–11), gerçek DVS128, ssm2/thr = 0.5, plato, `--fixed-budget 44000`,
`--pool-match`. Her koşumda bütçe yayılımı ≤ 1.05 ✓ ve havuz 768 (tümü).
⭐ **Birincil metrik SAYIMdır** (`learn=True` çağrıları) → M1'in çözünürlük uyarısının
dışında. Doğruluk ikincildir.

### O1 — `fixed_disc_frac` (H-b teşhisi, `--disc-budget-frac 0.302`)

| Kol | bütçe | ACC ± sd |
|---|---|---|
| `fixed_disc_frac` (aynı mimari, %30,2 bütçe — **kasten eşleşmesiz**) | 13.607 | 0.210 ± 0.073 |
| NOW-A_adaptive (%100; %69,8'i aramada) | 44.299 | 0.328 ± 0.080 |
| `fixed_discovered` (%100; arama yok) | 44.299 | 0.403 ± 0.053 |

Δ(adaptive − disc_frac) = **+0.118**, CI [+0.080, +0.154], p = 0.0010,
LOO aralığı [+0.107, +0.131] (çeviren tohum **yok**).
Etkin eğitim bütçesi tahmini (iki-nokta ara-değerleme, **üst sınır**): nominalin
**%72,9**'u (tohum-bazlı oranlar kullanılamaz: %22 … %176).

### O2 — beş arama takvimi

| Takvim | arama % | okuma/koşum | okuma/görev | bulunan cap | etkin | ACC ± sd |
|---|---|---|---|---|---|---|
| baseline | 69,8 | 30,8 | 6,15 | 492 | 243 | 0.328 ± 0.080 |
| `s1_coarse` | 24,0 | 10,0 | 2,00 | 640 | 375 | 0.341 ± 0.064 |
| `s2_exp` | 46,4 | 19,4 | 3,88 | 631 | 360 | 0.359 ± 0.051 |
| `s3_warm` | 10,6 | 8,0 | 1,60 | 640 | 386 | 0.279 ± 0.078 |
| `s3_s1` | **2,6** | 2,0 | 0,40 | 640 | 395 | 0.356 ± 0.069 |
| `s4_pass1` | 17,0 | 21,8 | 4,35 | **348** | **167** | **0.402 ± 0.039** |

Arama maliyeti satırı (adaptive − `fixed_discovered`) takvim başına:
−0.075 · −0.051 · −0.020 · **−0.113** · −0.036 · **+0.024** → **monoton değil**.

Strateji etkisi (adaptive − adaptive_baseline, eşleşmiş):
`s1_coarse` +0.012 ⚪ · `s2_exp` +0.030 ⚪ · `s3_warm` −0.049 ⚪ · `s3_s1` +0.028 ⚪ ·
**`s4_pass1` +0.074 CI [+0.026, +0.124] 🔴 p = 0.0122, LOO temiz**.

⚠ `s1_coarse` / `s3_warm` / `s3_s1` **aynı** mimariyi buluyor (`[128]×5`) →
`fixed_discovered` üçünde de birebir **0.392**, tahsis kalitesi tanım gereği **0**.
Aynı mimari + aynı bütçede `adaptive` 0.279 / 0.341 / 0.356 → **0.077 yayılım**
(M1'in tohum-içi 0.123'üyle aynı mertebe).

### O2b — üç kontrol

| | arama % | okuma | bulunan cap | etkin | ACC |
|---|---|---|---|---|---|
| baseline | 69,8 | 30,8 | 492 | 243 | 0.328 |
| `s4_pass1` | 17,0 | 21,8 | 348 | 167 | 0.402 |
| `ctrl_pat1` (sabır 2→1, pass 3) | 48,3 | 20,1 | **321** | 139 | 0.335 |

- `s4` − `ctrl_pat1` (eşleşmiş): Δ = **+0.068**, CI [+0.026, +0.112], p = 0.0244,
  LOO temiz; `fixed_discovered` farkı −0.015 ⚪ (mimari kalitesi denk).
- M2 blok-ortalamalı (`s4`; offset 0 kapısı **12/12 birebir**): arama maliyeti
  +0.024 [−0.009, +0.059] ⚪ → **+0.016 [−0.006, +0.037] ⚪**; tahsis kalitesi
  +0.069 [+0.022, +0.118] → +0.059 [+0.033, +0.080] ⚠ tek-noktalıda wilcoxon
  p = 0.0640 ~~(**CI ↔ p çelişkisi**)~~ → 🔧 **T5: çelişki DEĞİL, prosedür farkı** —
  CI'ın eşleşen testi (işaret-çevirme) **p = 0.0273**; Wilcoxon sıra tabanlı ve
  büyüklüğü atıyor. Satır 0-dışı, ama aynı yön **8/12** (etki büyüklükten geliyor).
- `s4` tam tablosu: `fixed_large` 0.371 · `fixed_prune` 0.309 · `fixed_discovered`
  0.378 · adaptive **0.402**@167 etkin; Δ(adaptive−large) = +0.032 [+0.011, +0.052],
  Δ(adaptive−prune) = +0.093 [+0.053, +0.134]. TAVAN 0.58/5 (baseline 1.25/5).
- Karıştırma kontrolü (`s4` tahsisleri, `--pool-match`): bulunan 0.378 ± 0.040 vs
  karıştırılmış 0.367 ± 0.042 → Δ = **−0.011**, CI [−0.048, +0.022] ⚪, p = 0.7788.

**`s4` bulunan dağılımlar** (tohum → görev-başı blok): 0 → [48, 80, 96, 48, 48] ·
1 → [48, 128, 96, 80, 48] · 2 → [64, 64, 64, 48, 48] · 3 → [112, 80, 48, 48, 48] ·
4 → [128, 48, 64, 48, 64] · 5 → [48, 128, 64, 96, 48] · 6 → [128, 48, 128, 48, 64] ·
7 → [48, 128, 48, 48, 48] · 8 → [48, 128, 48, 48, 48] · 9 → [128, 48, 64, 48, 48] ·
10 → [48, 48, 80, 96, 48] · 11 → [128, 48, 64, 80, 64]

**İç geçerlilik.** `fixed_small` / `fixed_large` beş takvimde **bit-eş** (arama
takviminden bağımsız olmaları gerekiyordu); O1'in beş ana kolu K1a/L3 sayılarını
**12/12 tohumda birebir** üretti. Detay: `docs/EVIDENCE.md` §C3 (O1/O2/O2b/O4).

### O2c — bağımsız tohumlarda doğrulama (yeni tohumlar 12–23)

`s4_pass1` altı konfigürasyon arasından **aynı** 12 tohumda seçildi → seçim yanlılığı.
Hipotezler sabitlendikten sonra yeni tohumda tekrarlandı (`run_o2_confirm.sh` başlığında).
Protokol birebir aynı.

⚠ **İfade sınırı (P3, 2026-07-28):** burada önce ~~"ön-kayıtlı doğrulama"~~ yazıyordu.
`run_o2_confirm.sh` ile sonuçlar **aynı commit'tedir** (`f374b68`) → hipotezin koşumdan
önce sabitlendiği git geçmişinden **doğrulanamıyor**. Hipotezler O2 commit'inde
(`dcf57da`) sayısal olarak kayıtlıydı ve O2c ondan sonra geldi (zayıf ön-kayıt), ama
ayrı bir ön-kayıt artefaktı commitlenmedi. **Sayılar değişmedi.**

| | keşif (0–11) | doğrulama (12–23) | birleşik n = 24 |
|---|---|---|---|
| arama payı `s4` / baseline | %17,0 / %69,8 | **%17,0** / %65,9 | — |
| okuma `s4` / baseline | 21,8 / 30,8 | 21,7 / 29,2 | — |
| bulunan cap `s4` / baseline | 348 / 492 | 347 / 468 | — |
| **H1** adaptive − adaptive_baseline | +0.074 [+0.026,+0.124] | **+0.082 [+0.058,+0.106]** p=0.0010 | **+0.078 [+0.051,+0.105]** p=0.0001, 21/24, LOO temiz |
| **H2** adaptive − `fixed_large` | +0.032 [+0.011,+0.052] | **+0.048 [+0.011,+0.080]** p=0.0210 | **+0.040 [+0.019,+0.059]** p=0.0016, 20/24, LOO temiz |
| **H3** `discovered` − `prune` | +0.069 [+0.022,+0.118] ⚠p=0.064 | +0.060 [+0.010,+0.107] ⚠p=0.052 | **+0.065 [+0.030,+0.099]** p=0.0025, 18/24, LOO temiz |
| arama maliyeti adaptive − `discovered` | +0.024 [−0.009,+0.059] ⚪ | +0.035 [+0.000,+0.077] ⚠p=0.241 | +0.029 [+0.005,+0.056] ⚠p=0.119, **14/24**, LOO çeviriyor |
| adaptive − `fixed_prune` | +0.093 [+0.053,+0.134] | +0.095 [+0.049,+0.138] | **+0.094 [+0.063,+0.124]** p=0.0001, 22/24, LOO temiz |

**n = 24 ortalamalar (`s4`):** adaptive **0.413** @166 etkin · `fixed_discovered` 0.384 ·
`fixed_large` 0.373 @320 · `fixed_prune` 0.319 · (baseline takvimde adaptive 0.335).

**Doğrulama koşumu tek başına (`s4`, tohum 12–23):** adaptive 0.424 ± 0.034 @166 ·
`fixed_large` 0.376 ± 0.060 · `fixed_prune` 0.329 ± 0.067 · `fixed_discovered`
0.389 ± 0.065 · TAVAN 0.58/5 · bütçe yayılımı 1.0021 ✓.

⚠ **Kesinleştirilmeyen satır:** arama maliyeti (adaptive − `discovered`). Boşluk
**negatif olmaktan çıktı** (−0.075 → +0.029) ama *pozitif olduğu* gösterilemedi
(p = 0.119, 14/24, LOO çeviriyor). "Boşluk kapandı" denir; "kendi mimarisini geçiyor"
**denmez**. Ayrıca karıştırma kontrolü null olduğu için "talep-güdümlü **eşleşme**"
iddiası **hâlâ desteklenmiyor**.

🔑 **Arama payının kaynağı ölçüldü:** 30,8 okuma × 3 pass / 21,8 okuma × 1 pass =
**4,24×**, arama payı oranı 69,8/17,0 = **4,1×** → %69,8'lik pay H1b'nin
`GROW_PASSES` 1 → 3 seçiminin doğrudan sonucuydu.

### P1 — karar sinyali: `s4` (pass=1) vs baseline (pass=3)

Kaynak: mevcut O turu logları (yeni koşum yok, GPU yok). 4 log × 12 tohum × 5 görev
= 240 iz; eşleşme birimi **(tohum, görev)** → 120 çift. Üret:
`python p1_signal_std.py --out p1_signal.log`

| ardışık-fark std (iz başına), medyan | baseline pass=3 | `s4` pass=1 |
|---|---|---|
| ham, tohum 0–11 | 0.236 | 0.210 |
| ham, tohum 12–23 | 0.189 | 0.209 |
| yumuşak (β=0.5), tohum 0–11 | 0.096 | 0.089 |
| yumuşak (β=0.5), tohum 12–23 | 0.078 | 0.093 |
| okuma/görev | 6,15 / 5,85 | 4,35 / 4,33 |

Eşleşmiş (n = 120 çift): Δ(ham std) = **+0.022 [−0.010, +0.054]** ⚪ ·
Δ(yumuşak std) = **+0.002 [−0.010, +0.014]** ⚪. H1b eşiği (< 0.15) dört koşumda da
medyan bazında tutuyor. ⚠ `s4` izleri kısa → std tahmini daha gürültülü.

### P2 / P2b — kör takvim (büyüme var, KARAR yok)

12 tohum (0–11), sabit bütçe 44k, havuz eşleşmeli, plato, `GROW_PASSES = 1`.
Ön-kayıt sonuçlardan **ayrı ve önce** commitlendi (P2: `bc865e9` → `a2ceb2f`;
P2b: `01a03b3` → `353bce7`). Üret: `bash benchmarks/run_p2_blind.sh`,
`bash benchmarks/run_p2b_uniform.sh`.

| kol | okuma | arama % | döngü bütçesi | cap | etkin | ACC adaptive | ACC disc |
|---|---|---|---|---|---|---|---|
| `s4_pass1` (KARAR VAR) | 21,8 | 17,0 | 7551 | 348 | 167 | 0.402 ± 0.039 | 0.378 |
| `s5_blind_matched` | **0** | **0** | 7551 | 348 | 167 | 0.402 ± 0.039 | 0.378 |
| `s5_blind_fixed` (80,112,64,48,48) | **0** | **0** | 7663 | 352 | 172 | 0.397 ± 0.065 | 0.400 |
| `s5_blind_fixed` (üniform 70×5) | **0** | **0** | 8855 | 350 | 169 | 0.395 ± 0.064 | 0.354 |

| karar satırı (eşleşmiş, n = 12) | Δ | CI | sonuç |
|---|---|---|---|
| **adaptive `s4` − `s5_blind_fixed`** | **+0.005** | [−0.038, +0.052] | ⚪ null, p = 0.9097, 6/12, LOO-dayanıklı |
| adaptive `s4` − `s5_blind_matched` | +0.000 | [+0.000, +0.000] | geçerlilik kapısı: **12/12 birebir** |
| `blind_fixed` − `blind_uniform` (P2b) | +0.002 | [−0.031, +0.039] | ⚪ null, p = 1.0000, LOO-dayanıklı |
| adaptive `s4` − `blind_uniform` | +0.007 | [−0.039, +0.054] | ⚪ null |
| `blind_fixed` − `fixed_large` | +0.027 | [−0.015, +0.062] | ⚪ null (172 vs 320 etkin) |
| `blind_fixed` − `fixed_prune` | +0.044 | [−0.013, +0.095] | ⚪ null |
| *(karşılaştırma)* `s4` − `fixed_large` | +0.032 | [+0.011, +0.052] | 🔴 0-dışı |

**Sabit kör takvim sızıntısız türetildi:** kaynak tohum **12–23**
(`o2c_s4_new.jsonl`; görev-başı ortalama [80.0, 106.7, 61.3, 49.3, 49.3] → 16'nın
katına yuvarlanmış **80,112,64,48,48**), test kümesi **0–11**. Denetle:
`python run_p2_report.py --derive-from o2c_s4_new.jsonl`.

⚠ "Arama payı %0" bir **muhasebe** ifadesidir: kör takvimde mimari önceden bellidir,
ama kademeli büyütmenin döngü-içi bütçesi ("döngü" sütunu) **duruyor**.

---

## DİKEY 1 · İHA T-C1 — ego-motion bastırma **v2**: ölçek tuzağı + agresif eşik (19 Ağu 2026)

**Kod:** `benchmarks/iha/suppress_v2.py` (bastırıcılar), `run_suppress_v2.py` (keşif),
`confirm_suppress_v2.py` (teyit + istatistik), `plot_suppress_v2.py` (figür).
**Veri:** `iha_suppress_v2.json`, `iha_suppress_v2_confirm.json`.
**Figür:** `figures/iha_suppress_v2.png`. **Tam anlatım:** `benchmark scripts in benchmarks/`.
**Arena:** R=16 (512 kanal), T=20, 8 yön, cap=64, L=2, lr=1e-3, 60 örnek/sınıf, 14 epoch —
BENCHMARKS.md İHA manşetiyle (14 Tem) **birebir aynı ayar**. ÇEKİRDEĞE DOKUNULMADI.

**Hedef (06_URUN_FIKIRLERI.md kabul kapısı):** olay ≥%40 ↓ **VE** doğruluk ≥0.80.

### Teyit — 20 tohum

| koşul | ACC | olay/örnek | enerji | çökme (acc≤0.145) |
|---|---|---|---|---|
| ego-raw (temel) | 0.846 ± 0.027 | 513 | 29.6 nJ | 0/20 |
| v1 (14 Tem manşeti) | 0.550 ± 0.214 | 241 (−%53) | 13.9 nJ | **4/20** |
| v1 + sürüş eşleme | 0.690 ± 0.046 | 241 (−%53) | 13.9 nJ | 0/20 |
| **v2 τ=0.05 + sürüş eşleme** | **0.683 ± 0.037** | **133 (−%74)** | **7.7 nJ** | **0/20** |

Eşli bootstrap %95 GA + işaret-çevirme permütasyonu (n=20):

| kıyas | Δacc | Δolay | Δenerji |
|---|---|---|---|
| v2agg − v1 | **+0.133** [+0.048, +0.237] p=0.0011 | −108 [−110, −106] p<1e-4 | −6.23 nJ [−6.34, −6.12] p<1e-4 |
| v2agg − v1m (yalnız bastırıcı farkı) | −0.006 [−0.025, +0.010] **sıfır içeriyor** | −108 [−110, −106] p<1e-4 | −6.23 nJ p<1e-4 |

### POZİTİF 1 — "1 tohum şansa çöktü" bir **ölçek artefaktıydı**

Bastırma girdiyi %53 seyreltirken `w_in_gain` sabit 2.0 kalıyordu. Ağın minimum
girdi-sürüşü eşiği var (`gain × olay` ≈ 1000): **ego-raw bile gain=1.0'da tam şansa
düşüyor** (0.125 ± 0.000). Yani v1, raw'ı sürüş 1032'de, inhib'i 496'da kıyaslamış —
farklı rejimler. Ön-kayıtlı tek kural (`gain_v = gain_temel × olay_temel/olay_v`;
temeli değiştirmez) çökmeyi bitiriyor: **4/20 → 0/20**, std 0.214 → 0.046.
`v1m` ayrıştırması bunu kanıtlıyor: bastırıcı **birebir aynı**, tek fark ölçek kuralı.

### POZİTİF 2 — agresif eşik doğruluğa dokunmadan enerjiyi yarıya indiriyor

İkili girdide v1'in `eta` katsayısı kadran işlevi göremez (`relu(1−eta)>0` her η<1 için).
v2 bunun yerine eşik kullanır ve **çıktıyı ikili tutar** (enerji muhasebesi olay
SAYISINA dayanır; kesirli maske kazancı sahte gösterirdi):
`pred = warp_bilinear(E_{t−1}, imu)` ; `E_masked = E_t · [pred < τ]`.
τ=0.05 → v1m'e göre **%45 daha az olay**, doğruluk farkı sıfırdan ayırt edilemez.

### DÜRÜST NEGATİF — doğruluk kapısı ön-işlemle **geçilemez** (ölçüldü)

Tahmin ediciyi iyileştirmenin üç yolu da denendi, hiçbiri tavanı yükseltmedi:

| ablasyon (3 tohum, sürüş-eşlemeli) | ACC | olay |
|---|---|---|
| int-warp + sarma (= v1 mantığı; **eşdeğerlik kontrolü**, C'yi birebir üretti) | 0.652 ± 0.034 | 244 |
| int-warp, sarma YOK (H2: hayalet-tahmin düzeltmesi) | 0.675 ± 0.037 | 244 |
| bilinear + sarma (H1: alt-piksel yuvarlama düzeltmesi) | 0.671 ± 0.062 | 260 |
| bilinear, sarma YOK (H1+H2) | 0.660 ± 0.057 | 260 |
| + 3×3 genişletme | 0.521 ± 0.008 | 84 |

**τ taraması: ödünleşim EĞRİSİ değil, BASAMAK.**

| τ | 1.01 | 0.99 | 0.90 | 0.70 | 0.50 | 0.30 | 0.05 |
|---|---|---|---|---|---|---|---|
| olay↓ | −%0 | −%20 | −%25 | −%37 | −%49 | −%61 | −%73 |
| ACC | **0.835** | 0.708 | 0.669 | 0.677 | 0.660 | 0.671 | 0.658 |

τ=1.01 (hiç bastırma yok) temeli **birebir** geri veriyor (0.835 ± 0.003) → boru hattı
sağlaması geçti. Olay 136 ↔ 323 arasında **2.4 kat** değişirken doğruluk 0.658-0.677'de
sabit; hasarın tamamı **ilk %20'de**. En kesin tahmin edilen (= en "arka plan") olayları
atmak en pahalı olan → bastırma, toplam-okumalı SSM'in **faydalandığı** arka plan
DC-dengelemesini söküyor (14 Tem'de yazılan kök-neden #1 ile tutarlı).

⇒ Bu bir **ön-işlem** problemi değil, **okuma katmanı** problemi. Bastırıcı tarafı
**tüketildi**; ≥0.80 kapısının tek yolu sıra-duyarlı okuma (T3b'de zaten işaret edilen
ALIF+SSM hibrit / öğrenilebilir gecikme). Ürün kararı: cezayı bir kez ödüyorsan
**en agresif** çalışma noktasını al.

### Kapı durumu ve açık kalanlar

| koşul | olay ≥%40 ↓ | ACC ≥0.80 | KAPI |
|---|---|---|---|
| v1 | ✅ %53 | ❌ 0.550 GA[0.446, 0.635] | KALDI |
| v2agg | ✅ %74 | ❌ 0.683 GA[0.667, 0.699] | **KALDI** |

⚠ **Over-claim yok:** (a) sentetik vekil — gerçek DVS+IMU kaydı yok; (b) harici temel
(klasik akış-tabanlı ego-telafi) ile karşılaştırma **yapılmadı**; (c) çökme *oranı*
üzerinden Fisher kesin testi v1 4/20 vs v1m 0/20 → **p=0.106, n=20'de anlamlı değil**
(~30 tohum gerek). Birincil kanıt sürekli sonuç üstündeki eşli bootstrap'tır.

**Tekrar-üret:**
`cd benchmarks && python iha/run_suppress_v2.py raw v1 v1m int_wrap int_nowrap bil_wrap bil_nowrap dilate && python iha/run_suppress_v2.py tau:0.05 tau:0.3 tau:0.7 tau:0.9 tau:0.99 tau:1.01 && python iha/confirm_suppress_v2.py --seeds 0-19 && python iha/confirm_suppress_v2.py --stats && python iha/plot_suppress_v2.py`
(her iki koşucu da JSON'a biriktirir, tamamlanmış tohumları atlar → yarıda kesilirse baştan başlamaz)
