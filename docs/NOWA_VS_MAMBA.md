# NOW-A ile Mamba / SSM ailesi arasındaki fark

*26 Temmuz 2026 · Kütüphaneleşme konumlandırması için dürüst analiz.*
*Kaynak: `benchmarks/ssm_core.py`, `spiking_ssm2.py` kod okuması + `docs/EVIDENCE.md`
(J1/J1b/J2 dahil), `docs/locality_claim.md`, `docs/ssm_bridge.md`.*

> **Okuma sözleşmesi (bu deponun geneliyle aynı).** Bu doküman "farkımız var" demez.
> Her farkı üçe ayırır: **AYNI** (ödünç, fark değil) · **FARKLI ama değeri ÖLÇÜLMEMİŞ** ·
> **FARKLI ve değeri ÖLÇÜLMÜŞ**. 2026-07 kontrol turunda dört iddia tam da bu ayrım
> yapılmadığı için geri çekildi; bu doküman aynı hatayı tekrarlamamak için yazıldı.

---

## 0 · Önce kategori — yanlış soru sorulmasın

Mamba bir **dizi modeli / LLM omurgasıdır**: büyük GPU'da BPTT ile bir kez eğitilir,
sonra ağırlıkları donar. NOW-A'nın kimliği ise **cihazda sürekli-öğrenen kapasite-tahsis
motorudur** (`engineering methodology contract`).

Farklı kategoriler. Dolayısıyla **"bizim SSM'imiz Mamba'nınkinden iyi mi?"** yanlış
sorudur — çünkü değildir: `ssm_core.py` ve `spiking_ssm2.py`, S4/Mamba matematiğinin
saf-NumPy/CuPy **yeniden yazımıdır** ve kodun kendi yorumu bunu açıkça söyler
(`_scan_parallel_tv`: *"Mamba'nın selective-scan'i ile ÖZDEŞ yapı"*).

Doğru soru: **NOW-A, bir Mamba-ailesi SSM'in etrafına Mamba'da OLMAYAN ne sarıyor ve
o sarmalın ölçülmüş değeri ne?**

---

## 1 · 🔴 Önce düzeltilmesi gereken bir tutarsızlık — "BPTT yok" iddiası

Bu, Mamba karşılaştırmasının **can damarı**, o yüzden en başa koyuyorum.

Depoda **iki ayrı öğrenme yolu** var ve ikisi çok farklı:

| Yol | Dosya | Öğrenme | SHD |
|---|---|---|---|
| **e-prop** | `eprop.py`, `snn_scaled.ScaledSNN` | uygunluk izi + tek-geçiş broadcast sinyali; **zamanda geriye sarma YOK**, O(1) bellek, online | **0.30** (tavan) |
| **ssm2** | `spiking_ssm2.py` | **tüm T'ye yayılan ters-zaman adjoint'i**; tam forward cache; O(T) bellek; offline | **0.756** (temiz protokol) |

`spiking_ssm2.run()`'un backward'ında, hem `sel_dt` açık hem kapalı dalda, şu döngü var:

```python
for t in range(T - 1, -1, -1):
    g = dh_up[t] + a * g        # (sel_dt açıkken: a[t+1] * g)
    gseq[t] = g
```

Bu **zamanda geriye yayılımdır**. Tüm diziyi ister, O(T) aktivasyon cache'ler, online
çalışamaz. `docs/locality_claim.md` bunu **doğru** biçimde belgeliyor — ssm2'yi açıkça
"SSM/BPTT" rejimine koyuyor ve *"bilinçli olarak global gradyan kullanır … ama 'yerel'
değildir"* diyor.

**Ama üç doküman bunun tersini söylüyordu** (yazıldığı an; ✅ **K2'de düzeltildi**):

| Dosya | Yazan (K2 ÖNCESİ) | O günkü durum | Bugün |
|---|---|---|---|
| `docs/locality_claim.md` | ssm2 = "SSM/BPTT", adjoint tüm T'ye yayılır | ✅ **doğru** | değişmedi |
| `BENCHMARKS.md:661` | "NOW-A ssm2 (**yerel taban**) … **BPTT'siz** (associative-scan + yerel)" | 🔴 **yanlış** | ✅ K2'de düzeltildi (§C3'te üstü çizili + "diagonal-lineer kesin adjoint") |
| `docs/PREPRINT_DRAFT.md:494` | "our **BPTT-free** ssm2 base reaches 0.774" | 🔴 **yanlış** | ✅ K2'de düzeltildi (§3.10 Correction bloğu) |
| `technical overview docs:473` | aynı cümle | 🔴 **yanlış** | ✅ K2'de düzeltildi |

`BENCHMARKS.md`'deki tablo ayrıca ssm2'yi "snnTorch recurrent-LIF **BPTT**"ye karşı
koyup zımnen *BPTT vs BPTT'siz* kıyası kuruyor. Gerçek fark bu değil: **ikisi de tam-dizi
ters-mod gradyan kullanıyor.** Asıl fark *nonlineer-RNN BPTT* ile *diagonal-lineer kesin
adjoint* arasında — ikincisi daha ucuz (O(log T) paralel) ve daha kararlı, ama **"BPTT
yok" değil**.

### Bunun Mamba açısından anlamı — dosyanın en önemli cümlesi

> **Şu anda "Mamba-sınıfı doğrulukta rekabetçi" ile "BPTT yok" iddialarını AYNI ANDA
> kuramıyorsunuz.** Rekabetçi sayılar (SHD 0.756, DVS 0.750, DVS moat deneyleri) **ssm2**
> yolundan geliyor ve o yol, öğrenme açısından Mamba ile **aynı sınıfta**. Gerçekten
> BPTT'siz olan e-prop yolu ise SHD'de 0.30'da kalıyor.

Bu bir başarısızlık değil — **projenin gerçek araştırma boşluğunun tam adı budur** ve
onu net söylemek, üstünü örtmekten çok daha değerli. Preprint'in asıl katkısı bu olabilir.

~~**Yapılacak (öncelik 1):** `BENCHMARKS.md`, `PREPRINT_DRAFT.md`, `teknik_whitepaper.md`'deki
"BPTT'siz ssm2" ifadeleri `locality_claim.md`'nin doğru cümlesiyle değiştirilmeli.~~
✅ **YAPILDI — K2 (2026-07-27, commit `dccb02f`), 8 dosya / 10 ifade.** Eskiler
`~~üstü çizili~~` bırakıldı, yanlarına düzeltme yazıldı. Bu, `engineering methodology contract` dürüstlük
sözleşmesindeki "bir sayı/iddia değiştiğinde tüm dokümanlarda ara" kuralının kaçmış
bir örneğiydi.

🔴 **Ve bu dosyanın kendisi DÖRDÜNCÜ kaçandı (N1, 2026-07-27).** K2 üç dosyayı düzeltti
ama yukarıdaki tablo ile bu paragraf, düzeltilmemiş durumu **şimdiki zamanda** anlatmaya
devam etti; üç elle tarama (K2, M3 takip, M sonrası) bunu göremedi. Kalıntıyı
`tests/test_retraction_residue.py` (kayıt: `docs/RETRACTIONS.json`) **ilk koşumunda**
yakaladı — kapının var olma gerekçesi tam olarak budur.

---

## 2 · Mamba ile AYNI olan (ödünç — "farkımız" diye satılMAZ)

| Bileşen | Kaynak | NOW-A'da |
|---|---|---|
| Paralel associative (Hillis-Steele) scan | S4 / Mamba | `_scan_parallel`, `_scan_parallel_tv` — kod yorumu: *"Mamba'nın selective-scan'i ile ÖZDEŞ yapı"* |
| Seçici-Δ (girdiye-bağımlı adım) | Mamba / S6 | `sel_dt`: `Δ_t = softplus(u_t·W_dt + b_dt)`; kod bunu *"Mamba/S6 ablasyonu"* diye adlandırır |
| Diagonal lineer SSM state | S4D | `ρ = log(−ln a)`, çok-zaman-ölçekli init |
| Refractory nöron (opsiyon B) | SPikE-SSM | `_spike_refractory` — kod açıkça *"SPikE-SSM refractory-nöron"* der |
| Tam-dizi ters-mod gradyan | ortak | §1'de gösterilen adjoint döngüsü |

**Tek nüans (yenilik değil, mühendislik tercihi):** NOW-A'da `A` (=ρ) diagonal-**sabit**
tutulur, yalnız Δ seçici olur. Kodun gerekçesi: *"nöromorfik donanım eşlemesi + enerji
hikâyesi korunur."* Bu Mamba'dan bir **sadeleştirmedir**, üstünlük değil.

⚠ Bunlar "yeniliğimiz" diye geçerse, ilk teknik hakem `ssm_core.py`'yi açıp yorumdaki
"ÖZDEŞ" kelimesini görür — ve dosyanın geri kalanına güveni sarsılır.

---

## 3 · FARKLI olan (Mamba'nın yapmadığı) ve ölçülmüş değeri

| Fark | Mamba | NOW-A | Ölçülmüş değer (2026-07 turu) |
|---|---|---|---|
| **Spiking okuma** | sürekli aktivasyon, yoğun matmul | eşik + spike, olay-tetikli (`_spike`) | ✅ **Gerçek.** Enerji hikâyesinin temeli. ⚠ *Sınır:* iso-accuracy'de int8 ANN'e karşı avantaj **1.12×**'e daralıyor; bellek dahil 0.53–0.66× (`energy.py`). |
| **Apoptoz (aktiviteye bağlı budama)** | yok | düşük-aktiviteli nöronları susturur | ✅ **Ölçülmüş etki gerçek**: parametreyi yarıya indirirken doğruluğu düşürmüyor, artırıyor (Δ=+0.090, CI 0-dışı, B2/F1.6). 🔴 **Ama ~~"bize ait"~~ DEĞİL (R1 düzeltmesi, 2026-07-28):** aktivite/ateşleme-oranı tabanlı SNN budaması yayınlanmış ve aktif bir hattır (Bu ve ark., *Activity Pruning for Efficient SNNs*, NeurIPS 2025; SPEAR [arXiv:2507.02945](https://arxiv.org/abs/2507.02945); derleme: Hoefler ve ark. [arXiv:2102.00554](https://arxiv.org/abs/2102.00554)). Mamba'ya karşı bir fark, **literatüre karşı bir yenilik değil.** 🔴 **Ve R2 (2026-07-28) ikinci daraltmayı yaptı:** yukarıdaki +0.090 **sentetik** arenadır; gerçek DVS'de **kör takvim** altında budama doğruluğu **artırmıyor, ~0.045 düşürüyor** (CI [−0.080,−0.010], p = 0.0522) — karşılığında nöronu **2.05×** azaltıyor. ⇒ apoptoz bu arenada **doğruluk değil parametre verimliliği** mekanizmasıdır. ✅ Ayakta kalan somut kalem: o verimliliği almanın **en ucuz kriteri** aktivitedir — aynı tasarrufu magnitüdle almak −0.153 tutuyor (act − magk = **+0.120** CI [+0.089,+0.153], p < 0.0001, 23/24, LOO temiz, bağımsız tohumlarda doğrulandı) → maliyet **3.4× daha düşük**. Detay: `docs/LITERATUR_KONUM.md` Aile 5, `docs/EVIDENCE.md` §C3 (R2/R2b). |
| **Yerel öğrenme (BPTT'siz)** | tam BPTT | e-prop — *yalnız `eprop.py` yolunda* | ⚠ **Gerçek ama rekabetçi yolda YOK** (§1). Ayrıca "ağırlık taşıma yok" değil: feedback-alignment bedeli 7.08×, sign-symmetric ile 1.42×'e indi (`eprop.py --ablation`). |
| **Runtime nörogenez (self-sizing)** | sabit state boyutu | çalışma-zamanında büyür | 🔴 **ÇALIŞMA-ZAMANI KARARININ ÖLÇÜLEBİLİR DEĞERİ YOK (P2, 2026-07-28, 12 tohum, ön-kayıtlı — ön-kayıt `bc865e9`, sonuç `a2ceb2f`).** Bu satırın adı *"runtime"* nörogenezdir ve ölçülen tam olarak **runtime** kısmının değersizliğidir: kör takvim kontrolünde (`s5_blind_fixed` — aynı kademeli büyütme, aynı bütçe, aynı havuz, ama plato ölçütü **hiç çağrılmaz**, karar okuması = 0) Δ(karar veren `s4` − sabit kör takvim) = **+0.005 CI [−0.038, +0.052] null**, p = 0.9097, 6/12 tohum, LOO-dayanıklı. Takvimin **şekli** de kademeli-kör protokolde ölçülemiyor (üniform 70×5 → +0.002 null, P2b). 🔑 Üstelik **arama kararı bedavadır**: karar okuması `learn=False` olduğu için kör takvime `s4`'ün bulduğu kapasite verilince koşum `s4`'ü **12/12 tohumda birebir** üretti → "arama payı" metriği kararın değil, büyüme döngüsündeki **eğitim geçişlerinin** maliyetini ölçüyor (`engineering methodology contract` tuzak 13). ⚠ **Ne demek değil:** sabit takvimin kendisi bir aramanın ürünüdür — yalnız **çevrimdışı** ve **bir kez** (12 bağımsız tohum). Reddedilen şey çalışma-zamanı kararıdır, "kapasite seçimi önemsiz" değil. ⇒ **Ayakta kalan: kademeli büyütme + aktiviteye bağlı budama** — ve R1 (2026-07-28) bunun da **literatürde yeni olmadığını** buldu (Zhu & Gupta 2017 kademeli takvim; SNN aktivite-budama hattı; DSD-SNN/CPG/Maile büyüt-buda). Mamba'ya karşı bir fark, literatüre karşı yeni bir yöntem değil; detay `docs/LITERATUR_KONUM.md`. *(Aşağısı P2 öncesi okuma, tarihsel kayıt olarak korunuyor:)* ⚠ **ARAMA TAKVİMİNE BAĞLI (O2c, 2026-07-28).** ~~Ölçülebilir doğruluk katkısı YOK~~ ifadesi **yalnız baseline takvimde** doğrudur; `s4_pass1` takviminde (arama payı %69,8 → %17,0) **tersine döner**: adaptive − `fixed_large` = **+0.040** CI [+0.019,+0.059], p = 0.0016, 20/24 tohum, LOO temiz — üstelik **~yarısı kadar etkin nöronla** (166 vs 320). n = 24 = keşif (0–11) + **bağımsız tohumlarda doğrulama** (12–23; ⚠ "ön-kayıtlı" denemez — hipotez dosyası ve sonuçlar aynı commit'te `f374b68`, sıra git'ten doğrulanamıyor). ⚠ Buna rağmen "talep-güdümlü **eşleşme** değer üretiyor" hâlâ **denemez** (karıştırma null, −0.011) ve "adaptive kendi mimarisini geçiyor" da denemez (+0.029, p = 0.119, 14/24). *(Baseline takvimdeki eski okuma:)* Bulunan dağılım baştan verilince üniformdan kötü değil (`fixed_discovered − fixed_prune` = +0.037, **null**), ama **karıştırmak da bedava** (+0.008, null, J1b) → "talep-güdümlü **eşleşme** değer üretiyor" da denemez. Adaptive kendi mimarisine karşı bile −0.100 geride, çünkü bütçesinin **%69,6'sı aramada** (J2). *(Güncellemeler 2026-07-27. **K1a:** init-havuzu eşitlenince arama maliyeti −0.082, tahsis kalitesi +0.041. **L3, n = 12:** arama maliyeti −0.075 CI [−0.115,−0.035], p = 0.0068, LOO'da çeviren tohum yok; tahsis kalitesi +0.030 null. **M1/M2 — en önemlisi:** bu arenada ±2 nöronluk keyfi blok seçimi tohum-içi **medyan 0.123** yayılım üretiyor ve varyans ayrıştırması σ_konfig 0.061 vs σ_tohum 0.036 (**raporlanan "± tohum" yayılımının %75'i aslında deneycinin konfigürasyon seçimi**). Karar istatistikleri ±0.05 mertebesinde olduğu için **tahsis kalitesinin senaryo ataması protokole bağlı** çıkıyor (tek-noktalı → tahsis nötr; blok-ortalamalı → tahsis üniformdan iyi; ikisi de p > 0.05, ikisi de LOO'da çeviriyor) → **kesinleştirilemez**. ⚠ **Arama maliyeti satırı bu uyarının DIŞINDA**: her iki protokolde de dayanıklı (−0.073, p 0.0024) — bu satırın tek protokol-bağımsız sonucu odur.)* ⭐ **O turu (2026-07-28):** arama payı **%69,8 → %2,6**'ya indirilebiliyor (sayım, 5 takvim × 12 tohum) ama ~~"pay düşerse boşluk doğrudan kapanır"~~ **geri çekildi** — boşluk arama payıyla **monoton değil** ve `s3_warm` payı %10,6'ya indirdiği hâlde boşluğu **büyüttü** (−0.113). Boşluk yalnız `s4_pass1`'de kapandı (+0.024 null; blok-ortalamalıda +0.016 null). ⚠ Karıştırma kontrolü `s4`'te de **null** (−0.011, n = 12) → "talep-güdümlü eşleşme" **hâlâ desteklenmiyor**. 💰 Amortisman *edilebiliyor* (görev başına okuma 6,15 → 0,40) ama *işe yaramıyor*. |
| **Yapısal izolasyon (grow-freeze)** | yok | bit-düzeyi donmuş-bölge | 🔴 **Doğruluğa zararlı** — replay'siz rejimde Δ=−0.062, CI [−0.097,−0.028] 0-dışı (H3). ✅ Ama **sertifika gerçek**: makineyle kanıtlı bit-izolasyon (`test_locality_certificate.py`, maxΔ=0). |

**Beş farktan ikisinin değeri sağlam** (spiking-enerji, apoptoz), biri rekabetçi yolda
yok (yerel öğrenme), ikisi ölçümde düştü (nörogenez, izolasyon).

Bu tablo, kütüphane pozisyonunu belirleyen en önemli veridir.

> 🔴 **R1 KAPSAM UYARISI (2026-07-28) — bu tablonun okunma biçimi.** Sütun başlığı
> *"Mamba'nın yapmadığı"*dır ve tablo o soruya doğru cevap verir. **Ama "Mamba
> yapmıyor" ile "literatürde yok" aynı şey değildir** ve dosya ikisini bir süre
> karıştırdı. `docs/LITERATUR_KONUM.md` beş aileyi tarayıp şunu ölçtü: ayakta kalan
> mekanizma iddiasının (*kademeli büyütme + aktiviteye bağlı budama*) **her bileşeni
> yayınlanmıştır**. Yani bu tablo bir **konumlandırma** aracıdır (SSM ailesine karşı),
> bir **yenilik** kanıtı değil. Yenilik iddiası kurulacaksa dayanağı metodoloji
> hattıdır (`docs/METODOLOJI_KATALOG.md`), bu tablo değil.

---

## 4 · İki konumlandırma (ikisini de seçtin) — ama güçleri eşit değil

### Konum 1 — Omurga-agnostik sürekli-öğrenme katmanı ✅ **güçlü**

> **NOW-A = herhangi bir SSM omurgasının (Mamba dahil) üstüne takılan cihazda-öğrenme +
> spiking + budama katmanı.**

Bu çerçevede Mamba **rakip değil, omurga seçeneğidir.** Birisi Mamba'yı taban alıp üstüne
NOW-A'nın (a) cihazda güncelleme, (b) apoptozla enerji kısıntısı, (c) izolasyon
sertifikası katmanını koyabilir.

**Neden güçlü:** SSM optimizasyon yarışına girmez — o yarışı kaybedersin, Mamba yıllardır
optimize ediliyor. NOW-A'nın kategorik farkı — *dağıtımdan sonra öğrenmek* — Mamba'nın
tanımı gereği yapamadığı şeydir.

**Ön koşul (dürüstlük):** bu iddiayı satmadan önce **ölçülmesi** gerekir. Gerçek
`mamba-ssm` omurgasının üstüne NOW-A katmanını takıp sürekli-öğrenmede sabit-Mamba'yı
geçiyor mu? Bu deney **henüz yok** (PyTorch gerektirir → `requirements-avalanche.txt`
gibi ayrı opsiyonel hatta olmalı, çekirdek NumPy kalmalı).

### Konum 2 — Rakip SSM ⚠ **zayıf, çok dar kullan**

Riskli, çünkü (a) `ssm_core` Mamba matematiğinin yeniden yazımı, (b) §1 gereği rekabetçi
yol zaten BPTT kullanıyor. "Daha iyi SSM'iz" demek için Mamba'yı kendi arenasında
(dil modelleme, uzun dizi) yenmen gerekir — oraya girmiyorsun.

Bu konumu **yalnız şu cümleyle** kullan:

> *"Aynı SSM matematiğini spiking okumayla ve budamayla, Mamba'nın giremediği bir
> işletim noktasında (edge, mW, olay-tetikli) koşturuyoruz."*

Bu **doğruluk üstünlüğü değil, işletim-noktası farkıdır.** Ötesine geçen her cümle
(ör. "NOW-A Mamba'yı benchmark'ta geçer") over-claim'dir.

---

## 5 · "Fark atmak" gerçekte ne olmalı

Bu deponun tüm dersi: **bir fark ancak ölçülmüş değer üretiyorsa satılabilir.**
Dolayısıyla "fark atmak" = yeni iddia eklemek değil, **mevcut gerçek farkların değerini
kanıtlamak.** Öncelik sırasıyla dört hamle — hiçbiri yeni iddia, hepsi ölçüm/düzeltme:

1. **§1'deki tutarsızlığı gider.** `BENCHMARKS.md` / `PREPRINT_DRAFT.md` /
   `teknik_whitepaper.md`'deki "BPTT'siz ssm2" ifadeleri düzeltilsin. Bu en ucuz ve en
   acil iş — bir hakem `spiking_ssm2.run()`'u açıp adjoint döngüsünü 30 saniyede görür.
2. **Yerel-öğrenme farkını rekabetçi yola taşı.** Asıl araştırma boşluğu bu: e-prop
   (veya sign-symmetric feedback, 1.42×) ile ssm2-sınıfı doğruluğa çıkmak. Başarılırsa
   **"Mamba doğruluğunda, BPTT'siz, cihazda"** olur — ki bu gerçek bir kategori farkıdır
   ve şu an kimsede yok.
3. **Mamba-omurga + NOW-A-katman deneyi.** Konum 1'i kanıta çevirir. Gerçek `mamba-ssm`
   tabanı + NOW-A sürekli-öğrenme katmanı vs sabit-Mamba, class-IL'de.
4. **Apoptoz-enerji Pareto'sunu Mamba'ya karşı çiz.** Apoptoz ölçülmüş gerçek bir kazanç;
   onu rakip bağlamında göstermek konumu somutlaştırır.

**Yapılmaması gereken:** `ssm_core`'a Mamba'dan bir numara daha eklemek. O yol, Mamba'nın
zaten optimize ettiği bir şeyi geriden takip etmektir. NOW-A'nın kazanabileceği yer SSM
matematiği değil, **onu koşturduğu rejim**.

---

## 6 · Tek cümlelik konumlandırma

> **NOW-A, bir SSM omurgasını cihazda çalıştırılabilir kılmayı hedefleyen katmandır:
> sürekli aktivasyon yerine spiking, sabit boyut yerine aktiviteye-bağlı budama, ve
> (hedef) BPTT yerine yerel öğrenme. Mamba'yı yenmez — Mamba'nın giremediği yere
> taşımayı amaçlar.**

⚠ "(hedef)" kelimesi bilerek konuldu: yerel öğrenme şu an yalnız zayıf yolda çalışıyor
(§1). O parantez kalkarsa iddia over-claim olur; **kalkması için madde 5.2 başarılmalı.**

---

## İlgili kaynaklar

- Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2023) — S6.
- Gu ve ark., *Efficiently Modeling Long Sequences with Structured State Spaces* (S4).
- SPikE-SSM / SpikingSSMs — refractory nöron ve spiking-SSM hattı.
- NOW-A içi: `benchmarks/ssm_core.py`, `benchmarks/spiking_ssm2.py`,
  **`docs/locality_claim.md`** (yerellik spektrumunun doğru anlatımı),
  `docs/ssm_bridge.md` §5, `docs/EVIDENCE.md` (§C3 J1/J1b/J2, C2, F1.4, F1.6).
