# NOW-A — Mimari

NOW-A'in nasıl çalıştığı: üç mekanizma, modül modül tasarım, depo yapısı ve
donanım hattı.

Kanıt turları ve sayılar: [`EVIDENCE.md`](EVIDENCE.md) · Giriş: [`../README.md`](../README.md)

---

## 1. Üç mekanizma, tek döngü

Klasik yapay sinir ağları donuktur: bir kez eğitilir, dağıtılır, orada donar. NOW-A
üç biyo-esinli mekanizmayı tek döngüde birleştirir:

| # | Mekanizma | Ne yapar | Nerede |
|---|---|---|---|
| 1 | **Yerel öğrenme (e-prop)** | BPTT yerine üç-çarpanlı yerel kural; her sinaps yalnız kendi uygunluk izini + global öğrenme sinyalini görür | `eprop.py`, `alif_eprop.py` |
| 2 | **Nörogenez + apoptoz** | Ağ yetersizken nöron ekler, kullanılmayanı budar; kapasite sabit değil | `core.py`, `merge.py` |
| 3 | **Homeostaz** | Dale yasası + sinaptik ölçekleme ateşlemeyi patlamadan sınırlar | `core.py` (`apply_scaling`) |

### Neden BPTT değil?

BPTT hesap grafiğini zamanda geriye sarar. **Canlı/büyüyen bir graf** üzerinde bu
mümkün değildir — nöron sayısı adım adım değişirken geriye sarılacak sabit bir graf
yoktur. e-prop bütün durumları sinaps/nöron-yerel tutar; nörogenezde yeni izler
sıfırdan başlar. Bu, mimarinin **zorunlu** tercihidir, stil tercihi değil.

![e-prop vs BPTT](../figures/diag2_eprop_vs_bptt.png)

*BPTT ileri geçişten sonra tüm zaman-adımlarını saklayıp geriye sarar; büyüyen/dinamik
grafta sarılacak sabit zincir yoktur. e-prop uygunluk izini yalnız ileri zamanda biriktirir
ve öğrenme sinyalini tek geçişte yayınlar → O(1) bellek, nörogeneze uyumlu.*

e-prop kuralı (Bellec ve ark. 2020, Nature Comms 11:3625):

```
Δw_ji  ∝  Σ_t  L_j(t) × ē_ji(t)
                 ↑         ↑
       öğrenme sinyali   filtrelenmiş uygunluk izi

  e_ji(t) = ψ_j(t)·z̄_i(t)              uygunluk izi (yerel, ileri zamanda birikir)
  L_j(t)  = Σ_k B_jk·(y_k − y*_k)       öğrenme sinyali (readout hatasının yansıması)
  ψ_j     = pseudo-türev                (eşik-geçişin yumuşatılmış duyarlılığı)
```

Bu kuralın BPTT sızdırmadığı ayrı bir kapıyla denetlenir: `benchmarks/test_bptt_gate.py`
yerel-kural modüllerini AST ile tarar, `backward()` / autodiff çağrısı bulursa CI kırılır.

### İki-geçişli e-prop (bellek optimizasyonu)

Öğrenme çekirdeği **iki-geçişlidir**: ileri geçişte küçük izler saklanır, geri geçişte
öğrenme sinyali filtrelenip matmul'a döner — dev uygunluk-izi tensörü hiç kurulmaz.

```
bellek:  O(B·n·npre)  →  O(T·B·(n+npre))
```

Bu, yüzlerce nöronu saf NumPy'da pratik kılar. **Matematiksel özdeşlik doğrulanmıştır:**
`benchmarks/tests_equiv.py`, referansla max göreli fark **~1e-16**.

### Nörogenez × uygunluk izleri — büyüme anında izlere ne oluyor?

Bir preprint hakeminin ilk soracağı sorulardan biri: **ağ büyürken uygunluk izleri
(eligibility traces) ne oluyor — sıfırlanıyor mu, korunuyor mu, yeni nöron eskisinin
izini miras alıyor mu?** Cevap kuralın hâlâ e-prop olup olmadığını belirler. Bu bölüm
onu sabitler.

**Kısa cevap: soru bu uygulamada oluşmuyor, çünkü izler çağrı-yerel (batch-local).**

e-prop'ta uygunluk izi

```
    ē_i(t) = α · ē_i(t−1) + z_i(t−1)          (presinaptik iz)
    e_ji(t) = ψ_j(t) · ē_i(t)                  (sinaptik uygunluk)
```

biçiminde **dizinin içinde** birikir. NOW-A'in üç uygulamasında da bu izler
`run()` / `run_epoch()` gövdesinde tanımlı **yerel dizilerdir** ve her çağrının
başında sıfırdan başlar — nesne durumu (`self....`) değildirler:

| Modül | İz değişkeni | Nerede tanımlı |
|---|---|---|
| `benchmarks/snn_scaled.py` | `zbar`, `zbo` | `run()` içinde, `np.zeros((B, nin+n))` |
| `continual.py` | `zbar`, `fe`, `zbo` | forward gövdesinde, `np.zeros(...)` |
| `eprop.py` | `zbar_rec`, `zbar_in`, `zbar_out` | `run_epoch()` içinde, `np.zeros(...)` |

Nörogenez (`grow()`) ve apoptoz (`prune()`) ise **çağrılar arasında** yapılır; hiçbir
zaman bir dizinin ortasında topoloji değişmez. Dolayısıyla:

1. **Büyüme hiçbir izi kesmez ya da bozmaz.** Değişen topoloji, bir sonraki `run()`
   çağrısında geçerli olur ve o çağrı izleri zaten sıfırdan kurar.
2. **Yeni nöronun izi tanımı gereği sıfırdan başlar** — geçmişi yoktur, olmamalıdır da.
   Yeni sütunlar `np.zeros` ile gelir; ayrıca bir "iz sıfırlama" adımı gerekmez.
3. **Slot yeniden kullanımı iz mirası yaratmaz.** Apoptozdan sonra serbest listeye
   dönen bir slot yeniden doldurulduğunda, yeni nöron eski sakininin izini alamaz;
   çünkü o iz zaten `run()` bitiminde yok olmuştur. (Ağırlık tarafındaki "hayalet
   bağlantı" riski ayrı bir konudur ve `prune_neuron`'un fan-in temizliğiyle
   çözülür — bkz. §`core.py`.)
4. **Kural e-prop olarak kalır.** Her dizi, o an var olan topoloji üzerinde,
   sıfırdan başlayan izlerle işlenir; e-prop'un türetimi tam olarak bunu varsayar.
   Büyüme, ardışık diziler arasında modeli değiştiren dışsal bir işlemdir —
   kredi-atama kuralının kendisine dokunmaz.

**Bunun bedeli ve sınırı (dürüstçe).** İzlerin çağrı-yerel olması, kredi atamasının
**dizi sınırını aşmadığı** anlamına gelir: bir mini-batch'te başlayan bir bağımlılık
sonraki batch'e taşınmaz. Bu, e-prop'un online/`truncated` bir uygulamasıdır ve
dizi-içi bağımlılıklar için doğrudur; dizi-ötesi (batch-ötesi) uzun bağımlılıklar
bu haliyle öğrenilemez. Ağın uzun-gecikme yeteneği bu yüzden **dizi uzunluğu T
içinde** kalır (ALIF ile 70 adım gösterildi — `alif_eprop.py`).

**Davranış testle sabitlendi:** `tests/test_growth_traces.py` — (a) art arda aynı
çağrı bit-aynı gradyan üretir (iz taşınmıyor), (b) büyümeden sonra izlerin genişliği
`n_in + n` olur, (c) sıfır-girdi altında büyüyen ağın **gradyanı** tam olarak sıfırdır
(miras iz yok). Bu testler kırılırsa yukarıdaki muhakeme de geçersizdir.

> **Bu testler yazılırken ortaya çıkan iki tuzak** — ikisi de yeni nöronlarla ilgili
> her ölçümü etkiler, o yüzden burada kalıcı olarak duruyorlar:
>
> 1. **Yeni nöronda recurrent gradyan başlangıçta TAM SIFIRDIR.** `grow()` yeni
>    nöronun head sütununu sıfırlar (*"head'ler yeni nörona kör başlasın"*). Geri
>    geçişte öğrenme sinyali `G = err · W_out` olduğundan, head sütunu sıfırken o
>    nöronun `dW` satırı da sıfırdır. Yani **head önce öğrenir, recurrent yol sonra
>    canlanır.** Tamamen `grow()` ile kurulmuş taze bir ağda ilk `run()` çağrısı
>    yalnız head'i günceller. Bir testte/ölçümde bunu hesaba katmazsanız "gradyan
>    eşit mi" karşılaştırmanız `0 == 0` olarak **vacuous** geçer.
> 2. **Ağırlık farkı ≠ gradyan.** Isınmış bir ağda Adam momentumu (`mW`/`vW`)
>    sıfırdan farklıdır; gradyan tam 0 olsa bile `w -= lr·m/√v` adımı ağırlığı
>    kaydırır. Ölçüldü: sıfır girdi altında gradyan tam 0 iken 35 ağırlık
>    maxΔ = 7.0e-03 ile değişiyor. (Aynı olgu donmuş satırlarda gerçek bir bug
>    olarak da belgelendi — bkz. "bilinen tuzaklar" ve `test_grow_er_isolation.py`.)
>    Uygunluk-izi iddiaları bu yüzden **gradyan üzerinden** test edilmelidir.

---

## 2. Modül modül

### `core.py` — sistem omurgası

Üç sınıf, üç değişmez.

**`NeuronPool`** — Pre-allocation + SoA (Structure-of-Arrays) + free-list:

- Nörogenez `add()`: **O(1)** — free-list'ten slot pop
- Apoptoz `remove()`: **O(1)** — slotu havuza geri ver
- Dale kimliği (`is_inhibitory`) nöron doğunca sabitlenir, ağırlıktan bağımsızdır
- Diziler: `v` (zar), `adapt` (adaptasyon), `thr_base` (eşik), `alive`, `r_avg`
  (kayan ateşleme hızı)

![nöron yaşam döngüsü](../figures/diag1_lifecycle.png)

*Kapasite bir kez ön-ayrılır; `_free` yığını boş slotları tutar. `add()` bir slot pop'lar
(O(1)), düşük aktivite gösteren nöron `remove()` ile budanır ve slotu havuza iade edilir
(O(1)). Kopyalama/realloc yok — yalnız `alive` maskesi değişir.*

**`SynapseStore`** — **oku/yaz ayrımı**, projenin en zarif tasarım kararı:

- *Yazma yolu:* slack satırlar (`col`/`w` matrisleri + `row_len`) → sinaps ekleme **O(1)**
- *Okuma yolu:* derlenmiş CSR (`_indptr`/`_indices`/`_data`) → yayılım hızlı
- `dirty` bayrağı + `maybe_compile(every=64)` ile amortize edilmiş yeniden derleme

![SynapseStore oku/yaz ayrımı](../figures/diag4_synapse_store.png)

*Yazma yolu (slack satırlar) sinaps eklemeyi O(1) yapar ve `dirty` bayrağını kaldırır;
okuma yolu derlenmiş CSR üzerinden hızlı yayılır. CSR yalnız gerçekten gerektiğinde
(dirty & 64-yazma eşiği) yeniden derlenir — sık-ucuz yazma ile yoğun-vektörize okuma ayrışır.*

> **Kritik değişmez — hayalet bağlantı yok.** `prune_neuron()` HEM fan-out HEM fan-in
> siler. Fan-in temizliği şarttır: slot nörogenezle yeniden kullanılınca yeni nöron
> eski "hayalet" bağlantıları miras alırdı. Apoptoz nadir olduğundan O(nnz) tarama
> maliyete değer.

**`Network`** — ALIF dinamiği + dinamik topoloji + homeostaz:

- Adım sırası: `leak → (dış + recurrent) giriş → adaptif eşik/spike → adaptasyon+reset
  → yayılım → homeostaz`
- **Recurrent giriş 1-adım gecikmelidir** (`_rec` tamponu), dış girişle aynı fazda —
  "çift sızdırma" yok
- `apply_scaling`: sinaptik ölçekleme (Turrigiano); faktör *hedef* (fan-in) hızına göre,
  store fan-out indeksli olduğu için `factor[col]` ile gather; **yalnız uyarıcı sinapslara**

> **Dale invaryantı (E4b).** Ağırlıklar **magnitude** saklanır (`connect()` içinde
> `abs(w)`); işaret *yalnız kaynağın kimliğinden* gelir (`sign_vector()`). Sonuç:
> E-kaynak katkı ≥ 0, I-kaynak katkı ≤ 0 — homeostatik ölçeklemeden **sonra da**.

`python core.py` bağımsız 5 maddelik self-test koşar.

### `eprop.py` — LIF e-prop referans uygulaması

`Adam` optimizer + `EpropNet` (dense; prototip ölçeğinde en hızlısı). Görev:
**pattern generation** — sabit zamansal "saat" girişinden periyodik sinüs-toplamı
üretmek. Recurrent dinamik + zamansal kredi gerektirir. Öz-bağlantı yoktur
(`fill_diagonal(W_rec, 0)`) ve **öğrenmeden sonra da** diyagonal 0 kalır.

### `alif_eprop.py` — uzun-gecikme çalışan bellek

LIF kısa hafızalıdır. Uzun gecikme için **ALIF**: adaptasyon değişkeni `a_j` yavaş
hafıza taşır. Uygunluk izi iki bileşene ayrılır ve ileri zamanda yerel birikir:

```
ε^v_ji,t = α·ε^v_{t−1} + pre_i,t                                   (membran bileşeni)
ε^a_ji,t = ψ_{j,t−1}·ε^v_ji,{t−1} + (ρ − β·ψ_{j,t−1})·ε^a_ji,{t−1}  (adaptasyon bileşeni)
e_ji,t   = ψ_{j,t}·(ε^v_ji,t − β·ε^a_ji,t)                          (tam uygunluk izi)
```

`β=0` iken ε^a etkisizleşir ve sistem saf LIF e-prop'a iner — **tek kodla ALIF vs LIF
kıyası**. Görev: cue-accumulation (70 adım gecikmeli ipucu).

### `encoder.py` — duyusal korteks / retina

NOW-A yalnız spike anlar. Dört kodlama:

| Kodlama | Girdi → Çıktı | Kullanım |
|---|---|---|
| `rate` (Poisson) | yoğunluk → ateşleme olasılığı | kamera/piksel |
| `latency` (TTFS) | yoğunluk → ilk-spike zamanı (güçlü = erken) | düşük-enerji görü |
| `population` | sürekli skaler → Gaussian alıcı alanları | açı, sıcaklık, fiyat |
| `zscore_topk` | yüksek-boyutlu gömü → boyut-BAĞIMSIZ seyrek kod | metin/embedding |

**`zscore_topk` neden var:** bir gömü vektörünü doğrudan Poisson-rate ile kodlamak
*boyuta bağlıdır* — kosinüs benzerliği dağılımı D büyüdükçe daralır (concentration of
measure), kod istatistiği kayar. Burada her duyusal nöronun rastgele bir "tercih yönü"
(anchor) vardır; benzerlikler **nöronlar arası** N(0,1)'e standardize edilir ve en
yüksek k nöron ateşler. Sonuç: seyreklik tüm boyutlarda sabit (CV≈0).

`discrimination_retention()` — model-bağımsız kod kalitesi metriği: gömü kosinüs
mesafeleri ile kod Jaccard mesafeleri arasındaki **Spearman rank korelasyonu**
(saf NumPy, bağımlılık yok).

### `merge.py` — Büyük Birleşme

Kapasitesi yetmeyen bir ağ, e-prop ile öğrenirken hatasının yüksek kaldığını "hissedip"
**kendine nöron büyütür** ve çözemediği görevi çözer hale gelir — bu sırada ateşleme
hızı homeostatik olarak sınırlı kalır.

`GrowingNet.grow(k)`: yeni nöron aktifleşir, gelen/giden ağırlıkları başlatılır,
**mevcut ağırlıklar korunur** (eski bilgi silinmez). Kapasite-tetikli: `acc < acc_gate`
ve periyot geldiyse büyü.

> **Ölçek notu (dürüstlük):** öğrenilebilir ağırlıklar prototip ölçeğinde *dense* bir
> ön-ayrılmış blokta tutulur; `core.py`'nin CSR/slack store'u büyük-ölçek substratıdır.
> Burada nöron havuzu (kimlik + yaşam döngüsü) ondan alınıp dense blokla birleşir.

### `continual.py` — GROW-PROTECT sürekli öğrenme

Soru: A'yı öğrenip B'yi verince A unutulur mu? İki strateji (task-incremental, her
görevin kendi head'i):

- **SABİT ağ:** büyüyemez → B'yi öğrenirken gizli katmanı ezer → **A unutulur**
- **GROW-PROTECT:** A bitince A'nın devresini **dondurur**, B için **yeni nöron
  büyütür**. Yeni nöronlar eskiyi okuyabilir, eskiler yazmaya karşı izole edilir

**İzolasyon mekaniği** (kritik detay) — `grow(k, n_frozen)` içinde:

```python
W[:n_frozen, n_in+idx] = 0.0    # dondurulmuş nöronlar yeni nörondan giriş ALMAZ
h[:, idx] = 0.0                 # eski head'ler yeni nöronu GÖRMEZ
# eğitimde:
dW[:n_frozen, :] = 0.0          # eski devrenin gradyanı sıfırlanır
```

İzolasyon **tek yönlüdür**: yeni devre eskiyi okur, eskiye yazamaz. Bit düzeyinde
doğruluğu ayrı sertifikalarla kanıtlanır (`test_locality_certificate.py`,
`test_grow_er_isolation.py`).

![GROW-PROTECT izolasyonu](../figures/diag3_grow_protect.png)

*Ağırlık matrisi kaynak×hedef bloklara ayrılır. Yeni→eski yazma bloğu sıfırlanır
(`W[:n_frozen, n_in+idx]=0`) ve dondurulmuş satırların gradyanı kesilir
(`dW[:n_frozen,:]=0`); yeni nöron eski aktiviteyi okumaya devam eder. Sonuç: B yeni
kapasiteyle öğrenilir, A bit-bit korunur — catastrophic forgetting yok.*

### `nowa_env.py` — ortam değişkeni köprüsü

Proje `XWX` → `NOW-A` markasına geçerken ortam değişkenleri de `XWX_*` → `NOWA_*` oldu.
Bu modül eski adları **geriye dönük** destekler: `NOWA_GPU` tanımlı değilse ve `XWX_GPU`
tanımlıysa köprü kurulur. **Yeni ad her zaman kazanır.** Import edilir edilmez çalışır;
`env()` / `env_int()` / `env_flag()` yardımcıları da iki adı birden dener.

### `nowacore.cpp` — C++ e-prop çekirdeği

Tam e-prop adımı (uygunluk + Δw + Adam) C++'ta: pybind11 + **sıfır-kopya** ağırlıklar +
OpenMP. Batch boyutunda paralel — her thread bir trajektoriyi baştan sona işler
(b'ler bağımsız), thread-local gradyan → reduce. **Birebir aynı sonuç, ~7–9× hız**
(2 çekirdek; çekirdek sayısıyla ölçeklenir).

**Dual-pipeline hedef seçimi (B5):** `TARGET_CPU` (varsayılan, float) ve `TARGET_FPGA`
(asimetrik sabit-nokta). Hiçbir makro verilmezse `TARGET_CPU` seçilir → **float derleme
bit-aynı kalır**. Akida bir C++ derleme hedefi *değildir* (kendi MetaTF/Python akışını
kullanır), bu yüzden `nowacore.cpp`'ye Akida `#ifdef`'i girmez.

Derleme: [`BUILD_CPP.md`](BUILD_CPP.md).

---

## 3. Donanım hattı (`hw/`)

NOW-A **donanım-agnostiktir**: mekanizma çipten bağımsız tanımlanır, her hedefe ayrı
eşleme yapılır.

| Dizin | İçerik |
|---|---|
| `hw/target_config.py` | **Tek doğruluk kaynağı** — üç çıkarım hedefi tek yerden türer |
| `hw/fixedpoint/` | Sabit-nokta (int8/int16) e-prop + nörogenez zarfı (Faz 4: cihazda öğrenme) |
| `hw/hls/` | Vitis HLS çekirdeği + csim (FPGA); Faz 3 P3a/P3b csim GEÇTİ |
| `hw/akida/` | BrainChip Akida eşleme + telafi (QuantizeML + CNN2SNN) |
| `hw/iha_demo/` | İHA otonomi demosu (gerçek-zaman KPI) |

İki ayrı boru hattı bu config'i okur:

- **Hat A (C++/FPGA-CPU):** `nowacore.cpp` → `#ifdef TARGET_CPU / TARGET_FPGA`
- **Hat B (Akida):** `hw/akida/` → MetaTF (QuantizeML + CNN2SNN export)

*Mimari dürüstlük:* Akida yalnız ortak config'te yaşar, C++ tarafına sızmaz.

---

## 4. Depo yapısı

```
core.py                 # NeuronPool (O(1) nörogenez/apoptoz) + SynapseStore + Network
figstyle.py             # figür teması TEK KAYNAK (anlamsal palet, cwd-bağımsız, şeffaf PNG)
eprop.py / alif_eprop.py# LIF / ALIF e-prop (yerel öğrenme)
merge.py                # öğren + büyü + kararlı kal
continual.py            # GROW-PROTECT sürekli öğrenme
encoder.py              # duyusal kodlayıcılar (rate/latency/population/zscore_topk)
nowa_env.py             # ortam değişkeni köprüsü (NOWA_* <- eski XWX_*)
nowacore.cpp            # C++ e-prop çekirdeği (derleme: docs/BUILD_CPP.md)

demos/                  # gösterim script'leri
  bptt_compare.py       #   surrogate-gradient BPTT baseline
  homeostasis_demo.py   #   Dale yasası + sinaptik ölçekleme
  coding_compare.py     #   kodlama çalışması (oran vs gecikme vs popülasyon)
  online.py             #   her zaman açık akış döngüsü
  apoptosis_demo.py     #   büyüme + budama yaşam döngüsü
  cpp_bench.py          #   C++ çekirdek hız karşılaştırması
  demo.py / harder_task.py / mnist_continual.py

benchmarks/             # ölçüm script'leri (90+)
  snn_scaled.py         #   ölçekli SNN çekirdeği (iki-geçişli e-prop, CE/MSE)
  snn_gpu.py            #   backend-agnostik çekirdek (CuPy GPU / NumPy)
  spiking_ssm2.py       #   ssm2 taban öğrenici (SHD 0.774 / DVS 0.750)
  tests_equiv.py        #   gradyan özdeşlik testi
  test_locality_certificate.py / test_grow_er_isolation.py   # bit-düzeyi izolasyon
  test_bptt_gate.py     #   AST ile autodiff/backward() sızıntı taraması
  run_full_mnist.py / run_split_mnist.py / run_multiseed.py  # standart protokol
  energy.py             #   C2: ölçülmüş enerji (SynOps × pJ)
  run_openended.py      #   C3: MOAT — kendini-boyutlandırma vs sabit kapasite
  safa_style_baseline.py#   SAFA head-to-head
  shd_data.py / dvs_data.py / download_dvs.py                # veri yükleyiciler
  figdata.py            #   preprint figür verisi (BENCHMARKS.md'den izlenebilir tek kaynak)
  make_figures.py       #   preprint şekilleri → ../figures/ (figdata + figstyle)
  reproduce.py          #   konsolide CPU kapısı
  iha/                  #   İHA dikeyi (enerji bastırma, KPI kartı)

docs/
  make_diagrams.py      #   açıklayıcı mimari şemaları → ../figures/diag*.png (figstyle)

tests/                  # pytest birim testleri
  test_core.py / test_eprop.py / test_encoder.py
  test_merge.py / test_continual.py                          # manşet mekanizmalar
  test_import_smoke.py  #   her .py derleniyor mu + çekirdek import + env köprüsü

hw/                     # donanım hattı (yukarıda)
research/               # tekil araştırma notları + dürüst negatifler
data/                   # indirilen veri setleri (gitignore — repo'ya girmez)
figures/                # üretilen şekiller

BENCHMARKS.md           # tüm turların ham sonuç dosyası
CHANGELOG.md            # sürüm geçmişi
docs/ARCHITECTURE.md    # bu dosya
docs/EVIDENCE.md        # kanıt turları (okunabilir özet)
docs/PREPRINT_DRAFT.md  # mekanizma preprint taslağı
docs/BUILD_CPP.md       # C++ çekirdek derleme
docs/BACKLOG.md         # açık iş listesi
```

> İç strateji/plan notları (`GELISTIRME_PLANI_v*`, `DEVIR_*`, `YOL2_*`, handoff) public
> repo kapsamı dışındadır; yerelde tutulur.

---

## 5. Kalite kapıları

CI (Python 3.11 + 3.12) her push'ta şunları koşar:

| Kapı | Ne doğrular |
|---|---|
| `compileall` | TÜM `.py` dosyaları derleniyor (sessizce çürüyen script yok) |
| `ruff check` | Gerçek-hata kural seti: E9/F63/F7/F82/F401/F811/F841 |
| `pytest tests/` | 93 birim testi (core/eprop/encoder/merge/continual + import-smoke) |
| `nowa_env.py` | Ortam değişkeni köprüsü self-test |
| `core.py` | Omurga self-test (5 madde) |
| `tests_equiv.py` | İki-geçişli e-prop == referans (fark ~1e-16) |
| `test_locality_certificate.py` | Replay'siz yapısal izolasyon, bit-aynı |
| `test_grow_er_isolation.py` | grow+ER bit-izolasyonu (Adam momentum sızıntısı) |
| `test_ssm_bridge.py` | LIF ↔ diyagonal-SSM köprü özdeşlikleri |
| `test_bptt_gate.py` | Yerel-kural modüllerinde autodiff sızıntısı yok |
| smoke demos | `apoptosis_demo` / `homeostasis_demo` / `merge` |
| `ablation_matrix.py` | Canlı homeostaz Δ + kaynaklı mekanizma tablosu |
| `realtime_kpi.py` | Gecikme profili + O(1)/O(nnz) yapısal iddialar |
| `hardware_estimate.py` | Loihi 2 / Akida enerji+gecikme tahmini |
| `reproduce.py` | Konsolide CPU kapısı |

**Lint felsefesi:** `ruff.toml` stil değil *gerçek hata* arar. Bu depo bilimsel/kompakt
bir stil kullanır (tek satırda çok ifade, noktalı virgül, uzun satırlar) — bunlar kasıtlı.
Böylece **yeşil CI = "gerçekten bozuk bir şey yok"** anlamına gelir.
