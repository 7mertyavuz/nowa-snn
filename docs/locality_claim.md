# Yerellik iddiası — hassas çerçeve (E3)

**Durum:** kanıtlı · **Kaynak:** `docs/ssm_bridge.md 5` (spektrum), `research/negative/bptt_diagnosis.py`
(BPTT çöküşü, ölçülen) · **Figür:** `figures/fig_locality_spectrum.png` · **Üretici:**
`benchmarks/make_figures.py::fig_locality_spectrum`

> Bu belge tek bir yanlış-anlaşılmayı önlemek için var: NOW-A'in temel öğrenicisi (spiking-SSM)
> **"tam yerel, backprop yok"** DEĞİLDİR. Bu iddia planın erken direktiflerinde ima edilmişti;
> gerçek durum daha ince ve daha savunulabilir bir konumdur — aşağıda.

---

## 1 · Neden bu ayrım önemli

NOW-A'in **moat**'u (grow/apoptoz — yapısal plastisite, `test_locality_certificate.py` +
`test_grow_er_isolation.py` ile bit-düzeyinde sertifikalı) ve NOW-A'in **öğrenicisi** (spiking-SSM,
`ssm_core.py`/`spiking_ssm2.py`) FARKLI iddialar taşır:

- **Moat (yapısal plastisite): TAM YEREL.** Yeni bölge büyürken eski kanallara YAZILMAZ (bit-aynı
  sertifika); apoptoz hayalet-bağ bırakmaz. Bu iddia hiç zayıflatılmadı.
- **Öğrenici (spiking-SSM): BİLİNÇLİ OLARAK GLOBAL GRADYAN.** Paralel/asosiyatif tarama
  (`ssm_core._scan_parallel`) T adımın TAMAMI üzerinde kesin bir adjoint hesaplar
  (`test_ssm_bridge.py::T2`, sıralı-referansla max-rel ≈ 2.4e-7). Bu, "spike sadece komşu adıma
  bakar" anlamında yerel DEĞİLDİR.

Bu ikisini karıştırıp "her şey yerel" demek — DD/preprint'te over-claim olur ve ilk teknik
incelemede çürütülür. Doğru çerçeve bunu ayırır.

## 2 · Yerellik spektrumu (üç rejim)

```
   R-STDP  ←───────────────────  e-prop  ───────────────────→  SSM / BPTT
  (purist)                    (NOW-A: eprop.py)              (NOW-A: spiking_ssm2.py)
   uzayda-yerel                uzayda-yerel iz ×             uzayda-yerel PARAMETRE
   zamanda-yerel                zamanda-ONLINE                (diagonal, kanal-başı) ama
   (pre/post + skaler ödül)     × global-taşıyan tek-           zamanda GLOBAL adjoint
                                 geçiş sinyal (broadcast)        (paralel-tarama, tüm T)
```

| rejim | uzamsal yerellik | zamansal kapsam | NOW-A'te durum |
|---|---|---|---|
| **R-STDP** (literatür referansı) | pre/post sinaptik, tamamen yerel | anlık (bir sonraki ödüle kadar) | **uygulanmadı** — teorik alt-sınır, karşılaştırma noktası |
| **e-prop** (`eprop.py`, `alif_eprop.py`) | uygunluk izi `e_ji(t)=ψ_j(t)·z̄_i(t)` — sinaps-yerel, yalnız İLERİ zamanda birikir | öğrenme sinyali `L_j(t)=Σ_k B_jk·(y_k−y*_k)` — readout hatasının TEK GEÇİŞTE broadcast'i (zamanda geriye sarma YOK) | M1 kapısı geçildi; SHD tavanı ≈0.30 (aşıldı, bkz 3) |
| **SSM/BPTT** (`spiking_ssm2.py`, `ssm_core.py`) | recurrence diagonal → kanallar bağımsız (kanal-içi yerel parametre) | paralel-tarama adjoint'i **T'nin TAMAMINA** kesin şekilde yayılır (`g_t = dH_t + a·g_{t+1}`, `test_ssm_bridge.py::T2`) | taban öğrenici; SHD 0.774, DVS 0.750 |

**Doğru cümle (preprint'te kullanılacak):** *"BPTT'siz [e-prop için]; uzayda-yerel iz + zamanda-online;
global sinyal `W_outᵀ·err` tek geçişte broadcast edilir. Yol 2 (spiking-SSM) ise bilinçli olarak
global gradyan kullanır — recurrence diagonal (kanal-başı bağımsız, kötü-koşullanma yok) olduğu için
bu global gradyan HER ZAMAN kararlı ve ucuzdur (O(log T) paralel-tarama), ama 'yerel' değildir."*

**Yanlış cümle (KULLANMA):** *"NOW-A tamamen yerel kurallarla, backprop olmadan öğrenir."* — SSM
tabanı için doğru değil; e-prop tabanı için de "backprop yok" doğru ama "her şey anlık-yerel" değil
(öğrenme sinyali hâlâ global bir broadcast taşır).

## 3 · Neden SSM'in global gradyanı "ucuza" gelir (BPTT'nin çöküşünden farkı)

`research/negative/bptt_diagnosis.py` ölçümü (`figures/fig_bptt_gradient.png`, iki panel):

- **Naif-BPTT (recurrent-W + hard reset):** zamansal Jacobian `J_t = diag(a) + diag(ψ_t)·(W_recᵀ−ϑI)`
  — düşük `W_rec` kazancında (0.2) adjoint T=200'de `gain ≈ 10⁻¹²` mertebesinde SÖNÜYOR (erken adımlara
  kredi ulaşmıyor); yüksek kazançta (2.5, spektral yarıçap>1) PATLIYOR. Her iki rejimde de kontrolsüz.
- **Diagonal-SSM:** Jacobian tam `diag(a)`, `a=exp(−exp(ρ))∈(0,1)` HER ZAMAN — spektral yarıçap
  yapısal olarak <1. Adjoint monoton sönümlü VE sınırlı; çok-zaman-ölçekli kanallar (`a≈0.999`)
  T=200'de bile BPTT'den kat kat daha büyük "backward gain" tutar (uzun-kuyruk belleği kasıtlı).

**Sonuç:** SSM'in global gradyanı "backprop'un tüm dertlerini miras alan BPTT" değil — recurrence'ın
diagonal yapısı sayesinde kesin, kararlı VE O(log T) paralel hesaplanan bir global gradyandır. Bunu
"yerel" diye adlandırmak yanlış; ama "BPTT'nin kararsızlığını taşıyor" demek de yanlış. Spektrum
bu iki ekseni (yerellik vs kararlılık) ayırt eder.

## 4 · Yerellik SERTİFİKASI ile karışmasın

`test_locality_certificate.py` + `test_grow_er_isolation.py` (+ artık `test_ssm_bridge.py` CI'da,
bkz `E4b`) **yapısal izolasyonu** (grow/apoptoz eski kanallara dokunmuyor) doğrular — bu **moat**
iddiasıdır ve öğrenicinin gradyan-kapsamından (2 spektrumu) BAĞIMSIZDIR. Bir bölge SSM tabanıyla
(global-gradyan) eğitilirken bile, o gradyan yalnız **o bölgenin kendi kanal-dilimini** günceller
(`_freeze_old_momentum`, `n_frozen` parametresi) — "gradyan zamanda global" ile "gradyan kanallar
arasında sızmıyor" iki farklı, birbirini dışlamayan iddiadır.

## Özet — bir cümle

**Moat tam yerel (bit-sertifikalı); öğrenici (SSM) kasıtlı olarak global-ama-kararlı bir gradyan
kullanır (e-prop ise yerel-iz + tek-geçiş-broadcast) — ikisini "hepsi yerel" diye birleştirmek
over-claim'dir; doğru konumlandırma yukarıdaki spektrumdur.**
