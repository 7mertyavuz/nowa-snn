# LIF ↔ diagonal-SSM köprüsü — türetim ve sayısal kanıt

**Durum:** kanıtlı · **Test:** `benchmarks/test_ssm_bridge.py` (TÜMÜ PASS) · **Teşhis:**
`research/negative/bptt_diagnosis.py` (naif-BPTT neden çöker) · **Tasarım:** `docs/history/YOL2_SPIKING_SSM_TASARIM.md 2`

> Bu belge, NOW-A'in temel öğrenicisinin (spiking-SSM) matematiksel kalbini türetir ve sayısal
> özdeşliklerle doğrular. e-prop tarafındaki `tests_equiv.py`'nin (gradyan özdeşliği ~1e-16)
> spiking-SSM karşılığıdır: "neden diagonal-lineer state, neden bu yapı kararlı" sorusunun
> kurşungeçirmez cevabı — DD/preprint için.

---

## 1 · LIF zar potansiyeli **bir** 1-kutuplu diagonal SSM'dir

Bir LIF nöronun alt-eşik zar dinamiği (leak + integrasyon):
```
v_t = α·v_{t-1} + I_t ,      α = exp(-Δ/τ) ∈ (0,1)
```
Bu, tam olarak bir 1-boyutlu diagonal SSM state'idir:
```
h_t = a·h_{t-1} + x_t ,      a = α ,  x_t = I_t
```
**Özdeşlik yapı gereğidir** — parametre eşlemesi `a↔α`, `x↔I`. `test_ssm_bridge.py::T1` bunu
kanal-başı farklı τ ile sayısal doğrular: `max|Δ| = 0.0` (fp-kesin). Spike + reset bu lineer
recurrence'ın **dışında**, bir çıktı-nonlineritesidir:
```
s_t = H(v_t − ϑ) ,     reset: v_t ← v_t − s_t·ϑ   (4'te ele alınır)
```

**Sonuç:** "spiking membrane" ile "SSM state" aynı matematiksel nesnedir. Fark, LIF'in tek bir
τ'ya (skaler kutup) hapsolması; SSM'in kutbu **öğrenilebilir ve kanal-başı çoklu** yapmasıdır.

---

## 2 · Genelleme (S4D/S5 çizgisi): sürekli-zaman, çok-kutuplu, öğrenilebilir

Her kanala kendi sürekli-zaman kutbu ver:
```
sürekli:  h'(t) = λ·h(t) + u(t) ,   λ ∈ ℝ⁻   (ya da ℂ, Re λ < 0)
ayrık (ZOH):  h_t = a·h_{t-1} + b·u_t ,   a = exp(Δ·λ) ,   b = (a−1)/λ
çıktı:    y_t = c·h_t (+ d·u_t)
```
- `a = exp(Δλ)`, `Re λ < 0` → `a ∈ (0,1)` **her zaman** → yapısal olarak **kararlı**.
- Farklı λ'lar farklı zaman-ölçekleri → **çok-zaman-ölçekli bellek** (LIF tek-τ'suna üstünlük).
- Recurrence **diagonal** → kanallar bağımsız → gradyan kanallar-arası karışmaz, kötü-koşullanma yok.

### 2.1 · NOW-A'in parametrizasyonu (`ssm_core.py`)
Log-uzayda, kararlılığı garantili:
```
a = exp(−exp(ρ)) ,   ρ = log(−ln a)   öğrenilir
```
`exp(−exp(ρ))` daima `(0,1)` içinde → hiçbir ρ değeri kararlılığı bozamaz. `test_ssm_bridge.py::T4`
bunu ve çok-zaman-ölçekli init'i (a ∈ [0.5, 0.999] log-düzgün) doğrular.

### 2.2 · Ayrıklaştırma seçimi: neden `b = (1−a)` (ZOH-kesin `(a−1)/λ` değil)?
İki geçerli seçenek, farklı normalizasyon:

| seçim | b | birim-basamak kararlı-durum kazancı `b/(1−a)` |
|---|---|---|
| **ZOH-kesin** | `(a−1)/λ` | `−1/λ` (kanaldan kanala **değişir**) |
| **DC-normalize** (`spiking_ssm2`) | `1−a` | **1.0** (τ'dan bağımsız, tüm kanallar aynı) |

`spiking_ssm2` `b = (1−a)` kullanır (`YOL2_KALAN_PLAN.md`: "Fix: girdi norm b=(1−a)"). Gerekçe:
**DC-kazancı τ'dan bağımsız 1.0'a sabitler** → hızlı (küçük a) ve yavaş (a≈0.999) kanallar
girdiye **eşit ölçekte** yanıt verir; eğitim kararlılığı ve kanallar-arası karşılaştırılabilirlik.
`test_ssm_bridge.py::T3` her iki kazancı sayısal gösterir (ss_norm=1.0 her λ'da; ss_zoh=−1/λ değişken).

---

## 3 · Paralel/asosiyatif tarama — kesin ve kararlı gradyan

Lineer recurrence `h_t = a·h_{t-1} + x_t` bir **asosiyatif tarama** ile O(log T) derinlikte
hesaplanır (Hillis-Steele). Birleştirme operatörü:
```
(A_i, B_i) ∘ (A_j, B_j) = (A_i·A_j ,  A_j·B_i + B_j)
```
`ssm_core._scan_parallel` bunu uygular; `test_ssm_bridge.py::T2` sıralı referansla eşitliğini
doğrular (max-rel ≈ 2.4e-7). İki kazanç:
- **Hız:** T uzun dizide sıralı-adım darboğazını kırar (GPU'da büyük kazanç).
- **Gradyan:** lineer taramanın adjoint'i **kesin** (`g_t = dH_t + a·g_{t+1}`); `a<1` → **daima
  sönümlü, patlamaz.** Bu, naif-BPTT'nin `research/negative/bptt_diagnosis.py`'de ölçülen
  instabilitesinin (recurrent-W + hard reset → spektral yarıçap>1 rejiminde patlar, düşük kazançta
  söner) **yapısal panzehiridir.**

---

## 4 · Spike + reset — lineerliği koruyan üç seçenek

Reset saf lineerliği bozar. `YOL2_SPIKING_SSM_TASARIM.md 4.2`:
- **(A) soft/reset-yok** — spike sadece OKUMA (`s_t = H(h_t−ϑ)`), state akmaya devam eder →
  recurrence tam lineer → paralel-tarama + kesin gradyan. **NOW-A varsayılanı** (`spiking_ssm.py`, M1).
- **(B) refractory/decay-reset** — reset'i öğrenilmiş azalan terimle yaklaşıkla (SPikE-SSM) →
  hâlâ paralelleştirilebilir; "gerçek-LIF" konumlandırma. *(opsiyonel — Part 1/C2.)*
- **(C) kesin reset + chunked-BPTT** — son çare.

Seçenek (A) ile membrane lineer kalır; spike izi karar penceresinde biriktirilip lineer head'e
(CE) verilir. Enerji hesabı yine spike-tabanlı SynOps'tur (`energy_ssm2.py`).

---

## 5 · Yerellik spektrumuyla ilişki (E3'e köprü)

SSM tabanı **bilinçli olarak global gradyan** kullanır (paralel-tarama adjoint'i). Bu, yerellik
spektrumunun (`docs/locality_claim.md`, E3) global ucudur:
```
R-STDP (purist, pre/post + skaler ödül)  ↔  e-prop (yerel iz × global yön-taşıyan sinyal)  ↔  SSM/BPTT (global gradyan)
```
Dürüst çerçeve: **moat yapısal plastisitede (grow+apoptoz); öğrenici en iyi araçtır.** SSM'e geçince
"tam yerel" iddiası zayıflar — bunu inkâr etme, doğru konumlandır (yerellik notu).

---

## Özet — bir cümle
LIF zarı bir 1-kutuplu diagonal SSM'dir (`T1`, fp-kesin); onu çok-kutuplu, öğrenilebilir, kararlı
(`a=exp(−exp(ρ))∈(0,1)`, `T4`) ve paralel-taranabilir (`T2`) yapmak, naif-BPTT'nin çöküşünü
(`bptt_diagnosis.py`) yapısal olarak çözer — NOW-A temel öğrenicisinin matematiksel gerekçesi budur.
