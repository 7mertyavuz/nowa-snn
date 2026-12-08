import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
r"""
DVS128Gesture MOAT + class-IL (Gate A — DOĞRU arenada, GPU).

BENCHMARKS: e-prop DVS'de çalışıyor (birleşik ~0.53) ve genelliyor (SHD'nin aksine).
Artık asıl payoff: NOW-A'in moat'ını (runtime grow+apoptoz vs sabit kapasite) GERÇEK
event verisinde class-incremental ayarda göster — C3'ün (sentetik) gerçek-veri hali.

11 jest sınıfı → görevlere bölünür, sırayla öğrenilir (tek head, test'te görev etiketi
yok). Üç yöntem AYNI grow-freeze+ER korumasını kullanır; tek fark KAPASİTE TAHSİSİ:
  fixed_small  — görev-başı küçük sabit blok (önceden düşük tahmin)
  fixed_large  — görev-başı büyük sabit blok (SAFA sabit-omurga rejimi; israf)
  NOW-A_adaptive — yetersizlikle büyü + düşük-aktiviteyi buda (MOAT; etkin nöron raporlar)

Moat iddiası: adaptive, kapasiteyi önceden bilmeden fixed_large'ın doğruluğunu daha az
etkin nöronla yakalar/geçer; fixed_small çöker.

────────────────────────────────────────────────────────────────────────────────
EĞİTİM-BÜTÇESİ EŞLEŞMESİ (2026-07 düzeltmesi) — sentetik arenadaki confound'un
gerçek-veri hattındaki aynısı
────────────────────────────────────────────────────────────────────────────────
İlk sürümde `run_adaptive` büyüme döngüsünün HER turunda bir eğitim geçişi
yapıyordu (`while grown < GROW_CAP: grow(); train_pass(...[:200])`), `run_fixed`
ise sabit `epochs` geçiş. Yani bu deney de "kapasite tahsisi" farkını ölçtüğünü
iddia ederken fiilen "kapasite tahsisi + daha fazla epoch" ölçüyordu — tam olarak
`run_openended.py`'de bulunup düzeltilen hata. DVS null sonucu bile yanlış sebeple
çıkmış olabilirdi.

`run_openended.py`'nin deseni birebir taşındı:
  * `Budget`  — learn=True ile görülen ÖRNEK sayısı (replay dahil), görev başına
                ayrı tutulur. Tek tanım: `run_openended.Budget` import edilir.
  * `_learn()`/`_batch()` — TÜM eğitim çağrıları buradan geçer, böylece hiçbir
                yöntem sayılmayan gradyan adımı harcayamaz.
  * `run_fixed(..., task_budget=[...])` — görev i için tam olarak
                `task_budget[i]` gradyan adımı (adaptive'inki verilir) →
                tek değişken kapasite tahsisi kalır.
  * `run_fixed(..., prune=True)` — `fixed_prune` AYRIŞTIRMA kontrolü: adaptive'in
                büyüttüğü toplam kapasiteyi ÜNİFORM açıp AYNI apoptoz kuralını
                uygular. Adaptive iki şeyi birden yapar — (a) talep-güdümlü
                non-üniform tahsis, (b) büyüt-sonra-buda. prune=True yalnız (b)'yi
                sabit tahsise verir; kalan fark (a)'ya atfedilebilir.

`task_budget=None` LEGACY yoldur (sabit epochs) ve tarihsel karşılaştırma için
korunur; bilimsel olarak geçersizdir.

────────────────────────────────────────────────────────────────────────────────
J1/J2 (2026-07-26) — ARAMA MALİYETİ ≠ TAHSİS KALİTESİ
────────────────────────────────────────────────────────────────────────────────
Sabit bütçe (`--fixed-budget`) altında eşit-bütçe kıyası İKİ soruyu birbirine
karıştırır, çünkü adaptive bütçesinin bir kısmını mimariyi ARAMAYA harcar
(blok başına `GROW_PASSES` pass, göreve göre 8 bloğa kadar), `fixed_*` ise
bütçesinin %100'ünü NİHAİ mimariyi eğitmeye harcar:

  (a) DAĞITIM sorusu  — eşit toplam hesapta self-sizing değer mi?  → I1 bunu ölçtü.
  (b) MEKANİZMA sorusu — self-sizing'in BULDUĞU tahsis iyi mi?      → bunu ölçmüyordu.

  * `run_fixed(..., blocks=[...])` — `fixed_discovered` kontrolü (J1): adaptive'in
                aynı tohumda BULDUĞU görev-başı blok dağılımı BAŞTAN verilir.
                Arama YOK → bütçenin %100'ü eğitime gider; apoptoz `fixed_prune`
                ile birebir aynıdır. `fixed_prune` (üniform) ile arasındaki fark
                yalnız TAHSİSİN DAĞILIMIDIR → (b) sorusunu izole eder.
  * `run_adaptive` dönüş `info` sözlüğü (J2) — `blocks` (bulunan dağılım) ve
                bütçenin `search`/`train` ayrımı. Çıktıda tek satır:
                `arama=X (%p) | eğitim=Y (%q) | toplam=N`. Amortisman argümanının
                (NAS-benzeri tek seferlik masraf) sayısal temeli budur.

Kullanım (her shell'de aynı — PowerShell dahil; bkz. engineering methodology contract "Windows/PowerShell notu"):
    python run_dvs_moat.py                                    # ds=8 (512 kanal), tüm yöntemler
    python run_dvs_moat.py 8 4                                # <ds> <epoch> (pozisyonel, korunur)
    python run_dvs_moat.py --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau
    python run_dvs_moat.py synthetic 8 2 --gpu 0             # numpy-fallback betik testi
    python run_dvs_moat.py --model ssm2 --gpu 1 --verbose-train   # L2 teşhis çıktısı
Argüman env-var'ı EZER (öncelik: CLI > env > varsayılan). `--out X.log` → UTF-8 log.

`--verbose-train` (L2, 2026-07-27): görev başına HER yöntem için train/test ACC,
budanan nöron, apoptoz aktivite dağılımı ve NaN/inf sayısı. Tek-koşum teşhisleri için.
BÜTÇE- ve RNG-NÖTR olduğu `tests/test_verbose_train.py` ile çivilenir — bir teşhis modu
ölçtüğü şeyi değiştirmemelidir (ampirik: `l2_seed4_diag.log` K1a'nın tohum-4 sayılarını
birebir üretti).
"""
import os
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'ı — engineering methodology contract tuzak #7; Δ/✓/⚠ basar)

# --- Shell-bağımsız CLI (G1): argüman env-var'ı EZER; HEAVY import'lardan ÖNCE ---
# Modül sabitleri (_MODEL, _Net, GROW_MODE) ve snn_gpu backend seçimi (NOWA_GPU),
# dvs_data.DVS_DIR import ANINDA env okur; bu yüzden CLI→env eşlemesi burada,
# ağır import'lardan ve sabit bloğundan ÖNCE yapılır. Yalnız script olarak
# koşulunca; import edilince (run_moat_multiseed) çağıran zaten env'i set etmiştir.
_CLI = None
if __name__ == "__main__":
    import argparse as _ap
    from moat_cli import add_moat_args, apply_env
    _p = _ap.ArgumentParser(description="DVS128 moat (tek koşum)")
    _p.add_argument("pos", nargs="*", help="[synthetic] [ds] [epochs] [seed]")
    add_moat_args(_p)
    _CLI = _p.parse_args(sys.argv[1:])
    apply_env(_CLI)                        # CLI → os.environ (öncelik: CLI > env > varsayılan)

import numpy as np

from run_openended import Budget          # tek bütçe-muhasebesi tanımı (bkz. başlık)
from snn_gpu import backend_name, to_np
# NOWA_MODEL=ssm2 → çok-blok spiking-SSM tabanı (Yol 2 M4: moat güçlü taban üstünde);
# yoksa e-prop (ScaledSNNGPU). ssm2 yoğun-girdi kararlılığı için lr≤1e-3 (bkz. BENCHMARKS M2).
_MODEL = os.environ.get("NOWA_MODEL", "eprop")
if _MODEL == "ssm2":
    from spiking_ssm2 import SpikingSSM2 as _Net
    _MODEL_LR = float(os.environ.get("NOWA_LR", "1e-3"))
else:
    from snn_gpu import ScaledSNNGPU as _Net
    _MODEL_LR = float(os.environ.get("NOWA_LR", "3e-3"))
_MODEL_GAIN = float(os.environ.get("NOWA_GAIN", "1.0"))
# yeni-nöron ölü-doğumu eşiğe duyarlı (thr=1.0 → ~%47 ölü; 0.5 → ~%31). moat rescue.
_MODEL_THR = float(os.environ.get("NOWA_THR", "1.0" if _MODEL=="ssm2" else "0.6"))

F = np.float32
N_CLASSES = 11
NB = 100
SENSOR = 128
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9, 10)]     # 5 görev (son 3 sınıf)
BUF_CAP = 400
BATCH = 64
GROW_BLOCK, GROW_CAP, GROW_ACC = 16, int(os.environ.get('NOWA_GROW_CAP', '128')), 0.90

# --- BÜYÜME DURDURMA KRİTERİ -------------------------------------------------
# "acc"     : mutlak eşik — train_acc ≥ GROW_ACC olunca dur (özgün davranış).
# "plateau" : göreli — blok eklemek PLATEAU_MIN_GAIN kadar iyileştirmiyorsa dur.
#
# NEDEN GEREKLİ (6 tohumlu DVS koşumunun teşhisi, `dvs_moat_matched.log`):
# GROW_ACC = 0.90 mutlak bir hedeftir, ama bu kurulumda ulaşılabilir en iyi test
# doğruluğu ~0.42'dir. Sonuç: kriter son görevlerde HİÇ tetiklenmedi ve altı
# tohumun altısında da büyüme tavana (128) çarptı:
#     [96, 112,  32, 128, 128]  → 0.394      [80, 128,  16, 128, 128] → 0.284
#     [112, 128,  32, 128, 128] → 0.436      [96,  48, 112, 128, 128] → 0.390
#     [96, 128, 112, 128, 128]  → 0.386      [112,  32, 128, 128, 128] → 0.261
# Yani "talep-güdümlü büyüme" fiilen "tavana kadar büyü"ye dejenere oluyor —
# düzensiz ve tohuma bağımlı bir aşırı-provizyon. `fixed_prune`'un ÜNİFORM
# aşırı-provizyonu tam da bu düzensizliği ortadan kaldırdığı için daha kararlı
# (std 0.017 vs adaptive 0.063) ve daha iyi (Δ = −0.052, CI 0'ı dışlıyor).
#
# Mutlak eşik yalnız o doğruluğun ERİŞİLEBİLİR olduğu görevlerde anlamlıdır.
# Plato kriteri bu varsayımı kaldırır: "artık iyileşmiyorsa dur" her zorlukta çalışır.
GROW_MODE = os.environ.get("NOWA_GROW_MODE", "acc")        # "acc" | "plateau"
PLATEAU_MIN_GAIN = float(os.environ.get("NOWA_PLATEAU_GAIN", "0.02"))
PLATEAU_PATIENCE = int(os.environ.get("NOWA_PLATEAU_PATIENCE", "2"))
# --- H1b: BÜYÜME SİNYALİ ONARIMI (teşhis: growth_signal_diag.log) -------------
# Büyüme kararı, yeni blok eklendikten sonra YALNIZ 1 pass eğitimin ardından
# okunuyordu → yarı-eğitilmiş ağın anlık görüntüsü; ardışık okumalar ~0.6 salınıyor.
# Teşhis (H1a): (b) ölçüm deterministik (std=0), (c) öğrenme kararsız değil — SABİT
# mimaride sinyal biriken eğitimle oturuyor (geç |Δ|=0.007). Sebep (a): 1-pass
# okuma YAKINSAMAMIŞ bloğu yansıtıyor. ONARIM: blok başına GROW_PASSES eğitim pass'i,
# okuma yakınsamış bloğu yansıtsın. ⚠ Bu bütçeyi ARTIRIR (2026-07 confound ailesi);
# fixed_* baseline'lar adaptive'in GÖREV-BAŞI bütçesini (task_budget=) aldığı için
# tablo bozulmaz — ama bütçe yayılımı (≤1.05) HER koşumda doğrulanmalı.
GROW_PASSES = int(os.environ.get("NOWA_GROW_PASSES", "3"))
# H1b ek: geç/zor görevlerde artık salınım REPLAY-karışımından geliyor (K pass onu
# çözmedi — teşhis: h1b_validate.log task2-4 hâlâ ~0.4 std). Karar sinyalini EMA ile
# yumuşat (bütçe-nötr): ta_s = β·ta_s + (1−β)·ta. β=0 kapalı (ham okuma). Karar bu
# yumuşatılmış sinyalle alınır; ham iz de raporlanır (dürüstlük).
GROW_SMOOTH = float(os.environ.get("NOWA_GROW_SMOOTH", "0.5"))
# I1: SABİT MUTLAK BÜTÇE. >0 ise her yönteme (adaptive dahil) tam olarak
# FIXED_BUDGET // len(TASKS) gradyan adımı/görev verilir → koşumlar-ARASI bütçe
# farkı (acc ~48k vs plateau ~45k) kalkar, "plato mu bütçe mi?" ayrışır. 0=kapalı.
FIXED_BUDGET = int(os.environ.get("NOWA_FIXED_BUDGET", "0"))
# --- O2 (2026-07-27): ARAMA TAKVİMİ — arama payını düşürme stratejileri ----------
# J2 ölçtü: adaptive bütçesinin %69,8'i mimariyi ARARKEN gidiyor (blok başına
# GROW_PASSES eğitim geçişi × göreve göre 8 karar okumasına kadar). Arama payı
# SAYIMla elde edilir → arena gürültüsünden bağımsız birincil metriktir (M1/M2).
# Stratejiler yalnız KARAR OKUMASI sayısını değiştirir; bütçe, apoptoz, plato
# ölçütü, EMA ve GROW_PASSES aynı kalır → tek değişken arama takvimidir.
SEARCH_STRATEGY = os.environ.get("NOWA_SEARCH_STRATEGY", "baseline")
COARSE_BLOCK = int(os.environ.get("NOWA_COARSE_BLOCK", "64"))   # S1/S3+S1 kaba adım
# --- P2 (2026-07-28): KÖR TAKVİM — büyüme var, KARAR yok -------------------------
# O turu rahatsız edici bir gözlem bıraktı: daha AZ arama → daha KÜÇÜK ağ → daha İYİ
# sonuç. Bu, "self-sizing doğru boyutu buluyor" hikâyesini zayıflatır. Ayıran kontrol:
# aynı büyüme takvimini KARAR ALMADAN koş. `s5_blind_*` plato/eşik ölçütünü HİÇ
# çağırmaz; görev-başı kapasite ÖNCEDEN sabittir → karar okuması sayısı = 0.
#   NOWA_BLIND_BLOCKS="80,112,64,48,48"  → s5_blind_fixed (tüm tohumlarda AYNI takvim)
#   NOWA_BLIND_FROM=o2_s4_pass1.jsonl    → s5_blind_matched (tohumun s4'te BULDUĞU takvim)
BLIND_BLOCKS = os.environ.get("NOWA_BLIND_BLOCKS", "")
BLIND_FROM = os.environ.get("NOWA_BLIND_FROM", "")
PRUNE_THR = float(os.environ.get('NOWA_PRUNE_THR', '0.15'))  # apoptoz eşiği (·max)
# R2 (2026-07-28) BUDAMA KRİTERİ — literatür konumlandırmasının ayıran kontrolü.
# `docs/LITERATUR_KONUM.md`: "kademeli takvim + budama" fikri gradual-pruning hattının
# (Zhu & Gupta 2017) bilinen pratiğidir; NOW-A'in tek aday farkı KRİTERdir — onlar
# ağırlık MAGNİTÜDÜ, biz nöron AKTİVİTESİ (spike oranı) kullanıyoruz. Ayıran kontrol:
# AYNI kör takvim, AYNI eşik kuralı, AYNI bütçe/havuz — tek değişen skor.
#   act  = mean feature (mevcut davranış, TÜM geçmiş sayılar bu modda)
#   mag  = kanalın gelen-ağırlık L1 normu, bloklar üzerinden toplanmış
#          (Li ve ark. 2017 filtre-budama kriterinin bu mimariye uyarlaması),
#          AYNI eşik kuralıyla: `score < PRUNE_THR × max(score)`
#   magk = SAYI-EŞLEŞMELİ magnitüd: aktivite kuralının budayacağı KADAR nöronu
#          buda, ama EN DÜŞÜK MAGNİTÜDLÜ olanları seç.
# ⚠ NEDEN İKİ MAGNİTÜD MODU VAR. Eşik kuralı (0.15×max) AKTİVİTE için ayarlandı —
# DVS'de aktivite ağır-kuyrukludur (çok nöron ~0), magnitüd ise init dağılımından
# gelir ve çok daha düz olabilir. Kural aynen uygulanırsa `mag` kolu HİÇ budamayıp
# fiilen `no_prune`a dejenere olabilir; o zaman ölçtüğümüz şey "kriter farkı" değil
# "budama var/yok" olur. `magk` bu confound'u kaldırır: kapasite birebir aynı kalır,
# tek değişen HANGİ nöronun budandığıdır. İkisi de raporlanır (md. 2: eşitlenemeyen
# kalem açıkça yazılır).
PRUNE_CRIT = os.environ.get("NOWA_PRUNE_CRIT", "act")
if PRUNE_CRIT not in ("act", "mag", "magk"):
    raise ValueError(f"NOWA_PRUNE_CRIT act|mag|magk olmalı, alınan: {PRUNE_CRIT!r}")
# R2b: magnitüd skorunun SPEC EKSENİ — hangi fan-in satırları sayılsın?
#   all  = tüm kanallar (varsayılan; R2 turu 1 bu modda koşuldu)
#   live = yalnız BUDANMAMIŞ kanallar
# ⚠ NEDEN AYRI BİR EKSEN VE NEDEN İKİSİ DE MEŞRU. Budanmış kanal d'nin ÇIKIŞI
# sıfırdır (`prune` W_in[:,d]=0 yapar) → "ölü satır sayılmasın" doğal görünür. AMA
# blok i≥1'in girişinde LayerNorm var: sıfır bir kanal LN'den (0−μ)/σ·g+b ile
# SIFIR OLMAYAN sabit bir sinyal olarak çıkar. Yani ölü satırlar gerçekten bir
# sabit-bias yolu taşır ve `all` da savunulabilir. İkisi de meşru olduğu için
# seçim BİR SPEC KARARIDIR ve sonucun ona dayanıklılığı ÖLÇÜLMELİDİR (M2'nin
# protokol-bağımlılık dersi: aynı veri iki meşru spec'te farklı sonuç veriyorsa
# doğru rapor "ölçülemiyor"dur, iki spec'ten birini seçmek değil).
MAG_ROWS = os.environ.get("NOWA_MAG_ROWS", "all")
if MAG_ROWS not in ("all", "live"):
    raise ValueError(f"NOWA_MAG_ROWS all|live olmalı, alınan: {MAG_ROWS!r}")
# R2 ÖLÇÜM: iki kriterin SEÇTİĞİ kümeler ne kadar örtüşüyor? Bu bir SAYIMdır → arena
# çözünürlüğünden (M1) bağımsız, birincil metrik odur. Her budama noktasında
# (kol, görev) başına bir kayıt biriktirilir; `run_*` bunu okuyup sıfırlar.
# ⚠ BÜTÇE- ve RNG-NÖTR: yalnız ağırlık okur ve `features` zaten çağrılıyor
# (`_learn` dışında hiçbir şey bütçe saymaz, `rng` yalnız `grow()`'da kullanılır)
# → `act` kolu R2 öncesi sayıları BİREBİR üretir (kapı: tests/test_prune_crit.py).
PRUNE_OVERLAP = []
ALPHA = 1.5
# L2 (2026-07-27) TEŞHİS MODU. Görev başına HER yöntem için train/test ACC, apoptoz
# aktivite dağılımı ve ağırlıklarda NaN/inf sayısı bastırır. Tek-koşum teşhisleri için
# (ör. K1a tohum 4'te `fixed_prune` 0.155'e çöküyor: hangi görevde, hangi mekanizma?).
# ⚠ BÜTÇE-NÖTR: tüm ek okumalar `learn=False` (yalnız `_learn` sayar) ve `SpikingSSM2.rng`
# sadece `grow()`'da kullanıldığı için model RNG akışı da kaymaz → verbose koşum
# verbose-olmayanla BİREBİR aynı sayıları üretir (kapı: tests/test_verbose_train.py).
VERBOSE_TRAIN = os.environ.get("NOWA_VERBOSE_TRAIN", "0") == "1"


def onehot(y, C):
    t = np.zeros((len(y), C), dtype=F)
    t[np.arange(len(y)), y] = 1.0
    return t


class Reservoir:
    def __init__(self, cap, seed=0):
        self.cap = cap; self.X = []; self.y = []
        self.rng = np.random.default_rng(seed); self.seen = 0

    def add(self, X, y):
        for i in range(len(X)):
            self.seen += 1
            if len(self.X) < self.cap:
                self.X.append(X[i]); self.y.append(int(y[i]))
            else:
                j = self.rng.integers(0, self.seen)
                if j < self.cap:
                    self.X[j] = X[i]; self.y[j] = int(y[i])

    def sample(self, k):
        if not self.X:
            return None, None
        idx = self.rng.integers(0, len(self.X), k)
        return np.stack([self.X[i] for i in idx]), np.array([self.y[i] for i in idx])


def load(ds, synthetic):
    from dvs_data import events_to_tensor, load_dvs, make_synthetic_dvs
    if synthetic:
        etr, ytr = make_synthetic_dvs(n_per_class=30, ds=ds, seed=0)
        ete, yte = make_synthetic_dvs(n_per_class=10, ds=ds, seed=9)
        Xtr = np.stack([events_to_tensor(e, NB, ds) for e in etr])
        Xte = np.stack([events_to_tensor(e, NB, ds) for e in ete])
        return Xtr, ytr, Xte, yte
    return load_dvs(nb_steps=NB, ds=ds)


def make_net(n_in, cap, seed, lr=None):
    return _Net(n_in, N_CLASSES, capacity=cap, seed=seed,
                lr=_MODEL_LR if lr is None else lr, w_in_gain=_MODEL_GAIN, thr=_MODEL_THR)


def eval_acc(net, dm, X, y, bs=256):
    if len(X) == 0:
        return 0.0
    h = 0
    for i in range(0, len(X), bs):
        a, _ = net.run(X[i:i + bs], onehot(y[i:i + bs], N_CLASSES), dm, learn=False)
        h += a * len(X[i:i + bs])
    return h / len(X)


def eval_all(net, dm, Xte, yte):
    per = {}
    for c in TASKS:
        m = np.isin(yte, c)
        per[str(c)] = eval_acc(net, dm, Xte[m], yte[m]) if m.any() else 0.0
    return eval_acc(net, dm, Xte, yte), per


def task_ex(X, y, classes):
    m = np.isin(y, classes)
    return X[m], y[m]


def _batch(X, y, order, i, buf):
    """Bir mini-batch + replay karışımı hazırla."""
    xb, yb = X[order[i:i + BATCH]], y[order[i:i + BATCH]]
    rx, ry = buf.sample(len(xb))
    if rx is not None:
        xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
    return xb, yb


def _learn(net, xb, yb, dm, nf, budget):
    """Tek öğrenme adımı + muhasebe. TÜM eğitim çağrıları buradan geçmeli ki
    hiçbir yöntem sayılmayan gradyan adımı harcayamasın."""
    net.run(xb, onehot(yb, N_CLASSES), dm, learn=True, n_frozen=nf, loss="ce")
    budget.add(len(xb))


def _nonfinite(net):
    """Ağırlıklarda NaN/inf sayısı — L2 teşhisi: çöküş sayısal taşmadan mı geliyor?
    (Kullanılmayan havuz sütunları sıfırdır, sonuca karışmaz.)"""
    bad = 0
    for blk in net.blocks:
        for k in ("W_in", "rho", "ln_g", "ln_b"):
            if k in blk:
                bad += int(np.count_nonzero(~np.isfinite(to_np(blk[k]))))
    for h in net.heads:
        bad += int(np.count_nonzero(~np.isfinite(to_np(h))))
    return bad


def _neuron_magnitude(net, lo, hi):
    """R2: [lo, hi) kanallarının MAGNİTÜD skoru — kanalın GELEN ağırlıklarının L1
    normu, tüm bloklar üzerinden toplanmış.

    Gerekçe (`docs/LITERATUR_KONUM.md`, Aile 1+5): yapısal budamanın standart
    kriteri filtrenin gelen-ağırlık normudur (Li ve ark. 2017); `SpikingSSM2`'de
    kanal j'nin blok i'deki gelen ağırlıkları `W_in[:m_eff, j]`'dir ve `m_eff`
    forward'daki ile AYNI seçilir (blok 0 → n_in, i>0 → net.n) — havuzun
    kullanılmayan sütunları (sıfır) skora karışmasın diye.

    `MAG_ROWS` (R2b) hangi satırların sayılacağını seçer: `all` (varsayılan) ya da
    `live` (budanmış kanalların satırları hariç). Gerekçe ve neden ikisinin de meşru
    olduğu: `MAG_ROWS` tanımının başındaki not.

    ⚠ Yalnız ağırlık OKUR: bütçe saymaz, RNG ilerletmez."""
    n = net.n
    mag = np.zeros(max(0, hi - lo), dtype=np.float64)
    if hi <= lo:
        return mag
    live = None
    if MAG_ROWS == "live" and n:
        # Budanmış kanal: `prune()` TÜM bloklarda sütununu sıfırlar → blok 0'ın
        # sütunu tamamen sıfırsa kanal ölüdür. (Yeni büyütülen kanal init'ten
        # dolayı sıfır değildir, o yüzden bu ayrım güvenli.)
        col0 = to_np(net.blocks[0]["W_in"][:net.n_in, :n])
        live = np.abs(col0).sum(axis=0) > 0
    for i, blk in enumerate(net.blocks):
        m_eff = net.n_in if i == 0 else n
        W = to_np(blk["W_in"][:m_eff, lo:hi])
        if i > 0 and live is not None:
            W = W[live[:m_eff]]
        mag += np.abs(W).sum(axis=0)
    return mag


def _thr_select(score, lo):
    """Ortak eşik kuralı: `score < PRUNE_THR × max(score)`. İki kriter de BUNU
    kullanır → aralarındaki tek fark SKOR olur (kural değil)."""
    mx = float(score.max()) if len(score) else 0.0
    dead = (lo + np.where(score < PRUNE_THR * mx)[0]).tolist() if mx > 0 else []
    return dead, mx


def _prune_block(net, X, dm, lo, hi, label=None):
    """Apoptoz: [lo, hi) bloğunda en yüksek skorlu nörona GÖRE düşük skorluları
    buda (score < PRUNE_THR × max). DVS'de çok nöron sessiz olduğu için
    medyan-eşik çöküyordu, o yüzden max-referanslı eşik.

    Skor `PRUNE_CRIT` ile seçilir (R2): `act` = ortalama feature (AKTİVİTE,
    varsayılan ve tüm geçmiş sayıların modu) · `mag` = gelen-ağırlık L1 normu.
    Eşik KURALI ikisinde de aynıdır.

    run_adaptive ve run_fixed(prune=True) BİREBİR bu kuralı kullanır — ayrıştırma
    kontrolünün geçerli olması için budama kuralının aynı olması şart.
    Döndürür: budanan nöron sayısı.

    R2 ÖLÇÜMÜ (her zaman, kriterden bağımsız): iki skorun seçtiği kümelerin
    BOY-EŞLEŞMELİ örtüşmesi `PRUNE_OVERLAP`'a yazılır. Boy eşleşmesi şart —
    aksi halde farklı büyüklükteki iki küme kıyaslanır ve örtüşme oranı yalnız
    boy farkını yansıtır. k = |act-seçimi| alınır, magnitüdün EN DÜŞÜK k tanesi
    karşı küme sayılır → örtüşme doğrudan Jaccard'dır.

    L2: `VERBOSE_TRAIN` + `label` ile skor DAĞILIMI da basılır. Eşik max-referanslı
    olduğu için dejenerasyonun iki yolu vardır ve ikisi de buradan okunur:
    (a) max ≈ 0 → tüm blok sessiz, `dead` boş kalır (hiç budama) ya da anlamsızlaşır;
    (b) tek nöron çok baskın → eşik yükselir, sağlıklı nöronlar da budanır."""
    act = to_np(net.features(X[:min(300, len(X))], dm).mean(0))[lo:hi]
    mag = _neuron_magnitude(net, lo, hi)
    dead_a, mx_a = _thr_select(act, lo)
    dead_m, mx_m = _thr_select(mag, lo)
    # --- R2 sayımı: boy-eşleşmeli örtüşme (bütçe-nötr, yalnız aritmetik) --------
    k = len(dead_a)
    dead_mk = (lo + np.argsort(mag, kind="stable")[:k]).tolist() if (len(act) and k) else []
    inter = len(set(dead_mk) & set(dead_a))
    PRUNE_OVERLAP.append({"arm": label, "n": int(hi - lo), "k_act": k,
                          "k_mag": len(dead_m), "overlap_k": int(inter)})
    dead, mx, na = {"act": (dead_a, mx_a, act), "mag": (dead_m, mx_m, mag),
                    "magk": (dead_mk, mx_m, mag)}[PRUNE_CRIT]
    if VERBOSE_TRAIN and label is not None and len(na):
        print(f"      [{label}] apoptoz blok[{lo}:{hi}] skor({PRUNE_CRIT}): max={mx:.4g} "
              f"medyan={float(np.median(na)):.4g} ort={float(na.mean()):.4g} "
              f"sıfır=%{100.0 * float((na <= 0).mean()):.0f} eşik={PRUNE_THR * mx:.4g} "
              f"→ budandı={len(dead)}/{len(na)} "
              f"(act {k} / mag {len(dead_m)}, boy-eşleşmeli örtüşme {inter}/{max(1, k)})",
              flush=True)
    net.prune(dead)
    return len(dead)


def _task_diag(net, dm, X, y, Xte, yte, ti, c, label, blk, spent, n_dead, eff):
    """L2 teşhis satırı — görev sonunda tek yöntem için durum fotoğrafı.
    train ACC (bu görev), test ACC (bu görev) ve test ACC (GÖRÜLEN tüm sınıflar:
    class-IL'de raporlanan büyüklük). Hepsi `learn=False` → bütçe-nötr."""
    seen = [k for cc in TASKS[:ti + 1] for k in cc]
    Xs, ys = task_ex(Xte, yte, seen)
    Xc, yc = task_ex(Xte, yte, c)
    print(f"    [{label}] task{ti} blk={blk} n={net.n} etkin={eff} "
          f"train={eval_acc(net, dm, X, y):.3f} test(bu görev)={eval_acc(net, dm, Xc, yc):.3f} "
          f"test(görülen)={eval_acc(net, dm, Xs, ys):.3f} budandı={n_dead} "
          f"bütçe={spent} nan/inf={_nonfinite(net)}", flush=True)


SEARCH_STRATEGIES = ("baseline", "s1_coarse", "s2_exp", "s3_warm", "s3_s1",
                     "s5_blind_matched", "s5_blind_fixed")
BLIND_STRATEGIES = ("s5_blind_matched", "s5_blind_fixed")


def parse_blocks(text, n_tasks, cap, what):
    """'80,112,64,48,48' → [80,112,64,48,48]. Doğrulama LOUD: yanlış uzunluk ya da
    tavan aşımı sessizce farklı bir deney koşturur."""
    try:
        v = [int(x) for x in str(text).replace(" ", "").split(",") if x != ""]
    except ValueError:
        raise ValueError(f"{what}: tam sayı listesi bekleniyordu, alınan: {text!r}")
    if len(v) != n_tasks:
        raise ValueError(f"{what}: {n_tasks} görev var ama {len(v)} blok verildi: {v}")
    if any(x < 0 or x > cap for x in v):
        raise ValueError(f"{what}: her blok 0..{cap} aralığında olmalı (GROW_CAP), alınan: {v}")
    return v


def blind_blocks_for(seed):
    """P2 — bu tohumda kullanılacak KÖR takvim (görev-başı kapasite listesi).

    `s5_blind_fixed`   : `NOWA_BLIND_BLOCKS` — TÜM tohumlarda aynı liste. "Tohuma
                         uyarlanma değerli mi?" sorusunu ölçer.
    `s5_blind_matched` : `NOWA_BLIND_FROM` JSONL'inde AYNI tohumun `discovered_blocks`
                         kaydı. "Karar mı değerli, yoksa sonuç mimari mi?" sorusunu
                         ölçer. ⚠ Kaynak koşum aynı konfigürasyonda olmalı.
    Kör olmayan stratejilerde None döner (davranış birebir korunur)."""
    if SEARCH_STRATEGY not in BLIND_STRATEGIES:
        return None
    if SEARCH_STRATEGY == "s5_blind_fixed":
        if not BLIND_BLOCKS:
            raise ValueError("s5_blind_fixed için --blind-blocks (NOWA_BLIND_BLOCKS) zorunlu")
        return parse_blocks(BLIND_BLOCKS, len(TASKS), GROW_CAP, "NOWA_BLIND_BLOCKS")
    if not BLIND_FROM:
        raise ValueError("s5_blind_matched için --blind-from (NOWA_BLIND_FROM) zorunlu")
    import json
    hit = None
    with open(BLIND_FROM, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if int(r.get("seed", -1)) == int(seed):
                hit = r
    if hit is None:
        raise ValueError(f"s5_blind_matched: {BLIND_FROM} içinde tohum {seed} yok")
    return parse_blocks(",".join(str(b) for b in hit["discovered_blocks"]),
                        len(TASKS), GROW_CAP, f"{BLIND_FROM}[seed={seed}]")


class SearchPlan:
    """O2 — büyüme döngüsünün ADIM TAKVİMİ. SAF (model/veri bilmez) →
    `tests/test_search_strategy.py` birim test eder.

    Arama maliyeti = (karar okuması sayısı) × `GROW_PASSES` × (pass maliyeti).
    `GROW_PASSES` ve pass maliyeti sabit tutulur; stratejiler yalnız **okuma
    sayısını** düşürür. Durdurma ölçütü (plato + EMA) ve apoptoz DEĞİŞMEZ.

      baseline  — sabit `block` (=16) adım. Tavana kadar ≤8 okuma. (Mevcut davranış;
                  bit-eş korunur → geçmiş sayılar aynı komutla üretilebilir.)
      s1_coarse — kaba adım `COARSE_BLOCK` (=64); plato tetiklenirse BİR KEZ ince
                  faza (16) inilir ve plato sayacı sıfırlanır.
                  ⚠ Bu arenada (cap=128, kaba=64) kaba faz 2 okumada tavana ulaşır →
                  ince faz pratikte hiç koşmaz ve strateji "tavana kadar büyü"ye
                  DEJENERE olur. Bu bir kusur değil ölçülen bir olgudur: ucuz arama
                  erken-durma yeteneğini kaybeder (O2 tablosunda raporlanır).
      s2_exp    — adım ikiye katlanır: 16, 32, 64, … → O(log n) okuma.
                  ⚠ "İkili aramanın" AŞAĞI yönü UYGULANAMAZ: runtime kapasite
                  MONOTONdur (`SpikingSSM2.prune` kanalı susturur ama slotu geri
                  vermez ve `grown` muhasebesini bozar). Bu yüzden yalnız üstel
                  tarama yarısı gerçeklenir; sınır açıkça raporlanır.
      s3_warm   — SICAK BAŞLANGIÇ: görev *t*, görev *t−1*'in bulduğu kapasiteye
                  TEK HAMLEDE ve OKUMASIZ sıçrar, sonra normal 16'lık döngü.
                  Görev 0 normal koşar → arama masrafı ilk görevde bir kez ödenir
                  (amortisman argümanının sınanması, O4).
                  ⚠ Bulunan kapasite MONOTON artar (t için ≥ t−1) → aşırı-provizyon
                  riski; "bulunan kapasite" sütunu tabloda yan yana durmalıdır.
      s3_s1     — sıcak sıçrama + kalanı kaba (64) adımlarla.
      s5_blind_* — P2 KÖR TAKVİM: görev-başı hedef kapasite ÖNCEDEN sabittir; plato
                  ölçütü ve karar okuması HİÇ çalışmaz (`blind=True`, `limit=hedef`).
                  Büyüme yine KADEMELİdir (aynı `block`, blok başına aynı
                  `GROW_PASSES`) → s4 ile tek fark KARARIN kendisidir.
                  ⚠ Kör takvim hedefi s4'ün AYNI tohumda bulduğu değerse üretilen
                  yörünge s4 ile ÖZDEŞtir (okuma `learn=False` → ne bütçe ne RNG
                  tüketir). Bu bir kusur değil, P2'nin ölçtüğü OLGUdur: karar
                  bedavadır, yalnız DURMA NOKTASINI belirler.
    """

    def __init__(self, strategy, block, grow_cap, prev_grown=0, first_task=True,
                 blind_target=None):
        if strategy not in SEARCH_STRATEGIES:
            raise ValueError(f"bilinmeyen arama stratejisi: {strategy} "
                             f"(geçerli: {', '.join(SEARCH_STRATEGIES)})")
        if (strategy in BLIND_STRATEGIES) != (blind_target is not None):
            raise ValueError(f"{strategy}: kör stratejiler blind_target GEREKTİRİR, "
                             f"diğerleri KABUL ETMEZ (verilen: {blind_target})")
        self.strategy = strategy
        self.block = block
        self.cap = grow_cap
        self._fine = False
        self.blind = strategy in BLIND_STRATEGIES
        # kör takvimde büyüme tavanı GÖREV HEDEFİdir (yine GROW_CAP ile sınırlı)
        self.limit = min(int(blind_target), grow_cap) if self.blind else grow_cap
        # okumasız sıçrama (yalnız S3 aileleri, görev 0 hariç)
        self.warm = (min(max(0, prev_grown), grow_cap)
                     if strategy in ("s3_warm", "s3_s1") and not first_task else 0)
        self.step_size = COARSE_BLOCK if strategy in ("s1_coarse", "s3_s1") else block

    def next_size(self, grown):
        """Bu turda eklenecek blok boyutu (tavanla sınırlı). 0 → yer kalmadı."""
        return max(0, min(self.step_size, self.limit - grown))

    def after_read(self):
        """Okuma sonrası adım güncellemesi (yalnız s2: ikiye katla)."""
        if self.strategy == "s2_exp":
            self.step_size = min(self.step_size * 2, max(self.block, self.cap))

    def refine(self):
        """Plato tetiklendi. İnce faza inilebiliyorsa True (DURMA), aksi halde
        False (dur). Yalnız kaba stratejilerde ve yalnız BİR KEZ."""
        if (self.strategy in ("s1_coarse", "s3_s1") and not self._fine
                and self.step_size > self.block):
            self._fine = True
            self.step_size = self.block
            return True
        return False


def fixed_pool(block, blocks=None, pool_cap=None):
    """`run_fixed`'in kuracağı ÖN-TAHSİS havuzu (`capacity`). Raporlamada kullanılır:
    K1'de bulundu ki bu sayı init ölçeğine giriyor (`s_in = gin/√m_in`, i>0'da
    `m_in = capacity`), dolayısıyla bütçe gibi TABLOYA YAZILMALI."""
    total = max(1, sum(blocks) if blocks is not None else block * len(TASKS))
    # havuz mimariden küçük olamaz (grow() tavana çarpar) → alt sınır `total`
    return max(total, int(pool_cap)) if pool_cap is not None else total


def adaptive_pool():
    """`run_adaptive`'in ön-tahsis havuzu — `--pool-match` bu sayıyı fixed'lara verir."""
    return len(TASKS) * GROW_CAP + GROW_CAP


def run_fixed(block, n_in, Xtr, ytr, Xte, yte, dm, epochs, seed=0,
              task_budget=None, prune=False, blocks=None, pool_cap=None, label=None):
    """Sabit kapasite: adaptive ile AYNI grow-freeze+ER koruması, ama görev-başı
    nöron bloğu ÖNCEDEN SABİT (= block).

    task_budget=None  → LEGACY: görev başına sabit `epochs` geçiş. Bütçe adaptive
                        ile EŞLEŞMEZ; yalnız tarihsel karşılaştırma için.
    task_budget=[...] → EŞLEŞMELİ: görev i için tam olarak task_budget[i] gradyan
                        adımı (son epoch kısmi kalabilir) → tek değişken kapasite
                        tahsisi kalır.
    prune=True        → AYRIŞTIRMA kontrolü (fixed_prune): sabit-üniform tahsise
                        adaptive'in apoptoz kuralını da ver; kalan fark yalnız
                        talep-güdümlü non-üniform tahsise atfedilebilir.
    blocks=[...]      → J1 `fixed_discovered`: `block` yerine GÖREV-BAŞI liste.
                        Adaptive'in AYNI tohumda bulduğu dağılım baştan verilir →
                        arama maliyeti YOK, bütçenin %100'ü eğitime gider.
                        `prune=True` ile birlikte kullanılır; `fixed_prune`'dan tek
                        farkı aynı toplam kapasitenin ÜNİFORM değil BULUNAN
                        dağılımla açılmasıdır → tahsis kalitesini izole eder.
                        ⚠ Tohum eşleşmesi çağıranın sorumluluğu: tohum s'nin
                        `blocks`'u AYNI tohumun adaptive koşumundan gelmeli.
    pool_cap=int      → K1 HAVUZ EŞLEŞMESİ (`--pool-match`). Varsayılanda ön-tahsis
                        havuzu `sum(blocks)` (~512) iken `run_adaptive` her zaman
                        `len(TASKS)*GROW_CAP + GROW_CAP` (=768) ayırır. `SpikingSSM2`
                        blok-i>0 init ölçeğini `gin/√capacity` aldığı için bu, aynı
                        mimarinin %22,5 FARKLI ağırlıkla başlaması demektir (engineering methodology contract
                        tuzak 11). `pool_cap` verilirse havuz da eşitlenir → mimari
                        aynı kalır, yalnız init ölçeği adaptive'inkiyle birebir olur.
                        None (varsayılan) = ESKİ davranış, geriye uyumlu.
    label=str         → L2 teşhis etiketi. `VERBOSE_TRAIN` açıkken görev başına
                        train/test ACC + apoptoz dağılımı bu adla basılır. Sonucu
                        DEĞİŞTİRMEZ (tüm ek okumalar learn=False, bütçe-nötr).
    """
    net = make_net(n_in, fixed_pool(block, blocks, pool_cap), seed)
    buf = Reservoir(BUF_CAP, seed); rng = np.random.default_rng(seed)
    budget = Budget(); pruned = 0
    for ti, c in enumerate(TASKS):
        X, y = task_ex(Xtr, ytr, c); nf = net.n
        blk = blocks[ti] if blocks is not None else block
        if blk > 0:
            net.grow(blk, n_frozen=nf)
        target = task_budget[ti] if task_budget is not None else None
        spent = 0
        ep = 0
        while (spent < target) if target is not None else (ep < epochs):
            o = rng.permutation(len(X))
            for i in range(0, len(o), BATCH):
                xb, yb = _batch(X, y, o, i, buf)
                _learn(net, xb, yb, dm, nf, budget)
                spent += len(xb)
                if target is not None and spent >= target:
                    break        # bütçe doldu: epoch ortasında dur (kısmi epoch)
            ep += 1
        buf.add(X, y)
        n_dead = 0
        if prune:
            n_dead = _prune_block(net, X, dm, nf, net.n, label=label)
            pruned += n_dead
        if VERBOSE_TRAIN and label is not None:
            _task_diag(net, dm, X, y, Xte, yte, ti, c, label, blk, spent, n_dead,
                       net.n - pruned)
        budget.close_task()
    acc, _ = eval_all(net, dm, Xte, yte)
    return acc, net.n, net.n - pruned, budget


def run_adaptive(n_in, Xtr, ytr, Xte, yte, dm, epochs, seed=0, task_cap=None):
    """NOW-A: önceden kapasite yok. Her görevde yetersizlikle büyü, sonra düşük-
    aktiviteli yenileri buda. Harcadığı bütçe fixed baseline'lara referans olur.

    task_cap=None  → serbest bütçe (adaptive kendi harcamasını belirler; fixed'lar
                     ona eşitlenir — koşum-İÇİ eşleşme). ⚠ Koşumlar-ARASI bütçe farkı
                     doğurabilir: plato az büyür → az harcar → fixed'lar da az eğitim.
    task_cap=int   → I1 SABİT BÜTÇE: her görevde tam olarak task_cap gradyan adımı
                     (büyüme+eğitim birlikte). Bütçe dolunca büyümeyi de eğitimi de
                     keser (durma='budget'). Böylece acc ve plateau AYNI mutlak
                     bütçeyi harcar → "plato mu, bütçe mi?" ayrışır.

    Döndürür: (acc, toplam_nöron, etkin_nöron, budget, n_cap, info). J2: `info`
    bütçeyi iki kaleme ayırır — `search` (büyüme döngüsünde harcanan; nihai mimari
    HENÜZ BELLİ DEĞİLKEN) ve `train` (nihai mimari üzerinde kalan). `info["blocks"]`
    bulunan görev-başı dağılımdır ve J1'de `fixed_discovered`'a beslenir."""
    net = make_net(n_in, adaptive_pool(), seed)
    buf = Reservoir(BUF_CAP, seed); rng = np.random.default_rng(seed)
    ov0 = len(PRUNE_OVERLAP)           # R2: bu koşumun budama kayıtlarının başlangıcı
    pruned = 0; log = []
    budget = Budget()
    blind = blind_blocks_for(seed)     # P2: kör takvim (None → karar veren yollar)

    def train_pass(X, y, order, nf, cap=None):
        for i in range(0, len(order), BATCH):
            if cap is not None and budget._cur >= cap:
                return             # görev bütçesi doldu: pass ortasında dur (kısmi)
            xb, yb = _batch(X, y, order, i, buf)
            _learn(net, xb, yb, dm, nf, budget)

    stop_reasons = []
    search_per_task = []              # J2: büyüme döngüsünde harcanan (mimari belirsizken)
    grow_loop_per_task = []           # P2: büyüme döngüsünde harcanan HAM bütçe (kör dahil)
    reads_per_task = []               # O2: KARAR OKUMASI sayısı (arama maliyetinin sürücüsü)
    prev_grown = 0                    # O2/S3: bir önceki görevin bulduğu kapasite
    for ti, c in enumerate(TASKS):
        X, y = task_ex(Xtr, ytr, c); nf = net.n
        grown = 0
        reason = "cap"                 # varsayılan: tavana çarptı
        best_ta, since_gain = -1.0, 0
        ta_trace = []                  # HAM okuma (rapor + dürüstlük)
        ta_smooth = []                 # EMA-yumuşatılmış (KARAR bununla alınır)
        n_reads = 0                    # O2: bu görevde kaç karar okuması yapıldı
        plan = SearchPlan(SEARCH_STRATEGY, GROW_BLOCK, GROW_CAP,
                          prev_grown=prev_grown, first_task=(ti == 0),
                          blind_target=(blind[ti] if blind is not None else None))
        if plan.blind:
            reason = "blind"           # P2: durma noktası veriden DEĞİL, takvimden
        if plan.warm:                  # O2/S3: OKUMASIZ sıçrama → karar maliyeti yok
            net.grow(plan.warm, n_frozen=nf); grown += plan.warm
        while grown < plan.limit:
            if task_cap is not None and budget._cur >= task_cap:
                reason = "budget"      # sabit bütçe doldu, büyümeyi kes
                break
            k = plan.next_size(grown)
            if k <= 0:
                break
            net.grow(k, n_frozen=nf); grown += k
            for _ in range(GROW_PASSES):   # H1b: blok başına K pass → okuma yakınsamış bloğu yansıtır
                train_pass(X, y, rng.permutation(len(X))[:200], nf, cap=task_cap)
            if plan.blind:
                continue               # P2: NE okuma NE plato ölçütü — karar yok
            ta, _ = net.run(X[:min(200, len(X))], onehot(y[:min(200, len(y))], N_CLASSES),
                            dm, learn=False)
            ta = float(ta)
            n_reads += 1
            ta_trace.append(round(ta, 3))
            ta_s = ta if not ta_smooth else GROW_SMOOTH * ta_smooth[-1] + (1 - GROW_SMOOTH) * ta
            ta_smooth.append(ta_s)     # KARAR yumuşatılmış sinyalle: replay-karışımı swing'ini söndürür
            plan.after_read()          # O2/S2: üstel adım büyümesi
            if GROW_MODE == "plateau":
                # PLATO kriteri: mutlak bir doğruluk hedefi yerine "blok eklemek
                # artık iyileştirmiyor" ölçütü. Zor görevlerde de tetiklenir.
                if ta_s > best_ta + PLATEAU_MIN_GAIN:
                    best_ta, since_gain = ta_s, 0
                else:
                    since_gain += 1
                    if since_gain >= PLATEAU_PATIENCE:
                        if plan.refine():      # O2/S1: kaba→ince, sayaç sıfırlanır
                            since_gain = 0
                            continue
                        reason = "plateau"
                        break
            elif ta_s >= GROW_ACC:
                reason = "criterion"   # mutlak eşik sağlandı (yumuşatılmış)
                break
        stop_reasons.append(reason)
        reads_per_task.append(n_reads)
        prev_grown = grown             # O2/S3: sonraki görevin sıcak başlangıcı
        # J2: bu noktaya kadar harcanan her şey ARAMA'dır — nihai mimari (kaç blok)
        # ancak burada belli olur. Bundan sonrası nihai mimari üzerinde EĞİTİM'dir.
        # ⚠ P2: KÖR takvimde mimari GÖREV BAŞINDA bellidir → bu bütçe aramaya değil
        # kademeli büyütmeye gider ⇒ arama payı 0. Ham döngü bütçesi GİZLENMEZ;
        # `grow_loop` alanında ayrıca raporlanır (s4 ile birebir aynı çıkar).
        grow_loop_per_task.append(budget._cur)
        search_per_task.append(0 if plan.blind else budget._cur)
        new_lo, new_hi = nf, net.n; log.append(grown)
        if task_cap is None:
            for ep in range(epochs - 1):
                train_pass(X, y, rng.permutation(len(X)), nf)
        else:
            # kalan görev bütçesini eğitime harca (büyüme durduysa bile)
            while budget._cur < task_cap:
                train_pass(X, y, rng.permutation(len(X)), nf, cap=task_cap)
        buf.add(X, y)
        n_dead = _prune_block(net, X, dm, new_lo, new_hi, label="adaptive")
        pruned += n_dead
        budget.close_task()
        if VERBOSE_TRAIN:
            _task_diag(net, dm, X, y, Xte, yte, ti, c, "adaptive", grown,
                       budget.per_task[-1], n_dead, net.n - pruned)
        sm = [round(s, 3) for s in ta_smooth]
        print(f"    [adaptive] task{ti} büyüdü={grown} (sıcak={plan.warm} okuma={n_reads}) "
              f"durma={reason} "
              f"train_acc_izi(ham)={ta_trace} yumuşak(β={GROW_SMOOTH})={sm} budandı={n_dead} "
              f"etkin={net.n - pruned} bütçe={budget.per_task[-1]} "
              f"(arama={search_per_task[-1]} eğitim={budget.per_task[-1]-search_per_task[-1]})",
              flush=True)
    acc, _ = eval_all(net, dm, Xte, yte)
    n_cap = stop_reasons.count("cap")
    print(f"    [adaptive] toplam={net.n} etkin={net.n - pruned} büyüme={log} "
          f"bütçe={budget.total} (görev başına {budget.per_task})", flush=True)
    # --- J2: ARAMA / EĞİTİM ayrımı — amortisman argümanının sayısal temeli --------
    s_tot = int(sum(search_per_task))
    g_tot = int(sum(grow_loop_per_task))
    t_tot = int(budget.total - s_tot)
    pc = (100.0 * s_tot / budget.total) if budget.total else 0.0
    print(f"    [adaptive] BÜTÇE AYRIMI: arama={s_tot} (%{pc:.1f}) | "
          f"eğitim={t_tot} (%{100-pc:.1f}) | toplam={budget.total}  "
          f"(görev başına arama={search_per_task})", flush=True)
    if blind is not None:
        # P2 DÜRÜSTLÜK: "arama payı %0" bir MUHASEBE ifadesidir, hesabın kaybolduğu
        # anlamına GELMEZ. Kademeli büyütmenin döngü içinde harcadığı bütçe aynen
        # duruyor ve burada ayrıca basılıyor.
        print(f"    [adaptive] ⚠ KÖR TAKVİM: mimari önceden sabit (takvim={blind}) → "
              f"KARAR için harcanan bütçe = 0. Büyüme döngüsünün ham bütçesi "
              f"{g_tot} (%{100.0*g_tot/max(1,budget.total):.1f}) DEĞİŞMEDİ — yalnız "
              f"'arama' etiketini kaybetti.", flush=True)
    # O2: arama maliyetinin SÜRÜCÜSÜ karar okuması sayısıdır (sayım → gürültüsüz).
    print(f"    [adaptive] ARAMA TAKVİMİ={SEARCH_STRATEGY} okuma/görev={reads_per_task} "
          f"(toplam {sum(reads_per_task)}) bulunan bloklar={log}", flush=True)
    print(f"    [adaptive] DURMA NEDENLERİ={stop_reasons} "
          f"→ {n_cap}/{len(TASKS)} görevde TAVANA çarptı (mod={GROW_MODE})", flush=True)
    if GROW_MODE == "acc" and n_cap == len(TASKS):
        print(f"    ⚠ TANI: kriter (train_acc ≥ {GROW_ACC}) HİÇ tetiklenmedi. "
              "'Talep-güdümlü büyüme' fiilen 'tavana kadar büyü'ye dejenere oldu — "
              "yani düzensiz bir aşırı-provizyon. NOWA_GROW_MODE=plateau ile "
              "göreli kriteri deneyin.", flush=True)
    # --- R2: iki budama kriterinin ÖRTÜŞMESİ (sayım → arena gürültüsünden bağımsız) --
    ovr = PRUNE_OVERLAP[ov0:]
    ov = {"n": int(sum(r["n"] for r in ovr)), "k_act": int(sum(r["k_act"] for r in ovr)),
          "k_mag": int(sum(r["k_mag"] for r in ovr)),
          "overlap_k": int(sum(r["overlap_k"] for r in ovr))}
    jac = ov["overlap_k"] / ov["k_act"] if ov["k_act"] else float("nan")
    print(f"    [adaptive] R2 BUDAMA KRİTERİ={PRUNE_CRIT} | aday={ov['n']} nöron | "
          f"act {ov['k_act']} buduyor, mag {ov['k_mag']} | boy-eşleşmeli örtüşme "
          f"{ov['overlap_k']}/{ov['k_act']} = %{100*jac:.1f} "
          f"(rastgele beklenti ≈ %{100*ov['k_act']/max(1,ov['n']):.1f})", flush=True)
    info = {"blocks": list(log), "effective": int(net.n - pruned),
            "prune_crit": PRUNE_CRIT, "prune_overlap": ov,
            "search": s_tot, "train": t_tot, "search_pct": round(pc, 2),
            "search_per_task": [int(v) for v in search_per_task],
            # O2: strateji + karar okuması sayımı (birincil metriğin gürültüsüz payı)
            "strategy": SEARCH_STRATEGY, "reads": int(sum(reads_per_task)),
            "reads_per_task": [int(v) for v in reads_per_task],
            "grown_total": int(sum(log)),
            # P2: kör takvim kaydı + gizlenmeyen büyüme-döngüsü bütçesi
            "blind_blocks": (list(blind) if blind is not None else None),
            "grow_loop": g_tot}
    return acc, net.n, net.n - pruned, budget, n_cap, info


def _diag_read(net, Xe, Ye, dm):
    return float(net.run(Xe, Ye, dm, learn=False)[0])


def run_growth_signal_diag(n_in, Xtr, ytr, dm, epochs, seed=0):
    """H1a — BÜYÜME SİNYALİ TEŞHİSİ. Büyüme kararı `train_acc` izini okuyor ama iz
    ardışık ölçümler arasında ~0.6 salınıyor (dvs_moat_acc.log). Salınımın kaynağını
    ayırır. ⚠ SpikingSSM2 `self.n=0` ile başlar → nöronlar ancak `grow()` ile aktif
    olur; bu yüzden diagnostik gerçek boru hattı gibi ÖNCE bir trainable blok büyütür.

      (b) ölçüm       : eval stokastik mi? Eğitimsiz aynı ağ+veriyi 5 kez oku; std≈0 →
                        deterministik → (b) DEĞİL. (İlk turda 0.0000 ölçüldü.)
      (a) yakınsamama : SABİT mimaride (blok bir kez büyütülür) train_acc'yi ardışık
                        200-örnek pass'leriyle biriktir. Gerçek döngü her blok sonrası
                        YALNIZ 1 pass okuyor. Trace burada oturuyorsa (geç |Δ| küçük),
                        salınım "1-pass okuma + her turda yeni nöron churn"undandır.
      (c) lr/gain     : çok pass sonra hâlâ yüksek |Δ| → öğrenme kararsız.

    İKİNCİ trace — gerçek büyüme döngüsünün BİREBİR reprodüksiyonu (blok başına 1 pass,
    büyüt-oku-büyüt): oscillation'ı gerçekten üretiyor mu, ve "blok başına k pass" onu
    düşürüyor mu? Bu, H1b düzeltmesinin (train-more vs smooth) hangisi olacağını söyler.

    KARŞILAŞTIRMA değil (tek yöntem) → bütçe muhasebesi gerekmez; amaç sinyalin
    oynaklığını nicelemek. Temsili iki görev: ilk (kolay) + son (zor)."""
    print("=" * 74, flush=True)
    print("H1a — BÜYÜME SİNYALİ TEŞHİSİ (grow() ile aktif blok — self.n=0 tuzağı düzeltildi)",
          flush=True)
    print(f"model={_MODEL} thr={_MODEL_THR} lr={_MODEL_LR} gain={_MODEL_GAIN} "
          f"seed={seed} epochs={epochs} GROW_BLOCK={GROW_BLOCK} GROW_CAP={GROW_CAP}", flush=True)

    def one_pass(net, X, y, order, nf):
        for i in range(0, len(order), BATCH):
            xb, yb = X[order[i:i + BATCH]], y[order[i:i + BATCH]]
            net.run(xb, onehot(yb, N_CLASSES), dm, learn=True, n_frozen=nf, loss="ce")

    for c in (TASKS[0], TASKS[-1]):
        X, y = task_ex(Xtr, ytr, c)
        neval = min(200, len(X))
        Xe, Ye = X[:neval], onehot(y[:neval], N_CLASSES)
        print(f"\n{'='*10} görev {c}  (n={len(X)}, değerlendirme örneği={neval}) {'='*10}",
              flush=True)

        # --- TRACE 1: SABİT mimari (blok bir kez), biriken 200-örnek pass'leri ---
        net = make_net(n_in, adaptive_pool(), seed)
        rng = np.random.default_rng(seed)
        nf = net.n
        net.grow(GROW_CAP, n_frozen=nf)         # aktif trainable blok (self.n: 0→GROW_CAP)
        reps = [_diag_read(net, Xe, Ye, dm) for _ in range(5)]
        meas_std = float(np.std(reps))
        fixed = []
        for _p in range(epochs):
            one_pass(net, X, y, rng.permutation(len(X))[:200], nf)
            fixed.append(round(_diag_read(net, Xe, Ye, dm), 3))
        df = np.abs(np.diff(fixed))
        f_early = float(np.mean(df[:3])) if len(df) >= 3 else float("nan")
        f_late = float(np.mean(df[-3:])) if len(df) >= 3 else float("nan")
        print(f"  (b) ÖLÇÜM std (eğitimsiz 5 tekrar) = {meas_std:.4f}  "
              f"reps={[round(r, 3) for r in reps]}", flush=True)
        print(f"  [SABİT mimari] biriken train_acc izi = {fixed}", flush=True)
        print(f"  [SABİT mimari] |ardışık Δ| ort: erken(1-3)={f_early:.3f}  "
              f"geç(son3)={f_late:.3f}", flush=True)

        # --- TRACE 2: GERÇEK büyüme döngüsü reprodüksiyonu, blok başına k pass ---
        for k in (1, 4):
            net = make_net(n_in, adaptive_pool(), seed)
            rng = np.random.default_rng(seed)
            nf = net.n
            grown = 0
            grow_trace = []
            while grown < GROW_CAP:
                net.grow(GROW_BLOCK, n_frozen=nf); grown += GROW_BLOCK
                for _p in range(k):
                    one_pass(net, X, y, rng.permutation(len(X))[:200], nf)
                grow_trace.append(round(_diag_read(net, Xe, Ye, dm), 3))
            dg = np.abs(np.diff(grow_trace))
            g_std = float(np.mean(dg)) if len(dg) else float("nan")
            print(f"  [BÜYÜME döngüsü, blok başına {k} pass] iz = {grow_trace}", flush=True)
            print(f"  [BÜYÜME döngüsü, blok başına {k} pass] ort |ardışık Δ| = {g_std:.3f}"
                  f"{'  ← gerçek koşumun oynak sinyali' if k == 1 else '  ← k artınca düşmeli'}",
                  flush=True)

    print("\n" + "-" * 74, flush=True)
    print("OKUMA:", flush=True)
    print("  meas_std ≈ 0                    → ölçüm deterministik, (b) ELENDİ.", flush=True)
    print("  SABİT-mimari geç |Δ| küçük      → sinyal biriken eğitimle OTURUYOR (a değil-kalıcı).",
          flush=True)
    print("  BÜYÜME k=1 |Δ| büyük, k=4 küçük → salınım 'blok başına 1-pass under-training' +",
          flush=True)
    print("                                    her turda yeni nöron churn'ünden → düzeltme:",
          flush=True)
    print("                                    blok başına daha çok pass VEYA okumayı yumuşat.",
          flush=True)
    print("  k=4'te de |Δ| büyük             → öğrenme kararsız (c): lr/gain taraması.", flush=True)
    print("=" * 74, flush=True)


def main():
    # Pozisyonel args argparse'ın `pos` listesinden gelir → flag DEĞERLERİ (ör.
    # `--grow-cap 128`) yanlışlıkla ds/epochs sanılmaz. Geriye uyum korunur:
    # `python run_dvs_moat.py 8 4` ve `... synthetic 8 2` aynen çalışır.
    if _CLI is not None and _CLI.out:
        from moat_cli import install_out
        install_out(_CLI.out)
    pos = _CLI.pos if _CLI is not None else sys.argv[1:]
    syn = "synthetic" in pos
    nums = [a for a in pos if a.isdigit()]
    ds = int(nums[0]) if len(nums) > 0 else 8
    epochs = int(nums[1]) if len(nums) > 1 else 4
    seed = int(nums[2]) if len(nums) > 2 else 0
    W = SENSOR // ds; n_in = W * W * 2
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    t0 = time.time()
    print(f"DVS MOAT | backend={backend_name()} | {len(TASKS)} görev, ds={ds} "
          f"({W}×{W}×2={n_in} kanal), {epochs} epoch/görev, seed={seed}", flush=True)
    Xtr, ytr, Xte, yte = load(ds, syn)
    print(f"veri train={Xtr.shape} test={Xte.shape} ({time.time()-t0:.0f}s)", flush=True)

    if "diag" in pos:                          # H1a: büyüme sinyali teşhisi, sonra çık
        run_growth_signal_diag(n_in, Xtr, ytr, dm, epochs, seed)
        return

    # --- adaptive ÖNCE koşar: harcadığı bütçe eşleşmeli turun referansı olur ----
    task_cap = (FIXED_BUDGET // len(TASKS)) if FIXED_BUDGET > 0 else None
    a_acc, a_tot, a_eff, a_bud, _ncap, a_info = run_adaptive(n_in, Xtr, ytr, Xte, yte, dm,
                                                             epochs, seed, task_cap=task_cap)
    print(f"{'NOW-A_adaptive':22s} ACC={a_acc:.3f} etkin={a_eff} bütçe={a_bud.total} "
          f"({time.time()-t0:.0f}s)", flush=True)
    tb = ([task_cap] * len(TASKS)) if task_cap else a_bud.per_task
    grown_block = max(1, int(round(a_tot / len(TASKS))))

    # --- LEGACY tur (sabit epochs, bütçe EŞLEŞMEZ) — tarihsel karşılaştırma -----
    print("\n--- LEGACY tablo (sabit epochs — BÜTÇE EŞLEŞMEMİŞ, bilimsel olarak "
          "geçersiz) ---", flush=True)
    legacy = [("NOW-A_adaptive", a_acc, a_eff, a_bud.total)]
    for name, blk in [("fixed_small(12/gör)", 12), ("fixed_large(64/gör)", 64)]:
        acc, total, eff, bud = run_fixed(blk, n_in, Xtr, ytr, Xte, yte, dm, epochs, seed)
        legacy.append((name, acc, eff, bud.total))
        print(f"{name:22s} [legacy] ACC={acc:.3f} etkin={eff} bütçe={bud.total} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # --- EŞLEŞMELİ tur: fixed'a adaptive'in GÖREV BAŞINA bütçesi ---------------
    print("\n--- EŞLEŞMELİ tablo (raporlanacak olan) ---", flush=True)
    matched = [("NOW-A_adaptive", a_acc, a_eff, a_bud.total)]
    for name, blk, pr, bl in [("fixed_small(12/gör)", 12, False, None),
                              ("fixed_large(64/gör)", 64, False, None),
                              (f"fixed_prune({grown_block}/gör)", grown_block, True, None),
                              # J1: adaptive'in BULDUĞU dağılım baştan verilir (arama yok)
                              (f"fixed_discovered{a_info['blocks']}", 0, True, a_info["blocks"])]:
        acc, total, eff, bud = run_fixed(blk, n_in, Xtr, ytr, Xte, yte, dm, epochs,
                                         seed, task_budget=tb, prune=pr, blocks=bl,
                                         label=name.split("(")[0])
        matched.append((name, acc, eff, bud.total))
        print(f"{name:22s} [eşleşmeli] ACC={acc:.3f} etkin={eff} bütçe={bud.total} "
              f"({time.time()-t0:.0f}s)", flush=True)

    for tag, rows in [("LEGACY (GEÇERSİZ — bütçe eşleşmemiş)", legacy),
                      ("EŞLEŞMELİ (raporlanacak)", matched)]:
        print(f"\n--- DVS moat özeti · {tag} ---")
        print(f"{'yöntem':<22}{'önceden cap?':>14}{'etkin':>8}{'bütçe':>9}{'ACC':>8}")
        for name, acc, eff, bud in rows:
            pre = "evet" if "fixed" in name else "HAYIR"
            print(f"{name:<22}{pre:>14}{eff:>8}{bud:>9}{acc:>8.3f}", flush=True)
    print("\nBütçe sütunu EŞLEŞMELİ tabloda ~eşit olmalı; değilse eşleşme bozulmuştur\n"
          "ve tablo geçersizdir. LEGACY tabloda farklı olması BEKLENİR — confound budur.")


if __name__ == "__main__":
    main()
