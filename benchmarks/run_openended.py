"""
C3 — Açık-uçlu akış: runtime yapısal-büyüme vs sabit-kapasite (NOW-A'in MOAT'ı).

docs/history/GELISTIRME_PLANI_v3.md · Sütun 2. SAFA-SNN (ICLR 2026) SABİT bir omurga tutup içinde
seyrek aktif alt-küme geçitler — omurga boyutu ÖNCEDEN sabitlenir. NOW-A omurganın
boyutunu ÇALIŞMA-ZAMANINDA değiştirir: yenilik gelince büyür (nörogenez), fazlalığı
budar (apoptoz). Bu deney farkı ölçer:

  Açık-uçlu akış: sınıflar sırayla gelir, TOPLAM sınıf sayısı ÖNCEDEN BİLİNMEZ.
  Sabit-kapasiteli yöntem ya baştan aşırı-provizyon yapmalı (israf) ya da yetersiz
  kalmalı (geç sınıflar sığmaz). NOW-A yalnız gerektiğinde büyür + fazlasını budar.

Görev: `make_temporal` (C1'in zamansal görevi — SNN doğal, oran şansa yakın; SNN
K=8'de 1.0 çözüyor). Bilgi zamanda olduğundan bu "SNN'in doğal sahası"nda moat
argümanı temiz izole olur (statik-piksel karışması yok).

Yöntemler (hepsi ER replay + CE, aynı bütçe protokolü):
  fixed_small  — kapasite baştan KÜÇÜK sabitlenir (bütçe düşük tahmin edildi).
                 Geç sınıflar için yeter kapasite yok → doygunluk/çöküş.
  fixed_large  — kapasite baştan BÜYÜK sabitlenir (güvenli tarafta kal → israf).
                 SAFA'nın "önceden boyutlanmış omurga" rejimi. ACC yüksek ama
                 çoğu nöron atıl (parametre-başına verimsiz).
  NOW-A_adaptive — ÖNCEDEN kapasite yok: her sınıf-görevinde yetersizlikle büyür
                 (GROW_ACC eşiğine dek), sonra düşük-aktiviteli yenileri budar.
                 Veriden belirlenen ETKİN nöron sayısıyla biter.

Çıktı: final ACC + toplam/etkin nöron + ACC/etkin-nöron + HARCANAN EĞİTİM BÜTÇESİ.

────────────────────────────────────────────────────────────────────────────────
EĞİTİM-BÜTÇESİ EŞLEŞMESİ — bu deneyin en kritik kontrolü (2026-07 düzeltmesi)
────────────────────────────────────────────────────────────────────────────────
İlk sürümde `run_adaptive` büyüme döngüsünün HER turunda bir eğitim geçişi
yapıyordu (`while grown < GROW_CAP: grow(); train_pass()`), `run_fixed` ise sabit
EPOCHS geçiş. Yani deney "kapasite tahsisi" farkını ölçtüğünü iddia ederken
fiilen "kapasite tahsisi + daha fazla epoch" ölçüyordu.

ÖLÇÜLDÜ (12 sınıf / 6 görev / per_class=150, seed=0):
    adaptive           20.100 gradyan adımı → ACC 0.973 @ 213 etkin nöron
    fixed_large ep=3    9.900 gradyan adımı → ACC 0.775 @ 300 nöron   (2.03× az!)
    fixed_large ep=6   19.800 gradyan adımı → ACC 0.992 @ 300 nöron   (eşit bütçe)

Yani bütçe eşitlenince fark kayboluyor — hatta ters dönüyor. Aynı confound
"fixed_xlarge (600) < fixed_large (300)" anomalisini de açıklıyordu: 600 nöron
3 epoch'ta yakınsamıyordu, 9 epoch'ta 1.000 yapıyor.

Bu script artık İKİ tablo basar:
  (1) LEGACY — eski protokol (sabit EPOCHS). Geçmiş sonuçlarla karşılaştırma için
      korunuyor; BİLİMSEL OLARAK GEÇERSİZ, çünkü bütçe eşleşmemiş.
  (2) EŞLEŞMELİ — her fixed baseline, adaptive'in GÖREV BAŞINA harcadığı gradyan
      adımının aynısını alır. Rapor edilecek olan tablo budur.

Ayrıca yeni bir baseline eklendi:
  fixed_oracle — kapasitesi adaptive'in BULDUĞU etkin nöron sayısına eşitlenmiş
      sabit ağ, eşleşmeli bütçeyle. Bu, "doğru boyutu önceden bilseydik" üst
      sınırıdır. Self-sizing'in dürüst iddiası bunu YENMEK değil, bu boyutu
      kimse söylemeden BULMAKtır — fixed_oracle o oracle'ı somutlaştırır.

Kullanım:
    python3 run_openended.py 0                  # tek tohum, iki tablo
    python3 run_openended.py 0 1 2 3 4 5        # 6 tohum + eşleşmiş istatistik
    python3 run_openended.py 3 --json r.jsonl   # sonucu JSONL'e ekle (tohum başına 1 satır)
    python3 run_openended.py --aggregate r.jsonl  # biriken tohumları özetle + istatistik

JSONL akışı, tohumları ayrı ayrı (hatta ayrı makinelerde/oturumlarda) koşup sonra
tek komutla birleştirmeyi sağlar — uzun koşumlarda tek-parça çalıştırma zorunluluğu
kalkar ve her tohumun ham sayısı diskte kalıcı olur.
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import json
import os
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

import stats as st
from snn_scaled import onehot
from temporal_task import make_temporal

# NOWA_MODEL: "eprop" (varsayılan, ScaledSNN — headline 3.1) | "ssm2" (spiking-SSM taban,
# GÖREV 6: güçlü tabanla kontrollü moat hâlâ tutuyor mu). e-prop yolu byte-özdeş korunur.
_MODEL = os.environ.get("NOWA_MODEL", "eprop")
if _MODEL == "ssm2":
    from spiking_ssm2 import SpikingSSM2 as _Net
    from snn_gpu import to_np
    _LR = float(os.environ.get("NOWA_LR", "1e-3"))
    _GAIN = float(os.environ.get("NOWA_GAIN", "2.0"))
else:
    from snn_scaled import ScaledSNN as _Net
    to_np = np.asarray
    _LR = float(os.environ.get("NOWA_LR", "5e-3"))
    _GAIN = float(os.environ.get("NOWA_GAIN", "2.0"))

F = np.float32
N_CLASSES = 12
CLS_PER_TASK = 2
N_TASKS = N_CLASSES // CLS_PER_TASK       # 6 görev × 2 sınıf
NCH, T = 100, 50
PER_CLASS = 150
EPOCHS = 3
BATCH = 100
BUF_CAP = 400
GROW_BLOCK, GROW_CAP, GROW_ACC = 20, 120, 0.97   # adaptif büyüme
ALPHA = 1.5                                        # apoptoz eşik çarpanı
# Birden çok tohum verilebilir: `python run_openended.py 0 1 2 3 4 5`. Tek tohumda
# tablolar basılır; çok tohumda ayrıca eşleşmiş bootstrap CI + Wilcoxon raporlanır.
SEEDS = [int(s) for s in sys.argv[1:] if s.isdigit()] or [0]
SEED = SEEDS[0]                                    # aktif tohum (koşum sırasında set edilir)


def _argval(flag, default=None):
    """`--flag deger` biçimindeki argümanı oku."""
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


JSON_OUT = _argval("--json")
AGGREGATE = _argval("--aggregate")

TASKS = [tuple(range(i * CLS_PER_TASK, (i + 1) * CLS_PER_TASK)) for i in range(N_TASKS)]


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


# ---------------------------------------------------------------------------
# EĞİTİM-BÜTÇESİ MUHASEBESİ
# ---------------------------------------------------------------------------
class Budget:
    """learn=True ile görülen ÖRNEK sayısı — yöntemler arası adil karşılaştırma birimi.

    Replay örnekleri de sayılır, çünkü onlar da gradyan işi yaptırır. Görev başına
    ayrı tutulur: adaptive'in bütçesi görevden göreve değişir (kolay görev az büyür,
    zor görev çok), o yüzden fixed baseline'lara da GÖREV BAŞINA eşitlemek gerekir —
    toplam eşitlemek kolay görevlere fazla, zor görevlere az bütçe verirdi.
    """

    def __init__(self):
        self.total = 0
        self.per_task = []
        self._cur = 0

    def add(self, k):
        self.total += k
        self._cur += k

    def close_task(self):
        self.per_task.append(self._cur)
        self._cur = 0


def _learn(net, xb, yb, dm, nf, budget):
    """Tek öğrenme adımı + muhasebe. TÜM eğitim çağrıları buradan geçmeli ki
    hiçbir yöntem sayılmayan gradyan adımı harcayamasın."""
    net.run(xb, onehot(yb, N_CLASSES), dm, learn=True, n_frozen=nf, loss="ce")
    budget.add(len(xb))


def _batch(X, y, order, i, buf):
    """Bir mini-batch + replay karışımı hazırla."""
    xb, yb = X[order[i:i + BATCH]], y[order[i:i + BATCH]]
    rx, ry = buf.sample(len(xb))
    if rx is not None:
        xb = np.concatenate([xb, rx])
        yb = np.concatenate([yb, ry])
    return xb, yb


def make_net(cap):
    return _Net(NCH, N_CLASSES, capacity=cap, seed=SEED, lr=_LR, w_in_gain=_GAIN)


def eval_acc(net, dm, X, y, bs=500):
    if len(X) == 0:
        return 0.0
    h = 0
    for i in range(0, len(X), bs):
        a, _ = net.run(X[i:i + bs], onehot(y[i:i + bs], N_CLASSES), dm, learn=False)
        h += a * len(X[i:i + bs])
    return h / len(X)


def _prune_new_block(net, X, dm, lo, hi):
    """Aktiviteye bağlı apoptoz: [lo, hi) bloğundaki düşük-aktiviteli nöronları sustur.
    run_adaptive ile BİREBİR aynı kural (act < ALPHA × medyan) — böylece 'büyüt-sonra-buda'
    etkisi sabit-kapasiteli baseline'a da verilebilir ve moat'ın kaynağı ayrıştırılabilir.
    Döndürür: susturulan nöron sayısı."""
    act = to_np(net.features(X[:min(800, len(X))], dm).mean(0))
    na = act[lo:hi]
    med = np.median(na) if len(na) else 0.0
    dead = lo + np.where(na < ALPHA * med)[0]
    if hasattr(net, "prune"):
        net.prune(dead.tolist())
    else:
        net.heads[0][:, dead] = 0.0
        net.W[:net.n, net.n_in + dead] = 0.0
    return len(dead)


def run_fixed(block, Xtr, ytr, Xte, yte, dm, task_budget=None, prune=False):
    """Sabit kapasite: adaptif ile AYNI grow-freeze+ER-koruma mekanizması, ama
    görev-başı nöron bloğu ÖNCEDEN SABİT (= block). Toplam = block × N_TASKS, ve
    N_TASKS açık-uçlu akışta bilinmediği için block bir TAHMİNdir. Küçük tahmin →
    görev-başı yetersiz kapasite; büyük tahmin → israf. Tek fark budur: kapasite
    tahsisi (sabit-tahmin vs adaptif). Böylece moat argümanı unutma-korumasından
    izole edilir — her iki yöntem de aynı koruma+replay'i kullanır.

    task_budget=None  → LEGACY: görev başına sabit EPOCHS geçiş (eski protokol,
                        bütçe eşleşmemiş — sadece geçmişle karşılaştırma için).
    task_budget=[...]  → EŞLEŞMELİ: görev i için tam olarak task_budget[i] gradyan
                        adımı harca (son epoch kısmi kalabilir). Adaptive'in
                        harcadığı bütçe buraya verilir → tek değişken kapasite
                        tahsisi kalır, deneyin iddia ettiği şey bu.
    prune=True         → sabit kapasiteye de adaptive'in apoptoz kuralını uygula.
                        AYRIŞTIRMA KONTROLÜ: adaptive iki şeyi birden yapar —
                        (a) talep-güdümlü NON-ÜNİFORM tahsis, (b) büyüt-sonra-buda.
                        prune=True yalnız (b)'yi sabit-üniform tahsise verir; kalan
                        fark (a)'ya, yani asıl mekanizmaya atfedilebilir.
    """
    total = block * N_TASKS
    net = make_net(total)
    buf = Reservoir(BUF_CAP, SEED); rng = np.random.default_rng(SEED)
    budget = Budget()
    pruned = 0
    for ti, c in enumerate(TASKS):
        m = np.isin(ytr, c); X, y = Xtr[m], ytr[m]; nf = net.n
        net.grow(block, n_frozen=nf)
        target = task_budget[ti] if task_budget is not None else None
        spent = 0
        ep = 0
        while (spent < target) if target is not None else (ep < EPOCHS):
            o = rng.permutation(len(X))
            for i in range(0, len(o), BATCH):
                xb, yb = _batch(X, y, o, i, buf)
                _learn(net, xb, yb, dm, nf, budget)
                spent += len(xb)
                if target is not None and spent >= target:
                    break        # bütçe doldu: epoch ortasında dur (kısmi epoch)
            ep += 1
        buf.add(X, y)
        if prune:
            pruned += _prune_new_block(net, X, dm, nf, net.n)
        budget.close_task()
    return eval_acc(net, dm, Xte, yte), net.n, net.n - pruned, budget


def run_adaptive(Xtr, ytr, Xte, yte, dm):
    """NOW-A: önceden kapasite yok. Her görevde yetersizlikle büyü, sonra düşük-
    aktiviteli yenileri buda. Etkin nöron veriden belirlenir."""
    net = make_net(N_TASKS * GROW_CAP + GROW_CAP)   # üst-sınır tampon (kullanılmaz sürece atıl değil — grow talep eder)
    buf = Reservoir(BUF_CAP, SEED); rng = np.random.default_rng(SEED)
    pruned = 0; log = []
    budget = Budget()

    def train_pass(X, y, order, nf):
        for i in range(0, len(order), BATCH):
            xb, yb = _batch(X, y, order, i, buf)
            _learn(net, xb, yb, dm, nf, budget)

    for ti, c in enumerate(TASKS):
        m = np.isin(ytr, c); X, y = Xtr[m], ytr[m]; nf = net.n
        grown = 0
        while grown < GROW_CAP:
            net.grow(GROW_BLOCK, n_frozen=nf); grown += GROW_BLOCK
            train_pass(X, y, rng.permutation(len(X))[:600], nf)
            ta, _ = net.run(X[:400], onehot(y[:400], N_CLASSES), dm, learn=False)
            if ta >= GROW_ACC:
                break
        new_lo, new_hi = nf, net.n; log.append(grown)
        for ep in range(EPOCHS - 1):
            train_pass(X, y, rng.permutation(len(X)), nf)
        buf.add(X, y)
        pruned += _prune_new_block(net, X, dm, new_lo, new_hi)
        budget.close_task()
    eff = net.n - pruned
    print(f"    [adaptive] büyüme={log} toplam={net.n} etkin={eff} "
          f"bütçe={budget.total} (görev başına {budget.per_task})", flush=True)
    return eval_acc(net, dm, Xte, yte), net.n, eff, budget


def run_one_seed(seed, t0):
    """Tek tohumda tüm yöntemleri koş. Döndürür: (legacy_rows, matched_rows)."""
    global SEED
    SEED = seed                                    # make_net/Reservoir bunu okur
    print(f"\n=== seed {seed} ===", flush=True)
    Xtr, ytr = make_temporal(n_classes=N_CLASSES, n_ch=NCH, T=T, per_class=PER_CLASS,
                             seed=seed)
    Xte, yte = make_temporal(n_classes=N_CLASSES, n_ch=NCH, T=T, per_class=40,
                             seed=seed + 100)
    dm = np.zeros(T); dm[int(T * 0.6):] = 1.0

    # --- adaptive önce koşar: bütçesi eşleşmeli turun referansı olur -----------
    a_acc, a_tot, a_eff, a_bud = run_adaptive(Xtr, ytr, Xte, yte, dm)
    print(f"NOW-A_adaptive       ACC={a_acc:.3f} etkin={a_eff} bütçe={a_bud.total} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # --- (1) LEGACY tur: eski protokol, sabit EPOCHS -------------------------
    legacy = [("NOW-A_adaptive", a_acc, a_eff, a_bud.total)]
    for name, blk in [("fixed_small (8/gör)", 8), ("fixed_large (50/gör)", 50),
                      ("fixed_xlarge (100/gör)", 100)]:
        acc, total, eff, bud = run_fixed(blk, Xtr, ytr, Xte, yte, dm)
        legacy.append((name, acc, eff, bud.total))
        print(f"{name:22s} [legacy] ACC={acc:.3f} nöron={eff} bütçe={bud.total} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # --- (2) EŞLEŞMELİ tur: fixed'a adaptive'in görev-başı bütçesi ------------
    matched = [("NOW-A_adaptive", a_acc, a_eff, a_bud.total)]
    oracle_block = max(1, int(round(a_eff / N_TASKS)))
    grown_block = max(1, int(round(a_tot / N_TASKS)))
    for name, blk, pr in [
            ("fixed_small (8/gör)", 8, False),
            ("fixed_large (50/gör)", 50, False),
            ("fixed_xlarge (100/gör)", 100, False),
            (f"fixed_oracle ({oracle_block}/gör)", oracle_block, False),
            # AYRIŞTIRMA: adaptive'in büyüdüğü toplam kapasiteyi ÜNİFORM dağıt +
            # aynı apoptozu uygula. Bu, "büyüt-sonra-buda"yı sabit tahsise verir;
            # adaptive ile arasında kalan fark = TALEP-GÜDÜMLÜ NON-ÜNİFORM tahsis.
            (f"fixed_prune ({grown_block}/gör)", grown_block, True)]:
        acc, total, eff, bud = run_fixed(blk, Xtr, ytr, Xte, yte, dm,
                                         task_budget=a_bud.per_task, prune=pr)
        matched.append((name, acc, eff, bud.total))
        print(f"{name:22s} [eşleşmeli] ACC={acc:.3f} etkin={eff} bütçe={bud.total} "
              f"({time.time()-t0:.0f}s)", flush=True)

    if JSON_OUT:                                   # tohum başına bir JSONL satırı
        with open(JSON_OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps({"seed": seed, "model": _MODEL,
                                "legacy": legacy, "matched": matched},
                               ensure_ascii=False) + "\n")
        print(f"    → {JSON_OUT} dosyasına eklendi", flush=True)
    return legacy, matched


def load_jsonl(path):
    """Biriken tohum kayıtlarını oku; aynı tohum birden çok kez koşulmuşsa SONuncusu
    geçerlidir (yeniden koşum eskisini geçersiz kılar)."""
    by_seed = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                by_seed[r["seed"]] = r
    return [by_seed[k] for k in sorted(by_seed)]


def show(rows, title, note):
    print(f"\n--- {title} ---")
    print(note)
    print(f"{'yöntem':<24}{'önceden cap?':>15}{'etkin':>7}{'bütçe':>9}"
          f"{'ACC':>8}{'ACC/etkin·100':>15}")
    for name, acc, eff, steps in rows:
        pre = "evet (sabit)" if "fixed" in name else "HAYIR (adaptif)"
        print(f"{name:<24}{pre:>15}{eff:>7}{steps:>9}{acc:>8.3f}"
              f"{acc/eff*100:>15.3f}", flush=True)


def _paired_report(label, a, b, name_a, name_b):
    """Eşleşmiş fark: bootstrap CI + kesin Wilcoxon. n<6'da p<0.05 İMKANSIZ olduğu
    için min_two_sided_p da basılır (stats.py'nin dürüstlük sözleşmesi)."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    d = st.paired_bootstrap_diff(a, b)
    w = st.wilcoxon_signed_rank(a, b)
    zero = "0 DIŞI ✓" if d["excludes_zero"] else "0 içeriyor (fark desteklenmiyor)"
    print(f"  {label}: Δ({name_a}−{name_b}) = {d['mean_diff']:+.3f}  "
          f"CI[{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}] ({zero})")
    print(f"      Wilcoxon p = {w['p_two_sided']:.4f}  "
          f"(n={w['n_effective']}, bu n'de ulaşılabilir min p = "
          f"{w['min_two_sided_p']:.4f})")
    if abs(w["p_two_sided"] - w["min_two_sided_p"]) < 1e-12:
        print("      ⚠ p, bu örneklem boyutunda ulaşılabilir TABAN değerdir — "
              "'p<0.05' değil, 'tüm tohumlarda aynı yönde' diye rapor edin.")


def report(all_legacy, all_matched, n_seeds):
    """Tek veya çok tohumlu sonuç raporu (kaynak: canlı koşum ya da JSONL)."""
    if n_seeds == 1:
        show(all_legacy[0], "LEGACY tablo (eski protokol — BİLİMSEL OLARAK GEÇERSİZ)",
             "  Fixed baseline'lar sabit EPOCHS alır, adaptive büyüme turlarında EKSTRA\n"
             "  epoch alır. Bütçe sütunu farkı gösterir. Sadece geçmiş sonuçlarla\n"
             "  karşılaştırma için basılıyor — bu tabloya dayanarak iddia KURMAYIN.")
        show(all_matched[0], "EŞLEŞMELİ tablo (raporlanacak olan)",
             "  Her fixed baseline, adaptive'in GÖREV BAŞINA harcadığı gradyan adımının\n"
             "  aynısını alır → tek değişken kapasite tahsisi. fixed_oracle, adaptive'in\n"
             "  BULDUĞU etkin nöron sayısına eşit sabit ağdır ('doğru boyutu bilseydik').")
    else:
        for tag, runs in [("LEGACY (geçersiz)", all_legacy),
                          ("EŞLEŞMELİ (raporlanacak)", all_matched)]:
            print(f"\n{'='*78}\n{n_seeds} TOHUM ORTALAMASI — {tag}\n{'='*78}")
            names = [r[0] for r in runs[0]]
            print(f"{'yöntem':<24}{'etkin':>7}{'bütçe':>9}{'ACC ort±std':>18}"
                  f"{'her tohum':>34}")
            for j, nm in enumerate(names):
                accs = [r[j][1] for r in runs]
                eff = int(np.mean([r[j][2] for r in runs]))
                bud = int(np.mean([r[j][3] for r in runs]))
                print(f"{nm:<24}{eff:>7}{bud:>9}"
                      f"{np.mean(accs):>11.3f}±{np.std(accs):.3f}"
                      f"{str([round(x,3) for x in accs]):>34}")

        print(f"\n{'='*78}\nEŞLEŞMİŞ ANLAMLILIK — eşleşmeli protokolde\n{'='*78}")
        names = [r[0] for r in all_matched[0]]
        ad = [r[0][1] for r in all_matched]                    # NOW-A_adaptive
        for j, nm in enumerate(names):
            if j == 0:
                continue
            _paired_report(nm, ad, [r[j][1] for r in all_matched],
                           "adaptive", nm.split()[0])

    print(f"\n{'='*78}\nNASIL OKUNMALI — 6 tohumlu eşleşmeli turun söylediği\n{'='*78}")
    print("""
  1) Yetersiz provizyon GERÇEKTEN çöker.
     fixed_small (48 nöron) eşit bütçeyle bile adaptive'in çok altında kalır
     (Δ=+0.34, CI 0'ı dışlar). Kapasite önemli — bu kısım sağlam.

  2) Adaptive, 1.6–3× daha BÜYÜK sabit ağlarla ACC'de EŞİT.
     ~193 etkin nöronla fixed_large (300) ve fixed_xlarge (600) ile fark
     istatistiksel olarak yok (CI 0'ı içeriyor). Parametre verimliliği gerçek;
     "daha yüksek doğruluk" iddiası DEĞİL, "aynı doğruluk, daha az nöron".

  3) Üniform tahsis + apoptoz YOK olan sabit ağı geçiyor (fixed_oracle, Δ=+0.09).
     Ama bu farkın kaynağı 'talep-güdümlü tahsis' DEĞİL:

  4) ⚠ AYRIŞTIRMA SONUCU — fixed_prune adaptive'e denk (CI 0'ı içeriyor).
     Aynı toplam kapasiteyi ÜNİFORM açıp aynı apoptozu uygulamak, adaptive'in
     sonucunu YAKALIYOR. Yani bu arenada işi yapan mekanizma **büyüt-sonra-buda**
     (aşırı-provizyon + aktiviteye bağlı budama), talep-güdümlü non-üniform
     büyüme DEĞİL. B2 apoptoz bulgusu asıl taşıyıcı; C3'ün katkısı ondan ayrı
     bir doğruluk kazancı değildir.

  5) Adaptive'in geriye kalan — ve savunulabilir — değeri:
     fixed_prune'un çalışması için "görev başına 83 nöron aç" denmesi gerekir.
     Açık-uçlu akışta bu sayı BİLİNMEZ. Adaptive onu veriden bulur
     (ör. [100, 60, 80, 120, 40, 100]). İddia budur: kapasite seçimini bir
     hiperparametreden çalışma-zamanı davranışına çevirmek — doğruluk üstünlüğü
     değil, hiperparametre ortadan kaldırma.

  LEGACY tablo yalnız tarihsel karşılaştırma içindir; bütçesi eşleşmemiştir ve
  ona dayanan eski "sabit kapasite hiçbir bütçede yakalayamıyor" ifadesi YANLIŞTI.
""")


def main():
    if AGGREGATE:                                  # diskteki tohumları birleştir
        recs = load_jsonl(AGGREGATE)
        print(f"{AGGREGATE}: {len(recs)} tohum "
              f"({[r['seed'] for r in recs]}), model={recs[0]['model']}")
        report([r["legacy"] for r in recs], [r["matched"] for r in recs], len(recs))
        return

    print(f"Açık-uçlu akış | {N_TASKS} görev × {CLS_PER_TASK} sınıf = {N_CLASSES} "
          f"sınıf | toplam sınıf sayısı ÖNCEDEN bilinmiyor | seeds={SEEDS}", flush=True)
    t0 = time.time()
    all_legacy, all_matched = [], []
    for s in SEEDS:
        lg, mt = run_one_seed(s, t0)
        all_legacy.append(lg); all_matched.append(mt)
    report(all_legacy, all_matched, len(SEEDS))


if __name__ == "__main__":
    main()
