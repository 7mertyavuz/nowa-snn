"""F1.6 — Bütçe-eşleşmeli ablation matrisi: hangi bileşen ne kadar taşıyor?

NEDEN ŞİMDİ. `fixed_prune` bulgusundan sonra bu tablo hikâyenin merkezi:
bütçe eşitlendiğinde adaptive'in doğruluk üstünlüğü kalmıyor ve taşıyıcı
mekanizmanın **büyüt-sonra-buda** olduğu görülüyor. O hâlde asıl soru şu:
*döngüdeki her bileşen tek tek çıkarıldığında ne kaybediyoruz?*

`ablation_matrix.py`'den farkı: o dosya mekanizmaları ayrı kaynaklardan derlenmiş
bir ÖZET tablosunda toplar (canlı + atıf satırları). Bu dosya hepsini **tek
arenada, tek koşumda, bütçe-eşleşmeli ve çok tohumlu** ölçer.

BÜTÇE SÖZLEŞMESİ (engineering methodology rule). Önce tam (full) yöntem koşar; harcadığı GÖREV BAŞINA
gradyan adımı ölçülür ve **her ablation aynı bütçeyi alır**. Aksi halde "replay'i
kapattık, doğruluk düştü" sonucu replay'in değil, daha az/çok eğitimin eseri
olabilirdi. Bütçe sütunu her satırda basılır; yayılım >%5 ise tablo geçersizdir.

ABLATION EKSENLERİ (her biri TEK bileşeni kapatır):
  full            — hepsi açık (referans)
  no_grow         — nörogenez yok: kapasite baştan sabit (= full'ün ulaştığı toplam),
                    üniform açılır. "Talep-güdümlü büyüme" bileşenini çıkarır.
  no_prune        — apoptoz yok: büyür ama budamaz. B2'nin katkısını izole eder.
  no_freeze       — grow-freeze yok (n_frozen=0): eski nöronlar da güncellenir.
                    Yapısal izolasyonun unutmaya karşı katkısını ölçer.
  no_replay       — ER tamponu yok. Replay'in katkısını ölçer.
  no_replay_no_freeze — HER İKİSİ kapalı. Aşağıdaki etkileşim sorununu çözer.

⚠ TEK-SEFERDE-BİR-BİLEŞEN ABLATION ETKİLEŞİMİ GÖREMEZ
`no_freeze` ölçülürken **replay AÇIKTI**. Donmanın katkısı görünmedi — ama bu
"izolasyon gereksiz" mi, yoksa "replay zaten aynı işi yaptığı için gereksiz" mi
demek? İkisi çok farklı sonuçlar ve tek-eksenli tablo bunları ayıramaz.

Gerekli olan 2×2:

                  replay AÇIK          replay KAPALI
    freeze AÇIK   full                 no_replay
    freeze KAPALI no_freeze            no_replay_no_freeze   ← eksikti

Eğer `no_replay_no_freeze` < `no_replay` ise, donma replay'siz rejimde GERÇEKTEN
bir şey yapıyor demektir ve yapısal izolasyon iddiası o rejimde ayakta kalır.
Eşitse, izolasyonun bu arenada doğruluk faydası yoktur (sertifikaları hâlâ
geçerlidir — onlar bit-düzeyi bir garantiyi kanıtlar, doğruluk faydası değil).

NOT — bu, E2 hattındaki bölge-routing izolasyonundan FARKLI bir mekanizmadır.
E2 (`test_locality_certificate.py`) replay'siz yapısal izolasyonu ayrı bir mimariyle
kurar; buradaki grow-freeze onun basitleştirilmiş hâlidir. Bu tablonun sonucu E2
hattı hakkında doğrudan bir şey söylemez.

NOT — homeostaz bu arenada YOK. `ScaledSNN` homeostatik ölçekleme içermez (o
`core.py`'de yaşıyor ve `ablation_matrix.py`'de canlı ölçülüyor). Bu tabloya
uydurma bir satır eklemektense eksikliği yazmak doğrusudur.

Çalıştır:
    python ablation_budget.py            # tohum 0,1,2
    python ablation_budget.py 0 1 2 3 4 5
"""
import sys
import time

import _console_utf8  # noqa: F401
import numpy as np

import moat_aggregate as agg
import run_openended as oe
import stats as st
from run_openended import (BUF_CAP, Budget, Reservoir, _batch, _learn, _prune_new_block,
                           eval_acc, make_net)
from snn_scaled import onehot
from temporal_task import make_temporal

SEEDS = [int(s) for s in sys.argv[1:] if s.isdigit()] or [0, 1, 2]


def _argval(flag):                          # I3: argparse'sız basit flag okuma (mevcut stil)
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


JSON_OUT = _argval("--json")
AGGREGATE = _argval("--aggregate")

VARIANTS = [
    # (etiket, grow, prune, freeze, replay)
    ("full (hepsi açık)", True, True, True, True),
    ("no_grow (üniform kapasite)", False, True, True, True),
    ("no_prune (apoptoz yok)", True, False, True, True),
    ("no_freeze (izolasyon yok)", True, True, False, True),
    ("no_replay (ER yok)", True, True, True, False),
    # 2×2'nin eksik hücresi: freeze ve replay'in İKİSİ birden kapalı. Bu satır
    # olmadan "izolasyon gereksiz" ile "replay varken izolasyon gereksiz"
    # ayrıştırılamaz (bkz. modül başındaki etkileşim notu).
    ("no_replay_no_freeze (ikisi de yok)", True, True, False, False),
]


class _NoReplay:
    """Replay kapalı: aynı arayüz, hep boş döner (kod yolu değişmesin diye)."""

    def add(self, X, y):
        pass

    def sample(self, k):
        return None, None


def run_variant(Xtr, ytr, Xte, yte, dm, seed, grow=True, prune=True,
                freeze=True, replay=True, task_budget=None, fixed_block=None):
    """Tek ablation koşumu. `task_budget` verilirse görev başına o kadar gradyan
    adımı harcanır (bütçe eşleşmesi); verilmezse full'ün doğal bütçesi ölçülür."""
    oe.SEED = seed
    cap = oe.N_TASKS * oe.GROW_CAP + oe.GROW_CAP
    net = make_net(cap)
    buf = Reservoir(BUF_CAP, seed) if replay else _NoReplay()
    rng = np.random.default_rng(seed)
    budget = Budget()
    pruned = 0
    log = []

    def train_pass(X, y, order, nf):
        """`run_openended.run_adaptive`'in train_pass'ı ile BİREBİR aynı yapı —
        ablation'ların referansı canonical yöntemden sapmasın diye."""
        nonlocal spent
        for i in range(0, len(order), oe.BATCH):
            if target is not None and spent >= target:
                return
            xb, yb = _batch(X, y, order, i, buf)
            _learn(net, xb, yb, dm, nf, budget)
            spent += len(xb)

    for ti, c in enumerate(oe.TASKS):
        m = np.isin(ytr, c)
        X, y = Xtr[m], ytr[m]
        nf = net.n if freeze else 0          # freeze kapalıysa hiçbir satır donmaz
        lo = net.n
        target = task_budget[ti] if task_budget is not None else None
        spent = 0

        if grow:
            # talep-güdümlü büyüme: yetersizlikle büyü (run_adaptive ile aynı)
            grown = 0
            while grown < oe.GROW_CAP:
                net.grow(oe.GROW_BLOCK, n_frozen=nf)
                grown += oe.GROW_BLOCK
                train_pass(X, y, rng.permutation(len(X))[:600], nf)
                ta, _ = net.run(X[:400], onehot(y[:400], oe.N_CLASSES), dm, learn=False)
                if ta >= oe.GROW_ACC or (target is not None and spent >= target):
                    break
            log.append(grown)
        else:
            # nörogenez yok: görev başına SABİT blok (full'ün ortalama bloğu)
            net.grow(fixed_block, n_frozen=nf)
            log.append(fixed_block)

        # kalan bütçeyi (ya da EPOCHS-1 geçişi) harca
        ep = 0
        while (spent < target) if target is not None else (ep < oe.EPOCHS - 1):
            train_pass(X, y, rng.permutation(len(X)), nf)
            ep += 1

        buf.add(X, y)
        if prune:
            pruned += _prune_new_block(net, X, dm, lo, net.n)
        budget.close_task()

    eff = net.n - pruned
    return eval_acc(net, dm, Xte, yte), net.n, eff, budget, log


def main():
    if AGGREGATE:                           # I3: biriken chunk'ları oku, 2×2 özetle, çık
        agg.print_ablation(agg.load_jsonl(AGGREGATE), title=f"2×2 ablation — birleşik ({AGGREGATE})")
        return
    print("=" * 88)
    print("F1.6 — BÜTÇE-EŞLEŞMELİ ABLATION MATRİSİ")
    print("=" * 88)
    print(f"Arena: açık-uçlu akış, {oe.N_TASKS} görev × {oe.CLS_PER_TASK} sınıf | "
          f"tohumlar={SEEDS}")
    print("Protokol: full ÖNCE koşar; her ablation onun GÖREV BAŞINA bütçesini alır.\n")

    t0 = time.time()
    acc = {v[0]: [] for v in VARIANTS}
    eff = {v[0]: [] for v in VARIANTS}
    bud = {v[0]: [] for v in VARIANTS}

    for seed in SEEDS:
        Xtr, ytr = make_temporal(n_classes=oe.N_CLASSES, n_ch=oe.NCH, T=oe.T,
                                 per_class=oe.PER_CLASS, seed=seed)
        Xte, yte = make_temporal(n_classes=oe.N_CLASSES, n_ch=oe.NCH, T=oe.T,
                                 per_class=40, seed=seed + 100)
        dm = np.zeros(oe.T); dm[int(oe.T * 0.6):] = 1.0

        # 1) full: bütçe referansı
        a, tot, e, b, log = run_variant(Xtr, ytr, Xte, yte, dm, seed)
        tb = b.per_task
        fixed_block = max(1, int(round(tot / oe.N_TASKS)))
        acc["full (hepsi açık)"].append(a); eff["full (hepsi açık)"].append(e)
        bud["full (hepsi açık)"].append(b.total)
        rec = {"seed": seed, "full": round(a, 4)}   # I3: tohum başına JSONL kaydı
        print(f"  [tohum {seed}] full acc={a:.3f} etkin={e} bütçe={b.total} "
              f"büyüme={log} ({time.time()-t0:.0f}s)", flush=True)

        # 2) ablationlar — AYNI görev-başı bütçeyle
        for label, g, p, f, r in VARIANTS[1:]:
            a2, _t2, e2, b2, _l2 = run_variant(
                Xtr, ytr, Xte, yte, dm, seed, grow=g, prune=p, freeze=f, replay=r,
                task_budget=tb, fixed_block=fixed_block)
            acc[label].append(a2); eff[label].append(e2); bud[label].append(b2.total)
            rec[label.split()[0]] = round(a2, 4)    # kısa anahtar: no_grow / no_replay_no_freeze ...
            print(f"             {label:<28} acc={a2:.3f} etkin={e2} "
                  f"bütçe={b2.total} ({time.time()-t0:.0f}s)", flush=True)
        if JSON_OUT:
            agg.append_jsonl(JSON_OUT, rec)

    # --- tablo ---
    print("\n" + "-" * 88)
    print(f"{'varyant':<30}{'etkin':>7}{'bütçe':>9}{'ACC ort±std':>18}"
          f"{'Δ(full − X)':>14}{'eşleşmiş CI':>22}")
    print("-" * 88)
    full = np.array(acc["full (hepsi açık)"], np.float64)
    for label, *_ in VARIANTS:
        a = np.array(acc[label], np.float64)
        line = (f"{label:<30}{int(np.mean(eff[label])):>7}"
                f"{int(np.mean(bud[label])):>9}{a.mean():>11.3f}±{a.std():.3f}")
        if label.startswith("full"):
            print(line + f"{'—':>14}{'— (referans)':>22}")
            continue
        d = st.paired_bootstrap_diff(full, a)
        zero = "0 DIŞI ✓" if d["excludes_zero"] else "0 içinde"
        print(line + f"{d['mean_diff']:>+14.3f}"
                     f"   [{d['ci_lo']:+.3f},{d['ci_hi']:+.3f}] {zero}")
        # L4: aykırı-tohum duyarlılığı — bir tohumun çıkarılması `excludes_zero`'yu
        # çeviriyorsa bu satır kesinleştirilmez (engineering methodology rule).
        for ln in agg.fmt_loo(agg.leave_one_out(full, a, SEEDS), f"full − {label}"):
            print(ln)
    print("-" * 88)

    buds = [np.mean(bud[v[0]]) for v in VARIANTS]
    spread = max(buds) / max(1.0, min(buds))
    ok = "✓ eşleşme tuttu" if spread <= 1.05 else "✗ EŞLEŞME BOZUK — TABLO GEÇERSİZ"
    print(f"Bütçe yayılımı = {spread:.3f}× ({ok}; kabul eşiği ≤1.05)")
    print("\nNOT: homeostaz bu arenada yok (ScaledSNN içermiyor); canlı homeostaz")
    print("ablasyonu `ablation_matrix.py`'de core.py üstünde ölçülüyor.")
    print("=" * 88)


if __name__ == "__main__":
    main()
