"""
continual_metrics.py — Track C: sürekli-öğrenme metrikleri (BWT / FWT + drift).

Split-MNIST class-IL akışında (5 görev, tek head) tam DOĞRULUK MATRİSİ R[i][j]'yi
(görev j'nin görev i eğitildikten SONRAKİ doğruluğu) çıkarır ve literatür-standart
metrikleri hesaplar (Lopez-Paz & Ranzato, GEM):

  Final ACC = ortalama_j R[T-1][j]
  BWT (geri-transfer)   = ort_{j<T-1} (R[T-1][j] - R[j][j])   (negatif = unutma)
  FWT (ileri-transfer)  = ort_{j>0}   (R[j-1][j] - b_j)       (b_j = rastgele-init taban)
  Unutma                = ort_j max_i R[i][j] - R[T-1][j]

Ayrıca DRIFT stresi: akışın sonunda görev-0'ı YENİDEN sun (geri-drift / görev tekrarı)
→ tek-görev tazelemeyle ne kadar toparlanıyor (recovery)? Sürekli-uyarlama tezinin
sınav sorusu: eski beceri geri geldiğinde sistem hızla düzeliyor mu?

NOW-A (grow-protect + ER) vs MLP+ER karşılaştırmalı, çok-seed.

Çalıştır:
    python continual_metrics.py                 # snn_grow_er + mlp_er, 3 seed
    CM_SMOKE=1 python continual_metrics.py      # hızlı (küçük veri, 1 seed)
    python continual_metrics.py 0 1 2 3 4       # seçili seed'ler
"""
import os
import sys

import _console_utf8  # noqa: F401  (import-yan-etkisi: Windows utf-8 konsol)
import numpy as np

import run_split_mnist as rsm
from run_split_mnist import ScaledSNN, eval_all, latency_encode, onehot
from snn_scaled import load_mnist

SMOKE = os.environ.get("CM_SMOKE", "0") == "1"
SEEDS = [int(s) for s in sys.argv[1:]] or ([0] if SMOKE else [0, 1, 2])
TASKS = rsm.TASKS
T_STEPS = rsm.T_STEPS


def _snn_baseline_per_task(Xte, yte, seed):
    """Rastgele-init (eğitimsiz) grow-protect SNN'in görev-başı doğruluğu = b_j (FWT)."""
    net = ScaledSNN(784, 10, capacity=500, seed=seed, lr=5e-3, w_in_gain=5.0)
    net.grow(100)
    dm = np.zeros(T_STEPS); dm[T_STEPS // 2:] = 1.0

    def acc(X, y, bs=500):
        hits = 0
        for i in range(0, len(X), bs):
            sp = latency_encode(X[i:i + bs], T_STEPS)
            a, _ = net.run(sp, onehot(y[i:i + bs], 10), dm, learn=False)
            hits += a * len(X[i:i + bs])
        return hits / max(len(X), 1)
    _, per = eval_all(acc, Xte, yte)
    return per


def compute_metrics(hist, baseline_per):
    """hist[i] = (overall, {task: acc}) → R-matrisi + BWT/FWT/forgetting."""
    keys = [str(c) for c in TASKS]
    T = len(TASKS)
    R = np.array([[hist[i][1][k] for k in keys] for i in range(T)])  # R[i][j]
    final = R[T - 1].mean()
    bwt = np.mean([R[T - 1][j] - R[j][j] for j in range(T - 1)])
    b = np.array([baseline_per[k] for k in keys])
    fwt = np.mean([R[j - 1][j] - b[j] for j in range(1, T)])
    forget = np.mean([R[:, j].max() - R[T - 1][j] for j in range(T)])
    return {"R": R, "final": final, "bwt": bwt, "fwt": fwt, "forget": forget}


def drift_recovery(Xtr, ytr, Xte, yte, seed, rng):
    """Geri-drift: akış sonunda görev-0'ı 1 epoch yeniden sun. Öncesi/sonrası
    görev-0 doğruluğu → toparlanma (recovery)."""
    net = ScaledSNN(784, 10, capacity=500, seed=seed, lr=5e-3, w_in_gain=5.0)
    from run_split_mnist import Reservoir, task_data
    buf = Reservoir(rsm.BUF_CAP, seed=seed)
    dm = np.zeros(T_STEPS); dm[T_STEPS // 2:] = 1.0

    def acc(X, y, bs=500):
        hits = 0
        for i in range(0, len(X), bs):
            sp = latency_encode(X[i:i + bs], T_STEPS)
            a, _ = net.run(sp, onehot(y[i:i + bs], 10), dm, learn=False)
            hits += a * len(X[i:i + bs])
        return hits / max(len(X), 1)

    for ti, classes in enumerate(TASKS):
        X, y = task_data(Xtr, ytr, classes, rng)
        n_frozen = net.n
        net.grow(100, n_frozen=n_frozen)
        for ep in range(rsm.EPOCHS):
            order = rng.permutation(len(X))
            for i in range(0, len(order), rsm.BATCH):
                xb, yb = X[order[i:i + rsm.BATCH]], y[order[i:i + rsm.BATCH]]
                rx, ry = buf.sample(len(xb))
                if rx is not None:
                    xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
                sp = latency_encode(xb, T_STEPS)
                net.run(sp, onehot(yb, 10), dm, learn=True, n_frozen=n_frozen, loss="ce")
        buf.add(X, y)

    m0 = np.isin(yte, TASKS[0])
    before = acc(Xte[m0], yte[m0])
    # görev-0'ı yeniden sun (geri-drift), 1 epoch, koruma yok (tazeleme)
    X0, y0 = task_data(Xtr, ytr, TASKS[0], rng)
    order = rng.permutation(len(X0))
    for i in range(0, len(order), rsm.BATCH):
        xb, yb = X0[order[i:i + rsm.BATCH]], y0[order[i:i + rsm.BATCH]]
        sp = latency_encode(xb, T_STEPS)
        net.run(sp, onehot(yb, 10), dm, learn=True, n_frozen=0, loss="ce")
    after = acc(Xte[m0], yte[m0])
    return before, after


def main():
    if SMOKE:
        rsm.N_PER_TASK = 400
        rsm.EPOCHS = 1
    Xtr, ytr, Xte, yte = load_mnist()
    print(f"continual_metrics | seeds={SEEDS} | görev={len(TASKS)} "
          f"N/görev={rsm.N_PER_TASK} ep={rsm.EPOCHS}", flush=True)

    methods = {"snn_grow_er": lambda rng: rsm.run_snn(True, Xtr, ytr, Xte, yte, rng),
               "mlp_er": lambda rng: rsm.run_mlp("er", Xtr, ytr, Xte, yte, rng)}
    if SMOKE:
        methods = {"snn_grow_er": methods["snn_grow_er"]}

    agg = {m: {"final": [], "bwt": [], "fwt": [], "forget": []} for m in methods}
    drift = {"before": [], "after": []}

    for seed in SEEDS:
        rsm.SEED = seed
        for m, fn in methods.items():
            rng = np.random.default_rng(seed)
            hist = fn(rng)
            base = _snn_baseline_per_task(Xte, yte, seed) if m.startswith("snn") \
                else _mlp_baseline_per_task(Xte, yte, seed)
            mt = compute_metrics(hist, base)
            for k in ("final", "bwt", "fwt", "forget"):
                agg[m][k].append(mt[k])
            print(f"  [seed {seed}] {m:12s} final={mt['final']:.3f} "
                  f"BWT={mt['bwt']:+.3f} FWT={mt['fwt']:+.3f} forget={mt['forget']:.3f}",
                  flush=True)
        if not SMOKE:
            b, a = drift_recovery(Xtr, ytr, Xte, yte, seed, np.random.default_rng(seed))
            drift["before"].append(b); drift["after"].append(a)
            print(f"  [seed {seed}] geri-drift görev-0: {b:.3f} → {a:.3f} "
                  f"(1-epoch tazeleme toparlanması)", flush=True)

    print("\n" + "=" * 84)
    print(f"{'yöntem':<14}{'Final ACC':>16}{'BWT':>14}{'FWT':>14}{'Unutma':>14}")
    print("-" * 84)
    for m in methods:
        def ms(k):
            v = np.array(agg[m][k]); return f"{v.mean():+.3f}±{v.std():.3f}"
        v = np.array(agg[m]["final"])
        print(f"{m:<14}{v.mean():.3f}±{v.std():.3f}   {ms('bwt'):>11}{ms('fwt'):>14}"
              f"{ms('forget'):>14}")
    print("-" * 84)
    if drift["before"]:
        b = np.array(drift["before"]); a = np.array(drift["after"])
        print(f"Geri-drift toparlanma (görev-0): {b.mean():.3f} → {a.mean():.3f} "
              f"(+{(a-b).mean():.3f}) — 1 epoch tazeleme; eski beceri geri gelince hızlı düzelir.")
    print("BWT<0 = unutma (replay hafifletir); FWT>0 = ileriye olumlu transfer.")
    print("=" * 84)


def _mlp_baseline_per_task(Xte, yte, seed):
    from run_split_mnist import MLP
    net = MLP(seed=seed)
    _, per = eval_all(net.acc, Xte, yte)
    return per


if __name__ == "__main__":
    main()
