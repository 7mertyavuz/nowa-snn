"""
Adaptif tetikleme — elle p yok (B2'nin otomatik hali).

İki mekanizma:
  (1) Büyüme YETERSİZLİKLE tetiklenir: her görevde GROW_BLOCK'luk nöron ekleyip
      yeni-görev train-acc'i ölç; GROW_ACC eşiğini aşınca dur (GROW_CAP'e kadar).
      Kolay görev az, zor görev çok nöron alır — sabit +100 yerine veri-güdümlü.
  (2) Apoptoz AKTİVİTE EŞİĞİYLE otomatik sayar: yeni nöronlardan
      act = mean(f=Σ_karar zbo) < alpha*medyan(act) olanları buda. Budama oranı
      elle değil, aktivite dağılımıyla belirlenir.

Bulgu (α=1.5, 3 seed): 0.789±0.010 @ 220±24 etkin nöron — en iyi elle-ayarlı sabit
budamanın (p=0.5: 0.789 @ 250) doğruluğunu daha az parametreyle ve otomatik yakalar.

Kullanım:
    python3 run_adaptive.py <seed> <alpha>      # ör: python3 run_adaptive.py 0 1.5
"""
import json
import sys
import time

import numpy as np

from snn_scaled import ScaledSNN, latency_encode, load_mnist, onehot

F = np.float32
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
N_PER, EPOCHS, BATCH, BUF, T = 4000, 3, 100, 500, 20
GROW_BLOCK, GROW_CAP, GROW_ACC = 20, 120, 0.97   # adaptif büyüme
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5   # apoptoz eşik çarpanı


class Reservoir:
    def __init__(self, cap, seed):
        self.cap = cap; self.X = []; self.y = []
        self.rng = np.random.default_rng(seed); self.seen = 0

    def add(self, X, y):
        for i in range(len(X)):
            self.seen += 1
            if len(self.X) < self.cap:
                self.X.append(X[i]); self.y.append(y[i])
            else:
                j = self.rng.integers(0, self.seen)
                if j < self.cap:
                    self.X[j] = X[i]; self.y[j] = y[i]

    def sample(self, k):
        if not self.X:
            return None, None
        idx = self.rng.integers(0, len(self.X), k)
        return np.stack([self.X[i] for i in idx]), np.array([self.y[i] for i in idx])


def main():
    Xtr, ytr, Xte, yte = load_mnist()
    rng = np.random.default_rng(SEED)
    dm = np.zeros(T); dm[T // 2:] = 1.0

    def task_data(c):
        m = np.isin(ytr, c); X, y = Xtr[m], ytr[m]
        idx = rng.choice(len(X), min(N_PER, len(X)), replace=False)
        return X[idx], y[idx]

    def train_batch(X, y, order, nf):
        for i in range(0, len(order), BATCH):
            xb, yb = X[order[i:i + BATCH]], y[order[i:i + BATCH]]
            rx, ry = buf.sample(len(xb))
            if rx is not None:
                xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
            net.run(latency_encode(xb, T), onehot(yb, 10), dm,
                    learn=True, n_frozen=nf, loss="ce")

    def sacc(X, y, bs=500):
        h = 0
        for i in range(0, len(X), bs):
            a, _ = net.run(latency_encode(X[i:i + bs], T), onehot(y[i:i + bs], 10),
                           dm, learn=False)
            h += a * len(X[i:i + bs])
        return h / len(X)

    net = ScaledSNN(784, 10, capacity=800, seed=SEED, lr=5e-3, w_in_gain=5.0)
    buf = Reservoir(BUF, SEED)
    t0 = time.time(); pruned_total = 0; grown_log = []
    globals()['net'] = net; globals()['buf'] = buf  # closure erişimi
    print(f"Adaptif tetikleme | seed={SEED} alpha={ALPHA}", flush=True)
    for ti, c in enumerate(TASKS):
        X, y = task_data(c); nf = net.n
        # (1) adaptif büyüme: yetersizlik tetikli
        grown = 0
        while grown < GROW_CAP:
            net.grow(GROW_BLOCK, n_frozen=nf); grown += GROW_BLOCK
            train_batch(X, y, rng.permutation(len(X))[:1000], nf)
            ta, _ = net.run(latency_encode(X[:500], T), onehot(y[:500], 10),
                            dm, learn=False)
            if ta >= GROW_ACC:
                break
        new_lo, new_hi = nf, net.n; grown_log.append(grown)
        # kalan eğitim
        for ep in range(EPOCHS - 1):
            train_batch(X, y, rng.permutation(len(X)), nf)
        buf.add(X, y)
        # (2) adaptif apoptoz: aktivite eşiğiyle otomatik say
        act = net.features(latency_encode(X[:1000], T), dm).mean(0)
        na = act[new_lo:new_hi]; med = np.median(na)
        dead = new_lo + np.where(na < ALPHA * med)[0]
        net.heads[0][:, dead] = 0.0
        net.W[:net.n, net.n_in + dead] = 0.0
        pruned_total += len(dead)
        acc = sacc(Xte, yte)
        print(f"  task{ti} büyüdü={grown} budandı={len(dead)} "
              f"etkin={net.n - pruned_total} ACC={acc:.3f} t={time.time()-t0:.0f}s",
              flush=True)
    eff = net.n - pruned_total
    print(f"RESULT alpha={ALPHA} ACC={acc:.3f} toplam={net.n} etkin={eff} "
          f"büyüme={grown_log}", flush=True)
    json.dump({"acc": acc, "eff": eff, "total": net.n, "grown": grown_log,
               "alpha": ALPHA},
              open(f"/tmp/adap_seed{SEED}_a{ALPHA}.json", "w"))


if __name__ == "__main__":
    main()
