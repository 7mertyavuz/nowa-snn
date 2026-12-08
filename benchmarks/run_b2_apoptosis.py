"""
B2 — apoptoz: nörogenezin parametre-verimliliğinin ispatı (yol haritası Kapı A).

Güçlü hibrit (grow +100/görev + ham ER replay, CE) üzerine, her görev sonunda
YENİ nöronlardan en düşük-aktiviteli fraksiyon p budanır. Aktivite ölçüsü
f = Σ_{karar} zbo ortalaması (≈ karar penceresinde ateşleme; 0 => ölü). Budama:
head sütunu + tekrarlayan-çıkış ağırlığı sıfırlanır => nöron sessiz katkı verir.
Etkin nöron = toplam − budanan. Ölçülen: final class-IL ACC vs etkin nöron sayısı.

Bulgu (3 seed): p=0.5 => 0.789±0.011 @ 250 etkin nöron; baseline (p=0) =>
0.773±0.036 @ 500. Yani büyüme aşırı-provizyon; apoptoz parametreyi yarıya
indirirken doğruluğu koruyor/artırıyor ve varyansı 3× azaltıyor.

Kullanım:
    python3 run_b2_apoptosis.py <seed> <p>      # ör: python3 run_b2_apoptosis.py 0 0.5
"""
import json
import sys
import time

import numpy as np

from snn_scaled import ScaledSNN, latency_encode, load_mnist, onehot

F = np.float32
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
N_PER, EPOCHS, BATCH, BUF, T = 4000, 3, 100, 500, 20
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
P = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5   # budama oranı (yeni nöronların)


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

    def sacc(X, y, bs=500):
        h = 0
        for i in range(0, len(X), bs):
            a, _ = net.run(latency_encode(X[i:i + bs], T), onehot(y[i:i + bs], 10),
                           dm, learn=False)
            h += a * len(X[i:i + bs])
        return h / len(X)

    net = ScaledSNN(784, 10, capacity=600, seed=SEED, lr=5e-3, w_in_gain=5.0)
    buf = Reservoir(BUF, SEED)
    t0 = time.time(); pruned_total = 0
    print(f"B2 apoptoz | seed={SEED} p={P}", flush=True)
    for ti, c in enumerate(TASKS):
        X, y = task_data(c)
        nf = net.n; net.grow(100, n_frozen=nf)
        new_lo, new_hi = nf, net.n
        for ep in range(EPOCHS):
            order = rng.permutation(len(X))
            for i in range(0, len(order), BATCH):
                xb, yb = X[order[i:i + BATCH]], y[order[i:i + BATCH]]
                rx, ry = buf.sample(len(xb))
                if rx is not None:
                    xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
                net.run(latency_encode(xb, T), onehot(yb, 10), dm,
                        learn=True, n_frozen=nf, loss="ce")
        buf.add(X, y)
        # apoptoz: yeni nöronların aktivitesini ölç, en düşük p'yi buda
        if P > 0:
            act = net.features(latency_encode(X[:1000], T), dm).mean(0)  # (net.n,)
            na = act[new_lo:new_hi]
            kth = int(P * len(na))
            dead = new_lo + np.argsort(na)[:kth]
            net.heads[0][:, dead] = 0.0                    # sınıflandırmaya katkı yok
            net.W[:net.n, net.n_in + dead] = 0.0           # başka nörona etki yok
            pruned_total += len(dead)
        acc = sacc(Xte, yte)
        print(f"  task{ti} ACC={acc:.3f} etkin_nöron={net.n - pruned_total} "
              f"t={time.time()-t0:.0f}s", flush=True)
    eff = net.n - pruned_total
    print(f"RESULT p={P} ACC={acc:.3f} toplam={net.n} etkin={eff} budandı={pruned_total}",
          flush=True)
    json.dump({"acc": acc, "total": net.n, "eff": eff, "pruned": pruned_total, "p": P},
              open(f"/tmp/b2_seed{SEED}_p{P}.json", "w"))


if __name__ == "__main__":
    main()
