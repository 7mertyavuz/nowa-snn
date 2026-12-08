"""
SHD class-incremental learning — Gate A'nın YENİ tanımı (gerçek zamansal veri).

docs/history/GELISTIRME_PLANI_v3.md · Sütun 1: statik MNIST'i bırak, savaşı SNN'in doğal olduğu
event/zamansal sahada ver. Bu koşum, C1'in (sentetik zamansal) GERÇEK-veri halidir
ve NOW-A'in class-IL protokolünü (Split-MNIST'le aynı: tek head, test'te görev etiketi
yok) gerçek SHD üzerinde çalıştırır.

20 sınıf → görevlere bölünür (varsayılan 5 görev × 4 sınıf), sırayla öğrenilir.
Metrik: tüm görevler bitince tüm test setinde toplam ACC + ortalama unutma.

Yöntemler:
  rate_mlp_er : zaman-toplamı (rate) özniteliğinde MLP + ER replay. "SNN gereksiz
                mi?" baseline'ı — bilgi zamansalsa bu düşük kalmalı (krş. C1: oran
                0.32). SHD'de yüksekse SNN gereksiz demektir; düşükse tez doğrulanır.
  snn_grow_er : NOW-A grow-protect + ER (sabit +blok/görev). Hibrit referans.
  snn_adaptive: adaptif büyüme (yetersizlik-tetikli) + apoptoz (aktivite-eşikli) —
                NOW-A'in MOAT'ı: runtime yapısal-plastisite. Etkin nöronu raporlar.

Veri: data/shd_train.h5 + data/shd_test.h5 (yoksa hata; indirme talimatı shd_data).
Test/hızlı doğrulama için: `python3 run_shd_cil.py synthetic` → sentetik SHD üretir,
tüm hattı uçtan uca koşar (gerçek veri gelmeden pipeline kanıtı).

Kullanım:
    python3 run_shd_cil.py                 # gerçek SHD, tüm yöntemler, seed 0
    python3 run_shd_cil.py synthetic       # sentetik SHD ile uçtan uca test
    python3 run_shd_cil.py <seed> <method> # tek yöntem
"""
import os
import sys
import tempfile
import time

import numpy as np

from shd_data import load_shd, load_shd_h5, make_synthetic_shd
from snn_scaled import ScaledSNN, onehot

F = np.float32
N_CLASSES = 20
N_TASKS = 5                         # 5 görev × 4 sınıf
NB_STEPS = 100
BUF_CAP = 500
EPOCHS = 3
BATCH = 100
GROW_BLOCK, GROW_CAP, GROW_ACC = 20, 160, 0.90    # adaptif büyüme
ALPHA = 1.5                                        # apoptoz eşik çarpanı


def class_split(n_classes=N_CLASSES, n_tasks=N_TASKS):
    per = n_classes // n_tasks
    return [tuple(range(i * per, (i + 1) * per)) for i in range(n_tasks)]


# ---------------------------------------------------------------- replay tamponu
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


# ---------------------------------------------------------------- rate-MLP
class MLP:
    def __init__(self, n_in, h=256, n_out=N_CLASSES, lr=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, h)).astype(F)
        self.b1 = np.zeros(h, F)
        self.W2 = rng.normal(0, np.sqrt(2 / h), (h, n_out)).astype(F)
        self.b2 = np.zeros(n_out, F)
        self.lr = lr; self.n_out = n_out
        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]; self.t = 0

    def fwd(self, X):
        h = np.maximum(X @ self.W1 + self.b1, 0)
        return h, h @ self.W2 + self.b2

    def step(self, X, y):
        B = len(X); h, lo = self.fwd(X)
        p = np.exp(lo - lo.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        d = (p - onehot(y, self.n_out)) / B
        g = [X.T @ ((d @ self.W2.T) * (h > 0)), ((d @ self.W2.T) * (h > 0)).sum(0),
             h.T @ d, d.sum(0)]
        self.t += 1; b1, b2, e = 0.9, 0.999, 1e-8
        for p_, gg, m, v in zip(self.params, g, self.m, self.v):
            m[:] = b1 * m + (1 - b1) * gg
            v[:] = b2 * v + (1 - b2) * gg * gg
            p_ -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + e)

    def acc(self, X, y):
        _, lo = self.fwd(X)
        return float(np.mean(lo.argmax(1) == y))


# ---------------------------------------------------------------- yardımcı
def eval_all(acc_fn, Xte, yte, tasks):
    per = {}
    for c in tasks:
        m = np.isin(yte, c)
        per[str(c)] = acc_fn(Xte[m], yte[m]) if m.any() else 0.0
    return acc_fn(Xte, yte), per


def summarize(name, hist, tasks):
    final_acc, final_per = hist[-1]
    forg = []
    for ti, c in enumerate(tasks[:-1]):
        forg.append(hist[ti][1][str(c)] - final_per[str(c)])
    print(f"{name:14s} ACC={final_acc:.3f}  unutma={np.mean(forg):.3f}  "
          f"görevler={[f'{final_per[str(c)]:.2f}' for c in tasks]}", flush=True)
    return {"final_acc": final_acc, "avg_forgetting": float(np.mean(forg))}


def task_examples(X, y, classes):
    m = np.isin(y, classes)
    return X[m], y[m]


# ---------------------------------------------------------------- rate-MLP+ER
def run_rate_mlp(Xtr, ytr, Xte, yte, tasks, seed=0):
    n_in = Xtr.shape[2]
    Rtr = Xtr.sum(1); Rte = Xte.sum(1)          # zaman-toplamı (rate) öznitelik
    mu, sd = Rtr.mean(0), Rtr.std(0) + 1e-6
    Rtr = (Rtr - mu) / sd; Rte = (Rte - mu) / sd
    net = MLP(n_in, seed=seed); buf = Reservoir(BUF_CAP, seed)
    rng = np.random.default_rng(seed); hist = []
    for c in tasks:
        X, y = task_examples(Rtr, ytr, c)
        for ep in range(EPOCHS):
            o = rng.permutation(len(X))
            for i in range(0, len(o), BATCH):
                xb, yb = X[o[i:i + BATCH]], y[o[i:i + BATCH]]
                rx, ry = buf.sample(len(xb))
                if rx is not None:
                    xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
                net.step(xb, yb)
        buf.add(X, y)
        hist.append(eval_all(net.acc, Rte, yte, tasks))
    return hist


# ---------------------------------------------------------------- SNN ortak
def make_snn(n_in, cap, seed):
    # w_in_gain=5.0 (MNIST ölçek-ayarıyla aynı) SHD spike-yoğunluğunda en iyi
    # genellemeyi verdi; gerçek SHD'de kısa bir gain taraması önerilir.
    return ScaledSNN(n_in, N_CLASSES, capacity=cap, seed=seed, lr=5e-3, w_in_gain=5.0)


def snn_acc_fn(net, dm):
    def acc(X, y, bs=500):
        if len(X) == 0:
            return 0.0
        h = 0
        for i in range(0, len(X), bs):
            a, _ = net.run(X[i:i + bs], onehot(y[i:i + bs], N_CLASSES), dm, learn=False)
            h += a * len(X[i:i + bs])
        return h / len(X)
    return acc


def run_snn_grow(Xtr, ytr, Xte, yte, tasks, seed=0):
    net = make_snn(Xtr.shape[2], cap=5 * 100, seed=seed)
    buf = Reservoir(BUF_CAP, seed); rng = np.random.default_rng(seed)
    dm = np.zeros(NB_STEPS); dm[int(NB_STEPS * 0.3):] = 1.0
    acc = snn_acc_fn(net, dm); hist = []
    for c in tasks:
        X, y = task_examples(Xtr, ytr, c); nf = net.n
        net.grow(100, n_frozen=nf)
        for ep in range(EPOCHS):
            o = rng.permutation(len(X))
            for i in range(0, len(o), BATCH):
                xb, yb = X[o[i:i + BATCH]], y[o[i:i + BATCH]]
                rx, ry = buf.sample(len(xb))
                if rx is not None:
                    xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
                net.run(xb, onehot(yb, N_CLASSES), dm, learn=True, n_frozen=nf, loss="ce")
        buf.add(X, y)
        hist.append(eval_all(acc, Xte, yte, tasks))
    return hist


def run_snn_adaptive(Xtr, ytr, Xte, yte, tasks, seed=0):
    net = make_snn(Xtr.shape[2], cap=6 * 160, seed=seed)
    buf = Reservoir(BUF_CAP, seed); rng = np.random.default_rng(seed)
    dm = np.zeros(NB_STEPS); dm[int(NB_STEPS * 0.3):] = 1.0
    acc = snn_acc_fn(net, dm); hist = []; pruned = 0; log = []

    def train_pass(X, y, order, nf):
        for i in range(0, len(order), BATCH):
            xb, yb = X[order[i:i + BATCH]], y[order[i:i + BATCH]]
            rx, ry = buf.sample(len(xb))
            if rx is not None:
                xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
            net.run(xb, onehot(yb, N_CLASSES), dm, learn=True, n_frozen=nf, loss="ce")

    for ti, c in enumerate(tasks):
        X, y = task_examples(Xtr, ytr, c); nf = net.n
        grown = 0
        while grown < GROW_CAP:
            net.grow(GROW_BLOCK, n_frozen=nf); grown += GROW_BLOCK
            train_pass(X, y, rng.permutation(len(X))[:1000], nf)
            ta, _ = net.run(X[:500], onehot(y[:500], N_CLASSES), dm, learn=False)
            if ta >= GROW_ACC:
                break
        new_lo, new_hi = nf, net.n; log.append(grown)
        for ep in range(EPOCHS - 1):
            train_pass(X, y, rng.permutation(len(X)), nf)
        buf.add(X, y)
        # adaptif apoptoz: yeni nöronlardan düşük-aktiviteliyi buda
        a_act = net.features(X[:min(1000, len(X))], dm).mean(0)
        na = a_act[new_lo:new_hi]; med = np.median(na) if len(na) else 0.0
        dead = new_lo + np.where(na < ALPHA * med)[0]
        net.heads[0][:, dead] = 0.0
        net.W[:net.n, net.n_in + dead] = 0.0
        pruned += len(dead)
        hist.append(eval_all(acc, Xte, yte, tasks))
        print(f"    [adaptive] task{ti} büyüdü={grown} budandı={len(dead)} "
              f"etkin={net.n - pruned}", flush=True)
    print(f"    [adaptive] toplam={net.n} etkin={net.n - pruned} büyüme={log}",
          flush=True)
    return hist


# ---------------------------------------------------------------- main
def get_data(mode, seed=0):
    if mode == "synthetic":
        d = tempfile.mkdtemp()
        make_synthetic_shd(os.path.join(d, "tr.h5"), n_per_class=120, seed=seed)
        make_synthetic_shd(os.path.join(d, "te.h5"), n_per_class=30, seed=seed + 99)
        Xtr, ytr = load_shd_h5(os.path.join(d, "tr.h5"), NB_STEPS)
        Xte, yte = load_shd_h5(os.path.join(d, "te.h5"), NB_STEPS)
        return Xtr, ytr, Xte, yte
    return load_shd(nb_steps=NB_STEPS)


def main():
    args = sys.argv[1:]
    mode = "real"; seed = 0; only = None
    for a in args:
        if a == "synthetic":
            mode = "synthetic"
        elif a.isdigit():
            seed = int(a)
        else:
            only = a
    tasks = class_split()
    print(f"SHD class-IL | {N_TASKS} görev × {N_CLASSES // N_TASKS} sınıf | tek head, "
          f"test'te görev etiketi yok | mod={mode} seed={seed}", flush=True)
    Xtr, ytr, Xte, yte = get_data(mode, seed)
    print(f"veri: train={Xtr.shape} test={Xte.shape} "
          f"(T={Xtr.shape[1]}, kanal={Xtr.shape[2]}, ort spike/örnek="
          f"{Xtr.sum()/len(Xtr):.0f})", flush=True)
    t0 = time.time()
    methods = {
        "rate_mlp_er": run_rate_mlp,
        "snn_grow_er": run_snn_grow,
        "snn_adaptive": run_snn_adaptive,
    }
    for name, fn in methods.items():
        if only and name != only:
            continue
        hist = fn(Xtr, ytr, Xte, yte, tasks, seed)
        summarize(name, hist, tasks)
        print(f"  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
