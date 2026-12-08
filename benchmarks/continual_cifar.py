"""
continual_cifar.py — bağımsız arena: Split-CIFAR-10 class-IL (MNIST'in ötesi).

Sürekli-öğrenme metriklerini (BWT/FWT + drift, continual_metrics.py ile aynı tanımlar)
DAHA ZOR ve BAĞIMSIZ bir arenada tekrarlar: CIFAR-10 (32×32 gri-tonlama = 1024 girdi,
5 görev × 2 sınıf). Amaç mekanizmanın MNIST'e özgü olmadığını göstermek — ya da sınırını
dürüstçe ortaya koymak. CIFAR bu basit modeller için zordur; mutlak doğruluk düşer,
ilgilendiğimiz KIYAS ve TRANSFER profilidir.

NOW-A grow-protect+ER vs MLP+ER, çok-seed. torchvision CIFAR-10'u indirir (~170 MB).

Çalıştır:
    python continual_cifar.py                 # 3 seed
    CC_SMOKE=1 python continual_cifar.py      # hızlı (1 seed, az örnek)
    python continual_cifar.py 0 1 2 3 4
"""
import os
import sys

import _console_utf8  # noqa: F401
import numpy as np

from run_split_mnist import Reservoir, eval_all, task_data
from snn_scaled import ScaledSNN, latency_encode, onehot

F = np.float32
SMOKE = os.environ.get("CC_SMOKE", "0") == "1"
SEEDS = [int(s) for s in sys.argv[1:]] or ([0] if SMOKE else [0, 1, 2])
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
N_PER_TASK = 400 if SMOKE else 4000
EPOCHS = 1 if SMOKE else 3
BATCH = 100
BUF_CAP = 500
T_STEPS = 20
N_IN = 1024


def load_cifar_gray():
    """CIFAR-10 → gri-tonlama düz (N,1024) [0,1]. torchvision indirir/cache'ler."""
    import torchvision
    root = os.path.join(os.path.dirname(__file__), "..", "data")
    tr = torchvision.datasets.CIFAR10(root=root, train=True, download=True)
    te = torchvision.datasets.CIFAR10(root=root, train=False, download=True)

    def conv(ds):
        X = ds.data.astype(F) / 255.0                  # (N,32,32,3)
        g = (0.299 * X[..., 0] + 0.587 * X[..., 1] + 0.114 * X[..., 2])
        return g.reshape(len(X), -1), np.asarray(ds.targets, dtype=np.int64)
    Xtr, ytr = conv(tr); Xte, yte = conv(te)
    return Xtr, ytr, Xte, yte


class MLP:
    """Parametreli-girdi MLP (run_split_mnist'in 784-sabit'inin CIFAR karşılığı)."""

    def __init__(self, n_in=N_IN, h=400, lr=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, h)).astype(F)
        self.b1 = np.zeros(h, F); self.W2 = rng.normal(0, np.sqrt(2 / h), (h, 10)).astype(F)
        self.b2 = np.zeros(10, F); self.lr = lr
        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]; self.t = 0

    def fwd(self, X):
        h = np.maximum(X @ self.W1 + self.b1, 0)
        return h, h @ self.W2 + self.b2

    def grads(self, X, y):
        B = len(X); h, lo = self.fwd(X)
        p = np.exp(lo - lo.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        d = (p - onehot(y, 10)) / B
        dh = (d @ self.W2.T) * (h > 0)
        return [X.T @ dh, dh.sum(0), h.T @ d, d.sum(0)]

    def step(self, g):
        self.t += 1; b1, b2, e = 0.9, 0.999, 1e-8
        for p, gg, m, v in zip(self.params, g, self.m, self.v):
            m[:] = b1 * m + (1 - b1) * gg; v[:] = b2 * v + (1 - b2) * gg * gg
            p -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + e)

    def acc(self, X, y):
        _, lo = self.fwd(X); return float(np.mean(np.argmax(lo, 1) == y))


def run_mlp(Xtr, ytr, Xte, yte, rng, seed):
    net = MLP(seed=seed); buf = Reservoir(BUF_CAP, seed=seed); hist = []
    for classes in TASKS:
        X, y = task_data(Xtr, ytr, classes, rng)
        for _ in range(EPOCHS):
            o = rng.permutation(len(X))
            for i in range(0, len(o), BATCH):
                xb, yb = X[o[i:i + BATCH]], y[o[i:i + BATCH]]
                rx, ry = buf.sample(len(xb))
                if rx is not None:
                    xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
                net.step(net.grads(xb, yb))
        buf.add(X, y); hist.append(eval_all(net.acc, Xte, yte))
    return hist


def run_snn(Xtr, ytr, Xte, yte, rng, seed):
    net = ScaledSNN(N_IN, 10, capacity=500, seed=seed, lr=5e-3, w_in_gain=5.0)
    buf = Reservoir(BUF_CAP, seed=seed); dm = np.zeros(T_STEPS); dm[T_STEPS // 2:] = 1.0

    def acc(X, y, bs=500):
        h = 0
        for i in range(0, len(X), bs):
            sp = latency_encode(X[i:i + bs], T_STEPS)
            a, _ = net.run(sp, onehot(y[i:i + bs], 10), dm, learn=False)
            h += a * len(X[i:i + bs])
        return h / len(X)

    hist = []
    for classes in TASKS:
        X, y = task_data(Xtr, ytr, classes, rng)
        n_frozen = net.n; net.grow(100, n_frozen=n_frozen)
        for _ in range(EPOCHS):
            o = rng.permutation(len(X))
            for i in range(0, len(o), BATCH):
                xb, yb = X[o[i:i + BATCH]], y[o[i:i + BATCH]]
                rx, ry = buf.sample(len(xb))
                if rx is not None:
                    xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
                net.run(latency_encode(xb, T_STEPS), onehot(yb, 10), dm,
                        learn=True, n_frozen=n_frozen, loss="ce")
        buf.add(X, y); hist.append(eval_all(acc, Xte, yte))
    return hist, acc


def snn_baseline(Xte, yte, seed):
    net = ScaledSNN(N_IN, 10, capacity=500, seed=seed, lr=5e-3, w_in_gain=5.0); net.grow(100)
    dm = np.zeros(T_STEPS); dm[T_STEPS // 2:] = 1.0

    def acc(X, y, bs=500):
        h = 0
        for i in range(0, len(X), bs):
            a, _ = net.run(latency_encode(X[i:i + bs], T_STEPS), onehot(y[i:i + bs], 10),
                           dm, learn=False)
            h += a * len(X[i:i + bs])
        return h / max(len(X), 1)
    return eval_all(acc, Xte, yte)[1]


def metrics(hist, base_per):
    keys = [str(c) for c in TASKS]; T = len(TASKS)
    R = np.array([[hist[i][1][k] for k in keys] for i in range(T)])
    final = R[T - 1].mean()
    bwt = np.mean([R[T - 1][j] - R[j][j] for j in range(T - 1)])
    b = np.array([base_per[k] for k in keys])
    fwt = np.mean([R[j - 1][j] - b[j] for j in range(1, T)])
    forget = np.mean([R[:, j].max() - R[T - 1][j] for j in range(T)])
    return final, bwt, fwt, forget


def main():
    Xtr, ytr, Xte, yte = load_cifar_gray()
    print(f"Split-CIFAR-10 class-IL | seeds={SEEDS} | girdi={N_IN}(gri) "
          f"N/görev={N_PER_TASK} ep={EPOCHS} | train={len(Xtr)} test={len(Xte)}", flush=True)
    agg = {"snn": {"f": [], "bwt": [], "fwt": [], "fg": []},
           "mlp": {"f": [], "bwt": [], "fwt": [], "fg": []}}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        hs, _ = run_snn(Xtr, ytr, Xte, yte, np.random.default_rng(seed), seed)
        sb = snn_baseline(Xte, yte, seed)
        fs = metrics(hs, sb)
        hm = run_mlp(Xtr, ytr, Xte, yte, np.random.default_rng(seed), seed)
        mb = eval_all(MLP(seed=seed).acc, Xte, yte)[1]
        fm = metrics(hm, mb)
        for tag, r in (("snn", fs), ("mlp", fm)):
            agg[tag]["f"].append(r[0]); agg[tag]["bwt"].append(r[1])
            agg[tag]["fwt"].append(r[2]); agg[tag]["fg"].append(r[3])
        print(f"  [seed {seed}] NOW-A final={fs[0]:.3f} BWT={fs[1]:+.3f} FWT={fs[2]:+.3f} | "
              f"MLP final={fm[0]:.3f} BWT={fm[1]:+.3f} FWT={fm[2]:+.3f}", flush=True)

    print("\n" + "=" * 78)
    print(f"{'yöntem':<16}{'Final':>14}{'BWT':>14}{'FWT':>14}{'Unutma':>14}")
    print("-" * 78)
    for tag, name in (("snn", "NOW-A grow+ER"), ("mlp", "MLP+ER")):
        def ms(k):
            v = np.array(agg[tag][k]); return f"{v.mean():+.3f}±{v.std():.3f}"
        v = np.array(agg[tag]["f"])
        print(f"{name:<16}{v.mean():.3f}±{v.std():.3f}{ms('bwt'):>14}{ms('fwt'):>14}{ms('fg'):>14}")
    print("-" * 78)
    print("Bağımsız arena (CIFAR): MNIST'teki transfer profili tekrar ediyor mu? — dürüst kıyas.")
    print("=" * 78)


if __name__ == "__main__":
    main()
