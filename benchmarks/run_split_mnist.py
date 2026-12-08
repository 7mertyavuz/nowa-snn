"""
Split-MNIST class-IL (ZOR ayar) — standart protokole ilk bağlanma.

Protokol:
  5 görev: {0,1},{2,3},{4,5},{6,7},{8,9} sırayla; 28×28 tam MNIST.
  TEK head (10 yollu), test sırasında görev etiketi YOK (class-incremental).
  Metrik: tüm görevler bitince resmi 10k test setinde toplam doğruluk (ACC),
  görev-başına doğruluk ve ortalama unutma (öğrenildiği andaki - sondaki).

Yöntemler (yaklaşık eşit bütçe, tablo BENCHMARKS.md'de):
  mlp_naive : 784-400-10 ReLU MLP, Adam+CE — alt sınır (tam unutma beklenir)
  mlp_ewc   : + diag-Fisher EWC cezası (λ=100) — regülarizasyon baseline
  mlp_er    : + rezervuar replay tamponu (500 örnek) — güçlü basit baseline
  snn_grow  : NOW-A grow-protect (görev başına +100 nöron, eskiler donuk),
              TEK head — "kolay ayar"daki çözümün zor ayardaki gerçek yüzü
  snn_grow_er: grow-protect + aynı 500'lük replay tamponu (HİBRİT — yol
              haritasındaki öneri: büyüme kapasiteyi, replay head'i korur)

Dürüstlük: ER-tipi replay'in bu ayarda güçlü olduğu bilinir; amaç NOW-A'i
övmek değil, gerçek konumunu standart eksende görmek.
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import json
import os
import sys
import tempfile
import time

import numpy as np

from snn_scaled import ScaledSNN, latency_encode, load_mnist, onehot

F = np.float32
# Çapraz-platform cache dizini: POSIX'te /tmp, Windows'ta %TEMP%. NOWA_CACHE_DIR ile
# geçersiz kılınabilir. (Eski hardcoded "/tmp" Windows'ta çöküyordu — A3 çok-seed fix.)
CACHE_DIR = os.environ.get("NOWA_CACHE_DIR", tempfile.gettempdir())


def cache_path(seed: int) -> str:
    return os.path.join(CACHE_DIR, f"split_mnist_seed{seed}.json")
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
N_PER_TASK = 4000
EPOCHS = 3
BATCH = 100
BUF_CAP = 500
T_STEPS = 20
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ONLY = sys.argv[2] if len(sys.argv) > 2 else None   # tek yöntem koş (parçalı çalıştırma)


# ------------------------------------------------------------------ MLP
class MLP:
    def __init__(self, h=400, lr=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / 784), (784, h)).astype(F)
        self.b1 = np.zeros(h, dtype=F)
        self.W2 = rng.normal(0, np.sqrt(2 / h), (h, 10)).astype(F)
        self.b2 = np.zeros(10, dtype=F)
        self.lr = lr
        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def fwd(self, X):
        h = np.maximum(X @ self.W1 + self.b1, 0)
        return h, h @ self.W2 + self.b2

    def grads(self, X, y):
        B = len(X)
        h, logits = self.fwd(X)
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        d = (p - onehot(y, 10)) / B
        gW2 = h.T @ d; gb2 = d.sum(0)
        dh = (d @ self.W2.T) * (h > 0)
        return [X.T @ dh, dh.sum(0), gW2, gb2]

    def step(self, grads):
        self.t += 1
        b1, b2, e = 0.9, 0.999, 1e-8
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m[:] = b1 * m + (1 - b1) * g
            v[:] = b2 * v + (1 - b2) * g * g
            p -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + e)

    def acc(self, X, y):
        _, lo = self.fwd(X)
        return float(np.mean(np.argmax(lo, 1) == y))


def fisher_diag(net, X, y, n=1000):
    idx = np.random.default_rng(0).choice(len(X), min(n, len(X)), replace=False)
    Fs = [np.zeros_like(p) for p in net.params]
    for i in idx:
        g = net.grads(X[i:i + 1], y[i:i + 1])
        for f, gg in zip(Fs, g):
            f += gg * gg
    return [f / len(idx) for f in Fs]


# ------------------------------------------------------------------ replay tamponu
class Reservoir:
    def __init__(self, cap, seed=0):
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


# ---------------------------------------------------- B1: latent replay tamponu
class LatentReservoir:
    """Ham piksel yerine latent spike-özniteliği (f) saklar.
    bits=1     → 1-bit (f>0), en küçük bellek ama f büyüklüğünü atar (kayıplı).
    bits=4/8   → örnek-başı ölçekli uniform kuantizasyon: q=round(f/scale·L),
                 scale=max(f) fp16 olarak saklanır. Head lineer olduğundan
                 kuantizasyon hatası da lineer geçer → int8 ~kayıpsız.
    bits=16    → fp16, head gradyanı ham-piksel replay ile ÖZDEŞ (kayıpsız).
    Öznitelikler kapasiteye (dim) sıfır-dolgulu saklanır; sonradan büyüyen
    nöron slotları eski örneklerde 0 kalır (o örnek görüldüğünde yoktular)."""
    def __init__(self, cap, dim, bits=1, seed=0):
        self.cap, self.dim, self.bits = cap, dim, bits
        self.F_ = []; self.y = []
        self.rng = np.random.default_rng(seed); self.seen = 0

    def _enc(self, f):  # f: (dim,) float32 → saklama biçimi
        if self.bits == 1:
            return (f > 0)
        if self.bits == 16:
            return f.astype(np.float16)
        # int4 / int8: örnek-başı max-ölçekli uniform kuantizasyon
        L = (1 << self.bits) - 1
        s = float(f.max())
        if s <= 0:
            return (np.zeros(self.dim, np.uint8), np.float16(0))
        q = np.round(f / s * L).astype(np.uint8)   # 0..L
        return (q, np.float16(s))

    def _dec(self, e):
        if self.bits == 1:
            return e.astype(F)
        if self.bits == 16:
            return e.astype(F)
        q, s = e
        L = (1 << self.bits) - 1
        return q.astype(F) * (np.float32(s) / L)

    def bytes_per_sample(self):
        if self.bits == 1:
            return self.dim // 8
        if self.bits == 16:
            return self.dim * 2
        return self.dim * self.bits // 8 + 2   # +2: fp16 ölçek

    def add(self, F_feat, y, cur_n):
        for i in range(len(F_feat)):
            fpad = np.zeros(self.dim, dtype=F)
            fpad[:cur_n] = F_feat[i]
            self.seen += 1
            if len(self.F_) < self.cap:
                self.F_.append(self._enc(fpad)); self.y.append(int(y[i]))
            else:
                j = self.rng.integers(0, self.seen)
                if j < self.cap:
                    self.F_[j] = self._enc(fpad); self.y[j] = int(y[i])

    def sample(self, k):
        if not self.F_:
            return None, None
        idx = self.rng.integers(0, len(self.F_), k)
        feats = np.stack([self._dec(self.F_[i]) for i in idx])
        return feats, np.array([self.y[i] for i in idx])


# ------------------------------------------------------------------ koşular
def task_data(Xtr, ytr, classes, rng):
    mask = np.isin(ytr, classes)
    X, y = Xtr[mask], ytr[mask]
    idx = rng.choice(len(X), min(N_PER_TASK, len(X)), replace=False)
    return X[idx], y[idx]


def eval_all(acc_fn, Xte, yte):
    per = {}
    for c in TASKS:
        m = np.isin(yte, c)
        per[str(c)] = acc_fn(Xte[m], yte[m])
    return acc_fn(Xte, yte), per


def run_mlp(mode, Xtr, ytr, Xte, yte, rng):
    net = MLP(seed=SEED)
    buf = Reservoir(BUF_CAP, seed=SEED) if mode == "er" else None
    fishers, stars, lam = [], [], 100.0
    hist = []
    for ti, classes in enumerate(TASKS):
        X, y = task_data(Xtr, ytr, classes, rng)
        for ep in range(EPOCHS):
            order = rng.permutation(len(X))
            for i in range(0, len(order), BATCH):
                xb, yb = X[order[i:i + BATCH]], y[order[i:i + BATCH]]
                if buf is not None:
                    rx, ry = buf.sample(len(xb))
                    if rx is not None:
                        xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
                g = net.grads(xb, yb)
                if mode == "ewc":
                    for Fs, st in zip(fishers, stars):
                        for gg, f, p, ps in zip(g, Fs, net.params, st):
                            gg += lam * f * (p - ps)
                net.step(g)
        if buf is not None:
            buf.add(X, y)
        if mode == "ewc":
            fishers.append(fisher_diag(net, X, y))
            stars.append([p.copy() for p in net.params])
        hist.append(eval_all(net.acc, Xte, yte))
    return hist


def run_snn(use_replay, Xtr, ytr, Xte, yte, rng, latent=False, loss="ce",
            replay_lr_scale=0.2):
    """NOW-A grow-protect (+opsiyonel replay).

    latent=False : replay yalnız head + yeni (donmamış) nöronlara akar — eski
                   nöronlar tamamen donuk (orijinal hibrit).
    latent=True  : A2 — replay örnekleri AYRI bir adımda n_frozen=0 ile koşulur,
                   yani donmuş eski devre de replay'den güncellenir. Yeni-veri
                   adımı korumalı (n_frozen) kalır, böylece görev-içi izolasyon
                   bozulmaz; boşluğun kaynağı (donuk gizli katman) hedeflenir.
    loss         : SNN readout kaybı — "ce" (A1, MLP ile adil) ya da "mse".
    """
    net = ScaledSNN(784, 10, capacity=500, seed=SEED, lr=5e-3, w_in_gain=5.0)
    buf = Reservoir(BUF_CAP, seed=SEED) if use_replay else None
    dm = np.zeros(T_STEPS); dm[T_STEPS // 2:] = 1.0

    def snn_acc(X, y, bs=500):
        hits = 0
        for i in range(0, len(X), bs):
            sp = latency_encode(X[i:i + bs], T_STEPS)
            a, _ = net.run(sp, onehot(y[i:i + bs], 10), dm, learn=False)
            hits += a * len(X[i:i + bs])
        return hits / len(X)

    hist = []
    for ti, classes in enumerate(TASKS):
        X, y = task_data(Xtr, ytr, classes, rng)
        n_frozen = net.n
        net.grow(100, n_frozen=n_frozen)
        for ep in range(EPOCHS):
            order = rng.permutation(len(X))
            for i in range(0, len(order), BATCH):
                xb, yb = X[order[i:i + BATCH]], y[order[i:i + BATCH]]
                if buf is not None and latent:
                    # A2: yeni veri korumalı, replay ayrı adımda gizli katmana da akar
                    sp = latency_encode(xb, T_STEPS)
                    net.run(sp, onehot(yb, 10), dm, learn=True,
                            n_frozen=n_frozen, loss=loss)
                    rx, ry = buf.sample(len(xb))
                    if rx is not None:
                        rsp = latency_encode(rx, T_STEPS)
                        base_lr = net.lr
                        net.lr = base_lr * replay_lr_scale  # eski devreyi nazikçe tazele
                        net.run(rsp, onehot(ry, 10), dm, learn=True,
                                n_frozen=0, loss=loss)
                        net.lr = base_lr
                else:
                    if buf is not None:
                        rx, ry = buf.sample(len(xb))
                        if rx is not None:
                            xb = np.concatenate([xb, rx]); yb = np.concatenate([yb, ry])
                    sp = latency_encode(xb, T_STEPS)
                    net.run(sp, onehot(yb, 10), dm, learn=True,
                            n_frozen=n_frozen, loss=loss)
        if buf is not None:
            buf.add(X, y)
        hist.append(eval_all(snn_acc, Xte, yte))
    return hist


def run_snn_latent(Xtr, ytr, Xte, yte, rng, bits=1, loss="ce", grow=True):
    """B1 — sıkıştırılmış latent replay.

    Her görev sonunda o görevin örnekleri için latent öznitelik f = Σ_karar zbo
    saklanır (1-bit ya da fp16), ham piksel DEĞİL. Replay her batch'te YALNIZ-head
    CE adımıdır (SNN ileri geçişi yok); head gradyanı ham-replay ile özdeş
    (fp16'da bire bir). Bellek: dim/8 bayt (1-bit) — ham pikselin ~50×'i.

    grow=True  : NOW-A nörogenezi açık (görev başına +100, eskiler donuk). DİKKAT —
                 büyüyen nöronlar eski-sınıf latent replay'inde görünmez (öznitelik
                 slotları 0) ama test'te ateşleyip eski örnekleri kaçırır: latent
                 replay'in "donmuş çıkarıcı" varsayımı büyümeyle çelişir → çöker.
    grow=False : çıkarıcı task-0 sonrası TÜMÜYLE donuk (500 nöron baştan). Latent
                 replay'in geçerli olduğu rejim; head sürekli latent replay'le
                 tazelenir. B1 kaynaklarının (SESLR vb.) sabit-backbone ayarı.
    """
    net = ScaledSNN(784, 10, capacity=500, seed=SEED, lr=5e-3, w_in_gain=5.0)
    if not grow:
        net.grow(500)                     # sabit çıkarıcı: hepsini baştan aç
    buf = LatentReservoir(BUF_CAP, dim=500, bits=bits, seed=SEED)
    dm = np.zeros(T_STEPS); dm[T_STEPS // 2:] = 1.0

    def snn_acc(X, y, bs=500):
        hits = 0
        for i in range(0, len(X), bs):
            sp = latency_encode(X[i:i + bs], T_STEPS)
            a, _ = net.run(sp, onehot(y[i:i + bs], 10), dm, learn=False)
            hits += a * len(X[i:i + bs])
        return hits / len(X)

    hist = []
    for ti, classes in enumerate(TASKS):
        X, y = task_data(Xtr, ytr, classes, rng)
        if grow:
            n_frozen = net.n
            net.grow(100, n_frozen=n_frozen)
        else:
            n_frozen = 0 if ti == 0 else net.n   # task-0 ısındırır, sonra tam donuk
        for ep in range(EPOCHS):
            order = rng.permutation(len(X))
            for i in range(0, len(order), BATCH):
                xb, yb = X[order[i:i + BATCH]], y[order[i:i + BATCH]]
                sp = latency_encode(xb, T_STEPS)
                net.run(sp, onehot(yb, 10), dm, learn=True,
                        n_frozen=n_frozen, loss=loss)
                rf, ry = buf.sample(len(xb))           # ucuz yalnız-head replay
                if rf is not None:
                    net.head_replay(rf[:, :net.n], onehot(ry, 10))
        # görev sonunda latent öznitelikleri yakala
        feats = []
        for i in range(0, len(X), 500):
            feats.append(net.features(latency_encode(X[i:i + 500], T_STEPS), dm))
        buf.add(np.concatenate(feats), y, cur_n=net.n)
        hist.append(eval_all(snn_acc, Xte, yte))
    print(f"    [latent bits={bits} grow={grow}] örnek-başı bellek = "
          f"{buf.bytes_per_sample()} B (ham piksel = {784*4} B)", flush=True)
    return hist


def summarize(name, hist):
    final_acc, final_per = hist[-1]
    # unutma: görev öğrenildiği andaki doğruluk - sondaki doğruluk
    forg = []
    for ti, c in enumerate(TASKS[:-1]):
        just = hist[ti][1][str(c)]
        forg.append(just - final_per[str(c)])
    print(f"{name:12s} ACC={final_acc:.3f}  unutma_ort={np.mean(forg):.3f}  "
          f"görevler={[f'{final_per[str(c)]:.2f}' for c in TASKS]}", flush=True)
    return {"final_acc": final_acc, "per_task": final_per,
            "avg_forgetting": float(np.mean(forg))}


def main():
    rng = np.random.default_rng(SEED)
    Xtr, ytr, Xte, yte = load_mnist()
    print(f"Split-MNIST class-IL | tek head, test'te görev etiketi yok | "
          f"{N_PER_TASK}/görev, {EPOCHS} epoch, buffer={BUF_CAP}, seed={SEED}", flush=True)
    path = cache_path(SEED)
    try:
        results = json.load(open(path))
    except Exception:
        results = {}
    t0 = time.time()
    for name, fn in [
        ("mlp_naive", lambda: run_mlp("naive", Xtr, ytr, Xte, yte, rng)),
        ("mlp_ewc",   lambda: run_mlp("ewc",   Xtr, ytr, Xte, yte, rng)),
        ("mlp_er",    lambda: run_mlp("er",    Xtr, ytr, Xte, yte, rng)),
        ("snn_grow",  lambda: run_snn(False,   Xtr, ytr, Xte, yte, rng)),
        ("snn_grow_er", lambda: run_snn(True,  Xtr, ytr, Xte, yte, rng)),
        ("snn_grow_er_latent",
                      lambda: run_snn(True,    Xtr, ytr, Xte, yte, rng, latent=True)),
        ("snn_grow_lat1",                       # B1: büyüme + 1-bit latent (negatif kontrol)
                      lambda: run_snn_latent(Xtr, ytr, Xte, yte, rng, bits=1, grow=True)),
        ("snn_frozen_lat1",                     # B1: sabit çıkarıcı + 1-bit latent
                      lambda: run_snn_latent(Xtr, ytr, Xte, yte, rng, bits=1, grow=False)),
        ("snn_frozen_lat16",                    # B1: sabit çıkarıcı + fp16 latent (kayıpsız)
                      lambda: run_snn_latent(Xtr, ytr, Xte, yte, rng, bits=16, grow=False)),
        ("snn_frozen_lat8",                     # B1: sabit çıkarıcı + int8 latent
                      lambda: run_snn_latent(Xtr, ytr, Xte, yte, rng, bits=8, grow=False)),
        ("snn_frozen_lat4",                     # B1: sabit çıkarıcı + int4 latent (≥10× hedefi)
                      lambda: run_snn_latent(Xtr, ytr, Xte, yte, rng, bits=4, grow=False)),
    ]:
        if (ONLY and name != ONLY) or name in results:
            continue
        hist = fn()
        results[name] = summarize(name, hist)
        print(f"  ({time.time()-t0:.0f}s)", flush=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=1)
    print("kaydedildi:", path, flush=True)


if __name__ == "__main__":
    main()
