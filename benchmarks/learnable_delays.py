"""
learnable_delays — iç plan G4: öğrenilebilir sinaptik gecikme (TSkips deseni).
Çerçeve: "0.30 duvarını kır" DEĞİL — taban zaten spiking-SSM (SHD 0.774); amaç 0.774'ü
öğrenilebilir gecikmeyle SOTA'ya (~0.95) doğru itmek. İnce zamanlamayı gecikme taşır →
SSM'in kredi-atama yükünü azaltır.

DelayLayer: girdi (B,T,C) → her kanal c kendi ÖĞRENİLEBİLİR gecikmesi d_c ile zamanda
kayar. Differentiable (lineer interpolasyon): x_del[t,c] = (1−f)·x[t−i,c] + f·x[t−i−1,c],
i=⌊d_c⌋, f=d_c−i (nedensel). d_c = D_max·sigmoid(θ_c) ∈ (0,D_max) → sınırlı+kararlı.
Gradyan yalnız interpolasyon-fraksiyonu üzerinden (i=floor a.e. türevsiz — standart delay).
Kendi Adam'ı; backward SpikingSSM2.run(return_dX=True)'in dL/dX'iyle beslenir.

Kıyas (gerçek SHD, GPU):  DVS_DIR yok; SHD data/SHD altında.
    NOWA_GPU=1 python learnable_delays.py
"""
import os
import time

import numpy as np

from snn_gpu import xp, F, to_np, backend_name
from spiking_ssm2 import SpikingSSM2

N_CLASSES = 20
NB = 100
T_SHIFT = 6
C_SHIFT = 15


class DelayLayer:
    """Kanal-başı öğrenilebilir nedensel gecikme (differentiable, lineer interpolasyon)."""

    def __init__(self, C, T, d_max=12.0, lr=1e-2, seed=0):
        self.C, self.T, self.d_max = C, T, float(d_max)
        self.lr = lr
        rng = np.random.default_rng(seed)
        # θ: d = d_max·sigmoid(θ), init d çeşitli (0.05..0.6)·d_max → zengin gecikme çeşitliliği
        d0 = rng.uniform(0.05, 0.6, C).astype(np.float32) * self.d_max
        frac = np.clip(d0 / self.d_max, 1e-3, 1 - 1e-3)
        self.theta = xp.asarray(np.log(frac / (1 - frac)).astype(np.float32))
        self.mT = xp.zeros_like(self.theta); self.vT = xp.zeros_like(self.theta)
        self._t = 0
        self._cache = None
        # zaman-indeks ızgarası (T,1)
        self._tg = xp.arange(T, dtype=xp.int64)[:, None]

    def _d(self):
        return self.d_max * (F(1.0) / (F(1.0) + xp.exp(-self.theta)))   # (C,)

    def forward(self, X, cache=True):
        X = xp.asarray(X, dtype=F)
        B, T, C = X.shape
        d = self._d()                                  # (C,)
        i = xp.floor(d).astype(xp.int64)               # tam kısım (C,)
        f = (d - xp.floor(d)).astype(F)                # kesir (C,)
        src0 = self._tg - i[None, :]                   # (T,C) kaynak zaman t−i
        src1 = src0 - 1
        v0 = (src0 >= 0)                                # nedensel geçerlilik maskesi
        v1 = (src1 >= 0)
        s0 = xp.clip(src0, 0, T - 1)
        s1 = xp.clip(src1, 0, T - 1)
        idx0 = xp.broadcast_to(s0[None, :, :], (B, T, C))
        idx1 = xp.broadcast_to(s1[None, :, :], (B, T, C))
        Xd0 = xp.take_along_axis(X, idx0, axis=1) * v0[None, :, :]
        Xd1 = xp.take_along_axis(X, idx1, axis=1) * v1[None, :, :]
        x_del = (1 - f) * Xd0 + f * Xd1
        if cache:
            self._cache = (Xd0, Xd1, d)
        return x_del

    def backward(self, g):
        """g = dL/dx_del (B,T,C). θ günceller (gecikme = ilk katman, dX gerekmez)."""
        Xd0, Xd1, d = self._cache
        # dL/df_c = Σ_{b,t} g·(Xd1 − Xd0);  df/dθ = d·(1 − d/d_max) [sigmoid türevi × d_max]
        dfrac = (g * (Xd1 - Xd0)).sum((0, 1))          # (C,)
        sig = d / self.d_max
        dtheta = dfrac * (self.d_max * sig * (1 - sig))
        self._adam(self.theta, dtheta, self.mT, self.vT)

    def _adam(self, w, grad, m, v):
        self._t += 1
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        m[:] = b1 * m + (1 - b1) * grad
        v[:] = b2 * v + (1 - b2) * (grad * grad)
        w -= F(self.lr) * (m / (1 - b1 ** self._t)) / (xp.sqrt(v / (1 - b2 ** self._t)) + e)

    def delay_stats(self):
        d = to_np(self._d())
        return float(d.mean()), float(d.std()), float(d.min()), float(d.max())


# ------------------------------------------------------------------ kıyas sürücüsü
def onehot(y, C):
    t = np.zeros((len(y), C), dtype=np.float32); t[np.arange(len(y)), y] = 1.0
    return t


def _load_shd_cached():
    cache = os.path.join(os.environ.get("TMP", "."), "_shdcache.npz")
    if os.path.exists(cache):
        d = np.load(cache); print(f"[cache] {cache}", flush=True)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    from shd_data import load_shd
    Xtr, ytr, Xte, yte = load_shd(nb_steps=NB)
    np.savez(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    print(f"[cache-yaz] {cache}", flush=True)
    return Xtr, ytr, Xte, yte


def _augment(xb, rng):
    B, T, C = xb.shape
    out = np.zeros_like(xb)
    ts = rng.integers(-T_SHIFT, T_SHIFT + 1, B); cs = rng.integers(-C_SHIFT, C_SHIFT + 1, B)
    for i in range(B):
        s = np.roll(xb[i], ts[i], axis=0)
        if ts[i] > 0: s[:ts[i]] = 0
        elif ts[i] < 0: s[ts[i]:] = 0
        s = np.roll(s, cs[i], axis=1)
        if cs[i] > 0: s[:, :cs[i]] = 0
        elif cs[i] < 0: s[:, cs[i]:] = 0
        out[i] = s
    return out


def _eval(net, dm, X, y, delay=None, bs=256):
    h = 0
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        if delay is not None:
            xb = delay.forward(xb, cache=False)
        a, _ = net.run(xb, onehot(y[i:i + bs], N_CLASSES), dm, learn=False)
        h += a * len(xb)
    return h / len(X)


def _train_one(name, Xtr, ytr, Xte, yte, dm, cap, ep, lr, gain, delay=None, aug=True,
               seed=0, bs=256):
    net = SpikingSSM2(700, N_CLASSES, capacity=cap, seed=seed, lr=lr, w_in_gain=gain,
                      thr=1.0, scan="parallel"); net.grow(cap)
    rng = np.random.default_rng(seed); arng = np.random.default_rng(123)
    t0 = time.time(); best = -1; last_tr = 0
    for e in range(ep):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), bs):
            b = o[i:i + bs]
            xb = _augment(Xtr[b], arng) if aug else Xtr[b]
            if delay is not None:
                feat = delay.forward(xb)
                _, _, dX = net.run(feat, onehot(ytr[b], N_CLASSES), dm, learn=True, return_dX=True)
                delay.backward(dX)
            else:
                net.run(xb, onehot(ytr[b], N_CLASSES), dm, learn=True)
        if e % 4 == 3 or e == ep - 1:
            last_tr = _eval(net, dm, Xtr[:2000], ytr[:2000], delay)
            te = _eval(net, dm, Xte, yte, delay); best = max(best, te)
            ds = f" d≈{delay.delay_stats()[0]:.1f}±{delay.delay_stats()[1]:.1f}" if delay else ""
            print(f"  [{name}] ep{e+1:2d} train~{last_tr:.3f} test={te:.3f} best={best:.3f}{ds} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    print(f"  [{name}] SON best={best:.3f} gap={last_tr-best:.3f}", flush=True)
    return {"name": name, "best": best}


def main():
    ep = int(os.environ.get("G4_EP", "40"))
    cap = int(os.environ.get("G4_CAP", "512"))
    dmax = float(os.environ.get("G4_DMAX", "12"))
    print(f"learnable_delays G4 | backend={backend_name()} | ep={ep} cap={cap} d_max={dmax}", flush=True)
    Xtr, ytr, Xte, yte = _load_shd_cached()
    print(f"veri train={Xtr.shape} test={Xte.shape}", flush=True)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    lr = 3e-3

    res = []
    res.append(_train_one("ssm2 (taban)", Xtr, ytr, Xte, yte, dm, cap, ep, lr, gain=1.0))
    dl = DelayLayer(700, NB, d_max=dmax, lr=1e-2, seed=0)
    res.append(_train_one("ssm2+gecikme", Xtr, ytr, Xte, yte, dm, cap, ep, lr, gain=1.0, delay=dl))

    print("\n=== G4 SONUÇ (gerçek SHD) ===")
    for r in res:
        print(f"  {r['name']:<16} best-test={r['best']:.3f}")
    base, dly = res[0]["best"], res[1]["best"]
    print(f"\n[VERDİCT] {'POZİTİF' if dly>base+0.01 else 'NÖTR/NEGATİF'}: "
          f"taban={base:.3f} → +gecikme={dly:.3f} (Δ={dly-base:+.3f}); "
          f"rate-MLP 0.50, e-prop 0.30, SOTA ~0.95")


if __name__ == "__main__":
    main()
