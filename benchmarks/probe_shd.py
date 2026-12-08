"""
SHD teşhis probu — TEK güçlü konfig, öğrenme eğrisi.

Soru: gerçek SHD'de NOW-A-SNN birleşik (CIL değil) eğitimde bile düşük kalıyor
(tune_shd: gain=1.0'da train=0.14). Bu bir ÖLÇEK sorunu mu (az nöron/epoch →
çözüm T7 GPU), yoksa daha derin bir TEMSİL sorunu mu?

Bu prob tek güçlü konfig koşar (varsayılan 400 nöron, 30 epoch, gain=1.0) ve
train/test'i her 3 epoch'ta basar. YORUM:
  - train acc epoch'larla TIRMANIYORSA → ölçek/optimizasyon sorunu: daha çok
    nöron+epoch öğreniyor ama CPU yavaş → T7 (CuPy GPU) ile adil ölçekte koş.
  - train acc ~0.15'te SABİT kalıyorsa → temsil/kodlama sorunu (T, t_max, tau,
    karar penceresi); mimariye inmek gerekir.

Yavaştır (CPU). Her 3 epoch bastığı için eğilim netleşince Ctrl+C ile durdurabilirsin.

Kullanım:
    python probe_shd.py                    # 400 nöron, 30 epoch, gain 1.0, 120/sınıf
    python probe_shd.py 300 18 1.0 80      # <nöron> <epoch> <gain> <örnek/sınıf>
    python probe_shd.py synthetic          # betik testi (veri gerektirmez)
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_scaled import ScaledSNN, onehot

F = np.float32
N_CLASSES = 20
NB = 100


def _ld(p):
    from shd_data import load_shd_h5
    return load_shd_h5(p, NB)


def data(per_class, synthetic):
    if synthetic:
        import os
        import tempfile
        from shd_data import make_synthetic_shd
        d = tempfile.mkdtemp()
        make_synthetic_shd(os.path.join(d, "tr.h5"), n_per_class=per_class, seed=0)
        make_synthetic_shd(os.path.join(d, "te.h5"), n_per_class=max(10, per_class // 3),
                           seed=9)
        return (*_ld(os.path.join(d, "tr.h5")), *_ld(os.path.join(d, "te.h5")))
    from shd_data import load_shd
    Xtr, ytr, Xte, yte = load_shd(nb_steps=NB)
    rng = np.random.default_rng(0)

    def bal(X, y, k):
        keep = []
        for c in range(N_CLASSES):
            idx = np.where(y == c)[0]
            keep.extend(rng.choice(idx, min(k, len(idx)), replace=False))
        keep = rng.permutation(keep)
        return X[keep], y[keep]

    Xtr, ytr = bal(Xtr, ytr, per_class)
    Xte, yte = bal(Xte, yte, 60)
    return Xtr, ytr, Xte, yte


def acc(net, dm, X, y, bs=400):
    h = 0
    for i in range(0, len(X), bs):
        a, _ = net.run(X[i:i + bs], onehot(y[i:i + bs], N_CLASSES), dm, learn=False)
        h += a * len(X[i:i + bs])
    return h / len(X)


def main():
    args = sys.argv[1:]
    syn = "synthetic" in args
    nums = [a for a in args if a.replace('.', '', 1).isdigit()]
    nN = int(nums[0]) if len(nums) > 0 else 400
    ep = int(nums[1]) if len(nums) > 1 else 30
    gain = float(nums[2]) if len(nums) > 2 else 1.0
    pc = int(nums[3]) if len(nums) > 3 else 120
    t0 = time.time()
    Xtr, ytr, Xte, yte = data(pc, syn)
    print(f"probe | {'SYN' if syn else 'REAL'} | {nN} nöron, {ep} epoch, gain={gain}, "
          f"{pc}/sınıf")
    print(f"veri train={Xtr.shape} test={Xte.shape} spike/ex={Xtr.sum()/len(Xtr):.0f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    net = ScaledSNN(700, N_CLASSES, capacity=nN, seed=0, lr=5e-3, w_in_gain=gain)
    net.grow(nN)
    for e in range(ep):
        o = np.random.default_rng(e).permutation(len(Xtr))
        for i in range(0, len(o), 100):
            b = o[i:i + 100]
            net.run(Xtr[b], onehot(ytr[b], N_CLASSES), dm, learn=True, loss="ce")
        if e % 3 == 2 or e == ep - 1:
            print(f"  ep{e+1:2d} train={acc(net,dm,Xtr,ytr):.3f} "
                  f"test={acc(net,dm,Xte,yte):.3f} ({time.time()-t0:.0f}s)", flush=True)
    print("→ train TIRMANIYORSA: ölçek sorunu (T7 GPU + daha çok nöron/epoch). "
          "SABİTSE: temsil/kodlama (T, t_max, tau, karar penceresi).")


if __name__ == "__main__":
    main()
