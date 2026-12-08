"""
SHD augmentation probu — konuşmacı-overfitting'e karşı veri-artırma.

Teşhis (probe_shd): NOW-A-SNN gerçek SHD'de eğitim setini öğreniyor (train 0.68) ama
test 0.11'de sabit → konuşmacı-genellemesi çöküyor (SHD train/test AYRI konuşmacılar).
Bu, SNN-SHD literatüründe bilinen sorun; standart çözüm VERİ-ARTIRMA.

Bu prob eğitim batch'lerine iki artırma uygular (Cramer et al. çizgisi):
  - zaman kaydırma: örneği zaman ekseninde ±T_SHIFT bin rastgele kaydır (sıfır-dolgu)
    → mutlak zamanlamaya aşırı-uyumu kırar.
  - kanal kaydırma: koklea kanallarını ±C_SHIFT rastgele kaydır (sıfır-dolgu)
    → konuşmacıya-özgü spektral kaymaya değişmezlik (SHD için en etkili artırma).
Test verisi ARTIRILMAZ (dürüst değerlendirme).

Karşılaştırma: augmentation'sız aynı konfig test 0.11'de sabitti. Bu koşuda test
0.11'in belirgin üstüne çıkarsa (ör. >0.20) → augmentation doğru kaldıraç, SHD tezi
kurtulabilir. Çıkmazsa → daha derin temsil/kredi-ataması sorunu.

Kullanım:
    python aug_probe.py                    # 300 nöron, 18 epoch, gain 1.0, 80/sınıf
    python aug_probe.py 400 24 1.0 120     # <nöron> <epoch> <gain> <örnek/sınıf>
    python aug_probe.py synthetic          # betik testi
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_scaled import ScaledSNN, onehot

F = np.float32
N_CLASSES = 20
NB = 100
T_SHIFT = 6      # ± zaman bini
C_SHIFT = 15     # ± kanal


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

    return (*bal(Xtr, ytr, per_class), *bal(Xte, yte, 60))


def augment(xb, rng):
    """Batch'e zaman + kanal kaydırma (sıfır-dolgu). xb: (B,T,C) ikili."""
    B, T, C = xb.shape
    out = np.zeros_like(xb)
    ts = rng.integers(-T_SHIFT, T_SHIFT + 1, B)
    cs = rng.integers(-C_SHIFT, C_SHIFT + 1, B)
    for i in range(B):
        s = np.roll(xb[i], ts[i], axis=0)
        if ts[i] > 0:
            s[:ts[i]] = 0
        elif ts[i] < 0:
            s[ts[i]:] = 0
        s = np.roll(s, cs[i], axis=1)
        if cs[i] > 0:
            s[:, :cs[i]] = 0
        elif cs[i] < 0:
            s[:, cs[i]:] = 0
        out[i] = s
    return out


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
    nN = int(nums[0]) if len(nums) > 0 else 300
    ep = int(nums[1]) if len(nums) > 1 else 18
    gain = float(nums[2]) if len(nums) > 2 else 1.0
    pc = int(nums[3]) if len(nums) > 3 else 80
    t0 = time.time()
    Xtr, ytr, Xte, yte = data(pc, syn)
    print(f"aug_probe | {'SYN' if syn else 'REAL'} | {nN} nöron, {ep} epoch, gain={gain}, "
          f"{pc}/sınıf | aug: t±{T_SHIFT} c±{C_SHIFT}")
    print(f"veri train={Xtr.shape} test={Xte.shape} ({time.time()-t0:.0f}s)", flush=True)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    net = ScaledSNN(700, N_CLASSES, capacity=nN, seed=0, lr=5e-3, w_in_gain=gain)
    net.grow(nN)
    arng = np.random.default_rng(123)
    for e in range(ep):
        o = np.random.default_rng(e).permutation(len(Xtr))
        for i in range(0, len(o), 100):
            b = o[i:i + 100]
            xb = augment(Xtr[b], arng)
            net.run(xb, onehot(ytr[b], N_CLASSES), dm, learn=True, loss="ce")
        if e % 3 == 2 or e == ep - 1:
            print(f"  ep{e+1:2d} train={acc(net,dm,Xtr,ytr):.3f} "
                  f"test={acc(net,dm,Xte,yte):.3f} ({time.time()-t0:.0f}s)", flush=True)
    print("→ test 0.11'in (aug'suz) belirgin üstündeyse: augmentation kaldıraç, "
          "SHD tezi kurtulabilir. Değilse: daha derin temsil/kredi-ataması işi.")


if __name__ == "__main__":
    main()
