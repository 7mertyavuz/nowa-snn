"""
GPU'da DVS128Gesture eğitimi — e-prop tavanı SHD-özgü mü, genel mi?

BENCHMARKS T7: NOW-A e-prop gerçek SHD'de ~0.30 tavanında (rate-MLP 0.50, SAFA 0.90).
Soru: bu sınır SHD'ye mi özgü (ince konuşma-zamanlaması + konuşmacı-holdout) yoksa
e-prop'un genel sınırı mı? DVS128Gesture (jest, kaba uzamsal-zamansal, konuşmacı-tuzağı
yok) bunu ayırt eder. Referans: basit yöntemler DVSGesture'da ~0.7-0.9; iyi SNN'ler
~0.9+. NOW-A-SNN 0.5-0.7 alırsa → sınır SHD-özgüydü, DVS uygun arena; ~0.3'te kalırsa →
e-prop genel sınırı, güçlü öğrenici şart.

Kullanım (GPU makinende, tonic + veri gerekli):
    python dvs_data.py download            # önce veriyi indir (~2GB)
    python train_dvs_gpu.py                # 512 nöron, 40 ep, ds=4 (32×32×2=2048 kanal)
    python train_dvs_gpu.py 512 40 1.0 4 0 5e-3   # <nöron> <ep> <gain> <ds> <aug> <lr>
    NOWA_GPU=0 python train_dvs_gpu.py synthetic 200 6   # numpy-fallback betik testi
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_gpu import backend_name
# NOWA_MODEL seçimi:
#   ssm2 → Yol 2 M2: çok-blok spiking-SSM yığını (diagonal lineer state + LayerNorm; ÖNERİLEN)
#   ssm  → Yol 2 tohumu: naif tam-BPTT + öğrenilebilir decay (NEGATİF kontrol, kararsız)
#   eprop→ two-pass e-prop (varsayılan taban öğrenici)
_MODEL = os.environ.get("NOWA_MODEL", "eprop")
if _MODEL == "ssm2":
    from spiking_ssm2 import SpikingSSM2 as Net
    MODEL = "ssm2-stack"
elif _MODEL == "ssm":
    from ssm_snn import SpikingSSM as Net
    MODEL = "ssm-bptt"
else:
    from snn_gpu import ScaledSNNGPU as Net
    MODEL = "eprop"

F = np.float32
N_CLASSES = 11
NB = 100
SENSOR = 128


def onehot(y, C):
    t = np.zeros((len(y), C), dtype=F)
    t[np.arange(len(y)), y] = 1.0
    return t


def load(ds, synthetic, limit=None):
    from dvs_data import events_to_tensor, load_dvs, make_synthetic_dvs
    if synthetic:
        etr, ytr = make_synthetic_dvs(n_per_class=40, ds=ds, seed=0)
        ete, yte = make_synthetic_dvs(n_per_class=12, ds=ds, seed=9)
        Xtr = np.stack([events_to_tensor(e, NB, ds) for e in etr])
        Xte = np.stack([events_to_tensor(e, NB, ds) for e in ete])
        return Xtr, ytr, Xte, yte
    return load_dvs(nb_steps=NB, ds=ds, limit=limit)


def augment(xb, rng, W):
    """DVS artırma: uzamsal kaydırma (±2 piksel, downsample'lı ızgarada) + zaman
    kaydırma (±6 bin). Kanal = (y·W+x)·2+p olduğundan uzamsal kayma (W,W,2) ızgarada
    y/x ekseninde roll + taşan kenarı sıfırla (wrap değil). Zaman: axis=0 roll+sıfırla."""
    B, T, C = xb.shape
    g = xb.reshape(B, T, W, W, 2)          # (B,T,y,x,p)
    out = np.zeros_like(g)
    dys = rng.integers(-2, 3, B); dxs = rng.integers(-2, 3, B)
    ts = rng.integers(-6, 7, B)
    for i in range(B):
        s = np.roll(g[i], (dys[i], dxs[i]), axis=(1, 2))
        if dys[i] > 0: s[:, :dys[i], :, :] = 0        # taşan y kenarı sıfır
        elif dys[i] < 0: s[:, dys[i]:, :, :] = 0
        if dxs[i] > 0: s[:, :, :dxs[i], :] = 0        # taşan x kenarı sıfır
        elif dxs[i] < 0: s[:, :, dxs[i]:, :] = 0
        s = np.roll(s, ts[i], axis=0)                 # zaman kaydırma
        if ts[i] > 0: s[:ts[i]] = 0
        elif ts[i] < 0: s[ts[i]:] = 0
        out[i] = s
    return out.reshape(B, T, C)


def evaluate(net, dm, X, y, bs=256):
    h = 0
    for i in range(0, len(X), bs):
        a, _ = net.run(X[i:i + bs], onehot(y[i:i + bs], N_CLASSES), dm, learn=False)
        h += a * len(X[i:i + bs])
    return h / len(X)


def train_once(seed, nN, ep, gain, ds, use_aug, lr, Xtr, ytr, Xte, yte, dm, W,
               bs=128, verbose=True):
    """Tek koşum → en-iyi test acc. `seed` net init + augmentation + epoch-permütasyonunu
    belirler (çok-seed sürücüsü değiştirir; seed=0 → eskiyle birebir: net seed 0, arng 123)."""
    t0 = time.time()
    n_in = W * W * 2
    net = Net(n_in, N_CLASSES, capacity=nN, seed=seed, lr=lr, w_in_gain=gain)
    net.grow(nN)
    arng = np.random.default_rng(123 + seed)
    best = -1
    for e in range(ep):
        o = np.random.default_rng(seed * 1000 + e).permutation(len(Xtr))
        for i in range(0, len(o), bs):
            b = o[i:i + bs]
            xb = augment(Xtr[b], arng, W) if use_aug else Xtr[b]
            net.run(xb, onehot(ytr[b], N_CLASSES), dm, learn=True, loss="ce")
        if e % 2 == 1 or e == ep - 1:
            tr = evaluate(net, dm, Xtr[:1500], ytr[:1500])
            te = evaluate(net, dm, Xte, yte)
            best = max(best, te)
            if verbose:
                print(f"  [seed {seed}] ep{e+1:2d} train~{tr:.3f} test={te:.3f} "
                      f"best={best:.3f} ({time.time()-t0:.0f}s)", flush=True)
    return best


def main():
    args = sys.argv[1:]
    syn = "synthetic" in args
    nums = [a for a in args if a.replace('.', '', 1).replace('e-', '', 1).isdigit()]
    nN = int(nums[0]) if len(nums) > 0 else 512
    ep = int(nums[1]) if len(nums) > 1 else 40
    gain = float(nums[2]) if len(nums) > 2 else 1.0
    ds = int(nums[3]) if len(nums) > 3 else 4
    use_aug = int(nums[4]) if len(nums) > 4 else 0
    lr = float(nums[5]) if len(nums) > 5 else 5e-3
    seed = int(os.environ.get("NOWA_SEED", "0"))      # çok-seed için env
    W = SENSOR // ds
    n_in = W * W * 2
    t0 = time.time()
    print(f"train_dvs_gpu | backend={backend_name()} | model={MODEL} | {nN} nöron, "
          f"{ep} epoch, gain={gain}, ds={ds} ({W}×{W}×2={n_in} kanal), aug={use_aug}, "
          f"lr={lr}, seed={seed}", flush=True)
    Xtr, ytr, Xte, yte = load(ds, syn)
    print(f"veri train={Xtr.shape} test={Xte.shape} spike/ex={Xtr.sum()/len(Xtr):.0f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    best = train_once(seed, nN, ep, gain, ds, use_aug, lr, Xtr, ytr, Xte, yte, dm, W)
    print(f"\nEN İYİ test={best:.3f} (şans={1/N_CLASSES:.3f}=0.09; DVSGesture'da basit "
          f"yöntemler ~0.7-0.9)")
    print("→ best 0.5-0.7+ ise: e-prop tavanı SHD-özgüydü, DVS uygun arena → class-IL "
          "+ moat'ı DVS'de koş. ~0.3'te kalırsa: e-prop genel sınırı → güçlü öğrenici.")


if __name__ == "__main__":
    main()
