"""
GPU'da ölçekli SHD eğitimi (T7) — NOW-A-SNN gerçek SHD'yi ADİL ölçekte öğrenebiliyor mu?

╔══════════════════════════════════════════════════════════════════════════════╗
║ 🔴 UYARI — BU SCRIPT'İN "EN İYİ test" SAYISI İYİMSER YANLIDIR                ║
║                                                                              ║
║ Aşağıdaki döngü epoch seçimini TEST kümesi üzerinde yapıyor:                 ║
║     te   = evaluate(net, dm, Xte, yte)     # TEST kümesi                     ║
║     best = max(best, te)                   # ← en iyi epoch TEST'te seçiliyor║
║                                                                              ║
║ Yani 20 değerlendirme noktasının en iyisi raporlanıyor; test kümesi bir      ║
║ VALIDATION kümesi gibi kullanılıyor. Bu, yayınlanmış sayılarla KIYASLANAMAZ. ║
║ Ölçülen yanlılık: temiz protokolde 0.756 iken bu yol 0.792 veriyor (+0.035). ║
║                                                                              ║
║ Dokümanlardaki eski **SHD 0.774** rakamı bu yoldan gelmiştir ve geri         ║
║ çekilmiştir (bkz. docs/EVIDENCE.md).                                         ║
║                                                                              ║
║ ✅ YAYINLANABİLİR SAYI İÇİN BUNU DEĞİL ŞUNU KULLANIN:                        ║
║       python shd_published_protocol.py                                       ║
║    (TRAIN'den ayrılmış validation dilimi; epoch orada seçilir, test'e        ║
║     yalnız bir kez bakılır. Cramer ve ark. 2020 protokolüne hizalı.)         ║
║                                                                              ║
║ Bu script hiperparametre keşfi / eğitim eğrisi incelemesi için korunuyor —   ║
║ silinmedi, çünkü kanıt dosyası kaybedilen turları da tutar.                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

CPU'da (probe_shd / aug_probe) darboğaz compute'du: büyük ağ + augmentation + uzun
eğitim koşulamadı. Bu script snn_gpu (CuPy) ile onu açar:
  - büyük recurrent ağ (varsayılan 512 nöron)
  - veri-artırma (zaman ±T_SHIFT bin + kanal ±C_SHIFT) — konuşmacı-genellemesi
  - uzun eğitim (varsayılan 40 epoch), öğrenme eğrisi
Birleşik (CIL değil) — önce "SNN SHD'yi öğrenip GENELLEYEBİLİYOR mu?" sorusunu izole
eder. Test acc rate-MLP'nin 0.50'sine yaklaşır/geçerse zamansal tez ayakta; class-IL +
moat sonraki adım (run_shd_cil'i GPU'ya taşırız).

Kurulum (GPU makinende):
    pip install cupy-cuda12x   # CUDA 12 için; CUDA 11 ise cupy-cuda11x
Çalıştırma:
    python train_shd_gpu.py                 # 512 nöron, 40 epoch, aug açık, tam veri
    python train_shd_gpu.py 512 40 1.0 0 1  # <nöron> <epoch> <gain> <örnek/sınıf:0=tam> <aug:1/0>
    NOWA_GPU=0 python train_shd_gpu.py 200 6 1.0 60 1   # numpy fallback (betik testi)
Not: veri HOST'ta tutulur, her batch GPU'ya taşınır (bellek-dostu; büyük GPU'da
tüm veriyi taşımak da mümkün ama gerekmiyor).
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
# NOWA_MODEL: ssm2 → çok-blok spiking-SSM yığını (Yol 2 M3); ssm → naif-BPTT; yoksa e-prop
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
N_CLASSES = 20
NB = 100
T_SHIFT = 6
C_SHIFT = 15


def _ld(p):
    from shd_data import load_shd_h5
    return load_shd_h5(p, NB)


def load(per_class, synthetic):
    if synthetic:
        import os
        import tempfile
        from shd_data import make_synthetic_shd
        d = tempfile.mkdtemp()
        make_synthetic_shd(os.path.join(d, "tr.h5"), n_per_class=per_class or 40, seed=0)
        make_synthetic_shd(os.path.join(d, "te.h5"), n_per_class=20, seed=9)
        return (*_ld(os.path.join(d, "tr.h5")), *_ld(os.path.join(d, "te.h5")))
    from shd_data import load_shd
    Xtr, ytr, Xte, yte = load_shd(nb_steps=NB)
    if per_class > 0:                       # dengeli alt-küme (hız için)
        rng = np.random.default_rng(0)

        def bal(X, y, k):
            keep = []
            for c in range(N_CLASSES):
                idx = np.where(y == c)[0]
                keep.extend(rng.choice(idx, min(k, len(idx)), replace=False))
            keep = rng.permutation(keep)
            return X[keep], y[keep]

        Xtr, ytr = bal(Xtr, ytr, per_class)
    return Xtr, ytr, Xte, yte


def onehot(y, C):
    t = np.zeros((len(y), C), dtype=F)
    t[np.arange(len(y)), y] = 1.0
    return t


def augment(xb, rng):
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


def evaluate(net, dm, X, y, bs=256):
    h = 0
    for i in range(0, len(X), bs):
        a, _ = net.run(X[i:i + bs], onehot(y[i:i + bs], N_CLASSES), dm, learn=False)
        h += a * len(X[i:i + bs])
    return h / len(X)


def train_once(seed, nN, ep, gain, pc, use_aug, lr, Xtr, ytr, Xte, yte, dm,
               bs=256, verbose=True):
    """Tek koşum → en-iyi test acc döndürür. `seed` net init + augmentation + epoch-
    permütasyonunu belirler (çok-seed sürücüsü bunu değiştirir; tek-seed'de eskiyle
    birebir: seed=0 → net seed 0, arng 123)."""
    t0 = time.time()
    net = Net(700, N_CLASSES, capacity=nN, seed=seed, lr=lr, w_in_gain=gain)
    net.grow(nN)
    arng = np.random.default_rng(123 + seed)
    best = -1
    for e in range(ep):
        o = np.random.default_rng(seed * 1000 + e).permutation(len(Xtr))
        for i in range(0, len(o), bs):
            b = o[i:i + bs]
            xb = augment(Xtr[b], arng) if use_aug else Xtr[b]
            net.run(xb, onehot(ytr[b], N_CLASSES), dm, learn=True, loss="ce")
        if e % 2 == 1 or e == ep - 1:
            tr = evaluate(net, dm, Xtr[:2000], ytr[:2000])
            te = evaluate(net, dm, Xte, yte)
            # 🔴 YANLI: epoch seçimi TEST kümesinde. Yayınlanabilir sayı için
            # shd_published_protocol.py kullanın (validation TRAIN'den ayrılır).
            best = max(best, te)
            if verbose:
                print(f"  [seed {seed}] ep{e+1:2d} train~{tr:.3f} test={te:.3f} "
                      f"best*={best:.3f} ({time.time()-t0:.0f}s)", flush=True)
    return best


_BIAS_BANNER = """
================================================================================
🔴 UYARI — bu script'in "EN İYİ test" sayısı İYİMSER YANLIDIR.
   Epoch seçimi TEST kümesinde yapılıyor (best = max(best, test_acc)), yani test
   bir validation kümesi gibi kullanılıyor. Ölçülen yanlılık: +0.035
   (temiz protokol 0.756 ↔ bu yol 0.792). Yayınlanmış sayılarla KIYASLANAMAZ.

   ✅ Yayınlanabilir sayı için:  python shd_published_protocol.py
   Bu script hiperparametre keşfi / eğitim eğrisi içindir. Çıktıdaki `best*`
   yıldızı bu yanlılığı işaretler.
================================================================================
"""


def main():
    print(_BIAS_BANNER, flush=True)
    args = sys.argv[1:]
    syn = "synthetic" in args
    nums = [a for a in args if a.replace('.', '', 1).replace('e-', '', 1).isdigit()]
    nN = int(nums[0]) if len(nums) > 0 else 512
    ep = int(nums[1]) if len(nums) > 1 else 40
    gain = float(nums[2]) if len(nums) > 2 else 1.0
    pc = int(nums[3]) if len(nums) > 3 else 0        # 0 = tam veri
    use_aug = int(nums[4]) if len(nums) > 4 else 1
    lr = float(nums[5]) if len(nums) > 5 else 5e-3   # 6. arg: öğrenme hızı
    seed = int(os.environ.get("NOWA_SEED", "0"))      # çok-seed için env
    t0 = time.time()
    print(f"train_shd_gpu | backend={backend_name()} | model={MODEL} | {nN} nöron, "
          f"{ep} epoch, gain={gain}, lr={lr}, {'tam' if pc==0 else pc} örnek/sınıf, "
          f"aug={use_aug}, seed={seed}", flush=True)
    Xtr, ytr, Xte, yte = load(pc, syn)
    print(f"veri train={Xtr.shape} test={Xte.shape} spike/ex={Xtr.sum()/len(Xtr):.0f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    best = train_once(seed, nN, ep, gain, pc, use_aug, lr, Xtr, ytr, Xte, yte, dm)
    print(f"\nEN İYİ test={best:.3f} (rate-MLP baseline=0.50, şans=0.05)")
    print("→ rate-MLP kıyası: 0.50")


if __name__ == "__main__":
    main()
