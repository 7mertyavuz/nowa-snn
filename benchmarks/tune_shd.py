"""
SHD ayar taraması (HIZLI teşhis) — SNN'i gerçek SHD'nin spike-yoğunluğuna ayarla.

Sorun: gerçek SHD ~5243 spike/örnek (sentetik vekilin ~40×'i). run_shd_cil'in
MNIST'ten devralınan w_in_gain=5.0'ı bu yoğunlukta ağı DOYURUYOR (spike oranı ~%50+
→ zamansal ayrım yok → öğrenme çöküyor). Bu betik, tam class-IL koşusunu (dakikalar)
beklemeden doğru gain'i bulur:

  1) Her gain için ÖNCE tek ileri geçişte SPIKE ORANI ölçülür (eğitimsiz, saniyeler).
     Sağlıklı ~%5-15/adım; ~%40+ doygunluk (kötü); ~%1 ölü (kötü).
  2) Umut veren gain'lerde küçük ALT-KÜMEDE BİRLEŞİK (CIL değil, tüm 20 sınıf
     birlikte) eğitim + test — SNN'in SHD'yi öğrenip öğrenemediğini izole eder
     (unutma karışmadan). Birleşik test yüksekse, CIL'deki düşüklük unutmadandır;
     birleşik de düşükse sorun temsil/öğrenme.

Kullanım (gerçek SHD data/SHD/ altında olmalı):
    python tune_shd.py                 # gain süpürmesi (alt-küme, hızlı)
    python tune_shd.py 100 6           # <örnek/sınıf> <epoch>  (daha büyük = yavaş)
    python tune_shd.py synthetic       # sentetik SHD ile betik testi (veri gerektirmez)
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_scaled import ScaledSNN, onehot

F = np.float32
N_CLASSES = 20
NB_STEPS = 100
# Gerçek SHD ~5243 spike/örnek (sentetiğin 40×'i) → drive ∝ gain×spike, bu yüzden
# gerçek verinin sağlıklı gain aralığı DÜŞÜK. Geniş-düşük süpürme:
GAINS = [0.1, 0.25, 0.5, 1.0]


def get_subset(per_class, seed=0, synthetic=False):
    """Dengeli alt-küme (per_class/sınıf) — hız için. (Xtr,ytr,Xte,yte)."""
    if synthetic:
        import os
        import tempfile
        from shd_data import load_shd_h5, make_synthetic_shd
        d = tempfile.mkdtemp()
        make_synthetic_shd(os.path.join(d, "tr.h5"), n_per_class=per_class, seed=seed)
        make_synthetic_shd(os.path.join(d, "te.h5"), n_per_class=max(10, per_class // 3),
                           seed=seed + 9)
        Xtr, ytr = load_shd_h5(os.path.join(d, "tr.h5"), NB_STEPS)
        Xte, yte = load_shd_h5(os.path.join(d, "te.h5"), NB_STEPS)
        return Xtr, ytr, Xte, yte
    from shd_data import load_shd
    Xtr, ytr, Xte, yte = load_shd(nb_steps=NB_STEPS)
    rng = np.random.default_rng(seed)

    def balance(X, y, k):
        keep = []
        for c in range(N_CLASSES):
            idx = np.where(y == c)[0]
            keep.extend(rng.choice(idx, min(k, len(idx)), replace=False))
        keep = rng.permutation(keep)
        return X[keep], y[keep]

    Xtr, ytr = balance(Xtr, ytr, per_class)
    Xte, yte = balance(Xte, yte, max(20, per_class // 3))
    return Xtr, ytr, Xte, yte


def spike_rate(net, X, dm, bs=200):
    """Tek ileri geçişte ortalama spike oranı (%/adım) — doygunluk teşhisi."""
    n, nin = net.n, net.n_in
    a, thr = net.alpha, net.thr
    Wact = net.W[:n, :nin + n]
    tot = 0.0; steps = 0
    xb = X[:bs]
    v = np.zeros((len(xb), n), F); z = np.zeros((len(xb), n), F)
    for t in range(len(dm)):
        v = a * v + np.concatenate([xb[:, t, :], z], 1) @ Wact.T - z * thr
        z = (v > thr).astype(F)
        tot += float(z.mean()); steps += 1
    return tot / steps * 100.0


def joint_acc(net, dm, X, y, bs=400):
    h = 0
    for i in range(0, len(X), bs):
        acc, _ = net.run(X[i:i + bs], onehot(y[i:i + bs], N_CLASSES), dm, learn=False)
        h += acc * len(X[i:i + bs])
    return h / len(X)


def main():
    args = [a for a in sys.argv[1:]]
    synthetic = "synthetic" in args
    nums = [a for a in args if a.isdigit()]
    per_class = int(nums[0]) if nums else 80
    epochs = int(nums[1]) if len(nums) > 1 else 6
    print(f"SHD ayar taraması | {'SENTETİK' if synthetic else 'GERÇEK'} | "
          f"{per_class} örnek/sınıf, {epochs} epoch, birleşik (CIL değil)", flush=True)
    t0 = time.time()
    Xtr, ytr, Xte, yte = get_subset(per_class, synthetic=synthetic)
    print(f"veri: train={Xtr.shape} test={Xte.shape} "
          f"ort spike/örnek={Xtr.sum()/len(Xtr):.0f}  ({time.time()-t0:.0f}s)", flush=True)
    dm = np.zeros(NB_STEPS); dm[int(NB_STEPS * 0.3):] = 1.0

    # 1) hızlı doygunluk teşhisi (eğitimsiz)
    print("\n--- spike oranı (eğitimsiz; sağlıklı ~%5-15, >%40 doygun) ---", flush=True)
    rates = {}
    for g in GAINS:
        net = ScaledSNN(700, N_CLASSES, capacity=200, seed=0, lr=5e-3, w_in_gain=g)
        net.grow(200)
        rates[g] = spike_rate(net, Xtr, dm)
        print(f"  gain={g:<4} spike_oranı={rates[g]:.1f}%/adım", flush=True)

    # sadece sağlıklı-bant gainlerde eğit (doygun/ölü olanı atla → süre tasarrufu)
    healthy = [g for g in GAINS if 1.0 <= rates[g] <= 45.0]
    if not healthy:
        healthy = GAINS
        print("  (uyarı: hiçbir gain sağlıklı bantta değil — hepsi denenecek)", flush=True)

    # 2) birleşik eğitim + test (SNN SHD'yi öğrenebiliyor mu?)
    print("\n--- birleşik eğitim (20 sınıf birlikte) ---", flush=True)
    best = (None, -1)
    for g in healthy:
        net = ScaledSNN(700, N_CLASSES, capacity=200, seed=0, lr=5e-3, w_in_gain=g)
        net.grow(200)
        for ep in range(epochs):
            o = np.random.default_rng(ep).permutation(len(Xtr))
            for i in range(0, len(o), 100):
                b = o[i:i + 100]
                net.run(Xtr[b], onehot(ytr[b], N_CLASSES), dm, learn=True, loss="ce")
        tr = joint_acc(net, dm, Xtr, ytr); te = joint_acc(net, dm, Xte, yte)
        print(f"  gain={g:<4} train={tr:.3f} test={te:.3f}  ({time.time()-t0:.0f}s)",
              flush=True)
        if te > best[1]:
            best = (g, te)
    print(f"\nEN İYİ: gain={best[0]} test={best[1]:.3f} (şans={1/N_CLASSES:.3f})")
    print("→ Bu gain'i run_shd_cil.py make_snn'e koy; sonra tam class-IL'i tekrar koş.\n"
          "  test>>0.05 ve rate-MLP'ye (0.50) yakın/üstündeyse zamansal tez gerçek "
          "veride ayakta; hâlâ çok düşükse temsil/kodlama sorunu (T, t_max, lr).")


if __name__ == "__main__":
    main()
