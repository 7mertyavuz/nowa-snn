"""F1.3 — C1'i AYIRT EDİCİ hale getir: zamansal bağlama (binding) arenası.

NEDEN. `run_temporal.py`'nin görevi (`make_temporal`) bir yetenek kanıtı değil,
sağlık kontrolüdür: tam koşumda düz **lineer** sınıflandırıcı da 1.000 yapıyor
(3/3 tohum), yani "SNN gerekli" iddiası desteklenmiyor ve geri çekildi.
Yol haritası F1.3'ün kabul ölçütü: *"flat_linear şansa yaklaşırken SNN yüksek
kalmalı."* Bu script onu ölçer.

GÖREV (`temporal_task.make_temporal_bind`). Sınıf = (A + B) mod n_classes; A
dizinin BAŞINDA, B SONUNDA. Bilgi yalnız iki ipucunun ETKİLEŞİMİNDE olduğu için
lineer okuyucu **tanım gereği** şansta kalır (marjinaller sınıftan bağımsız).
Çözmek için (a) A'yı B gelene kadar hatırlamak, (b) nonlineer birleştirmek gerekir.

DÜRÜST OKUMA — bu görev "spiking gerekli" DEMEZ. `flat_mlp` de (non-spiking,
zamanı gören, nonlineer) büyük ölçüde çözer. Ayırt ettiği şey **lineer vs
nonlineer zamansal model**dir. SNN'in bu arenadaki argümanı doğruluk değil
enerjidir (aynı ACC, çok daha az SynOps — bkz. `energy.py`).

Çalıştır:
    python run_temporal_bind.py            # tohum 0,1,2
    python run_temporal_bind.py 0 1 2 3 4 5
"""
import os
import sys
import time

import _console_utf8  # noqa: F401
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snn_scaled import ScaledSNN, onehot  # noqa: E402
from temporal_task import make_temporal_bind  # noqa: E402

F = np.float32
SEEDS = [int(s) for s in sys.argv[1:] if s.isdigit()] or [0, 1, 2]
NCLS, NCH, T = 4, 40, 40
PER_CLASS, PER_CLASS_TE = 252, 80   # n_classes'a tam bolunur (marjinal sizinti yok)
CHANCE = 1.0 / NCLS
SNN_CAP, SNN_EPOCHS, SNN_GAIN = 200, 12, 3.0


def _lin(Ftr, ytr, Fte, yte, epochs=80, lr=0.02):
    """Lineer softmax — zamanı görür ama nonlineer birleştirme yapamaz."""
    W = np.zeros((Ftr.shape[1], NCLS), F); b = np.zeros(NCLS, F)
    for ep in range(epochs):
        o = np.random.default_rng(ep).permutation(len(Ftr))
        for i in range(0, len(o), 64):
            xb, yb = Ftr[o[i:i + 64]], ytr[o[i:i + 64]]
            z = xb @ W + b
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            d = (p - onehot(yb, NCLS)) / len(xb)
            W -= lr * xb.T @ d; b -= lr * d.sum(0)
    return float(((Fte @ W + b).argmax(1) == yte).mean())


def _mlp(Ftr, ytr, Fte, yte, h=256, epochs=300, lr=3e-3, seed=0):
    """1 gizli katmanlı ReLU MLP — nonlineer, zamanı görür, spiking DEĞİL."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 1 / np.sqrt(Ftr.shape[1]), (Ftr.shape[1], h)).astype(F)
    b1 = np.zeros(h, F)
    W2 = rng.normal(0, 1 / np.sqrt(h), (h, NCLS)).astype(F); b2 = np.zeros(NCLS, F)
    for ep in range(epochs):
        o = np.random.default_rng(ep).permutation(len(Ftr))
        for i in range(0, len(o), 64):
            xb, yb = Ftr[o[i:i + 64]], ytr[o[i:i + 64]]
            hh = np.maximum(xb @ W1 + b1, 0)
            z = hh @ W2 + b2
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            d = (p - onehot(yb, NCLS)) / len(xb)
            dh = (d @ W2.T) * (hh > 0)
            W2 -= lr * (hh.T @ d); b2 -= lr * d.sum(0)
            W1 -= lr * (xb.T @ dh); b1 -= lr * dh.sum(0)
    hh = np.maximum(Fte @ W1 + b1, 0)
    return float(((hh @ W2 + b2).argmax(1) == yte).mean())


def _snn(Xtr, ytr, Xte, yte, dm, seed):
    net = ScaledSNN(NCH, NCLS, capacity=SNN_CAP, seed=seed, lr=5e-3,
                    w_in_gain=SNN_GAIN)
    net.grow(SNN_CAP)
    for ep in range(SNN_EPOCHS):
        o = np.random.default_rng(seed * 100 + ep).permutation(len(Xtr))
        for i in range(0, len(o), 100):
            b = o[i:i + 100]
            net.run(Xtr[b], onehot(ytr[b], NCLS), dm, learn=True, loss="ce")
    acc, _ = net.run(Xte, onehot(yte, NCLS), dm, learn=False)
    return float(acc)


def run_seed(seed):
    Xtr, ytr = make_temporal_bind(n_classes=NCLS, n_ch=NCH, T=T,
                                  per_class=PER_CLASS, seed=seed)
    Xte, yte = make_temporal_bind(n_classes=NCLS, n_ch=NCH, T=T,
                                  per_class=PER_CLASS_TE, seed=seed + 100)
    # karar penceresi SONDA: B ipucu görülmeden sınıf belirlenemez
    dm = np.zeros(T); dm[int(T * 0.85):] = 1.0

    flat_tr = Xtr.reshape(len(Xtr), -1).astype(F)
    flat_te = Xte.reshape(len(Xte), -1).astype(F)
    rate_tr, rate_te = Xtr.sum(1), Xte.sum(1)
    mu, sd = rate_tr.mean(0), rate_tr.std(0) + 1e-6

    out = {}
    out["rate_linear"] = _lin(((rate_tr - mu) / sd).astype(F), ytr,
                              ((rate_te - mu) / sd).astype(F), yte)
    out["flat_linear"] = _lin(flat_tr, ytr, flat_te, yte)
    out["flat_mlp"] = _mlp(flat_tr, ytr, flat_te, yte, seed=seed)
    out["SNN (NOW-A)"] = _snn(Xtr, ytr, Xte, yte, dm, seed)
    return out


def main():
    print("=" * 74)
    print("F1.3 — ZAMANSAL BAĞLAMA ARENASI (C1'in ayırt edici hâli)")
    print("=" * 74)
    print(f"Görev: sınıf = (A + B) mod {NCLS}; A dizinin başında, B sonunda.")
    print(f"{NCLS} sınıf, {NCH} kanal, T={T}, per_class={PER_CLASS}, şans={CHANCE:.3f}")
    print("Bilgi yalnız iki ipucunun ETKİLEŞİMİNDE → lineer okuyucu tanım gereği çöker.\n")

    t0 = time.time()
    rows = {}
    for s in SEEDS:
        r = run_seed(s)
        for k, v in r.items():
            rows.setdefault(k, []).append(v)
        print(f"  [tohum {s}] " + "  ".join(f"{k}={v:.3f}" for k, v in r.items())
              + f"  ({time.time()-t0:.0f}s)", flush=True)

    print("\n" + "-" * 74)
    print(f"{'model':<16}{'spiking?':>10}{'nonlineer?':>12}{'ACC ort±std':>18}")
    print("-" * 74)
    meta = {"rate_linear": ("hayır", "hayır"), "flat_linear": ("hayır", "hayır"),
            "flat_mlp": ("hayır", "EVET"), "SNN (NOW-A)": ("EVET", "EVET")}
    for k, v in rows.items():
        a = np.array(v)
        sp, nl = meta[k]
        print(f"{k:<16}{sp:>10}{nl:>12}{a.mean():>11.3f}±{a.std():.3f}")
    print(f"{'şans':<16}{'—':>10}{'—':>12}{CHANCE:>11.3f}")
    print("-" * 74)

    fl = np.mean(rows["flat_linear"]); sn = np.mean(rows["SNN (NOW-A)"])
    mp = np.mean(rows["flat_mlp"])
    print("\nSONUÇ:")
    if fl < CHANCE + 0.10 and sn > 0.80:
        print(f"  ✅ KABUL ÖLÇÜTÜ KARŞILANDI — flat_linear şansta ({fl:.3f} vs "
              f"{CHANCE:.3f}), SNN yüksek ({sn:.3f}).")
        print("  `make_temporal`in aksine bu görev bir YETENEK kanıtıdır: zamanı")
        print("  görmek yetmiyor, HATIRLAMAK + NONLİNEER BİRLEŞTİRMEK gerekiyor.")
    else:
        print(f"  ❌ Ölçüt karşılanmadı (flat_linear={fl:.3f}, SNN={sn:.3f}).")
    print(f"\n  ⚠ DÜRÜST SINIR: flat_mlp de {mp:.3f} yapıyor. Yani bu arena")
    print("  'SPIKING gerekli' DEMİYOR — 'lineer yetmiyor, nonlineer zamansal model")
    print("  gerekiyor' diyor. SNN'in buradaki argümanı doğruluk değil ENERJİdir.")
    print("=" * 74)


if __name__ == "__main__":
    main()
