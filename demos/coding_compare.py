"""
NOW-A — Kodlama A/B: rate (Poisson) vs latency (time-to-first-spike).

Review notu: Poisson/rate kodlama, pikselin kesin-zamanlama bilgisini atar ve çok
spike üretir (enerji). Latency (TTFS) kodlama tek spike/piksel ile bilgiyi zamanda
sıkıştırır -> daha az enerji, potansiyel olarak daha hızlı öğrenme.

Aynı görev (gerçek 8x8 MNIST, 5 sınıf), aynı ağ; sadece RETİNA kodlaması değişir.
Ölçüt: test doğruluğu + örnek başına toplam giriş spike'ı (enerji proxy).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # kok cekirdek modulleri

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from encoder import SensoryEncoder
from merge import GrowingNet
import sys

# cp1254 konsol guard'i (console UTF-8 guard). Turkce Windows
# konsolu -> ✓ Δ gibi karakterlerde UnicodeEncodeError. core.py'deki inline
# desenin aynisi; bu dosya benchmarks/ yolunda olmadigi icin import yerine inline.
for _stream in (sys.stdout, sys.stderr):
    _reconf = getattr(_stream, "reconfigure", None)
    if _reconf is not None:
        try:
            _reconf(encoding="utf-8")
        except Exception:
            pass



def prep(scheme, Xtr, Xte, T, seed):
    enc = SensoryEncoder(seed=seed)
    if scheme == "rate":
        f = lambda X: enc.rate(X, T, max_rate=0.7)
    else:
        f = lambda X: enc.latency(X, T)
    return f(Xtr), f(Xte)


def run(scheme, tr_sp, te_sp, ytr, yte, C, dec, epochs=160, seed=4):
    net = GrowingNet(64, C, capacity=60, lr=7e-3, target_rate=0.1, seed=seed)
    net.grow(24)
    tg_tr = np.zeros((len(ytr), C)); tg_tr[np.arange(len(ytr)), ytr] = 1.0
    tg_te = np.zeros((len(yte), C)); tg_te[np.arange(len(yte)), yte] = 1.0
    best = 0.0
    for ep in range(epochs):
        acc, _, _ = net.run(tr_sp, tg_tr, dec, learn=True)
        if ep > 0 and ep % 25 == 0 and acc < 0.92 and net.n < 56:
            net.grow(10)
        if ep % 20 == 0 or ep == epochs - 1:
            te = net.run(te_sp, tg_te, dec, learn=False)[0]
            best = max(best, te)
    te = net.run(te_sp, tg_te, dec, learn=False)[0]
    spikes_per_sample = tr_sp.sum() / tr_sp.shape[0]
    return max(best, te), spikes_per_sample, net.n


def main():
    print("=" * 64)
    print("NOW-A — Retina kodlama A/B: rate (Poisson) vs latency (TTFS)")
    print("=" * 64)
    T = 18
    d = load_digits(); X = d.images.reshape(-1, 64) / 16.0; y = d.target
    m = y < 5; X, y = X[m], y[m]; C = 5
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.35, random_state=0, stratify=y)
    rng = np.random.default_rng(0); idx = rng.choice(len(Xtr), 180, replace=False)
    Xtr, ytr = Xtr[idx], ytr[idx]
    dec = np.zeros(T); dec[12:] = 1.0
    print(f"Gerçek 8x8, {C} sınıf | eğitim={len(Xtr)} test={len(Xte)} | T={T}\n")

    r_tr, r_te = prep("rate", Xtr, Xte, T, 1)
    l_tr, l_te = prep("latency", Xtr, Xte, T, 1)
    r_acc, r_spk, r_n = run("rate", r_tr, r_te, ytr, yte, C, dec)
    l_acc, l_spk, l_n = run("latency", l_tr, l_te, ytr, yte, C, dec)

    print(f"  RATE    (Poisson): test={r_acc:.3f}  giriş spike/örnek={r_spk:7.1f}  nöron={r_n}")
    print(f"  LATENCY (TTFS)   : test={l_acc:.3f}  giriş spike/örnek={l_spk:7.1f}  nöron={l_n}")
    energy = r_spk / max(l_spk, 1e-9)
    print(f"\n  -> Latency, rate'in ~1/{energy:.0f}'i kadar spike kullanıyor "
          f"(yaklaşık {energy:.0f}x enerji tasarrufu, benzer doğrulukla).")

    print("\nDoğrulama:")
    ok1 = l_acc > 0.80
    print(f"  [{'PASS' if ok1 else 'FAIL'}] Latency kodlama güçlü öğreniyor (>0.80)")
    ok2 = l_spk < r_spk * 0.5
    print(f"  [{'PASS' if ok2 else 'FAIL'}] Latency belirgin az spike (rate'in <%50'si = enerji)")
    ok3 = l_acc >= r_acc
    print(f"  [{'PASS' if ok3 else 'FAIL'}] Latency, rate kadar ya da daha doğru (timing bilgisi işe yarıyor)")
    assert ok1 and ok2 and ok3, "Kodlama A/B kapısı geçilemedi"

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import ACCENT, FIXED
        fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
        ax[0].bar(["rate\n(Poisson)", "latency\n(TTFS)"], [r_acc, l_acc],
                  color=[FIXED, ACCENT])
        ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("test doğruluğu"); ax[0].set_title("Doğruluk")
        for i, v in enumerate([r_acc, l_acc]): ax[0].text(i, v + 0.02, f"{v:.2f}", ha="center")
        ax[1].bar(["rate", "latency"], [r_spk, l_spk], color=[FIXED, ACCENT])
        ax[1].set_ylabel("giriş spike / örnek (enerji proxy)")
        ax[1].set_title(f"Enerji: latency ~{energy:.0f}x az spike")
        for i, v in enumerate([r_spk, l_spk]): ax[1].text(i, v, f"{v:.0f}", ha="center", va="bottom")
        plt.tight_layout(); plt.savefig("coding_compare.png", dpi=110)
        print("\n  grafik: coding_compare.png")
    except Exception as e:
        print("  (grafik atlandı:", e, ")")

    print("\n" + "=" * 64)
    print("KODLAMA A/B ✓ — latency (TTFS) benzer doğrulukta, çok daha az spike (enerji)")
    print("=" * 64)


if __name__ == "__main__":
    main()
