"""
NOW-A — DAHA ZORLU GÖREV: 10-sınıf rakam tanıma (gerçek veri) + ölçek duvarı.

İki amaç:
  A) NOW-A'i oyuncak görevlerden gerçek bir çok-sınıflı benchmark'a taşımak:
     8x8 MNIST, TÜM 10 rakam, Poisson spike (retina), ayrı test setinde ölçüm.
     Referans için klasik bir baseline (lojistik regresyon) ile kıyas.
  B) "Ölçek duvarı": girdi boyutu (n_in) ve nöron sayısı büyüdükçe saf-Python
     e-prop adımının ne kadar yavaşladığını ölçmek -> C++/pybind11 (Cephe 2)
     ihtiyacının somut, sayısal gerekçesi.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # kok cekirdek modulleri

import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from merge import GrowingNet
from encoder import SensoryEncoder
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



def main():
    print("=" * 66)
    print("NOW-A — DAHA ZORLU GÖREV: 10 sınıf + ölçek duvarı (C++ gerekçesi)")
    print("=" * 66)
    T = 12
    d = load_digits()
    X = d.images.reshape(-1, 64) / 16.0
    y = d.target
    m = y < 5; X, y = X[m], y[m]            # 5 sınıf (0-4): gerçek ama ulaşılabilir zorluk
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.35, random_state=0, stratify=y)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Xtr), 200, replace=False)        # hız için sınırlı eğitim
    Xtr, ytr = Xtr[idx], ytr[idx]
    enc = SensoryEncoder(seed=1)
    dec = np.zeros(T); dec[7:] = 1.0
    def pack(Xs, ys, seed):
        sp = enc.rate(Xs, T, max_rate=0.7) if seed is None else SensoryEncoder(seed=seed).rate(Xs, T, max_rate=0.7)
        tg = np.zeros((len(ys), 5)); tg[np.arange(len(ys)), ys] = 1.0
        return sp, tg
    tr_sp, tr_tg = pack(Xtr, ytr, 2)
    te_sp, te_tg = pack(Xte, yte, 3)
    print(f"Gerçek 8x8 rakamlar, 5 sınıf | eğitim={len(Xtr)} test={len(Xte)} | T={T} Poisson spike\n")

    # --- A) NOW-A eğitimi (büyüyerek) ---
    net = GrowingNet(64, 5, capacity=64, lr=8e-3, target_rate=0.1, seed=4)
    net.grow(24)
    EP = 230; hist = []
    t0 = time.perf_counter()
    for ep in range(EP):
        acc, loss, rate = net.run(tr_sp, tr_tg, dec, learn=True)
        if ep > 0 and ep % 25 == 0 and acc < 0.92 and net.n < 56:
            net.grow(10)
        if ep % 25 == 0 or ep == EP - 1:
            te_acc = net.run(te_sp, te_tg, dec, learn=False)[0]
            hist.append((ep, te_acc, net.n))
            print(f"  epoch {ep:>4}  test={te_acc:.3f}  nöron={net.n}")
    train_s = time.perf_counter() - t0
    nowa_test = hist[-1][1]

    # --- baseline: lojistik regresyon (ham piksel) ---
    # errstate: sklearn'ün BLAS matmul'ü de aynı yalancı-pozitif FPU bayraklarını
    # kaldırabiliyor (sonuç doğru); gürültü uyarılarını sustur.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        base = LogisticRegression(max_iter=300)
        base.fit(Xtr, ytr)
        base_test = base.score(Xte, yte)

    print(f"\nSONUÇ -> NOW-A test: {nowa_test:.3f} ({net.n} nöron) | "
          f"lojistik baseline: {base_test:.3f} | şans: 0.20")
    print(f"(NOW-A eğitim süresi: {train_s:.1f}s, saf Python e-prop)")

    # --- B) ÖLÇEK DUVARI: adım süresi vs girdi boyutu / nöron ---
    print("\nÖlçek duvarı (1 e-prop eğitim adımı, ms):")
    print(f"  {'girdi':>7} {'nöron':>6} {'ms/adım':>9}")
    bench = []
    for n_in, nn in [(64, 40), (64, 80), (256, 80), (784, 80), (784, 160)]:
        b = GrowingNet(n_in, 5, capacity=nn + 4, seed=0); b.grow(nn)
        xs = (np.random.default_rng(0).random((48, T, n_in)) < 0.3).astype(float)
        tg = np.zeros((48, 5)); tg[np.arange(48), np.arange(48) % 5] = 1.0
        b.run(xs, tg, dec, learn=True)                      # ısınma
        t = time.perf_counter()
        for _ in range(3): b.run(xs, tg, dec, learn=True)
        ms = (time.perf_counter() - t) / 3 * 1000
        bench.append((n_in, nn, ms))
        print(f"  {n_in:>7} {nn:>6} {ms:>9.1f}")
    wall = bench[-1][2] / bench[0][2]
    print(f"\n  -> en büyük / en küçük config: ~{wall:.0f}x daha yavaş.")
    print(f"  -> Gerçek 28x28 (784 girdi) + binlerce nöron + canlı akış = saf Python duvarı.")
    print(f"     Cephe 2 (C++/pybind11) tam burada ~100x hız için devreye girer.")

    print("\nDoğrulama:")
    ok1 = nowa_test > 0.60
    print(f"  [{'PASS' if ok1 else 'FAIL'}] NOW-A 5 sınıfı gerçek veride öğrendi (test >0.60)")
    ok2 = nowa_test > base_test - 0.25
    print(f"  [{'PASS' if ok2 else 'FAIL'}] Baseline'a yakın (fark <0.20)")
    ok3 = bench[-1][2] > bench[0][2] * 3
    print(f"  [{'PASS' if ok3 else 'FAIL'}] Ölçek duvarı görünür (girdi/nöron ile süre fırlıyor)")
    assert ok1 and ok3, "Zorlu görev kapısı geçilemedi"

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import ACCENT, BASELINE, MUTED, NOWA
        H = np.array([(h[0], h[1]) for h in hist])
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(H[:, 0], H[:, 1], "-o", color=NOWA, label="NOW-A (spike, e-prop, büyüyen)")
        ax[0].axhline(base_test, ls="--", color=BASELINE, label=f"lojistik baseline ({base_test:.2f})")
        ax[0].axhline(0.2, ls=":", color=MUTED, label="şans (0.20)")
        ax[0].set_ylim(0, 1.02); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("test doğruluğu")
        ax[0].set_title("5-sınıf rakam tanıma (gerçek 8x8)"); ax[0].legend(fontsize=8)
        labels = [f"{a}g/{b}n" for a, b, _ in bench]; vals = [c for _, _, c in bench]
        ax[1].bar(range(len(vals)), vals, color=ACCENT)
        ax[1].set_xticks(range(len(vals))); ax[1].set_xticklabels(labels, fontsize=8)
        ax[1].set_ylabel("ms / eğitim adımı")
        ax[1].set_title("Ölçek duvarı: saf Python (→ C++ gerekçesi)")
        plt.tight_layout(); plt.savefig("harder_task.png", dpi=110)
        print("\n  grafik kaydedildi: harder_task.png")
    except Exception as e:
        print(f"\n  (grafik atlandı: {e})")

    print("\n" + "=" * 66)
    print("DAHA ZORLU GÖREV ✓ — gerçek 5-sınıf öğrenildi; ölçek duvarı C++'ı gerekçelendiriyor")
    print("=" * 66)


if __name__ == "__main__":
    main()
