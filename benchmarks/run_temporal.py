"""
C1 — SNN'in doğal zamansal sahası: sentetik zamansal görevde SNN vs baseline'lar.

SNN (two-pass e-prop, CE) spike girişini doğrudan işler.

────────────────────────────────────────────────────────────────────────────────
BASELINE DÜZELTMESİ (2026-07) — eski karşılaştırma bir SAMAN ADAMdı
────────────────────────────────────────────────────────────────────────────────
Eski tablo yalnız "oran-MLP" (zaman-toplamı + lineer softmax) ile kıyaslıyordu ve
SNN=1.000 vs oran≈0.32 diye raporlanıyordu. Ama bu baseline TANIM GEREĞİ
başarısız olmak zorundadır: `make_temporal` görevinde sınıf bilgisi tamamen
"hangi kanal NE ZAMAN" zamanlamasındadır ve kanal marjinali sınıflar arası
~özdeştir. Zaman ekseninde toplam almak bilgiyi FİZİKSEL OLARAK yok eder.
Yani o tablo "SNN üstün" değil, "zaman-toplamı bilgiyi siler" diyordu — bu
tautolojiye yakındır ve bir hakem ilk buna takılır.

Doğru soru: SPIKING mi gerekiyor, yoksa sadece ZAMANI GÖRMEK mi yetiyor?
Bunun için zamanı gören ama spiking OLMAYAN baseline'lar eklendi:

  rate_linear   — zaman-toplamı + lineer softmax   (eski baseline; kontrol)
  flat_linear   — (T×C) düz tensör + lineer softmax (zamanı görür, model yok)
  flat_mlp      — (T×C) düz tensör + 1 gizli katmanlı MLP
  conv1d        — zamansal 1D evrişim + global max-pool + lineer (standart
                  non-spiking zamansal mimari)
  SNN           — NOW-A (two-pass e-prop)

OKUMA KILAVUZU:
  * flat_linear zaten yüksekse → bilgi ham tensörden LİNEER olarak çözülebiliyor;
    doğru mesaj "zaman önemli", "spiking gerekli" DEĞİL.
  * conv1d ≈ SNN ise → SNN'in avantajı doğrulukta değil; argüman ENERJİ/seyreklik
    eksenine taşınmalı (aynı doğruluk, çok daha az SynOps).
  * Tüm non-spiking baseline'lar düşük kalırsa → o zaman "spiking gerekli" iddiası
    gerçekten desteklenir.

Kullanım:
    python3 run_temporal.py <seed> <n_classes>   # ör: python3 run_temporal.py 0 8
"""
import sys
import time

import _console_utf8  # noqa: F401  (Türkçe Windows konsolu cp1254 → → çökertiyordu)
import numpy as np

from snn_scaled import ScaledSNN, onehot
from temporal_task import make_temporal

F = np.float32
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
NCLS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
NCH, T, CAP = 100, 50, 250

Xtr, ytr = make_temporal(n_classes=NCLS, per_class=500, seed=SEED)
Xte, yte = make_temporal(n_classes=NCLS, per_class=100, seed=SEED + 100)
dm = np.zeros(T); dm[int(T * 0.6):] = 1.0     # karar penceresi: son %40


def rate_baseline():
    """Zaman-toplamı özniteliğinde lineer softmax (oran/statik referans)."""
    Ftr = Xtr.sum(1); Fte = Xte.sum(1)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr = (Ftr - mu) / sd; Fte = (Fte - mu) / sd
    W = np.zeros((NCH, NCLS), F); b = np.zeros(NCLS, F); lr = 0.05
    for ep in range(60):
        o = np.random.default_rng(ep).permutation(len(Ftr))
        for i in range(0, len(o), 128):
            xb, yb = Ftr[o[i:i + 128]], ytr[o[i:i + 128]]
            z = xb @ W + b
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            d = (p - onehot(yb, NCLS)) / len(xb)
            W -= lr * xb.T @ d; b -= lr * d.sum(0)
    return float(((Fte @ W + b).argmax(1) == yte).mean())


class _Adam:
    """Minimal Adam (baseline'lar için; saf NumPy, scipy/torch yok)."""

    def __init__(self, params, lr=3e-3):
        self.p = params; self.lr = lr; self.t = 0
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.p, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            p -= self.lr * (self.m[i] / (1 - 0.9 ** self.t)) / (
                np.sqrt(self.v[i] / (1 - 0.999 ** self.t)) + 1e-8)


def _softmax_ce_grad(z, y, n_cls):
    """Softmax-CE: (olasılık − hedef) / B."""
    z = z - z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    return (p - onehot(y, n_cls)) / len(z), p


def flat_linear_baseline():
    """DÜZ (T×C) tensör üzerinde lineer softmax — zamanı görür, zamansal MODEL yok.

    EN KRİTİK KONTROL: bu baseline yüksek çıkarsa görev bilgisi ham tensörden
    LİNEER olarak çözülebiliyor demektir ve 'SNN gerekli' iddiası çöker; doğru
    mesaj yalnızca 'zaman-toplamı bilgiyi siler' olur."""
    Ftr = Xtr.reshape(len(Xtr), -1).astype(F)
    Fte = Xte.reshape(len(Xte), -1).astype(F)
    W = np.zeros((Ftr.shape[1], NCLS), F); b = np.zeros(NCLS, F)
    opt = _Adam([W, b], lr=3e-3)
    for ep in range(30):
        o = np.random.default_rng(ep).permutation(len(Ftr))
        for i in range(0, len(o), 128):
            xb, yb = Ftr[o[i:i + 128]], ytr[o[i:i + 128]]
            d, _ = _softmax_ce_grad(xb @ W + b, yb, NCLS)
            opt.step([xb.T @ d, d.sum(0)])
    return float(((Fte @ W + b).argmax(1) == yte).mean())


def flat_mlp_baseline(h=128):
    """DÜZ (T×C) tensör + 1 gizli katmanlı ReLU MLP (non-spiking, zamanı görür)."""
    Ftr = Xtr.reshape(len(Xtr), -1).astype(np.float64)
    Fte = Xte.reshape(len(Xte), -1).astype(np.float64)
    rng = np.random.default_rng(SEED)
    D = Ftr.shape[1]
    W1 = rng.normal(0, np.sqrt(2.0 / D), (D, h)); b1 = np.zeros(h)
    W2 = rng.normal(0, np.sqrt(2.0 / h), (h, NCLS)); b2 = np.zeros(NCLS)
    opt = _Adam([W1, b1, W2, b2], lr=3e-3)
    for ep in range(30):
        o = np.random.default_rng(ep).permutation(len(Ftr))
        for i in range(0, len(o), 128):
            xb, yb = Ftr[o[i:i + 128]], ytr[o[i:i + 128]]
            z1 = xb @ W1 + b1; a1 = np.maximum(z1, 0.0)
            d2, _ = _softmax_ce_grad(a1 @ W2 + b2, yb, NCLS)
            d1 = (d2 @ W2.T) * (z1 > 0)
            opt.step([xb.T @ d1, d1.sum(0), a1.T @ d2, d2.sum(0)])
    a1 = np.maximum(Fte @ W1 + b1, 0.0)
    return float(((a1 @ W2 + b2).argmax(1) == yte).mean())


def conv1d_baseline(n_filt=32, k=5):
    """Zamansal 1D evrişim + global max-pool + lineer — standart non-spiking
    zamansal mimari. SNN ile ADİL rakip: ikisi de zamanı modeller, biri spiking
    değil. Bu baseline SNN'e yaklaşırsa doğruluk argümanı düşer, enerji argümanı
    kalır (aynı ACC, çok daha az SynOps)."""
    rng = np.random.default_rng(SEED)
    Wc = rng.normal(0, np.sqrt(2.0 / (k * NCH)), (k * NCH, n_filt))
    bc = np.zeros(n_filt)
    Wo = rng.normal(0, np.sqrt(2.0 / n_filt), (n_filt, NCLS)); bo = np.zeros(NCLS)
    opt = _Adam([Wc, bc, Wo, bo], lr=3e-3)
    Tw = T - k + 1

    def im2col(X):
        """(B,T,C) → (B, T-k+1, k*C): her zaman penceresi bir satır."""
        B = len(X)
        out = np.empty((B, Tw, k * NCH), np.float64)
        for j in range(Tw):
            out[:, j, :] = X[:, j:j + k, :].reshape(B, -1)
        return out

    def forward(cols):
        z = cols @ Wc + bc                    # (B, Tw, F)
        a = np.maximum(z, 0.0)
        idx = a.argmax(1)                     # global max-pool (zaman ekseni)
        pooled = np.take_along_axis(a, idx[:, None, :], 1)[:, 0, :]
        return z, a, idx, pooled

    for ep in range(25):
        o = np.random.default_rng(ep).permutation(len(Xtr))
        for i in range(0, len(o), 128):
            b = o[i:i + 128]
            cols = im2col(Xtr[b].astype(np.float64)); yb = ytr[b]
            z, a, idx, pooled = forward(cols)
            d_out, _ = _softmax_ce_grad(pooled @ Wo + bo, yb, NCLS)
            d_pool = d_out @ Wo.T                              # (B, F)
            # max-pool geri: gradyan yalnız kazanan zaman adımına gider
            d_a = np.zeros_like(a)
            np.put_along_axis(d_a, idx[:, None, :], d_pool[:, None, :], 1)
            d_z = d_a * (z > 0)
            gWc = np.einsum('btd,btf->df', cols, d_z)
            opt.step([gWc, d_z.sum((0, 1)), pooled.T @ d_out, d_out.sum(0)])

    hits = 0
    for i in range(0, len(Xte), 500):
        cols = im2col(Xte[i:i + 500].astype(np.float64))
        _, _, _, pooled = forward(cols)
        hits += int(((pooled @ Wo + bo).argmax(1) == yte[i:i + 500]).sum())
    return hits / len(Xte)


def snn_run():
    net = ScaledSNN(NCH, NCLS, capacity=CAP, seed=SEED, lr=5e-3, w_in_gain=2.0)
    net.grow(CAP)

    def acc(X, y, bs=500):
        h = 0
        for i in range(0, len(X), bs):
            a, _ = net.run(X[i:i + bs], onehot(y[i:i + bs], NCLS), dm, learn=False)
            h += a * len(X[i:i + bs])
        return h / len(X)

    t0 = time.time()
    for ep in range(8):
        o = np.random.default_rng(ep).permutation(len(Xtr))
        for i in range(0, len(o), 100):
            b = o[i:i + 100]
            net.run(Xtr[b], onehot(ytr[b], NCLS), dm, learn=True, loss="ce")
        if ep % 2 == 1:
            print(f"  snn ep{ep} test={acc(Xte, yte):.3f} t={time.time()-t0:.0f}s",
                  flush=True)
    return acc(Xte, yte)


def main():
    print(f"Zamansal görev | {NCLS} sınıf, {NCH} kanal, T={T}, "
          f"şans={1/NCLS:.3f} | seed={SEED}", flush=True)
    t0 = time.time()
    res = {}
    for name, fn, note in [
            ("rate_linear", rate_baseline, "zaman-TOPLAMI + lineer (zamanı SİLER)"),
            ("flat_linear", flat_linear_baseline, "(T×C) düz + lineer (zamanı görür)"),
            ("flat_mlp", flat_mlp_baseline, "(T×C) düz + gizli katman"),
            ("conv1d", conv1d_baseline, "zamansal evrişim + max-pool"),
    ]:
        res[name] = fn()
        print(f"  {name:<14}{res[name]:.3f}   {note}  ({time.time()-t0:.0f}s)",
              flush=True)
    res["SNN"] = snn_run()

    print("\n" + "=" * 74)
    print(f"{'model':<16}{'spiking?':>10}{'zamanı görür?':>16}{'test ACC':>12}")
    print("-" * 74)
    rows = [("rate_linear", "hayır", "HAYIR (toplam)"), ("flat_linear", "hayır", "evet"),
            ("flat_mlp", "hayır", "evet"), ("conv1d", "hayır", "evet"),
            ("SNN (NOW-A)", "EVET", "evet")]
    for (nm, sp, tv), key in zip(rows, ["rate_linear", "flat_linear", "flat_mlp",
                                        "conv1d", "SNN"]):
        print(f"{nm:<16}{sp:>10}{tv:>16}{res[key]:>12.3f}")
    print(f"{'şans':<16}{'—':>10}{'—':>16}{1/NCLS:>12.3f}")
    print("=" * 74)

    best_ns = max(res["flat_linear"], res["flat_mlp"], res["conv1d"])
    print("YORUM:")
    if best_ns >= res["SNN"] - 0.02:
        print(f"  En iyi NON-SPIKING baseline {best_ns:.3f}, SNN {res['SNN']:.3f} —")
        print("  aralarında anlamlı fark YOK. Doğru mesaj: bu görevde ZAMANI GÖRMEK")
        print("  yeterli, SPIKING GEREKLİ DEĞİL. rate_linear'ın düşük kalması SNN'in")
        print("  üstünlüğünü değil, zaman-toplamının bilgiyi sildiğini gösterir.")
        print("  → C1'i 'SNN gerekli' kanıtı olarak SUNMAYIN. SNN'in argümanı burada")
        print("     doğruluk değil ENERJİdir: aynı ACC, çok daha az SynOps (bkz. energy.py).")
    else:
        print(f"  En iyi non-spiking baseline {best_ns:.3f} < SNN {res['SNN']:.3f} —")
        print("  zamanı gören non-spiking modeller de yetişemiyor. Bu, 'spiking/zamansal")
        print("  dinamik gerçekten katkı sağlıyor' iddiasını DESTEKLER.")
    print(f"\nRESULT seed={SEED} SNN={res['SNN']:.3f} rate={res['rate_linear']:.3f} "
          f"flat_lin={res['flat_linear']:.3f} flat_mlp={res['flat_mlp']:.3f} "
          f"conv1d={res['conv1d']:.3f} şans={1/NCLS:.3f}", flush=True)


if __name__ == "__main__":
    main()
