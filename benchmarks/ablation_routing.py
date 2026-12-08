"""
ablation_routing.py — RegionSNN denetimsiz-routing ablasyonu (E2).

aura-mind disiplini: routing seçimi bir İDDİA değil, ÖLÇÜLMÜŞ karardır. Aynı eğitilmiş
substrat + izole bölgeler üzerinde 4 yönlendirici karşılaştırılır (yalnız çıkarım-anı
routing değişir; eğitim/izolasyon aynı):

  confidence : bölge okuyucusunun max-softmax güveni  (naif task-inference)
  ncm        : ham max-kosinüs NCM                     (recency yanlı)
  energy_z   : standartlaştırılmış aktivasyon-enerjisi
  ncm_z      : standartlaştırılmış max-kosinüs NCM     (default — recency-nötr)

Çalıştır:  python ablation_routing.py            # sentetik (hızlı, veri gerekmez)
           python ablation_routing.py mnist      # tam split-MNIST
"""
import sys
import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from region_snn import RegionSNN

F = np.float32
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


def _synth(seed, dim=784, n_tr=6000, n_te=2000):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, (10, dim)).astype(F)
    def make(n):
        y = rng.integers(0, 10, n)
        X = centers[y] + 0.3 * rng.normal(0, 1, (n, dim)).astype(F)
        X = np.clip((X - X.min()) / (np.ptp(X) + 1e-6), 0, 1).astype(F)
        return X, y.astype(np.int64)
    return (*make(n_tr), *make(n_te))


def train(Xtr, ytr, seed, npt=100, epochs=3):
    rng = np.random.default_rng(seed)
    net = RegionSNN(Xtr.shape[1], 10, capacity=npt * len(TASKS),
                    seed=seed, lr=5e-3, w_in_gain=5.0, t_steps=20)
    for cls in TASKS:
        idx = rng.permutation(np.where(np.isin(ytr, cls))[0])[:4000]
        r = net.grow_region(list(cls), k=npt)
        net.train_region(r, Xtr[idx], ytr[idx], epochs=epochs, batch=100, read_epochs=6)
    return net


def main():
    mnist = "mnist" in sys.argv
    seeds = [0, 1, 2] if mnist else [0, 1]
    if mnist:
        from snn_scaled import load_mnist
        Xtr, ytr, Xte, yte = load_mnist()
        data = None
    else:
        print("[SMOKE] sentetik veri — router karşılaştırması (gerçek sayı DEĞİL)\n")
        data = [_synth(s) for s in seeds]

    results = {r: [] for r in RegionSNN.ROUTERS}
    for si, seed in enumerate(seeds):
        if mnist:
            xtr, ytr_, xte, yte_ = Xtr, ytr, Xte, yte
        else:
            xtr, ytr_, xte, yte_ = data[si]
        net = train(xtr, ytr_, seed)
        line = [f"seed {seed}:"]
        for r in RegionSNN.ROUTERS:
            acc = net.accuracy(xte, yte_, router=r)
            results[r].append(acc)
            line.append(f"{r}={acc:.3f}")
        print("  " + "  ".join(line))

    print("\n=== ROUTER ABLASYONU (class-IL ACC, şans=0.100) ===")
    ranked = sorted(results.items(), key=lambda kv: -np.mean(kv[1]))
    for r, accs in ranked:
        print(f"  {r:11s}: {np.mean(accs):.3f} ± {np.std(accs):.3f}")
    best = ranked[0][0]
    print(f"\n  KAZANAN: {best}  → RegionSNN default'u ({'DOĞRULANDI' if best=='ncm_z' else 'GÖZDEN GEÇİR'})")


if __name__ == "__main__":
    main()
