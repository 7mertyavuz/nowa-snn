"""
run_region_il.py — Split-MNIST class-IL: REPLAY'SİZ yapısal izolasyon (E2) ölçümü.

Fikir (aura-mind dersi): sürekli öğrenmeyi replay tamponuyla değil YAPISAL izolasyonla
çöz. Her görev izole nöron bölgesine + kendi okuyucusuna yazılır; eski bölgelere
BİT-DÜZEYİNDE dokunulmaz (test_locality_certificate.py). Test'te görev etiketi YOK →
denetimsiz routing bölgeyi seçer.

DÜRÜST BULGU (gerçek MNIST, ölç — iddia etme):
  - Yerellik sertifikası HER görevde geçer (izolasyon sağlam, replay yok).
  - SNN-öznitelik routing'i (ncm_z) gerçek MNIST'te ZAYIF (~0.29): SNN nöron
    yanıtları görevler-arası yeterince ayırt edici değil (dürüst negatif).
  - GİRDİ-prototip routing'i (input_ncm) güçlü (~0.82): her bölge yalnız kendi
    sınıflarının girdi ortalamasını saklar (izolasyon korunur) → NCM task-inference.
    Yani SNN izole sürekli-substratı + bölge-içi ayrımı sağlar; görev-çıkarımını
    ucuz per-bölge girdi istatistiği yapar. Replay tamponu YOK.

Karşılaştırma (BENCHMARKS.md, tek seed): grow tek başına ~0.18, grow+replay ~0.77,
MLP+ER ~0.89. input_ncm ~0.82 → grow_er'i replay'siz geçer, MLP+ER'ye yaklaşır.

Çalıştır:
  python run_region_il.py           # tam MNIST (yoksa GitHub aynasından klonlar)
  python run_region_il.py smoke     # sentetik (veri/GPU gerekmez — mekanizma dumanı)
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from region_snn import RegionSNN

F = np.float32
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
N_PER_TASK = 4000
EPOCHS = 3
NEURONS_PER_TASK = 100
HEADLINE = "input_ncm"     # dürüst headline router (SNN-özn. routing zayıf — bkz. ablation)


def task_data(X, y, classes, n, rng):
    idx = np.where(np.isin(y, classes))[0]
    idx = rng.permutation(idx)[:n]
    return X[idx], y[idx]


def run_region(Xtr, ytr, Xte, yte, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    net = RegionSNN(Xtr.shape[1], 10, capacity=NEURONS_PER_TASK * len(TASKS),
                    seed=seed, lr=5e-3, w_in_gain=5.0, t_steps=20)
    cert_ok = True
    for ti, cls in enumerate(TASKS):
        X, y = task_data(Xtr, ytr, list(cls), N_PER_TASK, rng)
        r = net.grow_region(list(cls), k=NEURONS_PER_TASK)
        snap = net.snapshot_regions_upto(r)
        net.train_region(r, X, y, epochs=EPOCHS, batch=100, read_epochs=6)
        post = net.snapshot_regions_upto(r)
        hid = np.array_equal(snap["hidden"], post["hidden"])
        rd = all(np.array_equal(a, b) for a, b in zip(snap["readouts"], post["readouts"]))
        cert_ok = cert_ok and hid and rd
        if verbose:
            acc_now = net.accuracy(Xte, yte, router=HEADLINE)
            print(f"  görev {ti} {cls}: bölge={net.regions[r]['size']}n | "
                  f"sertifika[gizli={hid} okuyucu={rd}] | ACC({HEADLINE})={acc_now:.3f}")
    return net, cert_ok


def _synth(seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, (10, 784)).astype(F)
    def make(n):
        y = rng.integers(0, 10, n)
        X = centers[y] + 0.3 * rng.normal(0, 1, (n, 784)).astype(F)
        X = np.clip((X - X.min()) / (np.ptp(X) + 1e-6), 0, 1).astype(F)
        return X, y.astype(np.int64)
    return (*make(6000), *make(2000))


def main():
    smoke = "smoke" in sys.argv
    seed = next((int(a) for a in sys.argv[1:] if a.isdigit()), 0)
    t0 = time.time()
    if smoke:
        print("[SMOKE] sentetik veri (mekanizma dumanı — gerçek sayı DEĞİL)")
        Xtr, ytr, Xte, yte = _synth(seed)
    else:
        from snn_scaled import load_mnist
        print("[MNIST] tam 28×28 yükleniyor...")
        Xtr, ytr, Xte, yte = load_mnist()

    print(f"\n=== snn_region (E2, REPLAY YOK) — seed {seed} ===")
    net, cert = run_region(Xtr, ytr, Xte, yte, seed=seed)

    print(f"\n  YERELLİK SERTİFİKASI: {'GEÇTİ ✓ (tüm eski bölgeler bit-aynı)' if cert else 'KIRILDI ✗'}")
    print(f"\n  --- routing ablasyonu (final class-IL ACC, şans=0.100) ---")
    accs = {r: net.accuracy(Xte, yte, router=r) for r in RegionSNN.ROUTERS}
    for r in sorted(accs, key=lambda k: -accs[k]):
        tag = "  ← headline (replay YOK)" if r == HEADLINE else ""
        print(f"    {r:11s}: {accs[r]:.3f}{tag}")
    print(f"\n  süre: {time.time()-t0:.1f}s")
    if smoke:
        assert cert, "smoke: sertifika kırıldı"
        assert max(accs.values()) > 0.5, "smoke: routing çöktü"
        print("\n[SMOKE] geçti — mekanizma + sertifika sağlam. Gerçek sayı: python run_region_il.py")


if __name__ == "__main__":
    main()
