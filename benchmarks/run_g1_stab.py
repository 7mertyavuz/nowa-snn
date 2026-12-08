r"""
run_g1_stab.py — G1 örtüşen-conv KARARSIZLIĞINI gider (1/3 seed init'ten şansa çöküyor).

run_g1_ovlp_seeds.py bulgusu: ovlp-k4s2d8 çalışan 2/3 seed'de raw'ı geçiyor (0.78) ama 1 seed'de
init'ten ölü-ağa (0.091 sabit) çöküyor → jointly-trained yoğun front-end + w_in_gain=1.0 SSM'i
doyuruyor. Bu script iki prensipli stabilizör'ü bilinen-çöken baseline'a karşı 3-seed'de test eder:
  A. daha düşük w_in_gain (blok0 W_in init sürüşünü azalt → doygunluğu önle)
  B. daha yavaş front-end lr (front-end erken çok hızlı hareket edip SSM'i bozmasın)
Amaç: çöküşü (best<0.2) SIFIRLA + çalışan-seed 0.78'i koru.

Çalıştır (GPU):
  DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_g1_stab.py [n_seeds=3] [ep=50]
"""
import sys

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from dvs_encode import NB, SENSOR, OverlapConvEmbed, _load_dvs_cached, _train_one, backend_name

COLLAPSE = 0.20     # best-test bunun altı = ölü-ağ çöküşü


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ep = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    ds = 4; W = SENSOR // ds; cap = 512; lr = 1e-3
    print(f"G1 örtüşen-conv STABİLİZASYON | backend={backend_name()} | W={W} ep={ep} "
          f"seeds={n_seeds}", flush=True)
    Xtr, ytr, Xte, yte = _load_dvs_cached(ds)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0

    # (etiket, w_in_gain, front-end lr). baseline = bilinen-çöken referans.
    configs = [
        ("baseline g1.0 flr1e-3", 1.0, 1e-3),
        ("A gain0.5",             0.5, 1e-3),
        ("A gain0.25",            0.25, 1e-3),
        ("B flr2e-4",             1.0, 2e-4),
    ]
    res = {name: [] for name, _, _ in configs}
    for seed in range(n_seeds):
        print(f"\n--- seed {seed} ---", flush=True)
        for name, gain, flr in configs:
            emb = OverlapConvEmbed(W, k=4, stride=2, d_embed=8, lr=flr, seed=seed, relu=True)
            r = _train_one(f"{name}·s{seed}", Xtr, ytr, Xte, yte, dm, n_in=emb.n_out, embed=emb,
                           cap=cap, ep=ep, lr=lr, gain=gain, seed=seed)
            res[name].append(r["best"])

    print("\n" + "=" * 70)
    print(f"G1 ÖRTÜŞEN-CONV STABİLİZASYON (gerçek DVS128, {n_seeds} seed, ep={ep})")
    print(f"  {'config':<22}{'mean±std':>16}{'çöküş':>8}{'seed-başı':>26}")
    for name, _, _ in configs:
        b = np.array(res[name]); nc = int((b < COLLAPSE).sum())
        seeds_str = "/".join(f"{x:.3f}" for x in b)
        print(f"  {name:<22}{b.mean():>10.3f}±{b.std():.3f}{nc:>6}/{len(b)}   {seeds_str}")
    # KARAR: çöküşü 0'a indiren + ort'u raw (~0.737) civarı/üstü tutan ilk config
    best_stable = None
    for name, _, _ in configs:
        if name.startswith("baseline"):
            continue
        b = np.array(res[name])
        if (b < COLLAPSE).sum() == 0 and b.mean() >= 0.72:
            best_stable = (name, b.mean(), b.std()); break
    if best_stable:
        print(f"\n  [KARAR] STABİLİZE: '{best_stable[0]}' çöküşü sıfırladı, "
              f"ort {best_stable[1]:.3f}±{best_stable[2]:.3f} (raw ~0.737) → örtüşen-conv KULLANILIR")
    else:
        print(f"\n  [KARAR] gain/lr stabilizasyonu YETMEDİ → normalizasyon (front-end LN) gerekli")


if __name__ == "__main__":
    main()
