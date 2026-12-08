r"""
run_g1_ovlp_seeds.py — G1 örtüşen-conv front-end'in ÇOK-SEED sağlamlık doğrulaması.

g1_dvs_repr.md'nin tek denenmemiş varyantı örtüşen-conv (dvs_encode.OverlapConvEmbed). Tek-seed
ep=50 koşusunda ovlp-k4s2d8 0.777 ile raw-flatten 0.750'yi Δ+0.027 geçti — AMA bu 264 test
örneğinde gürültü sınırı (patch −0.027'de "negatif" ilan edilmişti, simetrik büyüklük). Bu script
raw-flatten vs ovlp-k4s2d8/d16'yı N seed'de koşup mean±std + seed-başı Δ verir → POZİTİF sağlam mı,
yoksa tek-seed şansı mı?

Çalıştır (GPU):
  DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_g1_ovlp_seeds.py [n_seeds=3] [ep=50]
"""
import sys

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from dvs_encode import (NB, SENSOR, OverlapConvEmbed, _load_dvs_cached,
                        _train_one, backend_name)


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ep = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    ds = 4; W = SENSOR // ds; cap = 512; lr = 1e-3
    print(f"G1 örtüşen-conv ÇOK-SEED | backend={backend_name()} | W={W} ep={ep} "
          f"seeds={n_seeds}", flush=True)
    Xtr, ytr, Xte, yte = _load_dvs_cached(ds)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0

    # (ad, embed-fabrikası) — embed=None → raw-flatten
    variants = [
        ("raw-flatten", None),
        ("ovlp-k4s2d8", lambda seed: OverlapConvEmbed(W, k=4, stride=2, d_embed=8, lr=lr, seed=seed, relu=True)),
        ("ovlp-k4s2d16", lambda seed: OverlapConvEmbed(W, k=4, stride=2, d_embed=16, lr=lr, seed=seed, relu=True)),
    ]
    best = {name: [] for name, _ in variants}
    gap = {name: [] for name, _ in variants}
    for seed in range(n_seeds):
        print(f"\n--- seed {seed} ---", flush=True)
        for name, mk in variants:
            emb = mk(seed) if mk else None
            n_in = emb.n_out if emb else W * W * 2
            r = _train_one(f"{name}·s{seed}", Xtr, ytr, Xte, yte, dm, n_in=n_in, embed=emb,
                           cap=cap, ep=ep, lr=lr, gain=1.0, seed=seed)
            best[name].append(r["best"]); gap[name].append(r["gap"])

    print("\n" + "=" * 66)
    print(f"G1 ÖRTÜŞEN-CONV ÇOK-SEED SONUÇ (gerçek DVS128, {n_seeds} seed, ep={ep})")
    print(f"  {'temsil':<16}{'best-test (mean±std)':>22}{'gap':>10}")
    rb = np.array(best["raw-flatten"])
    for name, _ in variants:
        b = np.array(best[name]); g = np.array(gap[name])
        print(f"  {name:<16}{b.mean():>13.3f}±{b.std():.3f}{g.mean():>10.3f}")
    print("\n  seed-başı Δ (varyant − raw):")
    for name, _ in variants:
        if name == "raw-flatten":
            continue
        d = np.array(best[name]) - rb
        print(f"    {name:<16}Δ = " + " ".join(f"{x:+.3f}" for x in d)
              + f"   ort {d.mean():+.3f}±{d.std():.3f}")
    # DÜRÜST karar: ortalama Δ, std'nin en az 1×'i kadar pozitif olmalı (gürültü değil)
    d8 = np.array(best["ovlp-k4s2d8"]) - rb
    robust = d8.mean() > 0 and d8.mean() > d8.std()
    print(f"\n  [KARAR] ovlp-k4s2d8 vs raw: ort Δ={d8.mean():+.3f} std={d8.std():.3f} → "
          + ("SAĞLAM POZİTİF" if robust else "GÜRÜLTÜ SINIRI / doğrulanmadı"))


if __name__ == "__main__":
    main()
