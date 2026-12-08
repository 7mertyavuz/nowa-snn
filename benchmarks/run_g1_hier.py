r"""
run_g1_hier.py — G1 havuzlama-hiyerarşisi: OverlapConvEmbed(norm) → 2×2 max-pool.

g1_dvs_repr.md "çözüm" bölümünün sonraki-iş notu: "havuzlama-hiyerarşisi / daha büyük veri ile
marjı büyüt". ovlp-NORM (kararlı şampiyon, 0.746±0.009) accuracy marjı raw'a (0.737±0.021) göre
küçüktü (Δ+0.009, std-bantları örtüşüyor). Bu script HierPoolEmbed (dvs_encode.py) ile gerçek
translation-invariance (yerel max-pool) + boyut-azaltma eklenmiş 2-aşamalı front-end'i dener:
conv(k4s2,norm) → pool(2×2) → SSM. Amaç: overfit gap'i daha da düşürüp accuracy marjını büyütmek.

Çalıştır (GPU):
  DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_g1_hier.py [n_seeds=3] [ep=50]
"""
import sys

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from dvs_encode import (NB, SENSOR, HierPoolEmbed, OverlapConvEmbed, _load_dvs_cached,
                        _train_one, backend_name)

COLLAPSE = 0.20


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ep = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    ds = 4; W = SENSOR // ds; cap = 512; lr = 1e-3
    print(f"G1 HAVUZLAMA-HİYERARŞİSİ | backend={backend_name()} | W={W} ep={ep} "
          f"seeds={n_seeds}", flush=True)
    Xtr, ytr, Xte, yte = _load_dvs_cached(ds)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0

    variants = [
        ("raw-flatten", None),
        ("ovlp-NORM (şampiyon)", lambda s: OverlapConvEmbed(W, k=4, stride=2, d_embed=8, lr=lr, seed=s, relu=True, norm=True)),
        ("hier-pool-d16", lambda s: HierPoolEmbed(W, k=4, stride=2, d_embed=16, lr=lr, seed=s, relu=True)),
        ("hier-pool-d32", lambda s: HierPoolEmbed(W, k=4, stride=2, d_embed=32, lr=lr, seed=s, relu=True)),
    ]
    res = {name: [] for name, _ in variants}
    gap = {name: [] for name, _ in variants}
    for seed in range(n_seeds):
        print(f"\n--- seed {seed} ---", flush=True)
        for name, mk in variants:
            emb = mk(seed) if mk else None
            n_in = emb.n_out if emb else W * W * 2
            r = _train_one(f"{name}·s{seed}", Xtr, ytr, Xte, yte, dm, n_in=n_in, embed=emb,
                           cap=cap, ep=ep, lr=lr, gain=1.0, seed=seed)
            res[name].append(r["best"]); gap[name].append(r["gap"])

    print("\n" + "=" * 70)
    print(f"G1 HAVUZLAMA-HİYERARŞİSİ SONUÇ (gerçek DVS128, {n_seeds} seed, ep={ep})")
    print(f"  {'varyant':<22}{'mean±std':>16}{'çöküş':>8}{'gap':>8}{'seed-başı':>26}")
    for name, _ in variants:
        b = np.array(res[name]); g = np.array(gap[name]); nc = int((b < COLLAPSE).sum())
        print(f"  {name:<22}{b.mean():>10.3f}±{b.std():.3f}{nc:>6}/{len(b)}{g.mean():>8.3f}   "
              + "/".join(f"{x:.3f}" for x in b))
    rb = np.array(res["raw-flatten"]); ob = np.array(res["ovlp-NORM (şampiyon)"])
    best_hier = max(("hier-pool-d16", "hier-pool-d32"), key=lambda n: np.array(res[n]).mean())
    hb = np.array(res[best_hier])
    print(f"\n  [KARAR] en-iyi hiyerarşi = {best_hier}: ort {hb.mean():.3f}±{hb.std():.3f} "
          f"(çöküş {int((hb<COLLAPSE).sum())}/{n_seeds}) | ovlp-NORM {ob.mean():.3f} | "
          f"raw {rb.mean():.3f}")
    if (hb < COLLAPSE).sum() > 0:
        print("  → KARARSIZ (çöküş var) — hiyerarşi kararlılığı bozdu, KULLANILMAZ")
    elif hb.mean() > ob.mean() + hb.std():
        print("  → POZİTİF — havuzlama marjı SAĞLAM biçimde büyüttü")
    elif hb.mean() > ob.mean():
        print("  → BELİRSİZ POZİTİF — ort daha iyi ama gürültü sınırında (std'yi aşmıyor)")
    else:
        print("  → NEGATİF/NÖTR — havuzlama ovlp-NORM'u geçmedi")


if __name__ == "__main__":
    main()
