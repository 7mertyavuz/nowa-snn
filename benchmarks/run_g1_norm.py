r"""
run_g1_norm.py — G1 örtüşen-conv çöküşünü FRONT-END NORMALİZASYONU ile gider.

run_g1_stab.py sonucu: skaler kaldıraçlar (w_in_gain, front-end lr) örtüşen-conv'un 1/3-seed
init'ten ölü-SSM çöküşünü (0.091) GİDERMEDİ — hepsi seed 1'de çöktü. Kalan prensipli kaldıraç:
front-end çıktısına afin'siz LayerNorm (dvs_encode.OverlapConvEmbed(norm=True)) → SSM'e giren
temsilin ölçek/dağılımını init'ten BAĞIMSIZ sabitler. Hipotez: normalize edilmiş girdi SSM'i
ölü-basinden çıkarır → çöküş SIFIR, çalışan-seed 0.78 korunur.

Bu script raw-flatten (ref) + ovlp-norm'u 3-seed'de kıyaslar; çöküş-sayısı + mean±std + karar.

Çalıştır (GPU):
  DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_g1_norm.py [n_seeds=3] [ep=50]
"""
import sys

import numpy as np

from dvs_encode import NB, SENSOR, OverlapConvEmbed, _load_dvs_cached, _train_one, backend_name

COLLAPSE = 0.20


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ep = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    ds = 4; W = SENSOR // ds; cap = 512; lr = 1e-3
    print(f"G1 örtüşen-conv FRONT-END-NORM | backend={backend_name()} | W={W} ep={ep} "
          f"seeds={n_seeds}", flush=True)
    Xtr, ytr, Xte, yte = _load_dvs_cached(ds)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0

    variants = [
        ("raw-flatten", None),
        ("ovlp-nonorm", lambda s: OverlapConvEmbed(W, k=4, stride=2, d_embed=8, lr=lr, seed=s, relu=True, norm=False)),
        ("ovlp-NORM", lambda s: OverlapConvEmbed(W, k=4, stride=2, d_embed=8, lr=lr, seed=s, relu=True, norm=True)),
    ]
    res = {name: [] for name, _ in variants}
    for seed in range(n_seeds):
        print(f"\n--- seed {seed} ---", flush=True)
        for name, mk in variants:
            emb = mk(seed) if mk else None
            n_in = emb.n_out if emb else W * W * 2
            r = _train_one(f"{name}·s{seed}", Xtr, ytr, Xte, yte, dm, n_in=n_in, embed=emb,
                           cap=cap, ep=ep, lr=lr, gain=1.0, seed=seed)
            res[name].append(r["best"])

    print("\n" + "=" * 66)
    print(f"G1 ÖRTÜŞEN-CONV FRONT-END-NORM (gerçek DVS128, {n_seeds} seed, ep={ep})")
    print(f"  {'varyant':<14}{'mean±std':>16}{'çöküş':>8}{'seed-başı':>26}")
    for name, _ in variants:
        b = np.array(res[name]); nc = int((b < COLLAPSE).sum())
        print(f"  {name:<14}{b.mean():>10.3f}±{b.std():.3f}{nc:>6}/{len(b)}   "
              + "/".join(f"{x:.3f}" for x in b))
    rb = np.array(res["raw-flatten"]); bn = np.array(res["ovlp-NORM"])
    fixed = (bn < COLLAPSE).sum() == 0
    beats = bn.mean() > rb.mean()
    if fixed and beats:
        v = "ÇÖZDÜ — norm çöküşü sıfırladı VE raw'ı geçti → örtüşen-conv KULLANILIR (G1 POZİTİF)"
    elif fixed:
        v = "KISMİ — norm çöküşü sıfırladı ama raw'ı geçmedi (kararlı ama kazanç yok)"
    else:
        v = "YETMEDİ — norm da çöküşü gidermedi → başka mekanizma (SSM-init/blok0-LN)"
    print(f"\n  [KARAR] ovlp-NORM ort {bn.mean():.3f} (çöküş {int((bn<COLLAPSE).sum())}/{n_seeds}) "
          f"vs raw {rb.mean():.3f} → {v}")


if __name__ == "__main__":
    main()
