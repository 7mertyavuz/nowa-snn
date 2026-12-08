"""
G4 öğrenilebilir-gecikme headline'ını çok-seed'e + eşleşmiş-anlamlılığa çıkar.

Şimdiye G4 tek-seed (taban 0.807 → +gecikme 0.826, Δ=+0.019). Bu doğal olarak EŞLEŞMİŞ bir
kıyas (aynı seed'de aynı ssm2 tabanı, tek fark: öğrenilebilir DelayLayer). Bu sürücü N seed'de
İKİ koşumu da yapar (taban + gecikme), SHD veriyi bir kez cache'ler, eşleşmiş best-test toplar,
`stats.py` ile eşleşmiş-bootstrap fark CI + Wilcoxon işaretli-sıra raporlar.

DÜRÜST NOT: G4 etkisi küçük (~+0.02); n=5'te Wilcoxon p<0.05 imkânsız (min 0.0625). Bu yüzden
6 seed koşulur → 6/6 seed'de gecikme kazanırsa kesin p=0.0312. Kesin kanıt = eşleşmiş-bootstrap
CI'nin 0'ı dışlaması (küçük ama tutarlı etki için doğru test).

Çalıştır (GPU, SHD data/SHD altında):
    NOWA_GPU=1 python run_delays_multiseed.py 0 1 2 3 4 5
Env: G4_EP(40), G4_CAP(512), G4_DMAX(12) override.
"""
import os
import sys
import time

import _console_utf8  # noqa: F401
import numpy as np

import stats as st
from learnable_delays import (DelayLayer, NB, _load_shd_cached, _train_one)
from snn_gpu import backend_name

SEEDS = [int(s) for s in sys.argv[1:] if s.isdigit()] or [0, 1, 2, 3, 4, 5]
ep = int(os.environ.get("G4_EP", "40"))
cap = int(os.environ.get("G4_CAP", "512"))
dmax = float(os.environ.get("G4_DMAX", "12"))
LR = 3e-3


def main():
    t0 = time.time()
    print(f"G4 çok-seed | backend={backend_name()} | ep={ep} cap={cap} d_max={dmax} | seeds={SEEDS}",
          flush=True)
    Xtr, ytr, Xte, yte = _load_shd_cached()
    print(f"veri train={Xtr.shape} test={Xte.shape}", flush=True)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0

    base_b, delay_b = [], []
    for s in SEEDS:
        rb = _train_one("taban", Xtr, ytr, Xte, yte, dm, cap, ep, LR, gain=1.0, seed=s)
        dl = DelayLayer(700, NB, d_max=dmax, lr=1e-2, seed=s)
        rd = _train_one("+gecikme", Xtr, ytr, Xte, yte, dm, cap, ep, LR, gain=1.0, delay=dl, seed=s)
        base_b.append(rb["best"]); delay_b.append(rd["best"])
        print(f"  >>> seed {s}: taban={rb['best']:.3f}  +gecikme={rd['best']:.3f}  "
              f"Δ={rd['best']-rb['best']:+.3f}  ({time.time()-t0:.0f}s)", flush=True)

    base = np.array(base_b, np.float64); delay = np.array(delay_b, np.float64)
    pb, blo, bhi = st.bootstrap_ci(base); pd, dlo, dhi = st.bootstrap_ci(delay)
    diff = st.paired_bootstrap_diff(delay, base)
    wil = st.wilcoxon_signed_rank(delay, base)
    print("\n" + "=" * 72)
    print(f"G4 öğrenilebilir-gecikme — {len(SEEDS)} seed, EŞLEŞMİŞ (gerçek SHD)")
    print(f"  taban    her seed: {[round(x,3) for x in base_b]}  → {st.fmt_ci(pb, blo, bhi)}")
    print(f"  +gecikme her seed: {[round(x,3) for x in delay_b]}  → {st.fmt_ci(pd, dlo, dhi)}")
    zero = "0 dışı ✓" if diff["excludes_zero"] else "0 içeriyor"
    print(f"  Eşleşmiş (+gecikme − taban): Δ={diff['mean_diff']:+.3f} "
          f"CI[{diff['ci_lo']:.3f}, {diff['ci_hi']:.3f}] ({zero}); "
          f"Wilcoxon p={wil['p_two_sided']:.4f} "
          f"(n={wil['n_effective']}, min p={wil['min_two_sided_p']:.4f})")
    print("  (rate-MLP 0.50, e-prop 0.30, SOTA ~0.95)")
    print("=" * 72)


if __name__ == "__main__":
    main()
