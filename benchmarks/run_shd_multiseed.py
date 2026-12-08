"""
SHD headline'ı çok-seed'e çıkar (panel varyans/anlamlılık) — ssm2 tabanı.

Şimdiye SHD 0.774 tek-seed (seed=0) idi. Bu sürücü aynı headline ayarını (512 nöron, 40 epoch,
gain 1.0, tam veri, aug açık, lr 5e-3) N seed koşar, veriyi BİR KEZ yükler, her seed'in en-iyi
test acc'sini toplar ve `stats.py` ile mean±std + bootstrap %95 CI raporlar.

Model NOWA_MODEL ile seçilir (headline: ssm2). e-prop tavanıyla kıyas için NOWA_MODEL=eprop ayrı koş.
Headline konfigi (M3 gate, 9 Tem): gain=3.0, lr=1e-3, aug=1, tam veri, L=2 (NOWA_BLOCKS=2).

Çalıştır (GPU):
    NOWA_MODEL=ssm2 NOWA_BLOCKS=2 python run_shd_multiseed.py            # seed 0..5 (6 seed)
    NOWA_MODEL=ssm2 NOWA_BLOCKS=2 python run_shd_multiseed.py 0 1 2 3 4  # seçili
Env: SHD_N (512), SHD_EP (40), SHD_GAIN (3.0), SHD_LR (1e-3) override.
"""
import os
import sys
import time

import _console_utf8  # noqa: F401
import numpy as np

import stats as st
from snn_gpu import backend_name
from train_shd_gpu import MODEL, NB, load, train_once

SEEDS = [int(s) for s in sys.argv[1:] if s.isdigit()] or [0, 1, 2, 3, 4, 5]
nN = int(os.environ.get("SHD_N", "512"))
ep = int(os.environ.get("SHD_EP", "40"))
lr = float(os.environ.get("SHD_LR", "1e-3"))     # headline: 1e-3 (5e-3 DEĞİL)
GAIN = float(os.environ.get("SHD_GAIN", "3.0"))  # headline: gain=3.0
PC, USE_AUG = 0, 1


def main():
    t0 = time.time()
    print(f"SHD çok-seed | backend={backend_name()} | model={MODEL} | {nN} nöron, {ep} epoch, "
          f"gain={GAIN}, lr={lr}, tam veri, aug | seeds={SEEDS}", flush=True)
    Xtr, ytr, Xte, yte = load(PC, False)
    print(f"veri train={Xtr.shape} test={Xte.shape} ({time.time()-t0:.0f}s)", flush=True)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0

    bests = []
    for s in SEEDS:
        b = train_once(s, nN, ep, GAIN, PC, USE_AUG, lr, Xtr, ytr, Xte, yte, dm, verbose=False)
        bests.append(b)
        print(f"  seed {s}: best test={b:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    arr = np.array(bests, np.float64)
    p, lo, hi = st.bootstrap_ci(arr)
    print("\n" + "=" * 70)
    print(f"SHD ({MODEL}) — {len(SEEDS)} seed headline")
    print(f"  test acc her seed: {[round(x, 3) for x in bests]}")
    print(f"  mean±std = {arr.mean():.3f} ± {arr.std():.3f}")
    print(f"  bootstrap %95 CI = {st.fmt_ci(p, lo, hi)}")
    print(f"  (e-prop tavanı ~0.30, rate-MLP 0.50, şans 0.05)")
    print("=" * 70)


if __name__ == "__main__":
    main()
