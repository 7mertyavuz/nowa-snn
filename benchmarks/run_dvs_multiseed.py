"""
DVS128 headline'ı çok-seed'e çıkar (panel varyans/anlamlılık) — ssm2 tabanı.

Şimdiye DVS128 0.750 tek-seed (seed=0) idi (M2 gate, 9 Tem). Bu sürücü aynı headline ayarını
(ssm2, 512 nöron, L=2, 40 epoch, gain 1.0, ds=4, lr=1e-3, aug kapalı) N seed koşar, veriyi BİR
KEZ yükler, her seed'in en-iyi test acc'sini toplar, `stats.py` ile mean±std + bootstrap %95 CI verir.

ÖNEMLİ (headline ayarını korumak için launcher şunları set ETMELİ):
    NOWA_MODEL=ssm2  NOWA_BLOCKS=2  NOWA_GPU=1  DVS_DIR=C:\\dvsdata

Çalıştır (GPU + DVS yerelde):
    NOWA_MODEL=ssm2 NOWA_BLOCKS=2 DVS_DIR=C:\\dvsdata python run_dvs_multiseed.py 0 1 2 3 4 5
Env: DVS_N(512), DVS_EP(40), DVS_DS(4), DVS_LR(1e-3), DVS_AUG(0) override.
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import sys
import time

import _console_utf8  # noqa: F401
import numpy as np

import stats as st
from snn_gpu import backend_name
from train_dvs_gpu import MODEL, NB, SENSOR, load, train_once

SEEDS = [int(s) for s in sys.argv[1:] if s.isdigit()] or [0, 1, 2, 3, 4, 5]
nN = int(os.environ.get("DVS_N", "512"))
ep = int(os.environ.get("DVS_EP", "40"))
ds = int(os.environ.get("DVS_DS", "4"))
lr = float(os.environ.get("DVS_LR", "1e-3"))
use_aug = int(os.environ.get("DVS_AUG", "0"))
GAIN = 1.0


def main():
    W = SENSOR // ds
    t0 = time.time()
    print(f"DVS çok-seed | backend={backend_name()} | model={MODEL} | blocks={os.environ.get('NOWA_BLOCKS','?')} "
          f"| {nN} nöron, {ep} epoch, ds={ds} ({W}×{W}×2), lr={lr}, aug={use_aug} | seeds={SEEDS}",
          flush=True)
    Xtr, ytr, Xte, yte = load(ds, False)
    print(f"veri train={Xtr.shape} test={Xte.shape} ({time.time()-t0:.0f}s)", flush=True)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0

    bests = []
    for s in SEEDS:
        b = train_once(s, nN, ep, GAIN, ds, use_aug, lr, Xtr, ytr, Xte, yte, dm, W, verbose=False)
        bests.append(b)
        print(f"  seed {s}: best test={b:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    arr = np.array(bests, np.float64)
    p, lo, hi = st.bootstrap_ci(arr)
    print("\n" + "=" * 70)
    print(f"DVS128 ({MODEL}) — {len(SEEDS)} seed headline")
    print(f"  test acc her seed: {[round(x, 3) for x in bests]}")
    print(f"  mean±std = {arr.mean():.3f} ± {arr.std():.3f}")
    print(f"  bootstrap %95 CI = {st.fmt_ci(p, lo, hi)}")
    print(f"  (e-prop tabanı 0.53, naif-BPTT 0.35, şans 0.091; basit yöntemler ~0.7-0.9)")
    print("=" * 70)


if __name__ == "__main__":
    main()
