r"""
run_region_sliceln.py — H1b devam'ın "AYRI bulgu" düzeltme adayı: SpikingSSM2RegionLN
(bölge-dilimi başına LayerNorm) region0-drift'i (paylaşımlı LN istatistiği yüzünden dense'te
bile bölge-0'ın oracle-doğruluğunun yeni bölge eklendikçe şansa çökmesi) giderir mi?

`run_region_topk.py` ile AYNI protokol (3 sıralı bölge, 2 sınıf/görev, cap=48, gerçek DVS128,
3 seed) — yalnız net_cls = SpikingSSM2RegionLN (topk=0, dense; bu turun konusu topk DEĞİL,
LN-dilimlenmesi). Kıyas: global-LN (mevcut RegionSSM varsayılanı) vs dilim-LN.

Çalıştır (GPU + DVS_DIR):
    DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_region_sliceln.py
"""
import time

import numpy as np

from region_ssm import RegionSSM
from region_ssm_sliceln import SpikingSSM2RegionLN
from run_region_topk import _oracle_acc, _load_dvs_cached
from snn_gpu import _GPU


def _run_e2(net_cls, seed, X, y, T, nin, nc, cls_per_task=2, cap=48, epochs=3):
    cls_list = sorted(set(int(v) for v in y))
    tasks = [tuple(cls_list[i:i + cls_per_task]) for i in range(0, min(6, len(cls_list)), cls_per_task)]
    rng = np.random.default_rng(seed)
    idx_by_c = {c: rng.permutation(np.where(y == c)[0]) for c in cls_list}

    def split(cls, frac=0.7):
        tr, te = [], []
        for c in cls:
            ci = idx_by_c[c]; k = int(len(ci) * frac)
            tr += list(ci[:k]); te += list(ci[k:])
        return np.array(tr), np.array(te)

    net = RegionSSM(nin, nc, capacity=cap * len(tasks) + 16, seed=seed, n_blocks=2,
                    t_steps=T, net_cls=net_cls)
    region_of, test_of = [], []
    cert = True

    def region0_oracle():
        reg0 = net.regions[0]
        remap = {c: i for i, c in enumerate(reg0["classes"])}
        y_local = np.array([remap[int(v)] for v in y[test_of[0]]], dtype=np.int64)
        return _oracle_acc(net, reg0, X[test_of[0]], y_local)

    r0_history = []
    for cls in tasks:
        tri, tei = split(list(cls))
        r = net.grow_region(list(cls), k=cap)
        snap = net.snapshot_regions_upto(r)
        net.train_region(r, X[tri], y[tri], epochs=epochs, batch=100, read_epochs=6)
        post = net.snapshot_regions_upto(r)
        frozen_ln = net.regions[r]["start"] > 0
        step_ok = all(np.array_equal(a["W_in"], b["W_in"]) and np.array_equal(a["rho"], b["rho"])
                     and (not frozen_ln or (np.array_equal(a["ln_g"], b["ln_g"])
                                            and np.array_equal(a["ln_b"], b["ln_b"])))
                     for a, b in zip(snap["blocks"], post["blocks"]))
        cert = cert and step_ok
        region_of.append(r); test_of.append(tei)
        r0_history.append(region0_oracle())
    all_te = np.concatenate(test_of)
    overall_route = net.accuracy(X[all_te], y[all_te], router="input_ncm")
    oracle_accs = []
    for r, tei in zip(region_of, test_of):
        reg = net.regions[r]
        remap = {c: i for i, c in enumerate(reg["classes"])}
        y_local = np.array([remap[int(v)] for v in y[tei]], dtype=np.int64)
        oracle_accs.append(_oracle_acc(net, reg, X[tei], y_local))
    oracle_mean = float(np.mean(oracle_accs))
    return overall_route, oracle_mean, oracle_accs, r0_history, cert


def main():
    print(f"[RegionSSM+sliceLN] backend={'GPU' if _GPU else 'CPU'}", flush=True)
    print("[DVS128] yükleniyor (steps=60, ds=4)...", flush=True)
    Xtr, ytr, Xte, yte = _load_dvs_cached(ds=4, nb_steps=60)
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    T, nin = X.shape[1], X.shape[2]; nc = int(y.max() + 1)
    print(f"  {len(X)} örnek, T={T}, kanal={nin}", flush=True)

    from spiking_ssm2 import SpikingSSM2
    for net_cls, tag in [(SpikingSSM2, "global-LN (mevcut varsayılan)"),
                         (SpikingSSM2RegionLN, "dilim-LN (bölge-başına)")]:
        routes, oracles, gaps, certs = [], [], [], []
        t0 = time.time()
        for seed in range(3):
            overall_route, oracle_mean, oracle_accs, r0_hist, cert = _run_e2(
                net_cls, seed, X, y, T, nin, nc)
            routes.append(overall_route); oracles.append(oracle_mean); certs.append(cert)
            r0_first, r0_last = r0_hist[0], r0_hist[-1]
            gaps.append(abs(r0_first - r0_last))
            print(f"  [{tag}] seed={seed} route-acc={overall_route:.3f} oracle-mean={oracle_mean:.3f} "
                  f"region0-oracle-izi={'/'.join(f'{v:.3f}' for v in r0_hist)} "
                  f"(|Δilk-son|{abs(r0_first-r0_last):.3f}) cert={'OK' if cert else 'FAIL'}", flush=True)
        r = np.array(routes); o = np.array(oracles); g = np.array(gaps)
        print(f"{tag:30s} route={r.mean():.3f}±{r.std():.3f}  oracle={o.mean():.3f}±{o.std():.3f}"
              f"  |region0-drift|={g.mean():.3f}±{g.std():.3f}  cert={'HEP OK' if all(certs) else 'FAIL VAR'}"
              f"  ({time.time()-t0:.0f}s)\n", flush=True)


if __name__ == "__main__":
    main()
