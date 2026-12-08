r"""
run_region_sliceln_topk.py — G2 eğitim-uyumlu top-k'yı TEMİZ (dilim-LN) tabanda tekrar test eder.

`run_region_topk.py`'nin NÖTR sonucu (region0-drift 0.252±0.142 gürültüsü içinde ölçüldü) ile
`run_region_sliceln.py`'nin KESİN POZİTİF sonucu (dilim-LN drift'i 0.000±0.000'a indirdi)
birleşince açık soru: top-k'nın standalone'daki güçlü düzenlileştirme kazancı, artık gürültüsüz
bir E2 tabanında GÖRÜNÜR MÜ? `region_ssm_sliceln_topk.py::SpikingSSM2RegionLNTopK` (dilim-LN +
top-k STE, FD-doğrulandı) ile aynı protokolü (3 sıralı bölge, cap=48, gerçek DVS128, 3 seed)
topk<cap (24=%50, 12=%25) ile koşar.

Çalıştır (GPU + DVS_DIR):
    DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_region_sliceln_topk.py
"""
import time

import numpy as np

from region_ssm import RegionSSM
from region_ssm_sliceln_topk import SpikingSSM2RegionLNTopK
from run_region_topk import _oracle_acc, _load_dvs_cached
from snn_gpu import _GPU


def _run_e2(topk, seed, X, y, T, nin, nc, cls_per_task=2, cap=48, epochs=3):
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
                    t_steps=T, net_cls=SpikingSSM2RegionLNTopK, topk=topk)
    region_of, test_of = [], []
    cert = True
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
    all_te = np.concatenate(test_of)
    overall_route = net.accuracy(X[all_te], y[all_te], router="input_ncm")
    oracle_accs = []
    for r, tei in zip(region_of, test_of):
        reg = net.regions[r]
        remap = {c: i for i, c in enumerate(reg["classes"])}
        y_local = np.array([remap[int(v)] for v in y[tei]], dtype=np.int64)
        oracle_accs.append(_oracle_acc(net, reg, X[tei], y_local))
    return overall_route, float(np.mean(oracle_accs)), cert


def main():
    print(f"[RegionSSM+sliceLN+topk] backend={'GPU' if _GPU else 'CPU'}", flush=True)
    print("[DVS128] yükleniyor (steps=60, ds=4)...", flush=True)
    Xtr, ytr, Xte, yte = _load_dvs_cached(ds=4, nb_steps=60)
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    T, nin = X.shape[1], X.shape[2]; nc = int(y.max() + 1)
    print(f"  {len(X)} örnek, T={T}, kanal={nin}", flush=True)

    for topk, tag in [(0, "dilim-LN dense (topk=0)"), (24, "dilim-LN + topk=24/48 (%50)"),
                      (12, "dilim-LN + topk=12/48 (%25)")]:
        routes, oracles, certs = [], [], []
        t0 = time.time()
        for seed in range(3):
            route, oracle, cert = _run_e2(topk, seed, X, y, T, nin, nc)
            routes.append(route); oracles.append(oracle); certs.append(cert)
            print(f"  [{tag}] seed={seed} route={route:.3f} oracle={oracle:.3f} "
                  f"cert={'OK' if cert else 'FAIL'}", flush=True)
        r = np.array(routes); o = np.array(oracles)
        print(f"{tag:32s} route={r.mean():.3f}±{r.std():.3f}  oracle={o.mean():.3f}±{o.std():.3f}"
              f"  cert={'HEP OK' if all(certs) else 'FAIL VAR'}  ({time.time()-t0:.0f}s)\n", flush=True)


if __name__ == "__main__":
    main()
