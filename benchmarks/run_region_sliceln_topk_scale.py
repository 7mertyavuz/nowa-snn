r"""
run_region_sliceln_topk_scale.py — top-k'nın region-izole kazancını STANDALONE ÖLÇEĞİNE
yaklaşarak tekrar dener.

`run_region_sliceln_topk.py`'nin kesin nötr sonucu (cap=48, 2-sınıf/bölge) "kalan açıklama
ÖLÇEK" diyerek bitmişti: standalone kazanç cap=512/11-sınıf/tam-veride ölçüldü; region-izole
cap=48/2-sınıf/az-örnek muhtemelen bu kapasite eşiğinin ALTINDA. Bu script cap'i ve bölge-başı
sınıf sayısını BÜYÜTÜP (cap=128, cls_per_task=4 → 3 bölge TÜM 11 DVS sınıfını kapsar, standalone'a
daha yakın kapasite/sınıf oranı) AYNI temiz (dilim-LN, drift=0) tabanda top-k'yı tekrar test eder.

Çalıştır (GPU + DVS_DIR):
    DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_region_sliceln_topk_scale.py
"""
import time

import numpy as np

from region_ssm import RegionSSM
from region_ssm_sliceln_topk import SpikingSSM2RegionLNTopK
from run_region_topk import _oracle_acc, _load_dvs_cached
from snn_gpu import _GPU


def _run_e2(topk, seed, X, y, T, nin, nc, cls_per_task, cap, epochs=3):
    cls_list = sorted(set(int(v) for v in y))
    tasks = [tuple(cls_list[i:i + cls_per_task]) for i in range(0, len(cls_list), cls_per_task)]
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
    return overall_route, float(np.mean(oracle_accs)), len(tasks), cert


def main():
    print(f"[RegionSSM+sliceLN+topk SCALE] backend={'GPU' if _GPU else 'CPU'}", flush=True)
    print("[DVS128] yükleniyor (steps=60, ds=4)...", flush=True)
    Xtr, ytr, Xte, yte = _load_dvs_cached(ds=4, nb_steps=60)
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    T, nin = X.shape[1], X.shape[2]; nc = int(y.max() + 1)
    print(f"  {len(X)} örnek, T={T}, kanal={nin}, {nc} sınıf toplam", flush=True)

    cap, cls_per_task = 128, 4     # 3 bölge (4+4+3 sınıf) TÜM 11 DVS sınıfını kapsar
    print(f"  ÖLÇEK: cap={cap} (önceki 48'in {cap/48:.1f}×), cls_per_task={cls_per_task} "
          f"(önceki 2'nin {cls_per_task/2:.0f}×)\n", flush=True)

    for topk, tag in [(0, f"dilim-LN dense (topk=0, cap={cap})"),
                      (64, f"dilim-LN + topk=64/{cap} (%50)"),
                      (32, f"dilim-LN + topk=32/{cap} (%25)")]:
        routes, oracles, certs = [], [], []
        t0 = time.time()
        for seed in range(3):
            route, oracle, n_regions, cert = _run_e2(topk, seed, X, y, T, nin, nc,
                                                      cls_per_task=cls_per_task, cap=cap)
            routes.append(route); oracles.append(oracle); certs.append(cert)
            print(f"  [{tag}] seed={seed} route={route:.3f} oracle={oracle:.3f} "
                  f"({n_regions} bölge) cert={'OK' if cert else 'FAIL'}", flush=True)
        r = np.array(routes); o = np.array(oracles)
        print(f"{tag:36s} route={r.mean():.3f}±{r.std():.3f}  oracle={o.mean():.3f}±{o.std():.3f}"
              f"  cert={'HEP OK' if all(certs) else 'FAIL VAR'}  ({time.time()-t0:.0f}s)\n", flush=True)


if __name__ == "__main__":
    main()
