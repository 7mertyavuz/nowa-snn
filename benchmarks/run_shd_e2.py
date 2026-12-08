"""
Görev 5 — Gerçek SHD üzerinde E2 açık-küme + hibrit.

SHD (Heidelberg Spiking Digits): konuşma verisi, DVS128'den FARKLI zamansal arena
(konuşmacı-holdout, ince zamanlama). E2 replay'siz yapısal izolasyon + routing bu güçlü
ssm2 tabanı (SHD birleşik 0.774) üstünde test edilir.

Protokol (run_dvs'in SHD karşılığı): 20 sınıf → 5 görev × 4 sınıf, rotasyonlu açık-küme
holdout (her görev sırayla held-out bilinmeyen). Kapalı-küme routing acc + açık-küme novelty
AUC + FPR@95TPR. Router'lar: input_ncm, bneck_in, hybrid, hybrid_adaptive, bneck_z (yapılı
SSM-öznitelik). Yerellik sertifikası her adımda kontrol edilir.

DÜRÜST çekince: SHD konuşmacı-holdout ile gelir (train/test AYRI konuşmacılar) — genelleme
zor (T7: e-prop 0.30, ssm2 birleşik 0.774). CIL + açık-küme daha da zor; sayılar düşük olabilir.

Çalıştır (GPU önerilir):
  $env:DVS_DIR yok; SHD data/'da. $env:NOWA_GPU="1"; python run_shd_e2.py [seed]
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from region_ssm import RegionSSM
from shd_data import load_shd
from snn_gpu import _GPU

F = np.float32


def _auc(pos, neg):
    pos = np.asarray(pos, np.float64); neg = np.asarray(neg, np.float64)
    allv = np.concatenate([pos, neg]); order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts); avg = (csum - counts + csum + 1) / 2.0; ranks = avg[inv]
    n = len(pos)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(neg)))


def _fpr95(pos, neg, tpr=0.95):
    pos = np.asarray(pos, np.float64); neg = np.asarray(neg, np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    tau = np.quantile(pos, 1 - tpr)
    return float(np.mean(neg >= tau))


def run_shd(seed, cls_per_task=4, cap_per_task=48, per_class=150, epochs=3,
            routers=("input_ncm", "bneck_in", "hybrid", "hybrid_adaptive", "bneck_z",
                     "bneck_h", "pc", "pc_bce", "pc_state", "pc_k"), net_cls=None):
    """net_cls: RegionSSM'e taşınacak alternatif SpikingSSM2 alt-sınıfı (ör.
    region_ssm_sliceln.SpikingSSM2RegionLN — H1b devam'ın dilim-LN düzeltmesi)."""
    print(f"[SHD] yükleniyor (T=100, 700 kanal)...", flush=True)
    Xtr, ytr, Xte, yte = load_shd(nb_steps=100)
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    print(f"  SHD: {len(X)} örnek, {len(set(y.tolist()))} sınıf, T={X.shape[1]}, "
          f"kanal={X.shape[2]}", flush=True)
    nc = int(y.max() + 1); T, nin = X.shape[1], X.shape[2]
    cls_list = sorted(set(int(v) for v in y))
    all_tasks = [tuple(cls_list[i:i + cls_per_task])
                 for i in range(0, len(cls_list), cls_per_task)]
    rng = np.random.default_rng(seed)
    # per-class alt-örnekleme (hız) + train/test bölme
    idx_by_c = {}
    for c in cls_list:
        ci = rng.permutation(np.where(y == c)[0])[:per_class + 60]
        idx_by_c[c] = ci

    def split(cls, tr_frac=0.7):
        tr, te = [], []
        for c in cls:
            ci = idx_by_c[c]; k = int(len(ci) * tr_frac)
            tr += list(ci[:k]); te += list(ci[k:])
        return np.array(tr), np.array(te)

    acc = {rt: [] for rt in routers}; auc = {rt: [] for rt in routers}
    fpr = {rt: [] for rt in routers}
    cert = True
    for ho in range(len(all_tasks)):
        UNKNOWN = all_tasks[ho]; KNOWN = [t for i, t in enumerate(all_tasks) if i != ho]
        net = RegionSSM(nin, nc, capacity=cap_per_task * len(KNOWN) + 16, seed=seed,
                        n_blocks=2, t_steps=T, net_cls=net_cls)
        te_all = []
        for cls in KNOWN:
            tri, tei = split(list(cls)); te_all += list(tei)
            r = net.grow_region(list(cls), k=cap_per_task)
            snap = net.snapshot_regions_upto(r)
            net.train_region(r, X[tri], y[tri], epochs=epochs, batch=100, read_epochs=6)
            post = net.snapshot_regions_upto(r)
            frozen_ln = net.regions[r]["start"] > 0
            bok = all(np.array_equal(a["W_in"], b["W_in"]) and np.array_equal(a["rho"], b["rho"])
                      and (not frozen_ln or (np.array_equal(a["ln_g"], b["ln_g"])
                                             and np.array_equal(a["ln_b"], b["ln_b"])))
                      for a, b in zip(snap["blocks"], post["blocks"]))
            cert = cert and bok
        _, un_te = split(list(UNKNOWN)); te_all = np.array(te_all)
        Xev = np.concatenate([X[te_all], X[un_te]]); yev = np.concatenate([y[te_all], y[un_te]])
        known_cls = [c for t in KNOWN for c in t]
        kn = np.isin(yev, known_cls); un = np.isin(yev, list(UNKNOWN))
        for rt in routers:
            a = net.accuracy(Xev[kn], yev[kn], router=rt)
            fk = net.familiarity(Xev[kn], router=rt); fu = net.familiarity(Xev[un], router=rt)
            acc[rt].append(a); auc[rt].append(_auc(fk, fu)); fpr[rt].append(_fpr95(fk, fu))
        print(f"  holdout {UNKNOWN}: " + " | ".join(
            f"{rt} acc={acc[rt][-1]:.3f} auc={auc[rt][-1]:.3f}" for rt in routers), flush=True)
    res = {rt: (float(np.mean(acc[rt])), float(np.mean(auc[rt])), float(np.mean(fpr[rt])))
           for rt in routers}
    return res, cert


def main():
    seed = next((int(a) for a in sys.argv[1:] if a.isdigit()), 0)
    net_cls = None
    if "sliceln" in sys.argv:                 # H1b devam: dilim-LN opt-in (varsayılan global-LN)
        from region_ssm_sliceln import SpikingSSM2RegionLN
        net_cls = SpikingSSM2RegionLN
    t0 = time.time()
    print("=" * 74)
    print(f"GÖREV 5 · GERÇEK SHD E2 açık-küme — RegionSSM (ssm2), seed={seed}, "
          f"backend={'GPU' if _GPU else 'CPU'}" + (" [dilim-LN]" if net_cls else ""))
    print("=" * 74)
    res, cert = run_shd(seed, net_cls=net_cls)
    print(f"\n  {'router':16s}{'KAPALI-acc':>11s}{'AÇIK-AUC':>10s}{'FPR@95TPR':>11s}")
    for rt, (a, au, f) in res.items():
        print(f"  {rt:16s}{a:>11.3f}{au:>10.3f}{f:>11.3f}")
    print(f"  YERELLİK SERTİFİKASI: {'GEÇTİ ✓' if cert else 'KIRILDI ✗'}")
    print(f"  süre: {time.time()-t0:.0f}s  |  DÜRÜST: konuşmacı-holdout zor arena (T7)")


if __name__ == "__main__":
    main()
