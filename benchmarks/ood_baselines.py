"""
Görev 2 — Standart OOD baseline kıyasları.

Soru: NOW-A'in bneck_in/hybrid/input_ncm novelty skorları LİTERATÜRÜN standart açık-küme
yöntemlerinden (MSP, energy, Mahalanobis) iyi mi, yoksa bilinen yöntemler yeter mi?
- MSP yakınsa → NOW-A'in OOD vaadi zayıflar.
- NOW-A iyiyse → moat güçlenir.

Baseline'lar (bölge-izole mimariye uyarlanmış; her bölgenin AYRI okuyucusu var → global skor
= bölgeler üstünde max, izolasyona sadık):
  * MSP  (Hendrycks 2017): max softmax olasılığı; familiarite = bölgeler-üstü max.
  * Energy (Liu 2020): logsumexp(logits); in-dist daha yüksek; familiarite = bölgeler-üstü max.
  * Mahalanobis (Lee 2018): ÖZNİTELİK uzayında sınıf-koşullu Gauss + paylaşımlı kovaryans;
    skor = max_c -(f-μ_c)ᵀΛ(f-μ_c); familiarite = bölgeler-üstü max.

NOW-A router'ları (karşılaştırma): input_ncm, bneck_in, hybrid.

Bölge feature-Gauss istatistikleri EĞİTİM sırasında (etiket elde iken) hesaplanıp stash edilir;
yalnız kendi-veri → izolasyon korunur. Öznitelik = net._region_features (SNN latent, bölge dilimi).

Çalıştır: python ood_baselines.py [seed]   # MNIST 5-holdout rotasyon
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import sys
import time

import numpy as np

from region_snn import RegionSNN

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


def fit_feature_gauss(net, reg, X, y):
    """Bölge öznitelik uzayında sınıf-koşullu ortalama + paylaşımlı precision (Mahalanobis).
    Yalnız bu bölgenin kendi (X,y) verisi → izolasyon korunur."""
    fr = net._region_features(reg, X).astype(np.float64)     # (N, size)
    cls = reg["classes"]; remap = {c: i for i, c in enumerate(cls)}
    yl = np.array([remap[int(v)] for v in y])
    d = fr.shape[1]
    mus = np.zeros((len(cls), d)); cov = np.zeros((d, d))
    for li in range(len(cls)):
        m = (yl == li)
        if m.sum() == 0:
            continue
        mus[li] = fr[m].mean(0)
        cen = fr[m] - mus[li]
        cov += cen.T @ cen
    cov /= max(len(fr), 1)
    cov += 1e-3 * np.eye(d)                                   # shrinkage (kararlı ters)
    prec = np.linalg.inv(cov)
    return mus.astype(F), prec.astype(F)


def region_logits(net, reg, X):
    fr = net._region_features(reg, X)
    return fr @ reg["Wo"].T, fr


def ood_familiarity(net, gauss, X, method, batch=500):
    """method ∈ {msp, energy, maha}. Familiarite = bölgeler-üstü max (yüksek=tanıdık)."""
    out = np.full(len(X), -1e30, dtype=np.float64)
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        best = np.full(len(xb), -1e30)
        for ri, reg in enumerate(net.regions):
            logits, fr = region_logits(net, reg, xb)
            logits = np.asarray(logits, np.float64)
            if method == "msp":
                p = np.exp(logits - logits.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                sc = p.max(1)
            elif method == "energy":
                sc = np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1)) + logits.max(1)
            elif method == "maha":
                mus, prec = gauss[ri]
                fr = np.asarray(fr, np.float64)
                best_c = np.full(len(xb), -1e30)
                for c in range(len(mus)):
                    dif = fr - mus[c]
                    md = -np.einsum("bi,ij,bj->b", dif, prec, dif)   # -(Mahalanobis²)
                    best_c = np.maximum(best_c, md)
                sc = best_c
            else:
                raise ValueError(method)
            best = np.maximum(best, sc)
        out[i:i + len(xb)] = best
    return out


def ood_predict(net, gauss, X, method, batch=500):
    """Kapalı-küme sınıf tahmini (baseline'ın kendi karar kuralıyla)."""
    preds = np.empty(len(X), np.int64)
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        best = np.full(len(xb), -1e30); best_cls = np.zeros(len(xb), np.int64)
        for ri, reg in enumerate(net.regions):
            logits, fr = region_logits(net, reg, xb)
            logits = np.asarray(logits, np.float64); cls = np.array(reg["classes"])
            if method in ("msp", "energy"):
                if method == "msp":
                    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                    sc = p.max(1)
                else:
                    sc = np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1)) + logits.max(1)
                loc = logits.argmax(1)
            else:  # maha
                mus, prec = gauss[ri]; fr = np.asarray(fr, np.float64)
                mds = np.stack([-np.einsum("bi,ij,bj->b", fr - mus[c], prec, fr - mus[c])
                                for c in range(len(mus))], 1)
                sc = mds.max(1); loc = mds.argmax(1)
            take = sc > best; best[take] = sc[take]; best_cls[take] = cls[loc[take]]
        preds[i:i + len(xb)] = best_cls
    return preds


def run_holdout(Xtr, ytr, Xte, yte, seed, holdout_idx):
    import os
    TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    UNKNOWN = TASKS[holdout_idx]; KNOWN = [t for i, t in enumerate(TASKS) if i != holdout_idx]
    NPT = int(os.environ.get("NOWA_NPT", "4000")); NPT_N = 100
    _ep = int(os.environ.get("NOWA_EP", "3")); _rep = int(os.environ.get("NOWA_REP", "6"))
    rng = np.random.default_rng(seed)
    net = RegionSNN(Xtr.shape[1], 10, capacity=NPT_N * len(KNOWN), seed=seed,
                    lr=5e-3, w_in_gain=5.0, t_steps=20)
    gauss = {}
    for cls in KNOWN:
        idx = np.where(np.isin(ytr, list(cls)))[0]; idx = rng.permutation(idx)[:NPT]
        X, y = Xtr[idx], ytr[idx]
        r = net.grow_region(list(cls), k=NPT_N)
        net.train_region(r, X, y, epochs=_ep, batch=100, read_epochs=_rep)
        gauss[r] = fit_feature_gauss(net, net.regions[r], X, y)   # feature-Gauss (maha)
    known_cls = [c for t in KNOWN for c in t]
    kn = np.isin(yte, known_cls); un = np.isin(yte, list(UNKNOWN))
    Xk, yk = Xte[kn], yte[kn]
    out = {}
    # NOW-A router'ları
    for rt in ("input_ncm", "bneck_in", "hybrid"):
        acc = net.accuracy(Xk, yk, router=rt)
        fam_k = net.familiarity(Xte[kn], router=rt); fam_u = net.familiarity(Xte[un], router=rt)
        out[rt] = (acc, _auc(fam_k, fam_u), _fpr95(fam_k, fam_u))
    # OOD baseline'ları
    for m in ("msp", "energy", "maha"):
        acc = float(np.mean(ood_predict(net, gauss, Xk, m) == yk))
        fam_k = ood_familiarity(net, gauss, Xte[kn], m)
        fam_u = ood_familiarity(net, gauss, Xte[un], m)
        out[m] = (acc, _auc(fam_k, fam_u), _fpr95(fam_k, fam_u))
    return out


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    seeds = [seed] if len(sys.argv) > 1 else [0, 1, 2]
    from snn_scaled import load_mnist
    Xtr, ytr, Xte, yte = load_mnist()
    methods = ["input_ncm", "bneck_in", "hybrid", "msp", "energy", "maha"]
    t0 = time.time()
    print("=" * 74)
    print(f"GÖREV 2 · OOD BASELINE KIYASLARI — MNIST 5-holdout, seed={seeds}")
    print("=" * 74)
    agg = {m: {"acc": [], "auc": [], "fpr": []} for m in methods}
    for s in seeds:
        for ho in range(5):
            res = run_holdout(Xtr, ytr, Xte, yte, s, ho)
            for m in methods:
                agg[m]["acc"].append(res[m][0]); agg[m]["auc"].append(res[m][1])
                agg[m]["fpr"].append(res[m][2])
        print(f"  seed {s} bitti ({time.time()-t0:.0f}s)", flush=True)
    print(f"\n  {'yöntem':12s}{'KAPALI-acc':>12s}{'AÇIK-AUC':>10s}{'FPR@95TPR':>11s}  tür")
    for m in methods:
        tag = "NOW-A" if m in ("input_ncm", "bneck_in", "hybrid") else "OOD-baseline"
        print(f"  {m:12s}{np.mean(agg[m]['acc']):>12.3f}{np.mean(agg[m]['auc']):>10.3f}"
              f"{np.mean(agg[m]['fpr']):>11.3f}  {tag}")
    print(f"\n  süre: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
