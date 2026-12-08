r"""
run_g3_hierpool.py — G3 açık-küme novelty'yi G1'in ÇÖZÜMÜYLE (havuzlama-hiyerarşisi,
`dvs_encode.py::HierPoolEmbed`) yeniden dener.

D1/G3'ün eski notu ("G3 = G1'e bağlıydı, premis düştü") artık G1 nihai POZİTİF olduğuna göre
(`g1_dvs_repr.md` NİHAİ ÇÖZÜM: ovlp-conv+norm+pool raw-flatten'ı SAĞLAM geçiyor) geçerliliğini
yitirdi — bu script o bağımlılığı gerçekten test eder.

Yöntem: `HierPoolEmbed` (k=4,s=2,norm=True → 2×2 max-pool) SABİT/EĞİTİLMEMİŞ ağırlıklarla
(rastgele init, hiç backprop yok) ham DVS tensörüne ÖN-İŞLEM olarak uygulanır — bölge-izole
eğitime front-end'in kendisini dahil etmek (region-boundary-aware front-end freeze) ayrı ve
büyük bir mühendislik işi olurdu; bu ilk test SADECE mimari yerellik-önceli'nin (öğrenilmeden)
open-set routing'e katkısını ölçer, sızıntı riski YOK (hiçbir sınıf-etiketi front-end'e
sızmıyor, salt rastgele-projeksiyon + havuzlama). RegionSSM'e mimari değişiklik GEREKMEZ —
dönüşüm, ham girdiyi region_ssm'e vermeden ÖNCE (n_in değişir, T sabit kalır) uygulanır.

Çalıştır (GPU + DVS_DIR):
    DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_g3_hierpool.py
"""
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from dvs_encode import HierPoolEmbed
from run_region_open import eval_open
from snn_gpu import to_np, _GPU

ROUTERS = ["input_ncm", "bneck_in", "hybrid", "bneck_z", "bneck_h"]


def _hier_transform(X, W=32, k=4, stride=2, d_embed=16, seed=0):
    """X (N,T,W*W*2) → (N,T,P2*P2*d) SABİT (eğitilmemiş) HierPoolEmbed projeksiyonu."""
    emb = HierPoolEmbed(W, k=k, stride=stride, d_embed=d_embed, seed=seed, relu=True)
    out = np.empty((len(X), X.shape[1], emb.n_out), dtype=np.float32)
    bs = 256
    for i in range(0, len(X), bs):
        feat = emb.forward(X[i:i + bs], cache=False)
        out[i:i + bs] = to_np(feat)
    return out, emb.n_out


def run_dvs_hierpool(seed, ds=4, nb_steps=60, routers=ROUTERS):
    """run_dvs'in AYNI protokolü (rotasyonlu holdout, RegionSSM E2) ama HierPoolEmbed-
    dönüştürülmüş girdiyle. run_region_open.run_dvs'i DOĞRUDAN çağırmak yerine (o ham
    veriyi kendi içinde yüklüyor) burada kendi kopyası — yalnız girdi ön-işlemi farklı."""
    from region_ssm import RegionSSM
    from dvs_data import load_dvs
    print(f"[DVS128] yükleniyor (steps={nb_steps}, ds={ds})...", flush=True)
    Xtr, ytr, Xte, yte = load_dvs(nb_steps=nb_steps, ds=ds, limit=None)
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    print(f"  GERÇEK DVS: {len(X)} örnek, ham kanal={X.shape[2]}", flush=True)
    W = 128 // ds
    Xh, n_in = _hier_transform(X, W=W, seed=seed)
    print(f"  HierPoolEmbed sonrası kanal={n_in} (ham {X.shape[2]}'den)", flush=True)
    nc = int(y.max() + 1); T = Xh.shape[1]
    cls_list = sorted(set(int(v) for v in y))
    all_tasks = [tuple(cls_list[i:i + 2]) for i in range(0, len(cls_list), 2)]
    rng = np.random.default_rng(seed)
    tr_idx = {c: rng.permutation(np.where(y == c)[0]) for c in cls_list}

    def split(cls, frac=0.7):
        tr, te = [], []
        for c in cls:
            idx = tr_idx[c]; k = int(len(idx) * frac)
            tr += list(idx[:k]); te += list(idx[k:])
        return np.array(tr), np.array(te)

    acc = {rt: [] for rt in routers}; auc = {rt: [] for rt in routers}
    fpr = {rt: [] for rt in routers}
    cert = True
    for ho in range(len(all_tasks)):
        UNKNOWN = all_tasks[ho]; KNOWN = [t for i, t in enumerate(all_tasks) if i != ho]
        net = RegionSSM(n_in, nc, capacity=48 * len(KNOWN) + 16, seed=seed, n_blocks=2, t_steps=T)
        te_all = []
        for cls in KNOWN:
            tri, tei = split(list(cls)); te_all += list(tei)
            r = net.grow_region(list(cls), k=48)
            snap = net.snapshot_regions_upto(r)
            net.train_region(r, Xh[tri], y[tri], epochs=3, batch=100, read_epochs=6)
            post = net.snapshot_regions_upto(r)
            frozen_ln = net.regions[r]["start"] > 0
            bok = all(np.array_equal(a["W_in"], b["W_in"]) and np.array_equal(a["rho"], b["rho"])
                      and (not frozen_ln or (np.array_equal(a["ln_g"], b["ln_g"])
                                             and np.array_equal(a["ln_b"], b["ln_b"])))
                      for a, b in zip(snap["blocks"], post["blocks"]))
            cert = cert and bok
        _, un_te = split(list(UNKNOWN)); te_all = np.array(te_all)
        Xev = np.concatenate([Xh[te_all], Xh[un_te]]); yev = np.concatenate([y[te_all], y[un_te]])
        known_cls = [c for t in KNOWN for c in t]
        res = eval_open(net, Xev, yev, known_cls, list(UNKNOWN), routers)
        for rt in routers:
            acc[rt].append(res[rt][0]); auc[rt].append(res[rt][1]); fpr[rt].append(res[rt][2])
        print(f"  holdout {UNKNOWN}: " + " | ".join(
            f"{rt} acc={res[rt][0]:.3f} auc={res[rt][1]:.3f}" for rt in routers), flush=True)
    res_avg = {rt: (float(np.mean(acc[rt])), float(np.mean(auc[rt])), float(np.mean(fpr[rt])))
               for rt in routers}
    return res_avg, cert


def main():
    print(f"[G3 HierPoolEmbed yeniden-deneme] backend={'GPU' if _GPU else 'CPU'}", flush=True)
    print("\n=== HierPoolEmbed (sabit/eğitilmemiş) ön-işlem ===", flush=True)
    t0 = time.time()
    res, cert = run_dvs_hierpool(seed=0)
    print(f"\n  {'router':12s}{'KAPALI-acc':>11s}{'AÇIK-AUC':>10s}{'FPR@95TPR':>11s}")
    for rt in ROUTERS:
        a, au, f = res[rt]
        print(f"  {rt:12s}{a:>11.3f}{au:>10.3f}{f:>11.3f}")
    print(f"  YERELLİK SERTİFİKASI: {'GEÇTİ ✓' if cert else 'KIRILDI ✗'} | süre {time.time()-t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
