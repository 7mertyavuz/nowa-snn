"""
run_region_open.py — bneck_in (girdi-uzayı darboğaz-novelty) vs input_ncm karşılaştırması:
KAPALI-küme routing (class-IL acc) + AÇIK-küme novelty (AUC).

Motivasyon (E2-SSM-b/c): SSM-dinamiğine dayalı routing tüketildi (hepsi şans). Çalışan yol
girdi-dağılımı routing'i. bneck_in, input_ncm'in ad-hoc sınıf-ortalamasını PRENSİPLİ bir
denetimsiz yoğunluk/novelty modeliyle (PCA alt-uzay artığı) değiştirir. İki iddia sınanır:
  (A) KAPALI-küme: bneck_in routing'i input_ncm'e EŞİT mi? (task-inference kaybı yok)
  (B) AÇIK-küme: bneck_in, hiç görülmemiş sınıfları "novel" olarak input_ncm'den DAHA İYİ
      ayırıyor mu? (yoğunluk-modelinin asıl kazancı — açık-dünya İHA senaryosu)

Bilinen görevler eğitilir; SON görev (sınıflar) HELD-OUT bilinmeyen olarak tutulur.
Familiarite = tüm bölgeler üstünde global max skor. AUC = bilinen-test familiaritesi
> bilinmeyen-test familiaritesi ayrımı (0.5=şans, 1.0=kusursuz).

Çalıştır:
  python run_region_open.py smoke   # sentetik (veri/GPU yok)
  python run_region_open.py         # gerçek MNIST (RegionSNN e-prop tabanı)
  NOWA_GPU=1 python run_region_open.py dvs   # DVS128 (RegionSSM ssm2 tabanı, GPU)
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

F = np.float32


def _auc(pos, neg):
    """ROC-AUC (rank yöntemi): pos skorları neg'den yüksekse → 1.0. pos=bilinen familiarite."""
    pos = np.asarray(pos, dtype=np.float64); neg = np.asarray(neg, dtype=np.float64)
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    # bağları ortala
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts); starts = csum - counts
    avg = (starts + csum + 1) / 2.0
    ranks = avg[inv]
    n_pos = len(pos)
    rsum = ranks[:n_pos].sum()
    return float((rsum - n_pos * (n_pos + 1) / 2.0) / (n_pos * len(neg)))


def _fpr_at_tpr(pos, neg, tpr=0.95):
    """FPR@95TPR — DEPLOYABLE reddetme metriği (İHA açık-dünya çıktısı): bilinen (pos)
    familiaritesinin %tpr'ini KABUL eden eşikte, kaç bilinmeyen (neg) yanlışlıkla kabul
    edilir. Eşik yalnız bilinen-dağılımdan kurulur (deploy'da unknown görülmez). 0=kusursuz
    reddetme, 1=tümü sızar; şans ≈ 1-tpr (0.05)."""
    pos = np.asarray(pos, dtype=np.float64); neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    tau = np.quantile(pos, 1.0 - tpr)          # bilinenlerin %tpr'i bu eşiğin ÜSTÜNDE (kabul)
    return float(np.mean(neg >= tau))          # eşiği geçen bilinmeyen oranı = FPR


def task_data(X, y, classes, n, rng):
    idx = np.where(np.isin(y, classes))[0]
    idx = rng.permutation(idx)[:n]
    return X[idx], y[idx]


def eval_open(net, Xte, yte, known_cls, unknown_cls, routers):
    """Her router için (kapalı-küme acc [yalnız bilinen], açık-küme AUC, FPR@95TPR) döndür."""
    kn = np.isin(yte, known_cls); un = np.isin(yte, unknown_cls)
    Xk, yk = Xte[kn], yte[kn]
    out = {}
    for rt in routers:
        acc = net.accuracy(Xk, yk, router=rt)                 # kapalı-küme (bilinen)
        fam_k = net.familiarity(Xte[kn], router=rt)
        fam_u = net.familiarity(Xte[un], router=rt)
        auc = _auc(fam_k, fam_u)                               # bilinen>bilinmeyen
        fpr = _fpr_at_tpr(fam_k, fam_u)                        # deployable reddetme (düşük=iyi)
        out[rt] = (acc, auc, fpr)
    return out


def run_mnist(smoke, seed, holdout_idx=4,
              routers=("input_ncm", "bneck_in", "hybrid", "hybrid_max", "hybrid_wauc", "hybrid_alpha", "hybrid_adaptive", "bneck_full"),
              d_bneck=8):
    from region_snn import RegionSNN
    RegionSNN.D_BNECK = d_bneck
    TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    UNKNOWN = TASKS[holdout_idx]            # bu çift hiç görülmez → açık-küme
    KNOWN = [t for i, t in enumerate(TASKS) if i != holdout_idx]
    NPT, EP, NPT_N = 4000, 3, 100
    if smoke:
        from run_region_il import _synth
        Xtr, ytr, Xte, yte = _synth(seed)
    else:
        from snn_scaled import load_mnist
        Xtr, ytr, Xte, yte = load_mnist()
    rng = np.random.default_rng(seed)
    net = RegionSNN(Xtr.shape[1], 10, capacity=NPT_N * len(KNOWN),
                    seed=seed, lr=5e-3, w_in_gain=5.0, t_steps=20)
    cert = True
    for ti, cls in enumerate(KNOWN):
        X, y = task_data(Xtr, ytr, list(cls), NPT, rng)
        r = net.grow_region(list(cls), k=NPT_N)
        snap = net.snapshot_regions_upto(r)
        net.train_region(r, X, y, epochs=EP, batch=100, read_epochs=6)
        post = net.snapshot_regions_upto(r)
        hid = np.array_equal(snap["hidden"], post["hidden"])
        rd = all(np.array_equal(a, b) for a, b in zip(snap["readouts"], post["readouts"]))
        cert = cert and hid and rd
        print(f"  görev {ti} {cls}: bölge={net.regions[r]['size']}n | sertifika[gizli={hid} oku={rd}]")
    known_cls = [c for t in KNOWN for c in t]
    res = eval_open(net, Xte, yte, known_cls, list(UNKNOWN), list(routers))
    return res, cert, list(UNKNOWN)


def run_dvs(seed, rotate=True, nb_steps=60, ds=4, routers=None, net_cls=None):
    """net_cls: RegionSSM'e taşınacak alternatif SpikingSSM2 alt-sınıfı (ör.
    region_ssm_sliceln.SpikingSSM2RegionLN — H1b devam'ın dilim-LN düzeltmesi). None →
    RegionSSM varsayılanı (global-LN, geriye-uyum korunur)."""
    from region_ssm import RegionSSM
    from dvs_data import load_dvs, make_synthetic_dvs, events_to_tensor
    print(f"[DVS128] yükleniyor (steps={nb_steps}, ds={ds}; yoksa sentetik-DVS)...")
    try:
        Xtr, ytr, Xte, yte = load_dvs(nb_steps=nb_steps, ds=ds, limit=None)
        # açık-küme protokolü tüm örnekleri havuzlar → rotasyonlu holdout kendi böler
        X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
        print(f"  GERÇEK DVS: {len(X)} örnek, {len(set(y.tolist()))} sınıf, "
              f"T={X.shape[1]}, kanal={X.shape[2]}")
    except Exception as e:
        print(f"  gerçek DVS yok ({e}); sentetik-DVS'e düşülüyor (SAHTE ~1.0 sayılar)")
        ev, y = make_synthetic_dvs(n_per_class=60, ds=ds)
        X = np.stack([events_to_tensor(e, nb_steps, ds) for e in ev]).astype(np.float32)
    nc = int(y.max() + 1); T, nin = X.shape[1], X.shape[2]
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
    # 4.1 + 3.5 + 3.2 + pc-ailesi (Görev X: predictive-coding gerçek yapısal veride)
    ROUTERS = list(routers) if routers is not None else \
        ["input_ncm", "bneck_in", "hybrid", "hybrid_adaptive", "bneck_z", "bneck_h",
         "pc", "pc_bce", "pc_state", "pc_k"]
    holdouts = list(range(len(all_tasks))) if rotate else [len(all_tasks) - 1]
    acc = {rt: [] for rt in ROUTERS}; auc = {rt: [] for rt in ROUTERS}
    fpr = {rt: [] for rt in ROUTERS}
    cert = True
    for ho in holdouts:
        UNKNOWN = all_tasks[ho]; KNOWN = [t for i, t in enumerate(all_tasks) if i != ho]
        net = RegionSSM(nin, nc, capacity=48 * len(KNOWN) + 16, seed=seed, n_blocks=2, t_steps=T,
                        net_cls=net_cls)
        te_all = []
        for cls in KNOWN:
            tri, tei = split(list(cls)); te_all += list(tei)
            r = net.grow_region(list(cls), k=48)
            snap = net.snapshot_regions_upto(r)
            net.train_region(r, X[tri], y[tri], epochs=3, batch=100, read_epochs=6)
            post = net.snapshot_regions_upto(r)
            # LN PAYLAŞIMLI + yalnız start>0'da donuk (freeze_ln): bölge-0'da LN meşru
            # kurulur (korunacak eski bölge yok) → ln eşitliği YALNIZ start>0'da istenir.
            # W_in/rho ise her bölgede [:start] dilimiyle bit-aynı olmalı (izolasyon çekirdeği).
            frozen_ln = net.regions[r]["start"] > 0
            bok = all(np.array_equal(a["W_in"], b["W_in"]) and np.array_equal(a["rho"], b["rho"])
                      and (not frozen_ln or (np.array_equal(a["ln_g"], b["ln_g"])
                                             and np.array_equal(a["ln_b"], b["ln_b"])))
                      for a, b in zip(snap["blocks"], post["blocks"]))
            cert = cert and bok
        _, un_te = split(list(UNKNOWN)); te_all = np.array(te_all)
        Xte = np.concatenate([X[te_all], X[un_te]]); yte = np.concatenate([y[te_all], y[un_te]])
        known_cls = [c for t in KNOWN for c in t]
        res = eval_open(net, Xte, yte, known_cls, list(UNKNOWN), ROUTERS)
        for rt in ROUTERS:
            acc[rt].append(res[rt][0]); auc[rt].append(res[rt][1]); fpr[rt].append(res[rt][2])
        print(f"  holdout {UNKNOWN}: " + " | ".join(
            f"{rt} acc={res[rt][0]:.3f} auc={res[rt][1]:.3f} fpr95={res[rt][2]:.3f}"
            for rt in ROUTERS), flush=True)
    res_avg = {rt: (float(np.mean(acc[rt])), float(np.mean(auc[rt])), float(np.mean(fpr[rt])))
               for rt in ROUTERS}
    return res_avg, cert, f"{len(holdouts)}-holdout ort."


def _parse_kv(args, key, default):
    for a in args:
        if a.startswith(f"--{key}="):
            v = a.split("=", 1)[1]
            return type(default)(v) if default is not None else float(v)
    return default


def main():
    smoke = "smoke" in sys.argv; dvs = "dvs" in sys.argv
    seed = next((int(a) for a in sys.argv[1:] if a.isdigit()), 0)
    nb_steps = _parse_kv(sys.argv, "steps", 60)
    ds = _parse_kv(sys.argv, "ds", 4)
    d_bneck = _parse_kv(sys.argv, "dbneck", 16)
    alpha = _parse_kv(sys.argv, "alpha", None)
    if d_bneck != 16:
        from region_ssm import RegionSSM
        RegionSSM.D_BNECK = d_bneck
        from region_snn import RegionSNN
        RegionSNN.D_BNECK = d_bneck
    if alpha is not None:
        from region_ssm import RegionSSM
        RegionSSM.ALPHA = alpha
        from region_snn import RegionSNN
        RegionSNN.ALPHA = alpha
    net_cls = None
    if "sliceln" in sys.argv:                 # H1b devam: dilim-LN opt-in (varsayılan global-LN)
        from region_ssm_sliceln import SpikingSSM2RegionLN
        net_cls = SpikingSSM2RegionLN
    t0 = time.time()
    if dvs:
        print("[DVS128] bneck_in vs input_ncm vs hybrid vs bneck_z — RegionSSM (ssm2)"
              + (" [dilim-LN]" if net_cls else ""))
        res, cert, unknown = run_dvs(seed, nb_steps=nb_steps, ds=ds, net_cls=net_cls)
    else:
        tag = "SMOKE (sentetik)" if smoke else "MNIST (gerçek)"
        print(f"[{tag}] bneck_in vs input_ncm — RegionSNN (e-prop)")
        # M6: tek holdout kiraz-toplamadır (E2-SSM-e dersi) → smoke dışı ROTASYON (5 çift ort.)
        holdouts = [4] if smoke else [0, 1, 2, 3, 4]
        accum = {}; cert = True
        for ho in holdouts:
            r, c, _ = run_mnist(smoke, seed, holdout_idx=ho)
            cert = cert and c
            for rt, tup in r.items():
                accum.setdefault(rt, []).append(tup)
        res = {rt: tuple(float(np.mean([v[i] for v in vs])) for i in range(3))
               for rt, vs in accum.items()}
        unknown = f"{len(holdouts)}-holdout ort."

    print(f"\n  Bilinmeyen (held-out) sınıflar: {unknown}")
    print(f"  {'router':12s} {'KAPALI-acc':>11s} {'AÇIK-AUC':>10s} {'FPR@95TPR':>10s}")
    for rt, (acc, auc, fpr) in res.items():
        print(f"  {rt:12s} {acc:>11.3f} {auc:>10.3f} {fpr:>10.3f}")
    print(f"  YERELLİK SERTİFİKASI: {'GEÇTİ ✓' if cert else 'KIRILDI ✗'}")
    print(f"  süre: {time.time()-t0:.1f}s")
    if smoke:
        assert cert, "smoke: sertifika kırıldı"


if __name__ == "__main__":
    main()
