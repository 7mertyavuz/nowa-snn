r"""
run_pc_e2.py — Görev X: predictive-coding (pc) router'ını GERÇEK yapısal veride ölç.

E2-SSM-c (11 Tem) pc'yi yalnız SENTETİK veride test etti (0.197 ≈ şans) ve teşhis "sentetik
girdi frame-başına stokastik → tahmin tanım gereği imkânsız" diyerek pc'yi GERÇEK DVS128'e
PARK ETTİ. Bu script o çekinceyi kapatır: pc + iki rafine (R1 spike-BCE, R2 öz-çıktı/çok-adım)
gerçek DVS128 (event) + SHD (konuşma) açık-küme protokolünde, baseline'larla (input_ncm, hybrid,
bneck_z, bneck_h) yan yana.

`pc` fikri (D1 kaçışı): bölge, gizli DURUMUNDAN ileri-tahmin ÜRETİR; durumu OKUMAK değil
ÜRETMEK → "SSM durumu her girdiyi korur, şaşırmaz" kök-nedeninden kaçış adayı. Varyantlar
region_ssm._PC_SPEC'te: pc (ham t+1 L2), pc_bce (R1 spike-BCE t+1), pc_state (R2 durum t+1),
pc_k (R2 K-adım ileri).

TEŞHİS: her varyant için bilinen-sınıf vs bilinmeyen-sınıf ORTALAMA ham tahmin-hatası
(z-norm'suz) ayrışıyor mu? (E2-SSM-c'nin 0.4237-vs-foreign kıyasının gerçek-veri karşılığı.)

Yerellik: tüm pc_W'ler YALNIZ bölgenin kendi verisinden lstsq → izolasyon korunur
(test_locality_certificate + test_grow_er_isolation yeşil kalır).

Çalıştır (GPU önerilir):
  $env:DVS_DIR="C:\dvsdata"; $env:NOWA_GPU="1"; python run_pc_e2.py dvs
  $env:NOWA_GPU="1"; python run_pc_e2.py shd          # SHD ../data/shd_*.h5 gerekir
  python run_pc_e2.py both                            # ikisi de
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from region_ssm import RegionSSM
from snn_gpu import _GPU

F = np.float32
BASE = ["input_ncm", "hybrid", "bneck_z", "bneck_h"]
PC = ["pc", "pc_bce", "pc_state", "pc_k"]
ROUTERS = BASE + PC
ACCEPT = 0.55           # kabul eşiği (altı = dürüst-negatif)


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


def _cert_ok(net, r, snap, post):
    frozen_ln = net.regions[r]["start"] > 0
    return all(np.array_equal(a["W_in"], b["W_in"]) and np.array_equal(a["rho"], b["rho"])
               and (not frozen_ln or (np.array_equal(a["ln_g"], b["ln_g"])
                                      and np.array_equal(a["ln_b"], b["ln_b"])))
               for a, b in zip(snap["blocks"], post["blocks"]))


def _run_arena(name, X, y, cls_per_task, cap_per_task, per_class, T, epochs,
               seeds, rng_split_frac=0.7, sel_dt=None):
    """Ortak açık-küme holdout sürücüsü (DVS/SHD aynı protokol). Router tablosu +
    pc ham-hata teşhisi döndürür."""
    nc = int(y.max() + 1); nin = X.shape[2]
    cls_list = sorted(set(int(v) for v in y))
    all_tasks = [tuple(cls_list[i:i + cls_per_task])
                 for i in range(0, len(cls_list), cls_per_task)]
    acc = {rt: [] for rt in ROUTERS}; auc = {rt: [] for rt in ROUTERS}
    fpr = {rt: [] for rt in ROUTERS}
    diag = {rt: {"known": [], "unknown": []} for rt in PC}   # ham-hata teşhisi
    cert = True
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx_by_c = {c: rng.permutation(np.where(y == c)[0])[:(per_class or 10 ** 9)]
                    for c in cls_list}

        def split(cls, frac=rng_split_frac):
            tr, te = [], []
            for c in cls:
                ci = idx_by_c[c]; k = int(len(ci) * frac)
                tr += list(ci[:k]); te += list(ci[k:])
            return np.array(tr), np.array(te)

        for ho in range(len(all_tasks)):
            UNKNOWN = all_tasks[ho]
            KNOWN = [t for i, t in enumerate(all_tasks) if i != ho]
            net = RegionSSM(nin, nc, capacity=cap_per_task * len(KNOWN) + 16,
                            seed=seed, n_blocks=2, t_steps=T, sel_dt=sel_dt)
            te_all = []
            for cls in KNOWN:
                tri, tei = split(list(cls)); te_all += list(tei)
                r = net.grow_region(list(cls), k=cap_per_task)
                snap = net.snapshot_regions_upto(r)
                net.train_region(r, X[tri], y[tri], epochs=epochs, batch=100, read_epochs=6)
                post = net.snapshot_regions_upto(r)
                cert = cert and _cert_ok(net, r, snap, post)
            _, un_te = split(list(UNKNOWN)); te_all = np.array(te_all)
            Xev = np.concatenate([X[te_all], X[un_te]])
            yev = np.concatenate([y[te_all], y[un_te]])
            known_cls = [c for t in KNOWN for c in t]
            kn = np.isin(yev, known_cls); un = np.isin(yev, list(UNKNOWN))
            for rt in ROUTERS:
                a = net.accuracy(Xev[kn], yev[kn], router=rt)
                fk = net.familiarity(Xev[kn], router=rt)
                fu = net.familiarity(Xev[un], router=rt)
                acc[rt].append(a); auc[rt].append(_auc(fk, fu)); fpr[rt].append(_fpr95(fk, fu))
            for rt in PC:
                ek = net.pc_raw_error(Xev[kn], router=rt)
                eu = net.pc_raw_error(Xev[un], router=rt)
                diag[rt]["known"].append(float(np.nanmean(ek)))
                diag[rt]["unknown"].append(float(np.nanmean(eu)))
            print(f"  [{name}] seed={seed} holdout {UNKNOWN}: " + " | ".join(
                f"{rt} auc={auc[rt][-1]:.3f}" for rt in PC), flush=True)
    res = {rt: (float(np.mean(acc[rt])), float(np.mean(auc[rt])), float(np.nanmean(fpr[rt])))
           for rt in ROUTERS}
    diag_avg = {rt: (float(np.mean(diag[rt]["known"])), float(np.mean(diag[rt]["unknown"])))
                for rt in PC}
    return res, diag_avg, cert


def _print_arena(name, res, diag, cert, elapsed):
    print(f"\n=== {name} — router tablosu (holdout ort.) ===")
    print(f"  {'router':12s}{'KAPALI-acc':>11s}{'AÇIK-AUC':>10s}{'FPR@95TPR':>11s}")
    for rt in ROUTERS:
        a, au, f = res[rt]
        tag = " *" if rt in PC else ""
        print(f"  {rt:12s}{a:>11.3f}{au:>10.3f}{f:>11.3f}{tag}")
    print(f"\n  TEŞHİS (ham z-norm'suz pc tahmin-hatası; pc çalışıyorsa known<unknown):")
    print(f"  {'varyant':12s}{'known-err':>11s}{'unknown-err':>13s}{'oran u/k':>10s}")
    for rt in PC:
        k, u = diag[rt]
        ratio = u / k if k > 1e-9 else float("nan")
        print(f"  {rt:12s}{k:>11.4f}{u:>13.4f}{ratio:>10.3f}")
    best_pc = max(PC, key=lambda rt: res[rt][1])
    best_auc = res[best_pc][1]
    inc = res["input_ncm"][1]; hyb = res.get("hybrid", (0, 0, 0))[1]
    bk, bu = diag[best_pc]
    sep = bu / bk if bk > 1e-9 else 1.0     # ham-hata ayrışması (mekanizma testi)
    # DÜRÜST karar: AUC eşiği TEK BAŞINA yeter değil. pc'nin GERÇEKTEN açması için (a) eşiği
    # geçmeli, (b) en iyi open baseline'ı (input_ncm/hybrid) geçmeli, (c) mekanizma teşhisi
    # anlamlı ayrışma göstermeli (unknown-err ≥ %10 daha yüksek). Aksi = gürültü/dürüst-negatif.
    opens = best_auc >= ACCEPT and best_auc > max(inc, hyb) and sep >= 1.10
    verdict = "AÇIYOR" if opens else "DÜRÜST-NEGATİF"
    print(f"\n  en-iyi pc = {best_pc} (AUC={best_auc:.3f}, ayrışma u/k={sep:.3f}) | "
          f"input_ncm={inc:.3f} hybrid={hyb:.3f} | eşik={ACCEPT} → {verdict}")
    print(f"  YERELLİK SERTİFİKASI: {'GEÇTİ ✓' if cert else 'KIRILDI ✗'} | süre {elapsed:.0f}s")
    return best_pc, best_auc, verdict


def run_dvs(seeds=(0, 1, 2), nb_steps=60, ds=4):
    from dvs_data import load_dvs
    print(f"[DVS128] yükleniyor (steps={nb_steps}, ds={ds})...", flush=True)
    Xtr, ytr, Xte, yte = load_dvs(nb_steps=nb_steps, ds=ds, limit=None)
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    print(f"  GERÇEK DVS: {len(X)} örnek, {len(set(y.tolist()))} sınıf, T={X.shape[1]}, "
          f"kanal={X.shape[2]}", flush=True)
    t0 = time.time()
    res, diag, cert = _run_arena("DVS", X, y, cls_per_task=2, cap_per_task=48,
                                 per_class=None, T=X.shape[1], epochs=3, seeds=seeds)
    return _print_arena("DVS128 (event)", res, diag, cert, time.time() - t0), res, diag


def run_shd(seeds=(0, 1), nb_steps=100):
    from shd_data import load_shd
    print(f"[SHD] yükleniyor (T={nb_steps}, 700 kanal)...", flush=True)
    Xtr, ytr, Xte, yte = load_shd(nb_steps=nb_steps)
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    print(f"  GERÇEK SHD: {len(X)} örnek, {len(set(y.tolist()))} sınıf, T={X.shape[1]}, "
          f"kanal={X.shape[2]}", flush=True)
    t0 = time.time()
    res, diag, cert = _run_arena("SHD", X, y, cls_per_task=4, cap_per_task=48,
                                 per_class=150, T=X.shape[1], epochs=3, seeds=seeds)
    return _print_arena("SHD (konuşma)", res, diag, cert, time.time() - t0), res, diag


def main():
    which = "both"
    for a in sys.argv[1:]:
        if a in ("dvs", "shd", "both"):
            which = a
    print("=" * 74)
    print(f"GÖREV X · pc GERÇEK YAPISAL VERİDE — RegionSSM (ssm2), "
          f"backend={'GPU' if _GPU else 'CPU'}")
    print("=" * 74)
    summary = []
    if which in ("dvs", "both"):
        (bp, ba, vd), _, _ = run_dvs()
        summary.append(("DVS128", bp, ba, vd))
    if which in ("shd", "both"):
        (bp, ba, vd), _, _ = run_shd()
        summary.append(("SHD", bp, ba, vd))
    print("\n" + "=" * 74)
    print("KARAR: predictive-coding gerçek yapısal veride açık-küme novelty'yi açıyor mu?")
    for arena, bp, ba, vd in summary:
        print(f"  {arena:8s}: en-iyi pc={bp} AUC={ba:.3f} → {vd}")
    print("=" * 74)


if __name__ == "__main__":
    main()
