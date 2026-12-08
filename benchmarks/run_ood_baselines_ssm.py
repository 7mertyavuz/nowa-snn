r"""
run_ood_baselines_ssm.py — H1c (geliştirme turu): standart açık-küme OOD baseline'ları
(MSP, energy-score) RegionSSM/gerçek DVS128+SHD üstünde, NOW-A router'larının (input_ncm,
hybrid, bneck_z, bneck_h, pc-ailesi) YANINDA.

Bağlam: `ood_baselines.py` (Görev 2) bu kıyası MNIST/RegionSNN (e-prop tabanı) üstünde
yaptı — standart yöntemler (MSP/energy/maha) NOW-A router'larını GEÇEMEDİ (en iyi standart
`energy` AUC=0.571 ≈ NOW-A'in "0.57 tavanı"; BENCHMARKS.md "Görev 2"). Bu script AYNI soruyu
gerçek-event (DVS128) + gerçek-konuşma (SHD) açık-kümesinde, RegionSSM (spiking-SSM tabanı)
üstünde sorar — `region_ssm.py`'ye eklenen "msp"/"energy" router'ları (Wo-logit softmax/
logsumexp, bölge-başı max) kullanır.

D1 kök-nedeni (iç-not belleği): SSM durumu OOD'yi de temiz kodluyor →
darboğaz dinamik-head değil GİRDİ-TEMSİLİ (G1). G1 şu an DÜRÜST NEGATİF (patch-embed
düzleştirmeyi geçmedi) → bu koşum RAW-flatten girdi üstünde çalışır; G1 pozitif bir temsil
üretirse aynı harness'ı o temsille (--embed patch|ovlp) yeniden koşturmak için --embed
bayrağı hazır bırakılmıştır (bugün için no-op: ham girdi).

Çalıştır (GPU önerilir):
  $env:DVS_DIR="C:\dvsdata"; $env:NOWA_GPU="1"; python run_ood_baselines_ssm.py dvs
  $env:NOWA_GPU="1"; python run_ood_baselines_ssm.py shd
  python run_ood_baselines_ssm.py both
"""
import os
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from region_ssm import RegionSSM
from snn_gpu import _GPU

F = np.float32
NOWA_ROUTERS = ["input_ncm", "hybrid", "bneck_z", "bneck_h", "pc", "pc_bce", "pc_state", "pc_k"]
STD = ["msp", "energy"]
ROUTERS = NOWA_ROUTERS + STD
CEILING = 0.57          # BENCHMARKS.md "Görev 2" (MNIST): en-iyi standart-OOD (energy) = 0.571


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


def _run_arena(name, X, y, cls_per_task, cap_per_task, per_class, T, epochs, seeds):
    """run_pc_e2.py::_run_arena ile aynı protokol (rotasyonlu holdout); router tablosuna
    msp/energy eklenmiş hali."""
    nc = int(y.max() + 1); nin = X.shape[2]
    cls_list = sorted(set(int(v) for v in y))
    all_tasks = [tuple(cls_list[i:i + cls_per_task])
                 for i in range(0, len(cls_list), cls_per_task)]
    acc = {rt: [] for rt in ROUTERS}; auc = {rt: [] for rt in ROUTERS}
    fpr = {rt: [] for rt in ROUTERS}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx_by_c = {c: rng.permutation(np.where(y == c)[0])[:(per_class or 10 ** 9)]
                    for c in cls_list}

        def split(cls, frac=0.7):
            tr, te = [], []
            for c in cls:
                ci = idx_by_c[c]; k = int(len(ci) * frac)
                tr += list(ci[:k]); te += list(ci[k:])
            return np.array(tr), np.array(te)

        for ho in range(len(all_tasks)):
            UNKNOWN = all_tasks[ho]
            KNOWN = [t for i, t in enumerate(all_tasks) if i != ho]
            net = RegionSSM(nin, nc, capacity=cap_per_task * len(KNOWN) + 16,
                            seed=seed, n_blocks=2, t_steps=T)
            te_all = []
            for cls in KNOWN:
                tri, tei = split(list(cls)); te_all += list(tei)
                r = net.grow_region(list(cls), k=cap_per_task)
                net.train_region(r, X[tri], y[tri], epochs=epochs, batch=100, read_epochs=6)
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
            print(f"  [{name}] seed={seed} holdout {UNKNOWN}: " + " | ".join(
                f"{rt} auc={auc[rt][-1]:.3f}" for rt in STD + ["hybrid"]), flush=True)
    return {rt: (float(np.mean(acc[rt])), float(np.mean(auc[rt])), float(np.nanmean(fpr[rt])))
            for rt in ROUTERS}


def _print_arena(name, res, elapsed):
    print(f"\n=== {name} — router tablosu (holdout ort.); MSP/energy = standart OOD-baseline * ===")
    print(f"  {'router':12s}{'KAPALI-acc':>11s}{'AÇIK-AUC':>10s}{'FPR@95TPR':>11s}")
    for rt in ROUTERS:
        a, au, f = res[rt]
        tag = "  *(standart)" if rt in STD else ""
        print(f"  {rt:12s}{a:>11.3f}{au:>10.3f}{f:>11.3f}{tag}")
    best_std = max(STD, key=lambda rt: res[rt][1])
    best_now_a = max(NOWA_ROUTERS, key=lambda rt: res[rt][1])
    std_auc, now_a_auc = res[best_std][1], res[best_now_a][1]
    broke_ceiling = std_auc > CEILING + 0.02
    verdict = ("standart-OOD TAVANI KIRDI" if broke_ceiling else
               f"standart-OOD hâlâ ≈tavan ({CEILING})")
    beats_now_a = std_auc > now_a_auc
    print(f"\n  en-iyi standart = {best_std} (AUC={std_auc:.3f}) vs en-iyi NOW-A = {best_now_a} "
          f"(AUC={now_a_auc:.3f}) → {'standart NOW-A-yi GEÇTİ' if beats_now_a else 'NOW-A standartı geçti'}")
    print(f"  MNIST-referans tavan (Görev 2, energy)={CEILING} → burada {verdict}")
    print(f"  süre {elapsed:.0f}s")
    return best_std, std_auc, best_now_a, now_a_auc, res


def run_dvs(seeds=(0, 1, 2), nb_steps=60, ds=4):
    from dvs_data import load_dvs
    print(f"[DVS128] yükleniyor (steps={nb_steps}, ds={ds})...", flush=True)
    Xtr, ytr, Xte, yte = load_dvs(nb_steps=nb_steps, ds=ds, limit=None)
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    t0 = time.time()
    res = _run_arena("DVS", X, y, cls_per_task=2, cap_per_task=48, per_class=None,
                     T=X.shape[1], epochs=3, seeds=seeds)
    return _print_arena("DVS128 (event)", res, time.time() - t0)


def run_shd(seeds=(0, 1), nb_steps=100):
    from shd_data import load_shd
    print(f"[SHD] yükleniyor (T={nb_steps}, 700 kanal)...", flush=True)
    Xtr, ytr, Xte, yte = load_shd(nb_steps=nb_steps)
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    t0 = time.time()
    res = _run_arena("SHD", X, y, cls_per_task=4, cap_per_task=48, per_class=150,
                     T=X.shape[1], epochs=3, seeds=seeds)
    return _print_arena("SHD (konuşma)", res, time.time() - t0)


def _plot(summary):
    """F2: figures/fig_h1c_ood_auc.png — arena-başı router AUC (NOW-A vs standart-OOD),
    MNIST-referans tavanı (Görev 2, energy=0.571) çizgisiyle."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figstyle; figstyle.apply_style()
    from figstyle import FIXED, MUTED, NOWA, WARN

    fig, axes = plt.subplots(1, len(summary), figsize=(6.2 * len(summary), 4.4), squeeze=False)
    for ax, (arena, _, _, _, _, res) in zip(axes[0], summary):
        names = ROUTERS
        vals = [res[rt][1] for rt in names]
        cols = [FIXED if rt in STD else NOWA for rt in names]
        ax.bar(range(len(names)), vals, color=cols)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.axhline(CEILING, ls="--", color=WARN, lw=1.2)
        ax.text(0, CEILING + 0.015, f"MNIST-tavan (Görev 2) = {CEILING}", fontsize=7.5, color=WARN)
        ax.axhline(0.5, ls=":", color=MUTED, lw=1)
        ax.set_ylim(0, 1.02); ax.set_ylabel("açık-küme AUC")
        ax.set_title(f"{arena} — NOW-A (mor) vs standart-OOD (gri)", fontsize=10)
    fig.suptitle("H1c: standart OOD (MSP/energy) vs NOW-A router'ları — gerçek DVS/SHD (RegionSSM)",
                fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(os.path.dirname(__file__), "..", "figures", "fig_h1c_ood_auc.png")
    fig.savefig(out, dpi=130)
    print(f"[figür] {os.path.normpath(out)}", flush=True)


def main():
    which = "both"
    for a in sys.argv[1:]:
        if a in ("dvs", "shd", "both"):
            which = a
    print("=" * 78)
    print(f"H1c · MSP/energy vs NOW-A router'ları — RegionSSM (ssm2), gerçek DVS/SHD, "
          f"backend={'GPU' if _GPU else 'CPU'}")
    print("=" * 78)
    summary = []
    if which in ("dvs", "both"):
        summary.append(("DVS128", *run_dvs()))
    if which in ("shd", "both"):
        summary.append(("SHD", *run_shd()))
    print("\n" + "=" * 78)
    print("KARAR: standart OOD (MSP/energy) gerçek DVS/SHD'de NOW-A router'larını geçiyor mu?")
    for arena, bs, sa, bx, xa, _ in summary:
        print(f"  {arena:8s}: en-iyi standart={bs} AUC={sa:.3f} | en-iyi NOW-A={bx} AUC={xa:.3f}")
    print("=" * 78)
    _plot(summary)


if __name__ == "__main__":
    main()
