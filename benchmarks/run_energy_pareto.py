"""
run_energy_pareto.py — H1b (geliştirme turu): G2 enerji-seyreklik Pareto eğrisi.

`energy_ssm2.py`'nin TAM enerji dökümünü (blk0-SynOps + bloklar-arası + diagonal-state +
LayerNorm + head) `dvs_sparse_topk.py`'nin çıkarım-zamanı top-k seyrekleştirmesiyle
birleştirir: her seyreklik seviyesinde TOPLAM enerji/örnek (yalnız bloklar-arası terim
değil, `dvs_sparse_topk.py`'nin ölçtüğü gibi) vs test-doğruluğu — gerçek Pareto eğrisi.

`dvs_sparse_energy.py`'nin naif-LN-kaldırma ölü-yolunu (BENCHMARKS.md "Görev 3": enerji
4.7× düşer AMA doğruluk 0.667→0.091 şansa çöker) AYNI eksende referans-nokta olarak
yeniden koşturup işaretler — düşük enerjili ama Pareto-DIŞI (eğrinin altında/solunda
değil, doğruluk ekseninde çöküyor) olduğu görsel olarak açık olsun diye.

Çalıştır (GPU + DVS_DIR):
    DVS_DIR=C:\\dvsdata NOWA_GPU=1 python run_energy_pareto.py
"""
import os
import time

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import figstyle
from figstyle import NOWA, WARN
figstyle.apply_style()

from snn_gpu import backend_name
from dvs_sparse_topk import SpikingSSM2TopK, onehot, _inter_energy, N_CLASSES, NB
from energy_ssm2 import measure, energy_ssm2, fmt
from dvs_sparse_energy import train_eval as train_eval_noln, energy_breakdown as energy_breakdown_noln

FIG_OUT = os.path.join(os.path.dirname(__file__), "..", "figures", "fig_g2_energy_pareto.png")


def _total_energy(net, X, dm, kept_frac):
    """energy_ssm2 TAM dökümü + top-k'nın seyrekleştirdiği bloklar-arası terim (state/LN/
    head/blk0 aynı kalır — yalnız bloklar-arası YOĞUN MAC yerine top-k SynOps kullanılır)."""
    m = measure(net, X, dm)
    base = energy_ssm2(m)
    if kept_frac >= 1.0:
        return base["total"], base
    e_inter = _inter_energy(m["n"], m["T"], m["L"], kept_frac)
    total = base["in0"] + e_inter + base["state"] + base["ln"] + base["head"]
    out = dict(base); out["dense"] = e_inter; out["total"] = total
    return total, out


def main():
    ds = 4; W = 128 // ds; n_in = W * W * 2
    ep = int(os.environ.get("G2P_EP", "40"))
    cap = 512; lr = 1e-3
    print(f"run_energy_pareto (H1b) | backend={backend_name()} | ep={ep} cap={cap}", flush=True)
    cache = os.path.join(os.environ.get("TMP", "."), "_dvscache_ds4.npz")
    if os.path.exists(cache):
        d = np.load(cache); Xtr, ytr, Xte, yte = d["Xtr"], d["ytr"], d["Xte"], d["yte"]
        print(f"[cache] {cache}", flush=True)
    else:
        from dvs_data import load_dvs
        Xtr, ytr, Xte, yte = load_dvs(nb_steps=NB, ds=ds)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0

    # (1) top-k Pareto — LN KORUNUR, post-LN top-k seyrekleştirme (dvs_sparse_topk.py taban)
    net = SpikingSSM2TopK(n_in, N_CLASSES, capacity=cap, seed=0, lr=lr, w_in_gain=1.0,
                          thr=1.0, scan="parallel")
    net.grow(cap)
    rng = np.random.default_rng(0); t0 = time.time()
    for e in range(ep):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), 128):
            b = o[i:i + 128]
            net.run(Xtr[b], onehot(ytr[b], N_CLASSES), dm, learn=True)
    print(f"[topk] eğitim bitti ({time.time()-t0:.0f}s)", flush=True)

    pareto = []
    for k in [cap, 256, 128, 64, 32]:
        net.topk = 0 if k >= cap else k
        acc = net.acc(Xte, onehot(yte, N_CLASSES), dm)
        kept = getattr(net, "_last_kept", 1.0) if net.topk else 1.0
        total, _ = _total_energy(net, Xte[:200], dm, kept)
        pareto.append({"k": k, "kept": kept, "acc": acc, "total": total})
        print(f"  k={k:>4} kept={kept*100:4.0f}% acc={acc:.3f} TOPLAM={fmt(total)}", flush=True)

    # (2) naif LN-kaldırma referans-noktası (dvs_sparse_energy.py, Görev3 protokolü — yeniden koş)
    print("\n[naif LN-yok referans] yeniden eğitiliyor (Görev 3 protokolü)...", flush=True)
    net_noln, acc_noln, dm2 = train_eval_noln(Xtr, ytr, Xte, yte, n_in, cap=cap, epochs=ep,
                                              lr=lr, no_ln=True, seed=0)
    br_noln = energy_breakdown_noln(net_noln, Xtr[:200], dm2, no_ln=True)
    print(f"  LN-yok: acc={acc_noln:.3f} TOPLAM={fmt(br_noln['total'])}", flush=True)

    _plot(pareto, acc_noln, br_noln["total"])
    _print_table(pareto, acc_noln, br_noln["total"])


def _plot(pareto, acc_noln, e_noln):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xs = [p["total"] for p in pareto]; ys = [p["acc"] for p in pareto]
    ax.plot(xs, ys, "o-", color=NOWA, ms=8, zorder=4, label="top-k seyreklik (LN KORUNUR)")
    for p in pareto:
        ax.annotate(f"k={p['k']}\n({p['kept']*100:.0f}% kept)", (p["total"], p["acc"]),
                    textcoords="offset points", xytext=(8, -4), fontsize=7.5, color=NOWA)
    ax.scatter([e_noln], [acc_noln], marker="x", s=110, color=WARN, zorder=5,
               label="naif LN-kaldırma (DÜRÜST NEGATİF)")
    ax.annotate("LN-yok\n(şansa çöker)", (e_noln, acc_noln), textcoords="offset points",
                xytext=(8, 6), fontsize=8, color=WARN, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("çıkarım enerjisi / örnek (pJ, log)"); ax.set_ylabel("DVS128 test doğruluğu")
    ax.set_title("G2 enerji-doğruluk Pareto: top-k seyreklik (LN korunur) vs naif LN-kaldırma\n"
                 "(gerçek DVS128, aynı eğitilmiş model, çıkarımda süpürme)", fontsize=10)
    ax.legend(fontsize=8.5, loc="lower right", frameon=False)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(FIG_OUT, dpi=130)
    print(f"[figür] {os.path.normpath(FIG_OUT)}", flush=True)


def _print_table(pareto, acc_noln, e_noln):
    print("\n=== H1b SONUÇ TABLOSU (µJ/örnek) ===")
    print(f"{'config':<18}{'kept%':>7}{'test-acc':>10}{'toplam-enerji':>16}")
    for p in pareto:
        print(f"{'topk='+str(p['k']):<18}{p['kept']*100:>6.0f}%{p['acc']:>10.3f}"
              f"{p['total']/1e6:>13.2f} µJ")
    print(f"{'LN-yok (naif)':<18}{'~1%':>7}{acc_noln:>10.3f}{e_noln/1e6:>13.2f} µJ  "
          f"<- DÜRÜST NEGATİF (şansa çöker)")


if __name__ == "__main__":
    main()
