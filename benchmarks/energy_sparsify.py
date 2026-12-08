"""
energy_sparsify.py — Track E-1: inter-blok LayerNorm yoğunlaşmasını kır (enerji-doğruluk Pareto).

energy_ssm2.py'nin teşhisi: ssm2 SynOps'unun ASIL maliyeti bloklar-arası projeksiyondur —
LayerNorm önceki bloğun SEYREK spike'ını YOĞUN gerçek-değere çevirir → q=u@Win yoğun matmul
(e_dense = (L-1)·n·n·T·E_MAC). Bu script post-LN u'ya top-k gate (spiking_ssm2.topk_inter)
uygular: her (t,b) için |u|'nun yalnız en büyük frac'ını tut → projeksiyon seyrek kalır.

Ölçüm: gerçek SHD'de bir ssm2 eğit, sonra topk_inter'i süpür (post-hoc, çıkarım-anı gate) →
her seyreklik için (doğruluk, bloklar-arası SynOps, enerji-tasarrufu) = enerji-doğruluk Pareto.
Post-hoc bir ALT-sınırdır (eğitim gate'i görmedi); STE ile eğitim-anı gate daha iyi olabilir
(gelecek iş). Naif LN-kaldırma referansı: doğruluğu ŞANSA çökertiyordu (BENCHMARKS G2) — top-k
onun kademeli/ayarlanabilir alternatifi.

Çalıştır (GPU önerilir):
    python energy_sparsify.py                # cap=256, 25 ep eğit + süpür
    ES_SMOKE=1 python energy_sparsify.py     # hızlı smoke
    python energy_sparsify.py 256 30         # <cap> <epoch>
"""
import os
import sys
import time

import _console_utf8  # noqa: F401
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from spiking_ssm2 import SpikingSSM2  # noqa: E402
from shd_data import load_shd  # noqa: E402

SMOKE = os.environ.get("ES_SMOKE", "0") == "1"
DATASET = os.environ.get("ES_DATASET", "shd").lower()   # shd | dvs
DVS_DS = int(os.environ.get("ES_DVS_DS", "8"))
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else (64 if SMOKE else 256)
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else (3 if SMOKE else 25)
NB = 100
N_CLASSES = 20   # main()'de dataset'e göre güncellenir
E_AC, E_MAC = 0.9, 4.6   # pJ (45nm ref; energy_ssm2 ile aynı)


def load_data(limit):
    """SHD ya da DVS → (Xtr,ytr,Xte,yte, n_in, n_classes, gain, lr)."""
    if DATASET == "dvs":
        from dvs_data import load_dvs
        Xtr, ytr, Xte, yte = load_dvs(nb_steps=NB, ds=DVS_DS, limit=limit)
        return Xtr, ytr, Xte, yte, Xtr.shape[2], 11, 1.0, 1e-3   # DVS: gain=1, lr=1e-3 (5e-3 ıraksar)
    Xtr, ytr, Xte, yte = load_shd(nb_steps=NB, limit=limit)
    return Xtr, ytr, Xte, yte, 700, 20, 3.0, 5e-3


def onehot(y, C):
    o = np.zeros((len(y), C), dtype=np.float32); o[np.arange(len(y)), y] = 1.0
    return o


def augment(xb, rng):
    """hafif zamansal jitter (train_shd_gpu ile aynı ruh)."""
    if rng.random() < 0.5:
        sh = int(rng.integers(-3, 4))
        xb = np.roll(xb, sh, axis=1)
    return xb


def evaluate(net, dm, X, y, bs=256):
    hits = 0
    for i in range(0, len(X), bs):
        a, _ = net.run(X[i:i + bs], onehot(y[i:i + bs], N_CLASSES), dm, learn=False)
        hits += a * len(X[i:i + bs])
    return hits / len(X)


def measure_density(net, dm, X, frac, bs=256):
    """topk_inter=frac ile bloklar-arası ORTALAMA yoğunluğu ölç (gerçek veride)."""
    net.topk_inter = frac
    ds = []
    for i in range(0, len(X), bs):
        net._forward(X[i:i + bs], dm)
        d = getattr(net, "_last_inter_density", 1.0)
        ds.append(d)
    net.topk_inter = None
    return float(np.mean(ds))


def main():
    global N_CLASSES
    limit = 400 if SMOKE else None
    Xtr, ytr, Xte, yte, n_in, N_CLASSES, gain, lr = load_data(limit)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    print(f"energy_sparsify | data={DATASET.upper()} n_in={n_in} n_cls={N_CLASSES} cap={CAP} "
          f"L=2 ep={EPOCHS} gain={gain} lr={lr} | train={len(Xtr)} test={len(Xte)}", flush=True)

    net = SpikingSSM2(n_in, N_CLASSES, capacity=CAP, seed=0, lr=lr, w_in_gain=gain)
    net.grow(CAP)
    arng = np.random.default_rng(123)
    t0 = time.time()
    for e in range(EPOCHS):
        o = np.random.default_rng(e).permutation(len(Xtr))
        for i in range(0, len(o), 256):
            b = o[i:i + 256]
            net.run(augment(Xtr[b], arng), onehot(ytr[b], N_CLASSES), dm, learn=True, loss="ce")
        if e % 4 == 3 or e == EPOCHS - 1:
            print(f"  ep{e+1:2d} test={evaluate(net, dm, Xte, yte):.3f} ({time.time()-t0:.0f}s)",
                  flush=True)

    base_acc = evaluate(net, dm, Xte, yte)
    print(f"\nTEMİZ (gate yok) test = {base_acc:.4f}\n" + "=" * 74, flush=True)

    # enerji modeli: bloklar-arası projeksiyon MAC'i yoğunlukla ölçekleniyor.
    # e_dense(frac) = (L-1)·(n·density·frac_giren)·n·T ... pratikte density≈frac → lineer.
    L, n, T = net.L, net.n, NB
    dense_macs_full = (L - 1) * n * n * T                       # frac=1.0 yoğun
    e_dense_full = dense_macs_full * E_MAC
    fracs = [1.0, 0.5, 0.25, 0.125, 0.0625] if not SMOKE else [1.0, 0.25]

    rows = []
    print("SEYREKLİK SÜPÜRMESİ (post-hoc inter-blok top-k):")
    for frac in fracs:
        if frac >= 1.0:
            net.topk_inter = None
            acc = base_acc; dens = 1.0
        else:
            dens = measure_density(net, dm, Xte[:400], frac)
            net.topk_inter = frac
            acc = evaluate(net, dm, Xte, yte)
            net.topk_inter = None
        e_dense = e_dense_full * dens                            # yoğunluk ile ölçekli
        save = 100 * (1 - e_dense / e_dense_full)
        rows.append((frac, dens, acc, e_dense, save))
        print(f"  frac={frac:.4f} yoğunluk={dens:.3f} acc={acc:.4f} "
              f"({100*acc/base_acc:.0f}% temiz)  inter-blok enerji −%{save:.0f}")

    # Pareto figürü
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    fr = [r[0] for r in rows]; ac = [r[2] for r in rows]; sv = [r[4] for r in rows]
    ax[0].plot([1 - r[1] for r in rows], ac, "o-", lw=2)
    ax[0].axhline(base_acc, ls="--", c="gray", alpha=0.6, label=f"temiz {base_acc:.3f}")
    ax[0].set_xlabel("inter-blok seyreklik (1−yoğunluk)"); ax[0].set_ylabel("SHD test doğruluğu")
    ax[0].set_title("enerji-doğruluk Pareto"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[1].plot(sv, ac, "s-", lw=2, c="tab:green")
    ax[1].axhline(base_acc, ls="--", c="gray", alpha=0.6)
    ax[1].set_xlabel("inter-blok enerji tasarrufu (%)"); ax[1].set_ylabel("SHD test doğruluğu")
    ax[1].set_title("tasarruf vs doğruluk"); ax[1].grid(alpha=0.3)
    fig.suptitle(f"Track E-1 — inter-blok top-k seyrekleştirme (ssm2 SHD, cap={CAP})")
    fig.tight_layout()
    _sfx = "" if DATASET == "shd" else f"_{DATASET}"
    out = os.path.join(os.path.dirname(__file__), "..", "figures", f"fig_energy_sparsify{_sfx}.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")

    # ---- STE eğitim-anı gate: gate'i BAŞTAN açık eğit (post-hoc'un aksine ağ,
    # bilgiyi az kanala TOPLAMAYI öğrenir). Gradyan maskeli u üzerinden akar (STE).
    ste_frac = float(os.environ.get("ES_TRAIN_GATE", "0.25")) if not SMOKE else 0.0
    if ste_frac:
        print("\n" + "=" * 74)
        print(f"STE EĞİTİM-ANI GATE (frac={ste_frac}, gate baştan açık):")
        net2 = SpikingSSM2(net.n_in, N_CLASSES, capacity=CAP, seed=0, lr=net.lr, w_in_gain=net.gin)
        net2.grow(CAP)
        net2.topk_inter = ste_frac              # eğitim boyunca gate açık
        arng2 = np.random.default_rng(123)
        for e in range(EPOCHS):
            o = np.random.default_rng(e).permutation(len(Xtr))
            for i in range(0, len(o), 256):
                b = o[i:i + 256]
                net2.run(augment(Xtr[b], arng2), onehot(ytr[b], N_CLASSES), dm,
                         learn=True, loss="ce")
        ste_acc = evaluate(net2, dm, Xte, yte)
        ph = [r for r in rows if abs(r[0] - ste_frac) < 1e-6]
        ph_acc = ph[0][2] if ph else float("nan")
        print(f"  frac={ste_frac}: STE-eğitim acc={ste_acc:.4f} (temizin %{100*ste_acc/base_acc:.0f}'i) "
              f"vs post-hoc {ph_acc:.4f} → Δ={ste_acc-ph_acc:+.4f}")
        save_ste = 100 * (1 - ste_frac)
        if ste_acc >= 0.95 * base_acc:
            print(f"  → STE %95+ doğruluğu KORUDU, inter-blok enerji −%{save_ste:.0f}: "
                  f"eğitim-uyumlu seyrekleştirme ÇALIŞIYOR.")
        else:
            print(f"  → STE post-hoc'u {'geçti' if ste_acc>ph_acc else 'geçemedi'} ama %95 eşiğinin "
                  f"altında ({100*ste_acc/base_acc:.0f}%): kısmi kazanç, tam çözüm gelecek iş.")

    # en iyi "ucuz" nokta: doğruluğu ≥%95 koruyan en yüksek tasarruf
    ok = [r for r in rows if r[2] >= 0.95 * base_acc and r[0] < 1.0]
    print("\n" + "=" * 74)
    if ok:
        b = max(ok, key=lambda r: r[4])
        print(f"POST-HOC TATLI NOKTA: frac={b[0]:.3f} → doğruluğun %{100*b[2]/base_acc:.0f}'i "
              f"korunur, inter-blok enerji −%{b[4]:.0f}.")
    else:
        print("Post-hoc top-k %95 doğruluğu KORUMADI (bilgi kanallara dağınık) → "
              "eğitim-anı gate (STE) gerekli. Yukarıdaki STE koşumu bunu test eder.")
    print(f"figür: {os.path.normpath(out)}")
    print("=" * 74)


if __name__ == "__main__":
    main()
