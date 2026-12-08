"""
NOW-A — GERÇEK VERİ: 8x8 MNIST üzerinde Poisson-spike continual learning.

Laboratuvar sinyallerinden (XOR/Cue) gerçek dünyanın 'çamurlu' verisine geçiş.
Pikseller -> Poisson spike train (elektrik atımları) -> NOW-A.

Class-incremental senaryo (her görev kendi okuma-başı, task-IL):
  Görev A = {0,1} rakamları   -> ağ büyür, öğrenir
  Görev B = {2,3} rakamları   -> A dondurulur, B için YENİ nöron büyür
  Test: A test seti unutuldu mu?  B öğrenildi mi?

Kıyas: SABİT ağ (büyüyemez, A'yı unutur) vs GROW-PROTECT (nörogenez, A'yı korur).
Doğruluk AYRI TUTULAN test setinde ölçülür (ezber değil, genelleme).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # kok cekirdek modulleri

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from continual import ContinualNet
import sys

# cp1254 konsol guard'i (console UTF-8 guard). Turkce Windows
# konsolu -> ✓ Δ gibi karakterlerde UnicodeEncodeError. core.py'deki inline
# desenin aynisi; bu dosya benchmarks/ yolunda olmadigi icin import yerine inline.
for _stream in (sys.stdout, sys.stderr):
    _reconf = getattr(_stream, "reconfigure", None)
    if _reconf is not None:
        try:
            _reconf(encoding="utf-8")
        except Exception:
            pass



def poisson_encode(images, T, rate=0.6, seed=0):
    """images:(M,64) [0..1] -> spikes:(M,T,64) ~ Bernoulli(pixel*rate)."""
    rng = np.random.default_rng(seed)
    p = (images * rate)[:, None, :]                       # (M,1,64)
    return (rng.random((images.shape[0], T, images.shape[1])) < p).astype(np.float64)


def build_task(classes, T, seed_tr, seed_te):
    d = load_digits()
    X = d.images.reshape(-1, 64) / 16.0
    y = d.target
    mask = np.isin(y, classes)
    X, y = X[mask], y[mask]
    ymap = {c: i for i, c in enumerate(classes)}
    y = np.array([ymap[v] for v in y])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    # hız için eğitim setini ~140 örnekle sınırla
    if len(Xtr) > 140:
        idx = np.random.default_rng(0).choice(len(Xtr), 140, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    C = len(classes)
    def pack(Xs, ys, seed):
        sp = poisson_encode(Xs, T, seed=seed)
        tgt = np.zeros((len(ys), C)); tgt[np.arange(len(ys)), ys] = 1.0
        dm = np.zeros(T); dm[int(T*0.65):] = 1.0
        return (sp, tgt, dm)
    return pack(Xtr, ytr, seed_tr), pack(Xte, yte, seed_te), C


def train(net, task, head, epochs, n_frozen=0):
    for _ in range(epochs):
        net.run(task[0], task[1], task[2], head, learn=True, n_frozen=n_frozen)


def main():
    print("="*66); print("NOW-A — GERÇEK VERİ: MNIST (8x8) Poisson-spike continual learning"); print("="*66)
    T = 24
    A_tr, A_te, C = build_task([0, 1], T, seed_tr=1, seed_te=2)
    B_tr, B_te, _ = build_task([2, 3], T, seed_tr=3, seed_te=4)
    print(f"Görev A={{0,1}}, B={{2,3}} | {A_tr[0].shape[0]} eğitim örüntüsü, "
          f"T={T} adım Poisson spike, 64 giriş nöronu\n")

    EP = 70
    # --- SABİT ağ (H=40, büyüyemez) ---
    st = ContinualNet(64, C, capacity=20, n_tasks=2, seed=1); st.grow(20)
    train(st, A_tr, 0, EP)
    st_A0 = st.acc(A_te, 0)
    train(st, B_tr, 1, EP, n_frozen=0)
    st_A1, st_B = st.acc(A_te, 0), st.acc(B_te, 1)

    # --- GROW-PROTECT (A:20 nöron, dondur, B:+20 büyü) ---
    gp = ContinualNet(64, C, capacity=40, n_tasks=2, seed=1); gp.grow(20)
    train(gp, A_tr, 0, EP)
    gp_A0 = gp.acc(A_te, 0)
    nf = gp.n
    gp.grow(20, n_frozen=nf)
    train(gp, B_tr, 1, EP, n_frozen=nf)
    gp_A1, gp_B = gp.acc(A_te, 0), gp.acc(B_te, 1)

    print("Test seti doğrulukları (genelleme):")
    print(f"  SABİT ağ      : A önce={st_A0:.3f} -> A sonra={st_A1:.3f}  | B={st_B:.3f}  "
          f"(A unutma: {st_A0-st_A1:+.3f})")
    print(f"  GROW-PROTECT  : A önce={gp_A0:.3f} -> A sonra={gp_A1:.3f}  | B={gp_B:.3f}  "
          f"(A unutma: {gp_A0-gp_A1:+.3f})")

    print("\nDoğrulama:")
    ok1 = gp_A0 > 0.85 and gp_B > 0.85
    print(f"  [{'PASS' if ok1 else 'FAIL'}] NOW-A gerçek MNIST spike'larını öğrendi (A&B >0.85)")
    ok2 = (st_A0 - st_A1) > 0.15
    print(f"  [{'PASS' if ok2 else 'FAIL'}] SABİT ağ A'yı unuttu (düşüş >0.15)")
    ok3 = (gp_A0 - gp_A1) < 0.05
    print(f"  [{'PASS' if ok3 else 'FAIL'}] GROW-PROTECT A'yı korudu (düşüş <0.05)")
    assert ok1 and ok2 and ok3, "MNIST continual kapısı geçilemedi"

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import FIXED, MUTED, NOWA
        g = ["A={0,1}\n(B'den önce)", "A={0,1}\n(B'den sonra)", "B={2,3}"]
        sv = [st_A0, st_A1, st_B]; gv = [gp_A0, gp_A1, gp_B]
        x = np.arange(3); w = 0.38
        fig, ax = plt.subplots(figsize=(7.6, 4.3))
        ax.bar(x-w/2, sv, w, color=FIXED, label="SABİT ağ (H=20, büyüyemez)")
        ax.bar(x+w/2, gv, w, color=NOWA, label="GROW-PROTECT (nörogenez)")
        ax.axhline(0.5, ls="--", color=MUTED, label="şans (0.50)")
        ax.set_xticks(x); ax.set_xticklabels(g); ax.set_ylim(0, 1.08); ax.set_ylabel("test doğruluğu")
        ax.set_title("MNIST spike continual learning: nörogenez unutmayı önler")
        for i, v in enumerate(sv): ax.text(i-w/2, v+0.02, f"{v:.2f}", ha="center", fontsize=8)
        for i, v in enumerate(gv): ax.text(i+w/2, v+0.02, f"{v:.2f}", ha="center", fontsize=8)
        ax.legend(fontsize=8, loc="lower center"); plt.tight_layout(); plt.savefig("mnist_continual.png", dpi=110)
        print("\n  grafik kaydedildi: mnist_continual.png")
    except Exception as e:
        print(f"\n  (grafik atlandı: {e})")

    print("\n"+"="*66)
    print("GERÇEK VERİ KANITLANDI ✓ — NOW-A, MNIST spike'larında büyüyerek öğreniyor, unutmuyor")
    print("="*66)


if __name__ == "__main__":
    main()
