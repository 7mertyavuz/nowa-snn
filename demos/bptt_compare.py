"""
NOW-A — 1c: M1'i mühürle. BPTT taban çizgisi vs yerel e-prop (aynı görev/ağ).

BPTT (Backpropagation Through Time) = standart YZ yöntemi: hesap grafiğini zamanda
geriye açıp gradyanı tam hesaplar. Biyolojik/online DEĞİL (canlı-graf'ta imkansız),
ama e-prop'un performansını kıyaslamak için "altın standart" referanstır.

Burada ikisini AYNI cue-accumulation görevinde, AYNI LIF ağ boyutunda eğitip
"e-prop, BPTT'nin yüzde kaçını yakalıyor?" sorusunu sayısal kapatıyoruz.

BPTT surrogate-gradient adjoint denklemleri (LIF recurrent, numpy ile elle):
  λ_y_t = err_t·mask + κ·λ_y_{t+1}
  λ_z_t = W_outᵀλ_y_t + W_recᵀλ_v_{t+1} − thr·λ_v_{t+1}
  λ_v_t = ψ_t·λ_z_t + α·λ_v_{t+1}
  dW   += Σ_t λ_v_t ⊗ pre_t        dW_out += Σ_t λ_y_t ⊗ z_t
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # kok cekirdek modulleri


import numpy as np
from alif_eprop import ALIFEpropNet, make_batch, accuracy, relu
from eprop import Adam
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


TASK = dict(T=100, n_cues=5, cue_end=35, recall_start=82, n_grp=5)


class BPTTNet:
    """LIF recurrent + readout, tam BPTT (surrogate gradient) ile eğitilir."""

    def __init__(self, n_in, n_rec, n_out, tau_m=15.0, tau_out=20.0,
                 thr=0.6, gamma=0.3, lr=4e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.n_in, self.n_rec, self.n_out = n_in, n_rec, n_out
        self.alpha = np.exp(-1.0 / tau_m)
        self.kappa = np.exp(-1.0 / tau_out)
        self.thr, self.gamma = thr, gamma
        # init: e-prop ağıyla BİREBİR aynı (adil kıyas)
        W = np.empty((n_rec, n_in + n_rec))
        W[:, :n_in] = rng.normal(0, 1.0 / np.sqrt(n_in), (n_rec, n_in)) * 2.0
        W[:, n_in:] = rng.normal(0, 1.0 / np.sqrt(n_rec), (n_rec, n_rec)) * 0.25
        np.fill_diagonal(W[:, n_in:], 0.0)
        self.W = W
        self.W_out = rng.normal(0, 1.0 / np.sqrt(n_rec), (n_out, n_rec))
        self.optW = Adam(self.W.shape, lr)
        self.optO = Adam(self.W_out.shape, lr)

    def run(self, X, target, recall_mask, learn=True):
        B, T, _ = X.shape
        n, nin = self.n_rec, self.n_in
        a, k, thr, g = self.alpha, self.kappa, self.thr, self.gamma
        Wrec = self.W[:, nin:]

        v = np.zeros((B, n)); z = np.zeros((B, n)); y = np.zeros((B, self.n_out))
        Z = np.zeros((T, B, n)); PSI = np.zeros((T, B, n))
        PRE = np.zeros((T, B, nin + n)); Y = np.zeros((T, B, self.n_out))
        yacc = np.zeros((B, self.n_out)); ndec = 0; loss = 0.0; nsp = 0

        # --- ileri geçiş (state'leri sakla) ---
        for t in range(T):
            zprev = z
            pre = np.concatenate([X[:, t, :], zprev], axis=1)
            I = pre @ self.W.T
            v = a * v + I - zprev * thr
            z = (v > thr).astype(np.float64)
            nsp += z.sum()
            psi = (g / thr) * relu(1.0 - np.abs(v - thr) / thr)
            y = k * y + z @ self.W_out.T
            Z[t] = z; PSI[t] = psi; PRE[t] = pre; Y[t] = y
            m = recall_mask[t]
            if m:
                err = y - target
                loss += 0.5 * float(np.sum(err * err)); ndec += 1; yacc += y

        rate = nsp / (T * n * B)
        # --- geri yayılım (zamanda geriye) ---
        if learn:
            dW = np.zeros_like(self.W); dWo = np.zeros_like(self.W_out)
            lam_v_next = np.zeros((B, n)); lam_y_next = np.zeros((B, self.n_out))
            for t in range(T - 1, -1, -1):
                err = (Y[t] - target) * recall_mask[t]
                lam_y = err + k * lam_y_next
                dWo += np.einsum('bk,bj->kj', lam_y, Z[t])
                lam_z = lam_y @ self.W_out + lam_v_next @ Wrec - thr * lam_v_next
                lam_v = PSI[t] * lam_z + a * lam_v_next
                dW += np.einsum('bj,bi->ji', lam_v, PRE[t])
                lam_v_next, lam_y_next = lam_v, lam_y
            dW /= B; dWo /= B
            np.fill_diagonal(dW[:, nin:], 0.0)
            self.W = self.optW.step(self.W, dW)
            self.W_out = self.optO.step(self.W_out, dWo)

        return loss / max(ndec, 1), yacc / max(ndec, 1), rate


def train_compare(epochs=120, B=16, n_rec=40, seed=2):
    rng = np.random.default_rng(seed)
    ep_net = ALIFEpropNet(n_in=15, n_rec=n_rec, n_out=2, beta=0.0, lr=4e-3, seed=seed)  # LIF e-prop
    bp_net = BPTTNet(n_in=15, n_rec=n_rec, n_out=2, lr=4e-3, seed=seed)                 # LIF BPTT
    hist_e, hist_b = [], []
    for ep in range(epochs):
        X, target, mask = make_batch(B, rng=rng, **TASK)
        ep_net.run(X, target, mask, learn=True)
        bp_net.run(X, target, mask, learn=True)
        if ep % 20 == 0 or ep == epochs - 1:
            ae = accuracy(ep_net, rng, n=120, **TASK)
            ab = accuracy(bp_net, rng, n=120, **TASK)
            hist_e.append((ep, ae)); hist_b.append((ep, ab))
            print(f"  epoch {ep:>4}   e-prop={ae:.3f}   BPTT={ab:.3f}")
    return ep_net, bp_net, hist_e, hist_b


def main():
    print("=" * 64)
    print("NOW-A — 1c: M1 mührü. Yerel e-prop vs BPTT (aynı cue görevi)")
    print("=" * 64)
    print(f"Görev: {TASK['recall_start']-TASK['cue_end']} adımlık gecikme, şans=0.50\n")

    _, _, he, hb = train_compare()
    ae, ab = he[-1][1], hb[-1][1]
    ratio = ae / ab if ab > 0 else 0.0

    print("\n" + "-" * 64)
    print(f"SON DOĞRULUK -> e-prop: {ae:.3f}   |   BPTT: {ab:.3f}")
    print(f"e-prop, BPTT'nin %{ratio*100:.0f}'ini yakaladı (açık: {ab-ae:+.3f})")

    print("\nDoğrulama (M1 mührü):")
    ok1 = ae > 0.80 and ab > 0.80
    print(f"  [{'PASS' if ok1 else 'FAIL'}] Her iki yöntem de görevi öğrendi (>0.80)")
    ok2 = (ab - ae) < 0.12
    print(f"  [{'PASS' if ok2 else 'FAIL'}] e-prop, BPTT'ye yakın (açık <0.12) "
          f"=> yerel kural BPTT'siz rekabetçi")
    assert ok1 and ok2, "M1 mührü geçilemedi"

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import BASELINE, MUTED, NOWA
        he_a, hb_a = np.array(he), np.array(hb)
        plt.figure(figsize=(7.2, 4.2))
        plt.plot(he_a[:, 0], he_a[:, 1], "-o", color=NOWA,
                 label="yerel e-prop (BPTT yok, online)")
        plt.plot(hb_a[:, 0], hb_a[:, 1], "-s", color=BASELINE,
                 label="BPTT (altın standart, offline)")
        plt.axhline(0.5, ls="--", color=MUTED, label="şans (0.50)")
        plt.ylim(0.4, 1.02); plt.xlabel("epoch"); plt.ylabel("doğruluk")
        plt.title("M1 mührü: yerel e-prop, BPTT'ye rakip (gecikmeli görev)")
        plt.legend(fontsize=8); plt.tight_layout()
        plt.savefig("bptt_compare.png", dpi=110)
        print("\n  grafik kaydedildi: bptt_compare.png")
    except Exception as e:
        print(f"\n  (grafik atlandı: {e})")

    print("\n" + "=" * 64)
    print("M1 MÜHÜRLENDİ ✓ — yerel kural, BPTT'ye yakın; öğrenme cephesi kapandı")
    print("=" * 64)


if __name__ == "__main__":
    main()
