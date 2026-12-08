"""
NOW-A — Sürekli Öğrenme (Continual Learning) / Catastrophic Forgetting demosu.

Soru: Ağa A görevini öğretip sonra B görevini verince, A'yı unutur mu?

İki strateji kıyaslanır (task-incremental, her görevin kendi okuma-başı/head'i):
  • SABİT ağ      : büyüyemez. B'yi öğrenirken gizli katmanı ezer -> A UNUTULUR.
  • GROW-PROTECT  : A bitince A'nın devresini DONDURUR, B için YENİ nöron büyütür.
                   Yeni nöronlar eskiyi okuyabilir ama eskiler yeniden izole edilir
                   -> A korunur, B yeni kapasiteyle öğrenilir. (Nörogenezin asıl faydası.)

Beklenen: SABİT ağ A'yı unutur; GROW-PROTECT hem A'yı tutar hem B'yi öğrenir.
"""
import numpy as np
import sys

# Windows konsolu (cp1254/cp1252) ✓ ≥ ≤ → gibi karakterlerde UnicodeEncodeError
# verir; CI'da PYTHONIOENCODING=utf-8 var ama çıplak `python <dosya>.py` çöküyordu.
# core.py'deki guardın aynısı (kök modüller benchmarks/'a bağımlı olmasın diye inline).
for _stream in (sys.stdout, sys.stderr):
    _reconf = getattr(_stream, "reconfigure", None)
    if _reconf is not None:
        try:
            _reconf(encoding="utf-8")
        except Exception:
            pass



def relu(x): return np.maximum(x, 0.0)


class ContinualNet:
    def __init__(self, n_in, n_out, capacity, n_tasks,
                 tau_m=20.0, tau_out=20.0, thr=0.6, gamma=0.3, lr=5e-3, seed=0):
        self.n_in, self.n_out, self.cap = n_in, n_out, capacity
        self.alpha = np.exp(-1/tau_m); self.kappa = np.exp(-1/tau_out)
        self.thr, self.gamma, self.lr = thr, gamma, lr
        self.rng = np.random.default_rng(seed)
        npre = n_in + capacity
        self.W = np.zeros((capacity, npre))
        self.heads = [np.zeros((n_out, capacity)) for _ in range(n_tasks)]
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mH = [np.zeros_like(h) for h in self.heads]
        self.vH = [np.zeros_like(h) for h in self.heads]
        self.tW = 0; self.tH = [0]*n_tasks
        self.n = 0

    def grow(self, k, n_frozen=0):
        for _ in range(k):
            if self.n >= self.cap: break
            idx = self.n
            n_now = idx + 1
            self.W[idx, :self.n_in] = self.rng.normal(0, 1/np.sqrt(self.n_in), self.n_in)
            self.W[idx, self.n_in:self.n_in+n_now] = self.rng.normal(0, 0.2, n_now)
            # yeni nöron -> mevcut nöronlara giden sütun
            self.W[:n_now, self.n_in+idx] = self.rng.normal(0, 0.2, n_now)
            # İZOLASYON: dondurulmuş (eski) nöronlar yeni nörondan giriş ALMASIN
            if n_frozen > 0:
                self.W[:n_frozen, self.n_in+idx] = 0.0
            self.W[idx, self.n_in+idx] = 0.0
            # eski görev head'leri yeni nörondan etkilenmesin
            for h in self.heads:
                h[:, idx] = 0.0
            self.n = n_now

    def _adam(self, w, g, m, v, t):
        b1, b2, e = 0.9, 0.999, 1e-8
        m[:] = b1*m + (1-b1)*g; v[:] = b2*v + (1-b2)*(g*g)
        w -= self.lr * (m/(1-b1**t)) / (np.sqrt(v/(1-b2**t)) + e)

    def run(self, X, target, dec_mask, head_id, learn=True, n_frozen=0):
        B, T, _ = X.shape; n, nin = self.n, self.n_in
        a, k, thr, g = self.alpha, self.kappa, self.thr, self.gamma
        Wact = self.W[:n, :nin+n]; Wo = self.heads[head_id][:, :n]
        v = np.zeros((B, n)); z = np.zeros((B, n)); y = np.zeros((B, self.n_out))
        zbar = np.zeros((B, nin+n)); fe = np.zeros((B, n, nin+n)); zbo = np.zeros((B, n))
        dW = np.zeros((n, nin+n)); dWo = np.zeros((self.n_out, n))
        yacc = np.zeros((B, self.n_out)); nd = 0
        for t in range(T):
            pre = np.concatenate([X[:, t, :], z], axis=1)
            v = a*v + pre @ Wact.T - z*thr
            z = (v > thr).astype(np.float64)
            psi = (g/thr)*relu(1 - np.abs(v-thr)/thr)
            zbar = a*zbar + pre
            fe = k*fe + psi[:, :, None]*zbar[:, None, :]
            y = k*y + z @ Wo.T
            m = dec_mask[t]; err = (y-target)*m
            if m: nd += 1; yacc += y
            if learn:
                L = err @ Wo
                dW += np.einsum('bj,bji->ji', L, fe)
                zbo = k*zbo + z
                dWo += np.einsum('bk,bj->kj', err, zbo)
        if learn:
            dW /= B; dWo /= B
            if n_frozen > 0: dW[:n_frozen, :] = 0.0       # eski devreyi DONDUR
            for i in range(n): dW[i, nin+i] = 0.0
            self.tW += 1
            self._adam(self.W[:n, :nin+n], dW, self.mW[:n, :nin+n], self.vW[:n, :nin+n], self.tW)
            self.tH[head_id] += 1
            self._adam(self.heads[head_id][:, :n], dWo,
                       self.mH[head_id][:, :n], self.vH[head_id][:, :n], self.tH[head_id])
        pred = np.argmax(yacc, axis=1); true = np.argmax(target, axis=1)
        return float(np.mean(pred == true))

    def acc(self, task, head_id):
        return self.run(task[0], task[1], task[2], head_id, learn=False)


def make_task(M, C, n_in, T, seed):
    rng = np.random.default_rng(seed)
    pat = (rng.random((M, n_in)) < 0.4).astype(np.float64)
    lab = rng.integers(0, C, M)
    X = np.zeros((M, T, n_in))
    for t in range(22): X[:, t, :] = pat
    tgt = np.zeros((M, C)); tgt[np.arange(M), lab] = 1.0
    dm = np.zeros(T); dm[30:] = 1.0
    return X, tgt, dm


def train(net, task, head_id, epochs, n_frozen=0):
    for _ in range(epochs):
        net.run(task[0], task[1], task[2], head_id, learn=True, n_frozen=n_frozen)


def main():
    print("="*64); print("NOW-A — Sürekli Öğrenme: A öğren -> B öğren, A'yı unutur mu?"); print("="*64)
    n_in, C, T = 24, 3, 40
    A = make_task(28, C, n_in, T, seed=10)
    Bt = make_task(28, C, n_in, T, seed=20)
    print(f"Görev A ve B: {A[0].shape[0]} örüntü -> {C} sınıf (şans={1/C:.2f})\n")

    # --- SABİT ağ: büyüyemez (H=32), A sonra B; B sırasında gizli katman plastik ---
    st = ContinualNet(n_in, C, capacity=32, n_tasks=2, seed=1); st.grow(32)
    train(st, A, 0, 300)
    st_A_before = st.acc(A, 0)
    train(st, Bt, 1, 300, n_frozen=0)          # gizli plastik -> A ezilir
    st_A_after, st_B = st.acc(A, 0), st.acc(Bt, 1)

    # --- GROW-PROTECT: A için 16 nöron, dondur, B için +16 büyüt ---
    gp = ContinualNet(n_in, C, capacity=32, n_tasks=2, seed=1); gp.grow(16)
    train(gp, A, 0, 300)
    gp_A_before = gp.acc(A, 0)
    n_frozen = gp.n                              # A'nın devresini dondur
    gp.grow(16, n_frozen=n_frozen)               # B için yeni kapasite
    train(gp, Bt, 1, 300, n_frozen=n_frozen)     # sadece yeni nöronlar + head B
    gp_A_after, gp_B = gp.acc(A, 0), gp.acc(Bt, 1)

    print("SABİT ağ (büyüyemez):")
    print(f"  A (B'den önce)={st_A_before:.3f} -> A (B'den sonra)={st_A_after:.3f}   B={st_B:.3f}")
    print(f"  A'da düşüş (unutma): {st_A_before-st_A_after:+.3f}")
    print("\nGROW-PROTECT (dondur + nörogenez):")
    print(f"  A (B'den önce)={gp_A_before:.3f} -> A (B'den sonra)={gp_A_after:.3f}   B={gp_B:.3f}")
    print(f"  A'da düşüş (unutma): {gp_A_before-gp_A_after:+.3f}")

    print("\nDoğrulama:")
    ok1 = (st_A_before - st_A_after) > 0.20
    print(f"  [{'PASS' if ok1 else 'FAIL'}] SABİT ağ A'yı UNUTTU (düşüş >0.20)")
    ok2 = (gp_A_before - gp_A_after) < 0.05
    print(f"  [{'PASS' if ok2 else 'FAIL'}] GROW-PROTECT A'yı KORUDU (düşüş <0.05)")
    ok3 = gp_B > 0.70 and st_B > 0.70
    print(f"  [{'PASS' if ok3 else 'FAIL'}] Her iki ağ da B'yi öğrendi (>0.70)")
    assert ok1 and ok2 and ok3, "Continual learning kapısı geçilemedi"

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import FIXED, MUTED, NOWA
        groups = ["A\n(B'den önce)", "A\n(B'den sonra)", "B"]
        st_v = [st_A_before, st_A_after, st_B]
        gp_v = [gp_A_before, gp_A_after, gp_B]
        x = np.arange(3); w = 0.38
        fig, ax = plt.subplots(figsize=(7.4, 4.3))
        ax.bar(x-w/2, st_v, w, color=FIXED, label="SABİT ağ (büyüyemez)")
        ax.bar(x+w/2, gp_v, w, color=NOWA, label="GROW-PROTECT (dondur+nörogenez)")
        ax.axhline(1/C, ls="--", color=MUTED, label=f"şans ({1/C:.2f})")
        ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(0, 1.05)
        ax.set_ylabel("doğruluk"); ax.set_title("Sürekli öğrenme: nörogenez catastrophic forgetting'i önler")
        for i, val in enumerate(st_v): ax.text(i-w/2, val+0.02, f"{val:.2f}", ha="center", fontsize=8)
        for i, val in enumerate(gp_v): ax.text(i+w/2, val+0.02, f"{val:.2f}", ha="center", fontsize=8)
        ax.legend(fontsize=8); plt.tight_layout(); plt.savefig("continual.png", dpi=110)
        print("\n  grafik kaydedildi: continual.png")
    except Exception as e:
        print(f"\n  (grafik atlandı: {e})")

    print("\n"+"="*64)
    print("SÜREKLİ ÖĞRENME KANITLANDI ✓ — nörogenez = unutmaya karşı kapasite")
    print("="*64)


if __name__ == "__main__":
    main()
