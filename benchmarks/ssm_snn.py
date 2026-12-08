"""
ssm_snn — GÜÇLÜ öğrenici (Yol 2 tohumu): tam surrogate-gradient BPTT + öğrenilebilir
nöron-başı decay (diagonal SSM state). snn_gpu backend'i (CuPy GPU / NumPy fallback).

Gerekçe (docs/history/GELISTIRME_PLANI_v4.md): e-prop tabanı zor gerçek event veride zayıf (SHD 0.30,
DVS 0.53); kredi-ataması sınırı. Bu modül iki yükseltme yapar:
  1) TAM BPTT — zamansal gradyanı yaklaşık (e-prop) değil, tam adjoint ile hesaplar
     (bptt_compare.py'deki LIF adjoint denklemleri, xp/GPU'ya taşınmış).
  2) ÖĞRENİLEBİLİR decay α_i — her nöron kendi zaman sabitini öğrenir (SSM diagonal-A
     parametrizasyonu): a = sigmoid(ρ), ρ öğrenilir. Uzun event dizilerinde çok-zaman-
     ölçekli bellek → e-prop'un sabit-τ'suna göre daha zengin temsil (spiking-SSM köprüsü:
     zar dinamiği ≡ diagonal SSM recurrence + spike-reset).

ScaledSNNGPU ile AYNI arayüz (grow / run / features), yani train_*_gpu ve run_*_moat
scriptlerine drop-in: sadece sınıfı değiştir.

Adjoint (LIF recurrent, decay a nöron-başı):
  λ_y_t = err_t + κ·λ_y_{t+1}
  λ_z_t = W_outᵀλ_y_t + W_recᵀλ_v_{t+1} − thr·λ_v_{t+1}
  λ_v_t = ψ_t·λ_z_t + a·λ_v_{t+1}
  dW += Σ λ_v_t ⊗ pre_t;  dW_out += Σ λ_y_t ⊗ z_t;  da += Σ λ_v_t ⊙ v_{t-1}

Kullanım:
    NOWA_GPU=0 python ssm_snn.py           # numpy self-test (make_temporal, BPTT öğreniyor mu)
"""
import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_gpu import xp, F, to_np, relu   # aynı backend


def _sigmoid(x):
    return 1.0 / (1.0 + xp.exp(-x))


class SpikingSSM:
    """Recurrent LIF + linear head, TAM BPTT + öğrenilebilir nöron-başı decay."""

    def __init__(self, n_in, n_out, capacity, n_heads=1,
                 tau_m=20.0, tau_out=20.0, thr=0.6, gamma=0.3, lr=3e-3, seed=0,
                 w_in_gain=1.0, w_rec_gain=0.2):
        self.gin, self.grec = w_in_gain, w_rec_gain
        self.n_in, self.n_out, self.cap = n_in, n_out, capacity
        self.kappa = F(np.exp(-1 / tau_out))
        self.thr, self.gamma, self.lr = F(thr), F(gamma), lr
        self.clip = 1.0                                   # global-norm gradyan kırpma
        self.rng = np.random.default_rng(seed)
        self.rho0 = float(np.log(np.exp(1 / tau_m) - 1.0))   # softplus? no—use logit below
        # a = sigmoid(rho); rho0 öyle ki a≈exp(-1/tau_m)
        a0 = float(np.exp(-1 / tau_m))
        self.rho_init = float(np.log(a0 / (1 - a0)))
        npre = n_in + capacity
        self.W = xp.zeros((capacity, npre), dtype=F)
        self.rho = xp.full((capacity,), F(self.rho_init), dtype=F)   # öğrenilebilir decay
        self.heads = [xp.zeros((n_out, capacity), dtype=F) for _ in range(n_heads)]
        self.mW = xp.zeros_like(self.W); self.vW = xp.zeros_like(self.W)
        self.mR = xp.zeros_like(self.rho); self.vR = xp.zeros_like(self.rho)
        self.mH = [xp.zeros_like(h) for h in self.heads]
        self.vH = [xp.zeros_like(h) for h in self.heads]
        self.tW = 0; self.tR = 0; self.tH = [0] * n_heads
        self.n = 0

    def grow(self, k, n_frozen=0):
        for _ in range(k):
            if self.n >= self.cap:
                break
            idx = self.n; n_now = idx + 1
            s_in = self.gin / np.sqrt(self.n_in)
            s_rec = self.grec / np.sqrt(max(self.cap, 1))
            self.W[idx, :self.n_in] = xp.asarray(self.rng.normal(0, s_in, self.n_in), F)
            self.W[idx, self.n_in:self.n_in + n_now] = xp.asarray(
                self.rng.normal(0, s_rec, n_now), F)
            self.W[:n_now, self.n_in + idx] = xp.asarray(self.rng.normal(0, s_rec, n_now), F)
            if n_frozen > 0:
                self.W[:n_frozen, self.n_in + idx] = 0.0
            self.W[idx, self.n_in + idx] = 0.0
            for h in self.heads:
                h[:, idx] = 0.0
            self.n = n_now

    def _adam(self, w, g, m, v, t):
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        m[:] = b1 * m + (1 - b1) * g
        v[:] = b2 * v + (1 - b2) * (g * g)
        w -= F(self.lr) * (m / (1 - b1 ** t)) / (xp.sqrt(v / (1 - b2 ** t)) + e)

    def run(self, X, target, dec_mask, head_id=0, learn=True, n_frozen=0,
            head_only=False, loss="ce"):
        X = xp.asarray(X, dtype=F); target = xp.asarray(target, dtype=F)
        B, T, _ = X.shape
        n, nin = self.n, self.n_in
        k, thr, g = self.kappa, self.thr, self.gamma
        a = _sigmoid(self.rho[:n])                      # (n,) öğrenilebilir decay
        Wact = self.W[:n, :nin + n]
        Wrec = Wact[:, nin:]
        Wo = self.heads[head_id][:, :n]

        v = xp.zeros((B, n), F); z = xp.zeros((B, n), F); y = xp.zeros((B, self.n_out), F)
        yacc = xp.zeros((B, self.n_out), F)
        Z = xp.empty((T, B, n), F) if learn else None
        PSI = xp.empty((T, B, n), F) if learn else None
        PRE = xp.empty((T, B, nin + n), F) if learn else None
        VP = xp.empty((T, B, n), F) if learn else None

        for t in range(T):
            zprev = z
            pre = xp.concatenate([X[:, t, :], zprev], 1)
            vprev = v
            v = a * v + pre @ Wact.T - zprev * thr
            z = (v > thr).astype(F)
            y = k * y + z @ Wo.T
            if dec_mask[t]:
                yacc += y
            if learn:
                Z[t] = z; PRE[t] = pre; VP[t] = vprev
                PSI[t] = (g / thr) * relu(1 - xp.abs(v - thr) / thr)

        if learn:
            # CE: softmax over birikmiş logit'ler; err tüm karar adımlarına eşit dağılır
            p = xp.exp(yacc - yacc.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            err_read = (p - target)
            dW = xp.zeros((n, nin + n), F); dWo = xp.zeros((self.n_out, n), F)
            da = xp.zeros((n,), F)
            lam_v_next = xp.zeros((B, n), F); lam_y_next = xp.zeros((B, self.n_out), F)
            for t in range(T - 1, -1, -1):
                err = err_read * F(dec_mask[t])
                lam_y = err + k * lam_y_next
                dWo += lam_y.T @ Z[t]
                lam_z = lam_y @ Wo + lam_v_next @ Wrec - thr * lam_v_next
                lam_v = PSI[t] * lam_z + a * lam_v_next
                dW += lam_v.T @ PRE[t]
                da += (lam_v * VP[t]).sum(0)
                lam_v_next, lam_y_next = lam_v, lam_y
            dW /= F(B); dWo /= F(B); da /= F(B)
            if n_frozen > 0:
                dW[:n_frozen, :] = 0.0
                da[:n_frozen] = 0.0
            dW[xp.arange(n), nin + xp.arange(n)] = 0.0
            drho = da * a * (1 - a)                        # a=sigmoid(rho) → drho
            # GRADYAN KIRPMA (global-norm): uzun spiking dizide BPTT patlayan gradyanı
            # düzeltir — gözlenen instabilite (train sık sık şansa çöküyor) tam bu.
            gn = xp.sqrt((dW * dW).sum() + (dWo * dWo).sum() + (drho * drho).sum())
            if float(gn) > self.clip:
                s = F(self.clip) / (gn + F(1e-8))
                dW *= s; dWo *= s; drho *= s
            if not head_only:
                self.tW += 1
                self._adam(self.W[:n, :nin + n], dW, self.mW[:n, :nin + n],
                           self.vW[:n, :nin + n], self.tW)
                self.tR += 1
                self._adam(self.rho[:n], drho, self.mR[:n], self.vR[:n], self.tR)
            self.tH[head_id] += 1
            self._adam(self.heads[head_id][:, :n], dWo, self.mH[head_id][:, :n],
                       self.vH[head_id][:, :n], self.tH[head_id])

        pred = xp.argmax(yacc, 1); true = xp.argmax(target, 1)
        return float((pred == true).mean()), pred

    def features(self, X, dec_mask):
        X = xp.asarray(X, dtype=F)
        B, T, _ = X.shape
        n, nin = self.n, self.n_in
        k, thr = self.kappa, self.thr
        a = _sigmoid(self.rho[:n]); Wact = self.W[:n, :nin + n]
        v = xp.zeros((B, n), F); z = xp.zeros((B, n), F)
        zbo = xp.zeros((B, n), F); f = xp.zeros((B, n), F)
        for t in range(T):
            pre = xp.concatenate([X[:, t, :], z], 1)
            v = a * v + pre @ Wact.T - z * thr
            z = (v > thr).astype(F)
            zbo = k * zbo + z
            if dec_mask[t]:
                f += zbo
        return f

    def prune(self, dead_idx):
        if len(dead_idx) == 0:
            return
        d = xp.asarray(np.asarray(dead_idx, dtype=np.int64))
        self.W[d, :] = 0.0; self.W[:self.n, self.n_in + d] = 0.0
        for h in self.heads:
            h[:, d] = 0.0


def onehot(y, C):
    t = np.zeros((len(y), C), dtype=np.float32)
    t[np.arange(len(y)), y] = 1.0
    return t


if __name__ == "__main__":
    # self-test: make_temporal'da BPTT-SSM öğreniyor mu (e-prop orada 1.0 alıyordu)
    import time
    from temporal_task import make_temporal
    from snn_gpu import backend_name
    print(f"ssm_snn self-test | backend={backend_name()}")
    Xtr, ytr = make_temporal(n_classes=8, n_ch=100, T=50, per_class=200, seed=0)
    Xte, yte = make_temporal(n_classes=8, n_ch=100, T=50, per_class=50, seed=100)
    dm = np.zeros(50); dm[30:] = 1.0
    net = SpikingSSM(100, 8, capacity=200, seed=0, lr=3e-3, w_in_gain=2.0); net.grow(200)

    def acc(X, y, bs=400):
        h = 0
        for i in range(0, len(X), bs):
            a, _ = net.run(X[i:i + bs], onehot(y[i:i + bs], 8), dm, learn=False)
            h += a * len(X[i:i + bs])
        return h / len(X)

    t0 = time.time()
    for ep in range(8):
        o = np.random.default_rng(ep).permutation(len(Xtr))
        for i in range(0, len(o), 100):
            b = o[i:i + 100]
            net.run(Xtr[b], onehot(ytr[b], 8), dm, learn=True, loss="ce")
        if ep % 2 == 1:
            a_mean = float(to_np(_sigmoid(net.rho[:net.n])).mean())
            print(f"  ep{ep} test={acc(Xte,yte):.3f} öğrenilen_a_ort={a_mean:.3f} "
                  f"({time.time()-t0:.0f}s)")
    print(f"SON test={acc(Xte,yte):.3f} (e-prop bu görevde 1.0; BPTT-SSM ≥ bekleriz)")
