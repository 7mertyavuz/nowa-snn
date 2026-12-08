"""
spiking_ssm — Yol 2 / M1: hakiki spiking-SSM katmanı (ssm_core üstüne spike + reset).

Tasarım (docs/history/YOL2_SPIKING_SSM_TASARIM.md 3-4): recurrence DİAGONAL ve LİNEER kalır (ssm_core),
spike bir ÇIKTI-nonlineritesidir. Seçenek A (SpikingSSMs çizgisi, 4.2): "soft/reset-yok" —
membrane sürekli akar, spike sadece OKUMA (s_t = spike(h_t)). Böylece:
  • recurrence tam lineer → asosiyatif tarama (O(log T)) + KESİN, KARARLI zamansal gradyan
  • tek nonlineerlik noktasal surrogate ψ_t = spike'(h_t); zamana yayılmaz → naif-BPTT'nin
    patlayan gradyanı YOK.

NOW-A entegrasyonu: SSM kanalı ≡ "nöron". ScaledSNNGPU ile AYNI arayüz
(grow / run / features / prune / acc) → train_*_gpu ve run_*_moat scriptlerine drop-in.
  grow(k)      : k yeni kanal (λ/ρ + W_in sütunu + W_out satırı), çok-zaman-ölçekli init
  prune(idx)   : apoptoz — kanalın W_in sütunu, W_out satırı, ρ etkisi sıfır
  n_frozen     : ilk n_frozen kanalın W_in/ρ gradyanı 0 (görev izolasyonu; head serbest)

Forward (aktif n kanal):
    x_t = W_in^T u_t                                  (B,n)   girdi projeksiyonu
    h_t = a ⊙ h_{t-1} + x_t   (asosiyatif tarama)     (T,B,n) lineer state
    s_t = 1[h_t > thr]  (surrogate: ψ = (γ/thr)·relu(1−|h−thr|/thr))
    S   = Σ_{t∈karar} s_t                             (B,n)   karar-penceresi spike toplamı
    logits = S · W_out + b                            (B,n_out)  CE

Backward (kesin lineer adjoint + noktasal surrogate):
    dS = dlogits · W_out^T ;  dh_local_t = dS · ψ_t · 1[t∈karar]
    g_t = dh_local_t + a · g_{t+1}
    dW_in += Σ_t u_t g_t^T ;  dρ_c += (Σ_t g_{t,c} h_{t-1,c})·(a ln a)
"""
import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_gpu import xp, _GPU, F
from ssm_core import _scan_parallel, _scan_sequential, onehot


def relu(x):
    return xp.maximum(x, F(0.0))


class SpikingSSM:
    """Diagonal lineer SSM + spike readout. ScaledSNNGPU drop-in arayüzü."""

    def __init__(self, n_in, n_out, capacity, n_heads=1,
                 thr=1.0, gamma=0.3, lr=3e-3, seed=0,
                 a_min=0.5, a_max=0.999, w_in_gain=1.0, scan="parallel"):
        self.n_in, self.n_out, self.cap = n_in, n_out, capacity
        self.thr, self.gamma, self.lr = F(thr), F(gamma), lr
        self.gin = w_in_gain
        self.a_min, self.a_max = a_min, a_max
        self.scan = scan
        self.rng = np.random.default_rng(seed)
        # pre-allocate (kapasite), aktif kanal sayısı self.n
        self.rho = xp.zeros((capacity,), dtype=F)
        self.W_in = xp.zeros((n_in, capacity), dtype=F)
        self.heads = [xp.zeros((n_out, capacity), dtype=F) for _ in range(n_heads)]
        self.b_out = [xp.zeros((n_out,), dtype=F) for _ in range(n_heads)]
        self.n = 0
        # Adam moment'leri
        self.mW = xp.zeros_like(self.W_in); self.vW = xp.zeros_like(self.W_in)
        self.mR = xp.zeros_like(self.rho); self.vR = xp.zeros_like(self.rho)
        self.mH = [xp.zeros_like(h) for h in self.heads]
        self.vH = [xp.zeros_like(h) for h in self.heads]
        self.mB = [xp.zeros_like(b) for b in self.b_out]
        self.vB = [xp.zeros_like(b) for b in self.b_out]
        self.tW = 0; self.tR = 0; self.tH = [0] * n_heads

    # ---- yapısal ----
    def grow(self, k, n_frozen=0):
        """k yeni SSM kanalı: çok-zaman-ölçekli ρ init + W_in sütunu (W_out sıfır)."""
        for _ in range(k):
            if self.n >= self.cap:
                break
            idx = self.n
            a0 = float(np.exp(self.rng.uniform(np.log(self.a_min), np.log(self.a_max))))
            self.rho[idx] = F(np.log(-np.log(a0)))          # ρ = log(-ln a)
            s_in = self.gin / np.sqrt(self.n_in)
            self.W_in[:, idx] = xp.asarray(self.rng.normal(0, s_in, self.n_in), F)
            for h in self.heads:
                h[:, idx] = 0.0
            self.n = idx + 1

    def prune(self, dead_idx):
        """Apoptoz: kanalı sustur (W_in sütunu + W_out satırı + ρ etkisi kaldır)."""
        if len(dead_idx) == 0:
            return
        d = xp.asarray(np.asarray(dead_idx, dtype=np.int64))
        self.W_in[:, d] = 0.0
        self.rho[d] = F(np.log(-np.log(self.a_min)))   # kısa ufuk, etkisiz
        for h in self.heads:
            h[:, d] = 0.0

    def _a(self):
        return xp.exp(-xp.exp(self.rho[:self.n]))       # (n,)

    # ---- forward çekirdeği ----
    def _forward(self, X, dec_mask):
        X = xp.asarray(X, dtype=F)
        B, T, _ = X.shape
        n = self.n
        a = self._a()
        Win = self.W_in[:, :n]
        x = xp.einsum("bti,in->tbn", X, Win)            # (T,B,n)
        h = _scan_parallel(a, x) if self.scan == "parallel" else _scan_sequential(a, x)
        s = (h > self.thr).astype(F)                    # spike (T,B,n)
        dm = xp.asarray(np.asarray(dec_mask, np.float32))
        S = xp.einsum("tbn,t->bn", s, dm)               # karar-penceresi spike toplamı
        return X, a, x, h, s, S, dm

    def run(self, X, target, dec_mask, head_id=0, learn=True, n_frozen=0,
            head_only=False, loss="ce"):
        """ScaledSNNGPU.run ile uyumlu. target: one-hot (B,n_out). (acc, pred) döner."""
        Xx, a, x, h, s, S, dm = self._forward(X, dec_mask)
        B, T, _ = Xx.shape
        n = self.n
        Wo = self.heads[head_id][:, :n]
        logits = S @ Wo.T + self.b_out[head_id]
        target = xp.asarray(target, dtype=F)
        z = logits - logits.max(1, keepdims=True)
        p = xp.exp(z); p /= p.sum(1, keepdims=True)
        pred = xp.argmax(logits, 1)
        true = xp.argmax(target, 1)
        acc = float((pred == true).mean())
        if not learn:
            return acc, pred
        dlog = (p - target) / B                          # (B,n_out)
        dWo = dlog.T @ S                                 # (n_out,n)
        db = dlog.sum(0)
        # head Adam
        self.tH[head_id] += 1
        self._adam(self.heads[head_id][:, :n], dWo, self.mH[head_id][:, :n],
                   self.vH[head_id][:, :n], self.tH[head_id])
        self._adam(self.b_out[head_id], db, self.mB[head_id], self.vB[head_id],
                   self.tH[head_id])
        if head_only:
            return acc, pred
        # gövde: surrogate + kesin lineer adjoint
        dS = dlog @ Wo                                   # (B,n)
        psi = (self.gamma / self.thr) * relu(1 - xp.abs(h - self.thr) / self.thr)  # (T,B,n)
        dW_in = xp.zeros((self.n_in, n), dtype=F)
        drho_acc = xp.zeros((n,), dtype=F)
        g = xp.zeros((B, n), dtype=F)
        for t in range(T - 1, -1, -1):
            dh_local = dS * psi[t] * dm[t]               # spike sadece karar penceresinde okunur
            g = dh_local + a * g
            dW_in += Xx[:, t, :].T @ g
            h_prev = h[t - 1] if t > 0 else xp.zeros((B, n), dtype=F)
            drho_acc += (g * h_prev).sum(0)
        drho = drho_acc * (a * xp.log(a))
        if n_frozen > 0:
            dW_in[:, :n_frozen] = 0.0
            drho[:n_frozen] = 0.0
        self.tW += 1
        self._adam(self.W_in[:, :n], dW_in, self.mW[:, :n], self.vW[:, :n], self.tW)
        self.tR += 1
        self._adam(self.rho[:n], drho, self.mR[:n], self.vR[:n], self.tR)
        return acc, pred

    def _adam(self, w, grad, m, v, t):
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        m[:] = b1 * m + (1 - b1) * grad
        v[:] = b2 * v + (1 - b2) * (grad * grad)
        w -= F(self.lr) * (m / (1 - b1 ** t)) / (xp.sqrt(v / (1 - b2 ** t)) + e)

    # ---- apoptoz için öznitelik (karar-penceresi spike aktivitesi) ----
    def features(self, X, dec_mask):
        _, _, _, _, _, S, _ = self._forward(X, dec_mask)
        return S                                         # (B,n) — ScaledSNNGPU.features ile aynı rol

    def acc(self, X, target, dec_mask, head_id=0, batch=500):
        hits, tot = 0, 0
        for i in range(0, len(X), batch):
            a, _ = self.run(X[i:i + batch], target[i:i + batch], dec_mask,
                            head_id, learn=False)
            hits += a * len(X[i:i + batch]); tot += len(X[i:i + batch])
        return hits / tot

    def spike_rate(self, X, dec_mask):
        """Sağlık metriği: karar penceresinde nöron-adım başına ort. spike (0=ölü,1=doygun)."""
        _, _, _, _, s, _, dm = self._forward(X, dec_mask)
        ndec = float(dm.sum())
        return float((s * dm[:, None, None]).sum() / (len(X) * self.n * ndec + 1e-9))


# --------- M1 self-test: make_temporal + spike-oranı + surrogate grad kontrolü ---------
if __name__ == "__main__":
    import sys, time
    print(f"backend={('cupy(GPU)' if _GPU else 'numpy(CPU)')}", flush=True)
    rng = np.random.default_rng(0)

    # surrogate dahil sonlu-fark grad kontrolü (W_in)
    net = SpikingSSM(n_in=6, n_out=3, capacity=8, thr=0.5, seed=1, scan="sequential",
                     w_in_gain=2.0)
    net.grow(8)
    net.heads[0][:] = xp.asarray(rng.standard_normal((3, 8)).astype(np.float32) * 0.3)
    Xg = (rng.random((10, 12, 6)) < 0.3).astype(np.float32)
    yg = rng.integers(0, 3, 10)
    dm = np.zeros(12, np.float32); dm[7:] = 1.0
    Yg = xp.asarray(onehot(yg, 3))

    def loss_of():
        _, _, _, _, _, S, _ = net._forward(Xg, dm)
        logits = S @ net.heads[0][:, :net.n].T + net.b_out[0]
        z = logits - logits.max(1, keepdims=True); p = xp.exp(z); p /= p.sum(1, keepdims=True)
        return float((-xp.log(p + 1e-9) * Yg).sum(1).mean())

    # analitik dW_in (Adam bypass)
    Xx, a, x, h, s, S, dmx = net._forward(Xg, dm)
    logits = S @ net.heads[0][:, :net.n].T + net.b_out[0]
    z = logits - logits.max(1, keepdims=True); p = xp.exp(z); p /= p.sum(1, keepdims=True)
    dlog = (p - Yg) / len(Xg); dS = dlog @ net.heads[0][:, :net.n]
    psi = (net.gamma / net.thr) * relu(1 - xp.abs(h - net.thr) / net.thr)
    dW_in_an = xp.zeros((6, net.n), F); g = xp.zeros((len(Xg), net.n), F)
    for t in range(11, -1, -1):
        g = dS * psi[t] * dmx[t] + a * g
        dW_in_an += Xx[:, t, :].T @ g
    eps = 1e-2; fd = []
    for (i, j) in [(0, 0), (3, 4), (5, 7)]:
        old = float(net.W_in[i, j])
        net.W_in[i, j] = old + eps; lp = loss_of()
        net.W_in[i, j] = old - eps; lm = loss_of()
        net.W_in[i, j] = old
        fd.append(((lp - lm) / (2 * eps), float(dW_in_an[i, j])))
    print("[grad] (sonlu-fark≈0, surrogate):", [f"({u:.4f},{w:.4f})" for u, w in fd], flush=True)
    print("[grad] NOT: sert eşik gradyanı a.e.=0 → sonlu-fark ~0; surrogate KASITLI düzgün "
          "yaklaşım. Gerçek doğrulama = yakınsama (make_temporal→1.0). Lineer-çekirdek "
          "gradyanı ssm_core'da sonlu-farkla zaten OK.", flush=True)

    # make_temporal
    from temporal_task import make_temporal
    NCLS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    Xtr, ytr = make_temporal(n_classes=NCLS, per_class=300, seed=0)
    Xte, yte = make_temporal(n_classes=NCLS, per_class=100, seed=100)
    Tt = Xtr.shape[1]; dmt = np.zeros(Tt, np.float32); dmt[int(Tt * 0.6):] = 1.0
    Ytr = onehot(ytr, NCLS); Yte = onehot(yte, NCLS)
    net = SpikingSSM(n_in=Xtr.shape[2], n_out=NCLS, capacity=CAP, thr=1.0, lr=3e-3,
                     seed=0, w_in_gain=2.0, scan="parallel")
    net.grow(CAP)
    t0 = time.time()
    for ep in range(15):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), 128):
            b = o[i:i + 128]
            net.run(Xtr[b], Ytr[b], dmt, learn=True, loss="ce")
        if ep % 3 == 2:
            print(f"  ep{ep} test={net.acc(Xte,Yte,dmt):.3f} "
                  f"spike_oranı={net.spike_rate(Xte[:200],dmt):.3f} t={time.time()-t0:.0f}s",
                  flush=True)
    print(f"RESULT make_temporal({NCLS}cls,cap{CAP}) SpikingSSM test={net.acc(Xte,Yte,dmt):.3f} "
          f"spike_oranı={net.spike_rate(Xte[:200],dmt):.3f} şans={1/NCLS:.3f}", flush=True)
