"""
NOW-A benchmarks — ÖLÇEKLİ SNN çekirdeği (two-pass e-prop).

continual.py'deki matematikle AYNI gradyanı hesaplar, ama (B, n, npre)
uygunluk-izi tensörünü hiç kurmadan:

    dW = Σ_t L_t ⊙ fe_t,   fe_t = Σ_{s≤t} κ^{t-s} (ψ_s ⊗ z̄_s)
       = Σ_s (G_s ⊙ ψ_s)ᵀ · z̄_s,   G_s = L_s + κ·G_{s+1}   (geriye filtre)

Yani: ileri geçişte ψ_s, z̄_s, err_s saklanır (T×B×n / T×B×npre — küçük),
geri geçişte öğrenme sinyali κ ile filtrelenip rank-1 toplamlar matmul'a döner.
Bellek: O(T·B·(n+npre))  (eski: O(B·n·npre) — n=1000'de ~100× fark).
Doğrulama: tests_equiv.py bu gradyanın continual.py ile bit-uyumunu test eder.

float32 + BLAS matmul → binlerce nöron pratik hale gelir.
"""
import functools
import gzip
import os
import struct
import subprocess

import numpy as np

F = np.float32


def relu(x):
    return np.maximum(x, F(0.0))


def _quiet_matmul(fn):
    """matmul FPU-bayrağı yalancı-pozitiflerini sustur.

    Bazı BLAS/SIMD matmul çekirdekleri (ör. NumPy 1.26 + Accelerate) sonuç
    sonlu ve doğru olsa bile divide/overflow/invalid bayraklarını sahte yere
    kaldırır. Sarılan hesabın sayısal sonucu etkilenmez; yalnız gürültü
    RuntimeWarning'leri bastırılır."""
    @functools.wraps(fn)
    def wrap(*args, **kwargs):
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return fn(*args, **kwargs)
    return wrap


class ScaledSNN:
    """Recurrent LIF + e-prop (two-pass), grow/freeze destekli, tek ya da çok head."""

    def __init__(self, n_in, n_out, capacity, n_heads=1,
                 tau_m=20.0, tau_out=20.0, thr=0.6, gamma=0.3, lr=5e-3, seed=0,
                 w_in_gain=1.0, w_rec_gain=0.2):
        # Ölçek notu: continual.py'de rec init std=0.2 SABİTTİ — onlarca nöronda
        # çalışır, yüzlerce nöronda v patlar (surrogate penceresi kaçar).
        # Burada std'ler 1/sqrt(fan-in) ile ölçeklenir; gain'ler ayar düğmesi.
        self.gin, self.grec = w_in_gain, w_rec_gain
        self.n_in, self.n_out, self.cap = n_in, n_out, capacity
        self.alpha = F(np.exp(-1 / tau_m))
        self.kappa = F(np.exp(-1 / tau_out))
        self.thr, self.gamma, self.lr = F(thr), F(gamma), lr
        self.rng = np.random.default_rng(seed)
        npre = n_in + capacity
        self.W = np.zeros((capacity, npre), dtype=F)
        self.heads = [np.zeros((n_out, capacity), dtype=F) for _ in range(n_heads)]
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mH = [np.zeros_like(h) for h in self.heads]
        self.vH = [np.zeros_like(h) for h in self.heads]
        self.tW = 0
        self.tH = [0] * n_heads
        self.n = 0

    # --- yapı: continual.py ile birebir aynı büyüme/izolasyon kuralları ---
    def grow(self, k, n_frozen=0):
        for _ in range(k):
            if self.n >= self.cap:
                break
            idx = self.n
            n_now = idx + 1
            s_in = self.gin / np.sqrt(self.n_in)
            s_rec = self.grec / np.sqrt(max(self.cap, 1))
            self.W[idx, :self.n_in] = self.rng.normal(0, s_in, self.n_in)
            self.W[idx, self.n_in:self.n_in + n_now] = self.rng.normal(0, s_rec, n_now)
            self.W[:n_now, self.n_in + idx] = self.rng.normal(0, s_rec, n_now)
            if n_frozen > 0:                      # eski nöronlar yeniden giriş almasın
                self.W[:n_frozen, self.n_in + idx] = 0.0
            self.W[idx, self.n_in + idx] = 0.0    # self-recurrence yok
            for h in self.heads:                  # head'ler yeni nörona kör başlasın
                h[:, idx] = 0.0
            self.n = n_now
        # BİT-İZOLASYON DÜZELTMESİ (E2 → ana hat): donuk satırların gradyanı run()'da
        # 0'lansa bile Adam momentum'u (mW/vW) KENDİ görevinden nonzero taşınır ve
        # g=0 iken bile w -= lr·m/√v ile donuk gizli ağırlıkları itmeye devam eder
        # (unutma/izolasyon-ihlali). Yeni görevi n_frozen ile eğitmeden önce donuk
        # satırların moment'lerini sıfırla → g=0 & m=v=0 ⇒ Adam adımı tam 0 ⇒ eski
        # nöronlar BİT-AYNI kalır. Head paylaşımlı (ER) olduğundan mH KASITLI korunur.
        if n_frozen > 0:
            self.mW[:n_frozen] = 0.0
            self.vW[:n_frozen] = 0.0

    def _adam(self, w, g, m, v, t):
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        m[:] = b1 * m + (1 - b1) * g
        v[:] = b2 * v + (1 - b2) * (g * g)
        w -= F(self.lr) * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + e)

    # --- iki-geçişli e-prop ---
    @_quiet_matmul
    def run(self, X, target, dec_mask, head_id=0, learn=True, n_frozen=0,
            head_only=False, loss="mse"):
        # loss: "mse" (orijinal, zar-potansiyeli hedefi) veya "ce" (softmax over
        # yacc — birikmiş logit'ler; MLP ile adil karşılaştırma, BENCHMARKS A1).
        # CE'de yacc birikmiş logit sayılır; ∂yacc/∂y_t = 1 (karar adımlarında),
        # bu yüzden aynı err_read tüm karar adımlarına dağıtılır.
        X = X.astype(F, copy=False)
        target = target.astype(F, copy=False)
        B, T, _ = X.shape
        n, nin = self.n, self.n_in
        a, k, thr, g = self.alpha, self.kappa, self.thr, self.gamma
        Wact = self.W[:n, :nin + n]
        Wo = self.heads[head_id][:, :n]

        v = np.zeros((B, n), dtype=F); z = np.zeros((B, n), dtype=F)
        y = np.zeros((B, self.n_out), dtype=F)
        zbar = np.zeros((B, nin + n), dtype=F)
        zbo = np.zeros((B, n), dtype=F)
        yacc = np.zeros((B, self.n_out), dtype=F)

        # ileri geçiş kayıtları (yalnız learn'de gerekli)
        psi_s = np.empty((T, B, n), dtype=F) if learn else None
        zbar_s = np.empty((T, B, nin + n), dtype=F) if learn else None
        err_s = np.empty((T, B, self.n_out), dtype=F) if learn else None
        zbo_s = np.empty((T, B, n), dtype=F) if learn else None
        dWo = np.zeros((self.n_out, n), dtype=F)

        for t in range(T):
            pre = np.concatenate([X[:, t, :], z], axis=1)
            v = a * v + pre @ Wact.T - z * thr
            z = (v > thr).astype(F)
            zbar = a * zbar + pre
            y = k * y + z @ Wo.T
            m = dec_mask[t]
            if m:
                yacc += y
            if learn:
                psi_s[t] = (g / thr) * relu(1 - np.abs(v - thr) / thr)
                zbar_s[t] = zbar
                zbo = k * zbo + z
                zbo_s[t] = zbo
                if loss != "ce":
                    err = (y - target) * F(m)
                    err_s[t] = err
                    dWo += err.T @ zbo

        if learn:
            if loss == "ce":
                # softmax over birikmiş logit'ler (yacc); err_read tüm karar
                # adımlarına eşit dağılır (∂yacc/∂y_t = 1).
                p = np.exp(yacc - yacc.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                err_read = (p - target)
                for t in range(T):
                    e = err_read * F(dec_mask[t])
                    err_s[t] = e
                    if dec_mask[t]:
                        dWo += e.T @ zbo_s[t]
            if not head_only:
                # geri geçiş: G_s = err_s@Wo + κ·G_{s+1};  dW += (G_s*ψ_s)ᵀ @ z̄_s
                dW = np.zeros((n, nin + n), dtype=F)
                G = np.zeros((B, n), dtype=F)
                for t in range(T - 1, -1, -1):
                    G = err_s[t] @ Wo + k * G
                    dW += (G * psi_s[t]).T @ zbar_s[t]
                dW /= F(B)
                if n_frozen > 0:
                    dW[:n_frozen, :] = 0.0
                dW[np.arange(n), nin + np.arange(n)] = 0.0
                self.tW += 1
                self._adam(self.W[:n, :nin + n], dW,
                           self.mW[:n, :nin + n], self.vW[:n, :nin + n], self.tW)
            dWo /= F(B)
            self.tH[head_id] += 1
            self._adam(self.heads[head_id][:, :n], dWo,
                       self.mH[head_id][:, :n], self.vH[head_id][:, :n],
                       self.tH[head_id])

        pred = np.argmax(yacc, axis=1)
        true = np.argmax(target, axis=1)
        return float(np.mean(pred == true)), pred

    # --- B1: sıkıştırılmış latent replay -------------------------------------
    # Head lineer olduğu için yacc = f @ Woᵀ, f = Σ_{t∈karar} zbo_t (κ-filtreli
    # spike izi). Yani f, head-öncesi TAM latent özniteliktir; onu saklayıp
    # yalnız-head CE gradyanı uygulamak, tüm ileri geçişi yeniden koşmakla
    # ÖZDEŞ head gradyanını verir (kanıt: run()'daki dWo = Σ_karar errᵀ zbo,
    # CE'de err=(p-t) sabit ⇒ dWo = (p-t)ᵀ f). Donmuş çıkarıcı ⇒ eski öznitelik
    # kararlı. Ham piksel yerine f (fp16) ya da 1-bit (f>0) saklanır.
    @_quiet_matmul
    def features(self, X, dec_mask):
        """Karar penceresi boyunca birikmiş okuma-izi f (B, n) — latent öznitelik."""
        X = X.astype(F, copy=False)
        B, T, _ = X.shape
        n, nin = self.n, self.n_in
        a, k, thr = self.alpha, self.kappa, self.thr
        Wact = self.W[:n, :nin + n]
        v = np.zeros((B, n), dtype=F); z = np.zeros((B, n), dtype=F)
        zbo = np.zeros((B, n), dtype=F); f = np.zeros((B, n), dtype=F)
        for t in range(T):
            pre = np.concatenate([X[:, t, :], z], axis=1)
            v = a * v + pre @ Wact.T - z * thr
            z = (v > thr).astype(F)
            zbo = k * zbo + z
            if dec_mask[t]:
                f += zbo
        return f

    @_quiet_matmul
    def head_replay(self, feat, target, head_id=0):
        """Saklanmış latent öznitelikler üzerinde yalnız-head CE gradyan adımı
        (SNN ileri geçişi YOK). feat: (B, m), m<=self.n."""
        feat = feat.astype(F, copy=False)
        target = target.astype(F, copy=False)
        m = feat.shape[1]
        Wo = self.heads[head_id][:, :m]
        logits = feat @ Wo.T
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        g = (p - target).T @ feat / F(len(feat))
        self.tH[head_id] += 1
        self._adam(self.heads[head_id][:, :m], g,
                   self.mH[head_id][:, :m], self.vH[head_id][:, :m],
                   self.tH[head_id])

    def acc(self, X, target, dec_mask, head_id=0, batch=500):
        hits, tot = 0, 0
        for i in range(0, len(X), batch):
            a, pred = self.run(X[i:i + batch], target[i:i + batch], dec_mask,
                               head_id, learn=False)
            hits += a * len(X[i:i + batch]); tot += len(X[i:i + batch])
        return hits / tot


# ---------------------------------------------------------------- veri & kodlama

MNIST_DIR = os.environ.get("MNIST_DIR", "/tmp/mnist")
MNIST_REPO = "https://github.com/fgnt/mnist"


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        ndim = magic & 0xFF
        dims = [struct.unpack(">I", f.read(4))[0] for _ in range(ndim)]
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def load_mnist():
    """Tam 28×28 MNIST (60k train / 10k test). Yoksa GitHub aynasından klonlar."""
    if not os.path.exists(os.path.join(MNIST_DIR, "train-images-idx3-ubyte.gz")):
        subprocess.run(["git", "clone", "--depth", "1", MNIST_REPO, MNIST_DIR],
                       check=True)
    Xtr = _read_idx(f"{MNIST_DIR}/train-images-idx3-ubyte.gz").reshape(-1, 784) / F(255)
    ytr = _read_idx(f"{MNIST_DIR}/train-labels-idx1-ubyte.gz")
    Xte = _read_idx(f"{MNIST_DIR}/t10k-images-idx3-ubyte.gz").reshape(-1, 784) / F(255)
    yte = _read_idx(f"{MNIST_DIR}/t10k-labels-idx1-ubyte.gz")
    return Xtr.astype(F), ytr.astype(np.int64), Xte.astype(F), yte.astype(np.int64)


def latency_encode(images, T, t_win=None):
    """TTFS: parlak piksel erken, sönük geç, ~0 hiç ateşlemez (coding_compare'in galibi)."""
    t_win = t_win or max(T - 4, 1)
    M, D = images.shape
    spikes = np.zeros((M, T, D), dtype=F)
    on = images > 0.10
    t_idx = np.clip(((1.0 - images) * t_win).astype(np.int64), 0, T - 1)
    m, d = np.nonzero(on)
    spikes[m, t_idx[m, d], d] = 1.0
    return spikes


def poisson_encode(images, T, rate=0.5, seed=0):
    rng = np.random.default_rng(seed)
    p = (images * rate)[:, None, :]
    return (rng.random((images.shape[0], T, images.shape[1])) < p).astype(F)


def onehot(y, C):
    t = np.zeros((len(y), C), dtype=F)
    t[np.arange(len(y)), y] = 1.0
    return t
