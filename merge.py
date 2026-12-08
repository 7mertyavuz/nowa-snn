"""
NOW-A — BÜYÜK BİRLEŞME (core.py + eprop.py): tek sistemde öğrenme + nörogenez + kararlılık.

Headline: kapasitesi yetmeyen bir ağ, e-prop ile öğrenirken hatasının yüksek
kaldığını "hissedip" KENDİNE NÖRON BÜYÜTÜR (nörogenez) ve çözemediği görevi
çözer hale gelir — bu sırada ateşleme hızı homeostatik olarak sınırlı kalır.

Birleşen parçalar:
  • core.NeuronPool  -> nöron yaşam döngüsü (pre-alloc, free-list), Dale kimliği, r_avg
  • e-prop (LIF)     -> BPTT'siz yerel öğrenme (uygunluk izi × öğrenme sinyali)
  • homeostaz        -> ateşleme-hızı düzenlileştirmesi (büyüme sırasında kararlılık)

Ölçek notu (dürüstlük): öğrenilebilir ağırlıklar prototip ölçeğinde DENSE bir
ön-ayrılmış blokta tutulur ve aktif alt-ağ [:n] üzerinde çalışılır. core.py'nin
CSR/slack store'u büyük-ölçek substratıdır; burada nöron havuzunu (kimlik+yaşam
döngüsü) ondan alıp dense blokla birleştiriyoruz.

Görev: M sabit girdi örüntüsünü C sınıfa eşleme (keyfi etiketler -> ezber kapasitesi
gerektirir). Az nöron = az kapasite = düşük doğruluk; nörogenez kapasiteyi açar.
"""

import numpy as np
from core import NeuronPool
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



def relu(x):
    return np.maximum(x, 0.0)


class GrowingNet:
    def __init__(self, n_in, n_out, capacity,
                 tau_m=20.0, tau_out=20.0, thr=0.6, gamma=0.3,
                 lr=5e-3, target_rate=0.12, reg=2e-3, seed=0):
        self.pool = NeuronPool(capacity, p_inhibitory=0.2, seed=seed)
        self.n_in, self.n_out, self.cap = n_in, n_out, capacity
        self.alpha = np.exp(-1.0 / tau_m)
        self.kappa = np.exp(-1.0 / tau_out)
        self.thr, self.gamma, self.lr = thr, gamma, lr
        self.target_rate, self.reg = target_rate, reg
        self.rng = np.random.default_rng(seed + 1)

        npre = n_in + capacity
        self.W = np.zeros((capacity, npre))            # [:n, :n_in+n] aktif
        self.W_out = np.zeros((n_out, capacity))
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mO = np.zeros_like(self.W_out); self.vO = np.zeros_like(self.W_out)
        self.t_adam = 0
        self.n = 0                                     # aktif gizli nöron sayısı

    def grow(self, k):
        """Nörogenez: k yeni nöronu aktifleştir ve YENİ ağırlıklarını başlat.
        Mevcut ağırlıklar KORUNUR (eski bilgi silinmez)."""
        for _ in range(k):
            if self.pool.n_active >= self.cap:
                break
            idx = self.pool.add()                      # contiguous: 0,1,2,...
            n_now = self.pool.n_active
            # gelen ağırlıklar: girişten + mevcut gizliden -> yeni nöron
            self.W[idx, :self.n_in] = self.rng.normal(0, 1 / np.sqrt(self.n_in), self.n_in)
            self.W[idx, self.n_in:self.n_in + n_now] = self.rng.normal(0, 0.2, n_now)
            # giden ağırlıklar: yeni nöron -> mevcut gizli (diğer satırların yeni sütunu)
            self.W[:n_now, self.n_in + idx] = self.rng.normal(0, 0.2, n_now)
            self.W[idx, self.n_in + idx] = 0.0         # öz-bağlantı yok
            self.W_out[:, idx] = self.rng.normal(0, 0.2, self.n_out)
        self.n = self.pool.n_active

    def run(self, X, target, dec_mask, learn=True):
        """X:(B,T,n_in) target:(B,n_out) dec_mask:(T,). Döndürür (acc, loss, mean_rate).

        NOT: matmul çevresi ``np.errstate`` ile sarılı. Bazı BLAS/SIMD matmul
        çekirdekleri (NumPy 1.26 + Accelerate) sonuç sonlu ve doğru olsa bile
        FPU istisna bayraklarını sahte yere kaldırır; bu yalancı-pozitif
        RuntimeWarning'leri susturuyoruz (sayısal sonuç etkilenmez)."""
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return self._run(X, target, dec_mask, learn)

    def _run(self, X, target, dec_mask, learn=True):
        B, T, _ = X.shape
        n, nin = self.n, self.n_in
        a, k, thr, g = self.alpha, self.kappa, self.thr, self.gamma
        Wact = self.W[:n, :nin + n]                    # (n, nin+n)
        Wo = self.W_out[:, :n]                          # (n_out, n)

        v = np.zeros((B, n)); z = np.zeros((B, n)); y = np.zeros((B, self.n_out))
        zbar = np.zeros((B, nin + n)); fe = np.zeros((B, n, nin + n))
        zbar_out = np.zeros((B, n))
        dW = np.zeros((n, nin + n)); dWo = np.zeros((self.n_out, n))
        y_acc = np.zeros((B, self.n_out)); ndec = 0; loss = 0.0; nsp = 0

        for t in range(T):
            pre = np.concatenate([X[:, t, :], z], axis=1)     # (B, nin+n)
            I = pre @ Wact.T
            v = a * v + I - z * thr
            z = (v > thr).astype(np.float64)
            nsp += z.sum()
            psi = (g / thr) * relu(1.0 - np.abs(v - thr) / thr)
            zbar = a * zbar + pre
            fe = k * fe + psi[:, :, None] * zbar[:, None, :]
            y = k * y + z @ Wo.T
            m = dec_mask[t]
            err = (y - target) * m
            if m:
                loss += 0.5 * float(np.sum(err * err)); ndec += 1; y_acc += y
            if learn:
                L = err @ Wo
                dW += np.einsum('bj,bji->ji', L, fe)
                zbar_out = k * zbar_out + z
                dWo += np.einsum('bk,bj->kj', err, zbar_out)

        rate = nsp / (T * max(n, 1) * B)
        if learn and n > 0:
            self.t_adam += 1
            dW /= B; dWo /= B
            # homeostaz: ateşleme-hızını target'a çeken düzenlileştirme
            dW += self.reg * (rate - self.target_rate)
            for i in range(n):
                dW[i, nin + i] = 0.0
            self._adam_slice(dW, dWo, n, nin)
        pred = np.argmax(y_acc, axis=1)
        true = np.argmax(target, axis=1)
        acc = float(np.mean(pred == true))
        return acc, loss / max(ndec, 1), rate

    def _adam_slice(self, dW, dWo, n, nin, b1=0.9, b2=0.999, eps=1e-8):
        for (full_m, full_v, full_w, g, sl) in [
            (self.mW, self.vW, self.W, dW, (slice(0, n), slice(0, nin + n))),
            (self.mO, self.vO, self.W_out, dWo, (slice(None), slice(0, n))),
        ]:
            m, v, w = full_m[sl], full_v[sl], full_w[sl]
            m[:] = b1 * m + (1 - b1) * g
            v[:] = b2 * v + (1 - b2) * (g * g)
            mh = m / (1 - b1 ** self.t_adam); vh = v / (1 - b2 ** self.t_adam)
            w -= self.lr * mh / (np.sqrt(vh) + eps)


# ----------------------------------------------------------------------------
# Görev: M sabit örüntü -> C sınıf (ezber kapasitesi testi)
# ----------------------------------------------------------------------------
def make_task(M=32, C=4, n_in=24, T=40, seed=0):
    """M sabit örüntü -> C sınıf. İpucu penceresi erken, karar penceresi geç.

    Pencereler T'ye ORANTILI türetilir (eskiden 22/30 sabit kodluydu). Sabit
    değerler T<=30'da karar penceresini tamamen boşaltıyor (dec_mask hep 0 ->
    ndec=0, y_acc birikmiyor, argmax hep 0 -> görev sessizce bozuk) ve T<22'de
    IndexError veriyordu. Oranlar varsayılan T=40'ta tam olarak eski 22/30'u
    verir, dolayısıyla mevcut çağrılar bit-aynı kalır.
    """
    if T < 4:
        raise ValueError(f"T={T} çok küçük: ipucu + karar penceresi için en az 4 adım gerekir.")
    rng = np.random.default_rng(seed)
    patterns = (rng.random((M, n_in)) < 0.4).astype(np.float64)
    labels = rng.integers(0, C, M)
    cue_end = max(1, min(T - 2, int(round(0.55 * T))))          # T=40 -> 22
    dec_start = max(cue_end + 1, min(T - 1, int(round(0.75 * T))))  # T=40 -> 30
    X = np.zeros((M, T, n_in))
    for t in range(cue_end):
        X[:, t, :] = patterns                          # cue penceresinde rate-kod
    target = np.zeros((M, C)); target[np.arange(M), labels] = 1.0
    dec_mask = np.zeros(T); dec_mask[dec_start:] = 1.0
    return X, target, dec_mask, n_in, C


def train_static(H, X, target, dec_mask, n_in, C, epochs=500, seed=0):
    net = GrowingNet(n_in, C, capacity=H, seed=seed)
    net.grow(H)
    hist = []
    for ep in range(epochs):
        acc, loss, rate = net.run(X, target, dec_mask, learn=True)
        if ep % 20 == 0 or ep == epochs - 1:
            hist.append((ep, acc, rate))
    return net, hist, acc, rate


def train_growing(X, target, dec_mask, n_in, C, H0=4, Hmax=32, grow_k=8,
                  grow_every=25, acc_gate=0.95, epochs=500, seed=0):
    net = GrowingNet(n_in, C, capacity=Hmax, seed=seed)
    net.grow(H0)
    hist = []; grow_events = []
    for ep in range(epochs):
        acc, loss, rate = net.run(X, target, dec_mask, learn=True)
        # kapasite-tetikli nörogenez: hâlâ zayıfsa ve periyot geldiyse büyü
        if ep > 0 and ep % grow_every == 0 and acc < acc_gate and net.n < Hmax:
            net.grow(grow_k)
            grow_events.append((ep, net.n))
        if ep % 20 == 0 or ep == epochs - 1:
            hist.append((ep, acc, rate, net.n))
    return net, hist, grow_events, acc, rate


def main():
    print("=" * 66)
    print("NOW-A — BÜYÜK BİRLEŞME: öğrenme + nörogenez + kararlılık tek sistemde")
    print("=" * 66)
    X, target, dec_mask, n_in, C = make_task(M=40, C=4, seed=3)
    print(f"Görev: {X.shape[0]} örüntü -> {C} sınıf (şans = {1/C:.2f})\n")

    print("Büyüyen ağ (H0=4, gerekirse +6 nöron):")
    g_net, g_hist, g_ev, g_acc, g_rate = train_growing(X, target, dec_mask, n_in, C, seed=3)
    for ep, acc, rate, n in g_hist:
        print(f"  epoch {ep:>4}  doğruluk={acc:.3f}  hız={rate:.3f}  nöron={n}")
    print(f"  nörogenez olayları (epoch, yeni boyut): {g_ev}")

    print("\nSabit-küçük ağ (H=4, büyümez):")
    _, s_hist, s_acc, s_rate = train_static(4, X, target, dec_mask, n_in, C, seed=3)
    print(f"  son doğruluk={s_acc:.3f}")

    print("\nSabit-büyük ağ (H=32, tavan referansı):")
    _, l_hist, l_acc, l_rate = train_static(32, X, target, dec_mask, n_in, C, seed=3)
    print(f"  son doğruluk={l_acc:.3f}")

    print("\n" + "-" * 66)
    print(f"SON DOĞRULUK -> büyüyen: {g_acc:.3f} (nöron={g_net.n}) | "
          f"sabit-küçük: {s_acc:.3f} | sabit-büyük: {l_acc:.3f}")

    print("\nDoğrulama:")
    ok1 = g_acc - s_acc > 0.20
    print(f"  [{'PASS' if ok1 else 'FAIL'}] Nörogenez kapasiteyi açtı "
          f"(büyüyen, sabit-küçükten >0.20 yüksek)")
    ok2 = g_acc > 0.70
    print(f"  [{'PASS' if ok2 else 'FAIL'}] Büyüyen ağ görevi öğrendi (>0.70)")
    ok3 = g_rate < 0.5
    print(f"  [{'PASS' if ok3 else 'FAIL'}] Büyüme boyunca ateşleme hızı sınırlı kaldı "
          f"({g_rate:.2f} < 0.5, kanserleşme yok)")
    ok4 = (l_acc - g_acc) < 0.12
    print(f"  [{'PASS' if ok4 else 'FAIL'}] Büyüyen ağ, sabit-büyük tavana yaklaştı "
          f"(fark {l_acc - g_acc:.2f} < 0.12)")
    assert ok1 and ok2 and ok3, "Büyük Birleşme kapısı geçilemedi"

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import BASELINE, FIXED, MUTED, NOWA
        gh = np.array([(e, a) for e, a, _, _ in g_hist])
        sh = np.array([(e, a) for e, a, _ in s_hist])
        lh = np.array([(e, a) for e, a, _ in l_hist])
        plt.figure(figsize=(7.6, 4.4))
        plt.plot(gh[:, 0], gh[:, 1], "-o", color=NOWA, label="büyüyen ağ (nörogenez)")
        plt.plot(sh[:, 0], sh[:, 1], "-o", color=FIXED, label="sabit-küçük (H=4)")
        plt.plot(lh[:, 0], lh[:, 1], "--", color=BASELINE, label="sabit-büyük (H=32, tavan)")
        for ep, n in g_ev:
            plt.axvline(ep, ls=":", color=MUTED, alpha=0.6)
        plt.axhline(1 / C, ls="--", color=MUTED, label=f"şans ({1/C:.2f})")
        plt.ylim(0, 1.02); plt.xlabel("epoch"); plt.ylabel("doğruluk")
        plt.title("Büyük Birleşme: nörogenez tıkanan ağa kapasite açıyor")
        plt.legend(fontsize=8); plt.tight_layout()
        plt.savefig("merge.png", dpi=110)
        print("\n  grafik kaydedildi: merge.png  (dikey çizgiler = nörogenez anları)")
    except Exception as e:
        print(f"\n  (grafik atlandı: {e})")

    print("\n" + "=" * 66)
    print("BÜYÜK BİRLEŞME GEÇTİ ✓ — öğrenen + kendine nöron ekleyen + patlamayan tek SNN")
    print("=" * 66)


if __name__ == "__main__":
    main()
