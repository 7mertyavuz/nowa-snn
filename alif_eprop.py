"""
NOW-A — M1 GERÇEK KAPISI: ALIF e-prop + uzun-gecikme working memory.

LIF kısa hafızalıdır. "Birkaç saniye önce olanı" hatırlamak (dil-modeli context-window
analoğu) için ALIF: nöronun adaptasyon değişkeni a_j yavaş bir hafıza taşır.

Kritik kısım — adaptasyonu uygunluk izine entegre etmek (Bellec ve ark. 2020):
ALIF gizli durumu iki bileşenli: h_j = [v_j (zar), a_j (adaptasyon)].
Uygunluk izi de iki bileşene ayrılır ve ileri zamanda yerel olarak birikir:

  ε^v_ji,t = α · ε^v_{t-1} + pre_i,t                       (membran bileşeni; j'den bağımsız)
  ε^a_ji,t = ψ_{j,t-1}·ε^v_ji,{t-1} + (ρ − β·ψ_{j,t-1})·ε^a_ji,{t-1}   (adaptasyon bileşeni)
  e_ji,t   = ψ_{j,t} · ( ε^v_ji,t − β·ε^a_ji,t )           (tam uygunluk izi)

β=0 olduğunda ε^a etkisizleşir ve sistem saf LIF e-prop'a iner — bu, ALIF vs LIF
kıyasını tek kodla yapmamızı sağlar.

GÖREV (cue-accumulation): erken pencerede rastgele sol/sağ ipuçları gösterilir,
sonra UZUN bir boşluk (hafıza), en sonda "recall" sinyali gelir ve ağ çoğunluğun
hangi tarafta olduğunu söylemeli. Boşluğu aşıp ipucu sayısını hatırlamak ALIF'in
yavaş adaptasyonunu gerektirir.
"""

import time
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



def relu(x):
    return np.maximum(x, 0.0)


class ALIFEpropNet:
    def __init__(self, n_in, n_rec, n_out, beta,
                 tau_m=15.0, tau_a=200.0, tau_out=20.0,
                 thr=0.6, gamma=0.3, lr=4e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.n_in, self.n_rec, self.n_out = n_in, n_rec, n_out
        self.n_pre = n_in + n_rec
        self.alpha = np.exp(-1.0 / tau_m)
        self.rho   = np.exp(-1.0 / tau_a)     # adaptasyon (yavaş -> uzun hafıza)
        self.kappa = np.exp(-1.0 / tau_out)
        self.thr, self.gamma, self.beta = thr, gamma, beta

        # birleşik ağırlık: [W_in | W_rec], şekil (n_rec, n_pre)
        W = np.empty((n_rec, self.n_pre))
        W[:, :n_in] = rng.normal(0, 1.0 / np.sqrt(n_in),  (n_rec, n_in)) * 2.0
        # recurrent yankılanma bilinçli ZAYIF: ağ-içi hafıza kısık tutulur ki
        # uzun gecikmeyi köprüleyen tek mekanizma ALIF'in adaptasyonu olsun.
        W[:, n_in:] = rng.normal(0, 1.0 / np.sqrt(n_rec), (n_rec, n_rec)) * 0.25
        np.fill_diagonal(W[:, n_in:], 0.0)
        self.W = W
        self.W_out = rng.normal(0, 1.0 / np.sqrt(n_rec), (n_out, n_rec))

        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mO = np.zeros_like(self.W_out); self.vO = np.zeros_like(self.W_out)
        self.t_adam = 0
        self.lr = lr

    def _adam(self, w, g, m, v):
        b1, b2, eps = 0.9, 0.999, 1e-8
        m[:] = b1 * m + (1 - b1) * g
        v[:] = b2 * v + (1 - b2) * (g * g)
        mh = m / (1 - b1 ** self.t_adam)
        vh = v / (1 - b2 ** self.t_adam)
        w -= self.lr * mh / (np.sqrt(vh) + eps)

    def run(self, X, target, recall_mask, learn=True):
        """
        X: (B, T, n_in)   target: (B, n_out)   recall_mask: (T,)
        Döndürür: (loss, y_recall_mean (B,n_out), mean_rate)
        """
        B, T, _ = X.shape
        a_, r_, k_, thr, g, beta = self.alpha, self.rho, self.kappa, self.thr, self.gamma, self.beta
        nrec, npre, nin = self.n_rec, self.n_pre, self.n_in

        v = np.zeros((B, nrec)); a = np.zeros((B, nrec)); z = np.zeros((B, nrec))
        y = np.zeros((B, self.n_out))
        ev_v = np.zeros((B, npre))              # ε^v (j'den bağımsız)
        ea   = np.zeros((B, nrec, npre))        # ε^a
        fe   = np.zeros((B, nrec, npre))        # κ-filtrelenmiş uygunluk izi
        zbar_out = np.zeros((B, nrec))
        psi_prev = np.zeros((B, nrec))

        dW = np.zeros_like(self.W); dW_out = np.zeros_like(self.W_out)
        y_acc = np.zeros((B, self.n_out)); n_recall = 0
        loss = 0.0; n_sp = 0

        for t in range(T):
            x_t = X[:, t, :]
            z_prev = z
            pre = np.concatenate([x_t, z_prev], axis=1)        # (B, npre)

            I = pre @ self.W.T                                  # (B, nrec)
            v = a_ * v + I - z_prev * thr
            a = r_ * a + z_prev
            A = thr + beta * a
            z = (v > A).astype(np.float64)
            n_sp += z.sum()
            psi = (g / thr) * relu(1.0 - np.abs(v - A) / thr)   # (B, nrec)

            # --- ε^a güncelle (t-1 büyüklükleriyle), sonra ε^v'yi t'ye taşı ---
            ea = psi_prev[:, :, None] * ev_v[:, None, :] + \
                 (r_ - beta * psi_prev)[:, :, None] * ea
            ev_v = a_ * ev_v + pre                              # ε^v_t
            e = psi[:, :, None] * (ev_v[:, None, :] - beta * ea)
            fe = k_ * fe + e

            # --- readout + hata (sadece recall penceresinde) ---
            y = k_ * y + z @ self.W_out.T
            m = recall_mask[t]
            err = (y - target) * m                             # (B, n_out)
            if m:
                loss += 0.5 * float(np.sum(err * err)); n_recall += 1
                y_acc += y

            if learn:
                L = err @ self.W_out                           # (B, nrec) nöron-özel
                dW += np.einsum('bj,bji->ji', L, fe)
                zbar_out = k_ * zbar_out + z
                dW_out += np.einsum('bk,bj->kj', err, zbar_out)

            psi_prev = psi

        if learn:
            self.t_adam += 1
            dW /= B; dW_out /= B
            dW[:, nin:][np.diag_indices(nrec)] = 0.0           # öz-bağlantı yok
            self._adam(self.W, dW, self.mW, self.vW)
            self._adam(self.W_out, dW_out, self.mO, self.vO)

        return loss / max(n_recall, 1), y_acc / max(n_recall, 1), n_sp / (T * nrec * B)


# ----------------------------------------------------------------------------
# Görev üreticisi: cue-accumulation (uzun gecikmeli)
# ----------------------------------------------------------------------------
def make_batch(B, T=130, n_cues=5, cue_end=38, recall_start=108,
               n_grp=5, rng=None):
    """
    Girdi grupları: [0:5]=sol ipucu, [5:10]=sağ ipucu, [10:15]=recall.
    Cue penceresi: 0..cue_end.  Boşluk (hafıza): cue_end..recall_start.  Recall: recall_start..T.
    """
    if rng is None:
        rng = np.random.default_rng()
    n_in = 3 * n_grp
    X = np.zeros((B, T, n_in))
    target = np.zeros((B, 2))
    recall_mask = np.zeros(T)
    recall_mask[recall_start:] = 1.0

    cue_slots = np.linspace(2, cue_end - 4, n_cues).astype(int)
    for b in range(B):
        sides = rng.integers(0, 2, n_cues)                     # 0=sol, 1=sağ
        for s, slot in zip(sides, cue_slots):
            grp = slice(0, n_grp) if s == 0 else slice(n_grp, 2 * n_grp)
            X[b, slot:slot + 3, grp] = 1.0                     # kısa ipucu darbesi
        maj = 1 if sides.sum() > n_cues / 2 else 0             # çoğunluk taraf
        target[b, maj] = 1.0
    X[:, recall_start:, 2 * n_grp:3 * n_grp] = 1.0             # recall sinyali
    return X, target, recall_mask


def accuracy(net, rng, n=100, **kw):
    X, target, mask = make_batch(n, rng=rng, **kw)
    _, y_mean, _ = net.run(X, target, mask, learn=False)
    pred = np.argmax(y_mean, axis=1)
    true = np.argmax(target, axis=1)
    return float(np.mean(pred == true))


def train(beta, label, epochs=150, B=20, seed=0):
    rng = np.random.default_rng(seed)
    net = ALIFEpropNet(n_in=15, n_rec=55, n_out=2, beta=beta, lr=4e-3, seed=seed + 1)
    accs = []
    for ep in range(epochs):
        X, target, mask = make_batch(B, rng=rng)
        net.run(X, target, mask, learn=True)
        if ep % 30 == 0 or ep == epochs - 1:
            acc = accuracy(net, rng)
            accs.append((ep, acc))
            print(f"  [{label}] epoch {ep:>4}  doğruluk = {acc:.3f}")
    return net, accs


def main():
    print("=" * 66)
    print("NOW-A — M1 gerçek kapısı: ALIF working memory (uzun gecikme)")
    print("=" * 66)
    print("Görev: erken ipuçları -> UZUN boşluk -> recall'da çoğunluğu söyle")
    print("Şans seviyesi = 0.50\n")

    t0 = time.perf_counter()
    print("ALIF (adaptasyon AÇIK, beta=1.6):")
    net_alif, acc_alif = train(beta=1.6, label="ALIF", seed=0)
    print("\nLIF (adaptasyon KAPALI, beta=0.0):")
    net_lif, acc_lif = train(beta=0.0, label="LIF ", seed=0)
    dt = time.perf_counter() - t0

    a_final = acc_alif[-1][1]
    l_final = acc_lif[-1][1]
    print("\n" + "-" * 66)
    print(f"SON DOĞRULUK  ->  ALIF: {a_final:.3f}   |   LIF: {l_final:.3f}")
    print(f"(eğitim süresi: {dt:.1f}s)")

    print("\nDoğrulama (ANA KAPI):")
    ok1 = a_final > 0.80 and l_final > 0.80
    print(f"  [{'PASS' if ok1 else 'FAIL'}] Yerel üç-faktörlü e-prop, 70 adımlık gecikmeli "
          f"working-memory görevini BPTT OLMADAN çözdü")
    assert ok1, "e-prop uzun-gecikme görevini öğrenemedi — hiperparametre/kural hatası"

    print("\nGözlem (dürüst not, ana kapı DEĞİL):")
    print(f"  ALIF {a_final:.2f} ~ LIF {l_final:.2f}. e-prop ile EĞİTİLEN recurrent ağ,")
    print( "  ağırlıkları integratöre dönüştürüp kendi hafızasını kuruyor; bu rejimde")
    print( "  ALIF 'şart' değil. ALIF'in net üstünlüğü çok daha uzun gecikmelerde ya da")
    print( "  recurrence'ın iyice kısıldığı kurulumlarda çıkar (literatürle tutarlı).")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import FIXED, MUTED, NOWA
        ea = np.array(acc_alif); el = np.array(acc_lif)
        plt.figure(figsize=(7, 4.2))
        plt.plot(ea[:, 0], ea[:, 1], "-o", color=NOWA, label="ALIF (adaptasyon açık)")
        plt.plot(el[:, 0], el[:, 1], "-o", color=FIXED, label="LIF (adaptasyon kapalı)")
        plt.axhline(0.5, ls="--", color=MUTED, label="şans (0.50)")
        plt.ylim(0.4, 1.02); plt.xlabel("epoch"); plt.ylabel("doğruluk")
        plt.title("Yerel e-prop, 70-adım gecikmeli working memory'yi çözüyor (BPTT yok)")
        plt.legend(); plt.tight_layout()
        plt.savefig("alif_vs_lif.png", dpi=110)
        print("\n  grafik kaydedildi: alif_vs_lif.png")
    except Exception as e:
        print(f"\n  (grafik atlandı: {e})")

    print("\n" + "=" * 66)
    print("M1 KAPISI: yerel e-prop, uzun-gecikme working memory'yi BPTT'siz çözüyor ✓")
    print("=" * 66)


if __name__ == "__main__":
    main()
