"""
NOW-A — M1 git/kal kapısı: üç-faktörlü e-prop (BPTT YOK).

Bellec ve ark. 2020 (Nature Comms 11:3625) e-prop kuralı, LIF recurrent ağda:

  Δw_ji  ∝  Σ_t   L_j(t)        ×   ē_ji(t)
                  (öğrenme sinyali)   (filtrelenmiş uygunluk izi)

  - Uygunluk izi  e_ji(t) = ψ_j(t) · z̄_i(t)      (yerel, sadece ileri zamanda birikir)
  - Öğrenme sinyali L_j(t) = Σ_k B_jk · (y_k - y*_k)   (readout hatasının geri yansıması)
  - ψ_j  : pseudo-türev (spike'ın yumuşatılmış eşik-geçiş duyarlılığı)

Hiçbir yerde hesap grafiği zamanda geriye sarılmaz -> canlı/büyüyen grafa uyumlu.
Bütün durumlar sinaps/nöron-yereldir; nörogenezde yeni izler sıfırdan başlar.

Görev: PATTERN GENERATION. Ağ, sabit bir zamansal "saat" girişiyle sürülür ve
hedef bir periyodik sinyali (sinüs toplamı) üretmeyi öğrenmeli. Bu, recurrent
dinamik + zamansal kredi gerektirir; öğrenme eğrisinin düşmesi kuralın çalıştığını
kanıtlar.

NOT (dürüstlük): Bu LIF + kısa-periyot demosu kuralın ÇALIŞTIĞINI gösterir.
Gerçek M1 kapısı = ALIF + UZUN-gecikme görevinde BPTT taban çizgisini yakalamak.
Bu dosya o kapının ilk (ve en zor) yarısının iskeletidir.
"""

import os
import sys

import numpy as np

# Türkçe Windows konsolu cp1254'tür ve `--ablation` çıktısındaki → gibi karakterlerde
# UnicodeEncodeError verip koşumu çökertiyordu (console UTF-8 guard).
# Guard benchmarks/ altında olduğu için yol eklenerek import edilir; yoksa sessizce
# atlanır (çekirdek modül bir benchmark dosyasına zorunlu bağımlı olmasın).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks"))
try:
    import _console_utf8  # noqa: F401
except ImportError:
    pass


# ----------------------------------------------------------------------------
# Adam optimizer (e-prop gradyanını kararlı uygulamak için)
# ----------------------------------------------------------------------------
class Adam:
    def __init__(self, shape, lr=2e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.t = 0

    def step(self, w, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * (g * g)
        mhat = self.m / (1 - self.b1 ** self.t)
        vhat = self.v / (1 - self.b2 ** self.t)
        w -= self.lr * mhat / (np.sqrt(vhat) + self.eps)
        return w


# ----------------------------------------------------------------------------
# e-prop ile eğitilen LIF recurrent ağ
# ----------------------------------------------------------------------------
class EpropNet:
    """e-prop ile eğitilen LIF recurrent ağ.

    feedback:
      "symmetric" — B = W_out (varsayılan; e-prop makalesinin da ilk hali).
          UYARI: bu, AĞIRLIK TAŞIMA (weight transport) gerektirir — öğrenme
          sinyalini hesaplamak için readout ağırlıklarının anlık bir kopyasının
          her nörona ulaşması gerekir. Biyolojik olarak sorunlu, donanımda ise
          ekstra global veri yolu demektir. Yani "tamamen yerel" DEĞİLDİR.
      "random" — B = sabit rastgele matris (feedback alignment, Lillicrap 2016).
          Ağırlık taşıma YOK: geri-besleme yolu eğitim boyunca hiç değişmez ve
          ileri ağırlıklardan bağımsızdır. Donanım-dostu yerellik iddiasını
          gerçekten kurtaran seçenek budur.
      "sign" — B = sign(W_out)ᵀ · fb_gain (sign-symmetric feedback / "sign concordance",
          Liao ve ark. 2016; Xiao ve ark. 2019). ARA ÇÖZÜM: yön bilgisi paylaşılır
          ama büyüklük paylaşılmaz → sinaps başına taşınan bilgi **1 bit**, float
          değil. Donanımda global veri yolu genişliği 32 bit yerine 1 bit olur;
          "sıfır taşıma" değildir ama maliyeti 32× düşürür. F1.4'ün asıl adayı budur.

    fb_gain: B'nin kazanç ölçeği ("random" ve "sign" için). Öğrenme sinyalinin
        büyüklüğü doğrudan efektif öğrenme oranını etkiler; simetrik durumda bu
        ölçek W_out'un kendi normundan gelir, rastgele/işaret B'de ise SERBEST bir
        hiperparametredir. Ayarlanmazsa feedback alignment haksız yere kötü görünür
        (bedelin bir kısmı hizalanma değil, yalnızca yanlış ölçektir).

    Bu ayrım README ve one_pager'daki yerellik paragrafını doğrudan etkiler:
    "BPTT yok" ile "ağırlık taşıma yok" AYNI ŞEY DEĞİLDİR. Karşılaştırma için
    `python eprop.py --ablation` koşun.
    """

    def __init__(self, n_in, n_rec, n_out,
                 tau_m=20.0, tau_out=20.0, thr=0.615, gamma=0.3,
                 lr=2e-3, seed=0, feedback="symmetric", fb_gain=1.0):
        rng = np.random.default_rng(seed)
        self.n_in, self.n_rec, self.n_out = n_in, n_rec, n_out
        self.alpha = np.exp(-1.0 / tau_m)     # zar sızıntı sabiti
        self.kappa = np.exp(-1.0 / tau_out)   # readout/çıktı sızıntı sabiti
        self.thr, self.gamma = thr, gamma
        if feedback not in ("symmetric", "random", "sign"):
            raise ValueError("feedback: 'symmetric' | 'random' | 'sign'")
        self.feedback = feedback
        self.fb_gain = float(fb_gain)

        # ağırlıklar (dense — prototip ölçeğinde GPU/CPU'da en hızlısı)
        self.W_in  = rng.normal(0, 1.0 / np.sqrt(n_in),  (n_rec, n_in))
        self.W_rec = rng.normal(0, 1.0 / np.sqrt(n_rec), (n_rec, n_rec))
        np.fill_diagonal(self.W_rec, 0.0)     # öz-bağlantı yok
        self.W_out = rng.normal(0, 1.0 / np.sqrt(n_rec), (n_out, n_rec))

        # Geri-besleme matrisi B: öğrenme sinyalini L_j = Σ_k B_jk·err_k ile taşır.
        # "random" modda SABİT ve W_out'tan BAĞIMSIZ → ağırlık taşıma yok.
        # "sign" modda B her adımda sign(W_out)'tan TÜRETİLİR (W_out değiştikçe
        # işaretler de değişir), o yüzden burada sabit bir matris tutulmaz.
        self.B = (rng.normal(0, self.fb_gain / np.sqrt(n_out), (n_rec, n_out))
                  if feedback == "random" else None)

        self.opt_in  = Adam(self.W_in.shape,  lr)
        self.opt_rec = Adam(self.W_rec.shape, lr)
        self.opt_out = Adam(self.W_out.shape, lr)

    def run_epoch(self, x_seq, target_seq, learn=True, reg_rate=0.0, target_rate=0.02):
        """
        Bir periyot boyunca ileri koş, e-prop gradyanlarını biriktir, sonunda uygula.
        x_seq: (T, n_in)  target_seq: (T, n_out)
        Döndürür: (mse, y_seq, mean_firing_rate)
        """
        T = x_seq.shape[0]
        a, k, thr, g = self.alpha, self.kappa, self.thr, self.gamma

        # durumlar
        v = np.zeros(self.n_rec)
        z = np.zeros(self.n_rec)
        y = np.zeros(self.n_out)
        # filtrelenmiş presinaptik izler
        zbar_rec = np.zeros(self.n_rec)
        zbar_in  = np.zeros(self.n_in)
        zbar_out = np.zeros(self.n_rec)   # readout için z'nin kappa-filtresi
        # filtrelenmiş uygunluk izleri
        fe_rec = np.zeros((self.n_rec, self.n_rec))
        fe_in  = np.zeros((self.n_rec, self.n_in))

        # gradyan biriktiricileri
        dW_rec = np.zeros_like(self.W_rec)
        dW_in  = np.zeros_like(self.W_in)
        dW_out = np.zeros_like(self.W_out)

        y_log = np.zeros((T, self.n_out))
        n_spikes = 0
        mse = 0.0

        # öğrenme sinyali için geri-besleme: simetrik (nöron-özel) -> B = W_out
        for t in range(T):
            x_t = x_seq[t]
            z_prev = z

            # --- ileri dinamik (LIF) ---
            I = self.W_rec @ z_prev + self.W_in @ x_t
            v = a * v + I - z_prev * thr            # yumuşak reset
            z = (v > thr).astype(np.float64)
            n_spikes += z.sum()
            psi = (g / thr) * np.clip(1.0 - np.abs(v - thr) / thr, 0.0, None)

            # --- presinaptik izler (low-pass, alpha) ---
            zbar_rec = a * zbar_rec + z_prev
            zbar_in  = a * zbar_in  + x_t

            # --- uygunluk izleri: e_ji = psi_j * zbar_i, sonra kappa ile filtrele ---
            e_rec = psi[:, None] * zbar_rec[None, :]
            e_in  = psi[:, None] * zbar_in[None, :]
            fe_rec = k * fe_rec + e_rec
            fe_in  = k * fe_in  + e_in

            # --- readout + hata + öğrenme sinyali ---
            y = k * y + self.W_out @ z
            y_log[t] = y
            err = y - target_seq[t]                 # (n_out,)
            mse += 0.5 * np.sum(err * err)
            # nöron-özel öğrenme sinyali.
            #   symmetric: B = W_out          → tam float ağırlık taşıma (32 bit/sinaps)
            #   random:    sabit rastgele B   → taşıma YOK (0 bit)
            #   sign:      B = sign(W_out)ᵀ   → yalnız işaret taşınır (1 bit/sinaps)
            if self.feedback == "symmetric":
                L = self.W_out.T @ err
            elif self.feedback == "sign":
                L = self.fb_gain * (np.sign(self.W_out).T @ err)
            else:
                L = self.B @ err

            # --- gradyan biriktir ---
            if learn:
                dW_rec += L[:, None] * fe_rec
                dW_in  += L[:, None] * fe_in
                zbar_out = k * zbar_out + z
                dW_out += err[:, None] * zbar_out[None, :]

        mse /= T
        if learn:
            # firing-rate düzenlileştirme (homeostatik dürtü; kararlılık için opsiyonel)
            if reg_rate > 0:
                rate = n_spikes / (T * self.n_rec)
                dW_rec += reg_rate * (rate - target_rate)
            np.fill_diagonal(dW_rec, 0.0)
            self.W_rec = self.opt_rec.step(self.W_rec, dW_rec / T)
            self.W_in  = self.opt_in.step(self.W_in,  dW_in  / T)
            self.W_out = self.opt_out.step(self.W_out, dW_out / T)

        return mse, y_log, n_spikes / (T * self.n_rec)


# ----------------------------------------------------------------------------
# Görev: zamansal "saat" girişi -> sinüs-toplamı hedef sinyali
# ----------------------------------------------------------------------------
def make_task(T=200, n_in=20, seed=0):
    rng = np.random.default_rng(seed)
    # Girdi: her input nöronu periyot içinde farklı bir fazda ateşler (zamansal baz/saat)
    x = np.zeros((T, n_in))
    fire_times = np.linspace(0, T, n_in, endpoint=False).astype(int)
    for i, ft in enumerate(fire_times):
        x[ft, i] = 1.0
    # Hedef: birkaç sinüsün normalize toplamı
    tt = np.arange(T)
    freqs = [1, 2, 3]
    phases = rng.uniform(0, 2 * np.pi, len(freqs))
    y = np.zeros(T)
    for f, ph in zip(freqs, phases):
        y += np.sin(2 * np.pi * f * tt / T + ph)
    y = (y / np.max(np.abs(y))).reshape(T, 1)
    return x, y


def train_once(feedback, seed, epochs=400, T=200, n_rec=80, verbose=False,
               fb_gain=1.0):
    """Tek koşum: (başlangıç MSE, son MSE) döndürür. Ablation için ortak yol."""
    x, target = make_task(T=T, n_in=20, seed=1)
    net = EpropNet(n_in=20, n_rec=n_rec, n_out=1, lr=3e-3, seed=seed,
                   feedback=feedback, fb_gain=fb_gain)
    first = last = None
    for ep in range(epochs):
        mse, _, rate = net.run_epoch(x, target, learn=True,
                                     reg_rate=1e-4, target_rate=0.02)
        if first is None:
            first = mse
        last = mse
        if verbose and (ep % 40 == 0 or ep == epochs - 1):
            print(f"{ep:>6} {mse:>12.5f} {rate:>16.4f}")
    return first, last


def ablation(seeds=(0, 1, 2, 3, 4, 5)):
    """YERELLİK ABLATION'I — 'BPTT yok' ile 'ağırlık taşıma yok' aynı şey mi?

    symmetric (B = W_out) e-prop'un varsayılanıdır ama readout ağırlıklarının
    anlık kopyasını her nörona taşımayı gerektirir: donanımda global veri yolu,
    biyolojide bilinen 'weight transport problem'. random (feedback alignment,
    Lillicrap ve ark. 2016) bu bağımlılığı kaldırır — B sabittir ve ileri
    ağırlıklarla hiç senkronize edilmez.

    Bu ablation, README/one_pager'daki yerellik iddiasının kapsamını SAYIYLA
    belirler: rastgele-B ile ne kaybediyoruz?
    """
    print("=" * 72)
    print("YERELLİK ABLATION — simetrik geri-besleme vs feedback alignment")
    print("=" * 72)
    print("  symmetric: B = W_out          → ağırlık TAŞIMA gerekir (yerel değil)")
    print("  random:    B = sabit rastgele → taşıma YOK (gerçek yerellik)\n")
    res = {}
    for fb in ("symmetric", "random"):
        finals = []
        for s in seeds:
            f0, f1 = train_once(fb, seed=2 + s)
            finals.append(f1)
            print(f"  {fb:<10} seed={s}  başlangıç MSE={f0:.5f}  son MSE={f1:.5f}  "
                  f"({f0/max(f1,1e-12):.1f}× iyileşme)", flush=True)
        res[fb] = np.array(finals)

    sym, rnd = res["symmetric"], res["random"]
    print("\n" + "-" * 72)
    print(f"  symmetric son MSE: {sym.mean():.5f} ± {sym.std():.5f}")
    print(f"  random    son MSE: {rnd.mean():.5f} ± {rnd.std():.5f}")
    ratio = rnd.mean() / max(sym.mean(), 1e-12)
    print(f"  Bedel (random / symmetric): {ratio:.2f}× MSE")
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "benchmarks"))
        import stats as st
        d = st.paired_bootstrap_diff(rnd, sym)
        w = st.wilcoxon_signed_rank(rnd, sym)
        zero = "0 DIŞI (fark gerçek)" if d["excludes_zero"] else "0 içeriyor (fark yok)"
        print(f"  Eşleşmiş Δ(random−symmetric) = {d['mean_diff']:+.5f} "
              f"CI[{d['ci_lo']:+.5f}, {d['ci_hi']:+.5f}] ({zero})")
        print(f"  Wilcoxon p = {w['p_two_sided']:.4f} "
              f"(n={w['n_effective']}, min p={w['min_two_sided_p']:.4f})")
    except Exception as e:
        print(f"  (istatistik atlandı: {e})")
    print("-" * 72)
    print("  NASIL RAPORLANMALI:")
    if ratio < 2.0:
        print("  Rastgele-B bedeli küçük → 'ağırlık taşıma olmadan da çalışıyor'")
        print("  denebilir ve yerellik iddiası GÜÇLENİR. Varsayılanı random yapmayı")
        print("  ve donanım hattında (hw/) onu kullanmayı değerlendirin.")
    else:
        print("  Rastgele-B belirgin bedelli → yerellik iddiası DARALTILMALI:")
        print("  'BPTT yok' doğru, ama 'tamamen yerel' değil; simetrik geri-besleme")
        print("  ağırlık taşıma gerektirir. one_pager'daki paragraf bunu söylemeli.")
    print("=" * 72)
    return res


def main():
    if "--ablation" in sys.argv:
        ablation()
        return

    print("=" * 64)
    print("NOW-A — M1 kapısı: e-prop ile zamansal öğrenme (BPTT yok)")
    print("=" * 64)

    T = 200
    x, target = make_task(T=T, n_in=20, seed=1)
    net = EpropNet(n_in=20, n_rec=80, n_out=1, lr=3e-3, seed=2)

    epochs = 400
    init_mse = None
    losses = []
    print(f"\n{'epoch':>6} {'MSE':>12} {'ateşleme/nöron':>16}")
    for ep in range(epochs):
        mse, y_log, rate = net.run_epoch(x, target, learn=True,
                                         reg_rate=1e-4, target_rate=0.02)
        losses.append(mse)
        if init_mse is None:
            init_mse = mse
        if ep % 40 == 0 or ep == epochs - 1:
            print(f"{ep:>6} {mse:>12.5f} {rate:>16.4f}")

    final_mse = losses[-1]
    print(f"\nbaşlangıç MSE: {init_mse:.5f}   son MSE: {final_mse:.5f}   "
          f"iyileşme: {init_mse / final_mse:.1f}x")

    # --- doğrulama ---
    print("\nDoğrulama:")
    ok1 = final_mse < 0.5 * init_mse
    print(f"  [{'PASS' if ok1 else 'FAIL'}] e-prop öğrendi (son MSE < başlangıcın yarısı)")
    ok2 = final_mse < 0.05
    print(f"  [{'PASS' if ok2 else 'FAIL'}] hedef sinyali iyi takip ediliyor (MSE < 0.05)")
    assert ok1, "e-prop öğrenmedi — kural/hiperparametre hatası"

    # --- grafik (opsiyonel) ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import ACCENT, MUTED, NOWA
        _, y_final, _ = net.run_epoch(x, target, learn=False)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(losses, color=ACCENT)
        ax[0].set_yscale("log"); ax[0].set_title("Öğrenme eğrisi (MSE)")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("MSE (log)")
        ax[1].plot(target[:, 0], "--", color=MUTED, label="hedef")
        ax[1].plot(y_final[:, 0], color=NOWA, label="ağ çıktısı")
        ax[1].set_title("Eğitim sonrası: hedef vs çıktı")
        ax[1].set_xlabel("zaman adımı"); ax[1].legend()
        plt.tight_layout()
        plt.savefig("eprop_result.png", dpi=110)
        print("\n  grafik kaydedildi: eprop_result.png")
    except Exception as e:
        print(f"\n  (grafik atlandı: {e})")

    print("\n" + "=" * 64)
    print("M1 ilk yarısı GEÇTİ ✓  — yerel kural zamansal görevi BPTT olmadan öğreniyor")
    print("=" * 64)


if __name__ == "__main__":
    main()
