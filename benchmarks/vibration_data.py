"""
DİKEY 3 — Endüstriyel kestirimci bakım: sentetik TİTREŞİM üreteci (5.3).

DÜRÜST NOT: GERÇEK CWRU/MIMII DEĞİL (sandbox'ta indirilemez). Bu, rulman-arızası titreşim
imzasının çekirdek yapısını taşıyan sentetik vekildir. KRİTİK: bu rejim SNN'in DOĞAL sahası
DEĞİL — titreşim YOĞUN, sürekli, analog (5.2 "tarla sürmek için Ferrari" riski). Bu yüzden
5'in İLK işi mimari değil, dürüst BASELINE KAPISI (FFT+autoencoder).

Sinyal modeli (fs örnekleme, T örnek):
  * NORMAL: dönme frekansı f0'ın harmonikleri (k·f0, azalan genlik) + gauss gürültü.
  * ANOMALİ: normale ek, rulman-defekt frekansı f_def (harmonik-DIŞI) + f0 yan-bantları
    (amplitude modülasyon — klasik rulman-arıza imzası) + hafif artan geniş-bant gürültü.
Çıktı: X (N,T) analog titreşim, y (N,) 0=normal / 1=anomali.
"""
import numpy as np

F = np.float32


def make_vibration(n_normal=400, n_anom=200, T=256, fs=256.0, f0=8.0,
                   defect_amp=0.5, seed=0):
    """Sentetik rulman titreşimi. Bkz. modül başlığı."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fs
    N = n_normal + n_anom
    X = np.zeros((N, T), F); y = np.zeros(N, np.int64)

    def normal_sig():
        s = np.zeros(T)
        for k in range(1, 5):                          # dönme harmonikleri
            amp = 1.0 / k
            ph = rng.uniform(0, 2 * np.pi)
            s += amp * np.sin(2 * np.pi * k * f0 * t + ph)
        s += rng.normal(0, 0.15, T)                    # taban gürültü
        return s

    for i in range(n_normal):
        X[i] = normal_sig(); y[i] = 0
    for i in range(n_normal, N):
        s = normal_sig()
        f_def = rng.uniform(40, 70)                    # harmonik-dışı defekt frekansı
        env = 1.0 + 0.7 * np.sin(2 * np.pi * f0 * t)   # f0 ile modüle (yan-bantlar)
        s += defect_amp * env * np.sin(2 * np.pi * f_def * t + rng.uniform(0, 2 * np.pi))
        s += rng.normal(0, 0.05, T)                    # ek geniş-bant
        X[i] = s; y[i] = 1
    o = rng.permutation(N)
    return X[o].astype(F), y[o], fs


if __name__ == "__main__":
    X, y, fs = make_vibration(seed=0)
    print(f"sentetik titreşim: X={X.shape} fs={fs}  normal={int((y==0).sum())} "
          f"anomali={int((y==1).sum())}")
    # normal vs anomali spektral fark (doğrulama)
    Fn = np.abs(np.fft.rfft(X[y == 0], axis=1)).mean(0)
    Fa = np.abs(np.fft.rfft(X[y == 1], axis=1)).mean(0)
    hi = slice(len(Fn) // 4, None)                     # yüksek-frekans bandı (defekt)
    print(f"yüksek-bant enerji: normal={Fn[hi].mean():.2f}  anomali={Fa[hi].mean():.2f} "
          f"(anomali/normal={Fa[hi].mean()/Fn[hi].mean():.2f}×)")
