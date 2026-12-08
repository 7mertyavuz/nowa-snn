"""
DİKEY 2 — Protez EMG: sentetik EMG + OTURUM-ARASI DRIFT üreteci (4.4-1/2).

DÜRÜST NOT: GERÇEK Ninapro DEĞİL (halka açık HD-sEMG; sandbox'ta indirilemez). Bu, EMG'nin
ürün-kritik iki zorluğunu izole eden sentetik vekildir: (1) jest = zamansal kas-aktivasyon
deseni, (2) OTURUM-ARASI DRIFT — terleme/yorgunluk/elektrot-kayması ile aynı jest gün-içinde
KAYAR (Coapt/Ottobock'un periyodik yeniden-kalibrasyon derdi). Pipeline ScaledSNN/spiking_ssm2
arayüzüne bağlı → gerçek Ninapro `.mat` gelince aynı `(N,T,n_elec)` tensörle drop-in çalışır.

Jest modeli: her jest = sabit per-elektrot aktivasyon vektörü (kas sinerjisi) × zamansal
zarf (ramp-up → hold → ramp-down). Sınıf = hangi sinerji. rest sınıfı ~sıfır aktivasyon.

Drift (oturum s): per-elektrot GAIN (lognormal, terleme/empedans), OFFSET (baseline kayma),
ve küçük sinerji-rotasyonu (elektrot kayması → kanallar karışır). Oturum 0 = kalibrasyon;
sonraki oturumlar giderek kayar → "session-to-session holdout" (SHD'deki konuşmacı-holdout'un
EMG karşılığı; genelleme çöküşü riski buradadır — erken test 4.4-2).
"""
import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

F = np.float32

GESTURES = ["rest", "grip", "open", "point", "pinch", "wave"]


def _synergies(n_gestures, n_elec, rng):
    """Her jest için sabit per-elektrot kas-aktivasyon vektörü (sinerji). rest≈0."""
    S = np.zeros((n_gestures, n_elec), F)
    for g in range(n_gestures):
        if g == 0:                                     # rest
            continue
        # 2-3 elektrotta yoğunlaşan seyrek sinerji
        k = rng.integers(2, 4)
        idx = rng.choice(n_elec, k, replace=False)
        S[g, idx] = rng.uniform(0.6, 1.0, k)
    return S


def _envelope(T, rng):
    """ramp-up → hold → ramp-down zamansal zarf (kas kasılma profili)."""
    up = rng.integers(2, 5); hold = rng.integers(T // 3, T // 2)
    e = np.zeros(T, F)
    e[:up] = np.linspace(0, 1, up)
    e[up:up + hold] = 1.0
    dn = T - up - hold
    if dn > 0:
        e[up + hold:] = np.linspace(1, 0, dn)
    return e


def make_emg_sessions(n_gestures=6, n_elec=8, T=24, per_class=120, n_sessions=4,
                      drift=0.6, noise=0.08, seed=0):
    """n_sessions oturum döndürür: [(X_s, y_s)], X:(N,T,n_elec). Sinerjiler oturumlar
    arası SABİT (aynı el), drift oturuma özgü elektrot dönüşümüyle uygulanır."""
    rng = np.random.default_rng(seed)
    syn = _synergies(n_gestures, n_elec, rng)
    sessions = []
    for s in range(n_sessions):
        # oturum-drift dönüşümü (s büyüdükçe artar)
        d = drift * s / max(1, n_sessions - 1)
        gain = np.exp(rng.normal(0, 0.4 * d, n_elec)).astype(F)     # empedans/terleme
        offset = rng.normal(0, 0.15 * d, n_elec).astype(F)          # baseline kayma
        # elektrot-kayması → sinerji karışması (küçük rastgele karışım matrisi)
        M = np.eye(n_elec, dtype=F) + rng.normal(0, 0.15 * d, (n_elec, n_elec)).astype(F)
        N = n_gestures * per_class
        X = np.zeros((N, T, n_elec), F); y = np.zeros(N, np.int64); idx = 0
        for g in range(n_gestures):
            for _ in range(per_class):
                env = _envelope(T, rng)
                base = np.outer(env, syn[g])                        # (T,n_elec)
                base = base @ M.T                                   # elektrot karışması
                base = base * gain + offset                         # gain+offset drift
                base = base + rng.normal(0, noise, (T, n_elec))     # sEMG gürültüsü
                X[idx] = np.maximum(base, 0.0).astype(F)            # rektifiye zarf
                y[idx] = g; idx += 1
        o = rng.permutation(N)
        sessions.append((X[o], y[o]))
    return sessions, syn


# ---- ters-SNN somatosensör kod-çözücü için: kuvvet → uyarım deseni hedefi ----
def make_force_stim(n_samples=2000, n_force=4, n_stim=16, T=20, seed=0):
    """4.4-4 · ters-SNN hedefi: dokunma/kuvvet-sensörü (n_force kanal) → somatosensör
    UYARIM deseni (n_stim elektrot spike deseni). Kuvvet zamanla değişen düzgün sinyal;
    uyarım = kuvvetin sabit (rastgele ama sabit) kodlama matrisiyle spike-oranı eşlemesi.
    Ters-SNN bu eşlemeyi (ileri e-prop'un simetriği) öğrenmeli — kodlama sadakati ölçülür."""
    rng = np.random.default_rng(seed)
    # düzgün kuvvet sinyalleri (birkaç sinüs bileşeni)
    t = np.linspace(0, 1, T)
    Xf = np.zeros((n_samples, T, n_force), F)
    for i in range(n_samples):
        for c in range(n_force):
            a = rng.uniform(0.2, 1.0); f = rng.uniform(1, 4); ph = rng.uniform(0, 2 * np.pi)
            Xf[i, :, c] = np.maximum(a * np.sin(2 * np.pi * f * t + ph), 0.0)
    # sabit kodlama matrisi force→stim oranı
    Wcode = rng.uniform(0, 1, (n_force, n_stim)).astype(F)
    rate = np.einsum("itc,cs->its", Xf, Wcode)                     # (N,T,n_stim) hedef oran
    rate = rate / (rate.max() + 1e-6)
    return Xf, rate, Wcode


if __name__ == "__main__":
    sess, syn = make_emg_sessions(seed=0)
    print(f"EMG oturumlar: {len(sess)} oturum, jestler={GESTURES}")
    for s, (X, y) in enumerate(sess):
        # oturum-0 sinerjisine göre ortalama sapma (drift büyüklüğü)
        print(f"  oturum {s}: X={X.shape}  ort|X|={np.abs(X).mean():.3f}  "
              f"sınıf-dengesi={np.bincount(y).tolist()}")
    Xf, rate, W = make_force_stim(n_samples=4)
    print(f"ters-SNN hedefi: force={Xf.shape} → stim-rate={rate.shape}")
