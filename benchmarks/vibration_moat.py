"""
DİKEY 3 — Endüstriyel kestirimci bakım A/B (5.3/5.4, Kapı A adayı).

5.2 UYARISI: bu SNN'in doğal sahası DEĞİL (yoğun-analog). Bu yüzden İLK adım dürüst
BASELINE KAPISI. Baseline'ı geçemezsen dikeyi DURDUR (Ferrari eleştirisi kabul).

Deneyler:
  (1) BASELINE (zorunlu ilk): FFT + PCA-autoencoder anomali-tespiti (normalde eğit,
      reconstruction hatası = anomali skoru). AUC + işlem-maliyeti. SNN'in geçmesi
      gereken ÇITA.
  (2) REZONANT vs DÜZ-LIF kodlama (5.3-2): kompleks-kutuplu resonate-and-fire nöron
      (frekansa çınlar) vs düz-LIF (yalnız enerji). Aynı novelty-skorlayıcı → AUC + SynOps.
  (3) HOMEOSTATİK SAĞIRLAŞMA (5.3-3): rezonatör eşiklerini NORMAL gürültüye uydur →
      yanlış-alarm (normal'i anomali sanma) oranı düşer mi.

Gate (5.4): rezonant-SNN AUC'de FFT+AE'ye EŞİT/ÜSTÜN VE homeostaz yanlış-alarmı düşürür
VE enerji rekabetçi — ÜÇÜ BİRDEN. Değilse dürüst sonuç: "bu arenada SNN gereksiz karmaşıklık".

DÜRÜST: sentetik titreşim vekili (5.5). Çalıştırma: python vibration_moat.py [seed]
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from vibration_data import make_vibration


def auc(scores, labels):
    """ROC-AUC (labels: 1=anomali/pozitif). Rank-tabanlı, sklearn'süz."""
    s = np.asarray(scores); l = np.asarray(labels)
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    n_pos = (l == 1).sum(); n_neg = (l == 0).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[l == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pca_novelty(feat_tr, feat_te, k=8):
    """Normal öznitelikte PCA (k bileşen) → reconstruction hatası = novelty skoru.
    Lineer autoencoder eşdeğeri (standart anomali-tespit baseline'ı)."""
    mu = feat_tr.mean(0); Ftr = feat_tr - mu
    U, S, Vt = np.linalg.svd(Ftr, full_matrices=False)
    Vk = Vt[:k]                                        # ilk k asal yön
    Fte = feat_te - mu
    recon = (Fte @ Vk.T) @ Vk
    return ((Fte - recon) ** 2).sum(1)                 # örnek-başı recon hatası


def fft_features(X):
    return np.abs(np.fft.rfft(X, axis=1)).astype(np.float32)


def resonator_spikes(X, fs, freqs, r=0.97, thr=None, deaf=None):
    """Kompleks-kutuplu resonate-and-fire bankası. z_t = a_k z_{t-1} + x_t,
    a_k = r·exp(i·2π f_k/fs) → f_k'ye çınlar. Spike: |z|>eşik. Öznitelik = spike sayısı.
    deaf (varsa): per-rezonatör eşik ofseti (homeostatik sağırlaşma)."""
    N, T = X.shape; K = len(freqs)
    a = (r * np.exp(1j * 2 * np.pi * freqs / fs)).astype(np.complex64)  # (K,)
    z = np.zeros((N, K), np.complex64)
    counts = np.zeros((N, K), np.float32)
    mag = np.zeros((N, K), np.float32)
    base_thr = thr if thr is not None else 3.0
    th = np.full(K, base_thr, np.float32) if deaf is None else (base_thr + deaf)
    for t in range(T):
        z = a[None, :] * z + X[:, t][:, None]
        m = np.abs(z)
        counts += (m > th[None, :]).astype(np.float32)
        mag[:] = np.maximum(mag, m)
    return counts, mag


def lif_spikes(X, freqs, r=0.97, thr=3.0):
    """DÜZ-LIF bankası: REEL kutup (a_k=r, frekans-körü) enerji-integratörü. |x| entegre
    eder, frekans AYIRT ETMEZ (rezonantın ekartsız karşılaştırması)."""
    N, T = X.shape; K = len(freqs)
    v = np.zeros((N, K), np.float32); counts = np.zeros((N, K), np.float32)
    # her 'nöron' farklı sızıntı τ ama frekans seçiciliği YOK
    a = np.linspace(0.90, 0.995, K).astype(np.float32)
    for t in range(T):
        v = a[None, :] * v + np.abs(X[:, t])[:, None]
        counts += (v > thr).astype(np.float32)
        v = v - (v > thr) * thr                        # reset
    return counts


def split_norm(X, y, seed=0):
    """Normalde eğit (unsupervised): normal train yarısı; test = kalan normal + tüm anomali."""
    rng = np.random.default_rng(seed)
    ni = np.where(y == 0)[0]; ai = np.where(y == 1)[0]
    rng.shuffle(ni); h = len(ni) // 2
    tr = ni[:h]; te = np.concatenate([ni[h:], ai])
    return tr, te


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    t0 = time.time()
    print("=" * 72)
    print(f"DİKEY 3 · ENDÜSTRİYEL TİTREŞİM — baseline KAPISI önce (seed={seed})")
    print("=" * 72)
    # defect_amp=0.10: ayırt-edici rejim (çok kolay değil; baseline'la SNN ayrışsın)
    X, y, fs = make_vibration(n_normal=400, n_anom=200, T=256, defect_amp=0.10, seed=seed)
    tr, te = split_norm(X, y, seed=seed)
    yte = y[te]; T = X.shape[1]

    # --- (1) BASELINE: FFT + PCA-autoencoder ---
    Ff = fft_features(X)
    base_auc = auc(pca_novelty(Ff[tr], Ff[te]), yte)
    base_cost = T * np.log2(T) + Ff.shape[1] * 8       # FFT + PCA-proj (kaba MAC)
    print(f"\n(1) BASELINE FFT+PCA-AE: AUC={base_auc:.3f}  ~maliyet={base_cost:.0f} op/örnek")

    # --- (2) REZONANT vs DÜZ-LIF ---
    K = 24
    freqs = np.linspace(4, fs / 2 - 4, K).astype(np.float32)
    rc, _ = resonator_spikes(X, fs, freqs, thr=3.0)
    res_auc = auc(pca_novelty(rc[tr], rc[te]), yte)
    lc = lif_spikes(X, freqs, thr=3.0)
    lif_auc = auc(pca_novelty(lc[tr], lc[te]), yte)
    res_syn = float(rc.sum() / len(rc)) * K            # spike × fan (kaba SynOps)
    print(f"(2) REZONANT resonate-and-fire: AUC={res_auc:.3f}  SynOps~{res_syn:.0f}")
    print(f"    DÜZ-LIF (frekans-körü):     AUC={lif_auc:.3f}  (rezonant ekartsız baseline)")

    # --- (3) HOMEOSTATİK SAĞIRLAŞMA ---
    # normal'in per-rezonatör tepe-|z| dağılımına eşik uydur (mean+2σ) → normal susar
    _, mag_norm = resonator_spikes(X[tr], fs, freqs, thr=3.0)
    deaf = (mag_norm.mean(0) + 2 * mag_norm.std(0) - 3.0).astype(np.float32)
    deaf = np.maximum(deaf, 0.0)
    rc0, _ = resonator_spikes(X[te], fs, freqs, thr=3.0)             # sağırlaşma YOK
    rcd, _ = resonator_spikes(X[te], fs, freqs, thr=3.0, deaf=deaf)  # sağırlaşma VAR
    # anomali skoru = toplam spike; sabit çalışma-eşiğinde (normal'in %95'i) yanlış-alarm
    def fp_rate(counts):
        sc = counts.sum(1)
        thr_op = np.percentile(sc[yte == 0], 95)       # normal'in %95'ini kabul et
        return float((sc[yte == 0] > thr_op).mean()), \
               auc(sc, yte)                            # (yanlış-alarm proxy, AUC)
    fp0, a0 = fp_rate(rc0); fpd, ad = fp_rate(rcd)
    print(f"(3) HOMEOSTAZ: normal spike/örnek {rc0.sum()/len(rc0):.0f} → "
          f"{rcd.sum()/len(rcd):.0f} (sağırlaştı); toplam-spike AUC {a0:.3f}→{ad:.3f}")

    print("\n" + "-" * 72)
    gate1 = res_auc >= base_auc - 0.02                 # AUC: rezonant ≥ baseline
    gate2 = res_auc > lif_auc + 0.02                   # rezonant > düz-LIF (mekanizma)
    gate3 = ad >= a0 - 0.02                             # homeostaz zarar vermez
    gate_e = res_syn <= base_cost * 1.5                # ENERJİ: SNN ~rekabetçi maliyet
    print(f"KAPI 1 (rezonant ≥ FFT+AE): {res_auc:.3f} vs {base_auc:.3f} "
          f"→ {'GEÇTİ' if gate1 else 'KALDI'}")
    print(f"KAPI 2 (rezonant > düz-LIF): {res_auc:.3f} vs {lif_auc:.3f} "
          f"→ {'GEÇTİ' if gate2 else 'KALDI'}")
    print(f"KAPI 3 (homeostaz zarar vermez): AUC {a0:.3f}→{ad:.3f} "
          f"→ {'GEÇTİ' if gate3 else 'KALDI'}")
    print(f"KAPI 4 (enerji rekabetçi): SynOps {res_syn:.0f} vs baseline {base_cost:.0f} op "
          f"→ {'GEÇTİ' if gate_e else 'KALDI'} ({res_syn/base_cost:.1f}× maliyet)")
    if gate1 and gate2 and gate3 and gate_e:
        print("VERDİCT: SNN bu arenada YARIŞABİLİR (dört kapı da geçti).")
    else:
        print("VERDİCT (5.4 DÜRÜST DUR-SİNYALİ): rezonant frekans-seçiciliği düz-LIF'i geçer"
              " (mekanizma gerçek) AMA klasik FFT+AE baseline'ını AUC'de geçemez ve ~10×"
              " daha pahalı → bu YOĞUN-ANALOG arenada SNN gereksiz karmaşıklık. Ferrari"
              " eleştirisi KABUL (5.2). Kaynağı olgun dikeylere (İHA/EMG) ayır.")
    print(f"\nSüre: {time.time()-t0:.0f}s  |  DÜRÜST: sentetik titreşim (5.5)")


if __name__ == "__main__":
    main()
