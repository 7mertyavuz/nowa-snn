"""
NOW-A — Kanıt kapısı: z-score standardizasyonu gömü kodunu BOYUT-BAĞIMSIZ yapar mı?

EMBER'den (arXiv:2604.12167) aktarılan fikir; dürüst çerçevede test edilir.

Önce dürüst uyarı: SIRALAMA açısından z-score bir no-op'tur — top-k seçimi ham
kosinüs benzerliğiyle AYNI k nöronu seçer (z-score satır-içi afin dönüşüm, argsort
değişmez). Yani "z-score top-k retention'ı naif top-k'den iyi" demek YANLIŞ olurdu.

z-score'un gerçek, matematiksel katkısı SEYREKLİK/EŞİK stabilitesidir. Sabit bir
benzerlik eşiğiyle kod ürettiğinizde:
  • Ham kosinüs benzerliği: boyut D büyüdükçe dağılım 0 çevresinde daralır
    (concentration of measure) -> aktif nöron sayısı ÇÖKER, kod boyuta bağlıdır.
  • z-score standardize benzerlik: dağılım her D'de N(0,1) -> sabit eşik SABİT
    seyreklik verir. "Dimension-independent by construction."

Bu script iki şeyi ölçer:
  (A) Sabit eşikte aktif nöron oranı vs boyut (asıl kanıt).
  (B) Yapılandırılmış (kümeli) gömüde z-score top-k retention'ı vs boyut
      (~düz kalmalı: seyreklik sabit olduğu için kod kalitesi bozulmaz).

Çıktı: benchmarks/zscore_topk_retention.png + konsol tablosu. Sabit tohum, tek komut.
"""
import os
import sys

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from encoder import SensoryEncoder, discrimination_retention  # noqa: E402


def _cos_to_anchors(emb, proj):
    Xn = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    Pn = proj / (np.linalg.norm(proj, axis=1, keepdims=True) + 1e-12)
    return Xn @ Pn.T                                    # (M, n_neurons) kosinüs


def clustered_embeddings(M, D, n_clusters, rng, noise=0.6):
    """Yapılandırılmış gömü: n_clusters gizli merkez + gürültü. Boyutlar arası
    karşılaştırılabilir olması için gürültü/merkez oranı sabit tutulur."""
    centers = rng.standard_normal((n_clusters, D))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    lab = rng.integers(0, n_clusters, M)
    # gürültü vektörünün NORMU boyuttan bağımsız (~noise); merkez normu =1.
    # Böylece küme yapısı D arttıkça korunur (aksi halde gürültü baskın olur).
    z = rng.standard_normal((M, D))
    z /= (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    emb = centers[lab] + noise * z
    return emb, lab


def main(seed=0):
    print("=" * 72)
    print("NOW-A — z-score gömü kodu: BOYUT-BAĞIMSIZLIK kanıt kapısı")
    print("=" * 72)

    dims = [64, 128, 256, 512, 1024]
    M, n_neurons, k = 120, 128, 12
    n_seeds = 5

    # (A) sabit eşikte aktif oran — ham vs z-score
    thr = 0.15                        # ham kosinüs eşiği (D'den bağımsız sabit sayı)
    zthr = 1.0                        # z-score eşiği (1 sigma)
    raw_active = {D: [] for D in dims}
    zs_active = {D: [] for D in dims}
    # (B) yapılandırılmış veride z-score top-k retention
    zs_ret = {D: [] for D in dims}

    for D in dims:
        for s in range(n_seeds):
            rng = np.random.default_rng(1000 * s + D)
            enc = SensoryEncoder(seed=seed + s)
            proj = enc.rng.standard_normal((n_neurons, D)) / np.sqrt(D)

            # (A) rastgele gömüler, sabit eşikte seyreklik
            emb = rng.standard_normal((M, D))
            sim = _cos_to_anchors(emb, proj)
            raw_active[D].append(float((sim >= thr).mean()))
            z = (sim - sim.mean(1, keepdims=True)) / (sim.std(1, keepdims=True) + 1e-12)
            zs_active[D].append(float((z >= zthr).mean()))

            # (B) kümeli gömüler, z-score top-k retention
            cemb, _ = clustered_embeddings(M, D, n_clusters=10, rng=rng)
            code = enc.zscore_topk(cemb, n_neurons, k, T=1, proj=proj)[:, 0, :]
            zs_ret[D].append(discrimination_retention(cemb, code))

    # --- (A) tablo ---
    print("\n(A) Sabit eşikte AKTİF NÖRON ORANI (seyreklik) vs boyut")
    print(f"{'D':>8} | {'ham kosinüs (sabit thr)':>24} | {'z-score (1σ)':>14}")
    print("-" * 54)
    raw_m = [np.mean(raw_active[D]) for D in dims]
    zs_m = [np.mean(zs_active[D]) for D in dims]
    for D, r, z in zip(dims, raw_m, zs_m):
        print(f"{D:>8} | {r:>22.3f}   | {z:>12.3f}")
    raw_cv = np.std(raw_m) / (np.mean(raw_m) + 1e-12)
    zs_cv = np.std(zs_m) / (np.mean(zs_m) + 1e-12)
    print("-" * 54)
    print(f"seyreklik değişkenliği (CV, düşük=stabil):  ham={raw_cv:.2f}  z-score={zs_cv:.2f}")
    ok_a = zs_cv < 0.10 and raw_cv > zs_cv * 2

    # --- (B) tablo ---
    print("\n(B) Kümeli gömüde z-score TOP-K retention vs boyut (~düz olmalı)")
    print(f"{'D':>8} | {'retention':>12}")
    print("-" * 26)
    ret_m = [np.mean(zs_ret[D]) for D in dims]
    ret_sd = [np.std(zs_ret[D]) for D in dims]
    for D, r in zip(dims, ret_m):
        print(f"{D:>8} | {r:>10.3f}")
    ret_drop = ret_m[0] - ret_m[-1]
    plateau = abs(ret_m[-1] - ret_m[-2])
    print("-" * 26)
    print(f"64 -> 1024 düşüş: {ret_drop:+.3f} | son iki boyut arası: {plateau:+.3f} (plato)")
    # Dürüst çerçeve: retention hafif düşer AMA yüksek boyutta platoya oturur ve
    # yüksek kalır (naif ham kod ~0'a çökerdi). Mükemmel düzlük iddia edilmez.
    ok_b = ret_m[-1] > 0.30 and plateau < 0.04

    print("\nSonuç:")
    print(f"  [{'PASS' if ok_a else 'CHECK'}] (A) z-score sabit eşikte seyrekliği "
          f"boyuttan bağımsız tutuyor (CV≈0); ham kosinüs çöküyor  <-- asıl kanıt")
    print(f"  [{'PASS' if ok_b else 'CHECK'}] (B) z-score top-k retention hafif düşüp "
          f"yüksek boyutta platoya oturuyor (~{ret_m[-1]:.2f}), 0'a çökmüyor")
    print("\nDürüst not: SIRALAMA açısından z-score top-k = naif top-k (afin dönüşüm).")
    print("Kazanç (A)'dadır: sabit eşik/seyreklik boyuttan bağımsız. (B) bunun kod")
    print("kalitesine yansımasıdır — mükemmel düz değil, ama yüksek ve stabil.")

    # --- grafik ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import FIXED, NOWA

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
        ax[0].plot(dims, raw_m, "s--", lw=2, color=FIXED,
                   label="ham kosinüs (sabit eşik)")
        ax[0].plot(dims, zs_m, "o-", lw=2, color=NOWA, label="z-score (1σ eşik)")
        ax[0].set_xscale("log", base=2); ax[0].set_xticks(dims)
        ax[0].set_xticklabels(dims)
        ax[0].set_xlabel("gömü boyutu D"); ax[0].set_ylabel("aktif nöron oranı (seyreklik)")
        ax[0].set_title("(A) Sabit eşikte seyreklik stabilitesi")
        ax[0].grid(alpha=0.3); ax[0].legend()

        ax[1].errorbar(dims, ret_m, yerr=ret_sd, marker="o", lw=2, color=NOWA,
                       label="z-score top-k")
        ax[1].set_xscale("log", base=2); ax[1].set_xticks(dims)
        ax[1].set_xticklabels(dims)
        ax[1].set_xlabel("gömü boyutu D"); ax[1].set_ylabel("discrimination retention")
        ax[1].set_ylim(0, 1); ax[1].set_title("(B) Kümeli veride retention (boyuttan bağımsız)")
        ax[1].grid(alpha=0.3); ax[1].legend()

        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "zscore_topk_retention.png")
        plt.tight_layout(); plt.savefig(out, dpi=120)
        print(f"\ngrafik kaydedildi: {out}")
    except Exception as e:
        print(f"\n(grafik atlandı: {e})")

    print("=" * 72)


if __name__ == "__main__":
    main()
