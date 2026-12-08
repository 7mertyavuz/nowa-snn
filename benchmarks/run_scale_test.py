"""
Görev 1 — ÇOK-GÖREV ÖLÇEK: 10/20/50 bölge.

E2 ürün iddiası: "kaç görev/sınıf geleceği önceden bilinmiyor." Şimdiye 5 görev ölçüldü.
Soru: routing kalitesi, bellek ve gecikme 10/20/50 bölgeye çıkınca nasıl davranıyor?
- Routing acc/AUC bölge sayısıyla bozuluyor mu? (global-max familiarite daha çok bölge
  üstünden alınır → yanlış bölge kazanma şansı artar → beklenen düşüş)
- Bellek lineer mi? (her bölge kendi _Xtr + okuyucu + prototiplerini tutar)
- Gecikme lineer mi? (familiarity tüm bölgeler üstünde skor hesaplar)

DÜRÜST NOT — MNIST ÖLÇEKLENEMİYOR: MNIST'te yalnız 10 farklı sınıf var; 50 bölge = 100
sınıf İMKANSIZ (doc'un Task-1 varsayımı hatalı). Onun yerine ROUTING'in ölçek davranışını
izole eden ÖLÇEKLENEBİLİR sentetik girdi-dağılımı (K Gauss-küme, ayarlı örtüşme) kullanılır.
input_ncm/bneck_in/hybrid router'ları girdi-uzayında çalışır → SNN eğitim kalitesinden
bağımsız; bu yüzden SNN epoch'ları minimal (ölçüm routing'in kendisi).

Çalıştır: python run_scale_test.py [10 20 50]   # bölge sayıları
"""
import os
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from region_snn import RegionSNN

F = np.float32


def make_scalable(n_known_cls, n_unknown_cls, D=96, per_class=160, test_per=60,
                  sep=1.0, noise=0.85, seed=0):
    """K=n_known+n_unknown Gauss-küme sınıfı, D boyut, ayarlı örtüşme (noise). Girdi [0,1]
    (latency_encode uyumlu). Bilinen sınıflar 0..n_known-1, bilinmeyen sonrakiler."""
    rng = np.random.default_rng(seed)
    K = n_known_cls + n_unknown_cls
    centers = rng.normal(0, sep, (K, D)).astype(F)

    def make(n_per):
        y = np.repeat(np.arange(K), n_per)
        X = centers[y] + noise * rng.normal(0, 1, (len(y), D)).astype(F)
        return X.astype(F), y.astype(np.int64)

    Xtr, ytr = make(per_class); Xte, yte = make(test_per)
    lo, hi = Xtr.min(), Xtr.max()
    Xtr = np.clip((Xtr - lo) / (hi - lo + 1e-6), 0, 1).astype(F)
    Xte = np.clip((Xte - lo) / (hi - lo + 1e-6), 0, 1).astype(F)
    return Xtr, ytr, Xte, yte, K


def region_memory_bytes(net):
    """Router'ın bölge-başı sakladığı istatistiklerin toplam baytı (en büyük: _Xtr)."""
    tot = 0; xtr = 0
    for reg in net.regions:
        for k in ("Wo", "cent", "in_cent", "bi_P", "bi_mu", "bi_csd", "_Xtr"):
            v = reg.get(k)
            if isinstance(v, np.ndarray):
                tot += v.nbytes
                if k == "_Xtr":
                    xtr += v.nbytes
    return tot, xtr


def _auc(pos, neg):
    pos = np.asarray(pos, np.float64); neg = np.asarray(neg, np.float64)
    allv = np.concatenate([pos, neg]); order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    n = len(pos)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(neg)))


def run_one(n_regions, seed, routers, per_class=160):
    """n_regions bölge (2 sınıf/bölge) eğit + 2 bilinmeyen sınıf tut. Döndürür: metrikler.
    D=48/noise=2.0: ayırt-edici örtüşme rejimi (10-bölge yüksek ama doygun değil → ölçek
    düşüşü görünür; kolay rejimde hepsi 1.0 olurdu → ölçek etkisi gizlenirdi)."""
    n_known = 2 * n_regions
    Xtr, ytr, Xte, yte, K = make_scalable(n_known, 2, D=48, noise=2.0,
                                          per_class=per_class, seed=seed)
    net = RegionSNN(Xtr.shape[1], K, capacity=16 * n_regions, seed=seed,
                    lr=5e-3, w_in_gain=5.0, t_steps=20)
    rng = np.random.default_rng(seed)
    cert = True
    for ti in range(n_regions):
        cls = [2 * ti, 2 * ti + 1]
        idx = np.where(np.isin(ytr, cls))[0]
        X, y = Xtr[idx], ytr[idx]
        r = net.grow_region(cls, k=16)
        snap = net.snapshot_regions_upto(r)
        # SNN eğitimi minimal (routing girdi-uzayında; kaliteden bağımsız)
        net.train_region(r, X, y, epochs=1, batch=100, read_epochs=1)
        post = net.snapshot_regions_upto(r)
        cert = cert and np.array_equal(snap["hidden"], post["hidden"]) and \
            all(np.array_equal(a, b) for a, b in zip(snap["readouts"], post["readouts"]))
    known_cls = list(range(n_known))
    unk_cls = [n_known, n_known + 1]
    kn = np.isin(yte, known_cls); un = np.isin(yte, unk_cls)
    Xk, yk = Xte[kn], yte[kn]
    res = {}
    for rt in routers:
        acc = net.accuracy(Xk, yk, router=rt)
        fam_k = net.familiarity(Xte[kn], router=rt)
        fam_u = net.familiarity(Xte[un], router=rt)
        res[rt] = (acc, _auc(fam_k, fam_u))
    # gecikme: familiarity örnek-başı süresi (input_ncm)
    t0 = time.time(); net.familiarity(Xk, router="input_ncm"); lat = (time.time() - t0) / len(Xk)
    mem, xtr = region_memory_bytes(net)
    return res, cert, mem, xtr, lat, len(Xk)


def main():
    # SCALE_SEEDS ile seed sayısı ayarlı (varsayılan 3 = hızlı gate; istatistik için 6+ öner)
    seeds = list(range(int(os.environ.get("SCALE_SEEDS", "3"))))
    region_counts = [int(a) for a in sys.argv[1:] if a.isdigit()] or [10, 20, 50]
    per_seed = {}  # nr -> (seed_acc, seed_auc) router-başı seed listeleri (istatistik için)
    routers = ["input_ncm", "bneck_in", "hybrid", "hybrid_adaptive"]
    print("=" * 78)
    print(f"GÖREV 1 · ÇOK-GÖREV ÖLÇEK — {region_counts} bölge (2 sınıf/bölge), 3 seed")
    print("DÜRÜST: ölçeklenebilir sentetik girdi (MNIST 100 sınıf veremez)")
    print("=" * 78)
    agg = {}
    for nr in region_counts:
        rows = [run_one(nr, s, routers) for s in seeds]
        certs = all(r[1] for r in rows)
        mem = np.mean([r[2] for r in rows]); xtr = np.mean([r[3] for r in rows])
        lat = np.mean([r[4] for r in rows]) * 1e6  # µs/örnek
        accs = {rt: np.mean([r[0][rt][0] for r in rows]) for rt in routers}
        aucs = {rt: np.mean([r[0][rt][1] for r in rows]) for rt in routers}
        per_seed[nr] = ({rt: [r[0][rt][0] for r in rows] for rt in routers},
                        {rt: [r[0][rt][1] for r in rows] for rt in routers})
        agg[nr] = (accs, aucs, mem, xtr, lat, certs)
        print(f"\n--- {nr} bölge ({2*nr} bilinen sınıf) --- sertifika={'✓' if certs else '✗'}")
        print(f"  {'router':16s}{'KAPALI-acc':>12s}{'AÇIK-AUC':>10s}")
        for rt in routers:
            print(f"  {rt:16s}{accs[rt]:>12.3f}{aucs[rt]:>10.3f}")
        print(f"  bellek={mem/1e6:.2f} MB (_Xtr={xtr/1e6:.2f} MB)  "
              f"gecikme={lat:.1f} µs/örnek")

    print("\n" + "=" * 78)
    print("ÖLÇEK EĞİLİMİ (input_ncm / hybrid_adaptive; bellek; gecikme):")
    base = region_counts[0]
    for nr in region_counts:
        a_in = agg[nr][0]["input_ncm"]; a_hy = agg[nr][0]["hybrid_adaptive"]
        au_in = agg[nr][1]["input_ncm"]
        mem = agg[nr][2] / 1e6; lat = agg[nr][4]
        rmem = mem / (agg[base][2] / 1e6); rlat = lat / agg[base][4]; rreg = nr / base
        print(f"  {nr:>3} bölge: acc(in)={a_in:.3f} acc(adapt)={a_hy:.3f} auc(in)={au_in:.3f}"
              f" | bellek={mem:.1f}MB ({rmem:.1f}× vs {base}) gecikme={lat:.0f}µs ({rlat:.1f}×)"
              f" | bölge-oranı {rreg:.0f}×")
    print("Lineerlik: bellek/gecikme oranı ≈ bölge-oranı ise LİNEER (beklenen).")

    # --- İSTATİSTİK: en-zor ölçekte bootstrap CI + eşleşmiş anlamlılık (panel için) ---
    try:
        import stats as st
        nr = region_counts[-1]
        sa, _sau = per_seed[nr]
        print("\n" + "=" * 78)
        print(f"İSTATİSTİK ({nr} bölge = {2*nr} sınıf, {len(seeds)} seed) — kapalı-acc:")
        print("  Bootstrap %95 CI (router başına):")
        for rt in routers:
            p, lo, hi = st.bootstrap_ci(sa[rt])
            print(f"    {rt:16s} {st.fmt_ci(p, lo, hi)}")
        # İddia: input_ncm EN DAYANIKLI router → en yakın rakip hybrid'e karşı eşleşmiş
        diff = st.paired_bootstrap_diff(sa["input_ncm"], sa["hybrid"])
        wil = st.wilcoxon_signed_rank(sa["input_ncm"], sa["hybrid"])
        zero = "0 dışı ✓" if diff["excludes_zero"] else "0 içeriyor"
        print(f"  Eşleşmiş (input_ncm − hybrid): Δ={diff['mean_diff']:.3f} "
              f"CI[{diff['ci_lo']:.3f}, {diff['ci_hi']:.3f}] ({zero}); "
              f"Wilcoxon p={wil['p_two_sided']:.4f} "
              f"(n={wil['n_effective']}, ulaşılabilir min p={wil['min_two_sided_p']:.4f})")
        if len(seeds) < 6:
            print("  NOT: n<6 → Wilcoxon iki-yönlü p<0.05'e ULAŞAMAZ (güç sınırı); "
                  "kesin p için SCALE_SEEDS=6+ koş, kanıt = eşleşmiş-bootstrap CI.")
    except Exception as e:
        print(f"  (istatistik atlandı: {e})")

    # --- GATE: değişmez doğrulama (reproduce.py PASS/FAIL için) ---
    # Deterministik (seed'li rng) → eşikler sabit marjlı; gözlenen en-zor nokta 50 bölge
    # (input_ncm acc 0.741, açık-AUC 0.630, bellek 5.0× vs 5× bölge).
    fails = []
    for nr in region_counts:
        accs, aucs, mem, xtr, lat, certs = agg[nr]
        if not certs:
            fails.append(f"{nr} bölge: yerellik sertifikası ✗ (bit-izolasyon kırıldı)")
        if accs["input_ncm"] <= 0.5:
            fails.append(f"{nr} bölge: input_ncm kapalı-acc {accs['input_ncm']:.3f} ≤ 0.5")
        if aucs["input_ncm"] < 0.55:
            fails.append(f"{nr} bölge: input_ncm açık-AUC {aucs['input_ncm']:.3f} < 0.55 (şans)")
    if len(region_counts) >= 2:
        lo, hi = region_counts[0], region_counts[-1]
        rmem = agg[hi][2] / max(agg[lo][2], 1); rreg = hi / lo
        if not (0.6 * rreg <= rmem <= 1.4 * rreg):
            fails.append(f"bellek ~lineer değil: {rmem:.2f}× vs bölge {rreg:.0f}× (±%40 dışı)")
    if fails:
        print("\nGATE ✗:")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print("\nGATE ✓: sertifika tüm ölçeklerde, input_ncm routing şans-üstü, bellek ~lineer.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import ACCENT, BASELINE, MUTED
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for rt in routers:
            ax[0].plot(region_counts, [agg[nr][0][rt] for nr in region_counts], "-o", label=rt)
        ax[0].set_xlabel("bölge sayısı"); ax[0].set_ylabel("kapalı-küme routing acc")
        ax[0].set_title("Routing acc bölge sayısıyla düşüyor"); ax[0].legend(fontsize=8)
        ax[0].axhline(0.05, ls="--", color=MUTED)
        mm = [agg[nr][2] / 1e6 for nr in region_counts]
        ll = [agg[nr][4] for nr in region_counts]
        ax[1].plot(region_counts, mm, "-o", color=BASELINE, label="bellek (MB)")
        ax2 = ax[1].twinx(); ax2.plot(region_counts, ll, "-s", color=ACCENT, label="gecikme (µs)")
        ax[1].set_xlabel("bölge sayısı"); ax[1].set_ylabel("bellek (MB)", color=BASELINE)
        ax2.set_ylabel("gecikme (µs/örnek)", color=ACCENT)
        ax[1].set_title("Bellek & gecikme ≈ LİNEER")
        plt.tight_layout(); plt.savefig("scale_curve.png", dpi=110)
        print("  grafik: scale_curve.png")
    except Exception as e:
        print(f"  (grafik atlandı: {e})")


if __name__ == "__main__":
    main()
