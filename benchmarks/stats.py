"""
Panel-güvenli istatistik yardımcıları — SAF NumPy (scipy YOK).

Neden bu dosya: NOW-A sonuçları şimdiye `mean ± std`, n=2-3 seed ile raporlandı. Bir
panel/hakem "varyans ve anlamlılık" ister:
  * bootstrap %95 güven aralığı (küçük n'de bile dürüst belirsizlik bandı),
  * eşleşmiş fark için bootstrap CI (aynı seed'de A vs B; seed-varyansını iptal eder),
  * Wilcoxon işaretli-sıra testi (dağılım-bağımsız eşleşmiş anlamlılık; küçük n'de TAM
    permütasyon dağılımı — normal-yaklaşım değil → n=5 gibi küçük örneklemde geçerli),
  * Mann-Whitney U (eşleşmemiş iki grup).

Determinizm: bootstrap bir seed alır (varsayılan 0) → aynı girdi = aynı CI. scipy bağımlılığı
yok (memory: minimal-bağımlılık + çapraz-platform). Windows konsolu için _console_utf8 guard.

DÜRÜST UYARI (panelde söyle): Wilcoxon işaretli-sıra n=5 eşleşmiş çiftte iki-yönlü minimum
p ≈ 0.0625'tir — yani n=5 ile p<0.05 İMKANSIZ. n=5'te tercih edilen kanıt eşleşmiş-bootstrap
CI'nin 0'ı içermemesidir; kesin p<0.05 için n≥6 eşleşmiş gözlem gerekir. Fonksiyonlar bunu
`min_two_sided_p` alanında açıkça döndürür.
"""
import _console_utf8  # noqa: F401

import numpy as np


def bootstrap_ci(x, n_boot=10000, alpha=0.05, seed=0, stat=np.mean):
    """x örnekleminin `stat` istatistiği için yüzdelik bootstrap %(1-alpha) CI'si.

    Döndürür: (nokta_tahmin, lo, hi). Küçük n'de bile dürüst belirsizlik bandı verir
    (parametrik varsayım yok). Deterministik (seed'li)."""
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return (float("nan"), float("nan"), float("nan"))
    point = float(stat(x))
    if len(x) == 1:
        return (point, point, point)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boot = np.array([stat(x[i]) for i in idx], np.float64)
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return (point, lo, hi)


def paired_bootstrap_diff(a, b, n_boot=10000, alpha=0.05, seed=0):
    """Eşleşmiş fark d_i = a_i - b_i için bootstrap CI (aynı seed'de A vs B).

    Eşleşme seed-varyansını iptal ettiği için A>B iddiası için `mean±std`'den ÇOK daha
    güçlü. CI 0'ı içermiyorsa fark bootstrap-anlamlı. Döndürür: dict."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    assert len(a) == len(b), "eşleşmiş test için a ve b aynı uzunlukta olmalı"
    d = a - b
    point, lo, hi = bootstrap_ci(d, n_boot=n_boot, alpha=alpha, seed=seed)
    return {"mean_diff": point, "ci_lo": lo, "ci_hi": hi,
            "excludes_zero": (lo > 0) or (hi < 0), "n": len(d)}


def wilcoxon_signed_rank(a, b, zero_method="wilcox"):
    """Eşleşmiş Wilcoxon işaretli-sıra testi, KÜÇÜK n için TAM permütasyon dağılımı.

    n_etkin ≤ 20 iken 2^n işaret desenini sayarak kesin iki-yönlü p verir (normal-yaklaşım
    DEĞİL → n=5 gibi küçük örneklemde geçerli). Sıfır farklar 'wilcox' ile atılır. Bağlar
    ortalama-sıra ile ele alınır (kesin null bu sıralar üstünde permütasyondan hesaplanır).

    Döndürür: dict(W_plus, p_two_sided, n_effective, min_two_sided_p, exact).
    `min_two_sided_p` = bu n_etkin ile ulaşılabilir en küçük iki-yönlü p (güç sınırı)."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    assert len(a) == len(b)
    d = a - b
    if zero_method == "wilcox":
        d = d[d != 0]
    n = len(d)
    if n == 0:
        return {"W_plus": float("nan"), "p_two_sided": 1.0, "n_effective": 0,
                "min_two_sided_p": 1.0, "exact": True}
    # mutlak farkların ortalama-sıraları (bağ-güvenli)
    order = np.argsort(np.abs(d), kind="mergesort")
    absd = np.abs(d)[order]
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and absd[j + 1] == absd[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0  # ortalama sıra (1-tabanlı)
        i = j + 1
    signs = np.sign(d[order])
    W_plus = float(ranks[signs > 0].sum())
    exact = n <= 20
    if exact:
        # 2^n işaret deseni üstünde W+ null dağılımı (her sıra +/- eşit-olası)
        total = ranks.sum()
        # enumerate via bit tricks: for each subset, W+ = ranks[subset].sum()
        wvals = np.zeros(1)
        for r in ranks:
            wvals = np.concatenate([wvals, wvals + r])  # katlayarak tüm alt-küme toplamları
        # wvals şimdi 2^n alt-küme toplamı içerir (W+ olası değerleri)
        mean_w = total / 2.0
        obs_dev = abs(W_plus - mean_w)
        p = float(np.mean(np.abs(wvals - mean_w) >= obs_dev - 1e-9))
        # ulaşılabilir min iki-yönlü p = 2 uç (hepsi + veya hepsi -) / 2^n
        min_p = float(2.0 / (2 ** n))
    else:
        # normal yaklaşım (büyük n)
        mean_w = n * (n + 1) / 4.0
        var_w = n * (n + 1) * (2 * n + 1) / 24.0
        z = (W_plus - mean_w) / np.sqrt(var_w)
        p = float(2.0 * 0.5 * (1 - _erf(abs(z) / np.sqrt(2))))
        min_p = 0.0
    return {"W_plus": W_plus, "p_two_sided": min(p, 1.0), "n_effective": n,
            "min_two_sided_p": min_p, "exact": exact}


def sign_flip_permutation(a, b, n_perm=20000, seed=0):
    """Eşleşmiş ORTALAMA farkın işaret-çevirme permütasyon testi (T5).

    🔑 NEDEN VAR — bu, `paired_bootstrap_diff`'in EŞLEŞEN hipotez testidir.
    Bootstrap CI, eşleşmiş farkın **ortalaması** üzerinde kurulur; onun null
    dağılımı, eşleşmiş tasarımın değişim-simetrisi altında her d_i'nin işaretini
    bağımsız çevirmekle elde edilir. `wilcoxon_signed_rank` ise **sıralar**
    üzerinde çalışır — farklı bir istatistik, farklı bir test ailesi.

    ⚠ İkisinin farklı sonuç vermesi bir ÇELİŞKİ DEĞİLDİR. Wilcoxon büyüklüğü
    atıp yalnız sırayı kullanır; etki **tutarlılıktan** değil **büyüklükten**
    geliyorsa (az sayıda büyük fark + çok sayıda küçük ters fark) sıra-tabanlı
    test daha az güçlüdür. Bu depoda gerçek bir vakada ölçüldü (R2 `act − mag`,
    n=12): CI [−0.080, −0.010] 0-dışı · işaret-çevirme p = **0.0376** ·
    Wilcoxon p = **0.0522** · işaret testi p = 0.1460. Aynı veri, üç farklı
    soru. "CI ↔ p çelişkisi" diye etiketlenen şey bir PROSEDÜR KARIŞIMIydı.

    n ≤ 20'de 2^n işaret deseni TAM sayılır (Monte Carlo değil); üstünde
    `n_perm` rastgele desen kullanılır. Sıfır farklar atılmaz — ortalama
    istatistiğinde sıfırlar bilgi taşır (Wilcoxon'ın 'wilcox' kuralından farkı).

    Döndürür: dict(p_two_sided, n, exact, min_two_sided_p, observed).
    `min_two_sided_p` = bu n ile ulaşılabilir en küçük iki-yönlü p (2/2^n)."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    assert len(a) == len(b), "eşleşmiş test için a ve b aynı uzunlukta olmalı"
    d = a - b
    n = len(d)
    if n == 0:
        return {"p_two_sided": 1.0, "n": 0, "exact": True,
                "min_two_sided_p": 1.0, "observed": float("nan")}
    obs = abs(float(d.mean()))
    exact = n <= 20
    if exact:
        # 2^n işaret deseninin TAM toplam dağılımı, katlayarak (wilcoxon ile aynı desen)
        sums = np.zeros(1)
        for x in d:
            sums = np.concatenate([sums + x, sums - x])
        p = float(np.mean(np.abs(sums / n) >= obs - 1e-12))
        min_p = float(2.0 / (2 ** n))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.integers(0, 2, size=(n_perm, n)) * 2 - 1
        means = np.abs((signs * d).mean(axis=1))
        # +1 düzeltmesi: gözlemlenen değerin kendisi null'a dahildir (Phipson & Smyth 2010)
        p = float((np.sum(means >= obs - 1e-12) + 1) / (n_perm + 1))
        min_p = 1.0 / (n_perm + 1)
    return {"p_two_sided": min(p, 1.0), "n": n, "exact": exact,
            "min_two_sided_p": min_p, "observed": float(d.mean())}


def mann_whitney_u(a, b):
    """Eşleşmemiş iki grup için Mann-Whitney U (normal yaklaşım, bağ-düzeltmeli).

    Döndürür: dict(U, p_two_sided, auc). auc = P(a>b) etki-büyüklüğü (=U/(na*nb))."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    na, nb = len(a), len(b)
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    # ortalama-sıra (bağ-güvenli)
    sv = allv[order]
    i = 0
    rk = np.empty(len(allv))
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        rk[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    ranks[order] = rk
    R1 = ranks[:na].sum()
    U1 = R1 - na * (na + 1) / 2.0
    U = U1
    mu = na * nb / 2.0
    # bağ-düzeltmeli varyans
    _, counts = np.unique(allv, return_counts=True)
    tie = np.sum(counts ** 3 - counts)
    N = na + nb
    var = na * nb / 12.0 * ((N + 1) - tie / (N * (N - 1)))
    z = (U - mu) / np.sqrt(var) if var > 0 else 0.0
    p = float(2.0 * 0.5 * (1 - _erf(abs(z) / np.sqrt(2))))
    return {"U": float(U), "p_two_sided": min(p, 1.0), "auc": float(U1 / (na * nb))}


def _erf(x):
    """Abramowitz-Stegun 7.1.26 erf yaklaşımı (|hata| < 1.5e-7); scipy'siz."""
    x = np.asarray(x, np.float64)
    s = np.sign(x); x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
               - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y


def fmt_ci(point, lo, hi):
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


def _self_test():
    """scipy referans değerlerine karşı sağlama (elle-hesap / bilinen sonuçlar)."""
    ok = True

    # 1) bootstrap CI: sabit vektör → CI noktaya çöker
    p, lo, hi = bootstrap_ci([0.5, 0.5, 0.5, 0.5, 0.5])
    ok &= abs(p - 0.5) < 1e-9 and abs(lo - 0.5) < 1e-9 and abs(hi - 0.5) < 1e-9

    # 2) bootstrap CI belirsizlik bandı ortalamayı kapsar
    x = [0.60, 0.65, 0.70, 0.75, 0.80]
    p, lo, hi = bootstrap_ci(x)
    ok &= lo < p < hi and abs(p - 0.70) < 1e-9

    # 3) Wilcoxon: her seed'de a>b, n=5 → W+=15 (maks), kesin p = 2/32 = 0.0625
    a = [0.9, 0.8, 0.85, 0.7, 0.75]; b = [0.5, 0.4, 0.6, 0.3, 0.55]
    w = wilcoxon_signed_rank(a, b)
    ok &= w["n_effective"] == 5 and abs(w["W_plus"] - 15.0) < 1e-9
    ok &= abs(w["p_two_sided"] - 0.0625) < 1e-9 and abs(w["min_two_sided_p"] - 0.0625) < 1e-9

    # 4) Wilcoxon: n=6 hepsi aynı yön → kesin p = 2/64 = 0.03125 (< 0.05 mümkün)
    a6 = [0.9, 0.8, 0.85, 0.7, 0.75, 0.95]; b6 = [0.5, 0.4, 0.6, 0.3, 0.55, 0.6]
    w6 = wilcoxon_signed_rank(a6, b6)
    ok &= w6["n_effective"] == 6 and abs(w6["p_two_sided"] - 0.03125) < 1e-9

    # 5) Wilcoxon: özdeş → p=1.0, n_etkin=0
    w0 = wilcoxon_signed_rank([1, 2, 3], [1, 2, 3])
    ok &= w0["n_effective"] == 0 and w0["p_two_sided"] == 1.0

    # 6) eşleşmiş bootstrap: net ayrık fark → CI 0'ı dışlar
    r = paired_bootstrap_diff(a, b)
    ok &= r["excludes_zero"] and r["mean_diff"] > 0

    # 7) Mann-Whitney: tam ayrık → auc=1.0
    m = mann_whitney_u([5, 6, 7], [1, 2, 3])
    ok &= abs(m["auc"] - 1.0) < 1e-9

    # 8) erf sağlama: erf(0)=0, erf(1)≈0.8427
    ok &= abs(float(_erf(0.0))) < 1e-9 and abs(float(_erf(1.0)) - 0.8427008) < 1e-5

    print("stats.py self-test:", "PASS ✓" if ok else "FAIL ✗")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    _self_test()
