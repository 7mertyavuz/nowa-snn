"""F1.4 — Feedback alignment bedelini düşür: ağırlık taşıma gerçekten şart mı?

BAĞLAM. "Tamamen yerel" iddiası 2026-07'de daraltıldı: e-prop'un varsayılan
geri-besleme yolu **simetriktir** (B = W_out), bu da **ağırlık taşıma** (weight
transport) gerektirir — donanımda sinaps başına 32 bit'lik global bir veri yolu,
biyolojide bilinen bir sorun. Taşımayı tamamen kaldıran feedback alignment
(sabit rastgele B) ölçüldüğünde bedel **7.08× MSE** çıkmıştı; bu, donanım hattı
için fazla. F1.4'ün sorusu: bu bedel düşürülebilir mi?

ÜÇ EKSEN DENENDİ (yol haritası F1.4):
  1. **B'nin kazanç ölçeklemesi.** Simetrik durumda öğrenme sinyalinin ölçeği
     W_out'un kendi normundan gelir; rastgele B'de ise ölçek SERBEST bir
     hiperparametredir. Ayarlanmazsa feedback alignment haksız yere kötü görünür —
     bedelin bir kısmı hizalanma değil, yalnızca yanlış efektif öğrenme oranıdır.
  2. **Daha uzun eğitim.** Hizalanma yavaştır. Ölçüldü (T=50, n_rec=20, seed=2):
     25 epoch'ta rastgele-B'nin MSE'si HENÜZ DÜŞMÜYOR (0.1178 → 0.1398), 50'de
     0.0748, 100'de 0.0207. Kısa koşumda ölçülen bedel bu yüzden şişer.
  3. **Sign-symmetric feedback** (B = sign(W_out)ᵀ; Liao 2016, Xiao 2019).
     ARA ÇÖZÜM: yön paylaşılır, büyüklük paylaşılmaz → sinaps başına **1 bit**
     taşınır, 32 değil. "Sıfır taşıma" değildir ama maliyeti 32× düşürür.

PROTOKOL — kazanç seçimi ile raporlama AYRI TOHUMLARDA (aşırı-uydurmayı önlemek
için). Kazançlar TUNE_SEEDS üzerinde seçildi; aşağıdaki tablo EVAL_SEEDS'te
koşulur ve seçimde kullanılan tohumları İÇERMEZ. Bu ayrım olmadan "bedeli
düşürdük" iddiası tohum seçmekten ibaret olurdu.

Çalıştır:
    python feedback_alignment_sweep.py            # 6 eval tohumu
    python feedback_alignment_sweep.py --tune     # kazanç taraması (tune tohumları)
"""
import os
import sys

import _console_utf8  # noqa: F401
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eprop  # noqa: E402
import stats as st  # noqa: E402

TUNE_SEEDS = [2, 3]                       # kazanç SEÇİMİ burada yapıldı
EVAL_SEEDS = [10, 11, 12, 13, 14, 15]     # rapor burada — seçimle örtüşmüyor

# TUNE_SEEDS üzerinde ölçülen kazanç taraması (bedel = MSE / symmetric):
#   random  g=0.5 → 2.73×   g=1.0 → 3.50×   g=2.0 → 1.49×   g=4.0 → 1.92×
#   sign    g=0.05→ 1.30×   g=0.1 → 0.80×   g=0.25→ 1.19×   g=0.5 → 0.97×  g=1.0 → 1.09×
G_RANDOM_TUNED = 2.0
G_SIGN_TUNED = 0.1

VARIANTS = [
    # (etiket, feedback, fb_gain, sinaps başına taşınan bit)
    ("symmetric (B = W_out)",       "symmetric", 1.0,            32),
    ("random g=1.0 (eski varsayılan)", "random", 1.0,             0),
    (f"random g={G_RANDOM_TUNED} (ayarlı)", "random", G_RANDOM_TUNED, 0),
    (f"sign g={G_SIGN_TUNED} (1-bit taşıma)", "sign", G_SIGN_TUNED,  1),
]


def _run(feedback, gain, seeds):
    return np.array([eprop.train_once(feedback, seed=s, fb_gain=gain)[1]
                     for s in seeds], dtype=np.float64)


def tune():
    """Kazanç taraması — YALNIZ TUNE_SEEDS. Rapor için kullanılmaz."""
    base = _run("symmetric", 1.0, TUNE_SEEDS).mean()
    print(f"Kazanç taraması (tohumlar={TUNE_SEEDS}) — symmetric son MSE={base:.5f}\n")
    for fb, gains in (("random", [0.5, 1.0, 2.0, 4.0]),
                      ("sign", [0.05, 0.1, 0.25, 0.5, 1.0])):
        for g in gains:
            m = _run(fb, g, TUNE_SEEDS).mean()
            print(f"  {fb:<7} gain={g:<5} son MSE={m:.5f}  bedel={m/base:.2f}×")
    print("\nSeçilenler → random g=%.1f, sign g=%.2f (rapor EVAL_SEEDS'te)"
          % (G_RANDOM_TUNED, G_SIGN_TUNED))


def main():
    if "--tune" in sys.argv:
        tune()
        return

    print("=" * 78)
    print("F1.4 — FEEDBACK ALIGNMENT BEDELİ (ağırlık taşıma gerçekten şart mı?)")
    print("=" * 78)
    print(f"Eval tohumları={EVAL_SEEDS} (kazanç seçimi {TUNE_SEEDS}'te yapıldı — ayrık)")
    print("Görev: eprop.make_task (T=200, n_rec=80, 400 epoch); metrik: son MSE\n")

    res = {}
    for label, fb, gain, bits in VARIANTS:
        res[label] = (_run(fb, gain, EVAL_SEEDS), bits)
        arr = res[label][0]
        print(f"  {label:<34} MSE {arr.mean():.5f} ± {arr.std():.5f}", flush=True)

    sym = res["symmetric (B = W_out)"][0]
    print("\n" + "-" * 78)
    print(f"{'varyant':<34}{'taşınan bit':>12}{'MSE':>10}{'bedel':>9}"
          f"{'eşleşmiş CI (fark)':>24}")
    print("-" * 78)
    for label, (arr, bits) in res.items():
        cost = arr.mean() / sym.mean()
        if label.startswith("symmetric"):
            print(f"{label:<34}{bits:>12}{arr.mean():>10.5f}{'1.00×':>9}"
                  f"{'— (referans)':>24}")
            continue
        d = st.paired_bootstrap_diff(arr, sym)
        zero = "0 DIŞI" if d["excludes_zero"] else "0 içinde"
        print(f"{label:<34}{bits:>12}{arr.mean():>10.5f}{cost:>8.2f}×"
              f"   [{d['ci_lo']:+.4f},{d['ci_hi']:+.4f}] {zero}")
    print("-" * 78)

    for label, (arr, _b) in res.items():
        if label.startswith("symmetric"):
            continue
        w = st.wilcoxon_signed_rank(arr, sym)
        print(f"  Wilcoxon ({label} − symmetric): p={w['p_two_sided']:.4f} "
              f"(n={w['n_effective']}, bu n'de min p={w['min_two_sided_p']:.4f})")

    sign_arr = res[f"sign g={G_SIGN_TUNED} (1-bit taşıma)"][0]
    sign_cost = sign_arr.mean() / sym.mean()
    print("\n" + "=" * 78)
    print("NASIL RAPORLANMALI")
    if sign_cost < 2.0:
        print(f"  Sign-symmetric bedeli {sign_cost:.2f}× (<2×) → yerellik iddiası")
        print("  GÜÇLENİR: 'ağırlık taşıma gerekiyor' yerine 'sinaps başına 1 BİT")
        print("  işaret paylaşımı yeterli' denebilir. Donanımda global veri yolu")
        print("  genişliği 32 bit → 1 bit (32× daralma). Tam float taşıma ŞART DEĞİL.")
    else:
        print(f"  Sign-symmetric bedeli {sign_cost:.2f}× (≥2×) → iddia daraltılmış")
        print("  kalır: ağırlık taşıma (en azından işaret düzeyinde) gerekiyor.")
    print("  ⚠ Bu tek bir regresyon görevidir (sinüs-toplamı); sonucun sınıflandırma")
    print("  ve gerçek event verisinde tekrarlandığı GÖSTERİLMEDİ. Genelleme iddiası")
    print("  kurmadan önce ssm2/DVS hattında da ölçülmeli — açık iş kalemi.")
    print("=" * 78)


if __name__ == "__main__":
    main()
