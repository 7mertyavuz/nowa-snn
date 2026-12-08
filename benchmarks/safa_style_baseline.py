"""
safa_style_baseline.py — B1: SAFA-tarzı sabit-omurga + seyrek-aktif-altküme, NOW-A'in KENDİ arenasında.

Şimdiye dek SAFA-SNN (ICLR 2026) yalnız KÂĞITTAN sayıyla (~0.90) kıyaslandı. Bu script
SAFA'nın MEKANİZMA AİLESİNİ (sabit omurga + görev-başı seyrek aktif altküme gating) aynı
açık-uçlu moat arenasında (run_openended) GERÇEKTEN koşar ve NOW-A self-sizing ile kıyaslar.

DÜRÜSTLÜK: bu, SAFA'nın MEKANİZMA-AİLESİ yeniden-uygulamasıdır (sabit omurga + seyreklik-
farkında aktif-altküme readout gating + replay), ICLR makalesinin BİRE BİR algoritması DEĞİL.
Amaç "SAFA'yı yendik" değil; "sabit-omurga + seyrek-aktif, self-sizing'e karşı aynı arenada
nerede duruyor" — kâğıttan sayıyı gerçek koşuma çevirmek.

Karşılaştırılan (hepsi aynı arena + ER replay + CE):
  fixed_large   — sabit büyük omurga, seyreklik YOK (SAFA'nın over-provizyon rejimi, yoğun)
  safa_sparse   — sabit omurga + görev-başı en-aktif top-k nöron o görevin sınıflarını "sahiplenir"
                  (seyrek readout gating); etkin nöron = sahiplenilen birleşim
  NOW-A_adaptive  — self-sizing (büyü+buda), kapasite önceden bilinmez

Çalıştır:
    python safa_style_baseline.py            # seed 0,1,2
    python safa_style_baseline.py 0 1 2 3 4
    SS_SPARSITY=0.5 python safa_style_baseline.py
"""
import os
import sys

import _console_utf8  # noqa: F401
import numpy as np

import run_openended as oe
from run_openended import (BUF_CAP, EPOCHS, N_CLASSES, TASKS, Budget, Reservoir,
                           _batch, _learn, eval_acc, make_net, to_np)

SEEDS = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
SPARSITY = float(os.environ.get("SS_SPARSITY", "0.34"))   # SAFA aktif-altküme oranı
BLOCK = 60                                                  # fixed omurga: BLOCK × N_TASKS


def run_safa_sparse(Xtr, ytr, Xte, yte, dm, backbone, sparsity, seed,
                    task_budget=None):
    """SAFA-tarzı: sabit omurga baştan açılır; her görev sonunda en-aktif top-k nöron
    o görevin sınıf-logit'lerini SAHİPLENİR (readout seyrek gating), gerisi o sınıflar
    için sıfırlanır. Etkin nöron = sahiplenilen birleşim. Replay unutmayı hafifletir.

    task_budget=None  → LEGACY: sabit EPOCHS geçiş (bütçe NOW-A ile eşleşmez).
    task_budget=[...] → EŞLEŞMELİ: görev i için tam olarak task_budget[i] gradyan
                        adımı. `run_openended.run_adaptive`'in bütçesi verilir →
                        tek değişken mekanizma farkı kalır (bkz. run_openended.py
                        başındaki "EĞİTİM-BÜTÇESİ EŞLEŞMESİ" notu)."""
    net = make_net(backbone)
    net.grow(backbone)                                     # tüm sabit omurga baştan
    buf = Reservoir(BUF_CAP, seed); rng = np.random.default_rng(seed)
    k = max(1, int(round(sparsity * backbone)))
    owned = set()
    budget = Budget()
    for ti, c in enumerate(TASKS):
        m = np.isin(ytr, c); X, y = Xtr[m], ytr[m]
        target = task_budget[ti] if task_budget is not None else None
        spent = 0
        ep = 0
        while (spent < target) if target is not None else (ep < EPOCHS):
            o = rng.permutation(len(X))
            for i in range(0, len(o), oe.BATCH):
                xb, yb = _batch(X, y, o, i, buf)
                _learn(net, xb, yb, dm, 0, budget)
                spent += len(xb)
                if target is not None and spent >= target:
                    break
            ep += 1
        buf.add(X, y)
        budget.close_task()
        # seyreklik-farkında aktif-altküme: bu görevde en-aktif top-k nöron
        act = to_np(net.features(X[:min(800, len(X))], dm).mean(0))
        topk = np.argsort(act)[-k:]
        owned.update(int(i) for i in topk)
        # readout gating: bu görevin sınıfları YALNIZ top-k nörondan okur
        off = np.ones(net.n, bool); off[topk] = False
        off_idx = np.where(off)[0]
        for cls in c:
            net.heads[0][cls, off_idx] = 0.0
    return eval_acc(net, dm, Xte, yte), backbone, len(owned), budget


def main():
    print(f"SAFA-tarzı kıyas | seeds={SEEDS} | sparsity={SPARSITY} | arena=açık-uçlu "
          f"({len(TASKS)} görev × 2 sınıf, toplam bilinmiyor)", flush=True)
    print("(SAFA mekanizma-ailesi yeniden-uygulaması; ICLR algoritmasının birebiri değil)\n")
    print("EĞİTİM-BÜTÇESİ EŞLEŞMESİ: NOW-A_adaptive ÖNCE koşar; SAFA ve fixed_large\n"
          "onun GÖREV BAŞINA harcadığı gradyan adımının aynısını alır. (Eski sürümde\n"
          "hepsi sabit EPOCHS alıyordu → NOW-A ~2× fazla eğitim görüyordu; +0.171'lik\n"
          "eski fark büyük ölçüde bu confound'du. Detay: run_openended.py başlığı.)\n")
    res = {"fixed_large": [], "safa_sparse": [], "NOW-A_adaptive": []}
    backbone = BLOCK * len(TASKS)
    for seed in SEEDS:
        oe.SEED = seed
        from temporal_task import make_temporal
        Xtr, ytr = make_temporal(n_classes=N_CLASSES, n_ch=oe.NCH, T=oe.T,
                                  per_class=oe.PER_CLASS, seed=seed)
        Xte, yte = make_temporal(n_classes=N_CLASSES, n_ch=oe.NCH, T=oe.T,
                                 per_class=60, seed=seed + 999)
        dm = np.zeros(oe.T); dm[oe.T // 2:] = 1.0

        # 1) adaptive önce: bütçe referansı
        ad = oe.run_adaptive(Xtr, ytr, Xte, yte, dm)
        tb = ad[3].per_task
        # 2) rakipler AYNI görev-başı bütçeyle
        fl = oe.run_fixed(BLOCK, Xtr, ytr, Xte, yte, dm, task_budget=tb)
        ss = run_safa_sparse(Xtr, ytr, Xte, yte, dm, backbone, SPARSITY, seed,
                             task_budget=tb)
        res["fixed_large"].append(fl); res["safa_sparse"].append(ss); res["NOW-A_adaptive"].append(ad)
        print(f"  [seed {seed}] fixed_large acc={fl[0]:.3f}(n={fl[2]},bütçe={fl[3].total}) | "
              f"safa_sparse acc={ss[0]:.3f}(etkin={ss[2]},bütçe={ss[3].total}) | "
              f"NOW-A acc={ad[0]:.3f}(etkin={ad[2]},bütçe={ad[3].total})", flush=True)

    print("\n" + "=" * 82)
    print(f"{'yöntem':<16}{'ACC (mean±std)':>20}{'etkin nöron':>14}{'bütçe':>10}{'ACC/etkin':>16}")
    print("-" * 82)
    for name in ("fixed_large", "safa_sparse", "NOW-A_adaptive"):
        accs = np.array([r[0] for r in res[name]]); effs = np.array([r[2] for r in res[name]])
        buds = np.array([r[3].total for r in res[name]])
        eff_m = effs.mean(); ratio = accs.mean() / max(eff_m, 1) * 1000
        print(f"{name:<16}{accs.mean():.3f} ± {accs.std():.3f}    {eff_m:>7.0f}"
              f"{buds.mean():>10.0f}      {ratio:>10.2f}e-3")
    print("-" * 82)
    print("Bütçe sütunu ~eşit olmalı; değilse eşleşme bozulmuştur ve tablo geçersizdir.")
    print("DÜRÜST OKUMA: eşleşmeli protokolde iddia 'SAFA-tarzını ACC'de yenmek' DEĞİL —")
    print("kapasiteyi ÖNCEDEN BİLMEDEN benzer ACC'ye daha az etkin nöronla ulaşmaktır.")
    print("ACC farkı 0'a yakınsa bu bir başarısızlık değil, doğru sonuçtur; ayırt edici")
    print("metrik ACC/etkin ve 'önceden kapasite gerekti mi?' sütunudur.")
    print("=" * 82)

    # --- İSTATİSTİK (panel varyans/anlamlılık): bootstrap CI + eşleşmiş moat testi ---
    try:
        import stats as st
        now_a = np.array([r[0] for r in res["NOW-A_adaptive"]])
        ss = np.array([r[0] for r in res["safa_sparse"]])
        fl = np.array([r[0] for r in res["fixed_large"]])
        n = len(now_a)
        print(f"\nİSTATİSTİK ({n} seed, `stats.py` saf-NumPy):")
        for name, arr in (("NOW-A_adaptive", now_a), ("safa_sparse", ss), ("fixed_large", fl)):
            p, lo, hi = st.bootstrap_ci(arr)
            print(f"  {name:<14} ACC bootstrap %95 CI: {st.fmt_ci(p, lo, hi)}")
        for rival, arr in (("safa_sparse", ss), ("fixed_large", fl)):
            d = st.paired_bootstrap_diff(now_a, arr)
            w = st.wilcoxon_signed_rank(now_a, arr)
            zero = "0 dışı ✓" if d["excludes_zero"] else "0 içeriyor"
            print(f"  Eşleşmiş (NOW-A − {rival}): Δ={d['mean_diff']:+.3f} "
                  f"CI[{d['ci_lo']:.3f}, {d['ci_hi']:.3f}] ({zero}); "
                  f"Wilcoxon p={w['p_two_sided']:.4f} "
                  f"(n={w['n_effective']}, min p={w['min_two_sided_p']:.4f})")
        if n < 6:
            print("  NOT: n<6 → Wilcoxon iki-yönlü p<0.05'e ulaşamaz; kesin p için 6+ seed koş.")
    except Exception as e:
        print(f"  (istatistik atlandı: {e})")


if __name__ == "__main__":
    main()
