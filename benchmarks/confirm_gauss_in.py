r"""
confirm_gauss_in.py — Faz 1 pozitif adayının ÇOK-SEED doğrulaması.

seed=0'da gauss_in (per-bölge TAM-kovaryans Gaussian yoğunluk = Lee 2018 Mahalanobis OOD, HAM
girdi-uzayında) DVS128'de 6/6 holdout'ta >0.55 (ort. 0.625) verdi — ilk sistematik açık-küme
sinyali. Tek-seed kiraz-toplama riski (E2-SSM-e dersi) → burada seed 0..N-1 ort.±std ile kapatılır.
Proje disiplini: DVS geçmiş sonuçlar 3-seed. RAW (front-end'siz) açık-küme protokolü (front-end
gauss_in'e yardım etmiyordu; Faz 1 v2'de Δauc<0).

Çalıştır:
  DVS_DIR=C:\dvsdata NOWA_GPU=1 python confirm_gauss_in.py dvs 3
  NOWA_GPU=1 python confirm_gauss_in.py shd 3
  DVS_DIR=C:\dvsdata NOWA_GPU=1 python confirm_gauss_in.py both 3
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

from run_novelty_on_trained_frontend import load_arena, open_set, ARENA_CFG

# gauss_in aday + prior baseline'lar (input_ncm en iyi closed, hybrid en iyi prior-open,
# bneck_in düşük-rank yoğunluk, mahal SSM-öznitelik yoğunluk). pc ailesi çıkarıldı (hız; zaten neg).
ROUTERS = ["input_ncm", "bneck_in", "hybrid", "gauss_in", "mahal"]


def run(arena, seeds):
    cfg = ARENA_CFG[arena]
    X, y = load_arena(arena, cfg["T"])
    print(f"\n=== {arena.upper()} · gauss_in çok-seed doğrulama · seeds={seeds} "
          f"({len(X)} örnek, {int(y.max()+1)} sınıf) ===", flush=True)
    per_seed = {rt: [] for rt in ROUTERS}          # (auc) her seed'in holdout-ort.
    per_seed_acc = {rt: [] for rt in ROUTERS}
    per_seed_fpr = {rt: [] for rt in ROUTERS}
    cert_all = True
    for s in seeds:
        t0 = time.time()
        res, cert = open_set(X, y, cfg["cls_per_task"], cfg["cap_per_task"],
                             cfg["epochs"], cfg["per_class"], s, ROUTERS)
        cert_all = cert_all and cert
        for rt in ROUTERS:
            per_seed_acc[rt].append(res[rt][0]); per_seed[rt].append(res[rt][1])
            per_seed_fpr[rt].append(res[rt][2])
        print(f"  seed {s}: " + " | ".join(f"{rt} auc={res[rt][1]:.3f}" for rt in ROUTERS)
              + f"  cert={'✓' if cert else '✗'} ({time.time()-t0:.0f}s)", flush=True)
    print(f"\n  {'router':12s}{'acc(μ)':>9s}{'AUC(μ±σ)':>16s}{'FPR@95(μ)':>11s}{'≥0.55?':>8s}")
    verdict_rt = None; verdict_auc = -1
    for rt in ROUTERS:
        au = np.array(per_seed[rt]); ac = np.array(per_seed_acc[rt]); fp = np.array(per_seed_fpr[rt])
        ok = "EVET" if au.mean() >= 0.55 else "hayır"
        if au.mean() > verdict_auc:
            verdict_auc = au.mean(); verdict_rt = rt
        print(f"  {rt:12s}{ac.mean():>9.3f}{au.mean():>10.3f}±{au.std():.3f}"
              f"{fp.mean():>11.3f}{ok:>8s}", flush=True)
    g = np.array(per_seed["gauss_in"])
    print(f"  YERELLİK SERTİFİKASI: {'✓ GEÇTİ' if cert_all else '✗ KIRILDI'}")
    print(f"  [{arena.upper()} KARAR] gauss_in AUC = {g.mean():.3f}±{g.std():.3f} "
          f"(seed-başı: {', '.join(f'{v:.3f}' for v in g)}) → "
          + ("POZİTİF, çok-seed stabil ≥0.55" if g.mean() >= 0.55 and g.min() >= 0.53
             else "eşik-altı/kararsız" if g.mean() < 0.55
             else "sınırda (seed varyansı yüksek)"), flush=True)
    return dict(arena=arena, gauss_mean=float(g.mean()), gauss_std=float(g.std()),
                gauss_seeds=[float(v) for v in g], best_rt=verdict_rt, best_auc=float(verdict_auc),
                cert=cert_all)


def main():
    arenas = [a for a in ("dvs", "shd") if a in sys.argv]
    if "both" in sys.argv or not arenas:
        arenas = ["dvs", "shd"]
    n = next((int(a) for a in sys.argv[1:] if a.isdigit()), 3)
    seeds = list(range(n))
    T0 = time.time()
    outs = [run(a, seeds) for a in arenas]
    print("\n" + "=" * 70)
    print("gauss_in ÇOK-SEED ÖZET")
    print("=" * 70)
    for o in outs:
        print(f"  {o['arena'].upper():5s} gauss_in {o['gauss_mean']:.3f}±{o['gauss_std']:.3f} "
              f"| en iyi router bu arenada: {o['best_rt']} ({o['best_auc']:.3f}) "
              f"| cert {'✓' if o['cert'] else '✗'}")
    pos = [o for o in outs if o["gauss_mean"] >= 0.55 and min(o["gauss_seeds"]) >= 0.53]
    print(f"\n  SONUÇ: " + (
        f"gauss_in {', '.join(o['arena'].upper() for o in pos)} arenasında çok-seed stabil ≥0.55 "
        f"→ açık-küme novelty POZİTİF (girdi-uzayı tam-yoğunluk; D1'i durumu bypass ederek aşar)."
        if pos else
        "gauss_in hiçbir arenada çok-seed stabil ≥0.55 değil → seed-0 kiraz-toplama; negatif korunur."))
    print(f"  toplam süre: {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
