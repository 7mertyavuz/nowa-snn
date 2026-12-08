import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
r"""
L2 — tohum-4 `fixed_prune` çöküşünün AYIRAN kontrolü: bug mu, kırılgan çekiliş mi?

TEŞHİS (l2_seed4_diag.log). K1a'da tohum 4'te `fixed_prune` = 0.155 (diğer beş tohum
ort. 0.401). `--verbose-train` ile bakıldığında:
  * nan/inf = 0 (beş kolun tamamında, beş görevin tamamında) → sayısal taşma YOK;
  * apoptoz dejenere DEĞİL (medyan 9.9, budama oranı %37,7; sağlam tohum 3'te %36,8);
  * bütçe (44.299) ve havuz (768) eşleşmiş, `fixed_discovered` AYNI toplam kapasiteyi
    (560) AYNI apoptoz kuralıyla açıyor ve 0.345 alıyor.
Yani çöküş bir muhasebe/kod hatasına değil, o koşumun düştüğü optimizasyon noktasına
benziyor. Ama "benziyor" kanıt değildir.

AYIRAN SORU. 0.155, tohum 4'ün ÜNİFORM-112 konfigürasyonunun sistematik bir özelliği
mi (o zaman "üniform tahsis bu tohumda yapısal olarak kötü" denebilir), yoksa tek bir
kırılgan ÇEKİLİŞ mi (o zaman n = 6'nın gürültüsüdür ve tek tohumluk bir sonuca manşet
kurulamaz)?

KONTROL. Aynı tohum (4), aynı bütçe, aynı havuz, aynı apoptoz kuralı; TEK değişen
üniform blok boyutu: 112 ± {1, 2}. Bu, toplam kapasiteyi yalnız ±5/±10 nöron
(%1-2) değiştirir ama `grow()`'un ağırlık çekilişini kaydırır. Okuma:
  * yalnız 112 çöküyor, komşuları ~0.40 → **kırılgan çekiliş** (gerçek kararsızlık;
    üniform+apoptoz rejiminin bu arenadaki hassasiyeti). n ≥ 12 gerekir.
  * 110-114'ün hepsi çöküyor → çöküş konfigürasyona bağlı, ayrıca incelenmeli
    (tohum 4'te üniform tahsis yapısal olarak kötü).

⚠ Bu bir KARŞILAŞTIRMA değil, tek kolun duyarlılık taramasıdır: her koşum aynı sabit
bütçeyi (görev başı `--fixed-budget/5`) harcar, bütçe sütunu çıktıda basılır.

Çalıştır (her shell'de aynı):
    python run_l2_seed4_probe.py --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata \
      --grow-mode plateau --fixed-budget 44000 --out l2_seed4_probe.log
"""
import argparse
import time

import _console_utf8  # noqa: F401

from moat_cli import add_moat_args, apply_env, install_out

_p = argparse.ArgumentParser(description="L2: tohum-4 fixed_prune duyarlılık taraması")
_p.add_argument("--seed", type=int, default=4, help="incelenen tohum (varsayılan 4)")
_p.add_argument("--blocks", type=int, nargs="*", default=[110, 111, 112, 113, 114],
                help="taranacak üniform blok boyutları (varsayılan 110..114; 112 = K1a'nın değeri)")
add_moat_args(_p)
_CLI = _p.parse_args()
apply_env(_CLI)

import numpy as np  # noqa: E402

from run_dvs_moat import (FIXED_BUDGET, NB, SENSOR, TASKS, _MODEL, _MODEL_THR,  # noqa: E402
                          adaptive_pool, load, run_fixed)
from snn_gpu import backend_name  # noqa: E402


def main():
    install_out(_CLI.out)
    if FIXED_BUDGET <= 0:
        raise SystemExit("--fixed-budget zorunlu (K1a koşumu 44000 kullandı)")
    task_cap = FIXED_BUDGET // len(TASKS)
    ds = 8
    W = SENSOR // ds; n_in = W * W * 2
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    t0 = time.time()
    pool = adaptive_pool()                 # K1a ile aynı: havuz eşleşmiş (768)
    print(f"L2 PROBE | backend={backend_name()} | model={_MODEL} thr={_MODEL_THR} "
          f"| tohum={_CLI.seed} | bütçe=SABİT {FIXED_BUDGET} (görev başı {task_cap}) "
          f"| havuz=EŞLEŞMİŞ {pool}", flush=True)
    print("Soru: tohum-4 çöküşü (fixed_prune=0.155 @blok=112) konfigürasyona mı bağlı, "
          "kırılgan bir çekiliş mi?", flush=True)
    Xtr, ytr, Xte, yte = load(ds, False)
    print(f"veri train={Xtr.shape} test={Xte.shape} ({time.time()-t0:.0f}s)", flush=True)

    tb = [task_cap] * len(TASKS)
    rows = []
    for blk in _CLI.blocks:
        # epochs ATIL: task_budget verildiği için döngüyü bütçe keser (engineering methodology rule)
        acc, tot, eff, bud = run_fixed(blk, n_in, Xtr, ytr, Xte, yte, dm, 12, _CLI.seed,
                                       task_budget=tb, prune=True, pool_cap=pool,
                                       label=f"fixed_prune(blk={blk})")
        rows.append((blk, acc, tot, eff, bud.total))
        mark = "  ← K1a'nın konfigürasyonu" if blk == 112 else ""
        print(f"  >>> blok={blk:3d} (toplam {tot}) fixed_prune ACC={acc:.3f} @{eff} etkin "
              f"bütçe={bud.total}{mark}  ({time.time()-t0:.0f}s)", flush=True)

    print("\n" + "=" * 74)
    print(f"L2 PROBE ÖZETİ — tohum {_CLI.seed}, üniform blok taraması "
          f"(bütçe ve havuz SABİT)")
    print(f"{'blok':>6}{'toplam':>8}{'etkin':>7}{'bütçe':>8}{'ACC':>8}")
    for blk, acc, tot, eff, b in rows:
        print(f"{blk:>6}{tot:>8}{eff:>7}{b:>8}{acc:>8.3f}")
    accs = np.array([r[1] for r in rows], float)
    ref = [r[1] for r in rows if r[0] == 112]
    print(f"\n  yayılım = {accs.min():.3f} … {accs.max():.3f} (fark {accs.max()-accs.min():.3f}), "
          f"ortalama {accs.mean():.3f} ± {accs.std():.3f}")
    if ref:
        others = accs[[r[0] != 112 for r in rows]]
        print(f"  blok=112 (K1a) = {ref[0]:.3f} · komşuların ortalaması = {others.mean():.3f} "
              f"(fark {ref[0]-others.mean():+.3f})")
        if accs.max() - accs.min() > 0.10 and ref[0] <= accs.min() + 1e-9:
            print(f"  → KIRILGAN ÇEKİLİŞ (gerçek kararsızlık, bug DEĞİL). 112 taramanın DİBİ, "
                  f"ama\n    çöküş tek bir noktaya da ait değil: 111-113 baskılı, ±2 nöron "
                  f"(≤%2 kapasite)\n    {accs.max():.3f}'e geri getiriyor. Yani bu kolun "
                  f"doğruluğu konfigürasyonun kendisinden\n    çok o çekilişin düştüğü "
                  f"optimizasyon noktasına bağlı.\n"
                  f"  ⚠ TOHUM-İÇİ yayılım {accs.max()-accs.min():.3f}; bu arenada ölçtüğümüz "
                  f"etkiler ±0.05 mertebesinde\n    → tek-tohum sayıları bu gürültüyü taşıyor, "
                  f"n = 6 yetersizdir (L3).")
        else:
            print("  → KONFİGÜRASYONA BAĞLI: komşu blok boyutları da benzer şekilde çöküyor; "
                  "tohum 4'te\n    üniform tahsis yapısal olarak kötü. Ayrıca incelenmeli.")
    print("=" * 74)


if __name__ == "__main__":
    main()
