import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
r"""
J1 takip kontrolü — "BULUNAN TAHSİS" mi, yoksa yalnız "BLOK BOYUTU DAĞILIMI" mı?

NEDEN (engineering methodology rule).
J1'de `fixed_discovered` (adaptive'in bulduğu görev-başı dağılım, baştan verilir)
`fixed_prune` (ÜNİFORM dağılım) ile karşılaştırılır. `fixed_discovered` üstün
çıkarsa iki açıklama vardır ve J1 bunları AYIRMAZ:

  (H-eşleşme) Blok boyutları GÖREVLERE DOĞRU eşlenmiş — yani talep-güdümlü tahsis
              gerçekten görevin ihtiyacını yakalıyor. (İddia ettiğimiz mekanizma.)
  (H-şekil)   Kazancı veren şey eşleşme değil, dağılımın ŞEKLİ — ör. "erken göreve
              çok kapasite ver" ya da sadece "blok boyutları değişken olsun".
              Bu durumda hangi görevin hangi bloğu aldığı önemsizdir.

KONTROL. Aynı çok-kümedeki blok boyutlarını GÖREVLERE YANLIŞ dağıt (`fixed_shuffled`):
toplam kapasite, apoptoz kuralı, bütçe ve boyut çok-kümesi BİREBİR aynı; değişen tek
şey hangi görevin hangi bloğu aldığı.

  fixed_shuffled ≈ fixed_discovered → H-şekil. "Talep-güdümlü eşleşme" iddiası
                                      DESTEKLENMEZ; kazanç dağılımın şeklindendir.
  fixed_shuffled <  fixed_discovered → H-eşleşme. Eşleşmenin kendisi ölçülebilir
                                      değer taşıyor (J1'in en güçlü hali).

Permütasyon tohuma bağlı ve DETERMİNİSTİK; kimliğe eşit çıkarsa yeniden çekilir
(aksi halde kontrol vacuous olurdu — "karıştırılmış" dizi orijinalin aynısı olur).

Dağılımlar YENİDEN ARANMAZ: J1 koşumunun JSONL'inden (`discovered_blocks`) okunur →
tohum eşleşmesi garanti ve adaptive'i tekrar koşmak gerekmez (koşum ~5× kısalır).

Kullanım (her shell'de aynı):
    python run_alloc_control.py --jsonl fb_discovered.jsonl --model ssm2 --thr 0.5 \
        --gpu 1 --dvs-dir C:/dvsdata --fixed-budget 44000 --out fb_alloc_control.log
"""
import argparse
import time

import _console_utf8  # noqa: F401

# --- Shell-bağımsız CLI: HEAVY import'lardan ÖNCE env uygula (G1 deseni) -------
from moat_cli import add_moat_args, apply_env, install_out
_p = argparse.ArgumentParser(description="J1 takip: bulunan tahsis vs karıştırılmış tahsis")
_p.add_argument("--jsonl", required=True, help="J1 koşumunun JSONL'i (discovered_blocks içermeli)")
_p.add_argument("--json-out", default=None, help="tohum sonucunu bu JSONL'e EKLE")
# K1 havuz eşleşmesi (O2'de eklendi): K1a/L3/O2 koşumları `--pool-match` ile üretildi;
# bu kontrol onlarla YAN YANA okunacaksa aynı ön-tahsis havuzunu kullanmalı, yoksa
# init ölçeği farkı (engineering methodology rule) kontrole biner. ⚠ Kontrolün KENDİ karar
# istatistiği (shuffled − discovered) her iki modda da havuz-tutarlıdır (iki kolun
# blok çok-kümesi aynı → havuzu aynı); bayrak MUTLAK değerleri kıyaslanabilir yapar.
_p.add_argument("--pool-match", action="store_true",
                help="K1: fixed_* adaptive'in havuzuyla kurulsun (K1a/L3/O2 protokolü)")
add_moat_args(_p)
_CLI = _p.parse_args()
apply_env(_CLI)

import numpy as np

import moat_aggregate as agg
import stats as st
from run_dvs_moat import (FIXED_BUDGET, NB, SENSOR, TASKS, _MODEL, _MODEL_THR,
                          adaptive_pool, load, run_fixed)
from snn_gpu import backend_name


# Permütasyon mantığı `moat_aggregate`te (saf veri modülü, GPU'suz) → testlenebilir;
# bu script CLI'yi modül seviyesinde ayrıştırdığı için import edilemez.
misassign = agg.misassign


def main():
    install_out(_CLI.out)
    recs = agg.load_jsonl(_CLI.jsonl)
    recs = [r for r in recs if "discovered_blocks" in r]
    if not recs:
        raise SystemExit(f"{_CLI.jsonl} içinde `discovered_blocks` alanı yok — "
                         f"J1 koşumunun JSONL'ini verin.")
    ds = int(_os.environ.get("MOAT_DS", "8"))
    ep = int(_os.environ.get("MOAT_EP", "6"))
    W = SENSOR // ds; n_in = W * W * 2
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    task_cap = (FIXED_BUDGET // len(TASKS)) if FIXED_BUDGET > 0 else None
    if task_cap is None:
        raise SystemExit("--fixed-budget verilmeli (J1 ile aynı: 44000).")
    t0 = time.time()
    print(f"J1 TAKİP KONTROLÜ — bulunan tahsis vs KARIŞTIRILMIŞ tahsis | "
          f"backend={backend_name()} | model={_MODEL} thr={_MODEL_THR} | ds={ds} "
          f"({W}×{W}×2={n_in}) | SABİT BÜTÇE={FIXED_BUDGET} (görev başı {task_cap}) | "
          f"tohumlar={[r['seed'] for r in recs]}", flush=True)
    Xtr, ytr, Xte, yte = load(ds, False)
    print(f"veri train={Xtr.shape} test={Xte.shape} ({time.time()-t0:.0f}s)", flush=True)

    tb = [task_cap] * len(TASKS)
    pool_cap = adaptive_pool() if _CLI.pool_match else None
    print(f"HAVUZ: {'EŞLEŞMİŞ (fixed_* de cap=' + str(pool_cap) + ')' if pool_cap else 'eşleşmemiş (fixed_* cap=sum(blocks))'}",
          flush=True)
    disc, shuf, seeds, skipped = [], [], [], []
    for r in recs:
        s = r["seed"]; blocks = list(r["discovered_blocks"])
        mis = misassign(blocks, s)
        if mis is None:
            skipped.append(s)
            print(f"  >>> seed {s}: bloklar {blocks} — kimlikten farklı permütasyon YOK, "
                  f"tohum kontrol dışı", flush=True)
            continue
        a_d, _n, e_d, b_d = run_fixed(0, n_in, Xtr, ytr, Xte, yte, dm, ep, s,
                                      task_budget=tb, prune=True, blocks=blocks,
                                      pool_cap=pool_cap)
        a_m, _n, e_m, b_m = run_fixed(0, n_in, Xtr, ytr, Xte, yte, dm, ep, s,
                                      task_budget=tb, prune=True, blocks=mis,
                                      pool_cap=pool_cap)
        disc.append(a_d); shuf.append(a_m); seeds.append(s)
        if _CLI.json_out:
            agg.append_jsonl(_CLI.json_out, {
                "seed": s, "discovered_blocks": blocks, "shuffled_blocks": mis,
                "fixed_discovered": round(a_d, 4), "fixed_shuffled": round(a_m, 4),
                "fdisc_eff": e_d, "fshuf_eff": e_m, "bud_d": b_d.total, "bud_m": b_m.total})
        print(f"  >>> seed {s}: bulunan={blocks} → {a_d:.3f}@{e_d}  |  "
              f"karıştırılmış={mis} → {a_m:.3f}@{e_m}  Δ(karışık−bulunan)={a_m-a_d:+.3f}  "
              f"bütçe[d/m]={b_d.total}/{b_m.total}  ({time.time()-t0:.0f}s)", flush=True)

    if len(disc) < 2:
        print("\n⚠ İki tohumdan az geçerli kontrol var — CI raporlanmıyor.", flush=True)
        return
    D = np.array(disc, np.float64); M = np.array(shuf, np.float64)
    diff = st.paired_bootstrap_diff(M, D)
    wil = st.wilcoxon_signed_rank(M, D)
    print("\n" + "=" * 74)
    print(f"J1 TAKİP — TAHSİS EŞLEŞMESİ mi, DAĞILIM ŞEKLİ mi? ({len(seeds)} tohum {seeds})")
    print("=" * 74)
    print(f"  fixed_discovered her seed: {[round(x,3) for x in disc]}  → {D.mean():.3f} ± {D.std():.3f}")
    print(f"  fixed_shuffled   her seed: {[round(x,3) for x in shuf]}  → {M.mean():.3f} ± {M.std():.3f}")
    if skipped:
        print(f"  (kontrol dışı tohumlar — tüm bloklar eşit: {skipped})")
    bl = [b for r in recs for b in (r["bud_d"],) if "bud_d" in r] or [task_cap * len(TASKS)]
    print(f"  Bütçe: her iki kol da görev başına {task_cap} (referans bud_d≈{int(np.mean(bl))})")
    zero = "0 dışı ✓ (anlamlı)" if diff["excludes_zero"] else "0 içeriyor (DÜRÜST-NEGATİF)"
    print(f"\n  Eşleşmiş (karıştırılmış − bulunan): Δ={diff['mean_diff']:+.3f} "
          f"CI[{diff['ci_lo']:.3f}, {diff['ci_hi']:.3f}] ({zero}); "
          f"Wilcoxon p={wil['p_two_sided']:.4f} (n={wil['n_effective']}, "
          f"min p={wil['min_two_sided_p']:.4f})")
    if diff["excludes_zero"] and diff["mean_diff"] < 0:
        read = ("H-EŞLEŞME: boyutları görevlere DOĞRU eşlemek ölçülebilir değer taşıyor "
                "— karıştırınca doğruluk DÜŞÜYOR. 'Talep-güdümlü tahsis' iddiası desteklenir.")
    elif diff["excludes_zero"]:
        read = ("BEKLENMEDİK: karıştırılmış atama BULUNANDAN İYİ — bulunan eşleşme "
                "sistematik olarak YANLIŞ yönde. İddia desteklenmez.")
    else:
        read = ("H-ŞEKİL: hangi görevin hangi bloğu aldığı ÖNEMSİZ (CI 0'ı içeriyor). "
                "Kazanç varsa dağılımın ŞEKLİNDEN gelir, talep-EŞLEŞMESİNDEN değil — "
                "'talep-güdümlü tahsis' iddiası bu kontrolde DESTEKLENMEZ.")
    print(f"  Okuma: {read}")
    print("=" * 74)


if __name__ == "__main__":
    main()
