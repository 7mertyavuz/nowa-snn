"""
DVS class-IL MOAT'ı çok-seed'e + eşleşmiş-anlamlılığa çıkar (son GPU headline).

M4: moat (NOW-A_adaptive self-sizing vs fixed_large sabit-omurga) gerçek DVS class-IL'de eğri
ÜSTÜNDE ama DAR thr-penceresinde (tatlı nokta thr=0.5) ve şimdiye 3-seed. Bu doğal olarak
EŞLEŞMİŞ bir kıyas (aynı seed'de aynı grow-freeze+ER, tek fark kapasite-tahsisi). Sürücü DVS'yi
bir kez yükler, N seed'de üç yöntemi (fixed_small/fixed_large/NOW-A_adaptive) koşar, `stats.py` ile
adaptive − fixed_large eşleşmiş-bootstrap fark CI + Wilcoxon raporlar.

ÖNEMLİ (M4 headline ayarı — CLI argümanı, her shell'de aynı; env-var'ı EZER):
    --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata

DÜRÜST: moat marjinal + thr-duyarlı; 6/6 seed adaptive kazanırsa Wilcoxon p=0.031, aksi halde
DÜRÜST-NEGATİF (eşleşmiş CI 0'ı içerir → "moat thr=0.5'te tutarlı değil"). İkisi de yayınlanabilir.

EĞİTİM-BÜTÇESİ EŞLEŞMESİ (2026-07): adaptive her tohumda ÖNCE koşar; fixed baseline'lar
onun GÖREV BAŞINA harcadığı gradyan adımının aynısını alır (`task_budget=`). Ayrıca
`fixed_prune` ayrıştırma kontrolü koşulur (üniform aşırı-provizyon + AYNI apoptoz kuralı):
adaptive iki şey yapar — talep-güdümlü non-üniform tahsis ve büyüt-sonra-buda — bu kontrol
ikincisini sabit tahsise verir. Bütçe sütunu her tabloda basılır; eşleşmeli tabloda ~eşit
DEĞİLSE tablo geçersizdir. Gerekçe: `run_openended.py` ve `run_dvs_moat.py` başlıkları.

HAVUZ EŞLEŞMESİ (`--pool-match`, K1 2026-07-27): bütçe eşleşmesinin YANINDA ikinci bir
muhasebe kalemi. `SpikingSSM2` blok-i>0'ın init ölçeğini ÖN-TAHSİS havuzuna bağlar
(`m_in = capacity`, `s_in = gin/√m_in`); `run_adaptive` her zaman 768 slot ayırırken
`run_fixed` `sum(blocks)`≈512 ayırıyordu → aynı mimari %22,5 farklı ağırlıkla başlıyor
(√(768/512) = 1.225). Bu, bütçe confound'uyla aynı sınıftan bir protokol asimetrisidir
ve adaptive'i içeren HER karşılaştırmaya biner. `--pool-match` fixed_* baseline'larını
adaptive'in havuzuyla kurar (MİMARİ değişmez, yalnız init ölçeği eşitlenir). Havuz
sütunu artık her tabloda basılır — bütçe sütunu gibi okunmalıdır. Varsayılan KAPALI
(geriye uyum: eski sayılar aynı komutla üretilebilir).

Çalıştır (GPU + DVS yerelde; her shell'de aynı komut, PowerShell dahil):
    python run_moat_multiseed.py 0 1 2 3 4 5 --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata
    python run_moat_multiseed.py 0 1 2 3 4 5 --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --out dvs_moat_plateau.log
    python run_moat_multiseed.py 0 1 2 3 4 5 --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --pool-match --out k1_poolmatched.log
    python run_moat_multiseed.py 4 --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --pool-match --verbose-train --out l2_seed4_diag.log
Argüman env-var'ı EZER (öncelik: CLI > env > varsayılan). `--out X.log` → UTF-8 log,
`Tee-Object` (UTF-16 tuzağı) gerekmez. Env: MOAT_DS(8), MOAT_EP(12) override.
"""
import argparse
import os
import time

import _console_utf8  # noqa: F401

# --- Shell-bağımsız CLI (G1): HEAVY import'lardan ÖNCE env uygula --------------
# `run_dvs_moat` ve `snn_gpu` import ANINDA env okur (model, thr, GROW_MODE, GPU
# backend, DVS_DIR). Bu yüzden argümanları burada, ağır import'lardan ÖNCE
# os.environ'a yaz. Pozisyonel `seeds nargs="*"` → `... 0 1 2 3 4 5` bozulmaz ve
# flag DEĞERLERİ (ör. `--grow-cap 128`) tohum sanılmaz (eski `isdigit` bug'ı).
from moat_cli import add_moat_args, apply_env, install_out
_p = argparse.ArgumentParser(description="DVS moat çok-tohum")
_p.add_argument("seeds", nargs="*", type=int, help="tohum listesi (varsayılan 0 1 2 3 4 5)")
add_moat_args(_p)
# I3: chunk birleştirme — tohum başına bir JSONL satırı yaz / biriken tohumları özetle
_p.add_argument("--json", default=None, help="tohum sonucunu bu JSONL'e EKLE (chunk başına ayrı koş)")
_p.add_argument("--aggregate", default=None, help="biriken JSONL'i oku, 6-tohum tablo+CI bas, çık")
# K1: HAVUZ EŞLEŞMESİ — fixed_* baseline'ları adaptive'in ön-tahsis havuzuyla kur.
# `SpikingSSM2` i>0 blokta init ölçeğini `gin/√capacity` alır; adaptive her zaman
# 768 slot ayırırken fixed'lar ~512 → aynı mimari %22,5 farklı ağırlıkla başlıyordu
# (engineering methodology rule). Bu bayrak o asimetriyi kaldırır; MİMARİ (blok dağılımı)
# değişmez, yalnız havuz eşitlenir. Varsayılan KAPALI = eski sayılar üretilebilir.
_p.add_argument("--pool-match", action="store_true",
                help="K1: fixed_* baseline'lar adaptive'in capacity'siyle kurulsun (init ölçeği eşitlenir)")
# O1 (2026-07-27): H-b TEŞHİSİ — "yetersiz nihai eğitim" hipotezi.
# Adaptive bütçesinin yalnız ~%30'unu NİHAİ mimariyi eğitmeye harcar (J2). Soru:
# fixed_discovered'ın üstünlüğü aramanın İSRAF olmasından mı, yoksa basitçe
# adaptive'e nihai eğitim için az bütçe kalmasından mı geliyor? Bu bayrak EK bir kol
# açar (`fixed_disc_frac`): AYNI bulunan mimari, ama görev bütçesinin yalnız F katı.
# ⚠ Bu kol KASTEN bütçe-eşleşmesizdir; 5 ana kolun eşleşme kapısına KATILMAZ ve
# bütçesi ayrı raporlanır (engineering methodology rule).
_p.add_argument("--disc-budget-frac", type=float, default=None,
                help="O1/H-b: EK kol — fixed_discovered mimarisi, görev bütçesinin bu oranıyla "
                     "(ör. 0.302 = adaptive'in nihai-eğitim payı). Diğer kollar DEĞİŞMEZ.")
_CLI = _p.parse_args()
apply_env(_CLI)                            # CLI → os.environ (öncelik: CLI > env > varsayılan)

import numpy as np

import moat_aggregate as agg
import stats as st
from run_dvs_moat import (FIXED_BUDGET, NB, SENSOR, TASKS, _MODEL, _MODEL_THR,
                          adaptive_pool, fixed_pool, load, run_adaptive, run_fixed)
from snn_gpu import backend_name

SEEDS = _CLI.seeds or [0, 1, 2, 3, 4, 5]
ds = int(os.environ.get("MOAT_DS", "8"))
ep = int(os.environ.get("MOAT_EP", "12"))


def main():
    install_out(_CLI.out)                  # --out verilmişse UTF-8 log (Tee-Object gerekmez)
    if _CLI.aggregate:                     # I3: biriken chunk'ları oku, özetle, çık (GPU yok)
        recs = agg.load_jsonl(_CLI.aggregate)
        agg.print_moat(recs, title=f"DVS MOAT — birleşik ({_CLI.aggregate})")
        return
    W = SENSOR // ds; n_in = W * W * 2
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    t0 = time.time()
    # I1: sabit mutlak bütçe modu — her yönteme task_cap gradyan adımı/görev; acc ve
    # plateau AYNI bütçeyi harcar → koşumlar-arası bütçe farkı (confound) kalkar.
    task_cap = (FIXED_BUDGET // len(TASKS)) if FIXED_BUDGET > 0 else None
    bud_mode = f"SABİT BÜTÇE={FIXED_BUDGET} (görev başı {task_cap})" if task_cap else "adaptive-referanslı"
    # K1: havuz eşleşmesi — verilirse fixed_* de adaptive'in capacity'siyle kurulur
    pool_cap = adaptive_pool() if _CLI.pool_match else None
    pool_mode = (f"EŞLEŞMİŞ (fixed_* de cap={pool_cap})" if pool_cap
                 else f"eşleşmemiş (adaptive cap={adaptive_pool()}, fixed_* cap=kendi toplamı)")
    print(f"DVS MOAT çok-seed | backend={backend_name()} | model={_MODEL} thr={_MODEL_THR} "
          f"| ds={ds} ({W}×{W}×2={n_in}), {ep} ep/görev | bütçe={bud_mode} | seeds={SEEDS}", flush=True)
    print(f"HAVUZ (ön-tahsis capacity → init ölçeği gin/√cap, i>0): {pool_mode}", flush=True)
    Xtr, ytr, Xte, yte = load(ds, False)
    print(f"veri train={Xtr.shape} test={Xte.shape} ({time.time()-t0:.0f}s)", flush=True)

    dbf = _CLI.disc_budget_frac
    if dbf is not None:
        print(f"O1/H-b EK KOL: fixed_disc_frac = bulunan mimari, görev bütçesinin "
              f"%{100*dbf:.1f}'i (KASTEN eşleşmesiz; ana 5 kolun bütçe kapısına girmez)",
              flush=True)
    fsmall, flarge, fprune, adapt, fdisc = [], [], [], [], []
    adapt_eff, fprune_eff, fdisc_eff = [], [], []
    bud_a, bud_s, bud_l, bud_p, bud_d = [], [], [], [], []
    fdfrac, bud_df = [], []
    srch_pct = []
    n_reads, grown_tot = [], []            # O2: karar okuması sayımı + bulunan kapasite
    grow_loop = []                         # P2: büyüme döngüsünün HAM bütçesi (kör dahil)
    ov_seeds = []                          # R2: budama kriteri örtüşme sayımı
    pool_seeds = []                        # K1: tohum başına [a, s, l, p, d] ön-tahsis havuzu
    for s in SEEDS:
        # adaptive ÖNCE. Sabit bütçe modunda task_cap ile; yoksa serbest (bütçesi referans).
        a_a, a_tot, eff, a_bud, a_ncap, a_info = run_adaptive(n_in, Xtr, ytr, Xte, yte, dm,
                                                              ep, s, task_cap=task_cap)
        # fixed'ların bütçesi: sabit modda [task_cap]×görev; serbest modda adaptive'in per-task'ı
        tb = ([task_cap] * len(TASKS)) if task_cap else a_bud.per_task
        grown_block = max(1, int(round(a_tot / len(TASKS))))
        a_s, _n, _e, b_s = run_fixed(12, n_in, Xtr, ytr, Xte, yte, dm, ep, s,
                                     task_budget=tb, pool_cap=pool_cap, label="fixed_small")
        a_l, n_l, _e, b_l = run_fixed(64, n_in, Xtr, ytr, Xte, yte, dm, ep, s,
                                      task_budget=tb, pool_cap=pool_cap, label="fixed_large")
        a_p, _n, e_p, b_p = run_fixed(grown_block, n_in, Xtr, ytr, Xte, yte, dm, ep, s,
                                      task_budget=tb, prune=True, pool_cap=pool_cap,
                                      label="fixed_prune")
        # J1 fixed_discovered: AYNI tohumun adaptive koşumunda bulunan dağılım baştan
        # verilir → arama maliyeti YOK. fixed_prune'dan tek farkı dağılımın üniform
        # değil BULUNAN olması → "tahsis kalitesi" sorusunu izole eder.
        a_d, _n, e_d, b_d = run_fixed(0, n_in, Xtr, ytr, Xte, yte, dm, ep, s,
                                      task_budget=tb, prune=True, blocks=a_info["blocks"],
                                      pool_cap=pool_cap, label="fixed_discovered")
        # O1/H-b: AYNI bulunan mimari, ama görev bütçesinin yalnız dbf katı. Adaptive'in
        # nihai-eğitim payına eşitlenirse "arama israf mı, yoksa nihai eğitim mi az kaldı?"
        # sorusu üç yönlü okunur (adaptive >, ≈, < bu kol).
        a_df = e_df = b_df_tot = None
        if dbf is not None:
            tb_f = [max(1, int(round(t * dbf))) for t in tb]
            a_df, _n, e_df, b_df = run_fixed(0, n_in, Xtr, ytr, Xte, yte, dm, ep, s,
                                             task_budget=tb_f, prune=True,
                                             blocks=a_info["blocks"], pool_cap=pool_cap,
                                             label="fixed_disc_frac")
            b_df_tot = b_df.total
            fdfrac.append(a_df); bud_df.append(b_df_tot)
        # K1: bütçe gibi HAVUZ da raporlanır (init ölçeği buradan gelir)
        pools = [adaptive_pool(), fixed_pool(12, None, pool_cap), fixed_pool(64, None, pool_cap),
                 fixed_pool(grown_block, None, pool_cap), fixed_pool(0, a_info["blocks"], pool_cap)]
        pool_seeds.append(pools)
        fsmall.append(a_s); flarge.append(a_l); fprune.append(a_p); adapt.append(a_a)
        fdisc.append(a_d)
        adapt_eff.append(eff); fprune_eff.append(e_p); fdisc_eff.append(e_d)
        bud_a.append(a_bud.total); bud_s.append(b_s.total)
        bud_l.append(b_l.total); bud_p.append(b_p.total); bud_d.append(b_d.total)
        srch_pct.append(a_info["search_pct"])
        n_reads.append(a_info["reads"]); grown_tot.append(a_info["grown_total"])
        grow_loop.append(a_info["grow_loop"])
        ov_seeds.append(a_info["prune_overlap"])
        if _CLI.json:                    # I3: bu tohumu JSONL'e ekle (chunk birleştirme)
            agg.append_jsonl(_CLI.json, {
                "seed": s, "grow_mode": os.environ.get("NOWA_GROW_MODE", "acc"),
                "adaptive": round(a_a, 4), "fixed_small": round(a_s, 4),
                "fixed_large": round(a_l, 4), "fixed_prune": round(a_p, 4),
                "fixed_discovered": round(a_d, 4),
                "adapt_eff": eff, "fprune_eff": e_p, "fdisc_eff": e_d, "n_cap": a_ncap,
                "bud_a": a_bud.total, "bud_s": b_s.total, "bud_l": b_l.total,
                "bud_p": b_p.total, "bud_d": b_d.total,
                # J1/J2: bulunan tahsis + arama/eğitim ayrımı (reprodüksiyon için)
                "discovered_blocks": a_info["blocks"],
                "discovered_effective": a_info["effective"],
                "search_budget": a_info["search"], "train_budget": a_info["train"],
                "search_pct": a_info["search_pct"],
                # O2: arama takvimi + KARAR OKUMASI sayımı (birincil metriğin sürücüsü)
                "strategy": a_info["strategy"], "reads": a_info["reads"],
                "reads_per_task": a_info["reads_per_task"],
                "grown_total": a_info["grown_total"],
                # P2: kör takvim (varsa) + gizlenmeyen büyüme-döngüsü bütçesi
                "blind_blocks": a_info["blind_blocks"], "grow_loop": a_info["grow_loop"],
                # R2: budama kriteri + iki kriterin boy-eşleşmeli örtüşme SAYIMI
                "prune_crit": a_info["prune_crit"], "prune_overlap": a_info["prune_overlap"],
                # K1: init ölçeğini belirleyen ön-tahsis havuzu (a/s/l/p/d)
                "pool_match": bool(_CLI.pool_match), "pools": pools,
                # O1/H-b: EK kol (varsa) — KASTEN eşleşmesiz bütçe, ayrı raporlanır
                **({"fixed_disc_frac": round(a_df, 4), "fdfrac_eff": e_df,
                    "bud_df": b_df_tot, "disc_budget_frac": dbf} if dbf is not None else {})})
        if dbf is not None:
            print(f"      [H-b] fixed_disc_frac={a_df:.3f}@{e_df} bütçe={b_df_tot} "
                  f"(%{100*b_df_tot/max(1,a_bud.total):.1f} of adaptive)  "
                  f"Δ(adapt−disc_frac)={a_a-a_df:+.3f}", flush=True)
        print(f"  >>> seed {s}: fixed_small={a_s:.3f}  fixed_large={a_l:.3f}@{n_l}  "
              f"fixed_prune={a_p:.3f}@{e_p}  fixed_discovered={a_d:.3f}@{e_d}  "
              f"NOW-A_adaptive={a_a:.3f}@{eff}  "
              f"Δ(adapt−disc)={a_a-a_d:+.3f} Δ(disc−prune)={a_d-a_p:+.3f}  "
              f"arama=%{a_info['search_pct']:.1f}  "
              f"bütçe[a/s/l/p/d]={a_bud.total}/{b_s.total}/{b_l.total}/{b_p.total}/{b_d.total}  "
              f"havuz[a/s/l/p/d]={'/'.join(str(x) for x in pools)}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    fl = np.array(flarge, np.float64); ad = np.array(adapt, np.float64)
    fp = np.array(fprune, np.float64); fd = np.array(fdisc, np.float64)
    pf, flo, fhi = st.bootstrap_ci(fl); pa, alo, ahi = st.bootstrap_ci(ad)
    print("\n" + "=" * 74)
    print(f"DVS class-IL MOAT — {len(SEEDS)} seed, EŞLEŞMİŞ + BÜTÇE-EŞLEŞMELİ "
          f"(gerçek DVS128, thr={_MODEL_THR})")
    print(f"  fixed_small   her seed: {[round(x,3) for x in fsmall]}")
    print(f"  fixed_large   her seed: {[round(x,3) for x in flarge]}  → {st.fmt_ci(pf, flo, fhi)} @320")
    print(f"  fixed_prune   her seed: {[round(x,3) for x in fprune]}  "
          f"@{int(np.mean(fprune_eff))} etkin (üniform + AYNI apoptoz)")
    print(f"  fixed_discovered her seed: {[round(x,3) for x in fdisc]}  "
          f"@{int(np.mean(fdisc_eff))} etkin (BULUNAN dağılım baştan verildi, arama YOK)")
    print(f"  NOW-A_adaptive her seed: {[round(x,3) for x in adapt]}  → {st.fmt_ci(pa, alo, ahi)} "
          f"@{int(np.mean(adapt_eff))} etkin")
    print(f"\n  BÜTÇE (learn=True örnek, ortalama): adaptive={int(np.mean(bud_a))} "
          f"fixed_small={int(np.mean(bud_s))} fixed_large={int(np.mean(bud_l))} "
          f"fixed_prune={int(np.mean(bud_p))} fixed_discovered={int(np.mean(bud_d))}")
    _b = [np.mean(bud_a), np.mean(bud_s), np.mean(bud_l), np.mean(bud_p), np.mean(bud_d)]
    spread = max(_b) / max(1.0, min(_b))
    ok = "✓ eşleşme tuttu" if spread <= 1.05 else "✗ EŞLEŞME BOZUK — tablo GEÇERSİZ"
    print(f"  Bütçe yayılımı = {spread:.3f}× ({ok}; kabul eşiği ≤1.05)")
    # K1: HAVUZ muhasebesi — init ölçeği `gin/√cap` olduğu için havuz oranı doğrudan
    # ağırlık-ölçeği oranına (√) çevrilir; bütçe gibi tabloya yazılır.
    _pl = np.array(pool_seeds, np.float64)
    p_a, p_f = float(_pl[:, 0].mean()), float(_pl[:, 1:].mean())
    p_spread = max(_pl.mean(0)) / max(1.0, min(_pl.mean(0)))
    scale_ratio = float(np.sqrt(p_spread))
    pok = ("✓ havuz eşleşti (init ölçeği aynı)" if p_spread <= 1.001
           else f"⚠ HAVUZ EŞLEŞMEMİŞ → init ölçeği {scale_ratio:.3f}× farklı (engineering methodology rule)")
    print(f"  HAVUZ (capacity, ortalama): adaptive={int(p_a)} fixed_*={int(p_f)} "
          f"→ yayılım {p_spread:.3f}× ({pok})")
    # J2: adaptive'in bütçesinin ne kadarı ARAMAYA gitti (fixed_* için bu %0'dır)
    print(f"  ARAMA MALİYETİ (yalnız adaptive): toplam bütçenin %{np.mean(srch_pct):.1f}'i "
          f"(tohum başına {[round(x,1) for x in srch_pct]}); fixed_* için %0.0")
    # O2: BİRİNCİL metrik — karar okuması bir SAYIMdır (arena gürültüsünden bağımsız).
    # "Bulunan kapasite" hemen yanında durur: ucuz arama şişkin/kötü mimari bulabilir.
    print(f"  ARAMA TAKVİMİ = {os.environ.get('NOWA_SEARCH_STRATEGY','baseline')} | "
          f"karar okuması = {np.mean(n_reads):.1f}/koşum ({np.mean(n_reads)/len(TASKS):.2f}/görev) | "
          f"bulunan kapasite = {np.mean(grown_tot):.0f} nöron "
          f"(tohum başına okuma {n_reads})")
    # R2: BUDAMA KRİTERİ — birincil metrik bir SAYIMdır (M1 çözünürlük uyarısından bağımsız).
    _ka = sum(o["k_act"] for o in ov_seeds); _km = sum(o["k_mag"] for o in ov_seeds)
    _ov = sum(o["overlap_k"] for o in ov_seeds); _nn = sum(o["n"] for o in ov_seeds)
    if _nn:
        print(f"  BUDAMA KRİTERİ = {os.environ.get('NOWA_PRUNE_CRIT','act')} | aday {_nn} nöron | "
              f"act {_ka} ({100*_ka/_nn:.1f}%) vs mag {_km} ({100*_km/_nn:.1f}%) buduyor | "
              f"boy-eşleşmeli örtüşme {_ov}/{max(1,_ka)} = %{100*_ov/max(1,_ka):.1f} "
              f"(rastgele beklenti %{100*_ka/_nn:.1f})")
    if int(np.sum(n_reads)) == 0:
        # P2: kör takvimde karar okuması SIFIRdır (sayım → kesin). Ama büyüme
        # döngüsünün bütçesi kaybolmaz; muhasebe ifadesi olduğu açıkça yazılır.
        print(f"  ⚠ KÖR TAKVİM: karar okuması = 0 (sayım) → arama payı %0. Kademeli "
              f"büyütmenin\n    döngü-içi bütçesi ortalama {int(np.mean(grow_loop))} "
              f"(%{100*np.mean(grow_loop)/max(1.0, np.mean(bud_a)):.1f}) olarak DURUYOR; "
              f"kaybolan yalnız 'arama' ETİKETİdir.")
    print()
    for rival_name, rival in (("fixed_large", fl), ("fixed_prune", fp),
                              ("fixed_discovered", fd)):
        diff = st.paired_bootstrap_diff(ad, rival)
        wil = st.wilcoxon_signed_rank(ad, rival)
        zero = "0 dışı ✓ (anlamlı)" if diff["excludes_zero"] else "0 içeriyor (DÜRÜST-NEGATİF)"
        print(f"  Eşleşmiş (adaptive − {rival_name}): Δ={diff['mean_diff']:+.3f} "
              f"CI[{diff['ci_lo']:.3f}, {diff['ci_hi']:.3f}] ({zero}); "
              f"Wilcoxon p={wil['p_two_sided']:.4f} "
              f"(n={wil['n_effective']}, min p={wil['min_two_sided_p']:.4f})")
    # J1 KARAR SATIRI: tahsis kalitesi = fixed_discovered − fixed_prune (ikisinde de
    # arama yok, ikisinde de aynı apoptoz, ~aynı toplam kapasite; tek fark DAĞILIM).
    dd = st.paired_bootstrap_diff(fd, fp)
    wd = st.wilcoxon_signed_rank(fd, fp)
    zd = "0 dışı ✓ (anlamlı)" if dd["excludes_zero"] else "0 içeriyor (DÜRÜST-NEGATİF)"
    print(f"  ⭐ TAHSİS KALİTESİ (fixed_discovered − fixed_prune): Δ={dd['mean_diff']:+.3f} "
          f"CI[{dd['ci_lo']:.3f}, {dd['ci_hi']:.3f}] ({zd}); "
          f"Wilcoxon p={wd['p_two_sided']:.4f} (n={wd['n_effective']}, "
          f"min p={wd['min_two_sided_p']:.4f})")
    if not dd["excludes_zero"]:
        sc = ("SENARYO 1 — tahsis NÖTR: bulunan dağılım üniforma denk. adaptive ikisinin de "
              "altındaysa kayıp ARAMA MALİYETİdir (NAS-benzeri, tek seferlik).")
    elif dd["mean_diff"] > 0:
        sc = ("SENARYO 2 — bulunan tahsis ÜNİFORMDAN İYİ: talep-güdümlü tahsis gerçek bir "
              "kazanç sağlıyor; mevcut arama prosedürü onu yiyor.")
    else:
        sc = ("SENARYO 3 — non-üniform tahsisin KENDİSİ kötü: mevcut yazım doğrulanır, "
              "mekanizma iddiası düşer (dürüst negatif).")
    print(f"  → {sc}")
    if dbf is not None:                     # O1/H-b: üç yönlü okuma
        fdf = np.array(fdfrac, np.float64)
        hb = st.paired_bootstrap_diff(ad, fdf); wh = st.wilcoxon_signed_rank(ad, fdf)
        zh = "0 dışı ✓" if hb["excludes_zero"] else "0 içeriyor (NULL)"
        print(f"\n  ⭐ O1/H-b: fixed_disc_frac (aynı mimari, bütçenin %{100*dbf:.1f}'i) "
              f"= {np.mean(fdf):.3f} ± {np.std(fdf):.3f}  "
              f"[bütçe ort={int(np.mean(bud_df))} vs adaptive {int(np.mean(bud_a))}]")
        print(f"     Δ(adaptive − fixed_disc_frac) = {hb['mean_diff']:+.3f} "
              f"CI[{hb['ci_lo']:.3f}, {hb['ci_hi']:.3f}] ({zh}); p={wh['p_two_sided']:.4f}")
        print("     Okuma: Δ≈0 → arama-fazı eğitimi NET SIFIR değerde (sorun 'nihai eğitime "
              "az kalması') = H-b;\n            Δ>0 → taşınan ağırlıklar değer taşıyor "
              "(kısmi kredi); Δ<0 → arama AKTİF ZARARLI = H-a.")
    print(f"\n  Okuma: adaptive ~{int(np.mean(adapt_eff))} etkin nöron (vs fixed_large 320) "
          f"kullanıyor ve kapasiteyi ÖNCEDEN bilmiyor. fixed_prune adaptive'e denk "
          f"çıkarsa\n  taşıyıcı mekanizma büyüt-sonra-buda, talep-güdümlü tahsis DEĞİL "
          f"(sentetik arenadaki bulgunun aynısı). fixed_discovered ikisini ayırır:\n"
          f"  adaptive ile AYNI mimariyi arama maliyeti ÖDEMEDEN eğitir.")
    print("=" * 74)


if __name__ == "__main__":
    main()
