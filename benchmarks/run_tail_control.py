import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
r"""
K3 — "SON GÖREVE AZ NÖRON AÇ" hipotezinin sınanması (post-hoc örüntü → kontrollü test).

NEDEN. J1b'de post-hoc bir örüntü göze çarptı: tohum 4'te küçük bloğu (48) SON göreve
taşımak 0.360 → 0.477 yaptı. Hipotez: `fixed_discovered`/`fixed_shuffled` kolları
arasındaki oynama "hangi görev ne kadar istiyor"dan DEĞİL, çok daha basit bir kuraldan
geliyor olabilir:

  (H-tail) "SON göreve az yeni nöron aç." Geç eklenen nöron az eğitim alır (kalan bütçe
           kısadır) ve tek-head class-IL'de yarı-eğitilmiş yeni kanallar eski sınıfların
           logit'lerini bozar. Doğruysa self-sizing'in görünen faydası bir SIRALAMA
           kuralına iner ve `fixed_*` baseline'larına BEDAVAYA eklenebilir.

⚠ Bu bir HİPOTEZDİR, bulgu değil: n = 6'da sınanmadı, tek bir tohumdan (post-hoc) geldi.
`engineering methodology contract` md. 4 gereği hakemden önce kendimiz koşuyoruz. **Null çıkarsa öyle yazılır —
"hipotez elendi" de bir sonuçtur.**

KONTROL. İki kol, TOPLAM KAPASİTE SABİT, bütçe ve apoptoz kuralı birebir aynı:

  uniform   : [b, b, b, b, b]                (= `fixed_prune`, J1'deki üniform kol)
  tail_half : [b', b', b', b', ~b'/2]        (son göreve YARIM blok, 4b' + b'/2 = 5b)

Tek değişen şey son görevin payıdır. `tail_half > uniform` ise H-tail desteklenir ve
"az yeni nöron aç" kuralı sabit baseline'lara eklenebilir; CI 0'ı içeriyorsa hipotez
elenir (n = 6'nın gücüyle sınırlı bir eleme).

Toplam kapasite J1/K1a koşumunun JSONL'inden okunur (`discovered_blocks` toplamı →
`b = round(toplam/5)`, `run_moat_multiseed`'in `grown_block`'uyla AYNI tanım) →
tohum eşleşmesi garanti ve adaptive yeniden koşulmaz.

Kullanım (her shell'de aynı):
    python run_tail_control.py --jsonl k1_poolmatched.jsonl --model ssm2 --thr 0.5 \
        --gpu 1 --dvs-dir C:/dvsdata --fixed-budget 44000 --pool-match \
        --out k3_tail_control.log
"""
import argparse
import time

import _console_utf8  # noqa: F401

# --- Shell-bağımsız CLI: HEAVY import'lardan ÖNCE env uygula (G1 deseni) -------
from moat_cli import add_moat_args, apply_env, install_out
_p = argparse.ArgumentParser(description="K3: üniform vs son-göreve-yarım-blok")
_p.add_argument("--jsonl", required=True, help="J1/K1a koşumunun JSONL'i (discovered_blocks içermeli)")
_p.add_argument("--json-out", default=None, help="tohum sonucunu bu JSONL'e EKLE")
_p.add_argument("--pool-match", action="store_true",
                help="K1: iki kol da adaptive'in ön-tahsis havuzuyla kurulsun")
add_moat_args(_p)
_CLI = _p.parse_args()
apply_env(_CLI)

import numpy as np

import moat_aggregate as agg
import stats as st
from run_dvs_moat import (FIXED_BUDGET, NB, SENSOR, TASKS, _MODEL, _MODEL_THR,
                          adaptive_pool, fixed_pool, load, run_fixed)
from snn_gpu import backend_name


def tail_half_blocks(total, n_tasks=None):
    """TOPLAM SABİT kalacak şekilde son göreve ~yarım blok veren dağılım.

    4·b' + b'/2 = total ⇒ b' = total/4.5; son blok artıkla kapatılır ki toplam
    ÜNİFORM kolla BİREBİR aynı olsun (kapasite bir confound olmasın).
    Genel n görev için: (n−1)·b' + b'/2 = total.
    """
    n = len(TASKS) if n_tasks is None else n_tasks
    b2 = int(round(total / (n - 0.5)))
    head = [b2] * (n - 1)
    last = total - sum(head)
    if last < 1:                      # dejenere (çok küçük toplam) → kontrol geçersiz
        return None
    return head + [last]


def main():
    install_out(_CLI.out)
    recs = agg.load_jsonl(_CLI.jsonl)
    recs = [r for r in recs if "discovered_blocks" in r]
    if not recs:
        raise SystemExit(f"{_CLI.jsonl} içinde `discovered_blocks` yok — J1/K1a JSONL'i verin.")
    ds = int(_os.environ.get("MOAT_DS", "8"))
    ep = int(_os.environ.get("MOAT_EP", "12"))      # sabit bütçede ATIL (engineering methodology rule)
    W = SENSOR // ds; n_in = W * W * 2
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    task_cap = (FIXED_BUDGET // len(TASKS)) if FIXED_BUDGET > 0 else None
    if task_cap is None:
        raise SystemExit("--fixed-budget verilmeli (J1/K1a ile aynı: 44000).")
    pool_cap = adaptive_pool() if _CLI.pool_match else None
    t0 = time.time()
    print(f"K3 — 'SON GÖREVE AZ NÖRON AÇ' hipotezi | backend={backend_name()} | "
          f"model={_MODEL} thr={_MODEL_THR} | ds={ds} ({W}×{W}×2={n_in}) | "
          f"SABİT BÜTÇE={FIXED_BUDGET} (görev başı {task_cap}) | "
          f"havuz={'EŞLEŞMİŞ ' + str(pool_cap) if pool_cap else 'kol-başına kendi toplamı'} | "
          f"tohumlar={[r['seed'] for r in recs]}", flush=True)
    Xtr, ytr, Xte, yte = load(ds, False)
    print(f"veri train={Xtr.shape} test={Xte.shape} ({time.time()-t0:.0f}s)", flush=True)

    tb = [task_cap] * len(TASKS)
    uni, tail, seeds = [], [], []
    for r in recs:
        s = r["seed"]
        total = int(sum(r["discovered_blocks"]))
        b = max(1, int(round(total / len(TASKS))))
        u_blocks = [b] * len(TASKS)              # = fixed_prune'un üniform kolu
        t_blocks = tail_half_blocks(sum(u_blocks))
        if t_blocks is None:
            print(f"  >>> seed {s}: toplam {total} çok küçük — kontrol dışı", flush=True)
            continue
        a_u, _n, e_u, b_u = run_fixed(0, n_in, Xtr, ytr, Xte, yte, dm, ep, s,
                                      task_budget=tb, prune=True, blocks=u_blocks,
                                      pool_cap=pool_cap)
        a_t, _n, e_t, b_t = run_fixed(0, n_in, Xtr, ytr, Xte, yte, dm, ep, s,
                                      task_budget=tb, prune=True, blocks=t_blocks,
                                      pool_cap=pool_cap)
        uni.append(a_u); tail.append(a_t); seeds.append(s)
        pools = (fixed_pool(0, u_blocks, pool_cap), fixed_pool(0, t_blocks, pool_cap))
        if _CLI.json_out:
            agg.append_jsonl(_CLI.json_out, {
                "seed": s, "uniform_blocks": u_blocks, "tail_blocks": t_blocks,
                "fixed_uniform": round(a_u, 4), "fixed_tail_half": round(a_t, 4),
                "uni_eff": e_u, "tail_eff": e_t, "bud_u": b_u.total, "bud_t": b_t.total,
                "pools": list(pools), "pool_match": bool(_CLI.pool_match)})
        print(f"  >>> seed {s}: üniform={u_blocks} → {a_u:.3f}@{e_u}  |  "
              f"son-yarım={t_blocks} → {a_t:.3f}@{e_t}  Δ(yarım−üniform)={a_t-a_u:+.3f}  "
              f"kapasite[u/t]={sum(u_blocks)}/{sum(t_blocks)}  "
              f"bütçe[u/t]={b_u.total}/{b_t.total}  havuz[u/t]={pools[0]}/{pools[1]}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    if len(uni) < 2:
        print("\n⚠ İki tohumdan az geçerli kontrol var — CI raporlanmıyor.", flush=True)
        return
    U = np.array(uni, np.float64); T = np.array(tail, np.float64)
    diff = st.paired_bootstrap_diff(T, U)
    wil = st.wilcoxon_signed_rank(T, U)
    print("\n" + "=" * 74)
    print(f"K3 — 'SON GÖREVE AZ NÖRON AÇ' hipotezi ({len(seeds)} tohum {seeds})")
    print("=" * 74)
    print(f"  fixed_uniform   her seed: {[round(x,3) for x in uni]}  → {U.mean():.3f} ± {U.std():.3f}")
    print(f"  fixed_tail_half her seed: {[round(x,3) for x in tail]}  → {T.mean():.3f} ± {T.std():.3f}")
    print(f"  Bütçe: her iki kol da görev başına {task_cap}; TOPLAM KAPASİTE kol başına eşit.")
    zero = "0 dışı ✓ (anlamlı)" if diff["excludes_zero"] else "0 içeriyor (DÜRÜST-NEGATİF)"
    pos = int(np.sum(T > U))
    print(f"\n  Eşleşmiş (son-yarım − üniform): Δ={diff['mean_diff']:+.3f} "
          f"CI[{diff['ci_lo']:.3f}, {diff['ci_hi']:.3f}] ({zero}); "
          f"{pos}/{len(seeds)} tohum pozitif; Wilcoxon p={wil['p_two_sided']:.4f} "
          f"(n={wil['n_effective']}, min p={wil['min_two_sided_p']:.4f})")
    if diff["excludes_zero"] and diff["mean_diff"] > 0:
        read = ("H-TAIL DESTEKLENDİ: son göreve az nöron açmak ölçülebilir kazanç veriyor. "
                "Self-sizing'in görünen faydası bu SIRALAMA kuralına iniyor olabilir ve "
                "kural fixed_* baseline'larına BEDAVAYA eklenebilir → moat daralır.")
    elif diff["excludes_zero"]:
        read = ("TERS YÖN: son göreve az nöron açmak ZARARLI. Hipotez elendi; ayrıca "
                "'geç eklenen nöron az eğitim alır' okuması bu arenada yanlış.")
    else:
        read = ("HİPOTEZ ELENDİ (null): son görevin payını yarıya indirmek ölçülebilir bir "
                "fark yaratmıyor. J1b'deki tohum-4 örüntüsü n=6'da TEKRARLANMIYOR — "
                "post-hoc bir gözlemdi. ⚠ Eleme n=6'nın gücüyle sınırlıdır.")
    print(f"  Okuma: {read}")
    print("=" * 74)


if __name__ == "__main__":
    main()
