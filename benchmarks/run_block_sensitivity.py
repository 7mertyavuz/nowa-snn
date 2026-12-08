import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
r"""
M1 — ÖLÇÜM ÇÖZÜNÜRLÜĞÜ: bu arena ±0.05'lik farkları ölçebiliyor mu?

SORU. L2 (`run_l2_seed4_probe.py`, `l2_seed4_probe.log`) tohum 4'te bütçe ve havuz
SABİTKEN yalnız üniform blok boyutunu ±2 nöron oynattı ve doğruluk 0.155 ↔ 0.439
arasında gezindi (yayılım 0.284). Karar istatistiklerimiz ±0.05 mertebesinde. Yani
tohum-İÇİ konfigürasyon gürültüsü ölçtüğümüz etkiden ~6× büyük — AMA bu tek bir
tohumda ölçüldü. Uçurum tohum 4'e mi özgü, yoksa arenanın geneli mi?

NEDEN n ARTIRMAK BUNU ÇÖZMEZ. Tohum ortalaması tohumlar-ARASI varyansı örnekler.
Blok boyutu ise her tohumda adaptive'in toplamından TÜRETİLMİŞ tek bir değerdir
(`grown_block = round(a_tot/5)`) ve o değerin ±2 komşusu bambaşka bir sonuç
veriyor. Her tohumun ölçümü kendi içinde bir uçurum kenarından çekilmiş TEK bir
örnektir; raporlanan CI'lar bu ekseni HİÇ içermez. Konfigürasyon varyansı tohum
varyansından AYRI bir eksendir.

BU SCRIPT. L2 probe'unu her tohuma genelleştirir: tohum s için o tohumun kendi blok
boyutunun etrafında `--offsets` (varsayılan −4, −2, 0, +2, +4) tarar; BÜTÇE ve HAVUZ
sabit tutulur (K1a/L3 protokolü: `--fixed-budget 44000 --pool-match`). Ölçülen metrik
TOHUM-İÇİ YAYILIM = max(ACC) − min(ACC).

⚠ Bu bir KARŞILAŞTIRMA değil, tek kolun duyarlılık taramasıdır: her koşum aynı sabit
bütçeyi (`--fixed-budget/5` görev başına) harcar; bütçe ve havuz sütunları basılır.

BLOK BOYUTU NEREDEN GELİYOR. `grown_block` adaptive'in bulduğu toplamdan türetilir.
Adaptive'i yeniden koşmak yerine K1a/L3'ün KAYDEDİLMİŞ `discovered_blocks`'u okunur
(`--from-jsonl`, varsayılan `k1_pool_12seed.jsonl`) → (a) 12 fazladan adaptive koşumu
gerekmez, (b) merkez nokta K1a/L3'ün BİREBİR aynı konfigürasyonudur. Bu ikincisi
ayrıca bir GEÇERLİLİK KAPISI'dır: offset=0'daki ACC, JSONL'e yazılmış `fixed_prune`
değerini birebir üretmelidir; üretmiyorsa tarama geçersizdir ve ⚠ basılır.

KOLLAR (`--arm`):
  prune       — üniform blok b+off (K1a `fixed_prune`; L2 probe'un genellemesi)
  discovered  — bulunan dağılımın her bloğu +off (K1a `fixed_discovered`). Toplam
                kapasite değişimi üniform kolla AYNIdır (5×off), yani iki kol
                karşılaştırılabilir bir pertürbasyon görür. M2 bunu kullanır.

Çalıştır (her shell'de aynı):
    python run_block_sensitivity.py 0 1 2 3 4 5 6 7 8 9 10 11 --model ssm2 --thr 0.5 \
      --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 \
      --pool-match --json block_sens.jsonl
    python run_block_sensitivity.py --aggregate block_sens.jsonl --out block_sens.log
"""
import argparse
import json
import time

import _console_utf8  # noqa: F401

from moat_cli import add_moat_args, apply_env, install_out

_p = argparse.ArgumentParser(description="M1: tohum-içi blok duyarlılığı (ölçüm çözünürlüğü)")
_p.add_argument("seeds", nargs="*", type=int, help="tohum listesi (varsayılan 0..11)")
_p.add_argument("--offsets", type=int, nargs="*", default=[-4, -2, 0, 2, 4],
                help="blok boyutuna eklenecek offset'ler (varsayılan -4 -2 0 2 4)")
_p.add_argument("--arm", choices=["prune", "discovered"], default="prune",
                help="taranan kol: prune=üniform blok, discovered=bulunan dağılım (M2)")
_p.add_argument("--from-jsonl", default="k1_pool_12seed.jsonl",
                help="tohum başına discovered_blocks kaynağı (K1a/L3 kaydı)")
_p.add_argument("--pool-match", action="store_true",
                help="K1: fixed_* adaptive'in havuzuyla kurulsun (K1a/L3 protokolü)")
_p.add_argument("--json", default=None, help="her (tohum, offset) sonucunu bu JSONL'e EKLE")
_p.add_argument("--aggregate", default=None, help="biriken JSONL'i oku, yayılım raporu bas, çık")
_p.add_argument("--block-avg", default=None, metavar="MOAT_JSONL",
                help="M2: verilen moat JSONL'inin karar satırlarını BLOK-ORTALAMALI "
                     "yeniden hesapla (nokta verisi --aggregate'ten), yan yana bas, çık")
add_moat_args(_p)
_CLI = _p.parse_args()
apply_env(_CLI)

import numpy as np  # noqa: E402

# ---------------------------------------------------------------- saf veri katmanı
DECISION_SCALE = 0.05      # karar istatistiklerinin mertebesi (L3: -0.075 … +0.030)
HI, LO = 0.15, 0.05        # M1 senaryo eşikleri (uçurum genel / tohum-4'e özgü)


def load_points(path):
    """(tohum, kol, offset) → kayıt. `moat_aggregate.load_jsonl`'den FARKLI: orada
    aynı tohumun ikinci satırı birincisini geçersiz kılar (yeniden koşum sözleşmesi);
    burada aynı tohumun BİRDEN ÇOK blok noktası KASITLIDIR ve hepsi tutulur.
    Aynı (tohum, kol, offset) iki kez yazılırsa yine SONuncusu geçerlidir."""
    by_key = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                by_key[(r["seed"], r.get("arm", "prune"), r["offset"])] = r
    return [by_key[k] for k in sorted(by_key)]


def spread_summary(records, arm="prune"):
    """Tohum-içi yayılım istatistiği. Döndürür: per_seed (tohum başına satır) +
    yayılımın medyanı/dağılımı + karar mertebesine (±0.05) oran + senaryo."""
    recs = [r for r in records if r.get("arm", "prune") == arm]
    by_seed = {}
    for r in recs:
        by_seed.setdefault(r["seed"], []).append(r)
    per_seed = []
    for s in sorted(by_seed):
        rows = sorted(by_seed[s], key=lambda r: r["offset"])
        accs = np.array([r["acc"] for r in rows], float)
        ctr = [r["acc"] for r in rows if r["offset"] == 0]
        ref = [r.get("recorded_acc") for r in rows if r["offset"] == 0]
        ref = ref[0] if ref else None
        per_seed.append({
            "seed": s, "block": rows[0]["base_block"],
            "offsets": [r["offset"] for r in rows],
            "accs": [r["acc"] for r in rows],
            "spread": float(accs.max() - accs.min()),
            "mean": float(accs.mean()), "std": float(accs.std()),
            "center": (float(ctr[0]) if ctr else None),
            "center_bias": (float(ctr[0] - accs.mean()) if ctr else None),
            "recorded": ref,
            "reproduces": (None if (not ctr or ref is None)
                           else bool(abs(ctr[0] - ref) < 1e-3)),
            "budgets": sorted({r["budget"] for r in rows}),
            "pools": sorted({r["pool"] for r in rows}),
        })
    sp = np.array([p["spread"] for p in per_seed], float)
    out = {"arm": arm, "n": len(per_seed), "per_seed": per_seed,
           "seeds": [p["seed"] for p in per_seed]}
    if len(sp):
        out.update(median=float(np.median(sp)), mean=float(sp.mean()),
                   lo=float(sp.min()), hi=float(sp.max()),
                   q25=float(np.percentile(sp, 25)), q75=float(np.percentile(sp, 75)),
                   ratio=float(np.median(sp) / DECISION_SCALE),
                   n_above_hi=int((sp >= HI).sum()), n_below_lo=int((sp <= LO).sum()))
        out["scenario"] = _scenario(out["median"])
        out["var"] = variance_split(per_seed)
    # muhasebe: bütçe ve havuz TÜM noktalarda sabit olmalı (yoksa tarama geçersiz)
    allb = sorted({b for p in per_seed for b in p["budgets"]})
    allp = sorted({q for p in per_seed for q in p["pools"]})
    out["budget_spread"] = (max(allb) / max(1, min(allb))) if allb else 1.0
    out["pool_spread"] = (max(allp) / max(1, min(allp))) if allp else 1.0
    out["repro_fail"] = [p["seed"] for p in per_seed if p["reproduces"] is False]
    out["repro_checked"] = [p["seed"] for p in per_seed if p["reproduces"] is not None]
    return out


def variance_split(per_seed):
    """VARYANS AYRIŞTIRMASI — "yayılım 0.123" ifadesini karar-ilgili hale getirir.

    Tek-noktalı bir tohum değeri μ_tohum + ε_konfig'tir. Tek-yönlü ayrıştırma:
      σ_k² (KONFİGÜRASYON) = tohum-içi varyansların havuzlanmışı
      σ_t² (TOHUM)         = tohum ortalamalarının varyansı − σ_k²/k
    Tablolarda raporlanan tek-noktalı ± = √(σ_t² + σ_k²) — yani içinde tohum
    varyansı SANILAN şeyin bir kısmı aslında konfigürasyon gürültüsüdür.

    ⚠ MODEL VARSAYIMI (dürüstlük): offset ızgarası (−4…+4) RASTGELE çekiliş değil,
    sistematik bir taramadır. Bu beş noktayı "deneycinin keyfi seçebileceği blok
    boyutları" uzayından değişilebilir örnekler saymak bir modelleme kararıdır.
    Savunması: seçimin kendisi keyfidir (b = round(a_tot/5) bir yuvarlamadır) ve
    komşular arasında sıralı bir yapı gözlenmiyor (tohum 4: 0.254/0.439/0.155/
    0.439/0.280). σ_t² negatife düşerse 0'a kırpılır (küçük n'de olağan)."""
    k = min(len(p["accs"]) for p in per_seed)
    within = np.array([np.var(p["accs"], ddof=1) for p in per_seed], float)
    means = np.array([p["mean"] for p in per_seed], float)
    s_cfg2 = float(within.mean())
    s_seed2 = max(0.0, float(np.var(means, ddof=1)) - s_cfg2 / k)
    single = float(np.sqrt(s_seed2 + s_cfg2))
    return {"k": k, "sd_config": float(np.sqrt(s_cfg2)), "sd_seed": float(np.sqrt(s_seed2)),
            "sd_single": single, "sd_blockavg": float(np.sqrt(s_seed2 + s_cfg2 / k)),
            "config_share": (s_cfg2 / (s_seed2 + s_cfg2)) if single > 0 else 0.0}


def _scenario(med):
    """M1'in üç senaryosu — hangisinin geçerli olduğu ÖNCEDEN tanımlıdır (docs/M_GOREV_PROMPT.md)."""
    if med >= HI:
        return (1, "ARENA ÇÖZEMİYOR — uçurum GENEL. ±0.05 mertebesindeki farklar bu "
                   "arenada ölçülemez; ilgili karar satırları ASKIYA alınır.")
    if med <= LO:
        return (2, "ARENA KULLANILABİLİR — uçurum tohum 4'e özgü. Tohum 4 aykırı olarak "
                   "işaretlenir (silinmez); karar satırları blok-ortalamalı raporlanır.")
    return (3, "SINIRDA — karar satırları raporlanır ama HER BİRİNE yayılım notu eklenir; "
               "kesinleştirme YAPILMAZ.")


def print_report(records, arm="parametre", title="M1 — TOHUM-İÇİ BLOK DUYARLILIĞI"):
    s = spread_summary(records, arm=arm)
    print("=" * 78)
    print(f"{title}  (kol={s['arm']}, tohumlar={s['seeds']}, n={s['n']})")
    print("=" * 78)
    if not s["n"]:
        print("  (kayıt yok)")
        return s
    offs = s["per_seed"][0]["offsets"]
    head = "".join(f"{o:+d}".rjust(8) for o in offs)
    print(f"{'tohum':>6}{'blok':>6}{head}{'yayılım':>9}{'ort':>7}{'merkez−ort':>12}")
    for p in s["per_seed"]:
        cells = "".join(f"{a:8.3f}" for a in p["accs"])
        cb = f"{p['center_bias']:+12.3f}" if p["center_bias"] is not None else " " * 12
        print(f"{p['seed']:>6}{p['block']:>6}{cells}{p['spread']:9.3f}{p['mean']:7.3f}{cb}")
    print(f"\n  TOHUM-İÇİ YAYILIM (max−min, {len(offs)} blok noktası üzerinden):")
    print(f"    medyan = {s['median']:.3f}   ortalama = {s['mean']:.3f}   "
          f"aralık = {s['lo']:.3f} … {s['hi']:.3f}   [Q25,Q75] = [{s['q25']:.3f}, {s['q75']:.3f}]")
    print(f"    ≥{HI:.2f} olan tohum sayısı = {s['n_above_hi']}/{s['n']}   "
          f"≤{LO:.2f} olan = {s['n_below_lo']}/{s['n']}")
    print(f"\n  ETKİ / GÜRÜLTÜ: karar istatistikleri ±{DECISION_SCALE:.2f} mertebesinde; "
          f"medyan yayılım {s['median']:.3f}\n    → ölçmeye çalıştığımız etki, tek bir "
          f"keyfi konfigürasyon seçiminin ürettiği kaymanın ~1/{s['ratio']:.1f}'i.")
    v = s["var"]
    print(f"\n  VARYANS AYRIŞTIRMASI (tek-yönlü, k={v['k']} nokta/tohum) — asıl karar sayısı:")
    print(f"    σ_KONFİGÜRASYON = {v['sd_config']:.4f}   σ_TOHUM = {v['sd_seed']:.4f}   "
          f"→ oran {v['sd_config']/max(v['sd_seed'],1e-9):.2f}×")
    print(f"    Tablolarda '± tohum' diye raporlanan tek-noktalı sd = {v['sd_single']:.4f}; "
          f"bunun\n    VARYANSININ %{100*v['config_share']:.0f}'i tohum farkı DEĞİL, "
          f"konfigürasyon seçimidir.")
    print(f"    Blok-ortalamalı sd = {v['sd_blockavg']:.4f} (σ_k² k'ya bölünür) → n artırmak "
          f"σ_k'yı\n    AZALTMAZ, yalnız ortalamanın hatasını küçültür; blok-ortalama "
          f"σ_k'nın kendisini küçültür.")
    bok = "✓" if s["budget_spread"] <= 1.05 else "✗ TARAMA GEÇERSİZ"
    pok = "✓" if s["pool_spread"] <= 1.001 else "✗ TARAMA GEÇERSİZ"
    print(f"\n  MUHASEBE: bütçe yayılımı = {s['budget_spread']:.4f} ({bok}; kabul ≤1.05)   "
          f"havuz yayılımı = {s['pool_spread']:.4f} ({pok})")
    if s["repro_checked"]:
        if s["repro_fail"]:
            print(f"  ⚠ GEÇERLİLİK KAPISI DÜŞTÜ: offset=0 kaydedilen K1a/L3 değerini "
                  f"üretmiyor → tohum {s['repro_fail']}.\n    Merkez nokta K1a'nın "
                  f"konfigürasyonu DEĞİL; tarama yorumlanamaz.")
        else:
            key = "fixed_prune" if s["arm"] == "prune" else "fixed_discovered"
            print(f"  ✓ GEÇERLİLİK KAPISI: offset=0, K1a/L3'ün kayıtlı {key} "
                  f"değerini {len(s['repro_checked'])}/{s['n']} tohumda BİREBİR üretti.")
    print(f"\n  → SENARYO {s['scenario'][0]}: {s['scenario'][1]}")
    print("=" * 78)
    return s


# ------------------------------------------------------------------- GPU koşumu
def main():
    install_out(_CLI.out)
    if _CLI.block_avg:                      # M2: blok-ortalamalı karar satırları (GPU yok)
        import moat_aggregate as agg
        if not _CLI.aggregate:
            raise SystemExit("--block-avg ile birlikte --aggregate <nokta.jsonl> gerekir")
        agg.print_block_averaged(agg.load_jsonl(_CLI.block_avg),
                                 agg.load_jsonl_points(_CLI.aggregate))
        return
    if _CLI.aggregate:                      # GPU gerekmez: biriken noktaları özetle
        print_report(load_points(_CLI.aggregate), arm=_CLI.arm,
                     title=f"M1 — TOHUM-İÇİ BLOK DUYARLILIĞI ({_CLI.aggregate})")
        return

    from run_dvs_moat import (FIXED_BUDGET, NB, SENSOR, TASKS, _MODEL, _MODEL_THR,
                              adaptive_pool, fixed_pool, load, run_fixed)
    from snn_gpu import backend_name

    seeds = _CLI.seeds or list(range(12))
    if FIXED_BUDGET <= 0:
        raise SystemExit("--fixed-budget zorunlu (K1a/L3 koşumu 44000 kullandı)")
    # tohum → K1a/L3'ün kaydettiği bulunan dağılım (blok boyutu buradan TÜRETİLİR)
    src = {r["seed"]: r for r in json.load(open(_CLI.from_jsonl, encoding="utf-8"))} \
        if _CLI.from_jsonl.endswith(".json") else \
        {r["seed"]: r for r in (json.loads(ln) for ln in
                                open(_CLI.from_jsonl, encoding="utf-8") if ln.strip())}
    missing = [s for s in seeds if s not in src]
    if missing:
        raise SystemExit(f"{_CLI.from_jsonl} içinde tohum {missing} yok — "
                         f"önce run_moat_multiseed ile üretilmeli")

    task_cap = FIXED_BUDGET // len(TASKS)
    ds = 8
    W = SENSOR // ds; n_in = W * W * 2
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    pool_cap = adaptive_pool() if _CLI.pool_match else None
    t0 = time.time()
    print(f"M1 BLOK DUYARLILIĞI | backend={backend_name()} | model={_MODEL} thr={_MODEL_THR} "
          f"| kol={_CLI.arm} | tohumlar={seeds} | offsets={_CLI.offsets}", flush=True)
    print(f"BÜTÇE=SABİT {FIXED_BUDGET} (görev başı {task_cap}) | HAVUZ="
          f"{'EŞLEŞMİŞ ' + str(pool_cap) if pool_cap else 'eşleşmemiş (kendi toplamı)'} "
          f"| blok kaynağı={_CLI.from_jsonl}", flush=True)
    print("Soru: ±2 nöronluk keyfi bir konfigürasyon seçimi doğruluğu ne kadar kaydırıyor? "
          "(L2'nin tohum-4 taraması → 12 tohuma genelleme)", flush=True)
    Xtr, ytr, Xte, yte = load(ds, False)
    print(f"veri train={Xtr.shape} test={Xte.shape} ({time.time()-t0:.0f}s)", flush=True)

    tb = [task_cap] * len(TASKS)
    for s in seeds:
        rec = src[s]
        disc = list(rec["discovered_blocks"])
        base_block = max(1, int(round(sum(disc) / len(TASKS))))
        recorded = rec.get("fixed_prune" if _CLI.arm == "prune" else "fixed_discovered")
        print(f"  --- tohum {s}: bulunan={disc} toplam={sum(disc)} → "
              f"blok={base_block} (K1a kaydı {_CLI.arm}={recorded})", flush=True)
        for off in _CLI.offsets:
            if _CLI.arm == "prune":
                blk, blocks = base_block + off, None
                if blk <= 0:
                    print(f"  >>> offset={off:+d} ATLANDI (blok ≤ 0)", flush=True)
                    continue
            else:                            # bulunan dağılımın HER bloğu +off
                blk, blocks = 0, [max(1, b + off) for b in disc]
            acc, tot, eff, bud = run_fixed(blk, n_in, Xtr, ytr, Xte, yte, dm, 12, s,
                                           task_budget=tb, prune=True, blocks=blocks,
                                           pool_cap=pool_cap,
                                           label=f"{_CLI.arm}(off={off:+d})")
            pool = fixed_pool(blk, blocks, pool_cap)
            mark = ""
            if off == 0 and recorded is not None:
                ok = abs(acc - recorded) < 1e-3
                mark = f"  ← K1a/L3 noktası ({'✓ birebir' if ok else '⚠ UYUŞMUYOR'})"
            print(f"  >>> tohum {s} offset={off:+d} blok={blk if blocks is None else blocks} "
                  f"(toplam {tot}) ACC={acc:.3f} @{eff} etkin bütçe={bud.total} havuz={pool}"
                  f"{mark}  ({time.time()-t0:.0f}s)", flush=True)
            if _CLI.json:
                import moat_aggregate as agg
                agg.append_jsonl(_CLI.json, {
                    "seed": s, "arm": _CLI.arm, "offset": off,
                    "base_block": base_block, "block": blk, "blocks": blocks,
                    "acc": round(float(acc), 4), "total": int(tot), "effective": int(eff),
                    "budget": int(bud.total), "pool": int(pool),
                    "pool_match": bool(_CLI.pool_match),
                    "recorded_acc": recorded, "discovered_blocks": disc})

    if _CLI.json:
        print()
        print_report(load_points(_CLI.json), arm=_CLI.arm,
                     title=f"M1 — TOHUM-İÇİ BLOK DUYARLILIĞI ({_CLI.json})")


if __name__ == "__main__":
    main()
