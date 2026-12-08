import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
r"""
S2 — EŞLEŞMİŞ KONTRASTIN KONFİGÜRASYON DAYANIKLILIĞI (act − magk = +0.120)

=============================================================================
⚠ BU DOSYA SONUÇLARDAN ÖNCE, AYRI BİR COMMIT'TE KAYDEDİLİR (P2/R2 deseni, `bc865e9`).
  Aşağıdaki ÖN-KAYIT bölümü koşum başlamadan yazılmıştır; sonuçlar ayrı commit'te.
=============================================================================

NEDEN. R2/R2b'nin `act − magk = +0.120` sonucu (n = 24, 23/24 tohum, p < 0.0001,
LOO temiz, bağımsız tohumlarda doğrulanmış) ÜÇ dokümanda şu notla zayıflatıldı:

    "+0.120, M1'in tohum-içi yayılımıyla (0.123) aynı mertebede"

🔴 BU ÇERÇEVELEME GEREKÇESİ YANLIŞ OLABİLİR — ve tam olarak bu, ölçülmesi gereken
şeydir. Karşılaştırılan iki sayı AYNI TASARIM EKSENİNDEN gelmiyor:

  · M1'in 0.123'ü  : TEK bir kolun (`fixed_prune`) doğruluğunun, blok
                     konfigürasyonu ±4 oynatılınca gezindiği aralık —
                     yani EŞLEŞMEMİŞ, tek-kollu bir yayılım.
  · +0.120         : AYNI blok konfigürasyonunda koşan İKİ kolun EŞLEŞMİŞ farkı.

Eşleşmiş tasarımda ortak gürültü İPTAL OLUR. Bir konfigürasyon seçimi her iki kolu
da aynı yöne kaydırıyorsa farkta görünmez. Dolayısıyla doğru soru
*"etki gürültü kadar mı"* DEĞİL:

    >> EŞLEŞMİŞ KONTRAST, KONFİGÜRASYON PERTÜRBASYONUNDA AYAKTA KALIYOR MU? <<

İptal ancak iki kriterin uçurum yapısı BENZERSE tam olur; benzemiyorsa fark da
gezinir. Bu ampirik bir sorudur ve bu script onu ölçer.

TASARIM. R2'nin protokolü aynen korunur — aynı kör takvim (`s5_blind_fixed`
80,112,64,48,48), aynı bütçe (44k), aynı havuz (`--pool-match`), aynı eşik kuralı,
`--grow-passes 1`. TEK EKLENEN eksen: kör takvimin HER bloğuna bir offset eklenir
(`--offsets -4 -2 0 2 4`, M1 ızgarasının aynısı) ve her (tohum, offset) noktasında
İKİ kriter de koşulur. Ölçülen birincil büyüklük:

    d(s, off) = ACC_act(s, off) − ACC_magk(s, off)      (eşleşmiş fark)
    yayılım_d(s) = max_off d(s, off) − min_off d(s, off)

ve bunun yanında KIYAS için aynı ızgarada tek-kollu yayılımlar (M1'in ölçtüğü şey).

⚠ M2 ASİMETRİ UYARISI BURADA GEÇERLİ DEĞİL — ve bu yazılmalıdır. M2'de blok-ortalama
yalnız blok boyutu deneyci tarafından türetilmiş kollara uygulanabiliyordu (`adaptive`
kendi gürültüsünü taşımaya devam ediyordu) → düzeltme asimetrikti. Burada İKİ KOL DA
aynı offset ızgarasında, aynı takvimle koşuyor → ortalama SİMETRİKtir. Yine de
blok-ortalamalı CI'ın DARALACAĞI (σ_k² → σ_k²/k) hatırlanmalı: darlığın kendisi
"kanıt güçlendi" diye okunamaz, okunması gereken şey NOKTA TAHMİNİdir.

──────────────────────────── ÖN-KAYIT (koşum başlamadan) ─────────────────────

G1 (GEÇERLİLİK KAPISI, sonuç değil). offset = 0 noktası, R2'nin kayıtlı
   `r2_crit_act.jsonl` / `r2_crit_magk.jsonl` `adaptive` değerini 12/12 tohumda
   BİREBİR üretmeli (tolerans 1e-3, kayıtlar 4 ondalıkta yuvarlı). Gerekçe: offset 0'da
   takvim R2'nin takviminin AYNISIdır ve eklenen tek şey bir döngüdür. TUTMAZSA
   tarama yorumlanamaz (M1'in geçerlilik kapısının aynısı).

G2 (MUHASEBE). Tüm noktalarda bütçe yayılımı ≤ 1.05, havuz yayılımı ≤ 1.001,
   karar okuması = 0 (kör takvim → arama payı %0).

H1 (BİRİNCİL). Eşleşmiş farkın tohum-içi yayılımının MEDYANI, tek-kollu yayılımın
   medyanından belirgin biçimde KÜÇÜK mü?
   ÖNGÖRÜM (yazan: bu commit, koşumdan önce): **EVET, en az 2× küçük olacak** —
   yani iptal kısmi ama gerçek. Gerekçe: iki kol aynı takvimi, aynı tohumu, aynı
   bütçeyi paylaşıyor; ayrıldıkları tek nokta budama adımında HANGİ nöronun
   seçildiği. Konfigürasyon uçurumunun büyük kısmı (hangi çekiliş, hangi kapasite)
   ikisine de ortak.
   ⚠ Bu bir ÖNGÖRÜdür, kabul ölçütü değil — yanlış çıkarsa aynen yazılır.

H2 (KARAR). +0.120 konfigürasyondan bağımsız mı?
   Karar kuralı (önceden sabit):
   • yayılım_d medyanı ≤ 0.05 (karar mertebesi)  → ✅ DAYANIKLI: üç dokümandaki
     temkinli not YANLIŞ GEREKÇEYLEdir; düzeltilir (silinmez — gerekçesi değişir).
   • 0.05 < medyan < 0.120                        → ⚖ KISMEN: not kalır, ama
     "aynı mertebede" ifadesi eşleşmiş yayılıma göre YENİDEN yazılır.
   • medyan ≥ 0.120                               → ⚠ UYARI HAKLIYDI (gerekçesi
     yine de düzeltilir: doğru kıyas eşleşmiş yayılımdır, M1'in tek-kollusu değil).

H3 (İKİNCİL). Blok-ortalamalı eşleşmiş kontrast (tohum başına 5 offset ortalaması)
   ile tek-noktalı (offset 0) kontrast aynı sonucu mu veriyor?
   ÖNGÖRÜM: **aynı yön, aynı mertebe, ikisi de 0-dışı.** Farklı çıkarsa
   (M2 deseni) sonuç "protokole bağlı" diye raporlanır.

H4 (DÜRÜSTLÜK KAYDI). Bu tarama tohum 0–11'de koşulur — R2'nin KEŞİF tohumları.
   Doğrulama tohumları (12–23) taranmaz (maliyet). Dolayısıyla bu ölçüm
   "+0.120 dayanıklı mı" sorusunu KEŞİF yarısında yanıtlar; doğrulama yarısının
   blok duyarlılığı AÇIK İŞ olarak kalır ve raporda öyle yazılır.

Çalıştır (her shell'de aynı):
    python run_s2_criterion_sens.py 0 1 2 3 4 5 6 7 8 9 10 11 --model ssm2 --thr 0.5 \
      --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 \
      --pool-match --grow-passes 1 --search-strategy s5_blind_fixed \
      --blind-blocks 80,112,64,48,48 --json s2_criterion_sens.jsonl \
      --out s2_criterion_sens.log
    python run_s2_criterion_sens.py --aggregate s2_criterion_sens.jsonl \
      --out s2_criterion_sens.log
"""
import argparse
import json
import time

import _console_utf8  # noqa: F401

from moat_cli import add_moat_args, apply_env, install_out

_p = argparse.ArgumentParser(
    description="S2: budama kriteri EŞLEŞMİŞ kontrastının blok duyarlılığı")
_p.add_argument("seeds", nargs="*", type=int, help="tohum listesi (varsayılan 0..11)")
_p.add_argument("--offsets", type=int, nargs="*", default=[-4, -2, 0, 2, 4],
                help="kör takvimin HER bloğuna eklenecek offset'ler (M1 ızgarası)")
_p.add_argument("--crits", default="act,magk",
                help="karşılaştırılacak iki kriter (varsayılan act,magk)")
_p.add_argument("--ref", default=None, metavar="A=f.jsonl,B=g.jsonl",
                help="G1 geçerlilik kapısı: offset 0'ın birebir üretmesi gereken R2 kayıtları")
_p.add_argument("--pool-match", action="store_true",
                help="K1: fixed_* / havuz adaptive'in capacity'siyle kurulsun")
_p.add_argument("--json", default=None, help="her (tohum, offset, kriter) sonucunu bu JSONL'e EKLE")
_p.add_argument("--aggregate", default=None, help="biriken JSONL'i oku, rapor bas, çık")
add_moat_args(_p)
_CLI = _p.parse_args()
apply_env(_CLI)

import numpy as np  # noqa: E402

import moat_aggregate as agg  # noqa: E402

DECISION_SCALE = 0.05          # karar istatistiklerinin mertebesi
M1_SPREAD = 0.123              # M1'in ölçtüğü TEK-KOLLU tohum-içi yayılım medyanı
R2_EFFECT = 0.120              # R2/R2b'nin eşleşmiş kontrastı (n = 24)


# ------------------------------------------------------------------ saf veri katmanı
def load_points(path):
    """(tohum, kriter, offset) → kayıt. Aynı anahtar iki kez yazılırsa SONuncusu."""
    by_key = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                by_key[(r["seed"], r["crit"], r["offset"])] = r
    return [by_key[k] for k in sorted(by_key)]


def _spread(v):
    v = np.asarray(v, float)
    return float(v.max() - v.min()) if len(v) else float("nan")


def _var_split(per_seed_values):
    """Tek-yönlü varyans ayrıştırması (M1'in `variance_split`'inin aynısı, ama
    KEYFİ bir büyüklük için — burada eşleşmiş FARK için de çağrılır).
    per_seed_values: [[v_off1, v_off2, ...], ...] (tohum başına bir liste)."""
    k = min(len(v) for v in per_seed_values)
    within = np.array([np.var(v, ddof=1) for v in per_seed_values], float)
    means = np.array([np.mean(v) for v in per_seed_values], float)
    s_cfg2 = float(within.mean())
    s_seed2 = max(0.0, float(np.var(means, ddof=1)) - s_cfg2 / k)
    return {"k": k, "sd_config": float(np.sqrt(s_cfg2)), "sd_seed": float(np.sqrt(s_seed2)),
            "sd_single": float(np.sqrt(s_seed2 + s_cfg2)),
            "sd_blockavg": float(np.sqrt(s_seed2 + s_cfg2 / k)),
            "config_share": (s_cfg2 / (s_seed2 + s_cfg2)) if (s_seed2 + s_cfg2) > 0 else 0.0}


def summarize(records, crits=("act", "magk")):
    """Eşleşmiş kontrastın konfigürasyon duyarlılığı. Tam kesişim kullanılır:
    yalnız HER İKİ kriterin de kaydı olan (tohum, offset) noktaları."""
    a, b = crits
    by = {(r["seed"], r["crit"], r["offset"]): r for r in records}
    seeds = sorted({r["seed"] for r in records})
    offs = sorted({r["offset"] for r in records})
    per_seed = []
    for s in seeds:
        rows = [(o, by[(s, a, o)], by[(s, b, o)]) for o in offs
                if (s, a, o) in by and (s, b, o) in by]
        if not rows:
            continue
        acc_a = [r[1]["acc"] for r in rows]
        acc_b = [r[2]["acc"] for r in rows]
        d = [x - y for x, y in zip(acc_a, acc_b)]
        ctr = [i for i, r in enumerate(rows) if r[0] == 0]
        per_seed.append({
            "seed": s, "offsets": [r[0] for r in rows],
            "acc_a": acc_a, "acc_b": acc_b, "d": d,
            "spread_a": _spread(acc_a), "spread_b": _spread(acc_b), "spread_d": _spread(d),
            "d0": (d[ctr[0]] if ctr else None),
            "d_avg": float(np.mean(d)),
            "sign_flips": int(sum(1 for x in d if x <= 0)),
            "budgets": sorted({r[1]["budget"] for r in rows}
                              | {r[2]["budget"] for r in rows}),
            "pools": sorted({r[1]["pool"] for r in rows} | {r[2]["pool"] for r in rows}),
            "reads": sorted({r[1]["reads"] for r in rows} | {r[2]["reads"] for r in rows}),
            "repro": [(r[1].get("reproduces"), r[2].get("reproduces")) for r in rows
                      if r[0] == 0],
        })
    out = {"crits": (a, b), "seeds": [p["seed"] for p in per_seed],
           "offsets": offs, "n": len(per_seed), "per_seed": per_seed}
    if not per_seed:
        return out
    out["med_spread_a"] = float(np.median([p["spread_a"] for p in per_seed]))
    out["med_spread_b"] = float(np.median([p["spread_b"] for p in per_seed]))
    out["med_spread_d"] = float(np.median([p["spread_d"] for p in per_seed]))
    out["spread_d_lo"] = float(np.min([p["spread_d"] for p in per_seed]))
    out["spread_d_hi"] = float(np.max([p["spread_d"] for p in per_seed]))
    single = float(np.mean([out["med_spread_a"], out["med_spread_b"]]))
    out["med_spread_single"] = single
    out["cancel"] = (single / out["med_spread_d"]) if out["med_spread_d"] > 0 else float("inf")
    out["cells"] = _cell_stats(per_seed, offs)
    out["var_a"] = _var_split([p["acc_a"] for p in per_seed])
    out["var_b"] = _var_split([p["acc_b"] for p in per_seed])
    out["var_d"] = _var_split([p["d"] for p in per_seed])
    # karar satırları: tek-noktalı (offset 0) ve blok-ortalamalı
    if all(p["d0"] is not None for p in per_seed):
        A0 = [p["acc_a"][p["offsets"].index(0)] for p in per_seed]
        B0 = [p["acc_b"][p["offsets"].index(0)] for p in per_seed]
        out["point"] = agg.leave_one_out(A0, B0, seeds=out["seeds"])
    Aa = [float(np.mean(p["acc_a"])) for p in per_seed]
    Bb = [float(np.mean(p["acc_b"])) for p in per_seed]
    out["blockavg"] = agg.leave_one_out(Aa, Bb, seeds=out["seeds"])
    out["verdict"] = _verdict(out["med_spread_d"])
    allb = sorted({x for p in per_seed for x in p["budgets"]})
    allp = sorted({x for p in per_seed for x in p["pools"]})
    out["budget_spread"] = (max(allb) / max(1, min(allb))) if allb else 1.0
    out["pool_spread"] = (max(allp) / max(1, min(allp))) if allp else 1.0
    out["reads_max"] = max((x for p in per_seed for x in p["reads"]), default=0)
    out["repro_fail"] = [p["seed"] for p in per_seed
                         if any(x is False for pair in p["repro"] for x in pair)]
    out["repro_checked"] = [p["seed"] for p in per_seed
                            if any(x is not None for pair in p["repro"] for x in pair)]
    return out


def _cell_stats(per_seed, offs):
    """T2 — HÜCRE düzeyi: 'keyfi bir blok noktasında hangi kriter kazanır?'

    Blok-ortalamalı Δ (+0.107) *"blok seçimi üzerinden ortalamada"* sorusuna
    cevap verir; ama blok boyutunu kontrol etmeyen — yani TEK bir keyfi
    konfigürasyonda koşan — bir uygulayıcının sorusu bu değildir. Onun sorusu
    *"rastgele bir blok noktasında act seçersem ne olur?"*dur ve cevabı
    kazanma ORANIdır. İkisi farklı soru; biri diğerinin yerine geçmez.

    ⚠ Bu oran bir p değeri taşımaz ve taşıyamaz: 60 hücre bağımsız DEĞİL
    (her tohum 5 hücre paylaşıyor ve aynı tohum-içi yapıyı taşıyor). Oran bir
    BETİMLEYİCİdir; çıkarım hâlâ tohum düzeyindeki eşleşmiş CI'dan gelir.
    """
    d_all = [(p["seed"], o, x) for p in per_seed
             for o, x in zip(p["offsets"], p["d"])]
    vals = [x for _, _, x in d_all]
    kayip = sorted({s for s, _, x in d_all if x < 0})
    per_off = []
    for o in offs:
        sub = [x for _, oo, x in d_all if oo == o]
        if sub:
            per_off.append({"offset": o, "n": len(sub),
                            "wins": sum(1 for x in sub if x > 0),
                            "median": float(np.median(sub))})
    return {
        "n": len(vals),
        "wins": sum(1 for x in vals if x > 0),
        "ties": sum(1 for x in vals if x == 0),
        "losses": sum(1 for x in vals if x < 0),
        "win_rate": (sum(1 for x in vals if x > 0) / len(vals)) if vals else 0.0,
        "median": float(np.median(vals)) if vals else 0.0,
        "mean": float(np.mean(vals)) if vals else 0.0,
        "worst": float(np.min(vals)) if vals else 0.0,
        "best": float(np.max(vals)) if vals else 0.0,
        "seeds_with_loss": kayip,
        "per_offset": per_off,
    }


def _verdict(med):
    """H2'nin ÖNCEDEN sabitlenmiş karar kuralı (bu dosyanın ön-kayıt bölümü)."""
    if med <= DECISION_SCALE:
        return (1, "DAYANIKLI — eşleşmiş kontrastın konfigürasyon yayılımı karar "
                   "mertebesinde ya da altında. Üç dokümandaki temkinli not YANLIŞ "
                   "GEREKÇEYLE kurulmuştu; gerekçe düzeltilir.")
    if med < R2_EFFECT:
        return (2, "KISMEN DAYANIKLI — yayılım karar mertebesinin üstünde ama etkinin "
                   "altında. Not KALIR, ama kıyas eşleşmiş yayılıma göre yeniden yazılır.")
    return (3, "UYARI HAKLIYDI — eşleşmiş kontrast konfigürasyonda etki mertebesinde "
               "geziniyor. Gerekçe yine de düzeltilir (doğru kıyas eşleşmiş yayılımdır).")


# ------------------------------------------------------------------------- rapor
def print_report(records, crits=("act", "magk"), title="S2 — EŞLEŞMİŞ KONTRASTIN BLOK DUYARLILIĞI"):
    s = summarize(records, crits=crits)
    a, b = s["crits"]
    print("=" * 86)
    print(f"{title}   ({a} − {b}; tohumlar={s['seeds']}, n={s['n']}, offsets={s['offsets']})")
    print("=" * 86)
    if not s["n"]:
        print("  (kayıt yok)")
        return s
    offs = s["per_seed"][0]["offsets"]
    head = "".join(f"{o:+d}".rjust(8) for o in offs)
    print(f"\n  EŞLEŞMİŞ FARK d = ACC({a}) − ACC({b}), her blok noktasında:")
    print(f"{'tohum':>6}{head}{'yayılım_d':>11}{'ort_d':>8}{'yay_' + a:>10}{'yay_' + b:>11}")
    for p in s["per_seed"]:
        cells = "".join(f"{x:+8.3f}" for x in p["d"])
        print(f"{p['seed']:>6}{cells}{p['spread_d']:11.3f}{p['d_avg']:+8.3f}"
              f"{p['spread_a']:10.3f}{p['spread_b']:11.3f}")
    print(f"\n  TOHUM-İÇİ YAYILIM MEDYANLARI ({len(offs)} blok noktası üzerinden):")
    print(f"    EŞLEŞMİŞ FARK        = {s['med_spread_d']:.3f}   "
          f"(aralık {s['spread_d_lo']:.3f} … {s['spread_d_hi']:.3f})")
    print(f"    tek kol {a:<6}      = {s['med_spread_a']:.3f}")
    print(f"    tek kol {b:<6}      = {s['med_spread_b']:.3f}")
    print(f"    → İPTAL ORANI = {s['cancel']:.2f}×  (tek-kollu ortalama {s['med_spread_single']:.3f} "
          f"/ eşleşmiş {s['med_spread_d']:.3f})")
    print(f"    kıyas: M1'in TEK-KOLLU medyanı {M1_SPREAD:.3f}; karar mertebesi "
          f"±{DECISION_SCALE:.2f}; R2 etkisi {R2_EFFECT:+.3f}")
    for key, lab in (("var_a", f"tek kol {a}"), ("var_b", f"tek kol {b}"),
                     ("var_d", "EŞLEŞMİŞ FARK")):
        v = s[key]
        print(f"\n  VARYANS AYRIŞTIRMASI — {lab} (k={v['k']} nokta/tohum):")
        print(f"    σ_KONFİG = {v['sd_config']:.4f}   σ_TOHUM = {v['sd_seed']:.4f}   "
              f"oran {v['sd_config']/max(v['sd_seed'],1e-9):.2f}×   "
              f"tek-noktalı sd = {v['sd_single']:.4f} (varyansın %{100*v['config_share']:.0f}'i konfig.)")
    for key, lab in (("point", "TEK-NOKTALI (offset 0 — R2 protokolü)"),
                     ("blockavg", "BLOK-ORTALAMALI (5 nokta/tohum)")):
        if key not in s:
            continue
        loo = s[key]; d = loo["base"]
        star = "0-DIŞI" if d["excl0"] else "0-İÇİNDE (null)"
        pos = sum(1 for p in s["per_seed"]
                  if (p["d0"] if key == "point" else p["d_avg"]) > 0)
        print(f"\n  Δ({a} − {b}) · {lab}:")
        print(f"    Δ = {d['mean']:+.3f}  CI [{d['lo']:+.3f}, {d['hi']:+.3f}]  {star}   "
              f"p = {d['p']:.4f}   {pos}/{s['n']} tohum pozitif")
        agg.print_loo(loo, f"{a}−{b} {lab}", indent="   ")
    c = s.get("cells")
    if c and c["n"]:
        print(f"\n  HÜCRE DÜZEYİ (T2) — keyfi TEK bir blok noktasında hangi kriter kazanır?")
        print(f"    {a} > {b} : {c['wins']}/{c['n']} hücre (%{100*c['win_rate']:.0f})"
              f"   medyan {c['median']:+.3f}   ort {c['mean']:+.3f}")
        print(f"    en kötü hücre {c['worst']:+.3f}   en iyi {c['best']:+.3f}"
              f"   beraberlik {c['ties']}")
        print(f"    en az bir blok noktasında {b} kazanan tohum: "
              f"{c['seeds_with_loss']} ({len(c['seeds_with_loss'])}/{s['n']})")
        off_str = "  ".join(f"{o['offset']:+d}:{o['wins']}/{o['n']}" for o in c["per_offset"])
        print(f"    offset kırılımı: {off_str}")
        print(f"    ⚠ Bu bir ORAN, bir test DEĞİL: {c['n']} hücre bağımsız değil "
              f"(tohum başına {len(offs)}).\n       Çıkarım tohum düzeyindeki eşleşmiş "
              f"CI'dan gelir; bu satır uygulayıcı içindir.")
    print("\n  ⚠ BLOK-ORTALAMA CI'YI DARALTIR (σ_k² → σ_k²/k) — darlık 'kanıt güçlendi' "
          "diye\n    okunamaz; okunacak şey NOKTA TAHMİNİdir. ⭐ Ama M2'den FARKLI olarak "
          "burada\n    düzeltme SİMETRİKtir: iki kol da aynı offset ızgarasında koşuyor.")
    bok = "✓" if s["budget_spread"] <= 1.05 else "✗ TARAMA GEÇERSİZ"
    pok = "✓" if s["pool_spread"] <= 1.001 else "✗ TARAMA GEÇERSİZ"
    rok = "✓" if s["reads_max"] == 0 else "✗ kör takvim değil"
    print(f"\n  G2 MUHASEBE: bütçe yayılımı = {s['budget_spread']:.4f} ({bok})   "
          f"havuz yayılımı = {s['pool_spread']:.4f} ({pok})   "
          f"karar okuması max = {s['reads_max']} ({rok})")
    if s["repro_checked"]:
        if s["repro_fail"]:
            print(f"  ⚠ G1 GEÇERLİLİK KAPISI DÜŞTÜ: offset=0 R2 kaydını üretmiyor → "
                  f"tohum {s['repro_fail']}.\n    Merkez nokta R2'nin konfigürasyonu "
                  f"DEĞİL; tarama yorumlanamaz.")
        else:
            print(f"  ✓ G1 GEÇERLİLİK KAPISI: offset=0, R2'nin kayıtlı değerlerini "
                  f"{len(s['repro_checked'])}/{s['n']} tohumda BİREBİR üretti.")
    print(f"\n  → H2 KARARI {s['verdict'][0]}: {s['verdict'][1]}")
    # H4 kapsam notu TOHUM LİSTESİNDEN türetilir. Sabit yazılıydı ve T3'te
    # doğrulama yarısı koşulunca YANLIŞ basacaktı — kendi sayım dersimiz (T1):
    # elle yazılan kapsam cümlesi de bir sayı gibi kayar.
    kesif = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
    dogr = {12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
    tohum = set(s["seeds"])
    if tohum <= kesif:
        print("  ⚠ H4: tarama R2'nin KEŞİF yarısında (0–11); doğrulama tohumlarının "
              "(12–23)\n    blok duyarlılığı AÇIK İŞ olarak kalır.")
    elif tohum <= dogr:
        print("  ✓ H4: tarama R2'nin DOĞRULAMA yarısında (12–23) — hipotezi ÜRETMEYEN "
              "tohumlar.\n    Keşif yarısıyla birlikte `+0.120`'nin tamamı taranmış olur.")
    elif tohum == kesif | dogr:
        print("  ✓ H4 KAPANDI: keşif (0–11) VE doğrulama (12–23) yarılarının ikisi de "
              "taranmış\n    → `+0.120`'nin (n = 24) tamamı blok ekseninde ölçüldü; "
              "açık iş kalmadı.")
    else:
        print(f"  ⚠ H4: tohum kümesi keşif/doğrulama yarılarına ayrılmıyor ({sorted(tohum)}) "
              f"— kapsamı elle yaz.")
    print("=" * 86)
    return s


# --------------------------------------------------------------------- GPU koşumu
def main():
    install_out(_CLI.out)
    if _CLI.aggregate:
        crits = tuple(x.strip() for x in _CLI.crits.split(","))
        print_report(load_points(_CLI.aggregate), crits=crits,
                     title=f"S2 — EŞLEŞMİŞ KONTRASTIN BLOK DUYARLILIĞI ({_CLI.aggregate})")
        return

    import run_dvs_moat as rd
    from snn_gpu import backend_name

    seeds = _CLI.seeds or list(range(12))
    crits = [x.strip() for x in _CLI.crits.split(",")]
    if rd.FIXED_BUDGET <= 0:
        raise SystemExit("--fixed-budget zorunlu (R2 koşumu 44000 kullandı)")
    if rd.SEARCH_STRATEGY != "s5_blind_fixed" or not rd.BLIND_BLOCKS:
        raise SystemExit("--search-strategy s5_blind_fixed --blind-blocks 80,112,64,48,48 "
                         "zorunlu (R2 protokolü)")
    base_blocks = rd.parse_blocks(rd.BLIND_BLOCKS, len(rd.TASKS), rd.GROW_CAP, "--blind-blocks")

    # G1: R2'nin kayıtlı offset-0 değerleri (birebir üretilmeli)
    ref = {}
    for spec in (_CLI.ref or "").split(","):
        if "=" in spec:
            k, path = spec.split("=", 1)
            ref[k.strip()] = {r["seed"]: r for r in agg.load_jsonl(path.strip())}

    task_cap = rd.FIXED_BUDGET // len(rd.TASKS)
    ds = 8
    W = rd.SENSOR // ds; n_in = W * W * 2
    dm = np.zeros(rd.NB); dm[int(rd.NB * 0.3):] = 1.0
    pool_cap = rd.adaptive_pool() if _CLI.pool_match else None
    t0 = time.time()
    print(f"S2 KRİTER × BLOK DUYARLILIĞI | backend={backend_name()} | model={rd._MODEL} "
          f"thr={rd._MODEL_THR} | kriterler={crits} | tohumlar={seeds} | "
          f"offsets={_CLI.offsets}", flush=True)
    print(f"BÜTÇE=SABİT {rd.FIXED_BUDGET} (görev başı {task_cap}) | HAVUZ="
          f"{'EŞLEŞMİŞ ' + str(pool_cap) if pool_cap else 'eşleşmemiş'} | "
          f"kör takvim tabanı={base_blocks} (her bloğa +offset)", flush=True)
    print("Soru: EŞLEŞMİŞ kontrast (act − magk) konfigürasyon pertürbasyonunda ayakta "
          "kalıyor mu? (M1'in tek-kollu taramasının eşleşmiş karşılığı)", flush=True)
    Xtr, ytr, Xte, yte = rd.load(ds, False)
    print(f"veri train={Xtr.shape} test={Xte.shape} ({time.time()-t0:.0f}s)", flush=True)

    for s in seeds:
        for off in _CLI.offsets:
            blocks = [max(1, min(rd.GROW_CAP, b + off)) for b in base_blocks]
            rd.BLIND_BLOCKS = ",".join(str(x) for x in blocks)     # modül global: patch
            for crit in crits:
                rd.PRUNE_CRIT = crit                               # modül global: patch
                del rd.PRUNE_OVERLAP[:]
                acc, tot, eff, bud, ncap, info = rd.run_adaptive(
                    n_in, Xtr, ytr, Xte, yte, dm, 12, s, task_cap=task_cap)
                rec_acc = None
                if off == 0 and crit in ref and s in ref[crit]:
                    rec_acc = ref[crit][s].get("adaptive")
                mark = ""
                if rec_acc is not None:
                    ok = abs(acc - rec_acc) < 1e-3
                    mark = f"  ← R2 noktası ({'✓ birebir' if ok else '⚠ UYUŞMUYOR'})"
                print(f"  >>> tohum {s} offset={off:+d} kriter={crit:<5} takvim={blocks} "
                      f"ACC={acc:.3f} @{eff} etkin (toplam {tot}) bütçe={bud.total} "
                      f"havuz={rd.adaptive_pool()} okuma={info['reads']}{mark}  "
                      f"({time.time()-t0:.0f}s)", flush=True)
                if _CLI.json:
                    agg.append_jsonl(_CLI.json, {
                        "seed": s, "crit": crit, "offset": off,
                        "blocks": blocks, "base_blocks": base_blocks,
                        "acc": round(float(acc), 4), "total": int(tot),
                        "effective": int(eff), "budget": int(bud.total),
                        "pool": int(rd.adaptive_pool()), "reads": int(info["reads"]),
                        "grow_loop": int(info.get("grow_loop", 0)),
                        "pool_match": bool(_CLI.pool_match),
                        "recorded_acc": rec_acc,
                        "reproduces": (None if rec_acc is None
                                       else bool(abs(acc - rec_acc) < 1e-3))})

    if _CLI.json:
        print()
        print_report(load_points(_CLI.json), crits=tuple(crits),
                     title=f"S2 — EŞLEŞMİŞ KONTRASTIN BLOK DUYARLILIĞI ({_CLI.json})")


if __name__ == "__main__":
    main()
