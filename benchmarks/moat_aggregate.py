"""I3 — chunk birleştirmeyi script'e taşı. Elle `stats.py` çağırmak yerine, koşumlar
tohum başına bir JSONL satırı yazar (`--json`), sonra tek komutla birleşir
(`--aggregate`). Desen `run_openended.py`'den: aynı tohum iki kez yazılırsa SONuncusu
geçerli (yeniden koşum eskisini geçersiz kılar).

Bu modül SAF veri+istatistik (GPU/torch yok) → `tests/test_moat_aggregate.py` ile
çivilenir. Kabul: H2/H3'ün 6-tohum tabloları `--aggregate` ile elle hesaplananla
birebir aynı üretilir.
"""
import json

import numpy as np

import stats as st


def load_jsonl(path):
    """Biriken tohum kayıtlarını oku; aynı tohum birden çok kez → SONuncusu geçerli.
    (`run_openended.load_jsonl` ile aynı sözleşme.)"""
    by_seed = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                by_seed[r["seed"]] = r
    return [by_seed[k] for k in sorted(by_seed)]


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _diff(a, b):
    """Eşleşmiş Δ(a−b): bootstrap CI + İKİ p (T5).

    `p_perm` bootstrap CI'ın EŞLEŞEN testidir (ikisi de ORTALAMA fark üzerinde);
    `p` (Wilcoxon) sıra tabanlıdır ve büyüklüğü atar. İkisi ayrı raporlanır —
    tek bir kutuya sıkıştırmak T5'in bulduğu prosedür karışımını üretiyordu.
    """
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = st.paired_bootstrap_diff(a, b)
    w = st.wilcoxon_signed_rank(a, b)
    pf = st.sign_flip_permutation(a, b)
    return dict(mean=d["mean_diff"], lo=d["ci_lo"], hi=d["ci_hi"],
                excl0=d["excludes_zero"], p=w["p_two_sided"],
                p_perm=pf["p_two_sided"])


def ci_p_notu(d):
    """T5 — CI ile p'nin anlaşmazlığını DOĞRU çifte göre yorumla.

    Eski kapı (M2) 'CI 0-dışı ama Wilcoxon p > 0.05' gördüğünde satırı
    KESİNLEŞTİRİLEMEZ diye işaretliyordu. Ama bu iki sayı aynı istatistiği
    test etmiyor: CI ORTALAMA fark üzerinde, Wilcoxon SIRALAR üzerinde. Gerçek
    çelişki ancak CI ile onun EŞLEŞEN testi (işaret-çevirme permütasyonu)
    anlaşmazsa vardır.

    Üç durum:
      (a) CI ve p_perm anlaşmıyor      → GERÇEK çelişki, satır kesinleştirilmez
      (b) CI ve p_perm anlaşıyor ama
          Wilcoxon anlaşmıyor          → çelişki DEĞİL: etki tutarlılıktan değil
                                         BÜYÜKLÜKTEN geliyor. Satır ayakta ama
                                         'n/n tohum aynı yönde' diye SATILAMAZ.
      (c) üçü de anlaşıyor             → not yok
    """
    out = []
    pp = d.get("p_perm")
    if pp is None:
        return out
    if d["excl0"] and pp > 0.05:
        out.append(f"⚠ GERÇEK ÇELİŞKİ: CI 0'ı dışlıyor ama eşleşen test "
                   f"(işaret-çevirme) p={pp:.3f} > 0.05 → satır KESİNLEŞTİRİLEMEZ")
    elif (not d["excl0"]) and pp <= 0.05:
        out.append(f"⚠ GERÇEK ÇELİŞKİ: CI 0'ı içeriyor ama eşleşen test "
                   f"p={pp:.3f} ≤ 0.05 → satır KESİNLEŞTİRİLEMEZ")
    elif d["excl0"] and d["p"] > 0.05 >= pp:
        out.append(f"ℹ ÇELİŞKİ DEĞİL — prosedür farkı: eşleşen test (işaret-çevirme, "
                   f"CI ile aynı istatistik) p={pp:.3f};")
        out.append(f"   Wilcoxon p={d['p']:.3f} SIRA tabanlı ve büyüklüğü atıyor "
                   f"→ etki TUTARLILIKTAN değil BÜYÜKLÜKTEN geliyor.")
        out.append("   Satır ayakta, ama 'n/n tohum aynı yönde' diye SATILAMAZ.")
    return out


# --------------------------------------------------------- L4: leave-one-out
# NEDEN (L4, 2026-07-27). K1a/L1'de bir karar satırının işareti TEK tohuma bağlı çıktı:
# `adaptive − fixed_prune` 6 tohumda Δ = −0.042 CI [−0.099, +0.004] (0 içinde), ama
# tohum 4 (`fixed_prune` 0.155'e çöküyor) çıkarılınca Δ = −0.058 CI [−0.118, −0.018]
# → 0-DIŞI. Yani "null" sonucu aykırı bir baseline koşumu üretiyordu. L2 bunun bir bug
# değil kırılgan bir çekiliş olduğunu gösterdi (±2 nöron 0.155'i 0.439 yapıyor) —
# yani bu duyarlılık bu arenada KURAL, istisna değil (engineering methodology rule).
# Bunu her seferinde elle fark etmek yerine araca gömüyoruz.
MIN_LOO_N = 4          # n−1 ≥ 3 olmalı; n=2-3'te bootstrap CI zaten anlamsız


def leave_one_out(a, b, seeds=None):
    """Eşleşmiş Δ(a−b) için aykırı-tohum duyarlılığı.

    Her tohumu tek tek çıkarıp Δ ve `excludes_zero`'yu yeniden hesaplar. Döndürür:
      base   — n tohumla sonuç (`_diff` biçiminde)
      runs   — [{seed, mean, lo, hi, excl0, flips}] (tohum sırasıyla)
      flips  — `excludes_zero`'yu ÇEVİREN tohumların listesi (0-dışı ↔ 0-içinde)
      lo/hi  — LOO Δ'larının aralığı (nokta tahmininin oynama bandı)
      n_used — LOO'nun koşulduğu n (n < MIN_LOO_N ise runs boş, skipped=True)

    ⚠ `flips` BOŞ DEĞİLSE sonuç kesinleştirilmez: ya aykırı tohum teşhis edilir
    (L2 deseni: küçük bir konfigürasyon pertürbasyonu kırılgan çekiliş mi yapısal mı
    olduğunu söyler) ya n artırılır. Çevirmenin YÖNÜ önemsizdir — lehimize çeviren bir
    tohum da uyarı üretir (engineering methodology rule)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = len(a)
    base = _diff(a, b)
    if seeds is None:
        seeds = list(range(n))
    out = {"base": base, "runs": [], "flips": [], "n_used": n,
           "skipped": n < MIN_LOO_N}
    if out["skipped"]:
        return out
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        d = _diff(a[keep], b[keep])
        flips = bool(d["excl0"]) != bool(base["excl0"])
        out["runs"].append({"seed": seeds[i], "mean": d["mean"], "lo": d["lo"],
                            "hi": d["hi"], "excl0": d["excl0"], "flips": flips})
        if flips:
            out["flips"].append(seeds[i])
    ms = [r["mean"] for r in out["runs"]]
    out["lo"], out["hi"] = float(min(ms)), float(max(ms))
    return out


def fmt_loo(loo, label, indent="  "):
    """LOO raporunun tek/iki satırlık metni (çevirme varsa ⚠ uyarı basar)."""
    if loo["skipped"]:
        return [f"{indent}  (LOO atlandı: n = {loo['n_used']} < {MIN_LOO_N})"]
    lines = [f"{indent}  LOO Δ aralığı: [{loo['lo']:+.3f}, {loo['hi']:+.3f}] "
             f"({loo['n_used']} tohumun her biri tek tek çıkarıldı)"]
    for s in loo["flips"]:
        r = next(r for r in loo["runs"] if r["seed"] == s)
        yon = "0-DIŞI" if r["excl0"] else "0-İÇİNDE"
        lines.append(f"{indent}  ⚠ AYKIRI-TOHUM DUYARLI: tohum {s} çıkarılınca "
                     f"Δ={r['mean']:+.3f} CI[{r['lo']:+.3f},{r['hi']:+.3f}] → {yon}")
        lines.append(f"{indent}    (sonuç tek tohuma bağlı; n artırılmadan "
                     f"KESİNLEŞTİRME — {label})")
    return lines


def print_loo(loo, label, indent="  "):
    for line in fmt_loo(loo, label, indent):
        print(line)


# --------------------------------------------------------------------------- moat
def moat_summary(records):
    """DVS moat (run_moat_multiseed) kayıtları → özet + Δ CI'ları. Kayıt anahtarları:
    seed, adaptive, fixed_small, fixed_large, fixed_prune, adapt_eff, fprune_eff,
    n_cap, bud_a, bud_s, bud_l, bud_p.

    J1/J2 (opsiyonel, eski kayıtlarda YOK): fixed_discovered, fdisc_eff, bud_d,
    search_pct. Varsa `d_disc` (adaptive−fixed_discovered = ARAMA MALİYETİ) ve
    `d_alloc` (fixed_discovered−fixed_prune = TAHSİS KALİTESİ) hesaplanır."""
    A = [r["adaptive"] for r in records]
    FL = [r["fixed_large"] for r in records]
    FP = [r["fixed_prune"] for r in records]
    buds = [(r["bud_a"], r["bud_s"], r["bud_l"], r["bud_p"]) for r in records]
    allb = [b for g in buds for b in g]
    out = {
        "seeds": [r["seed"] for r in records], "n": len(records),
        "adaptive": (float(np.mean(A)), float(np.std(A))),
        "fixed_large": (float(np.mean(FL)), float(np.std(FL))),
        "fixed_prune": (float(np.mean(FP)), float(np.std(FP))),
        "adapt_eff": float(np.mean([r["adapt_eff"] for r in records])),
        "n_cap": float(np.mean([r["n_cap"] for r in records])),
        "budget_spread": max(allb) / max(1, min(allb)),
        "d_large": _diff(A, FL), "d_prune": _diff(A, FP),
    }
    sd = out["seeds"]
    # L4: her karar satırı için aykırı-tohum duyarlılığı (excludes_zero çeviriyor mu?)
    out["loo"] = {"d_large": leave_one_out(A, FL, sd), "d_prune": leave_one_out(A, FP, sd)}
    if all("fixed_discovered" in r for r in records):
        FD = [r["fixed_discovered"] for r in records]
        allb = allb + [r["bud_d"] for r in records if "bud_d" in r]
        out["fixed_discovered"] = (float(np.mean(FD)), float(np.std(FD)))
        out["budget_spread"] = max(allb) / max(1, min(allb))
        out["d_disc"] = _diff(A, FD)        # arama maliyeti (aynı mimari, arama var/yok)
        out["d_alloc"] = _diff(FD, FP)      # tahsis kalitesi (bulunan dağılım vs üniform)
        out["scenario"] = _scenario(out["d_alloc"])
        out["loo"]["d_disc"] = leave_one_out(A, FD, sd)
        out["loo"]["d_alloc"] = leave_one_out(FD, FP, sd)
        if all("search_pct" in r for r in records):
            out["search_pct"] = float(np.mean([r["search_pct"] for r in records]))
    # O2: arama takvimi + KARAR OKUMASI sayımı. `reads` bir SAYIMdır → arena
    # çözünürlüğünden (M1: σ_konfig 0.061) bağımsızdır; arama payının sürücüsüdür.
    # `grown_total` yanında durmalı: ucuz arama daha kötü/şişkin mimari bulabilir.
    if all("discovered_blocks" in r for r in records):
        out["grown_total"] = float(np.mean([sum(r["discovered_blocks"]) for r in records]))
        n_task = len(records[0]["discovered_blocks"])
        if all("reads" in r for r in records):
            out["reads"] = float(np.mean([r["reads"] for r in records]))
        elif all(r.get("strategy", "baseline") == "baseline" for r in records):
            # `reads` alanı O2'den ÖNCEki kayıtlarda YOK. BASELINE takvimde türetilebilir
            # ve TÜRETİM KESİNdİR: her tur tam olarak GROW_BLOCK(=16) ekler ve her
            # eklemeyi tam bir okuma izler (bütçe kontrolü büyümeden ÖNCE yapılır, kısmi
            # tur olamaz) → okuma = Σbloklar / 16. Ampirik doğrulama: sentetik baseline
            # koşumu bloklar=[48]×5 için "okuma/görev=[3,3,3,3,3] (toplam 15)" bastı.
            # ⚠ YALNIZ baseline için geçerli — s1/s2/s3 adımları 16 değildir.
            out["reads"] = out["grown_total"] / 16.0
            out["reads_derived"] = True
        if "reads" in out:
            out["reads_per_task"] = out["reads"] / max(1, n_task)
        strats = sorted({r.get("strategy", "baseline") for r in records})
        out["strategy"] = strats[0] if len(strats) == 1 else "KARIŞIK:" + ",".join(strats)
    # O1/H-b (opsiyonel): `fixed_disc_frac` — AYNI bulunan mimari, ama görev bütçesinin
    # yalnız bir oranı (adaptive'in nihai-eğitim payı). KASTEN eşleşmesiz → bütçesi
    # `budget_spread`'e KATILMAZ, ayrı raporlanır. Δ(adaptive − bu kol) üç yönlü okunur:
    # ≈0 → arama-fazı eğitimi net sıfır değerde (H-b); >0 → taşınan ağırlık değer taşıyor;
    # <0 → arama aktif zararlı (H-a).
    if all("fixed_disc_frac" in r for r in records):
        DF = [r["fixed_disc_frac"] for r in records]
        out["fixed_disc_frac"] = (float(np.mean(DF)), float(np.std(DF)))
        out["disc_budget_frac"] = float(np.mean([r.get("disc_budget_frac", 0.0) for r in records]))
        out["bud_df"] = float(np.mean([r.get("bud_df", 0) for r in records]))
        out["d_dfrac"] = _diff(A, DF)
        out["loo"]["d_dfrac"] = leave_one_out(A, DF, out["seeds"])
    # ⚠ Senaryo kararı `d_alloc`'un excludes_zero'suna dayanır; o çeviriyorsa senaryo
    # da çevirir → karar satırının kendisi askıya alınmalı (L1 deseni).
    out["loo_flips"] = sorted({s for v in out["loo"].values() for s in v["flips"]})
    return out


def misassign(blocks, seed):
    """J1 takip kontrolü — aynı blok çok-kümesi, YANLIŞ görev ataması.

    `fixed_discovered` üstün çıkarsa iki açıklama vardır: (H-eşleşme) boyutlar
    görevlere DOĞRU eşlenmiş, ya da (H-şekil) yalnız dağılımın şekli iş görüyor ve
    hangi görevin hangi bloğu aldığı önemsiz. Bu fonksiyon ikinci kolu üretir:
    toplam kapasite ve boyut çok-kümesi BİREBİR aynı, yalnız atama bozulur.

    ⚠ VACUITY: kimliğe eşit permütasyon reddedilmeli — yoksa "karıştırılmış" kol
    orijinalin aynısı olur ve kontrol hiçbir şey ölçmez. Tüm bloklar eşitse
    (ör. [96]*5) kimlikten farklı permütasyon YOKTUR → None (o tohum kontrol dışı,
    çağıran bunu raporlamalı).

    Deterministik: tohuma bağlı (`default_rng(1000+seed)`), koşumlar arası tekrarlanır.
    """
    blocks = list(blocks)
    if len(set(blocks)) <= 1:
        return None
    rng = np.random.default_rng(1000 + seed)
    for _ in range(200):
        cand = [blocks[i] for i in rng.permutation(len(blocks))]
        if cand != blocks:
            return cand
    return None


def _scenario(d):
    """J1 karar kuralı — `fixed_discovered − fixed_prune` işaretine göre üç senaryo."""
    if not d["excl0"]:
        return (1, "tahsis NÖTR → adaptive'in kaybı ARAMA MALİYETİ (NAS-benzeri, tek seferlik)")
    if d["mean"] > 0:
        return (2, "bulunan tahsis ÜNİFORMDAN İYİ → arama prosedürü kazancı yiyor")
    return (3, "non-üniform tahsisin KENDİSİ kötü → mekanizma iddiası düşer (dürüst negatif)")


def print_moat(records, title="DVS MOAT — birleşik"):
    s = moat_summary(records)
    print("=" * 70)
    print(f"{title}  (seeds={s['seeds']}, n={s['n']})")
    print("=" * 70)
    print(f"  adaptive    {s['adaptive'][0]:.3f} ± {s['adaptive'][1]:.3f}  @{s['adapt_eff']:.0f} etkin")
    print(f"  fixed_large {s['fixed_large'][0]:.3f} ± {s['fixed_large'][1]:.3f}")
    print(f"  fixed_prune {s['fixed_prune'][0]:.3f} ± {s['fixed_prune'][1]:.3f}")
    if "fixed_discovered" in s:
        print(f"  fixed_discovered {s['fixed_discovered'][0]:.3f} ± "
              f"{s['fixed_discovered'][1]:.3f}  (bulunan dağılım, arama YOK)")
    print(f"  TAVAN ort = {s['n_cap']:.2f}/5   bütçe yayılımı = {s['budget_spread']:.4f}"
          f" ({'✓' if s['budget_spread'] <= 1.05 else '✗ >1.05'})")
    if "search_pct" in s:
        print(f"  ARAMA MALİYETİ = adaptive bütçesinin %{s['search_pct']:.1f}'i (fixed_* %0.0)")
    if "reads" in s:                                               # O2
        tag = " (Σblok/16'dan TÜRETİLDİ)" if s.get("reads_derived") else ""
        print(f"  ARAMA TAKVİMİ = {s['strategy']}  karar okuması = {s['reads']:.1f}/koşum "
              f"({s['reads_per_task']:.2f}/görev){tag}  bulunan kapasite = "
              f"{s['grown_total']:.0f} nöron (adaptive'in açtığı toplam)")
    names = ["d_large", "d_prune"] + (["d_disc"] if "d_disc" in s else [])
    for name in names:
        d = s[name]
        z = "0-DIŞI" if d["excl0"] else "NULL"
        print(f"  Δ(adaptive−{name[2:]}) = {d['mean']:+.3f} CI[{d['lo']:.3f},{d['hi']:.3f}] {z} p={d['p']:.4f}")
        print_loo(s["loo"][name], f"adaptive − {name[2:]}")       # L4
    if "d_alloc" in s:
        d = s["d_alloc"]
        z = "0-DIŞI" if d["excl0"] else "NULL"
        print(f"  ⭐ TAHSİS KALİTESİ (fixed_discovered−fixed_prune) = {d['mean']:+.3f} "
              f"CI[{d['lo']:.3f},{d['hi']:.3f}] {z} p={d['p']:.4f}")
        print_loo(s["loo"]["d_alloc"], "fixed_discovered − fixed_prune")   # L4
        print(f"  → SENARYO {s['scenario'][0]}: {s['scenario'][1]}")
        if s["loo"]["d_alloc"]["flips"]:
            print(f"    ⚠ Bu SENARYO kararı aykırı-tohuma duyarlı (tohum "
                  f"{s['loo']['d_alloc']['flips']}) → senaryo kesinleştirilmez.")
    if "d_dfrac" in s:                                             # O1/H-b
        d = s["d_dfrac"]
        z = "0-DIŞI" if d["excl0"] else "NULL"
        print(f"  ⭐ O1/H-b  fixed_disc_frac (aynı mimari, bütçenin "
              f"%{100*s['disc_budget_frac']:.1f}'i) = {s['fixed_disc_frac'][0]:.3f} ± "
              f"{s['fixed_disc_frac'][1]:.3f}  [bütçe ort={s['bud_df']:.0f}, KASTEN eşleşmesiz]")
        print(f"     Δ(adaptive − disc_frac) = {d['mean']:+.3f} CI[{d['lo']:.3f},{d['hi']:.3f}]"
              f" {z} p={d['p']:.4f}")
        print_loo(s["loo"]["d_dfrac"], "adaptive − fixed_disc_frac", indent="   ")
        print("     ≈0 → arama-fazı eğitimi NET SIFIR değerde (H-b: nihai eğitime az kaldı) | "
              ">0 → taşınan\n     ağırlık değer taşıyor (kısmi kredi) | <0 → arama AKTİF "
              "ZARARLI (H-a: eskiyen eğitim)")
    if s["loo_flips"]:                                             # L4 toplu özet
        print(f"\n  ⚠ LOO ÖZETİ: {len(s['loo_flips'])} tohum en az bir karar satırının "
              f"excludes_zero sonucunu çeviriyor → tohum {s['loo_flips']}.")
        print("    engineering methodology contract İstatistik sözleşmesi: bu satırlar KESİNLEŞTİRİLMEZ — ya "
              "aykırı tohum\n    teşhis edilir (bkz. L2 deseni) ya n artırılır.")
    return s


# ------------------------------------------- M2: BLOK-ORTALAMALI karar satırları
# NEDEN (M1/M2, 2026-07-27). Bir tohumun `fixed_prune` blok boyutu `round(a_tot/5)`
# ile TÜREtilir; ±2 nöronluk komşusu bambaşka bir doğruluk verir (L2: 0.155 ↔ 0.439).
# Tek blok noktasından okunan tohum değeri, bu KONFİGÜRASYON ekseninden çekilmiş tek
# bir örnektir ve tohumlar-arası CI o ekseni HİÇ içermez — n artırmak da içermez,
# çünkü ayrı bir varyans eksenidir (engineering methodology rule).
# ÇÖZÜM: aynı tohumun blok noktalarını ÖNCE tohum içinde ortala, SONRA tohumlar-arası
# istatistiği kur. Bu, konfigürasyon varyansını tahmine dahil eder ve CI'ları GENİŞLETİR
# — kayıp değil, düzeltmedir.
# ⚠ `load_jsonl` bilerek DEĞİŞTİRİLMEDİ: orada aynı tohumun ikinci satırı "yeniden
# koşum" demektir ve sonuncusu kazanır. Burada ise çok-noktalılık KASITLIDIR.
BLOCK_ARM_KEY = {"prune": "fixed_prune", "discovered": "fixed_discovered"}


def load_jsonl_points(path):
    """`run_block_sensitivity` kayıtları — aynı tohumun TÜM blok noktaları tutulur.
    Tekilleştirme anahtarı (seed, arm, offset); aynı üçlü iki kez yazılırsa yine
    SONuncusu geçerlidir (yeniden koşum sözleşmesi nokta düzeyinde korunur)."""
    by_key = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                by_key[(r["seed"], r.get("arm", "prune"), r["offset"])] = r
    return [by_key[k] for k in sorted(by_key)]


def block_average(point_records, arm="prune"):
    """tohum → {acc (blok noktalarının ORTALAMASI), center (offset=0), spread,
    n_points, offsets}. Ortalama basit (eşit ağırlıklı): offset ızgarası simetrik
    ve keyfi seçimin kendisi üniform bilgisizlikle modelleniyor."""
    out = {}
    for r in point_records:
        if r.get("arm", "prune") == arm:
            out.setdefault(r["seed"], []).append(r)
    res = {}
    for s, rows in out.items():
        rows = sorted(rows, key=lambda r: r["offset"])
        a = np.asarray([r["acc"] for r in rows], float)
        ctr = [r["acc"] for r in rows if r["offset"] == 0]
        res[s] = {"acc": float(a.mean()), "center": (float(ctr[0]) if ctr else None),
                  "spread": float(a.max() - a.min()), "n_points": len(rows),
                  "offsets": [r["offset"] for r in rows]}
    return res


def merge_block_points(moat_records, point_records, arms=("prune", "discovered")):
    """moat kayıtlarının BLOK-ORTALAMALI kopyasını üret.

    Döndürür: (records, meta). `records` `moat_summary`'ye doğrudan verilebilir —
    yani tüm CI/Wilcoxon/LOO makinesi olduğu gibi yeniden kullanılır.

    ⚠ YALNIZ türetilmiş blok boyutu olan kollar ortalanır (`fixed_prune`,
    `fixed_discovered`). `adaptive` ve `fixed_large` ortalanmaz ve bu bir eksiklik
    DEĞİL, asimetrinin kendisidir: `fixed_prune`'un bloğu DENEYCİNİN adaptive'in
    toplamından türettiği keyfi bir sayıdır; `adaptive` kendi kapasitesini seçer ve
    `fixed_large` sabit bir tasarım noktasıdır (64). Hangi kolun ortalandığı
    `meta["averaged"]` / `meta["not_averaged"]`'da AÇIKÇA raporlanır — rapor bunu
    basmalıdır, yoksa okuyucu simetrik bir düzeltme sanır."""
    per_arm = {a: block_average(point_records, a) for a in arms}
    seeds = [r["seed"] for r in moat_records]
    averaged, skipped = [], []
    for a in arms:
        key = BLOCK_ARM_KEY[a]
        have = per_arm[a]
        if have and all(s in have for s in seeds) and all(s in seeds for s in have):
            averaged.append(key)
        else:
            skipped.append((key, sorted(set(seeds) - set(have))))
    out = []
    for r in moat_records:
        r2 = dict(r)
        for a in arms:
            key = BLOCK_ARM_KEY[a]
            if key in averaged:
                r2[key] = per_arm[a][r["seed"]]["acc"]
        out.append(r2)
    not_avg = [k for k in ("adaptive", "fixed_large") if k in moat_records[0]]
    npts = sorted({p["n_points"] for a in arms for p in per_arm[a].values()})
    spreads = [p["spread"] for a in arms if BLOCK_ARM_KEY[a] in averaged
               for p in per_arm[a].values()]
    meta = {"averaged": averaged, "not_averaged": not_avg, "skipped": skipped,
            "n_points": npts, "per_arm": per_arm,
            "median_spread": (float(np.median(spreads)) if spreads else None)}
    return out, meta


def print_block_averaged(moat_records, point_records, arms=("prune", "discovered"),
                         title="M2 — BLOK-ORTALAMALI karar satırları"):
    """Tek-noktalı ve blok-ortalamalı karar satırlarını YAN YANA bas; CI genişlemesini
    açıkça yaz. CI'ın GENİŞLEMESİ beklenen sonuçtur (bir varyans ekseni eklendi)."""
    base = moat_summary(moat_records)
    avg_recs, meta = merge_block_points(moat_records, point_records, arms)
    avg = moat_summary(avg_recs)
    print("=" * 78)
    print(f"{title}  (seeds={base['seeds']}, n={base['n']})")
    print("=" * 78)
    print(f"  Ortalanan kollar: {meta['averaged'] or '(yok)'}  "
          f"(tohum başına {meta['n_points']} blok noktası)")
    print(f"  ORTALANMAYAN: {meta['not_averaged']} — bu kolların TÜREtilmiş blok "
          f"boyutu yok\n    (`adaptive` kapasitesini kendi seçer, `fixed_large` sabit "
          f"tasarım noktasıdır 64).\n    Yani düzeltme ASİMETRİKtir: yalnız deneycinin "
          f"keyfi seçtiği eksen marjinalize edildi.")
    for key, miss in meta["skipped"]:
        print(f"  ⚠ {key} ORTALANMADI — nokta verisi eksik tohum: {miss}")
    if meta["median_spread"] is not None:
        print(f"  Ortalanan kolların tohum-içi yayılım medyanı = {meta['median_spread']:.3f}")
    print()
    rows = [("adaptive − fixed_discovered  (ARAMA MALİYETİ)", "d_disc"),
            ("fixed_discovered − fixed_prune (TAHSİS KALİTESİ)", "d_alloc"),
            ("adaptive − fixed_prune       (I1 MANŞETİ)", "d_prune"),
            ("adaptive − fixed_large", "d_large")]
    print(f"  {'karar satırı':<48}{'tek-nokta':>26}{'BLOK-ORTALAMALI':>28}")
    for label, key in rows:
        if key not in base or key not in avg:
            continue
        b, a = base[key], avg[key]
        bw, aw = b["hi"] - b["lo"], a["hi"] - a["lo"]
        bz = "0-DIŞI" if b["excl0"] else "null"
        az = "0-DIŞI" if a["excl0"] else "null"
        print(f"  {label:<48}{b['mean']:+7.3f} [{b['lo']:+.3f},{b['hi']:+.3f}] {bz:>6}"
              f"{a['mean']:+9.3f} [{a['lo']:+.3f},{a['hi']:+.3f}] {az:>6}")
        chg = "" if bw <= 0 else f"  (×{aw/bw:.2f})"
        flip = ""
        if b["excl0"] != a["excl0"]:
            flip = ("   🔴 SONUÇ DEĞİŞTİ: 0-dışı → null" if b["excl0"]
                    else "   ⚠ SONUÇ DEĞİŞTİ: null → 0-dışı")
        print(f"  {'':<48}{'CI genişliği ' + format(bw, '.3f'):>26}"
              f"{format(aw, '.3f') + chg:>28}{flip}")
        # L4 sözleşmesi blok-ortalamalı satırlar için de geçerli — ve burada ÖZELLİKLE
        # gereklidir: bir satır null → 0-dışı dönmüşse, o "0-dışı"nın kaç tohuma
        # dayandığı kararın kendisidir. Bootstrap CI ile Wilcoxon p ÇELİŞİYORSA
        # (CI 0'ı dışlıyor ama p > 0.05) bu da basılır.
        loo = avg["loo"].get(key)
        if loo is not None:
            n_fl = len(loo["flips"])
            if n_fl:
                print(f"  {'':<48}⚠ blok-ort. LOO: {n_fl}/{avg['n']} tohum sonucu "
                      f"ÇEVİRİYOR → {loo['flips']}")
            for satir in ci_p_notu(a):
                print(f"  {'':<48}{satir}")
    print("\n  ⚠ CI GENİŞLİĞİNİN YÖNÜ — sezginin tersi, ve bu bir uyarıdır:")
    print("    Tek-noktalı CI konfigürasyon gürültüsünü GÖRMEZ değil, TAŞIR: her tohumun")
    print("    değeri μ_tohum + ε_konfig'tir, tohumlar-arası varyans σ_t²+σ_k². k nokta")
    print("    ortalanınca σ_t²+σ_k²/k olur → CI DARALIR (√((σ_t²+σ_k²/k)/(σ_t²+σ_k²))).")
    print("    Yani blok-ortalamanın düzelttiği şey CI genişliği DEĞİL, NOKTA TAHMİNİdir:")
    print("    tek-noktalı Δ, her tohumun düştüğü keyfi konfigürasyona bağlıdır.")
    print("    🔴 Bu yüzden bir satır null → 0-dışı DÖNERSE bu 'kanıt güçlendi' diye")
    print("    okunamaz: daralmanın bir kısmı gürültü ortalamasından gelir ve düzeltme")
    print("    ASİMETRİKtir (adaptive kendi konfigürasyon gürültüsünü taşımaya devam eder).")
    print("=" * 78)
    return {"base": base, "avg": avg, "meta": meta}


# ----------------------------------------------------------------------- ablation
ABL_KEYS = ("full", "no_grow", "no_prune", "no_freeze", "no_replay", "no_replay_no_freeze")


def ablation_summary(records):
    """ablation_budget kayıtları → varyant ortalamaları + full−X + 2×2 kritik kıyas."""
    col = {k: [r[k] for r in records] for k in ABL_KEYS}
    out = {"seeds": [r["seed"] for r in records], "n": len(records),
           "means": {k: (float(np.mean(col[k])), float(np.std(col[k]))) for k in ABL_KEYS}}
    out["d_full"] = {k: _diff(col["full"], col[k]) for k in ABL_KEYS if k != "full"}
    # 2×2 kritik: replay KAPALI rejiminde freeze bir şey yapıyor mu?
    out["d_2x2"] = _diff(col["no_replay"], col["no_replay_no_freeze"])
    # L4: aynı aykırı-tohum duyarlılığı ablation karar satırları için de zorunlu
    sd = out["seeds"]
    out["loo"] = {k: leave_one_out(col["full"], col[k], sd) for k in ABL_KEYS if k != "full"}
    out["loo"]["2x2"] = leave_one_out(col["no_replay"], col["no_replay_no_freeze"], sd)
    out["loo_flips"] = sorted({s for v in out["loo"].values() for s in v["flips"]})
    return out


def print_ablation(records, title="2×2 ablation — birleşik"):
    s = ablation_summary(records)
    print("=" * 70)
    print(f"{title}  (seeds={s['seeds']}, n={s['n']})")
    print("=" * 70)
    for k in ABL_KEYS:
        m, sd = s["means"][k]
        extra = ""
        if k != "full":
            d = s["d_full"][k]
            extra = f"  Δ(full−X)={d['mean']:+.3f} CI[{d['lo']:.3f},{d['hi']:.3f}] {'0-DIŞI' if d['excl0'] else 'NULL'}"
        print(f"  {k:22s} {m:.3f} ± {sd:.3f}{extra}")
        if k != "full":
            print_loo(s["loo"][k], f"full − {k}")                  # L4
    d = s["d_2x2"]
    print(f"  2×2 KRİTİK  no_replay − no_replay_no_freeze = {d['mean']:+.3f} "
          f"CI[{d['lo']:.3f},{d['hi']:.3f}] {'0-DIŞI' if d['excl0'] else 'NULL'} p={d['p']:.4f}")
    print_loo(s["loo"]["2x2"], "no_replay − no_replay_no_freeze")   # L4
    if s["loo_flips"]:
        print(f"\n  ⚠ LOO ÖZETİ: {len(s['loo_flips'])} tohum en az bir karar satırının "
              f"excludes_zero sonucunu çeviriyor → tohum {s['loo_flips']}.")
        print("    engineering methodology contract İstatistik sözleşmesi: bu satırlar KESİNLEŞTİRİLMEZ — ya "
              "aykırı tohum\n    teşhis edilir ya n artırılır.")
    return s
