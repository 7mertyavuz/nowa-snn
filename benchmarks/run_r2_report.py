import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
r"""
R2 — BUDAMA KRİTERİ raporu: aktivite vs magnitüd, aynı kör takvimde (2026-07-28)

SAF veri+istatistik (GPU yok). Ön-kayıt `benchmarks/run_r2_prune_crit.sh` başlığında
ve sonuçlardan AYRI/ÖNCE commitlendi (P2 deseni).

NEDEN. R1 (`docs/LITERATUR_KONUM.md`) ayakta kalan mekanizma iddiasını literatüre
karşı konumladı: "kademeli büyütme + aktiviteye bağlı budama" bileşenlerine
ayrıldığında YENİ DEĞİL. Ölçülmemiş tek aday fark KRİTERdir — literatürün taşıyıcı
kriteri ağırlık MAGNİTÜDÜ (Han 2015; Li 2017; Zhu & Gupta 2017), NOW-A'inki nöron
AKTİVİTESİ.

ÜÇ KOL (aynı kör takvim 80,112,64,48,48 · aynı bütçe 44k · aynı havuz 768):
  `act`  — ortalama feature. VARSAYILAN; depodaki TÜM geçmiş sayılar bu modda.
           ⚠ Bu kol aynı zamanda GEÇERLİLİK KAPISIdır: `p2_blind_fixed`'i BİREBİR
           üretmeli, yoksa ölçüm aracı ölçtüğünü değiştirmiştir (L2 deseni).
  `mag`  — gelen-ağırlık L1 normu, AYNI eşik kuralıyla (`score < 0.15 × max`).
  `magk` — SAYI-EŞLEŞMELİ magnitüd: `act` kadar budar, EN DÜŞÜK MAGNİTÜDLÜLERİ seçer.
           ⚠ `mag` kolu dejenere olabilir (eşik aktivite için ayarlandı); o zaman
           ölçülen şey "kriter farkı" değil "budama var/yok" olur. `magk` bu
           confound'u kaldırır: kapasite birebir aynı, tek değişen HANGİ nöron.

BİRİNCİL METRİK bir SAYIMdır (O2/P2 deseni): iki kriterin BOY-EŞLEŞMELİ örtüşmesi
ve her kriterin budadığı nöron sayısı. Doğruluk ÜÇÜNCÜLdür — M1 bu arenanın
±0.05'i çözemediğini ölçtü (σ_konfig 0.061 vs σ_tohum 0.036).

Çalıştır:
    python run_r2_report.py --ref p2_blind_fixed.jsonl \
        act=r2_crit_act.jsonl mag=r2_crit_mag.jsonl magk=r2_crit_magk.jsonl \
        --out r2_report.log
"""
import argparse

import numpy as np

import _console_utf8  # noqa: F401
import moat_aggregate as agg
import stats as st
from moat_cli import install_out


def _col(recs, key):
    return np.array([r[key] for r in recs], float)


def _line(a, b, label, seeds, indent="    "):
    """Eşleşmiş Δ + CI + İKİ p + LOO (L4 sözleşmesi: LOO çeviriyorsa uyarı).

    T5: iki p ayrı basılır — `perm` bootstrap CI'ın EŞLEŞEN testi (ortalama fark),
    `wilc` sıra tabanlı. Ayrıca "AYNI YÖN" sayısı doğrudan basılır: eskiden yalnız
    "pozitif" sayısı basılıyordu ve Δ negatif olan satırlarda dokümana **azınlık**
    sayısı olarak aktarıldı (R2 `act − mag`: rapor 3/12 pozitif → EVIDENCE tablosuna
    "aynı yön 3/12" diye girdi; doğrusu 9/12). Dönüştürmeyi okuyucuya bırakma."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = st.paired_bootstrap_diff(a, b)
    w = st.wilcoxon_signed_rank(a, b)
    pf = st.sign_flip_permutation(a, b)
    loo = agg.leave_one_out(a, b, seeds)
    z = "0-DIŞI" if d["excludes_zero"] else "null"
    diff = a - b
    poz = int(np.sum(diff > 0))
    ayni = poz if d["mean_diff"] >= 0 else int(np.sum(diff < 0))
    yon = "+" if d["mean_diff"] >= 0 else "−"
    print(f"{indent}{label:<44} Δ={d['mean_diff']:+.3f} "
          f"CI[{d['ci_lo']:+.3f},{d['ci_hi']:+.3f}] {z:>6} "
          f"perm={pf['p_two_sided']:.4f} wilc={w['p_two_sided']:.4f} "
          f"({ayni}/{len(a)} AYNI YÖN, işaret {yon}; {poz}/{len(a)} pozitif)")
    for satir in agg.ci_p_notu(dict(excl0=d["excludes_zero"], p=w["p_two_sided"],
                                    p_perm=pf["p_two_sided"])):
        print(f"{indent}  {satir}")
    agg.print_loo(loo, label, indent=indent + "  ")
    return d, loo


def validity_gate(ref, act):
    """GEÇERLİLİK KAPISI — `act` kolu referans koşumu BİREBİR üretmeli.

    Gerekçe: R2 aracı yalnız ağırlık OKUyan bir skor ve bir sayım ekler; `_learn`
    çağrılmaz, model RNG'si ilerlemez (`tests/test_prune_crit.py`). Dolayısıyla
    `act` kolunun her sayısı P2'nin `s5_blind_fixed` koşumuyla özdeş olmalıdır.
    ÇALARSA: ölçüm aracı ölçtüğünü değiştirmiştir → R2'nin geri kalanı şüphelidir."""
    print("\n" + "=" * 100)
    print("GEÇERLİLİK KAPISI — `--prune-crit act` referansı birebir üretiyor mu?")
    print("=" * 100)
    ok = {"ACC": 0, "etkin": 0, "bloklar": 0, "bütçe": 0, "döngü": 0}
    for r0, r1 in zip(ref, act):
        assert r0["seed"] == r1["seed"], "tohum sırası bozuk"
        ok["ACC"] += int(abs(r0["adaptive"] - r1["adaptive"]) < 1e-9)
        ok["etkin"] += int(r0["adapt_eff"] == r1["adapt_eff"])
        ok["bloklar"] += int(list(r0["discovered_blocks"]) == list(r1["discovered_blocks"]))
        ok["bütçe"] += int(r0["bud_a"] == r1["bud_a"])
        ok["döngü"] += int(r0.get("grow_loop") == r1.get("grow_loop"))
    n = len(ref)
    for k, v in ok.items():
        print(f"  {k:<10}: {v}/{n}")
    passed = all(v == n for v in ok.values())
    print("  ✓ KAPI GEÇTİ — ölçüm aracı (magnitüd skoru + örtüşme sayımı) bütçe- ve"
          if passed else "  🔴 KAPI ÇALDI — araç sonucu DEĞİŞTİRDİ.")
    print("    RNG-nötr; `act` kolu P2'nin sayılarıdır." if passed else
          "    R2'nin geri kalanı ŞÜPHELİdir; önce araç düzeltilir.")
    return passed


def overlap_table(rows):
    """R2'nin BİRİNCİL tablosu — hepsi SAYIM, CI'sı yok, arena gürültüsünden bağımsız."""
    print("\n" + "=" * 100)
    print("⭐ BİRİNCİL METRİK — SAYIM (arena çözünürlüğünden BAĞIMSIZ)")
    print("=" * 100)
    hdr = (f"{'kol':<8}{'aday':>8}{'act buduyor':>14}{'mag buduyor':>14}"
           f"{'boy-eşl. örtüşme':>19}{'rastgele':>10}{'κ':>8}")
    print(hdr); print("-" * len(hdr))
    first = None
    for name, recs in rows:
        o = [r["prune_overlap"] for r in recs]
        n = sum(x["n"] for x in o); ka = sum(x["k_act"] for x in o)
        km = sum(x["k_mag"] for x in o); ov = sum(x["overlap_k"] for x in o)
        # Şans-düzeltilmiş uyum: iki küme de k boyutunda olduğu için rastgele
        # örtüşme beklentisi k/n'dir. κ = (gözlenen − şans) / (1 − şans);
        # κ=0 rastgele, κ=1 özdeş. Ham yüzde tek başına yanıltıcıdır: k/n büyükse
        # rastgele iki küme bile yüksek örtüşür.
        obs = ov / max(1, ka); ch = ka / max(1, n)
        kap = (obs - ch) / (1 - ch) if ch < 1 else float("nan")
        print(f"{name:<8}{n:>8}{ka:>9} (%{100*ka/max(1,n):4.1f})"
              f"{km:>9} (%{100*km/max(1,n):4.1f})"
              f"{ov:>10}/{ka:<4} = %{100*obs:4.1f}"
              f"{100*ch:>9.1f}%{kap:>8.2f}")
        if first is None:
            first = (n, ka, km, ov)
    print("\n  κ = şans-düzeltilmiş uyum (0 = rastgele, 1 = özdeş). Ham yüzde tek başına")
    print("    yanıltıcıdır: budama oranı yüksekse rastgele iki küme bile çok örtüşür.")
    print("\n  ⚠ Örtüşme her koşumda ölçülür (iki skor da hesaplanır, kriterden")
    print("    bağımsız) ama koldan kola DEĞİŞİR: budama farklı olunca sonraki")
    print("    görevlerin ağı da farklılaşır. Yani bu, o KOLUN yörüngesindeki")
    print("    örtüşmedir. Karşılaştırma için `act` satırı referanstır.")
    return first


def main():
    p = argparse.ArgumentParser(description="R2 — budama kriteri raporu")
    p.add_argument("arms", nargs="*", help="ad=dosya.jsonl (act/mag/magk)")
    p.add_argument("--ref", default="p2_blind_fixed.jsonl",
                   help="geçerlilik kapısı referansı (P2'nin kör-sabit koşumu)")
    p.add_argument("--out", default=None, help="UTF-8 log dosyası")
    a = p.parse_args()
    install_out(a.out)

    rows = []
    for spec in a.arms:
        name, _, path = spec.partition("=")
        rows.append((name, agg.load_jsonl(path)))
    if not rows:
        p.error("en az bir kol verilmeli (ör. act=r2_crit_act.jsonl)")
    seeds = [r["seed"] for r in rows[0][1]]
    for name, recs in rows[1:]:
        if [r["seed"] for r in recs] != seeds:
            print(f"⚠ {name}: tohum kümesi FARKLI → eşleşmiş kıyas geçersiz")

    print("=" * 100)
    print(f"R2 — BUDAMA KRİTERİ: aktivite vs magnitüd  (tohumlar={seeds}, n={len(seeds)})")
    print("=" * 100)
    print("Ön-kayıt: `run_r2_prune_crit.sh` başlığı (sonuçlardan AYRI ve ÖNCE commitlendi).")
    print("Aynı kör takvim · aynı bütçe · aynı havuz · aynı eşik kuralı → TEK DEĞİŞEN SKOR.\n")

    hdr = (f"{'kol':<8}{'okuma':>7}{'ARAMA %':>9}{'cap':>6}{'etkin':>7}"
           f"{'budandı':>9}{'ACC adaptive':>16}{'ACC prune':>11}{'bütçe√':>8}{'havuz√':>8}")
    print(hdr); print("-" * len(hdr))
    for name, recs in rows:
        s = agg.moat_summary(recs)
        o = [r["prune_overlap"] for r in recs]
        cap = float(np.mean([x["n"] for x in o]))
        cut = cap - float(np.mean([r["adapt_eff"] for r in recs]))
        okb = "✓" if s["budget_spread"] <= 1.05 else "✗"
        pl = np.array([r["pools"] for r in recs], float).mean(0)
        okp = "✓" if max(pl) / max(1.0, min(pl)) <= 1.001 else "✗"
        print(f"{name:<8}{s.get('reads', float('nan')):>7.1f}"
              f"{s.get('search_pct', float('nan')):>9.1f}{cap:>6.0f}"
              f"{s['adapt_eff']:>7.0f}{cut:>9.0f}"
              f"{s['adaptive'][0]:>11.3f}±{s['adaptive'][1]:<4.3f}"
              f"{s['fixed_prune'][0]:>11.3f}{okb:>8}{okp:>8}")

    ref = agg.load_jsonl(a.ref)
    act = dict(rows).get("act")
    if act is not None and [r["seed"] for r in ref] == seeds:
        validity_gate(ref, act)

    overlap_table(rows)

    print("\n" + "=" * 100)
    print("KARAR SATIRLARI — DOĞRULUK (⚠ ÜÇÜNCÜL kanıt; M1: tohum-içi yayılım medyanı 0.123)")
    print("=" * 100)
    d_ref = None
    by = dict(rows)
    for other in ("magk", "mag"):
        if "act" in by and other in by:
            note = ("kapasite EŞİT, tek fark HANGİ nöron" if other == "magk"
                    else "⚠ kapasite EŞİT DEĞİL (eşik aktivite için ayarlı)")
            print(f"\n  act − {other}   ({note})")
            d, loo = _line(_col(by["act"], "adaptive"), _col(by[other], "adaptive"),
                           f"adaptive: act − {other}", seeds)
            if other == "magk":
                d_ref = (d, loo)

    print("\n" + "=" * 100)
    print("OKUMA")
    print("=" * 100)
    print("  • Budanan nöron sayısı ve örtüşme SAYIMdır → kesindir, CI'ı yoktur.")
    print("  • Doğruluk satırları ±0.05 mertebesinde; LOO uyarısı çalan satır")
    print("    KESİNLEŞTİRİLMEZ (engineering methodology rule).")
    if d_ref is not None:
        d, loo = d_ref
        if not d["excludes_zero"]:
            print("\n🔴 AKTİVİTE KRİTERİNİN MAGNİTÜDE KARŞI ÖLÇÜLEBİLİR ÜSTÜNLÜĞÜ YOK.")
            print("   (sayı-eşleşmeli kıyas: aynı kadar nöron budanıyor, tek fark HANGİSİ)")
            print("   ⇒ R1'in sonucu KESİNLEŞİR: ayakta kalan mekanizma, gradual")
            print("     pruning'in spiking substrattaki UYGULAMASIdır — yeni yöntem değil.")
        elif d["mean_diff"] > 0 and not loo["flips"]:
            print("\n✅ AKTİVİTE KRİTERİ MAGNİTÜDDEN ÖLÇÜLEBİLİR BİÇİMDE İYİ (LOO temiz).")
            print("   ⚠ KESİNLEŞTİRME: md. 4 gereği YENİ tohumlarda (12–23) ön-kayıtlı")
            print("     doğrulama gerekir (L3/O2c deseni). Bu turda kesinleştirilmez.")
        elif d["mean_diff"] > 0:
            print("\n⚠ Aktivite lehine ama LOO ÇEVİRİYOR → KESİNLEŞTİRİLMEZ.")
        else:
            print("\n🔴 MAGNİTÜD KRİTERİ DAHA İYİ — dürüst negatif: literatürün kriteri")
            print("   bizimkinden üstün çıktı. Doğrudan yazılır.")
    print("=" * 100)


if __name__ == "__main__":
    main()
