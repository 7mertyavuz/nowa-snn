import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
r"""
P2 — KÖR TAKVİM raporu: arama KARARININ ölçülebilir değeri var mı? (2026-07-28)

SAF veri+istatistik (GPU yok). O turu şu rahatsız edici gözlemi bıraktı: daha AZ
arama → daha KÜÇÜK ağ → daha İYİ sonuç (`s4_pass1`). Bu, "self-sizing doğru boyutu
buluyor" hikâyesini destekleyen değil ZAYIFLATAN bir gözlemdir. Ayıran kontrol:
aynı büyüme takvimini KARAR ALMADAN koş.

İKİ KOL:
  `s5_blind_matched` — tohumun `s4`'te BULDUĞU görev-başı kapasite baştan verilir.
      ⚠ Bu kol bir GEÇERLİLİK KAPISIdır, bir deney değil: karar okuması
      `learn=False`'tur (ne bütçe ne RNG tüketir) → kör koşum karar veren koşumun
      YÖRÜNGESİNİ birebir üretmelidir. 12/12 tohumda birebir çıkmazsa hesaba
      katılmayan bir durum bağımlılığı var demektir ve P2'nin geri kalanı şüphelidir.
      (Aynı zamanda ölçülmüş bir OLGU: karar bedavadır, yalnız DURMA NOKTASINI seçer.)
  `s5_blind_fixed`   — TÜM tohumlarda aynı sabit takvim. P2'nin bilgi taşıyan kolu:
      "tohuma/göreve uyarlanmanın ölçülebilir değeri var mı?"

BİRİNCİL METRİK yine SAYIMdır (karar okuması). Doğruluk satırları ±0.05
mertebesindedir ve M1 bu arenanın onu çözemediğini ölçtü → LOO uyarısı çalan satır
KESİNLEŞTİRİLMEZ.

Çalıştır:
    python run_p2_report.py --s4 o2_s4_pass1.jsonl \
        blind_matched=p2_blind_matched.jsonl blind_fixed=p2_blind_fixed.jsonl \
        --out p2_report.log
    python run_p2_report.py --derive-from o2c_s4_new.jsonl   # sabit takvimi türet
"""
import argparse

import numpy as np

import _console_utf8  # noqa: F401
import moat_aggregate as agg
import stats as st
from moat_cli import install_out


def _col(recs, key):
    return np.array([r[key] for r in recs], float)


def derive_schedule(path, block=16):
    """`s5_blind_fixed`'in sabit takvimini bir kaynak koşumdan TÜRET: görev-başı
    ortalama bulunan kapasite, `block`'un katına yuvarlanır.

    ⚠ SIZINTI UYARISI: takvim, test edilecek tohumlardan TÜRETİLİRSE kör kol
    haksız avantaj alır (ve 'karar değersiz' sonucuna doğru yanlılık üretir).
    Bu yüzden kaynak, test kümesinden AYRI tohumlar olmalıdır."""
    recs = agg.load_jsonl(path)
    B = np.array([r["discovered_blocks"] for r in recs], float)
    sched = (np.round(B.mean(0) / block) * block).astype(int)
    return [r["seed"] for r in recs], B.mean(0), sched


def _line(a, b, label, seeds, indent="    "):
    """Eşleşmiş Δ + CI + Wilcoxon + LOO (L4 sözleşmesi: LOO çeviriyorsa uyarı)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = st.paired_bootstrap_diff(a, b)
    w = st.wilcoxon_signed_rank(a, b)
    loo = agg.leave_one_out(a, b, seeds)
    z = "0-DIŞI" if d["excludes_zero"] else "null"
    same = int(np.sum(np.sign(a - b) > 0))
    print(f"{indent}{label:<46} Δ={d['mean_diff']:+.3f} "
          f"CI[{d['ci_lo']:+.3f},{d['ci_hi']:+.3f}] {z:>6} p={w['p_two_sided']:.4f} "
          f"({same}/{len(a)} pozitif)")
    agg.print_loo(loo, label, indent=indent + "  ")
    return d, loo


def vacuity_gate(s4, matched):
    """GEÇERLİLİK KAPISI: `blind_matched` `s4`'ün adaptive kolunu BİREBİR üretmeli."""
    print("\n" + "=" * 100)
    print("GEÇERLİLİK KAPISI — `s5_blind_matched` karar veren koşumu birebir üretiyor mu?")
    print("=" * 100)
    ok_acc = ok_blk = ok_eff = 0
    for r4, rb in zip(s4, matched):
        assert r4["seed"] == rb["seed"], "tohum sırası bozuk"
        ok_acc += int(abs(r4["adaptive"] - rb["adaptive"]) < 1e-9)
        ok_blk += int(list(r4["discovered_blocks"]) == list(rb["discovered_blocks"]))
        ok_eff += int(r4["adapt_eff"] == rb["adapt_eff"])
    n = len(s4)
    print(f"  ACC birebir      : {ok_acc}/{n}")
    print(f"  bulunan bloklar  : {ok_blk}/{n}")
    print(f"  etkin nöron      : {ok_eff}/{n}")
    if ok_acc == ok_blk == ok_eff == n:
        print("  ✓ BEKLENEN SONUÇ. Karar okuması `learn=False`'tur → ne bütçe ne RNG")
        print("    tüketir; hedefi karar veren koşumun BULDUĞU değere sabitleyince")
        print("    yörünge özdeş çıkar. ⇒ `s5_blind_matched` VACUOUS bir kontroldür")
        print("    (engineering methodology rule)")
        print("    ve P2'nin kararı `s5_blind_fixed` koluyla verilir.")
        print("  ⇒ ÖLÇÜLEN OLGU: arama KARARI bedavadır; maliyeti olan şey karar DEĞİL,")
        print("    kademeli büyütmenin döngü-içi eğitim geçişleridir (P1 ile tutarlı).")
    else:
        print("  🔴 KAPI ÇALDI: kör kol karar veren koşumu üretmedi → hesaba katılmayan")
        print("     bir durum bağımlılığı var. P2'nin geri kalanı ŞÜPHELİdir.")
    return ok_acc == n


def main():
    p = argparse.ArgumentParser(description="P2 — kör takvim raporu")
    p.add_argument("arms", nargs="*", help="ad=dosya.jsonl (kör koşumlar)")
    p.add_argument("--s4", default="o2_s4_pass1.jsonl", help="karar veren referans koşum")
    p.add_argument("--derive-from", default=None,
                   help="sabit kör takvimi bu JSONL'den türet ve çık")
    p.add_argument("--out", default=None, help="UTF-8 log dosyası")
    a = p.parse_args()
    install_out(a.out)

    if a.derive_from:
        seeds, mean, sched = derive_schedule(a.derive_from)
        print(f"KAYNAK: {a.derive_from}  tohumlar={seeds}")
        print(f"görev-başı ortalama bulunan kapasite = {np.round(mean, 1).tolist()} "
              f"(toplam {mean.sum():.1f})")
        print(f"16'nın katına yuvarlanmış SABİT TAKVİM = {','.join(str(x) for x in sched)} "
              f"(toplam {int(sched.sum())})")
        return

    s4 = agg.load_jsonl(a.s4)
    seeds = [r["seed"] for r in s4]
    rows = [("s4_pass1 (KARAR VAR)", s4)]
    for spec in a.arms:
        name, _, path = spec.partition("=")
        recs = agg.load_jsonl(path)
        if [r["seed"] for r in recs] != seeds:
            print(f"⚠ {name}: tohum kümesi referanstan FARKLI → karşılaştırılamaz")
        rows.append((name, recs))

    print("=" * 100)
    print(f"P2 — KÖR TAKVİM: arama KARARININ değeri  (tohumlar={seeds}, n={len(seeds)})")
    print("=" * 100)
    print("BİRİNCİL METRİK = karar okuması (SAYIM → gürültüsüz, CI'sı yok).")
    print("⚠ 'arama payı %0' bir MUHASEBE ifadesidir: kör takvimde mimari önceden")
    print("  bellidir, ama kademeli büyütmenin döngü-içi bütçesi ('döngü' sütunu) DURUR.\n")
    hdr = (f"{'kol':<24}{'okuma':>7}{'ARAMA %':>9}{'döngü':>8}{'cap':>7}{'etkin':>7}"
           f"{'ACC adaptive':>15}{'ACC disc':>10}{'bütçe√':>8}")
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for name, recs in rows:
        s = agg.moat_summary(recs)
        # `grow_loop` yalnız P2 koşumlarında var; karar veren eski koşumlarda bu
        # büyüklük tam olarak `search_budget`'tir (döngü = arama) → geriye uyum.
        gl = float(np.mean([r.get("grow_loop", r.get("search_budget", float("nan")))
                            for r in recs]))
        okb = "✓" if s["budget_spread"] <= 1.05 else "✗"
        print(f"{name:<24}{s.get('reads', float('nan')):>7.1f}"
              f"{s.get('search_pct', float('nan')):>9.1f}{gl:>8.0f}"
              f"{s.get('grown_total', float('nan')):>7.0f}{s['adapt_eff']:>7.0f}"
              f"{s['adaptive'][0]:>10.3f}±{s['adaptive'][1]:<4.3f}"
              f"{s['fixed_discovered'][0]:>10.3f}{okb:>8}")
        summary[name] = recs

    if "blind_matched" in summary:
        vacuity_gate(s4, summary["blind_matched"])

    print("\n" + "=" * 100)
    print("KARAR SATIRLARI (⚠ arena çözünürlüğü ±0.05; M1: tohum-içi yayılım medyanı 0.123)")
    print("=" * 100)
    a4 = _col(s4, "adaptive")
    verdict = None
    if "blind_fixed" in summary:
        bf = _col(summary["blind_fixed"], "adaptive")
        print("\n⭐ ARAMA KARARININ DEĞERİ — karar veren `s4` vs SABİT kör takvim")
        print("   (aynı bütçe, aynı havuz, aynı kademeli büyütme; tek fark KARARIN kendisi)")
        d, loo = _line(a4, bf, "adaptive(s4) − s5_blind_fixed", seeds)
        flips = len(loo["flips"])
        if not d["excludes_zero"]:
            verdict = ("🔴 ARAMA KARARININ ÖLÇÜLEBİLİR DEĞERİ YOK. Kapasiteyi veriden "
                       "karar almadan\n   sabit bir takvimle artırmak, karar veren "
                       "aramayla ölçülemez farkta sonuç veriyor.\n   ⇒ Ayakta kalan "
                       "iddia: KADEMELİ BÜYÜTME + AKTİVİTEYE BAĞLI BUDAMA.")
        elif d["mean_diff"] > 0 and flips == 0:
            verdict = ("✅ ARAMA KARARININ DEĞERİ İLK KEZ GÖSTERİLDİ (LOO temiz). "
                       "⚠ KESİNLEŞTİRME:\n   engineering methodology contract md. 4 gereği YENİ tohumlarda "
                       "(24–35) ön-kayıtlı doğrulama gerekir.")
        elif d["mean_diff"] > 0:
            verdict = ("⚠ Kararın lehine ama LOO ÇEVİRİYOR → KESİNLEŞTİRİLMEZ "
                       "(İstatistik sözleşmesi).")
        else:
            verdict = ("🔴 KÖR TAKVİM DAHA İYİ: karar ölçülebilir biçimde ZARARLI. "
                       "Bu, mekanizma\n   iddiasının en dar hâlini bile aşan bir "
                       "negatif sonuçtur — dikkatle doğrula.")
    if "blind_matched" in summary:
        bm = _col(summary["blind_matched"], "adaptive")
        print("\n(geçerlilik) adaptive(s4) − s5_blind_matched  — 0.000 BEKLENİR:")
        _line(a4, bm, "adaptive(s4) − s5_blind_matched", seeds)
        if "blind_fixed" in summary:
            print("\nTOHUMA UYARLANMA — eşleşmeli kör takvim vs sabit kör takvim")
            print("   (ikisinde de KARAR yok; tek fark takvimin tohuma göre değişmesi)")
            _line(bm, _col(summary["blind_fixed"], "adaptive"),
                  "s5_blind_matched − s5_blind_fixed", seeds)

    # P2b: verilen HER kol çifti için eşleşmiş fark — hangi kolların karşılaştırıldığı
    # çağrıya bağlı olduğu için (ör. şekil kontrolü: blind_fixed vs blind_uniform)
    # özel satırların yanında genel bir tablo da basılır.
    if len(rows) > 2:
        print("\n" + "=" * 100)
        print("TÜM KOL ÇİFTLERİ (eşleşmiş Δ + LOO)")
        print("=" * 100)
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                ni, ri = rows[i]
                nj, rj = rows[j]
                _line(_col(ri, "adaptive"), _col(rj, "adaptive"), f"{ni} − {nj}", seeds)

    print("\n" + "=" * 100)
    print("OKUMA")
    print("=" * 100)
    print("  • Karar okuması SAYIMdır → 'kör' kolların 0 okuması KESİNdir.")
    print("  • Doğruluk satırları ±0.05 mertebesinde; LOO uyarısı çalan satır")
    print("    KESİNLEŞTİRİLMEZ (engineering methodology rule).")
    if verdict:
        print("\n" + verdict)
    print("=" * 100)


if __name__ == "__main__":
    main()
