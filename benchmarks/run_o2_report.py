import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
r"""
O2 — ARAMA TAKVİMİ karşılaştırma tablosu (2026-07-27). SAF veri+istatistik (GPU yok).

BİRİNCİL METRİK: **arama payı (%)** ve onun sürücüsü **karar okuması sayısı**.
İkisi de `learn=True` çağrılarının SAYIMIndan gelir → tam sayı, tekrarlanabilir,
tohum/konfigürasyon gürültüsünden BAĞIMSIZ. M1 bu arenanın ±0.05'lik doğruluk
farklarını çözemediğini ölçtü (σ_konfig 0.061 > σ_tohum 0.036; tohum-içi yayılım
medyanı 0.123) — bu yüzden O2'nin kabul ölçütü doğruluk değil SAYIMdır.

İKİNCİL: doğruluk. Üç satır raporlanır, hepsi EŞLEŞMİŞ (aynı tohumlar):
  1. Δ(adaptive − fixed_discovered)  — "arama maliyeti" satırı; strateji bunu kapatıyor mu?
  2. Δ(adaptive_strateji − adaptive_baseline) — strateji adaptive'i İYİLEŞTİRDİ mi?
     (aynı tohum, aynı bütçe, aynı havuz; tek fark arama takvimi → temiz eşleşme)
  3. Δ(fixed_discovered_strateji − fixed_discovered_baseline) — ⚠ KONTROL: bulunan
     MİMARİ değiştiği için bu satır 0 değildir; ucuz aramanın mimariye bedeli budur.
⚠ Hiçbir doğruluk satırı LOO uyarısı çalarsa kesinleştirilmez (engineering methodology contract İstatistik
sözleşmesi). "Bulunan kapasite" sütunu doğruluğun YANINDA durur: ucuz arama daha
şişkin/kötü mimari bulabilir ve kazanç bütçede, kayıp mimaride olabilir.

Çalıştır:
    python run_o2_report.py --baseline o1_hb.jsonl \
        s1_coarse=o2_s1_coarse.jsonl s2_exp=o2_s2_exp.jsonl \
        s3_warm=o2_s3_warm.jsonl s3_s1=o2_s3_s1.jsonl s4_pass1=o2_s4_pass1.jsonl \
        --out o2_report.log
"""
import argparse

import numpy as np

import _console_utf8  # noqa: F401
import moat_aggregate as agg
import stats as st
from moat_cli import install_out

TARGET_PCT = 40.0          # O2 kabul ölçütü: arama payı bu değerin ALTINA inmeli


def _col(recs, key):
    return np.array([r[key] for r in recs], float)


def _line(a, b, label, seeds, indent="    "):
    """Eşleşmiş Δ + CI + Wilcoxon + LOO. LOO çeviriyorsa uyarı basar (L4 sözleşmesi)."""
    d = st.paired_bootstrap_diff(np.asarray(a, float), np.asarray(b, float))
    w = st.wilcoxon_signed_rank(np.asarray(a, float), np.asarray(b, float))
    loo = agg.leave_one_out(a, b, seeds)
    z = "0-DIŞI" if d["excludes_zero"] else "null"
    print(f"{indent}{label:<44} Δ={d['mean_diff']:+.3f} "
          f"CI[{d['ci_lo']:+.3f},{d['ci_hi']:+.3f}] {z:>6} p={w['p_two_sided']:.4f}")
    agg.print_loo(loo, label, indent=indent + "  ")
    return d, loo


def main():
    p = argparse.ArgumentParser(description="O2 arama takvimi karşılaştırması")
    p.add_argument("arms", nargs="*", help="ad=dosya.jsonl (strateji koşumları)")
    p.add_argument("--baseline", default="o1_hb.jsonl",
                   help="referans (baseline takvim) moat JSONL'i")
    p.add_argument("--out", default=None, help="UTF-8 log dosyası")
    a = p.parse_args()
    install_out(a.out)

    base = agg.load_jsonl(a.baseline)
    rows = [("baseline", base)]
    for spec in a.arms:
        name, _, path = spec.partition("=")
        rows.append((name, agg.load_jsonl(path)))

    seeds = [r["seed"] for r in base]
    print("=" * 100)
    print(f"O2 — ARAMA TAKVİMİ karşılaştırması  (tohumlar={seeds}, n={len(seeds)})")
    print("=" * 100)
    print("BİRİNCİL METRİK = arama payı (%) ve karar okuması (SAYIM → gürültüsüz).")
    print(f"Kabul ölçütü: en az bir strateji arama payını %{TARGET_PCT:.0f}'ın ALTINA indirmeli.\n")
    hdr = (f"{'strateji':<12}{'ARAMA %':>9}{'okuma':>7}{'okuma/gör':>11}"
           f"{'bulunan cap':>13}{'etkin':>7}{'ACC adaptive':>14}{'ACC disc':>10}{'bütçe√':>9}")
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for name, recs in rows:
        if [r["seed"] for r in recs] != seeds:
            print(f"⚠ {name}: tohum kümesi baseline'dan FARKLI "
                  f"({[r['seed'] for r in recs]}) → satır karşılaştırılabilir DEĞİL")
        s = agg.moat_summary(recs)
        sp = s.get("search_pct", float("nan"))
        rd = s.get("reads", float("nan"))
        gt = s.get("grown_total", float("nan"))
        okb = "✓" if s["budget_spread"] <= 1.05 else "✗"
        print(f"{name:<12}{sp:>9.1f}{rd:>7.1f}{rd/5:>11.2f}{gt:>13.0f}"
              f"{s['adapt_eff']:>7.0f}{s['adaptive'][0]:>9.3f}±{s['adaptive'][1]:<4.3f}"
              f"{s['fixed_discovered'][0]:>10.3f}{okb:>9}")
        summary[name] = (s, recs)

    b_s, b_recs = summary["baseline"]
    print(f"\nBaseline arama payı = %{b_s['search_pct']:.1f}  "
          f"({b_s.get('reads', float('nan')):.1f} karar okuması/koşum)")
    hit = [n for n, (s, _) in summary.items()
           if n != "baseline" and s.get("search_pct", 100) < TARGET_PCT]
    print(f"⭐ KABUL ÖLÇÜTÜ (%{TARGET_PCT:.0f} altı): "
          + (f"TUTTU → {hit}" if hit else "HİÇBİR STRATEJİ TUTMADI (dürüst negatif)"))

    print("\n" + "=" * 100)
    print("İKİNCİL — doğruluk (⚠ arena çözünürlüğü ±0.05'in altında; M1: tohum-içi "
          "yayılım medyanı 0.123)")
    print("=" * 100)
    for name, (s, recs) in summary.items():
        print(f"\n[{name}]  arama=%{s.get('search_pct', float('nan')):.1f}  "
              f"bulunan cap={s.get('grown_total', float('nan')):.0f}")
        _line(_col(recs, "adaptive"), _col(recs, "fixed_discovered"),
              "ARAMA MALİYETİ (adaptive − fixed_discovered)", seeds)
        if name != "baseline":
            _line(_col(recs, "adaptive"), _col(b_recs, "adaptive"),
                  "STRATEJİ ETKİSİ (adaptive − adaptive_baseline)", seeds)
            _line(_col(recs, "fixed_discovered"), _col(b_recs, "fixed_discovered"),
                  "MİMARİ BEDELİ (disc − disc_baseline)", seeds)
    print("\n" + "=" * 100)
    print("OKUMA:")
    print("  • Arama payı ve okuma sayısı SAYIMdır → bu satırlar kesindir.")
    print("  • Doğruluk satırları ±0.05 mertebesinde ve arena bunu çözemiyor (M1);")
    print("    LOO uyarısı çalan hiçbir satır KESİNLEŞTİRİLMEZ.")
    print("  • 'MİMARİ BEDELİ' satırı 0'dan farklıysa ucuz arama farklı bir mimari")
    print("    buluyor demektir: kazanç bütçede, kayıp (ya da kazanç) mimaride olabilir.")
    print("=" * 100)


if __name__ == "__main__":
    main()
