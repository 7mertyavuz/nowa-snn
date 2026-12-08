"""P1 (2026-07-28) — `s4_pass1`'de KARAR SİNYALİ gerçekten bozuk mu?

NEDEN. `s4_pass1` (`GROW_PASSES` 3 → 1) H1b'nin sinyal onarımını GERİ ALIYOR.
H1b, büyüme kararının "yarı-eğitilmiş ağın anlık görüntüsüne" baktığını teşhis
etmiş ve blok başına eğitim geçişini 1 → 3 yapmıştı; kabul ölçütü
**yumuşatılmış karar-sinyalinin ardışık-fark std'si < 0.15** idi (EVIDENCE §H1).
O turunda o düzeltmeyi geri alan takvim DAHA İYİ sonuç verdi. Soru: `s4`'te
sinyal ölçülebilir biçimde bozuk mu?

  std belirgin YÜKSEK (≳0.15) ama sonuç yine iyi → karar KALİTESİ önemsiz
                                                  (P2'nin sonucunu öngörür)
  std DÜŞÜK kalmış                              → EMA telafi ediyor; karar
                                                  hâlâ bilgi taşıyor olabilir

VERİ. Yeni koşum GEREKMEZ: `run_adaptive` her görevde `train_acc_izi(ham)` ve
`yumuşak(β)` izlerini zaten basıyor. Mevcut O turu logları 4 × 12 tohum × 5
görev = 240 iz taşıyor. Bu script o logları ayrıştırır → bütçe-nötr, sıfır GPU.

⚠ SINIR. `s4` görev başına daha AZ okuma yapar (4,35 vs 6,15) → izleri KISA.
Kısa izde std tahmini gürültülüdür ve `n_read ≥ 3` (yani ≥ 2 fark) olmayan iz
istatistiğe girmez. Bu yüzden iz-uzunluğu dağılımı da raporlanır.

Koş:
    python p1_signal_std.py                      # varsayılan 4 log
    python p1_signal_std.py --out p1_signal.log
"""
import argparse
import ast
import os
import re

import _console_utf8  # noqa: F401
import numpy as np

# (etiket, log dosyası, takvim) — O turunun dört koşumu
DEFAULT_LOGS = [
    ("baseline  tohum 0-11", "o1_hb.log", "baseline (GROW_PASSES=3)"),
    ("s4_pass1  tohum 0-11", "o2_s4_pass1.log", "s4 (GROW_PASSES=1)"),
    ("baseline  tohum 12-23", "o2c_baseline_new.log", "baseline (GROW_PASSES=3)"),
    ("s4_pass1  tohum 12-23", "o2c_s4_new.log", "s4 (GROW_PASSES=1)"),
]

# [adaptive] task0 ... train_acc_izi(ham)=[...] yumuşak(β=0.5)=[...] budandı=...
_RE = re.compile(r"task(\d+).*?train_acc_izi\(ham\)=(\[[^\]]*\]).*?"
                 r"yumuşak\(β=[^)]*\)=(\[[^\]]*\])")
_RE_SEEDS = re.compile(r"seeds=(\[[^\]]*\])")


def parse(path):
    """Log'daki her görev satırından (tohum, görev, ham iz, yumuşak iz) çıkar.

    Tohum kimliği başlıktaki `seeds=[...]` listesinden gelir: `task0` satırı her
    yeni tohumun başlangıcını işaretler (adaptive her tohumda ÖNCE koşar). Bu
    eşleme, iki takvimi (seed, task) çiftinde EŞLEŞMİŞ karşılaştırmayı sağlar."""
    out, seeds, si = [], [], -1
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not seeds:
                ms = _RE_SEEDS.search(line)
                if ms:
                    seeds = ast.literal_eval(ms.group(1))
            m = _RE.search(line)
            if m:
                ti = int(m.group(1))
                if ti == 0:
                    si += 1
                sid = seeds[si] if 0 <= si < len(seeds) else si
                out.append((sid, ti, ast.literal_eval(m.group(2)),
                            ast.literal_eval(m.group(3))))
    return out


def diff_stats(traces, min_len=3):
    """İz başına ardışık-fark std'si ve ort |Δ|. min_len'den kısa izler ATILIR
    (2 noktadan std kestirmek anlamsız). Döndürür: (std'ler, |Δ|'lar, atılan)."""
    stds, mads, skipped = [], [], 0
    for t in traces:
        if len(t) < min_len:
            skipped += 1
            continue
        d = np.diff(np.asarray(t, float))
        stds.append(float(np.std(d)))
        mads.append(float(np.mean(np.abs(d))))
    return np.array(stds), np.array(mads), skipped


def _fmt(a):
    return (f"medyan={np.median(a):.3f} ort={a.mean():.3f} "
            f"[{a.min():.3f}, {a.max():.3f}]") if len(a) else "—"


def report(rows):
    print("=" * 100)
    print("P1 — KARAR SİNYALİ ardışık-fark istatistiği (H1b kabul ölçütü: yumuşak std < 0.15)")
    print("=" * 100)
    print("Kaynak: mevcut O turu logları (yeni koşum yok, bütçe-nötr).")
    print("Metrik: bir görevin karar-sinyali izinde ardışık farkların std'si; "
          "iz başına bir değer.\n")
    hdr = (f"{'koşum':<24}{'iz':>4}{'kısa':>6}{'oku/gör':>9}  "
           f"{'HAM std':<34}{'YUMUŞAK std':<34}")
    print(hdr)
    print("-" * len(hdr))
    tab = {}
    for label, path, sched in rows:
        if not os.path.exists(path):
            print(f"{label:<24}  ⚠ log yok: {path}")
            continue
        tr = parse(path)
        raw = [a for _s, _t, a, _b in tr]
        smo = [b for _s, _t, _a, b in tr]
        rs, rm, sk = diff_stats(raw)
        ss, sm, _ = diff_stats(smo)
        reads = np.mean([len(a) for a in raw]) if raw else float("nan")
        tab[label] = dict(sched=sched, raw_std=rs, smo_std=ss, raw_mad=rm, smo_mad=sm,
                          n=len(tr), short=sk, reads=reads, traces=tr)
        print(f"{label:<24}{len(tr):>4}{sk:>6}{reads:>9.2f}  "
              f"{_fmt(rs):<34}{_fmt(ss):<34}")
    print()
    print(f"{'koşum':<24}  {'HAM ort|Δ|':<34}{'YUMUŞAK ort|Δ|':<34}")
    print("-" * len(hdr))
    for label, d in tab.items():
        print(f"{label:<24}  {_fmt(d['raw_mad']):<34}{_fmt(d['smo_mad']):<34}")

    # --- karar: H1b eşiği tutuyor mu, ve s4 baseline'dan kötü mü? --------------
    print("\n" + "=" * 100)
    print("OKUMA")
    print("=" * 100)
    for label, d in tab.items():
        ss = d["smo_std"]
        if not len(ss):
            continue
        med = float(np.median(ss))
        frac = float((ss >= 0.15).mean())
        verdict = "✓ H1b eşiği (<0.15) TUTUYOR" if med < 0.15 else "🔴 H1b eşiği AŞILDI"
        print(f"  {label:<24} yumuşak std medyan={med:.3f}  "
              f"izlerin %{100*frac:.0f}'i ≥ 0.15  → {verdict}")
    pairs = [("baseline  tohum 0-11", "s4_pass1  tohum 0-11"),
             ("baseline  tohum 12-23", "s4_pass1  tohum 12-23")]
    for b, s in pairs:
        if b in tab and s in tab:
            db, ds = tab[b], tab[s]
            for key, name in (("smo_std", "yumuşak std"), ("raw_std", "ham std")):
                mb, ms = float(np.median(db[key])), float(np.median(ds[key]))
                arrow = "YÜKSEK" if ms > mb else "DÜŞÜK"
                print(f"  {name:<12} medyan: baseline={mb:.3f} → s4={ms:.3f} "
                      f"({ms - mb:+.3f}, s4 daha {arrow})")

    # --- EŞLEŞMİŞ karar: aynı (tohum, görev) çiftinde baseline vs s4 -----------
    # İki takvim AYNI tohum ve AYNI görev üzerinde koşuyor → (seed, task) doğal
    # eşleşme birimidir. n = 24 tohum × 5 görev (kısa izler düşer).
    import stats as st
    print("\n  EŞLEŞMİŞ (aynı tohum, aynı görev; 24 tohum × 5 görev):")
    for key, name in (("raw", "HAM std"), ("smo", "YUMUŞAK std")):
        xb, xs = [], []
        for b, s in pairs:
            if b not in tab or s not in tab:
                continue
            mb = {(sd, ti): (a if key == "raw" else bb)
                  for sd, ti, a, bb in tab[b]["traces"]}
            ms = {(sd, ti): (a if key == "raw" else bb)
                  for sd, ti, a, bb in tab[s]["traces"]}
            for k in sorted(set(mb) & set(ms)):
                if len(mb[k]) >= 3 and len(ms[k]) >= 3:
                    xb.append(float(np.std(np.diff(np.asarray(mb[k], float)))))
                    xs.append(float(np.std(np.diff(np.asarray(ms[k], float)))))
        if not xb:
            continue
        d = st.paired_bootstrap_diff(np.array(xs), np.array(xb))
        zero = "0-DIŞI" if d["excludes_zero"] else "null (0 içeriyor)"
        print(f"    Δ({name}: s4 − baseline) = {d['mean_diff']:+.3f} "
              f"CI[{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}] {zero}   (n={len(xb)} çift)")

    print("\n  ⚠ SINIR: `s4` izleri KISA (görev başına daha az okuma) → std tahmini "
          "daha gürültülü;\n     'kısa' sütunu istatistiğe giremeyen (n_okuma < 3) "
          "iz sayısıdır.")
    print("  ⚠ Bu bir SİNYAL ölçümüdür, bir sonuç ölçümü değil: 'sinyal bozuk' "
          "kararın DEĞERSİZ\n     olduğunu kanıtlamaz — onu P2 (kör takvim) ölçer.")
    print("=" * 100)


def main():
    p = argparse.ArgumentParser(description="P1 — karar sinyali ardışık-fark std'si")
    p.add_argument("--out", default=None, help="UTF-8 log dosyası")
    a = p.parse_args()
    if a.out:
        from moat_cli import install_out
        install_out(a.out)
    report(DEFAULT_LOGS)


if __name__ == "__main__":
    main()
