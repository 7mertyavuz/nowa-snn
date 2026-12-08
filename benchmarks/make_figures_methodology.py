import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
"""
Metodoloji makalesi (HAT B) figürleri — F1…F6.

Veri: `figdata_methodology.py` (her sayı bir loga atıflı). Tema: `figstyle.py`.
Dış veri / GPU gerekmez — bunlar koşulmuş ölçümlerdir, figür yalnız çizer.

    cd benchmarks && python make_figures_methodology.py

⚠ Hiçbiri `figures/`'daki mevcut dosyalardan yeniden kullanılamaz: onlar mekanizma
makalesi (HAT A) için çizildi. Çıktı adları `figm*_` ön ekiyle ayrılır.

Figürler ve hangi bölüme hizmet ettikleri (docs/PREPRINT_METODOLOJI.md):
  F1 · varyans ayrıştırması          → §3 (çerçevenin karar sayısı)
  F2 · konfigürasyon uçurumu         → §3 (uçurum GENEL, aykırı değil)
  F3 · vaka serisi zaman çizelgesi   → §2 (13+1 vaka, hata sınıfına göre)
  F4 · LOO duyarlılık şeridi         → §2/§5 (aracın kendi değerinin kanıtı)
  F5 · literatür Δ ↔ gürültü tabanı  → §1 ⭐ MAKALENİN TEZİ
  F6 · bütçe confound'unun anatomisi → §2 (en merkezî vaka)
"""
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figdata_methodology as D  # noqa: E402
import figstyle as FS  # noqa: E402

FS.apply_style()
SCRIPT = "benchmarks/make_figures_methodology.py"
OUT = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "figures")

# Hata sınıfı → renk. Palet `figstyle`'ın doğrulanmış 4 hue'si + nötrler; 13 sınıf
# için hue yetmediğinden sınıflar AİLELERE göre gruplanır ve alfa ile ayrılır.
CLASS_COLOR = {
    "butce":      FS.WARN,        # muhasebe hataları — kırmızı aile
    "asimetri":   FS.WARN,
    "samanadam":  FS.ACCENT,      # karşılaştırma tasarımı — amber aile
    "secim":      FS.ACCENT,
    "karar":      FS.ACCENT,
    "dozaj":      FS.ACCENT,
    "ablasyon":   FS.ACCENT,
    "cozunurluk": FS.NOWA,        # ölçüm/istatistik — mor aile
    "aykiri":     FS.NOWA,
    "hedge":      FS.NOWA,
    "etiket":     FS.BASELINE,    # raporlama/süreç — teal aile
    "yayilma":    FS.BASELINE,
    "surec":      FS.BASELINE,
}
FAMILY = [("muhasebe", FS.WARN), ("karşılaştırma tasarımı", FS.ACCENT),
          ("ölçüm / istatistik", FS.NOWA), ("raporlama / süreç", FS.BASELINE)]


# ───────────────────────────────────────────────────────────── F1
def fig1_variance():
    """σ_konfig vs σ_tohum — ve karar istatistiği aynı eksende.

    Mesaj: tablolarda '± tohum' diye raporlanan yayılımın büyük kısmı tohum farkı
    DEĞİL, deneycinin keyfi blok seçimidir; ve ikisi de karar mertebesinin üstünde."""
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    arms = [r[0] for r in D.VAR_SPLIT]
    x = np.arange(len(arms)); w = 0.34
    cfg = [r[1] for r in D.VAR_SPLIT]
    sed = [r[2] for r in D.VAR_SPLIT]
    single = [r[3] for r in D.VAR_SPLIT]
    ax.bar(x - w / 2, cfg, w, color=FS.WARN, label="σ_KONFİGÜRASYON (blok seçimi)")
    ax.bar(x + w / 2, sed, w, color=FS.FIXED, label="σ_TOHUM")
    for i, (c, s, sg, sh) in enumerate(zip(cfg, sed, single, D.VAR_CONFIG_SHARE)):
        ax.text(i - w / 2, c + 0.0015, f"{c:.4f}", ha="center", va="bottom", fontsize=9)
        ax.text(i + w / 2, s + 0.0015, f"{s:.4f}", ha="center", va="bottom", fontsize=9)
        ax.text(i, max(c, s) + 0.011, f"oran {c/s:.2f}×\nvaryansın %{sh*100:.0f}'i konfig.",
                ha="center", va="bottom", fontsize=9, color=FS.WARN, weight="bold")
        ax.plot([i - 0.44, i + 0.44], [sg, sg], ls=":", lw=1.6, color=FS._INK_SOFT)
        ax.text(i, sg + 0.0012, f"tek-noktalı sd {sg:.4f}", va="bottom", ha="center",
                fontsize=8, color=FS._INK_SOFT)
    ax.axhline(D.DECISION_SCALE, color=FS.NOWA, ls="--", lw=2.0)
    ax.text(len(arms) - 0.46, D.DECISION_SCALE - 0.0022,
            f"ölçmeye çalıştığımız etki (±{D.DECISION_SCALE:.2f})",
            fontsize=9, color=FS.NOWA, weight="bold", ha="right", va="top")
    ax.set_xticks(x); ax.set_xticklabels(arms)
    ax.set_ylabel("standart sapma (doğruluk)")
    ax.set_ylim(0, 0.082)
    ax.set_title("F1 · Gürültünün iki ekseni: konfigürasyon seçimi vs tohum\n"
                 "12 tohum × 5 blok noktası (240 koşum), bütçe ve havuz SABİT")
    ax.legend(loc="upper right")
    return FS.save(fig, "figm1_variance_split", outdir=OUT, script=SCRIPT)


# ───────────────────────────────────────────────────────────── F2
def fig2_cliff():
    """Konfigürasyon uçurumu: tohum 4 örneği + 12 tohumun yayılım dağılımı.

    Mesaj: uçurum tohum 4'e ÖZGÜ DEĞİL — 0/12 tohum karar mertebesinin altında."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.2, 4.3),
                                   gridspec_kw={"width_ratios": [1.25, 1]})
    offs = D.BLOCK_OFFSETS
    for seed, blk, accs, sp in D.BLOCK_TRACES:
        if seed in (4, 5):
            continue
        axL.plot(offs, accs, color=FS.MUTED, lw=1.0, alpha=0.55, zorder=1)
    s4 = next(t for t in D.BLOCK_TRACES if t[0] == 4)
    s5 = next(t for t in D.BLOCK_TRACES if t[0] == 5)
    axL.plot(offs, s4[2], "o-", color=FS.WARN, lw=2.6, zorder=3,
             label=f"tohum 4 — yayılım {s4[3]:.3f} (en geniş)")
    axL.plot(offs, s5[2], "s-", color=FS.BASELINE, lw=2.2, zorder=3,
             label=f"tohum 5 — yayılım {s5[3]:.3f} (EN DAR)")
    mid = float(np.mean(s4[2]))
    for o, a in zip(offs, s4[2]):
        dy = 11 if a >= mid else -15          # tepe üstte, çukur altta → çakışma yok
        axL.annotate(f"{a:.3f}", (o, a), textcoords="offset points", xytext=(0, dy),
                     ha="center", fontsize=8, color=FS.WARN)
    axL.plot([], [], color=FS.MUTED, lw=1.0, label="diğer 10 tohum")
    axL.set_xticks(offs)
    axL.set_xlabel("üniform blok boyutuna eklenen offset (nöron)")
    axL.set_ylabel("class-IL doğruluğu (fixed_prune)")
    axL.set_title("Aynı tohum, aynı bütçe, aynı havuz —\nyalnız ±4 nöronluk keyfi bir seçim")
    axL.legend(loc="lower left", fontsize=8.5)

    sp = np.array([t[3] for t in D.BLOCK_TRACES])
    order = np.argsort(sp)
    ypos = np.arange(len(sp))
    cols = [FS.WARN if D.BLOCK_TRACES[i][0] == 4 else
            (FS.BASELINE if D.BLOCK_TRACES[i][0] == 5 else FS.FIXED) for i in order]
    axR.barh(ypos, sp[order], color=cols, height=0.68)
    axR.set_yticks(ypos)
    axR.set_yticklabels([f"tohum {D.BLOCK_TRACES[i][0]}" for i in order], fontsize=9)
    axR.axvline(D.DECISION_SCALE, color=FS.NOWA, ls="--", lw=2.0)
    axR.text(D.DECISION_SCALE - 0.006, len(sp) - 0.4,
             f"karar mertebesi ±{D.DECISION_SCALE:.2f}", fontsize=8.8,
             color=FS.NOWA, weight="bold", va="top", ha="right", rotation=90)
    axR.axvline(D.BLOCK_SPREAD_MEDIAN, color=FS._INK, ls=":", lw=1.8)
    axR.text(D.BLOCK_SPREAD_MEDIAN + 0.005, len(sp) - 0.4,
             f"medyan {D.BLOCK_SPREAD_MEDIAN:.3f}", fontsize=8.8, color=FS._INK,
             va="top", ha="left", rotation=90)
    axR.set_xlabel("tohum-içi yayılım (max − min)")
    axR.set_title("0/12 tohum ≤ 0.05 —\narenanın EN KARARLI tohumu bile üstünde")
    fig.suptitle("F2 · Konfigürasyon uçurumu GENELDİR, tohum 4'e özgü değil",
                 fontsize=12, weight="bold", color=FS._INK, y=1.02)
    fig.tight_layout()
    return FS.save(fig, "figm2_config_cliff", outdir=OUT, script=SCRIPT)


# ───────────────────────────────────────────────────────────── F3
def fig3_timeline():
    """Vaka serisi zaman çizelgesi — 14 geri çekme/daraltma, hata sınıfına göre."""
    days = sorted({c[0] for c in D.CASES})
    dx = {d: i for i, d in enumerate(days)}
    fig, ax = plt.subplots(figsize=(14.5, 5.4))
    lanes = {}
    for day, tur, name, cls, sapma in D.CASES:
        x = dx[day]
        lane = lanes.get(x, 0); lanes[x] = lane + 1
        y = -lane
        ax.scatter([x], [y], s=130, color=CLASS_COLOR[cls], zorder=3,
                   edgecolors="none")
        ax.text(x + 0.09, y, f"{name}  ", fontsize=9.5, va="center", weight="bold")
        ax.text(x + 0.09, y - 0.36, f"{tur} · {sapma}", fontsize=8,
                va="center", color=FS._INK_SOFT)
    ax.set_xticks(range(len(days)))
    ax.set_xticklabels([f"2026-{d}" for d in days])
    ax.set_xlim(-0.35, len(days) - 0.05)
    ax.set_ylim(-max(lanes.values()) - 0.5, 0.8)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    for x in range(len(days)):
        ax.axvline(x, color=FS._GRID, lw=0.8, alpha=0.4, zorder=0)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=lab, markersize=8)
               for lab, c in FAMILY]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.005, 1.0),
              title="hata sınıfı ailesi", title_fontsize=9, fontsize=9)
    ax.set_title("F3 · On dört ölçüm hatası, dört gün — hepsi KENDİ kontrollerimizle "
                 "yakalandı\n(tarih = düzeltmenin dokümana girdiği commit günü)")
    return FS.save(fig, "figm3_case_timeline", outdir=OUT, script=SCRIPT)


# ───────────────────────────────────────────────────────────── F4
def fig4_loo():
    """LOO duyarlılık şeridi — bir satırın tek tohumla çevrilmesi.

    Mesaj: aynı veri, aynı n; tek bir tohum çıkarıldığında iki satır 0-dışına
    DÖNÜYOR, iki satır dönmüyor. Uyarı HER satırda çalmıyor → bilgi taşıyor."""
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ys = np.arange(len(D.LOO_ROWS))[::-1]
    for y, (lab, d, lo, hi, excl, llo, lhi, flips) in zip(ys, D.LOO_ROWS):
        col = FS.NOWA if excl else FS.FIXED
        ax.plot([lo, hi], [y, y], lw=3.2, color=col, solid_capstyle="round",
                alpha=0.85, zorder=2)
        ax.plot([llo, lhi], [y + 0.26, y + 0.26], lw=2.0, color=FS.WARN
                if flips else FS.BASELINE, solid_capstyle="round", zorder=2)
        ax.scatter([d], [y], s=70, color=col, zorder=3, edgecolors="none")
        tag = "0-DIŞI" if excl else "null"
        ax.text(hi + 0.006, y, f"  Δ={d:+.3f}  {tag}", va="center", fontsize=9,
                color=col, weight="bold")
        if flips:
            ax.text(lhi + 0.006, y + 0.26,
                    f"  ⚠ tohum {flips} çıkarılınca ÇEVİRİYOR", va="center",
                    fontsize=8.5, color=FS.WARN)
        else:
            ax.text(lhi + 0.006, y + 0.26, "  LOO temiz", va="center",
                    fontsize=8.5, color=FS.BASELINE)
    ax.axvline(0, color=FS._INK, lw=1.4)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in D.LOO_ROWS], fontsize=9)
    ax.set_xlabel("eşleşmiş Δ (doğruluk) — kalın: %95 bootstrap CI · ince: LOO Δ aralığı")
    ax.set_xlim(-0.14, 0.16)
    ax.set_title("F4 · Leave-one-out, n = 12: uyarı HER satırda çalmıyor\n"
                 "(k1_pool_12seed.log — çevirmenin YÖNÜ önemsiz, lehimize çeviren de uyarır)")
    return FS.save(fig, "figm4_loo_strip", outdir=OUT, script=SCRIPT)


# ───────────────────────────────────────────────────────────── F5 ⭐
def fig5_literature():
    """⭐ MAKALENİN TEZİ: literatürün raporladığı etkiler ↔ ölçülen gürültü tabanı.

    ⚠ Ve figürün YAPMADIĞI çıkarım altyazıya yazılır: gürültü tabanı BİZİM
    arenamızda ölçüldü; başka arenaların çözünürlüğü hakkında bir şey söylemez."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.6, 4.6),
                                   gridspec_kw={"width_ratios": [1.35, 1]})
    lits = sorted(D.LIT_DELTAS, key=lambda t: t[1])
    y = np.arange(len(lits))
    cols = [FS.MUTED if t[2] else FS.BASELINE for t in lits]
    axL.barh(y, [t[1] for t in lits], color=cols, height=0.66)
    axL.set_yticks(y); axL.set_yticklabels([t[0] for t in lits], fontsize=9)
    for yy, t in zip(y, lits):
        axL.text(t[1] + 0.12, yy, f"{t[1]:.2f}" + ("  (null iddia)" if t[2] else ""),
                 va="center", fontsize=8.5, color=FS._INK_SOFT)
    for val, lab, col, ls in (
            (D.OUR_DECISION, f"bizim karar mertebemiz  {D.OUR_DECISION:.1f} puan",
             FS.NOWA, "--"),
            (D.OUR_NOISE_FLOOR, f"BİZİM gürültü tabanımız  {D.OUR_NOISE_FLOOR:.1f} puan",
             FS.WARN, "-")):
        axL.axvline(val, color=col, ls=ls, lw=2.2, zorder=4)
        axL.text(val - 0.22, len(lits) - 0.55, lab, fontsize=8.8, color=col,
                 weight="bold", va="top", ha="right", rotation=90)
    axL.axvspan(0, D.OUR_NOISE_FLOOR, color=FS.WARN, alpha=0.06, zorder=0)
    axL.set_xlabel("manşet Δ (doğruluk PUANI, en güçlü baseline'a karşı)")
    axL.set_xlim(0, 15.5)
    axL.set_title(f"Manşet Δ'sı sayısal okunabilen 11 iş (14 işten)\nmedyan "
                  f"{D.LIT_MEDIAN_POS:.1f} puan (pozitif-iddia, n=9) · "
                  f"IQR [{D.LIT_IQR_POS[0]:.2f}, {D.LIT_IQR_POS[1]:.2f}]")

    labs = [p[0] for p in D.PRACTICE][::-1]
    var = np.array([p[1] for p in D.PRACTICE][::-1], float)
    kis = np.array([p[2] for p in D.PRACTICE][::-1], float)
    yok = np.array([p[3] for p in D.PRACTICE][::-1], float)
    yy = np.arange(len(labs))
    axR.barh(yy, var, color=FS.BASELINE, height=0.62, label="var")
    axR.barh(yy, kis, left=var, color=FS.ACCENT, height=0.62, label="kısmi")
    axR.barh(yy, yok, left=var + kis, color=FS.MUTED, height=0.62,
             label="yok / belirtilmemiş")
    for i, (v, k) in enumerate(zip(var, kis)):
        if v:
            axR.text(v / 2, i, f"{int(v)}", ha="center", va="center", fontsize=9,
                     color="white", weight="bold")
        if k:
            axR.text(v + k / 2, i, f"{int(k)}", ha="center", va="center", fontsize=9,
                     color="white", weight="bold")
    axR.set_yticks(yy); axR.set_yticklabels(labs, fontsize=9)
    axR.set_xlabel("iş sayısı (n = 14)")
    axR.set_xlim(0, 14)
    axR.legend(loc="lower right", fontsize=8.5)
    axR.set_title("Aynı 14 işin raporlama pratiği")
    fig.suptitle("F5 · Bu alt-alanda manşet etkiler, ölçülen konfigürasyon "
                 "gürültüsünden küçük", fontsize=12.5, weight="bold",
                 color=FS._INK, y=1.04)
    fig.text(0.5, -0.09,
             "⚠ Bu figür 'literatürdeki sonuçlar yanlış' DEMİYOR: 12,3 puanlık gürültü "
             "tabanı YALNIZ bu deponun arenasında (DVS128 class-IL, SpikingSSM2) ölçüldü.\n"
             "İddia edilen şey bir EKSİK ÖLÇÜMdür — taranan 14 işin hiçbiri kendi "
             "arenasının çözünürlüğünü raporlamıyor (0/14 σ_konfig vs σ_tohum).",
             ha="center", va="top", fontsize=8.6, color=FS._INK_SOFT)
    fig.tight_layout()
    return FS.save(fig, "figm5_literature_delta", outdir=OUT, script=SCRIPT)


# ───────────────────────────────────────────────────────────── F6
def fig6_budget():
    """Bütçe confound'unun anatomisi — Δ'nın eşitlemeyle kaybolması."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.4, 4.0),
                                   gridspec_kw={"width_ratios": [1, 1.15]})
    labs = [b[0] for b in D.BUDGET_RATIOS]
    vals = [b[1] for b in D.BUDGET_RATIOS]
    x = np.arange(len(labs))
    axL.bar(x, vals, 0.5, color=FS.WARN)
    axL.bar(x, [D.BUDGET_AFTER] * len(x), 0.5, color=FS.BASELINE,
            label=f"düzeltmeden SONRA ({D.BUDGET_AFTER:.3f}×) — kırmızı fazlalık kalkar")
    for i, v in enumerate(vals):
        axL.text(i, v + 0.05, f"{v:.2f}×", ha="center", fontsize=10, weight="bold",
                 color=FS.WARN)
    axL.axhline(1.05, color=FS.NOWA, ls="--", lw=1.8)
    axL.text(len(labs) - 0.55, 0.98, "kabul eşiği 1.05×", fontsize=9, color=FS.NOWA,
             weight="bold", ha="right", va="top")
    axL.set_xticks(x); axL.set_xticklabels(labs, fontsize=9)
    axL.set_ylabel("adaptive / fixed gradyan adımı")
    axL.set_ylim(0, 3.5)
    axL.legend(loc="upper left", fontsize=8.5)
    axL.set_title("Ölçülen asimetri")

    axR.bar([0], [D.SAFA_UNMATCHED], 0.45, color=FS.MUTED)
    axR.bar([1], [D.SAFA_MATCHED], 0.45, color=FS.BASELINE)
    axR.errorbar([1], [D.SAFA_MATCHED],
                 yerr=[[D.SAFA_MATCHED - D.SAFA_MATCHED_CI[0]],
                       [D.SAFA_MATCHED_CI[1] - D.SAFA_MATCHED]],
                 fmt="none", ecolor=FS._INK, lw=2.0, capsize=6)
    axR.axhline(0, color=FS._INK, lw=1.2)
    axR.text(0, D.SAFA_UNMATCHED + 0.008, f"+{D.SAFA_UNMATCHED:.3f}\nGERİ ÇEKİLDİ",
             ha="center", fontsize=9.5, weight="bold", color=FS.WARN)
    axR.text(1, D.SAFA_MATCHED_CI[1] + 0.008,
             f"+{D.SAFA_MATCHED:.3f}\nCI [{D.SAFA_MATCHED_CI[0]:+.3f}, "
             f"{D.SAFA_MATCHED_CI[1]:+.3f}]\nnull", ha="center", fontsize=9,
             weight="bold", color=FS.BASELINE)
    axR.set_xticks([0, 1])
    axR.set_xticklabels(["bütçe EŞLEŞMEMİŞ\n(eski protokol)",
                         "bütçe EŞLEŞMİŞ\n(6 tohum)"], fontsize=9)
    axR.set_ylabel("Δ ACC (NOW-A − SAFA-tarzı)")
    axR.set_ylim(-0.06, 0.235)
    axR.set_title("Aynı deney, aynı kod — Δ'nın %90'ı bütçeydi")
    fig.suptitle("F6 · Vaka 1: eşleşmemiş eğitim bütçesi (üç manşet iddia bu yüzden "
                 "geri çekildi)", fontsize=12, weight="bold", color=FS._INK, y=1.04)
    fig.tight_layout()
    return FS.save(fig, "figm6_budget_confound", outdir=OUT, script=SCRIPT)


def main():
    for fn in (fig1_variance, fig2_cliff, fig3_timeline, fig4_loo,
               fig5_literature, fig6_budget):
        print("yazıldı:", fn())


if __name__ == "__main__":
    main()
