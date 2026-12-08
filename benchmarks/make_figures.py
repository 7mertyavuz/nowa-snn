"""
Preprint şekilleri — kaydedilmiş benchmark sayılarından yayın-kalitesi grafikler.
Dış veri/eğitim gerektirmez; sayılar `figdata.py` üzerinden BENCHMARKS.md'den okunur
(tek kaynak, izlenebilir). Tema `figstyle.py`'den gelir → cwd'den bağımsız, tutarlı.

Çıktı: ../figures/fig1_moat.png, fig2_energy.png, fig3_baseline.png,
       fig4_apoptosis.png, fig5_dvs_moat.png, fig_locality_spectrum.png

Kullanım:  python make_figures.py   (nereden koşulursa koşulsun aynı çıkar)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import figstyle as fs
from figstyle import ACCENT, BASELINE, FIXED, GOOD, MUTED, NOWA, WARN

import figdata as D

fs.apply_style()
OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
_SRC = "benchmarks/make_figures.py"


# ---------------------------------------------------------------- Fig 1: moat
def fig_moat():
    """İki panel — çünkü hikâyenin merkezi artık ayrıştırma ve bütçedir.

    (sol) ACC vs etkin nöron, bütçe-eşleşmeli 6 tohum. `fixed_prune` (üniform
          aşırı-provizyon + AYNI apoptoz) adaptive'i yakalıyor → taşıyıcı mekanizma
          büyüt-sonra-buda; adaptive'in kalan değeri doğruluk değil, "83/görev"i
          kimse söylemeden bulmak.
    (sağ) Her yöntemin harcadığı eğitim bütçesi, eski protokol vs yeni. Confound'un
          neden oluştuğunu tek bakışta anlatır: eskiden adaptive 18.5k, fixed 9.9k
          gradyan adımı alıyordu (2.03×).
    """
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(11.0, 4.4),
                                  gridspec_kw={"width_ratios": [1.45, 1.0]})

    # ---- (sol) ACC vs etkin nöron -------------------------------------------
    fx = [f[1] for f in D.MOAT_MATCHED]
    fy = [f[2] for f in D.MOAT_MATCHED]
    fe = [f[3] for f in D.MOAT_MATCHED]
    ax.errorbar(fx, fy, yerr=fe, fmt="o", ms=9, color=FIXED, capsize=3,
                lw=0, elinewidth=1.2, zorder=3, label="fixed capacity (preset)")
    # üç nokta x≈191-195'te kümeleniyor → etiket yerleri elle ayrıştırıldı
    OFF = {"fixed_small": ((0, -34), "center"),
           "fixed_oracle": ((0, -34), "center"),
           "fixed_large": ((12, -2), "left"),
           "fixed_xlarge": ((0, -34), "center"),
           "fixed_prune": ((0, 15), "center")}
    for name, x, y, _s in D.MOAT_MATCHED:
        # fixed_prune vurgulanır: ayrıştırma kontrolü, figürün ana mesajı
        hi = name == "fixed_prune"
        (dx, dy), ha = OFF[name]
        ax.annotate(f"{name}\n({x} n)", (x, y), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=8,
                    color=ACCENT if hi else FIXED,
                    fontweight="bold" if hi else "normal")
    nx, ny, ns = D.MOAT_NOWA[1], D.MOAT_NOWA[2], D.MOAT_NOWA[3]
    ax.errorbar([nx], [ny], yerr=[ns], fmt="none", ecolor=NOWA,
                capsize=3, elinewidth=1.2, zorder=4)
    ax.scatter([nx], [ny], s=320, color=NOWA, marker="*", zorder=5,
               edgecolor="white", linewidth=1.0, label="NOW-A (no preset budget)")
    ax.annotate(f"NOW-A\n({nx} eff. n)", (nx, ny), textcoords="offset points",
                xytext=(-16, -6), ha="right", fontsize=9, color=NOWA,
                fontweight="bold")
    ax.axhline(D.MOAT_CHANCE, ls="--", color=MUTED, lw=1, label="chance")
    ax.set_xlabel("effective neurons"); ax.set_ylabel("final accuracy")
    ax.set_ylim(0, 1.15); ax.set_xlim(0, 700)
    ax.set_title("Budget-matched: accuracy is tied;\n"
                 "grow-then-prune is the load-bearing mechanism", fontsize=10.5)
    ax.legend(loc="center right", fontsize=8.5, frameon=False)

    # ---- (sağ) harcanan eğitim bütçesi --------------------------------------
    labels = ["NOW-A\nadaptive", "fixed\n(old protocol)", "fixed\n(matched)"]
    vals = [D.MOAT_BUDGET, D.MOAT_LEGACY_BUDGET, D.MOAT_BUDGET]
    cols = [NOWA, WARN, GOOD]
    bars = axb.bar(labels, vals, color=cols)
    for b, v in zip(bars, vals):
        axb.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,}".replace(",", " "),
                 ha="center", va="bottom", fontsize=8.5)
    # 6-tohum ORTALAMASI 1.87×; dokümanlarda manşete taşınan 2.03× ise yayınlanan
    # tek-tohum konfigürasyonundandır (seed 0: 20.100 vs 9.900). İkisi de doğru,
    # farkı yazmazsak okuyucu tutarsızlık sanır.
    ratio = D.MOAT_BUDGET / D.MOAT_LEGACY_BUDGET
    axb.annotate(f"{ratio:.2f}× more training\n= the retracted 'moat'",
                 xy=(1.0, D.MOAT_LEGACY_BUDGET * 1.05),
                 xytext=(1.0, D.MOAT_BUDGET * 0.80),
                 fontsize=8.5, color=WARN, ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="->", color=WARN, lw=1.1))
    axb.text(0.5, -0.20, "6-seed mean; the 2.03× quoted in the docs is the "
             "published seed-0 config (20 100 vs 9 900)",
             transform=axb.transAxes, ha="center", va="top",
             fontsize=7, color=MUTED)
    axb.set_ylabel("gradient steps (samples seen with learn=True)")
    axb.set_ylim(0, D.MOAT_BUDGET * 1.28)
    axb.set_title("Why the old result was wrong:\nunmatched training budget",
                  fontsize=10.5)

    fig.suptitle("Open-ended stream, 12 classes, 6 seeds (mean ± SD)",
                 fontsize=9.5, y=0.995, color=MUTED)
    fig.tight_layout()
    fs.save(fig, "fig1_moat", OUT, script=_SRC)


# ---------------------------------------------------------------- Fig 2: energy
def fig_energy():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    # (a) çıkarım enerjisi (nJ, log)
    ax = axes[0]
    cols = [NOWA, FIXED, FIXED]
    ax.bar(D.ENERGY_MODELS, D.ENERGY_NJ, color=cols)
    ax.set_yscale("log"); ax.set_ylabel("inference energy / sample (nJ)")
    for i, v in enumerate(D.ENERGY_NJ):
        lab = f"{v/1000:.2f} µJ" if v >= 1000 else f"{v} nJ"
        ax.text(i, v * 1.15, lab, ha="center", fontsize=8.5)
    ax.set_title("(a) Inference energy\n~14× vs MLP", fontsize=10)
    ax.set_ylim(50, 2e5)
    # (b) apoptoz tasarrufu
    ax = axes[1]
    bars_c = [FIXED, GOOD, GOOD]
    ax.bar(D.APOPT_NEURONS, D.APOPT_NJ, color=bars_c)
    for i, (v, s) in enumerate(zip(D.APOPT_NJ, D.APOPT_SAVING)):
        ax.text(i, v + 2, f"{v} nJ" + (f"\n−{s}%" if s else ""), ha="center", fontsize=8.5)
    ax.set_ylabel("inference energy / sample (nJ)"); ax.set_ylim(0, 125)
    ax.set_xlabel("effective neurons (apoptosis level)")
    ax.set_title("(b) Apoptosis → energy\n50% at half neurons", fontsize=10)
    # (c) kodlama
    ax = axes[2]
    labels = [c[0] for c in D.CODING]; vals = [c[1] for c in D.CODING]
    ax.bar(labels, vals, color=[ACCENT, FIXED])
    for i, v in enumerate(vals):
        ax.text(i, v + 12, f"{v} nJ", ha="center", fontsize=8.5)
    ax.set_ylabel("inference energy / sample (nJ)"); ax.set_ylim(0, 660)
    ax.set_title("(c) Coding\nTTFS 5.9× cheaper", fontsize=10)
    fig.suptitle("Measured energy (SynOps × pJ, 45 nm; E_AC=0.9 pJ, E_MAC=4.6 pJ)",
                 fontsize=11, y=1.02)
    fs.save(fig, "fig2_energy", OUT, script=_SRC)


# ---------------------------------------------------------------- Fig 3: baseline
def fig_baseline():
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    tasks = D.BASE_TASKS
    x = np.arange(len(tasks)); w = 0.24
    # güçlü-SNN bandı (~0.7-0.9) referans şeridi
    ax.axhspan(0.70, 0.90, color=GOOD, alpha=0.10, zorder=0)
    ax.text(1.42, 0.80, "strong-SNN\nband", fontsize=7.5, color=GOOD, ha="center", va="center")
    ax.bar(x - w, D.BASE_EPROP, w, color=FIXED, label="e-prop (local rule) — ceiling")
    ax.bar(x, D.BASE_SSM2, w, color=NOWA, label="spiking-SSM (ours)")
    ax.bar(x + w, [r if r is not None else 0 for r in D.BASE_MLP], w, color=BASELINE,
           label="rate-MLP reference")
    # naif-BPTT negatif kontrolü işaretle (DVS)
    for i, v in enumerate(D.BASE_BPTT):
        if v is not None:
            ax.scatter([i], [v], s=70, marker="x", color=WARN, zorder=5)
            ax.text(i + 0.04, v - 0.005, "naive BPTT-SSM", fontsize=7.5, color=WARN,
                    ha="left", va="top")
    for i, v in enumerate(D.BASE_EPROP):
        ax.text(i - w, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color=FIXED)
    for i, v in enumerate(D.BASE_SSM2):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.5, color=NOWA,
                fontweight="bold")
    for i, v in enumerate(D.BASE_MLP):
        if v is not None:
            ax.text(i + w, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color=BASELINE)
    for i, c in enumerate(D.BASE_CHANCE):
        ax.hlines(c, i - 1.5 * w, i + 1.5 * w, color=MUTED, lw=1, ls="--")
        ax.text(i - 1.5 * w, c + 0.008, f"chance {c:.3f}", fontsize=6.5, color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels(tasks)
    ax.set_ylabel("best test accuracy (joint)"); ax.set_ylim(0, 1.02)
    ax.set_title("Resolving the base-learner ceiling: spiking-SSM vs local e-prop\n"
                 "(real event benchmarks; +0.47 SHD, +0.22 DVS)", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    ax.annotate("e-prop ceiling\n(credit assignment)", (0.0, 0.30),
                xytext=(0.28, 0.16), fontsize=7.5, color=WARN,
                arrowprops=dict(arrowstyle="->", color=WARN, lw=1))
    fs.save(fig, "fig3_baseline", OUT, script=_SRC)


# ---------------------------------------------------------------- Fig 4: apoptosis
def fig_static():
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    pts = [(D.STATIC_PTS[0][0], D.STATIC_PTS[0][1], D.STATIC_PTS[0][2], FIXED),
           (D.STATIC_PTS[1][0], D.STATIC_PTS[1][1], D.STATIC_PTS[1][2], GOOD),
           (D.STATIC_PTS[2][0], D.STATIC_PTS[2][1], D.STATIC_PTS[2][2], NOWA)]
    # adaptive(220) ve pruned(250) aynı y=0.789'da bitişik → etiketleri karşılıklı ayır
    place = {FIXED: (0, -22, "center"), GOOD: (0, -24, "center"), NOWA: (0, 14, "center")}
    for name, x, y, c in pts:
        m = "*" if c == NOWA else "o"
        s = 320 if c == NOWA else 150
        ax.scatter([x], [y], s=s, color=c, marker=m, zorder=3,
                   edgecolor="white" if c == NOWA else "none", linewidth=1.0)
        dx, dy, ha = place[c]
        ax.annotate(f"{name}\n({x} neurons, {y:.3f})", (x, y),
                    textcoords="offset points", xytext=(dx, dy), ha=ha,
                    fontsize=8.5, color=c, fontweight="bold" if c == NOWA else "normal")
    ax.axhline(D.STATIC_MLP_ER, ls="--", color=BASELINE, lw=1.2)
    ax.text(505, D.STATIC_MLP_ER + 0.004,
            "MLP+ER (dense replay, static pixels)  — honest reference",
            fontsize=8, color=BASELINE, ha="right")
    ax.set_xlabel("effective neurons"); ax.set_ylabel("final accuracy")
    ax.set_xlim(150, 560); ax.set_ylim(0.72, 0.92)
    ax.set_title("Apoptosis: grow-then-prune matches static growth at half the neurons\n"
                 "(static 5-task class-incremental, 3 seeds)", fontsize=10.5)
    fs.save(fig, "fig4_apoptosis", OUT, script=_SRC)


# ---------------------------------------------------------------- Fig 5: DVS moat
def fig_dvs_moat():
    """⚠ 2026-07-25'te YENİDEN ÇİZİLDİ. Eski figür 3 tohumluk, bütçe-eşleşmemiş
    veriyle "self-sizing eğrinin ÜSTÜNDE" diyordu (+0.076 oklu anotasyon). O sonuç
    tekrarlanmadı: bütçe eşitlenmiş 6 tohumda adaptive fixed_large'a DENK (null) ve
    `fixed_prune`'un ALTINDA. Figür artık bunu gösteriyor — ok kaldırıldı, ayrıştırma
    kontrolü (fixed_prune) eklendi."""
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    fsm, fl, fp, ad = (D.DVS_FIXED_SMALL, D.DVS_FIXED_LARGE,
                       D.DVS_FIXED_PRUNE, D.DVS_ADAPTIVE)
    ax.errorbar([fsm[0], fl[0]], [fsm[1], fl[1]], yerr=[fsm[2], fl[2]], fmt="o",
                color=FIXED, ms=9, capsize=4, zorder=3, label="fixed capacity (preset)")
    ax.annotate(f"fixed_small\n({fsm[0]}, {fsm[1]:.3f})", (fsm[0], fsm[1]),
                textcoords="offset points", xytext=(8, -6), fontsize=8, color=FIXED)
    # üç nokta x≈285-320'de kümeleniyor → etiketler farklı yönlere dağıtıldı
    ax.annotate(f"fixed_large\n({fl[0]}, {fl[1]:.3f})", (fl[0], fl[1]),
                textcoords="offset points", xytext=(0, -32), ha="center",
                fontsize=8, color=FIXED)
    # AYRIŞTIRMA KONTROLÜ — bu figürün yeni ana mesajı
    ax.errorbar([fp[0]], [fp[1]], yerr=[fp[2]], fmt="s", color=ACCENT, ms=10,
                capsize=4, zorder=4, markeredgecolor="white", markeredgewidth=1.0,
                label="fixed_prune (uniform + same apoptosis)")
    ax.annotate(f"fixed_prune\n({fp[0]}, {fp[1]:.3f})", (fp[0], fp[1]),
                textcoords="offset points", xytext=(10, 10), ha="left",
                fontsize=8.5, color=ACCENT, fontweight="bold")
    ax.errorbar([ad[0]], [ad[1]], yerr=[ad[2]], fmt="*", color=NOWA, ms=20,
                capsize=4, zorder=5, markeredgecolor="white", markeredgewidth=1.0,
                label="NOW-A (self-sizing, no preset)")
    ax.annotate(f"NOW-A\n(~{ad[0]}, {ad[1]:.3f})", (ad[0], ad[1]),
                textcoords="offset points", xytext=(-14, -6), ha="right",
                fontsize=9, color=NOWA, fontweight="bold")
    # fixed_prune − adaptive farkı: CI 0'ı dışlıyor, yani fixed_prune ÜSTÜN.
    # Bracket noktaların SAĞINA çekildi ki kümeyi kesmesin.
    xb = 372
    ax.annotate("", xy=(xb, fp[1]), xytext=(xb, ad[1]),
                arrowprops=dict(arrowstyle="<->", color=WARN, lw=1.3))
    ax.plot([ad[0], xb], [ad[1], ad[1]], ls=":", color=WARN, lw=0.8, zorder=1)
    ax.plot([fp[0], xb], [fp[1], fp[1]], ls=":", color=WARN, lw=0.8, zorder=1)
    ax.text(xb + 6, (ad[1] + fp[1]) / 2,
            "Δ = −0.052\nCI excludes 0\n(fixed_prune wins)",
            fontsize=8, color=WARN, ha="left", va="center", fontweight="bold")
    ax.axhline(D.DVS_CHANCE, ls=":", color=MUTED, lw=1)
    ax.text(52, D.DVS_CHANCE + 0.007, f"chance {D.DVS_CHANCE:.3f}", fontsize=7, color=MUTED)
    ax.set_xlabel("effective neurons"); ax.set_ylabel("final accuracy")
    ax.set_xlim(40, 470); ax.set_ylim(0.05, 0.50)
    ax.set_title("Real-event class-IL (DVS128, thr=0.5, 6 seeds, budget-matched)\n"
                 "no self-sizing moat: uniform grow-then-prune wins", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fs.save(fig, "fig5_dvs_moat", OUT, script=_SRC)


# ------------------------------------------------------------ Fig: yerellik spektrumu
def fig_locality_spectrum():
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 1); ax.axis("off")
    ax.annotate("", xy=(9.6, 0.5), xytext=(0.4, 0.5),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.4))
    ax.text(5.0, 0.40, "kredi-atama KAPSAMI:  uzayda-yerel · zamanda-anlık  ──────▶  zamanda-global gradyan",
            fontsize=8, color=MUTED, ha="center")

    g = D.LOCALITY_GAIN
    pts = [
        (1.2, "R-STDP\n(literatür referansı)", FIXED,
         "pre/post + skaler ödül\nUYGULANMADI (NOW-A'te yok) —\nteorik alt-sınır"),
        (5.0, "e-prop\n(eprop.py, alif_eprop.py)", BASELINE,
         "iz e_ji(t)=ψ_j·z̄_i — yerel/ileri-zaman\nsinyal L_j(t)=ΣB_jk·err — TEK-GEÇİŞ broadcast\n"
         "BPTT yok · SHD tavanı 0.30"),
        (8.6, "SSM / diagonal-tarama\n(spiking_ssm2.py, ssm_core.py)", NOWA,
         "recurrence diagonal (kanal-yerel param)\nadjoint T'nin TAMAMINA kesin yayılır\n"
         f"gain@T=200: SSM {g['SSM']} vs BPTT {g['BPTT_vanish']}(söner)/patlar(ρ={g['BPTT_rho']})"),
    ]
    for x, label, c, note in pts:
        ax.scatter([x], [0.5], s=260, color=c, zorder=4, edgecolor="white", linewidth=1.0)
        ax.annotate(label, (x, 0.5), textcoords="offset points", xytext=(0, 26),
                    ha="center", fontsize=9, color=c, fontweight="bold")
        ax.annotate(note, (x, 0.5), textcoords="offset points", xytext=(0, -68),
                    ha="center", fontsize=7.2, color=c, linespacing=1.6)
    ax.set_title("Yerellik spektrumu: moat (grow/apoptoz) TAM YEREL — bu eksen SADECE öğrenici\n"
                 "\"tam yerel, backprop yok\" iddiası SSM ucu için over-claim (bkz docs/locality_claim.md)",
                 fontsize=9.5)
    fs.save(fig, "fig_locality_spectrum", OUT, script=_SRC)


if __name__ == "__main__":
    fig_moat(); fig_energy(); fig_baseline(); fig_static(); fig_dvs_moat()
    fig_locality_spectrum()
    print("kaydedildi:", ", ".join(sorted(os.listdir(OUT))))
