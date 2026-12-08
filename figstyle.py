"""
NOW-A figür teması — TEK KAYNAK.

Depo kökündeki `matplotlibrc` yalnız cwd depo kökü olduğunda yüklenir; `benchmarks/`
ya da `demos/` içinden koşan script'ler onu GÖRMEZ, dolayısıyla aynı figür nereden
koştuğuna göre farklı çıkardı. Bu modül paleti+temayı PROGRAMATİK olarak uygular:

    import figstyle
    figstyle.apply_style()

artık cwd'den bağımsızdır. Ham hex dağıtmak yerine ANLAMSAL sabitler kullan
(NOWA, FIXED, BASELINE, WARN, GOOD, ACCENT, MUTED) — figürler tek bir kimlik taşır.

Palet, dataviz doğrulayıcısından (OKLab CVD/kontrast) geçti: kategorik hue'ler
{NOWA, BASELINE, WARN, ACCENT} GitHub'ın hem AÇIK (#ffffff) hem KOYU (#0d1117)
zemininde ≥3:1 kontrast ve ΔE ayrımını sağlar. Zemin ŞEFFAF çizilir; böylece
figür GitHub sayfasıyla bütünleşir ve iki temada da okunur.
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- anlamsal palet
NOWA     = "#8B5CF6"   # bizim yöntem (self-sizing / nörogenez) — kahraman mor
BASELINE = "#0D9488"   # MLP / standart / referans öğrenici — teal
WARN     = "#E11D48"   # dürüst negatif / sınır / BPTT çöküşü — rose
ACCENT   = "#D97706"   # ikincil vurgu (ör. TTFS, top-k) — amber
GOOD     = "#16A34A"   # tasarruf / eğri-üstü pozitif marj — yeşil (DAİMA etiketli)
FIXED    = "#64748B"   # sabit-kapasite baseline — nötr arduvaz (kasıtlı gri)
MUTED    = "#94A3B8"   # şans çizgisi / ızgara / hayalet — açık gri

# Sıralı kategorik döngü: yalnız doğrulanmış 4 hue + nötr gri.
CYCLE = [NOWA, BASELINE, WARN, ACCENT, FIXED]

# Zemin-bağımsız (şeffaf PNG) mürekkep: hem beyaz hem #0d1117 üstünde okunur.
_INK      = "#5B6472"   # etiket / başlık / tik
_INK_SOFT = "#7A828F"   # ikincil not
_GRID     = "#AAB2BF"

_APPLIED = False


def apply_style():
    """matplotlibrc'yi cwd'den BAĞIMSIZ olarak uygular. Idempotent."""
    global _APPLIED
    plt.rcParams.update({
        "figure.facecolor":  "none",
        "figure.edgecolor":  "none",
        "savefig.facecolor": "none",
        "savefig.edgecolor": "none",
        "savefig.transparent": True,
        "savefig.bbox":      "tight",
        "savefig.dpi":       130,
        "figure.dpi":        120,
        "axes.facecolor":    "none",
        "axes.edgecolor":    _INK_SOFT,
        "axes.linewidth":    1.0,
        "axes.labelcolor":   _INK,
        "axes.titlecolor":   _INK,
        "axes.titlesize":    11,
        "axes.titleweight":  "bold",
        "axes.grid":         True,
        "axes.axisbelow":    True,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.prop_cycle":   mpl.cycler(color=CYCLE),
        "grid.color":        _GRID,
        "grid.alpha":        0.35,
        "grid.linewidth":    0.8,
        "text.color":        _INK,
        "xtick.color":       _INK_SOFT,
        "ytick.color":       _INK_SOFT,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "legend.facecolor":  "none",
        "legend.edgecolor":  _INK_SOFT,
        "legend.framealpha": 0.0,
        "legend.fontsize":   9,
        "lines.linewidth":   2.3,
        "lines.markersize":  6,
        "font.size":         11,
    })
    _APPLIED = True


def source_tag(fig, script):
    """Figürün köşesine üreten script'i yazan küçük bir kaynak-notu koyar."""
    fig.text(0.995, 0.005, script, ha="right", va="bottom",
             fontsize=6.5, color=_INK_SOFT, alpha=0.7)


def save(fig, name, outdir=None, script=None):
    """Tek yerden dpi + bbox + hedef dizin. `name` uzantısız ya da .png olabilir."""
    if outdir is None:
        outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(outdir, exist_ok=True)
    if not name.endswith(".png"):
        name += ".png"
    if script:
        source_tag(fig, script)
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=130, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return path
