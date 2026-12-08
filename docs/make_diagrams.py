"""
Açıklayıcı mimari şemaları — saf matplotlib (veri/GPU gerektirmez). Bunlar ÖLÇÜM
değil ANLATIM'dır; ama mimariyi yanlış anlatmamak için ilgili koddan türetildiler:

  1. Nörogenez + apoptoz yaşam döngüsü   ← core.py NeuronPool free-list (O(1))
  2. e-prop vs BPTT                       ← eprop.py uygunluk izi (ileri-zaman)
  3. GROW-PROTECT izolasyonu              ← continual.py W[:n_frozen, n_in+idx]=0
  4. SynapseStore oku/yaz ayrımı          ← core.py add_synapse / compile / dirty

Tema `figstyle`'den gelir (tek kaynak, cwd-bağımsız). Çıktı: ../figures/diag*.png
Kullanım:  python make_diagrams.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import figstyle as fs
from figstyle import ACCENT, BASELINE, FIXED, GOOD, MUTED, NOWA, WARN

fs.apply_style()
OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
_SRC = "docs/make_diagrams.py"

_INK = "#5B6472"


def _box(ax, xy, w, h, text, fc, ec=None, fontsize=9, tc="white", weight="bold", alpha=1.0):
    ec = ec or fc
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                linewidth=1.4, edgecolor=ec, facecolor=fc, alpha=alpha,
                                mutation_aspect=1.0))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=tc, fontweight=weight, zorder=5)


def _arrow(ax, a, b, color=_INK, lw=1.8, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14,
                                 linewidth=lw, color=color, linestyle=ls,
                                 shrinkA=3, shrinkB=3, zorder=3))


def _blank(figsize, ylim=(0, 10)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 10); ax.set_ylim(*ylim); ax.axis("off")
    return fig, ax


# ============================================================ Diagram 1: yaşam döngüsü
def diag_lifecycle():
    fig, ax = _blank((9.2, 4.4), ylim=(1.6, 7.2))
    ax.set_title("Nöron yaşam döngüsü — pre-allocation + free-list ⇒ nörogenez O(1), apoptoz O(1)",
                 fontsize=11, color=_INK, pad=14)

    # free-list havuzu (sol): önceden ayrılmış slotlar, yığın (stack)
    _box(ax, (0.3, 3.4), 2.2, 3.4, "", "#EEF1F6", ec=MUTED, tc=_INK, weight="normal")
    ax.text(1.4, 6.55, "free-list  _free[]", ha="center", fontsize=8.5, color=_INK, fontweight="bold")
    ax.text(1.4, 6.2, "(pre-allocated slotlar)", ha="center", fontsize=7, color=MUTED)
    for i, y in enumerate([3.7, 4.25, 4.8, 5.35]):
        _box(ax, (0.7, y), 1.4, 0.42, f"slot {7-i}", MUTED, tc="white", fontsize=7.5, weight="normal")

    # döngü kutuları
    _box(ax, (3.4, 5.5), 2.4, 1.0, "add()  ·  O(1)\n_free.pop() → alive", GOOD, fontsize=8.5)
    _box(ax, (7.0, 5.5), 2.4, 1.0, "AKTİF nöron\nv, adapt, r_avg", NOWA, fontsize=8.5)
    _box(ax, (7.0, 2.2), 2.4, 1.0, "düşük aktivite\nr_avg < eşik", ACCENT, fontsize=8.5)
    _box(ax, (3.4, 2.2), 2.4, 1.0, "remove()  ·  O(1)\n_free.append(idx)", WARN, fontsize=8.5)

    _arrow(ax, (2.5, 5.3), (3.4, 5.9), color=GOOD)          # havuz → add
    _arrow(ax, (5.8, 6.0), (7.0, 6.0), color=NOWA)          # add → aktif
    _arrow(ax, (8.2, 5.5), (8.2, 3.2), color=ACCENT)        # aktif → düşük aktivite
    _arrow(ax, (7.0, 2.7), (5.8, 2.7), color=WARN)          # düşük → remove
    _arrow(ax, (3.9, 3.2), (1.7, 3.4), color=WARN)          # remove → havuza geri

    ax.text(2.75, 4.55, "slot ayır", fontsize=7.5, color=GOOD, rotation=32, ha="center")
    ax.text(4.7, 1.85, "slotu havuza İADE et  (fan-in/fan-out temizlenir)",
            fontsize=7.5, color=WARN, ha="center")
    ax.text(9.55, 4.3, "aktivite\nizlenir", fontsize=7.5, color=ACCENT, ha="center", va="center")
    ax.text(1.4, 3.05, "kopyalama/realloc YOK — kapasite sabit,\nyalnız 'alive' maskesi değişir",
            fontsize=7, color=_INK, ha="center", va="top")
    fs.save(fig, "diag1_lifecycle", OUT, script=_SRC)


# ============================================================ Diagram 2: e-prop vs BPTT
def diag_eprop_vs_bptt():
    fig, ax = _blank((9.6, 4.8), ylim=(0.5, 8.2))
    ax.set_title("Kredi-atama: BPTT zamanda geri sarar (büyüyen grafta İMKÂNSIZ) · "
                 "e-prop izi ileri zamanda birikir", fontsize=10.5, color=_INK, pad=12)
    T = [1.75, 3.35, 4.95, 6.55, 8.15]
    # --- üst şerit: BPTT ---
    yb = 7.3
    for i, x in enumerate(T):
        _box(ax, (x - 0.45, yb - 0.4), 0.9, 0.8, f"h{i+1}", BASELINE, fontsize=8)
    for i in range(len(T) - 1):
        _arrow(ax, (T[i] + 0.45, yb), (T[i + 1] - 0.45, yb), color=BASELINE)   # ileri
    for i in range(len(T) - 1, 0, -1):
        _arrow(ax, (T[i] - 0.45, yb - 0.55), (T[i - 1] + 0.45, yb - 0.55),
               color=WARN, ls="--", lw=1.5)                                    # geri
    ax.text(0.2, yb + 0.05, "BPTT", fontsize=10, color=BASELINE, fontweight="bold", va="center")
    ax.text(5.0, yb - 1.15, "geri yayılım: T'nin TAMAMINI saklamalı  →  büyüyen/dinamik grafta zincir kopar",
            fontsize=7.8, color=WARN, ha="center")

    # --- alt şerit: e-prop ---
    ye = 3.4
    for i, x in enumerate(T):
        _box(ax, (x - 0.45, ye - 0.4), 0.9, 0.8, f"h{i+1}", NOWA, fontsize=8)
    for i in range(len(T) - 1):
        _arrow(ax, (T[i] + 0.45, ye), (T[i + 1] - 0.45, ye), color=NOWA)       # ileri
        # her adımda ize katkı
        ax.add_patch(FancyArrowPatch((T[i], ye - 0.45), (T[i], ye - 1.15),
                     arrowstyle="-|>", mutation_scale=11, color=GOOD, lw=1.4))
    ax.add_patch(FancyArrowPatch((T[-1], ye - 0.45), (T[-1], ye - 1.15),
                 arrowstyle="-|>", mutation_scale=11, color=GOOD, lw=1.4))
    _box(ax, (1.0, 1.55), 7.9, 0.75,
         "uygunluk izi  e_ji(t) = ψ_j(t) · z̄_i(t)   —  yalnız İLERİ zamanda birikir (yerel)",
         GOOD, fontsize=8.5)
    ax.text(0.2, ye + 0.05, "e-prop", fontsize=9.5, color=NOWA, fontweight="bold", va="center")
    ax.text(5.0, 0.85, "öğrenme sinyali L_j(t)=ΣB_jk·err TEK-GEÇİŞ yayınlanır; saklanan geçmiş yok → O(1) bellek",
            fontsize=7.8, color=_INK, ha="center")
    fs.save(fig, "diag2_eprop_vs_bptt", OUT, script=_SRC)


# ============================================================ Diagram 3: GROW-PROTECT
def diag_grow_protect():
    fig, ax = _blank((8.6, 5.0), ylim=(0.4, 5.7))
    ax.set_title("GROW-PROTECT izolasyonu — tek yönlü: yeni nöron eskiyi OKUR, eskiye YAZAMAZ",
                 fontsize=10.5, color=_INK, pad=12)
    # 2x2 ağırlık matrisi bloğu: satır=hedef, sütun=kaynak. Bölme: eski(frozen) | yeni
    ox, oy, s = 2.2, 1.6, 3.0
    mid = s / 2
    # blok arka planları
    _box(ax, (ox, oy + mid), mid, mid, "", "#EAF6F1", ec=GOOD, tc=_INK, weight="normal")       # üst-sol eski←eski
    _box(ax, (ox + mid, oy + mid), mid, mid, "", "#FDEBEF", ec=WARN, tc=_INK, weight="normal") # üst-sağ eski←yeni (=0)
    _box(ax, (ox, oy), mid, mid, "", "#EFEAFB", ec=NOWA, tc=_INK, weight="normal")             # alt-sol yeni←eski
    _box(ax, (ox + mid, oy), mid, mid, "", "#EFEAFB", ec=NOWA, tc=_INK, weight="normal")       # alt-sağ yeni←yeni

    ax.text(ox + mid / 2, oy + s + 0.35, "kaynak: ESKİ\n(görev A, frozen)", ha="center", fontsize=8, color=GOOD)
    ax.text(ox + mid + mid / 2, oy + s + 0.35, "kaynak: YENİ\n(görev B)", ha="center", fontsize=8, color=NOWA)
    ax.text(ox - 0.35, oy + mid + mid / 2, "hedef:\nESKİ", ha="right", va="center", fontsize=8, color=GOOD)
    ax.text(ox - 0.35, oy + mid / 2, "hedef:\nYENİ", ha="right", va="center", fontsize=8, color=NOWA)

    ax.text(ox + mid / 2, oy + mid + mid / 2, "W: öğrenildi,\nA'da DONDU",
            ha="center", va="center", fontsize=7.5, color=GOOD, fontweight="bold")
    ax.text(ox + mid + mid / 2, oy + mid + mid / 2, "= 0\nW[:n_frozen,\nn_in+idx]",
            ha="center", va="center", fontsize=7.5, color=WARN, fontweight="bold")
    ax.text(ox + mid / 2, oy + mid / 2, "yeni OKUR\neski aktiviteyi",
            ha="center", va="center", fontsize=7.5, color=NOWA, fontweight="bold")
    ax.text(ox + mid + mid / 2, oy + mid / 2, "yeni↔yeni\nplastik",
            ha="center", va="center", fontsize=7.5, color=NOWA, fontweight="bold")

    # yan notlar
    ax.text(ox + s + 0.4, oy + mid + mid / 2,
            "① eskiye YAZMA yok\n   → A çıktısı değişmez", fontsize=8, color=WARN, va="center")
    ax.text(ox + s + 0.4, oy + mid / 2,
            "② frozen satır gradyanı 0\n   dW[:n_frozen,:]=0\n   → A devresi öğrenmede DONDU",
            fontsize=8, color=GOOD, va="center")
    ax.text(ox + s / 2, oy - 0.55,
            "Sonuç: B yeni kapasiteyle öğrenilir, A bit-bit korunur (catastrophic forgetting yok).",
            ha="center", fontsize=8, color=_INK)
    fs.save(fig, "diag3_grow_protect", OUT, script=_SRC)


# ============================================================ Diagram 4: SynapseStore
def diag_synapse_store():
    fig, ax = _blank((9.4, 4.8), ylim=(1.0, 7.6))
    ax.set_title("SynapseStore — yazma yolu (slack satır, O(1))  ·  okuma yolu (derlenmiş CSR)",
                 fontsize=10.5, color=_INK, pad=12)

    # yazma yolu (sol üst)
    _box(ax, (0.4, 6.0), 3.6, 1.0, "add_synapse(src,dst,w)\nO(1): satır sonuna yaz", GOOD, fontsize=8.5)
    _box(ax, (0.4, 4.3), 3.6, 1.2,
         "slack satırlar\ncol[cap,row_cap], w[cap,row_cap]\nrow_len[src] += 1", ACCENT,
         fontsize=8, tc="white")
    _arrow(ax, (2.2, 6.0), (2.2, 5.5), color=GOOD)
    ax.text(2.2, 3.95, "dirty=True · writes_since_compile++", fontsize=7.5, color=WARN,
            ha="center", va="center")

    # dirty bayrağı → derleme kapısı (orta)
    _box(ax, (4.3, 4.5), 2.2, 1.0, "maybe_compile\n(every=64)", FIXED, fontsize=8)
    _arrow(ax, (4.0, 5.0), (4.3, 5.0), color=WARN, ls="--")
    ax.text(5.4, 4.35, "amortize:\n64 yazmada 1 derleme", fontsize=7.5, color=_INK, ha="center", va="top")

    # okuma yolu (sağ)
    _box(ax, (6.9, 6.0), 2.7, 1.0, "compile()\nCSR üret, dirty=False", NOWA, fontsize=8.5)
    _box(ax, (6.9, 4.3), 2.7, 1.2,
         "derlenmiş CSR\nindptr[], indices[], data[]", NOWA, fontsize=8, alpha=0.75)
    _box(ax, (6.9, 2.4), 2.7, 1.0, "propagate()\nO(nnz) hızlı yayılım", BASELINE, fontsize=8.5)
    _arrow(ax, (6.5, 5.0), (6.9, 6.2), color=FIXED)
    _arrow(ax, (8.25, 6.0), (8.25, 5.5), color=NOWA)
    _arrow(ax, (8.25, 4.3), (8.25, 3.4), color=BASELINE)

    ax.text(4.8, 1.7,
            "Ayrım: sık ve ucuz YAZMA (topoloji büyür) ile yoğun-vektörize OKUMA'yı ayırır;\n"
            "CSR yalnız gerçekten gerektiğinde (dirty & eşik) yeniden derlenir.",
            ha="center", fontsize=8, color=_INK)
    fs.save(fig, "diag4_synapse_store", OUT, script=_SRC)


if __name__ == "__main__":
    diag_lifecycle(); diag_eprop_vs_bptt(); diag_grow_protect(); diag_synapse_store()
    print("semalar kaydedildi: diag1_lifecycle, diag2_eprop_vs_bptt, "
          "diag3_grow_protect, diag4_synapse_store (-> figures/)")
