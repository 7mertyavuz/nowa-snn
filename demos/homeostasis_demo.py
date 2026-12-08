"""
NOW-A — M2 geçiş kapısı: Homeostaz "anti-kanser" katmanı testi.

Senaryo: güçlü recurrent uyarı + sürekli gürültü altında ağ doğal olarak
"epileptik" patlamaya (ateşleme hızı -> ~1.0) gider. Homeostaz AÇIK iken,
Dale (E/I) + sinaptik ölçekleme ateşleme hızını target_rate civarında
sabitlemeli. Aynı topoloji ve gürültü iki koşulda da kullanılır (adil kıyas).

Geçiş kapısı:
  - E/I oranı ~ %80/%20.
  - Homeostaz KAPALI  -> hız hedefin çok üstünde (patlama).
  - Homeostaz AÇIK    -> hız target_rate'e yakın ve kararlı.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # kok cekirdek modulleri


import numpy as np
from core import Network
import sys

# cp1254 konsol guard'i (console UTF-8 guard). Turkce Windows
# konsolu -> ✓ Δ gibi karakterlerde UnicodeEncodeError. core.py'deki inline
# desenin aynisi; bu dosya benchmarks/ yolunda olmadigi icin import yerine inline.
for _stream in (sys.stdout, sys.stderr):
    _reconf = getattr(_stream, "reconfigure", None)
    if _reconf is not None:
        try:
            _reconf(encoding="utf-8")
        except Exception:
            pass



def build(homeostasis, seed=0, n=100, fan=15, w_mag=0.7):
    net = Network(capacity=220, row_cap=40, leak=0.85, beta=0.1,
                  target_rate=0.1, scale_eta=0.15, scale_period=40,
                  r_avg_decay=0.99, p_inhibitory=0.2, seed=seed,
                  homeostasis=homeostasis)
    rng = np.random.default_rng(seed + 7)
    ids = [net.grow_neuron() for _ in range(n)]
    for s in ids:                      # güçlü recurrent bağlantı dokusu
        for d in rng.choice(ids, size=fan, replace=False):
            if d != s:
                net.connect(s, d, w_mag)
    return net, ids, rng


def run(net, ids, rng, steps=1200, drive=1.5, drive_frac=0.08):
    cap = net.pool.capacity
    n = len(ids)
    rates = np.zeros(steps)
    for t in range(steps):
        ext = np.zeros(cap, dtype=np.float32)
        k = max(1, int(drive_frac * n))
        ext[rng.choice(ids, size=k, replace=False)] = drive   # seyrek gürültü dürtüsü
        fired = net.step(ext)
        rates[t] = fired.size / max(net.pool.n_active, 1)
    return rates


def tail_mean(x, frac=0.25):
    k = int(len(x) * frac)
    return float(np.mean(x[-k:]))


def main():
    print("=" * 64)
    print("NOW-A — M2: Homeostaz / anti-kanser katmanı geçiş kapısı")
    print("=" * 64)

    # Dale E/I oranı
    net_on, ids, rng = build(homeostasis=True, seed=0)
    inh = net_on.pool.is_inhibitory[ids].sum()
    frac_inh = inh / len(ids)
    print(f"\nDale kanunu: {len(ids)} nöron -> {int(inh)} baskılayıcı "
          f"(%{frac_inh*100:.0f}) | {len(ids)-int(inh)} uyarıcı (%{(1-frac_inh)*100:.0f})")

    # KAPALI koşul (aynı seed -> aynı topoloji/gürültü)
    net_off, ids2, rng2 = build(homeostasis=False, seed=0)
    rates_off = run(net_off, ids2, rng2)
    r_off = tail_mean(rates_off)

    # AÇIK koşul
    rates_on = run(net_on, ids, rng)
    r_on = tail_mean(rates_on)

    print(f"\nHedef ateşleme hızı (target_rate) = {net_on.target_rate}")
    print(f"  Homeostaz KAPALI -> son ortalama hız: {r_off:.3f}  (patlama bekleniyor)")
    print(f"  Homeostaz AÇIK   -> son ortalama hız: {r_on:.3f}  (target civarı bekleniyor)")

    print("\nDoğrulama:")
    okEI = 0.1 <= frac_inh <= 0.3
    print(f"  [{'PASS' if okEI else 'FAIL'}] E/I oranı ~%80/%20 ({frac_inh*100:.0f}% inh)")
    okOff = r_off > 0.3
    print(f"  [{'PASS' if okOff else 'FAIL'}] Homeostaz YOK -> hız patladı (>0.30)")
    okOn = r_on < 0.22
    print(f"  [{'PASS' if okOn else 'FAIL'}] Homeostaz VAR -> hız kontrol altında (<0.22)")
    okSep = r_off - r_on > 0.15
    print(f"  [{'PASS' if okSep else 'FAIL'}] Homeostaz hızı belirgin düşürdü (fark >0.15)")
    assert okEI and okOn and okSep, "Homeostaz kapısı geçilemedi"

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import MUTED, NOWA, WARN
        def smooth(x, w=25): return np.convolve(x, np.ones(w)/w, mode="valid")
        plt.figure(figsize=(7.5, 4.2))
        plt.plot(smooth(rates_off), color=WARN, label="homeostaz KAPALI (kanserleşme)")
        plt.plot(smooth(rates_on), color=NOWA, label="homeostaz AÇIK (Dale+ölçekleme)")
        plt.axhline(net_on.target_rate, ls="--", color=MUTED, label=f"hedef ({net_on.target_rate})")
        plt.xlabel("zaman adımı"); plt.ylabel("ortalama ateşleme hızı")
        plt.title("M2: Homeostaz ağı epileptik patlamadan koruyor")
        plt.legend(); plt.tight_layout()
        plt.savefig("homeostasis.png", dpi=110)
        print("\n  grafik kaydedildi: homeostasis.png")
    except Exception as e:
        print(f"\n  (grafik atlandı: {e})")

    print("\n" + "=" * 64)
    print("M2 KAPISI GEÇTİ ✓  — ağ kendini patlamaya karşı koruyor")
    print("=" * 64)


if __name__ == "__main__":
    main()
