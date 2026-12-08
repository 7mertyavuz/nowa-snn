"""
NOW-A — M4: SONSUZ ONLINE DÖNGÜ ("Sonsuz Yaşam" / always-on).

Ağ sonsuz bir veri AKIŞINDA yaşar: her adımda retina (encoder) dünyayı spike'a
çevirir, ağ online öğrenir (e-prop) ve bir "Sürpriz" (hareketli hata ortalaması)
izler.

Karar kapısı (M4 spec):
  • Sürpriz eşiği aşarsa  -> grow_neuron() (nörogenez) + 'cooldown' (soğuma).
  • Sürpriz düşerse       -> büyüme KENDİLİĞİNDEN durur, ağ kararlı çalışır.
Homeostaz (ateşleme-hızı reg.) akış boyunca patlamayı engeller.

Demo: akış 2 sınıfla başlar (ağ küçük başlar, öğrenir, sakin). Sonra DAĞILIM
KAYAR (4 sınıf) -> sürpriz fırlar -> ağ kendine nöron ekler -> toparlar -> durur.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # kok cekirdek modulleri

import numpy as np
from merge import GrowingNet
from encoder import SensoryEncoder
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



def main():
    print("=" * 66)
    print("NOW-A — M4: sonsuz online döngü (sürpriz-tetikli nörogenez)")
    print("=" * 66)
    n_in, C, T = 24, 4, 25
    rng0 = np.random.default_rng(0)
    protos = rng0.random((C, n_in))
    enc = SensoryEncoder(seed=1)
    dec = np.zeros(T); dec[16:] = 1.0
    rng = np.random.default_rng(2)

    net = GrowingNet(n_in, C, capacity=40, lr=6e-3, target_rate=0.12, seed=3)
    net.grow(12)                                 # 2 sınıf için yeterli başlangıç

    # WARM-UP: ağ akışa girmeden önce 2 sınıfı (A) öğrenip sakinleşir
    wl = rng.integers(0, 2, 48)
    wimg = np.clip(protos[wl] + rng.normal(0, 0.06, (48, n_in)), 0, 1)
    wspk = enc.rate(wimg, T, max_rate=0.7)
    wt = np.zeros((48, C)); wt[np.arange(48), wl] = 1.0
    wacc = 0.0
    for _ in range(300):
        wacc, _, _ = net.run(wspk, wt, dec, learn=True)
    print(f"warm-up sonrası 2-sınıf doğruluğu: {wacc:.2f}  (akışa sakin giriyor)")

    TICKS, B, SHIFT = 100, 24, 18
    INNER, WARMUP, COOL, GROW_K, THR, CAP = 4, 4, 5, 6, 0.30, 40
    surprise = 1.0 - wacc; last_grow = -COOL
    H = []; grow_ev = []

    for tk in range(TICKS):
        active = [0, 1] if tk < SHIFT else [0, 1, 2, 3]      # dağılım kayması
        labels = rng.choice(active, size=B)
        imgs = np.clip(protos[labels] + rng.normal(0, 0.08, (B, n_in)), 0, 1)
        spikes = enc.rate(imgs, T, max_rate=0.7)
        target = np.zeros((B, C)); target[np.arange(B), labels] = 1.0

        acc = rate = 0.0
        for _ in range(INNER):                                # tick başına birkaç online güncelleme
            acc, loss, rate = net.run(spikes, target, dec, learn=True)
        surprise = 0.8 * surprise + 0.2 * (1.0 - acc)         # hareketli hata ort.

        if tk > WARMUP and surprise > THR and (tk - last_grow) > COOL and net.n < CAP:
            net.grow(GROW_K); last_grow = tk; grow_ev.append((tk, net.n))

        H.append((tk, acc, surprise, net.n, rate))

    H = np.array(H)
    def win(a, b): m = (H[:, 0] >= a) & (H[:, 0] < b); return H[m]
    acc_p1 = win(SHIFT-15, SHIFT)[:, 1].mean()
    acc_dip = win(SHIFT, SHIFT+10)[:, 1].min()
    acc_end = H[-12:, 1].mean()
    n_start = int(H[0, 3]); n_end = int(H[-1, 3]); max_rate = H[:, 4].max()
    grew_pre = [e[0] for e in grow_ev if e[0] < SHIFT]
    grew_post = [e[0] for e in grow_ev if e[0] >= SHIFT]

    print(f"\nAkış: {TICKS} adım, kayış @ {SHIFT} (2 sınıf -> 4 sınıf), şans={1/C:.2f}")
    print(f"  doğruluk: kayış öncesi={acc_p1:.2f} -> kayış dibi={acc_dip:.2f} -> toparlama={acc_end:.2f}")
    print(f"  nöron: {n_start} -> {n_end}   büyüme@: kayış-öncesi={grew_pre} kayış-sonrası={grew_post}")
    print(f"  maks ateşleme hızı: {max_rate:.2f}")

    print("\nDoğrulama:")
    ok1 = acc_p1 > 0.85
    print(f"  [{'PASS' if ok1 else 'FAIL'}] Faz-1: küçük ağ 2 sınıfı öğrendi, sakin ({acc_p1:.2f}>0.85)")
    ok2 = len(grew_post) > 0
    print(f"  [{'PASS' if ok2 else 'FAIL'}] Nörogenez kayıştan SONRA sürprizle tetiklendi")
    ok3 = acc_end > acc_dip + 0.15
    print(f"  [{'PASS' if ok3 else 'FAIL'}] Büyüme sonrası doğruluk toparladı (+0.15)")
    ok4 = grow_ev and (TICKS-1 - grow_ev[-1][0]) > 12
    print(f"  [{'PASS' if ok4 else 'FAIL'}] Büyüme kendiliğinden durdu (akış sonunda sakin)")
    ok5 = max_rate < 0.6
    print(f"  [{'PASS' if ok5 else 'FAIL'}] Ateşleme hızı sınırlı ({max_rate:.2f}<0.6, kanser yok)")
    assert ok1 and ok2 and ok3 and ok4 and ok5, "M4 online döngü kapısı geçilemedi"

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import ACCENT, GOOD, MUTED, NOWA, WARN
        fig, ax = plt.subplots(3, 1, figsize=(8, 6.6), sharex=True)
        ax[0].plot(H[:, 0], H[:, 1], color=NOWA); ax[0].set_ylabel("doğruluk"); ax[0].set_ylim(0, 1.05)
        ax[0].axhline(1/C, ls="--", color=MUTED)
        ax[1].plot(H[:, 0], H[:, 2], color=ACCENT); ax[1].set_ylabel("sürpriz\n(hareketli hata)")
        ax[1].axhline(THR, ls="--", color=MUTED, label=f"eşik ({THR})"); ax[1].legend(fontsize=8)
        ax[2].step(H[:, 0], H[:, 3], color=GOOD, where="post"); ax[2].set_ylabel("nöron sayısı")
        ax[2].set_xlabel("akış adımı (zaman)")
        for a in ax:
            a.axvline(SHIFT, color=WARN, ls="-", alpha=0.55)
            for ev, _ in grow_ev: a.axvline(ev, color=GOOD, ls=":", alpha=0.5)
        ax[0].set_title("M4: dağılım kayınca sürpriz fırlar -> nörogenez -> toparlama -> büyüme durur")
        ax[0].text(SHIFT+1, 0.08, "dağılım kayması", color=WARN, fontsize=8)
        plt.tight_layout(); plt.savefig("online.png", dpi=110)
        print("\n  grafik kaydedildi: online.png")
    except Exception as e:
        print(f"\n  (grafik atlandı: {e})")

    print("\n" + "=" * 66)
    print("M4 ONLINE DÖNGÜ ✓ — ağ akışta yaşıyor: sürprizle büyüyor, sakinleşince duruyor")
    print("=" * 66)


if __name__ == "__main__":
    main()
