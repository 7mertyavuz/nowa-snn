"""
NOW-A — Apoptoz: yapısal yaşam döngüsünün TAM hali (büyü + buda).

Şimdiye kadar nörogenezi (büyüme) gösterdik; bu demo simetrik tarafı ekler:
aktiviteye-bağlı APOPTOZ. Biyolojideki gibi, işe yaramayan (bağlanamayan,
ateşlemeyen) nöronlar budanır ve slotları havuza iade edilir. core.py omurgası
üzerinde çalışır (düzeltilmiş fan-in temizliğiyle -> hayalet bağlantı yok).

Senaryo (Darwinci):
  - Periyodik nörogenez: yeni nöronlar eklenir; bazıları güçlü giriş alır (yaşar),
    bazıları zayıf/yetersiz bağlanır (ateşlemez).
  - Periyodik apoptoz: uzun süre sessiz kalan (r_avg ~ 0) nöronlar öldürülür.
  - Homeostaz ateşleme hızını sınırlı tutar.
Sonuç: nöron sayısı büyür AMA işe yaramazlar budanır -> "uygun" boyutta dengelenir.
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



def main():
    print("=" * 64)
    print("NOW-A — Apoptoz: yapısal yaşam döngüsü (büyü + buda)")
    print("=" * 64)
    net = Network(capacity=300, row_cap=40, leak=0.85, beta=0.25,
                  target_rate=0.1, scale_eta=0.12, scale_period=40,
                  p_inhibitory=0.2, seed=0, homeostasis=True)
    rng = np.random.default_rng(1)

    ids = [net.grow_neuron() for _ in range(30)]
    for s in ids:
        for d in rng.choice(ids, size=6, replace=False):
            if d != s:
                net.connect(s, d, 0.3)
    birth = {i: 0 for i in ids}

    STEPS = 700
    GROW_EVERY, GROW_K = 35, 6
    PRUNE_EVERY, GRACE, SILENT = 45, 60, 0.004
    grown_total = 30
    pruned_total = 0
    hist = []   # (t, n_active, rate)

    for t in range(STEPS):
        ext = np.zeros(net.pool.capacity, dtype=np.float32)
        k = max(2, int(0.2 * len(ids)))   # dürtü sadece çekirdek ağa (ilk 30)
        ext[rng.choice(ids, size=k, replace=False)] = 1.2
        fired = net.step(ext)
        rate = fired.size / max(net.pool.n_active, 1)
        hist.append((t, net.pool.n_active, rate))

        # NÖROGENEZ: yeni nöronlar — bir kısmı güçlü, bir kısmı zayıf bağlanır
        if t > 0 and t % GROW_EVERY == 0 and t < 450 and net.pool.n_active < 200:
            cur = net.pool.active_indices()
            for _ in range(GROW_K):
                nid = net.grow_neuron(); birth[nid] = t
                # ~yarısı güçlü giriş alır (ağa entegre -> yaşar); yarısı HİÇ giriş
                # almaz (entegre olamaz -> hiç ateşlemez -> apoptoz). Bio-gerçek:
                # fonksiyonel giriş bulamayan yeni nöron ölür.
                strong = rng.random() < 0.5
                if strong:
                    for src in rng.choice(cur, size=8, replace=False):
                        net.connect(int(src), nid, 0.4)
                for dst in rng.choice(cur, size=4, replace=False):
                    net.connect(nid, int(dst), 0.3)
            grown_total += GROW_K

        # APOPTOZ: grace süresini geçmiş ama hâlâ sessiz nöronları öldür
        if t > 80 and t % PRUNE_EVERY == 0:
            for idx in net.pool.active_indices():
                if (t - birth.get(idx, 0)) > GRACE and net.pool.r_avg[idx] < SILENT:
                    net.kill_neuron(int(idx)); pruned_total += 1

    H = np.array(hist)
    # hayalet-bağlantı teyidi: hiçbir sinaps ölü bir slotu hedeflemesin
    alive_mask = net.pool.alive
    targets = net.syn.col[net.syn.col >= 0]
    ghost = int((~alive_mask[targets]).sum())
    peak = int(H[:, 1].max()); final = int(H[-1, 1]); maxrate = H[:, 2].max()

    print(f"\nAkış: {STEPS} adım")
    print(f"  toplam büyüyen nöron: {grown_total} | toplam budanan (apoptoz): {pruned_total}")
    print(f"  nöron sayısı: zirve={peak} -> son={final} (işe yaramazlar budandı)")
    print(f"  maks ateşleme hızı: {maxrate:.2f}")
    print(f"  ölü slotu hedefleyen sinaps (hayalet): {ghost}")

    print("\nDoğrulama:")
    ok1 = grown_total > 30 and pruned_total > 0
    print(f"  [{'PASS' if ok1 else 'FAIL'}] Hem nörogenez HEM apoptoz gerçekleşti")
    ok2 = ghost == 0
    print(f"  [{'PASS' if ok2 else 'FAIL'}] Hayalet bağlantı yok (fan-in temizliği çalışıyor)")
    ok3 = maxrate < 0.6
    print(f"  [{'PASS' if ok3 else 'FAIL'}] Ateşleme hızı sınırlı (homeostaz, patlama yok)")
    ok4 = final > 0 and peak > final
    print(f"  [{'PASS' if ok4 else 'FAIL'}] Ağ canlı kaldı ve fazlalık budandı (zirve>son)")
    assert ok1 and ok2 and ok3 and ok4, "Apoptoz yaşam döngüsü kapısı geçilemedi"

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import ACCENT, MUTED, NOWA
        fig, ax = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
        ax[0].plot(H[:, 0], H[:, 1], color=NOWA)
        ax[0].set_ylabel("aktif nöron sayısı")
        ax[0].set_title("Apoptoz: büyü + işe yaramayanı buda (Darwinci yapısal plastisite)")
        ax[1].plot(H[:, 0], H[:, 2], color=ACCENT, alpha=0.8)
        ax[1].axhline(0.1, ls="--", color=MUTED, label="hedef hız (0.1)")
        ax[1].set_ylabel("ateşleme hızı"); ax[1].set_xlabel("zaman adımı"); ax[1].legend(fontsize=8)
        plt.tight_layout(); plt.savefig("apoptosis.png", dpi=110); print("\n  grafik: apoptosis.png")
    except Exception as e:
        print("  (grafik atlandı:", e, ")")

    print("\n" + "=" * 64)
    print("APOPTOZ ✓ — tam yapısal yaşam döngüsü: büyür, budar, dengede kalır")
    print("=" * 64)


if __name__ == "__main__":
    main()
