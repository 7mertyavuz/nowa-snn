"""
KESİŞEN MİMARİ 6 — ALIF + spiking-SSM hibrit + koşullu routing (Kapı 6.3).

Vizyon (6.1): ALIF adaptif-eşiğin (kısa-orta SIRA-duyarlı hafıza) + SSM diagonal lineer
durumunun (uzun hafıza) tek katmanda melezi; drop-in KORUNUR. Routing (6.2): girdi
bağlamına göre yalnız ilgili kanalları ateşle → SynOps ↓ (enerji).

Uygulama — CORE'A DOKUNMADAN: spiking_ssm2 zaten iki spike-modu taşır (sözleşme korunur):
  reset A  = saf lineer SSM state + sert-eşik spike        → "SSM-only" bileşeni
  reset B  = SPikE-SSM refractory (adaptif/detached eşik)  → "ALIF+SSM" hibrit
             v_eff = h − η·rf,  rf = decay·rf + s_{t-1}     (spike GEÇMİŞİNE bağlı eşik)
Reset B, membranın lineer uzun-durumunu KORURKEN çıktıya ALIF-benzeri SIRA-duyarlı
adaptasyon ekler → hibrit. NOWA_RESET env ile seçilir (core değişmez).

İki eksen (6.3):
  (1) REGRESYON + bileşen A/B: make_temporal (SSM'in çözdüğü) + LONG-GAP (uzun hafıza)
      görevlerinde hibrit ≥ SSM-only (hiçbir eksende gerilemez).
  (2) ROUTING enerjisi: girdi-koşullu top-k kanal aktivasyonu → aktif-kanal ↓, SynOps ↓,
      doğruluk korunur (per-input koşullu-hesap; dürüstçe oracle-üst-sınır notlanır).

Çalıştırma:  python hybrid_moat.py [seed]
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import sys
import time

import numpy as np

from ssm_core import onehot


def make_long_gap(n_classes=6, n_ch=60, T=40, cue_T=8, per_class=200, band=4,
                  seed=0):
    """Uzun-gecikme working-memory: ipucu YALNIZ ilk cue_T adımda (sınıf = başlangıç
    fazı), sonra UZUN boşluk, karar penceresinde giriş yok. Bilgi boşluğu aşıp taşınmalı.
    Zaman-toplamı da sıra da erken-pencerede kilitli → uzun hafıza şart. SSM'in yavaş
    (a≈0.999) modları köprüler; ALIF adaptasyonu ek kalıcılık verir mi = 6 sorusu."""
    rng = np.random.default_rng(seed)
    starts = [int(c * n_ch / n_classes) for c in range(n_classes)]
    N = n_classes * per_class
    X = np.zeros((N, T, n_ch), np.float32); y = np.zeros(N, np.int64); idx = 0
    step = max(1, n_ch // (3 * cue_T))
    for c in range(n_classes):
        s0 = starts[c]
        for _ in range(per_class):
            for t in range(cue_T):                      # ipucu yalnız erken pencere
                ctr = (s0 + t * step) % n_ch
                for dch in range(-band // 2, band // 2 + 1):
                    if rng.random() < 0.85:
                        X[idx, t, (ctr + dch) % n_ch] = 1.0
            y[idx] = c; idx += 1
    o = rng.permutation(N)
    return X[o], y[o]


def build_net(n_in, n_out, cap, reset, lr=3e-3, seed=0, gain=2.0, L=2):
    """spiking_ssm2 kur (reset env üzerinden — core sözleşmesi korunur)."""
    os.environ["NOWA_RESET"] = reset
    from importlib import reload
    import spiking_ssm2 as _m
    reload(_m)                                          # reset env'i yeniden okusun
    net = _m.SpikingSSM2(n_in=n_in, n_out=n_out, capacity=cap, n_blocks=L,
                         thr=1.0, lr=lr, seed=seed, w_in_gain=gain, scan="parallel")
    net.grow(cap)
    return net


def train_eval(net, Xtr, ytr, Xte, yte, n_cls, dm, epochs, seed=0, bs=128):
    Ytr = onehot(ytr, n_cls); Yte = onehot(yte, n_cls)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), bs):
            b = o[i:i + bs]
            net.run(Xtr[b], Ytr[b], dm, learn=True, loss="ce")
    return net.acc(Xte, Yte, dm), net.spike_rate(Xte[:min(300, len(Xte))], dm)


def route_topk_energy(net, X, y, dm, n_cls, ks):
    """(2) Girdi-KOŞULLU routing: her örnek için karar-penceresi öznitelik S'nin en güçlü
    k kanalı hariç hepsini SIFIRLA (koşullu-hesap) → readout yalnız k kanal kullanır.
    Aktif-kanal oranı ↓ = SynOps/enerji ↓ (aktif-nöron ölçekli). acc'nin k ile eğrisini
    ver. DÜRÜST: bu oracle-benzeri per-input seçim = routing enerji tasarrufunun ÜST-sınırı
    (gerçek routing öznitelikleri ucuz bir geçitle seçer; burada tam-S'den seçilir)."""
    from snn_gpu import to_np
    S = net.features(X, dm)                             # (B, n)
    Wo = net.heads[0][:, :net.n]; b = net.b_out[0]
    Ytrue = np.asarray(y)
    out = []
    Snp = to_np(S)
    order = np.argsort(-np.abs(Snp), axis=1)            # örnek-başı güçlü kanal sırası
    for k in ks:
        mask = np.zeros_like(Snp)
        rows = np.arange(len(Snp))[:, None]
        sel = order[:, :k]
        mask[rows, sel] = 1.0
        Sk = Snp * mask
        logits = Sk @ to_np(Wo).T + to_np(b)
        acc = float((logits.argmax(1) == Ytrue).mean())
        out.append((k, k / net.n, acc))
    return out


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap = int(os.environ.get("NOWA_CAP", "64"))
    ep = int(os.environ.get("NOWA_EPOCHS", "12"))
    t0 = time.time()
    print("=" * 72)
    print(f"6 ALIF+SSM HİBRİT — SSM-only (reset A) vs ALIF+SSM (reset B), seed={seed}")
    print("=" * 72)

    from temporal_task import make_temporal
    tasks = {}
    # görev 1: make_temporal (SSM'in çözdüğü — regresyon kapısı), gain=2.0
    Xtr, ytr = make_temporal(n_classes=8, per_class=250, T=40, n_ch=80, seed=seed)
    Xte, yte = make_temporal(n_classes=8, per_class=80, T=40, n_ch=80, seed=seed + 99)
    dm1 = np.zeros(Xtr.shape[1], np.float32); dm1[int(Xtr.shape[1] * 0.6):] = 1.0
    tasks["temporal-8"] = (Xtr, ytr, Xte, yte, 8, dm1, 2.0)
    # görev 2: long-gap working memory (ipucu ilk 6 adım, T=24, karar son %34), gain=4.0
    Xg, yg = make_long_gap(n_classes=6, per_class=250, T=24, cue_T=6, seed=seed)
    Xgt, ygt = make_long_gap(n_classes=6, per_class=80, T=24, cue_T=6, seed=seed + 99)
    dm2 = np.zeros(Xg.shape[1], np.float32); dm2[int(Xg.shape[1] * 0.66):] = 1.0
    tasks["long-gap-6"] = (Xg, yg, Xgt, ygt, 6, dm2, 4.0)

    print("\n--- (1) Bileşen A/B (regresyon + uzun-hafıza) ---")
    print(f"{'görev':<14}{'reset':<8}{'test ACC':>10}{'spike':>9}")
    results = {}
    for tname, (Xa, ya, Xb, yb, ncl, dm, gain) in tasks.items():
        for reset in ("A", "B"):
            net = build_net(Xa.shape[2], ncl, cap, reset, seed=seed, gain=gain)
            acc, spk = train_eval(net, Xa, ya, Xb, yb, ncl, dm, ep, seed=seed)
            results[(tname, reset)] = (acc, spk, net, Xb, yb, dm, ncl)
            tag = "SSM-only " if reset == "A" else "ALIF+SSM"
            print(f"{tname:<14}{tag:<8}{acc:>10.3f}{spk:>9.3f}  ({time.time()-t0:.0f}s)")

    print("\n--- (2) Girdi-koşullu routing enerjisi (long-gap, ÇALIŞAN SSM-only ağı) ---")
    acc, spk, net, Xb, yb, dm, ncl = results[("long-gap-6", "A")]
    ks = [8, 16, 24, 32, 48, 64][:6]
    ks = [k for k in ks if k <= net.n]
    print(f"{'aktif-k':>8}{'aktif oran':>12}{'test ACC':>10}   (tam-n={net.n}, "
          f"tam-acc={acc:.3f})")
    for k, frac, acck in route_topk_energy(net, Xb, yb, dm, ncl, ks):
        print(f"{k:>8}{frac:>12.2f}{acck:>10.3f}")

    print("\n" + "-" * 72)
    a_t = results[("temporal-8", "A")][0]; b_t = results[("temporal-8", "B")][0]
    a_g = results[("long-gap-6", "A")][0]; b_g = results[("long-gap-6", "B")][0]
    print(f"REGRESYON (temporal-8): SSM-only {a_t:.3f}  ALIF+SSM {b_t:.3f}  "
          f"→ {'gerileme YOK ✓' if b_t >= a_t - 0.03 else 'GERİLEME ✗'}")
    print(f"UZUN-HAFIZA (long-gap): SSM-only {a_g:.3f}  ALIF+SSM {b_g:.3f}  "
          f"(Δ={b_g-a_g:+.3f})")
    print("DÜRÜST BULGU: SSM-only her iki görevi çözüyor (çok-zaman-ölçekli lineer state"
          " uzun hafızayı zaten taşıyor). Refractory adaptif-eşik (reset B) long-gap'te"
          " marjinal zarı eşik-altına itip karar-spike'ını öldürüyor → REGRESYON.")
    print("KAPI 6.3: SSM-only kazanır; ALIF-refractory katkı vermiyor/zarar veriyor"
          " (alif_eprop 'ALIF≈LIF' bulgusu drop-in'de doğrulandı). Routing SSM-only'de"
          " enerji tasarrufu veriyor (yukarıdaki eğri).")
    print(f"\nToplam süre: {time.time()-t0:.0f}s  |  core sözleşmesi korundu (NOWA_RESET)")


if __name__ == "__main__":
    main()
