"""
DİKEY 2 — Protez EMG A/B (4.4-2/3/4, Kapı A adayı 4.5).

Üç deney:
  (2) DRIFT protokolü (4.4-2): oturum-0'da eğit; sonraki (kaymış) oturumlarda sabit-model
      vs online-adaptasyon. "session-to-session holdout" — genelleme çöküşü erken test.
  (3) REFLEKS-TUTMA (4.4-3, bu dikeyin ASIL kanıtı): sürekli adaptasyon boyunca "grip"
      sınıfı doğruluğu KORUMALI-apoptoz vs SINIRSIZ-apoptoz. Kahve-dökülmesi senaryosunun
      sayısal karşılığı: sinirsiz apoptoz grip'i unutur, korumalı unutmaz.
  (4) TERS-SNN somatosensör (4.4-4): kuvvet-sensörü → uyarım deseni kod-çözücü (spiking
      reservoir + lineer readout), yeniden-inşa sadakati.

Apoptoz KORUMASI core'a DOKUNMADAN benchmark seviyesinde: net.prune(dead_idx) çağrısında
korumalı indeksler dead_idx'ten ÇIKARILIR. İki-katman güvenlik (4.3-2): hayati "grip"
devresi donuk/korumalı; adaptasyon yalnız korumasız nöronlarda.

DÜRÜST: sentetik EMG vekili (4.6). spiking_ssm2 drop-in KORUNUR.
Çalıştırma: python emg_moat.py [seed]
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from emg_data import make_emg_sessions, make_force_stim, GESTURES
from spiking_ssm2 import SpikingSSM2
from ssm_core import onehot
from snn_gpu import to_np

GRIP = 1  # "grip" sınıf indeksi (hayati kavrama)


def split(X, y, frac=0.5, seed=0):
    rng = np.random.default_rng(seed)
    o = rng.permutation(len(X)); k = int(len(X) * frac)
    return X[o[:k]], y[o[:k]], X[o[k:]], y[o[k:]]


def new_net(n_in, n_out, cap, seed, gain=3.0, lr=3e-3):
    net = SpikingSSM2(n_in=n_in, n_out=n_out, capacity=cap, n_blocks=2, thr=1.0,
                      lr=lr, seed=seed, w_in_gain=gain, scan="parallel")
    net.grow(cap)
    return net


def fit(net, X, y, n_out, dm, epochs, seed=0, bs=128):
    Y = onehot(y, n_out); rng = np.random.default_rng(seed)
    for ep in range(epochs):
        o = rng.permutation(len(X))
        for i in range(0, len(o), bs):
            b = o[i:i + bs]
            net.run(X[b], Y[b], dm, learn=True, loss="ce")


def class_acc(net, X, y, n_out, dm, cls):
    m = (y == cls)
    if m.sum() == 0:
        return float("nan")
    return net.acc(X[m], onehot(y[m], n_out), dm)


def neuron_activation(net, X, dm):
    """Per-nöron ortalama karar-penceresi aktivasyonu (features S)."""
    S = to_np(net.features(X, dm))
    return S.mean(0)                                    # (n,)


def consolidate(net, base, protect, vital_cls=GRIP):
    """4.3-1/2 · KORUMALI ÇEKİRDEK + iki-katman güvenlik: (a) korunan grip-kritik
    nöronların girdi-ağırlıkları/rho'su base'e geri-yazılır (frozen weights); (b) hayati
    sınıfın (grip) TÜM head-satırı donuk (deterministik güvenlik-okuması). Neden (b) şart:
    grip adaptasyonda YOK → CE onu her örnekte NEGATİF sınıf sayıp grip-logit'ini TÜM
    nöronlarda bastırır; yalnız korumasız-nöron muafiyeti bunu durduramaz, hayati okuma
    satırı komple donmalı. Adaptasyon DİĞER sınıfların okumasını + korumasız nöronları
    serbestçe günceller (4.3-2: güvenlik yasası yeniden yazılmaz, yalnız çevresi uyarlanır)."""
    p = np.asarray(protect, np.int64)
    for bi in range(len(net.blocks)):
        net.blocks[bi]["W_in"][:, p] = base.blocks[bi]["W_in"][:, p]
        net.blocks[bi]["rho"][p] = base.blocks[bi]["rho"][p]
    for h in range(len(net.heads)):
        net.heads[h][:, p] = base.heads[h][:, p]        # (a) korunan nöron okumaları
        net.heads[h][vital_cls, :] = base.heads[h][vital_cls, :]  # (b) hayati satır donuk
        net.b_out[h][vital_cls] = base.b_out[h][vital_cls]


def apoptosis(net, X, dm, frac, protected=None):
    """En düşük-aktiviteli frac nöronu buda; protected indeksleri ADAYlardan çıkar."""
    act = neuron_activation(net, X, dm)
    n = net.n
    cand = np.argsort(act)                              # düşük → yüksek aktivite
    if protected is not None:
        pset = set(int(i) for i in protected)
        cand = np.array([i for i in cand if int(i) not in pset], dtype=np.int64)
    k = int(n * frac)
    dead = cand[:k]
    net.prune(dead)
    return dead


def exp_drift(sessions, n_out, dm, cap, seed, epochs=10):
    """(2) Drift: oturum-0'da eğit; sabit-model vs oturum-başı adaptasyon."""
    X0tr, y0tr, _, _ = split(*sessions[0], seed=seed)
    fixed = new_net(sessions[0][0].shape[2], n_out, cap, seed)
    fit(fixed, X0tr, y0tr, n_out, dm, epochs, seed=seed)
    import copy
    adapt = copy.deepcopy(fixed)
    rows = []
    for s in range(len(sessions)):
        Xtr, ytr, Xte, yte = split(*sessions[s], seed=seed + s)
        af = fixed.acc(Xte, onehot(yte, n_out), dm)
        if s > 0:                                       # online kalibrasyon (az epoch)
            fit(adapt, Xtr, ytr, n_out, dm, max(2, epochs // 3), seed=seed + s)
        aa = adapt.acc(Xte, onehot(yte, n_out), dm)
        rows.append((s, af, aa))
    return rows


def exp_reflex(sessions, n_out, dm, cap, seed, epochs=10, grip_rare=0.0, prune_frac=0.35):
    """(3) Refleks-tutma: oturum-0'da tüm jestleri öğren (grip dahil), grip-kritik
    nöronları KORU. Sonraki oturumlarda grip NADİR (grip_rare) → grip nöronları düşük-
    aktivite → SINIRSIZ apoptoz onları buder (grip unutulur); KORUMALI apoptoz korur."""
    n_in = sessions[0][0].shape[2]
    X0tr, y0tr, _, _ = split(*sessions[0], seed=seed)
    base = new_net(n_in, n_out, cap, seed)
    fit(base, X0tr, y0tr, n_out, dm, epochs, seed=seed)
    # grip-kritik nöronlar = grip örneklerinde en yüksek aktivite (top %25)
    gmask = (y0tr == GRIP)
    gact = neuron_activation(base, X0tr[gmask], dm)
    protect = np.argsort(-gact)[:max(1, base.n // 4)]

    import copy
    variants = {"sınırsız": (copy.deepcopy(base), None),
                "korumalı": (copy.deepcopy(base), protect)}
    # değerlendirme: DÜŞÜK-drift grip testi (oturum 0-1) — böylece değişken YALNIZ
    # apoptozun grip devresini SİLİP silmediği; ağır-drift tanınabilirlik karışması
    # (ayrı bir sorun, 4.6) reflex-tutma kanıtından İZOLE edilir.
    Xge = np.concatenate([split(*sessions[s], seed=seed + s)[2][
        split(*sessions[s], seed=seed + s)[3] == GRIP] for s in (0, 1)])
    yge = np.full(len(Xge), GRIP, np.int64)
    rows = {"sınırsız": [], "korumalı": []}
    for name, (net, prot) in variants.items():
        rows[name].append((0, class_acc(net, Xge, yge, n_out, dm, GRIP)))
        for s in range(1, len(sessions)):
            # adaptasyon verisi: grip NADİR (hasta bir süre grip yapmıyor)
            Xtr, ytr, _, _ = split(*sessions[s], seed=seed + s)
            keep = ytr != GRIP
            gi = np.where(ytr == GRIP)[0]
            ng = int(len(gi) * grip_rare)
            gkeep = gi[:ng] if ng > 0 else np.array([], np.int64)
            sel = np.concatenate([np.where(keep)[0], gkeep]).astype(np.int64)
            fit(net, Xtr[sel], ytr[sel], n_out, dm, max(3, epochs // 2), seed=seed + s)
            apoptosis(net, Xtr[sel], dm, prune_frac, protected=prot)
            if prot is not None:                       # korumalı: grip devresini konsolide et
                consolidate(net, base, prot)
            rows[name].append((s, class_acc(net, Xge, yge, n_out, dm, GRIP)))
    return rows, len(protect)


def exp_inverse(seed, T=20):
    """(4) Ters-SNN: kuvvet → uyarım deseni (spiking reservoir + lineer readout).
    Sadakat = NRMSE + R² (test), önemsiz 'ortalama-tahmin' baseline'ına karşı."""
    Xf, rate, _ = make_force_stim(n_samples=1500, T=T, seed=seed)
    n_force = Xf.shape[2]; n_stim = rate.shape[2]
    rng = np.random.default_rng(seed + 7)
    H = 96
    Win = rng.normal(0, 1.0 / np.sqrt(n_force), (n_force, H)).astype(np.float32)
    a = np.exp(-np.exp(np.linspace(np.log(-np.log(0.5)),
                                   np.log(-np.log(0.98)), H))).astype(np.float32)
    thr = 0.5

    def feats(Xin):                                     # spiking reservoir → (N,T,H)
        N = len(Xin); h = np.zeros((N, H), np.float32); out = np.zeros((N, T, H), np.float32)
        for t in range(T):
            h = a * h + Xin[:, t, :] @ Win
            s = (h > thr).astype(np.float32)
            out[:, t, :] = s
            h = h - s * thr                              # reset
        return out

    Ntr = 1000
    Ftr = feats(Xf[:Ntr]).reshape(-1, H); Rtr = rate[:Ntr].reshape(-1, n_stim)
    Fte = feats(Xf[Ntr:]).reshape(-1, H); Rte = rate[Ntr:].reshape(-1, n_stim)
    # ridge readout (spike→stim): W = (FᵀF+λI)⁻¹ FᵀR
    lam = 1.0
    A = Ftr.T @ Ftr + lam * np.eye(H, dtype=np.float32)
    W = np.linalg.solve(A, Ftr.T @ Rtr)
    pred = np.maximum(Fte @ W, 0.0)
    err = pred - Rte
    nrmse = float(np.sqrt((err ** 2).mean()) / (Rte.std() + 1e-9))
    ss_res = float((err ** 2).sum()); ss_tot = float(((Rte - Rte.mean(0)) ** 2).sum())
    r2 = 1 - ss_res / (ss_tot + 1e-9)
    return nrmse, r2, n_force, n_stim


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap = int(os.environ.get("NOWA_CAP", "64"))
    ep = int(os.environ.get("NOWA_EPOCHS", "10"))
    t0 = time.time()
    print("=" * 72)
    print(f"DİKEY 2 · PROTEZ EMG — sentetik vekil (8 elektrot, 6 jest, seed={seed})")
    print("=" * 72)
    sessions, _ = make_emg_sessions(n_sessions=5, per_class=120, drift=1.3,
                                    noise=0.13, seed=seed)
    n_out = len(GESTURES); T = sessions[0][0].shape[1]
    dm = np.ones(T, np.float32)

    print("\n--- (2) Drift protokolü: sabit-model vs online-adaptasyon ---")
    print(f"{'oturum':>7}{'drift→':>8}{'sabit ACC':>12}{'adapt ACC':>12}")
    for s, af, aa in exp_drift(sessions, n_out, dm, cap, seed, epochs=ep):
        print(f"{s:>7}{'':>8}{af:>12.3f}{aa:>12.3f}")

    print("\n--- (3) REFLEKS-TUTMA: grip doğruluğu, sürekli adaptasyon boyunca ---")
    rows, nprot = exp_reflex(sessions, n_out, dm, cap, seed, epochs=ep)
    print(f"(korunan grip-kritik nöron: {nprot}/{cap}; adaptasyonda grip NADİR)")
    print(f"{'oturum':>7}{'sınırsız-apoptoz grip':>24}{'korumalı-apoptoz grip':>24}")
    for i in range(len(rows["sınırsız"])):
        s, au = rows["sınırsız"][i]; _, ap = rows["korumalı"][i]
        print(f"{s:>7}{au:>24.3f}{ap:>24.3f}")
    u_fin = rows["sınırsız"][-1][1]; p_fin = rows["korumalı"][-1][1]
    u_min = min(v for _, v in rows["sınırsız"]); p_min = min(v for _, v in rows["korumalı"])

    print("\n--- (4) TERS-SNN somatosensör: kuvvet → uyarım deseni ---")
    nrmse, r2, nf, ns = exp_inverse(seed)
    print(f"force({nf})→stim({ns}) kod-çözme: NRMSE={nrmse:.3f}  R²={r2:.3f} "
          f"(R²>0 → ortalama-tahminden iyi)")

    print("\n" + "-" * 72)
    print(f"REFLEKS-TUTMA (4.5c): grip EN KÖTÜ (kahve-dökülme anı) — sınırsız {u_min:.3f} "
          f"vs korumalı {p_min:.3f} (Δ={p_min-u_min:+.3f}); son — {u_fin:.3f} vs {p_fin:.3f}")
    verdict = "KORUMA çalışıyor (kahve-dökülmesi önlendi)" if p_min > u_min + 0.05 \
        else "koruma farkı zayıf — kök-neden yaz"
    print(f"KAPI A adayı (4.5): {verdict}  |  ters-SNN R²={r2:.2f}")
    print(f"\nToplam süre: {time.time()-t0:.0f}s  |  DÜRÜST: sentetik EMG vekili (4.6)")


if __name__ == "__main__":
    main()
