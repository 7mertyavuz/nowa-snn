r"""
run_selective_dt.py — Görev X: girdiye-bağımlı Δ (Mamba/S6 seçici-unutma) ablasyonu.

SpikingSSM2 şu ana dek LTI diagonal SSM idi: decay a = exp(-exp(ρ)) kanal-SABİT, girdiden
bağımsız. Mamba'nın (S6) tek yüksek-değerli fikri: A (=exp(ρ)) sabit kalır ama Δ (adım/kapı)
GİRDİYE-BAĞLI olur → a_t = exp(-exp(ρ)·Δ_t), Δ_t = softplus(u_t·W_dt + b_dt). Model içeriğe
göre neyi unutup neyi tutacağını SEÇER. ρ (A) hâlâ diagonal-sabit → nöromorfik donanım
eşlemesi ve enerji hikâyesi korunur; recurrence zaman-değişken ama HÂLÂ asosiyatif-tarama'lı
(Mamba selective-scan; ssm_core._scan_parallel_tv). BPTT'ye dönülmez.

İki soru:
  Deney A — DOĞRULUK: seçici-Δ, event/konuşma doğruluğunu (baz öğrenici) açıyor mu?
            + MALİYET: spike-rate/enerji, ek parametre, eğitim hızı (scan korunuyor mu).
  Deney B — NOVELTY (asıl hedef): seçici unutma, pc-router açık-küme ayırt ediciliğini
            (kendi-sınıf vs yabancı tahmin-hatası) sabit-Δ'ya göre artırıyor mu?
            (E2-SSM-c'de sabit-Δ pc ≈ şans idi; D1 kök-nedenine doğrudan saldırı.)

Kabul: doğrulukta seçici ≥ baseline; novelty'de pc-AUC ≥ 0.55. Altı → DÜRÜST NEGATİF.

Çalıştır (GPU):
  $env:DVS_DIR="C:\dvsdata"; $env:NOWA_GPU="1"; python run_selective_dt.py A dvs
  $env:NOWA_GPU="1"; python run_selective_dt.py A shd
  $env:DVS_DIR="C:\dvsdata"; $env:NOWA_GPU="1"; python run_selective_dt.py B dvs
  python run_selective_dt.py all           # A+B, dvs+shd (uzun)
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from spiking_ssm2 import SpikingSSM2
from ssm_core import onehot
from snn_gpu import _GPU
import run_pc_e2 as pce


# ----------------------------------------------------------------- Deney A
def _param_counts(net):
    """Aktif (grown) parametre sayısı: gizli SSM (baseline) + seçici-Δ ek yükü."""
    n = net.n
    base = 0; extra = 0
    for i, blk in enumerate(net.blocks):
        m = net.n_in if i == 0 else n
        base += m * n + n                      # W_in + rho
        if net.sel_dt:
            extra += m * n + n                 # W_dt + b_dt
    base += net.n_out * n                       # head
    return base, extra


def _decision_mask(T, frac=0.5):
    dm = np.zeros(T, np.float32); dm[int(T * frac):] = 1.0
    return dm


def experiment_A(name, Xtr, ytr, Xte, yte, cap, epochs, seed=0, lr=3e-3,
                 w_in_gain=1.0, batch=128, dm_frac=0.5):
    nin = Xtr.shape[2]; nc = int(max(ytr.max(), yte.max()) + 1); T = Xtr.shape[1]
    dm = _decision_mask(T, dm_frac)
    Ytr = onehot(ytr, nc); Yte = onehot(yte, nc)
    rows = []
    for tag, sel in [("sabit-Δ (baseline)", False), ("seçici-Δ (Mamba)", True)]:
        rng = np.random.default_rng(seed)
        net = SpikingSSM2(nin, nc, cap, n_blocks=2, seed=seed, w_in_gain=w_in_gain,
                          lr=lr, scan="parallel", sel_dt=sel)
        net.grow(cap)
        t0 = time.time()
        for ep in range(epochs):
            o = rng.permutation(len(Xtr))
            for i in range(0, len(o), batch):
                bb = o[i:i + batch]
                net.run(Xtr[bb], Ytr[bb], dm, learn=True, loss="ce")
        train_t = time.time() - t0
        acc = net.acc(Xte, Yte, dm)
        tr_acc = net.acc(Xtr[:1000], Ytr[:1000], dm)
        spike = net.spike_rate(Xte[:300], dm)
        base_p, extra_p = _param_counts(net)
        rows.append((tag, acc, tr_acc, spike, train_t, base_p, extra_p))
        print(f"  [{name}] {tag:20s} test={acc:.3f} train={tr_acc:.3f} "
              f"spike={spike:.3f} t={train_t:.0f}s "
              f"param={base_p+extra_p:,} (+{extra_p:,} seçici)", flush=True)
    return rows


def _print_A(name, rows):
    print(f"\n=== Deney A · {name} — doğruluk & maliyet ===")
    print(f"  {'config':22s}{'test':>7s}{'train':>7s}{'spike':>7s}{'süre(s)':>9s}"
          f"{'param':>12s}{'+Δ-yük':>10s}")
    for tag, acc, tr, sp, tt, bp, ep in rows:
        print(f"  {tag:22s}{acc:>7.3f}{tr:>7.3f}{sp:>7.3f}{tt:>9.0f}"
              f"{bp+ep:>12,}{ep:>10,}")
    b = rows[0]; s = rows[1]
    dacc = s[1] - b[1]
    ov = (s[6] / (b[5] + 1e-9)) * 100.0
    slow = (s[4] / (b[4] + 1e-9))
    verdict = "AÇIYOR" if dacc >= 0 else "AÇMIYOR (dürüst negatif)"
    print(f"  → Δacc(seçici-baseline)={dacc:+.3f} | param-yük=+{ov:.0f}% | "
          f"hız×{slow:.2f} | doğruluk: {verdict}")
    return dacc, ov, slow


# ----------------------------------------------------------------- Deney B
def experiment_B(arena, X, y, cls_per_task, cap_per_task, per_class, T, epochs, seeds):
    """pc-router açık-küme: sabit-Δ vs seçici-Δ yan yana (aynı protokol/seed/kapasite)."""
    out = {}
    for tag, sel in [("sabit-Δ", False), ("seçici-Δ", True)]:
        print(f"\n  --- Deney B · {arena} · {tag} ---", flush=True)
        res, diag, cert = pce._run_arena(arena, X, y, cls_per_task=cls_per_task,
                                         cap_per_task=cap_per_task, per_class=per_class,
                                         T=T, epochs=epochs, seeds=seeds, sel_dt=sel)
        out[tag] = (res, diag, cert)
    return out


def _print_B(name, out):
    print(f"\n=== Deney B · {name} — pc novelty (sabit-Δ vs seçici-Δ) ===")
    print(f"  {'router':12s}{'sabit-AUC':>11s}{'seçici-AUC':>12s}{'ΔAUC':>8s}"
          f"{'sabit-acc':>11s}{'seç-acc':>9s}")
    (rb, db, cb) = out["sabit-Δ"]; (rs, ds, cs) = out["seçici-Δ"]
    for rt in pce.ROUTERS:
        ab = rb[rt][1]; asf = rs[rt][1]
        acb = rb[rt][0]; acs = rs[rt][0]
        star = " *" if rt in pce.PC else ""
        print(f"  {rt:12s}{ab:>11.3f}{asf:>12.3f}{asf-ab:>+8.3f}"
              f"{acb:>11.3f}{acs:>9.3f}{star}")
    print(f"\n  TEŞHİS (ham pc tahmin-hatası oranı unknown/known; >1 = novelty ayrışıyor):")
    print(f"  {'varyant':12s}{'sabit u/k':>11s}{'seçici u/k':>12s}")
    for rt in pce.PC:
        kb, ub = db[rt]; ks, us = ds[rt]
        rb_ = ub / kb if kb > 1e-9 else float('nan')
        rs_ = us / ks if ks > 1e-9 else float('nan')
        print(f"  {rt:12s}{rb_:>11.3f}{rs_:>12.3f}")

    def _verdict(res, diag):
        best = max(pce.PC, key=lambda rt: res[rt][1]); auc = res[best][1]
        inc = res["input_ncm"][1]; hyb = res.get("hybrid", (0, 0, 0))[1]
        bk, bu = diag[best]; sep = bu / bk if bk > 1e-9 else 1.0
        # DÜRÜST karar (run_pc_e2 ile aynı): (a) eşiği geç, (b) en iyi open baseline'ı geç,
        # (c) mekanizma teşhisi anlamlı ayrışsın (u/k ≥ 1.10). Aksi = gürültü/dürüst-negatif.
        opens = auc >= pce.ACCEPT and auc > max(inc, hyb) and sep >= 1.10
        return best, auc, sep, ("AÇIYOR" if opens else "DÜRÜST-NEGATİF")
    bb, ab, sb, vb = _verdict(rb, db)
    bs, asf, ss, vs = _verdict(rs, ds)
    print(f"\n  en-iyi pc: sabit={bb}(AUC={ab:.3f},u/k={sb:.3f}→{vb}) → "
          f"seçici={bs}(AUC={asf:.3f},u/k={ss:.3f}→{vs}) | ΔAUC={asf-ab:+.3f}")
    print(f"  YERELLİK SERTİFİKASI: sabit={'✓' if cb else '✗'} "
          f"seçici={'✓' if cs else '✗'}")
    return (bb, ab, vb), (bs, asf, vs)


# ----------------------------------------------------------------- veri
def load_dvs_xy(nb_steps=60, ds=4):
    from dvs_data import load_dvs
    Xtr, ytr, Xte, yte = load_dvs(nb_steps=nb_steps, ds=ds, limit=None)
    return Xtr, ytr, Xte, yte


def load_shd_xy(nb_steps=100):
    from shd_data import load_shd
    Xtr, ytr, Xte, yte = load_shd(nb_steps=nb_steps)
    return Xtr, ytr, Xte, yte


def main():
    args = sys.argv[1:]
    do_A = "A" in args or "all" in args
    do_B = "B" in args or "all" in args
    if not (do_A or do_B):
        do_A = do_B = True
    arenas = [a for a in ("dvs", "shd") if a in args] or ["dvs", "shd"]
    print("=" * 78)
    print(f"GÖREV X · girdiye-bağımlı Δ (Mamba/S6 seçici-unutma) ablasyonu — "
          f"backend={'GPU' if _GPU else 'CPU'}")
    print("=" * 78)
    t0 = time.time()
    summary = []

    if "dvs" in arenas:
        print("\n[DVS128] yükleniyor (steps=60, ds=4)...", flush=True)
        Xtr, ytr, Xte, yte = load_dvs_xy()
        print(f"  GERÇEK DVS: {len(Xtr)}+{len(Xte)} örnek, T={Xtr.shape[1]}, "
              f"kanal={Xtr.shape[2]}", flush=True)
        if do_A:
            rows = experiment_A("DVS", Xtr, ytr, Xte, yte, cap=256, epochs=20,
                                seed=0, w_in_gain=1.0)
            summary.append(("A/DVS", _print_A("DVS128 (event)", rows)))
        if do_B:
            X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
            out = experiment_B("DVS", X, y, cls_per_task=2, cap_per_task=48,
                               per_class=None, T=X.shape[1], epochs=3, seeds=(0, 1, 2))
            summary.append(("B/DVS", _print_B("DVS128 (event)", out)))

    if "shd" in arenas:
        print("\n[SHD] yükleniyor (T=100, 700 kanal)...", flush=True)
        Xtr, ytr, Xte, yte = load_shd_xy()
        print(f"  GERÇEK SHD: {len(Xtr)}+{len(Xte)} örnek, T={Xtr.shape[1]}, "
              f"kanal={Xtr.shape[2]}", flush=True)
        if do_A:
            rows = experiment_A("SHD", Xtr, ytr, Xte, yte, cap=256, epochs=20,
                                seed=0, w_in_gain=1.0)
            summary.append(("A/SHD", _print_A("SHD (konuşma)", rows)))
        if do_B:
            X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
            out = experiment_B("SHD", X, y, cls_per_task=4, cap_per_task=48,
                               per_class=150, T=X.shape[1], epochs=3, seeds=(0, 1))
            summary.append(("B/SHD", _print_B("SHD (konuşma)", out)))

    print("\n" + "=" * 78)
    print(f"KARAR — girdiye-bağımlı Δ, (a) event doğruluğunu, (b) pc-novelty ayırt "
          f"ediciliğini açıyor mu (donanım/enerji moat'ini bozmadan)?")
    for tag, v in summary:
        print(f"  {tag}: {v}")
    print(f"  toplam süre: {time.time()-t0:.0f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
