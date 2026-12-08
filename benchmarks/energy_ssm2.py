"""
C2/GÖREV5 — Enerji ölçüm modeli, spiking-SSM (ssm2) tabanı için.

Gerekçe (docs/history/YOL2_KALAN_PLAN.md GÖREV 5): energy.py e-prop (saf SNN) için SynOps×pJ ölçüyordu.
ssm2 taban öğrenici HİBRİT: spike çıktısı üretir AMA (a) blok-içi durum güncellemesi
diagonal LİNEER (kanal-başı MAC/adım) ve (b) bloklar-arası iletişim LayerNorm'dan geçtiği
için YOĞUN (spike seyrekliği kayboluyor → dense MAC). Bu modül o iki ek maliyeti GERÇEK
bir ileri-geçişte ÖLÇER ve yoğun-ANN + saf-SNN ile oranlar. İDDİA ETMEZ, ÖLÇER.

Operasyon modeli (örnek-başı, B=1; ds=4 DVS: n_in=2048, n=512, T=100, L=2):
  Blok 0 (LN yok, girdi = ham spike):
    * girdi projeksiyonu q0 = X @ W_in0  → OLAY-TETİKLİ: SynOps = (#girdi spike) × n × E_AC
    * durum h0 = a⊙h_{t-1} + (1-a)⊙q0    → DIAGONAL: 2 MAC/kanal/adım × E_MAC
  Blok i>0 (LN var, girdi = önceki blok spike'ı → LN YOĞUNLAŞTIRIR):
    * LayerNorm(s)                        → ~4 op/eleman × n × T × E_MAC
    * girdi projeksiyonu qi = u @ W_in    → YOĞUN (post-LN dense): m_eff × n × T × E_MAC
    * durum hi                            → 2 MAC/kanal/adım × E_MAC
  Head: logits = S @ Wo.T                 → n × n_out × E_MAC

Referanslar:
  * yoğun RNN (aynı boyut): [(n_in+n)·n + n·n_out]·T MAC × E_MAC  — yoğun üst-referans
  * saf-SNN (olay-tetikli, LN yok, state yok): girdi + bloklar-arası + head SynOps × E_AC
    — "LN yoğunlaşması + diagonal state OLMASAYDI" alt-referansı (klasik e-prop SNN eşdeğeri)

Kullanım:
    NOWA_GPU=0 python energy_ssm2.py          # ds=4 (n_in=2048), gerçek DVS spike yoğunluğu
    NOWA_GPU=0 python energy_ssm2.py 8         # ds=8 (n_in=512)
    NOWA_GPU=0 python energy_ssm2.py 8 synthetic
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_gpu import to_np
from spiking_ssm2 import SpikingSSM2

F = np.float32

# referans enerji sabitleri (45 nm CMOS, Horowitz 2014; pJ) — energy.py ile aynı
E_AC = 0.9    # pJ / accumulate  → SNN sinaptik işlem (olay-tetikli)
E_MAC = 4.6   # pJ / multiply-accumulate → yoğun işlem (state, dense proj, head)

SENSOR = 128
NB = 100
N_CLASSES = 11


def fmt(pj):
    if pj >= 1e6:
        return f"{pj/1e6:.2f} µJ"
    if pj >= 1e3:
        return f"{pj/1e3:.2f} nJ"
    return f"{pj:.1f} pJ"


def load(ds, synthetic, limit=200):
    from dvs_data import events_to_tensor, load_dvs, make_synthetic_dvs
    if synthetic:
        etr, ytr = make_synthetic_dvs(n_per_class=20, ds=ds, seed=0)
        Xtr = np.stack([events_to_tensor(e, NB, ds) for e in etr])
        return Xtr
    Xtr, ytr, Xte, yte = load_dvs(nb_steps=NB, ds=ds)
    return Xtr[:limit]


def measure(net, X, dm):
    """GERÇEK ileri-geçiş: her aşamanın spike/işlem sayısını örnek-başı ölç.

    Döndürür sözlük (örnek-başı ortalama):
      in_spk        — ham girdi spike (blok0 girdisi, olay-tetikli)
      block_spk[i]  — blok i'nin ürettiği spike (bloklar-arası; i<L-1 için sonraki bloğa girdi)
    """
    B = len(X)
    S, dm_, cache, s_last = net._forward(X, dm, want_cache=True)
    n = net.n
    in_spk = float(to_np(np.asarray(X)).sum()) / B
    block_spk = []
    for i, c in enumerate(cache):
        h = to_np(c["h"])                     # (T,B,n)
        s = (h > float(net.thr)).astype(np.float32)
        block_spk.append(float(s.sum()) / B)
    return {"in_spk": in_spk, "block_spk": block_spk, "n": n, "T": len(dm),
            "L": net.L, "n_in": net.n_in}


def energy_ssm2(m):
    """Ölçülen sayılardan ssm2 örnek-başı enerji dökümü (pJ)."""
    n, T, L, n_in = m["n"], m["T"], m["L"], m["n_in"]
    in_spk = m["in_spk"]
    # (1) blok0 girdi projeksiyonu — OLAY-TETİKLİ SynOps
    e_in0 = in_spk * n * E_AC
    # (2) blok i>0 girdi projeksiyonu — YOĞUN (post-LN), m_eff = n
    dense_proj_macs = (L - 1) * n * n * T
    e_dense = dense_proj_macs * E_MAC
    # (3) durum güncellemesi — diagonal, 2 MAC/kanal/adım (a⊙h + (1-a)⊙q), tüm bloklar
    state_macs = L * 2 * n * T
    e_state = state_macs * E_MAC
    # (4) LayerNorm — blok i>0, ~4 op/eleman
    ln_ops = (L - 1) * 4 * n * T
    e_ln = ln_ops * E_MAC
    # (5) head — S @ Wo
    head_macs = n * N_CLASSES
    e_head = head_macs * E_MAC
    total = e_in0 + e_dense + e_state + e_ln + e_head
    return {"in0": e_in0, "dense": e_dense, "state": e_state, "ln": e_ln,
            "head": e_head, "total": total,
            "state_macs": state_macs, "dense_macs": dense_proj_macs}


def energy_dense_rnn(n_in, n, T, n_out=N_CLASSES):
    per_step = (n_in + n) * n + n * n_out
    return per_step * T * E_MAC


def energy_pure_snn(m):
    """Alt-referans: LN yoğunlaşması + state MAC OLMASAYDI (klasik e-prop SNN eşdeğeri).
    Sadece olay-tetikli SynOps: girdi + bloklar-arası spike + head."""
    n = m["n"]
    in_spk = m["in_spk"]
    inter = sum(m["block_spk"][:-1])          # son blok head'e gider, bloklar-arası = ilk L-1
    last = m["block_spk"][-1]
    synops = in_spk * n + inter * n + last * N_CLASSES
    return synops * E_AC


def main():
    args = sys.argv[1:]
    syn = "synthetic" in args
    nums = [a for a in args if a.isdigit()]
    ds = int(nums[0]) if nums else 4
    W = SENSOR // ds
    n_in = W * W * 2
    t0 = time.time()
    print("=" * 70)
    print("ssm2 ENERJİ ÖLÇÜMÜ — spiking-SSM tabanı (SynOps×E_AC + dense/state MAC×E_MAC)")
    print(f"  45 nm; E_AC={E_AC} pJ, E_MAC={E_MAC} pJ | ds={ds} (n_in={n_in}), T={NB}")
    print("=" * 70)

    X = load(ds, syn)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    net = SpikingSSM2(n_in, N_CLASSES, capacity=512, n_blocks=2, seed=0,
                      w_in_gain=1.0, thr=1.0)
    net.grow(512)
    m = measure(net, X, dm)
    print(f"\nÖlçülen (örnek-başı, {len(X)} örnek, GROW-edilmiş net n={m['n']}, L={m['L']}):")
    print(f"  girdi spike = {m['in_spk']:.0f}  (olay-tetikli, blok0 girdisi)")
    for i, s in enumerate(m["block_spk"]):
        rate = s / (m["T"] * m["n"]) * 100
        print(f"  blok{i} spike = {s:.0f}  (oran ≈ {rate:.1f}%/adım)")
    print(f"  ({time.time()-t0:.0f}s)")
    print("  NOT: bloklar-arası spike oranı EĞİTİLMEMİŞ net'ten (yoğunluk temsili); "
          "yoğun/state MAC terimleri spike-oranından BAĞIMSIZ (kesin).")

    e = energy_ssm2(m)
    print("\n--- ssm2 çıkarım enerjisi dökümü (örnek-başı) ---")
    print(f"  {'blok0 girdi proj (SynOps, olay)':<38}{fmt(e['in0']):>12}")
    print(f"  {'blok>0 girdi proj (YOĞUN, post-LN)':<38}{fmt(e['dense']):>12}  "
          f"({e['dense_macs']:.0f} MAC)")
    print(f"  {'durum güncelleme (diagonal, 2/kanal)':<38}{fmt(e['state']):>12}  "
          f"({e['state_macs']:.0f} MAC)")
    print(f"  {'LayerNorm':<38}{fmt(e['ln']):>12}")
    print(f"  {'head':<38}{fmt(e['head']):>12}")
    print(f"  {'TOPLAM ssm2':<38}{fmt(e['total']):>12}")

    e_rnn = energy_dense_rnn(n_in, m["n"], m["T"])
    e_snn = energy_pure_snn(m)
    print("\n--- referanslar ve oranlar ---")
    print(f"  yoğun RNN (aynı boyut)          {fmt(e_rnn):>12}")
    print(f"  saf-SNN alt-ref (LN/state yok)  {fmt(e_snn):>12}")
    print(f"\n→ ssm2 / yoğun-RNN  = {e['total']/e_rnn:.3f}×  "
          f"(ssm2 yoğun-ANN'den {e_rnn/e['total']:.1f}× UCUZ)" if e['total'] < e_rnn
          else f"\n→ ssm2 yoğun-RNN'den PAHALI ({e['total']/e_rnn:.1f}×)")
    print(f"→ ssm2 / saf-SNN    = {e['total']/e_snn:.1f}×  "
          f"(LN-yoğunlaşması + diagonal-state ek maliyeti)")
    print(f"\nDÜRÜST: ssm2'nin ana ek yükü bloklar-arası YOĞUN projeksiyon "
          f"({e['dense']/e['total']*100:.0f}% toplam) — LayerNorm spike seyrekliğini "
          f"bozuyor. Yine de\nyoğun-RNN'den ucuz çünkü blok0 girdisi (en büyük fan-in) "
          f"olay-tetikli kalıyor. State MAC payı küçük ({e['state']/e['total']*100:.0f}%).")
    print(f"\nSüre: {time.time()-t0:.0f}s. Not: pJ 45nm referans; oran (ssm2/ANN) donanımdan bağımsız.")


if __name__ == "__main__":
    main()
