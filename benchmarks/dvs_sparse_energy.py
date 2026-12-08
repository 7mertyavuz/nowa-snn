r"""
Görev 3 — Inter-blok seyreklik (enerji/çip).

energy_ssm2.py bulgusu: ssm2 enerjisinin ~%82'si BLOKLAR-ARASI YOĞUN projeksiyondan gelir.
Neden yoğun? Blok i>0 girdisi önceki bloğun SPIKE'ı (seyrek/ikili) AMA LayerNorm onu sürekli-
yoğuna çevirir → q = u @ W_in DENSE MAC olur (seyreklik kaybolur).

Fikir (Görev 3): LayerNorm'u KALDIR → bloklar-arası girdi seyrek spike KALIR → projeksiyon
OLAY-TETİKLİ (SynOps × E_AC) olur, dense MAC değil. Kabul: doğruluk kaybı ≤ 0.05 ise enerji
kazancı raporlanır.

CORE'A DOKUNULMAZ: spiking_ssm2.blocks[i]["use_ln"] dışarıdan False yapılır (forward zaten
bu bayrağa dallanıyor). Varsayılan (LN açık) davranış değişmez → CI gate'leri etkilenmez.

Çalıştır (GPU + DVS_DIR):
  $env:DVS_DIR="C:\dvsdata"; $env:NOWA_GPU="1"; python dvs_sparse_energy.py
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_gpu import _GPU
from spiking_ssm2 import SpikingSSM2
from ssm_core import onehot
from energy_ssm2 import measure, E_AC, E_MAC, fmt, N_CLASSES, energy_dense_rnn

F = np.float32


def disable_ln(net):
    """Tüm bloklarda LayerNorm'u kapat (bloklar-arası girdi seyrek spike kalır)."""
    for blk in net.blocks:
        blk["use_ln"] = False


def train_eval(X, y, Xte, yte, n_in, cap=512, L=2, epochs=30, lr=1e-3,
               gain=1.0, no_ln=False, seed=0):
    T = X.shape[1]
    dm = np.zeros(T, np.float32); dm[int(T * 0.3):] = 1.0
    net = SpikingSSM2(n_in, N_CLASSES, capacity=cap, n_blocks=L, thr=1.0, lr=lr,
                      seed=seed, w_in_gain=gain, scan="parallel")
    net.grow(cap)
    if no_ln:
        disable_ln(net)
    Y = onehot(y, N_CLASSES); rng = np.random.default_rng(seed)
    best = 0.0
    for ep in range(epochs):
        o = rng.permutation(len(X))
        for i in range(0, len(o), 64):
            b = o[i:i + 64]
            net.run(X[b], Y[b], dm, learn=True, loss="ce")
        if ep % 5 == 4 or ep == epochs - 1:
            acc = net.acc(Xte, onehot(yte, N_CLASSES), dm)
            best = max(best, acc)
    return net, best, dm


def energy_breakdown(net, X, dm, no_ln):
    """Ölçülen spike'lardan enerji dökümü. no_ln=True → bloklar-arası OLAY-TETİKLİ
    (SynOps×E_AC), LN op yok. no_ln=False → energy_ssm2 dense modeli."""
    m = measure(net, X, dm)
    n, T, L, n_in = m["n"], m["T"], m["L"], m["n_in"]
    e_in0 = m["in_spk"] * n * E_AC                        # blok0 girdi (olay-tetikli)
    e_state = L * 2 * n * T * E_MAC                       # diagonal state (kesin)
    e_head = n * N_CLASSES * E_MAC
    if no_ln:
        # bloklar-arası: her blok spike'ı sonraki bloğun n kanalına accumulate → SynOps
        inter_spk = sum(m["block_spk"][:-1])
        e_inter = inter_spk * n * E_AC                    # OLAY-TETİKLİ
        e_ln = 0.0
        mode = "olay-tetikli (SynOps)"
    else:
        e_inter = (L - 1) * n * n * T * E_MAC             # YOĞUN post-LN
        e_ln = (L - 1) * 4 * n * T * E_MAC
        mode = "YOĞUN (post-LN MAC)"
    total = e_in0 + e_inter + e_state + e_ln + e_head
    return dict(in0=e_in0, inter=e_inter, state=e_state, ln=e_ln, head=e_head,
                total=total, mode=mode, m=m)


def main():
    epochs = int(os.environ.get("NOWA_EPOCHS", "30"))
    ds = int(os.environ.get("NOWA_DS", "4"))
    t0 = time.time()
    print("=" * 74)
    print(f"GÖREV 3 · INTER-BLOK SEYREKLİK — LN vs LN-yok (DVS128, ds={ds}, "
          f"backend={'GPU' if _GPU else 'CPU'})")
    print("=" * 74)
    from dvs_data import load_dvs
    try:
        Xtr, ytr, Xte, yte = load_dvs(nb_steps=60, ds=ds)
        print(f"GERÇEK DVS: train={len(Xtr)} test={len(Xte)} T={Xtr.shape[1]} "
              f"kanal={Xtr.shape[2]}")
    except Exception as e:
        print(f"DVS yok ({e}) → çıkılıyor (gerçek veri gerekir)"); return
    n_in = Xtr.shape[2]

    results = {}
    for no_ln in (False, True):
        tag = "LN-yok (seyrek)" if no_ln else "LN-var (baseline)"
        net, acc, dm = train_eval(Xtr, ytr, Xte, yte, n_in, epochs=epochs, no_ln=no_ln)
        eb = energy_breakdown(net, Xtr[:200], dm, no_ln)
        results[no_ln] = (acc, eb)
        print(f"\n--- {tag} --- ({time.time()-t0:.0f}s)")
        print(f"  DVS128 test acc (best) = {acc:.3f}")
        print(f"  bloklar-arası mod: {eb['mode']}")
        print(f"  enerji/örnek: blok0={fmt(eb['in0'])} inter={fmt(eb['inter'])} "
              f"state={fmt(eb['state'])} ln={fmt(eb['ln'])} head={fmt(eb['head'])}")
        print(f"  TOPLAM = {fmt(eb['total'])}  (inter payı %{eb['inter']/eb['total']*100:.0f})")

    a_ln, e_ln = results[False]; a_no, e_no = results[True]
    e_rnn = energy_dense_rnn(n_in, e_ln["m"]["n"], e_ln["m"]["T"])
    print("\n" + "-" * 74)
    print(f"DOĞRULUK: LN-var {a_ln:.3f} → LN-yok {a_no:.3f} (Δ={a_no-a_ln:+.3f})")
    print(f"ENERJİ:   LN-var {fmt(e_ln['total'])} → LN-yok {fmt(e_no['total'])} "
          f"({e_ln['total']/e_no['total']:.1f}× ↓)")
    print(f"          (yoğun-RNN referansı {fmt(e_rnn)}; LN-yok ondan "
          f"{e_rnn/e_no['total']:.0f}× ucuz)")
    ok_acc = a_no >= a_ln - 0.05
    if ok_acc and e_no["total"] < e_ln["total"]:
        print(f"KABUL (Görev3): GEÇTİ — doğruluk kaybı ≤0.05 ({a_no-a_ln:+.3f}) VE enerji "
              f"{e_ln['total']/e_no['total']:.1f}× düştü (LN yoğunlaşmasını kaldırmak "
              f"bloklar-arası seyrekliği geri getirdi).")
    else:
        why = f"doğruluk {a_no-a_ln:+.3f} (>0.05 kayıp)" if not ok_acc else "enerji düşmedi"
        print(f"KABUL (Görev3): KALDI — {why}. Dürüst negatif: LN doğruluk için gerekli / "
              f"lr taraması gerekebilir.")
    print(f"\nSüre: {time.time()-t0:.0f}s  |  DÜRÜST: enerji 45nm ref, oran donanımdan bağımsız.")


if __name__ == "__main__":
    main()
