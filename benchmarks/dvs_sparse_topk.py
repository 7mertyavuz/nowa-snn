r"""
dvs_sparse_topk — iç plan G2: enerji-seyrekleştirme, ÇIKARIM-ZAMANI top-k.
(Not: ssm2.py şu an aktif geliştiriliyor — selektif-Δ ekleniyor. Eğitim-içi top-k gate'i
o backward'a cerrahi girmek çakışma riski taşır; bu yüzden G2 burada NON-İNVAZİF ölçülür:
eğitim orijinal ssm2 ile, seyreklik çıkarımda uygulanır. Eğitim-uyumlu gate = gelecek iş,
ssm2 kararlılaşınca.)

Sorun (energy_ssm2 / dvs_sparse_energy): ssm2 enerjisinin ~%82'si BLOKLAR-ARASI YOĞUN
projeksiyondan. LayerNorm seyrek spike'ı sürekli-yoğuna çeviriyor → q=u@W_in dense MAC.
Naif LN-kaldırma doğruluğu ŞANSA çökertiyordu. Bu çalışma: LN'i KORU ama post-LN aktivasyonu
top-k ile seyreklet → bloklar-arası matmul olay-tetikli (k·n MAC, m·n değil). Kaç seyreklik
doğruluğu kaç düşürüyor → Pareto + enerji.

Çalıştır (GPU + DVS_DIR):
    DVS_DIR=C:\dvsdata NOWA_GPU=1 python dvs_sparse_topk.py
"""
import os
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_gpu import xp, F, backend_name
from spiking_ssm2 import SpikingSSM2, layernorm_fwd
from ssm_core import _scan_parallel

N_CLASSES = 11
NB = 100
E_AC, E_MAC = 0.9, 4.6      # pJ, 45nm (energy_ssm2 ile aynı)


class SpikingSSM2TopK(SpikingSSM2):
    """Eğitim: orijinal ssm2 (super). Çıkarım: post-LN top-k seyrekleştirme (i>0)."""
    topk = 0                                     # 0 = kapalı (orijinal davranış)

    def _forward(self, X, dec_mask, want_cache=False):
        if want_cache or not self.topk or getattr(self, "sel_dt", False):
            return super()._forward(X, dec_mask, want_cache)   # eğitim / sel_dt / kapalı
        # çıkarım + top-k: default (sabit-Δ) path mirror'ı, post-LN u seyrekleştirilir
        X = xp.asarray(X, dtype=F)
        n = self.n
        cur = xp.transpose(X, (1, 0, 2))
        kept_frac = []
        for i, blk in enumerate(self.blocks):
            m_eff = self.n_in if i == 0 else n
            Win = blk["W_in"][:m_eff, :n]
            if blk["use_ln"]:
                u, _ = layernorm_fwd(cur, blk["ln_g"][:m_eff], blk["ln_b"][:m_eff])
            else:
                u = cur
            if self.topk and i > 0 and self.topk < m_eff:      # post-LN top-k
                thr_k = xp.sort(xp.abs(u), axis=-1)[..., -self.topk][..., None]
                u = u * (xp.abs(u) >= thr_k).astype(F)
                kept_frac.append(self.topk / m_eff)
            a = self._a(blk)
            p = (1.0 - a) * xp.einsum("tbm,mn->tbn", u, Win)
            h = _scan_parallel(a, p)
            s, psi = self._spike_refractory(h) if self.reset == "B" else self._spike(h)
            cur = s
        dm = xp.asarray(np.asarray(dec_mask, np.float32))
        S = xp.einsum("tbn,t->bn", cur, dm)
        self._last_kept = float(np.mean(kept_frac)) if kept_frac else 1.0
        return S, dm, [], cur


def onehot(y, C):
    t = np.zeros((len(y), C), np.float32); t[np.arange(len(y)), y] = 1.0
    return t


def _inter_energy(n, T, L, kept_frac):
    """Bloklar-arası enerji: yoğun (kept=1) → n·n·T·E_MAC; top-k → kept·n·n·T·E_AC (olay-tetikli)."""
    if kept_frac >= 1.0:
        return (L - 1) * n * n * T * E_MAC          # yoğun MAC
    return (L - 1) * kept_frac * n * n * T * E_AC    # seyrek, olay-tetikli


def main():
    ds = 4; W = 128 // ds; n_in = W * W * 2
    ep = int(os.environ.get("G2_EP", "40"))
    cap = 512; lr = 1e-3
    print(f"dvs_sparse_topk G2 | backend={backend_name()} | ep={ep} cap={cap}", flush=True)
    cache = os.path.join(os.environ.get("TMP", "."), "_dvscache_ds4.npz")
    if os.path.exists(cache):
        d = np.load(cache); Xtr, ytr, Xte, yte = d["Xtr"], d["ytr"], d["Xte"], d["yte"]
        print(f"[cache] {cache}", flush=True)
    else:
        from dvs_data import load_dvs
        Xtr, ytr, Xte, yte = load_dvs(nb_steps=NB, ds=ds)
        np.savez(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0

    net = SpikingSSM2TopK(n_in, N_CLASSES, capacity=cap, seed=0, lr=lr, w_in_gain=1.0,
                          thr=1.0, scan="parallel"); net.grow(cap)
    rng = np.random.default_rng(0); t0 = time.time()
    for e in range(ep):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), 128):
            b = o[i:i + 128]
            net.run(Xtr[b], onehot(ytr[b], N_CLASSES), dm, learn=True)
    print(f"eğitim bitti ({time.time()-t0:.0f}s)", flush=True)

    # seyreklik süpürmesi (çıkarım)
    print("\n=== G2 SONUÇ: post-LN top-k seyreklik → doğruluk & enerji (gerçek DVS128) ===")
    print(f"{'top-k':>8}{'kept%':>8}{'test-acc':>10}{'inter-enerji':>14}{'toplam↓×':>10}")
    base_acc = None; base_e = None
    for k in [cap, 256, 128, 64, 32]:
        net.topk = 0 if k >= cap else k
        acc = net.acc(Xte, onehot(yte, N_CLASSES), dm)
        kept = getattr(net, "_last_kept", 1.0) if net.topk else 1.0
        e_inter = _inter_energy(cap, NB, net.L, kept)
        if base_acc is None:
            base_acc, base_e = acc, e_inter
        ratio = base_e / e_inter if e_inter > 0 else float("inf")
        tag = "(yoğun baseline)" if k >= cap else ""
        print(f"{k:>8}{kept*100:>7.0f}%{acc:>10.3f}{e_inter/1e6:>11.2f}µJ{ratio:>9.1f}× {tag}")

    print(f"\n[NOT] Enerji 45nm ref (E_AC={E_AC}pJ, E_MAC={E_MAC}pJ); yoğun MAC→olay-tetikli AC "
          f"geçişi + seyreklik. Doğruluk kaybı ≤0.05 kalan en seyrek k = enerji-tatlı-noktası. "
          f"Eğitim-uyumlu gate (post-LN top-k'yi eğitimde de) ssm2 kararlılaşınca eklenebilir.")


if __name__ == "__main__":
    main()
