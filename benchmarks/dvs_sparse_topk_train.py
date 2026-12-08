r"""
dvs_sparse_topk_train — G2 EĞİTİM-UYUMLU top-k gate (dvs_sparse_topk.py'nin bıraktığı
"gelecek iş"). O modülün notu: "ssm2 kararlılaşınca eklenebilir" — sel_dt ablasyonu artık
BİTTİ (selective-dt-ablation.md), spiking_ssm2.py kararlı → bu koşul karşılandı.

Soru: dvs_sparse_topk.py'nin ÇIKARIM-zamanı top-k'sı (dense eğit, testte seyrekleştir) k=256'da
neredeyse bedava (0.655 vs dense 0.652) ama k=128/64'te doğruluk hızla düşüyor (0.591/0.530,
BENCHMARKS.md H1b). EĞİTİM SIRASINDA aynı top-k gate'i uygularsak (ağ seyreklik kısıtına
ADAPTE olur) bu daha seyrek noktalarda (k=128/64) doğruluğu geri kazandırır mı?

Mekanizma: post-LN top-k maskesi (dvs_sparse_topk.py ile AYNI eşik-kuralı: |u|'nun kanal-ekseni
top-k'ı), STE (straight-through estimator) ile geriye yayılır — maske ileri-geçişte SABİT
kabul edilir (top-k eşiğinin kendisi türevlenmez, yalnız MASKELENMİŞ u'nun aşağı akan gradyanı
maskeden geçirilir). SpikingSSM2'nin ÇEKİRDEĞİNE dokunulmaz (izole subclass; region_ssm.py'nin
sertifikalı locality testleri etkilenmez).

Çalıştır (GPU + DVS_DIR):
    DVS_DIR=C:\dvsdata NOWA_GPU=1 python dvs_sparse_topk_train.py
"""
import os
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_gpu import xp, F, backend_name
from spiking_ssm2 import SpikingSSM2, layernorm_fwd, layernorm_bwd
from ssm_core import _scan_parallel, _scan_sequential, onehot

N_CLASSES = 11
NB = 100


class SpikingSSM2TopKTrain(SpikingSSM2):
    """post-LN top-k gate EĞİTİM VE ÇIKARIMDA aynı (i>0 blokları). STE backward: maske
    ileri-geçişte hesaplanır, geri-geçişte SABİT kabul edilir (yalnız kept kanallara
    gradyan akar). sel_dt ile birlikte kullanılmaz (ayrı eksen, karışıklığı önlemek için)."""
    topk = 0

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        assert not self.sel_dt, "TopKTrain şu an sel_dt ile birlikte test edilmedi"

    def _forward(self, X, dec_mask, want_cache=False):
        X = xp.asarray(X, dtype=F)
        B, T, _ = X.shape
        n = self.n
        cur = xp.transpose(X, (1, 0, 2))
        cache = []
        for i, blk in enumerate(self.blocks):
            m_eff = self.n_in if i == 0 else n
            Win = blk["W_in"][:m_eff, :n]
            if blk["use_ln"]:
                g = blk["ln_g"][:m_eff]; bb = blk["ln_b"][:m_eff]
                u, ln_c = layernorm_fwd(cur, g, bb)
            else:
                u, ln_c = cur, None
            mask = None
            if self.topk and i > 0 and self.topk < m_eff:
                thr_k = xp.sort(xp.abs(u), axis=-1)[..., -self.topk][..., None]
                mask = (xp.abs(u) >= thr_k).astype(F)
                u_eff = u * mask
            else:
                u_eff = u
            q = xp.einsum("tbm,mn->tbn", u_eff, Win)
            a = self._a(blk)
            sc = 1.0 - a
            p = sc * q
            h = _scan_parallel(a, p) if self.scan == "parallel" else _scan_sequential(a, p)
            s, psi = self._spike_refractory(h) if self.reset == "B" else self._spike(h)
            if want_cache:
                cache.append({"u": u_eff, "ln_c": ln_c, "a": a, "h": h, "psi": psi,
                              "Win": Win, "q": q, "sc": sc, "m_eff": m_eff, "mask": mask})
            cur = s
        dm = xp.asarray(np.asarray(dec_mask, np.float32))
        S = xp.einsum("tbn,t->bn", cur, dm)
        return S, dm, cache, cur

    def run(self, X, target, dec_mask, head_id=0, learn=True, n_frozen=0,
            head_only=False, loss="ce", freeze_ln=False):
        S, dm, cache, s_last = self._forward(X, dec_mask, want_cache=learn and not head_only)
        n = self.n
        Wo = self.heads[head_id][:, :n]
        logits = S @ Wo.T + self.b_out[head_id]
        target = xp.asarray(target, dtype=F)
        z = logits - logits.max(1, keepdims=True)
        p = xp.exp(z); p /= p.sum(1, keepdims=True)
        pred = xp.argmax(logits, 1); true = xp.argmax(target, 1)
        acc = float((pred == true).mean())
        if not learn:
            return acc, pred
        B = len(X)
        dlog = (p - target) / B
        dWo = dlog.T @ S
        db = dlog.sum(0)
        self._adam(f"h{head_id}", self.heads[head_id][:, :n], dWo,
                   self.mH[head_id][:, :n], self.vH[head_id][:, :n])
        self._adam(f"b{head_id}", self.b_out[head_id], db, self.mB[head_id], self.vB[head_id])
        if head_only:
            return acc, pred
        dS = dlog @ Wo
        T = cache[0]["h"].shape[0]
        d_out = dm[:, None, None] * dS[None, :, :]
        for i in range(self.L - 1, -1, -1):
            c = cache[i]
            a = c["a"]; psi = c["psi"]; Win = c["Win"]; m_eff = c["m_eff"]
            dh_up = d_out * psi
            g = xp.zeros((d_out.shape[1], self.n), dtype=F)
            gseq = xp.empty_like(dh_up)
            for t in range(T - 1, -1, -1):
                g = dh_up[t] + a * g
                gseq[t] = g
            u = c["u"]; q = c["q"]; sc = c["sc"]         # u = u_eff (maskelenmiş)
            dq = gseq * sc
            dW_in = xp.einsum("tbm,tbn->mn", u, dq)       # maskelenmiş u ile (forward ile TUTARLI)
            h = c["h"]
            h_prev = xp.concatenate([xp.zeros((1,) + h.shape[1:], dtype=F), h[:-1]], axis=0)
            drho_acc = (gseq * (h_prev - q)).sum((0, 1))
            drho = drho_acc * (a * xp.log(a))
            du = xp.einsum("tbn,mn->tbm", dq, Win)         # ∂L/∂u_eff
            if c["mask"] is not None:
                du = du * c["mask"]                        # STE: ∂u_eff/∂u ≈ mask (sabit)
            if n_frozen > 0:
                dW_in[:, :n_frozen] = 0.0
                drho[:n_frozen] = 0.0
            blk = self.blocks[i]
            self._adam(f"W{i}", blk["W_in"][:m_eff, :n], dW_in,
                       blk["mW"][:m_eff, :n], blk["vW"][:m_eff, :n])
            self._adam(f"R{i}", blk["rho"][:n], drho, blk["mR"][:n], blk["vR"][:n])
            if blk["use_ln"]:
                dz, dg, dbb = layernorm_bwd(du, c["ln_c"])
                if not freeze_ln:
                    self._adam(f"lg{i}", blk["ln_g"][:m_eff], dg, blk["mlg"][:m_eff], blk["vlg"][:m_eff])
                    self._adam(f"lb{i}", blk["ln_b"][:m_eff], dbb, blk["mlb"][:m_eff], blk["vlb"][:m_eff])
                d_out = dz
            else:
                d_out = du
        return acc, pred


def _load_dvs_cached(ds=4):
    cache = os.path.join(os.environ.get("TMP", "."), f"_dvscache_ds{ds}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    from dvs_data import load_dvs
    Xtr, ytr, Xte, yte = load_dvs(nb_steps=NB, ds=ds)
    np.savez(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


def main():
    ds = 4; W = 128 // ds; n_in = W * W * 2
    ep = int(os.environ.get("G2T_EP", "40"))
    cap = 512; lr = 1e-3
    print(f"dvs_sparse_topk_train G2 (eğitim-uyumlu) | backend={backend_name()} | ep={ep} "
          f"cap={cap}", flush=True)
    Xtr, ytr, Xte, yte = _load_dvs_cached(ds)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0

    n_seeds = int(os.environ.get("G2T_SEEDS", "3"))
    print(f"\n=== G2 SONUÇ: EĞİTİM-UYUMLU top-k, {n_seeds} seed (aynı sınıf, k=cap → dense baseline) ===")
    print(f"{'top-k':>8}{'kept%':>8}{'mean±std':>16}{'seed-başı':>26}")
    for k in [cap, 256, 128, 64]:
        accs = []
        for seed in range(n_seeds):
            net = SpikingSSM2TopKTrain(n_in, N_CLASSES, capacity=cap, seed=seed, lr=lr,
                                       w_in_gain=1.0, thr=1.0, scan="parallel")
            net.grow(cap); net.topk = 0 if k >= cap else k
            rng = np.random.default_rng(seed); t0 = time.time()
            for e in range(ep):
                o = rng.permutation(len(Xtr))
                for i in range(0, len(o), 128):
                    b = o[i:i + 128]
                    net.run(Xtr[b], onehot(ytr[b], N_CLASSES), dm, learn=True)
            acc = net.acc(Xte, onehot(yte, N_CLASSES), dm)
            accs.append(acc)
            print(f"  [k={k} s{seed}] acc={acc:.3f} ({time.time()-t0:.0f}s)", flush=True)
        a = np.array(accs)
        tag = "(dense baseline)" if k >= cap else ""
        print(f"{k:>8}{k/cap*100:>7.0f}%{a.mean():>10.3f}±{a.std():.3f}   "
              + "/".join(f"{x:.3f}" for x in accs) + f" {tag}", flush=True)


if __name__ == "__main__":
    main()
