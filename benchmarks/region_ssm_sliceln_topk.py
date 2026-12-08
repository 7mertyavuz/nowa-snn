"""
region_ssm_sliceln_topk — dilim-LN (region_ssm_sliceln.py) + eğitim-uyumlu top-k gate
(dvs_sparse_topk_train.py) BİRLEŞİMİ.

Motivasyon: `run_region_topk.py`'nin NÖTR sonucu (standalone'daki güçlü top-k düzenlileştirme
kazancı E2 rejime taşınmadı), region0-drift gürültüsüyle KİRLENMİŞ bir tabanda ölçüldü —
dense'te BİLE bazı seed'ler top-k'tan bağımsız şansa çöküyordu (paylaşımlı-LN istatistiği).
Dilim-LN o gürültüyü SIFIRLADI (`run_region_sliceln.py`: |drift|=0.000±0.000). Bu modül top-k
sinyalini ARTIK TEMİZ bir tabanda test etmeyi sağlar: her iki mekanizma da AYNI blokta —
post-LN top-k maskesi, dilim-normalize edilmiş `u` üstünde uygulanır (dilim-LN ÖNCE, top-k
SONRA — sıra mantıklı: önce her bölge kendi ölçeğine normalize olsun, sonra global top-k
en-aktif kanalları seçsin).

İzole subclass — `SpikingSSM2RegionLN`'den türer, çekirdek `SpikingSSM2` DOKUNULMADI.
"""
import numpy as np

from snn_gpu import xp, F
from region_ssm_sliceln import (SpikingSSM2RegionLN, layernorm_fwd, layernorm_bwd,
                                layernorm_fwd_slices, layernorm_bwd_slices)
from ssm_core import _scan_parallel, _scan_sequential


class SpikingSSM2RegionLNTopK(SpikingSSM2RegionLN):
    """Blok i>=1: dilim-LN (bölge-başına mean/var) → post-LN top-k maskesi (STE backward,
    dvs_sparse_topk_train.py ile AYNI mekanizma). topk=0 → yalnız dilim-LN (SpikingSSM2RegionLN
    ile bit-eş)."""
    topk = 0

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
                sliced = self._slices_cover(m_eff)
                if sliced:
                    u, ln_c = layernorm_fwd_slices(cur, g, bb, self.ln_slices)
                else:
                    u, ln_c = layernorm_fwd(cur, g, bb)
            else:
                u, ln_c, sliced = cur, None, False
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
                              "Win": Win, "q": q, "sc": sc, "m_eff": m_eff,
                              "mask": mask, "sliced": sliced})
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
            u = c["u"]; q = c["q"]; sc = c["sc"]         # u = u_eff (maskelenmiş, dilim-norm)
            dq = gseq * sc
            dW_in = xp.einsum("tbm,tbn->mn", u, dq)
            h = c["h"]
            h_prev = xp.concatenate([xp.zeros((1,) + h.shape[1:], dtype=F), h[:-1]], axis=0)
            drho_acc = (gseq * (h_prev - q)).sum((0, 1))
            drho = drho_acc * (a * xp.log(a))
            du = xp.einsum("tbn,mn->tbm", dq, Win)         # ∂L/∂u_eff
            if c["mask"] is not None:
                du = du * c["mask"]                        # STE: ∂u_eff/∂u ≈ mask
            if n_frozen > 0:
                dW_in[:, :n_frozen] = 0.0
                drho[:n_frozen] = 0.0
            blk = self.blocks[i]
            self._adam(f"W{i}", blk["W_in"][:m_eff, :n], dW_in,
                       blk["mW"][:m_eff, :n], blk["vW"][:m_eff, :n])
            self._adam(f"R{i}", blk["rho"][:n], drho, blk["mR"][:n], blk["vR"][:n])
            if blk["use_ln"]:
                if c["sliced"]:
                    dz, dg, dbb = layernorm_bwd_slices(du, c["ln_c"], self.ln_slices)
                else:
                    dz, dg, dbb = layernorm_bwd(du, c["ln_c"])
                if not freeze_ln:
                    self._adam(f"lg{i}", blk["ln_g"][:m_eff], dg, blk["mlg"][:m_eff], blk["vlg"][:m_eff])
                    self._adam(f"lb{i}", blk["ln_b"][:m_eff], dbb, blk["mlb"][:m_eff], blk["vlb"][:m_eff])
                d_out = dz
            else:
                d_out = du
        return acc, pred
