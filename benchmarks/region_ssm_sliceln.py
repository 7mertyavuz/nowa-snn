"""
region_ssm_sliceln — BENCHMARKS.md "H1b devam" bulgusunun düzeltme adayı: RegionSSM'in
PAYLAŞIMLI LayerNorm istatistiği (mean/var, i>=1 blokları), afin parametreler (g,b) donmuş
olsa da, HER forward'da GÜNCEL TÜM-KANAL vektöründen (yeni bölgelerin spike çıktıları dahil)
yeniden hesaplanıyor → eski bölgenin post-LN GİRDİ değerleri yeni bölge eklendikçe kayıyor
(ağırlık-donma sertifikası bunu YAKALAMAZ, yalnız ağırlıklara bakar).

Çözüm: `SpikingSSM2RegionLN` — block i>=1'in LayerNorm'unu GLOBAL (tüm n kanal) yerine
BÖLGE-DİLİMİ BAŞINA ayrı normalize eder (her bölgenin kendi mean/var'ı, YALNIZ kendi
kanallarından — başka bölgelerin varlığından bağımsız). g,b (afin) ile ilgili mevcut
freeze şeması AYNEN korunur (yalnız normalizasyon istatistiği izole edildi, eğitim şeması
değişmedi). İzole subclass — çekirdek `SpikingSSM2`'ye dokunulmadı.

`ln_slices`: [(start,size), ...] listesi, `region_ssm.py::grow_region`'ın kancasıyla otomatik
güncellenir (RegionSSM(net_cls=SpikingSSM2RegionLN) ile kullanılır).
"""
import numpy as np

from snn_gpu import xp, F
from spiking_ssm2 import SpikingSSM2, layernorm_fwd, layernorm_bwd
from ssm_core import _scan_parallel, _scan_sequential


def layernorm_fwd_slices(z, g, b, slices, eps=1e-5):
    """z: (...,n). slices: [(start,size),...] n'i TAM kapsamalı (kalan kısım yoksa). Her dilim
    KENDİ mean/var'ı ile bağımsız normalize edilir → dilimler-arası istatistik sızıntısı YOK."""
    y = xp.empty_like(z)
    caches = []
    for start, size in slices:
        zs = z[..., start:start + size]
        gs = g[start:start + size]; bs = b[start:start + size]
        ys, c = layernorm_fwd(zs, gs, bs, eps)
        y[..., start:start + size] = ys
        caches.append(c)
    return y, caches


def layernorm_bwd_slices(dy, caches, slices):
    dz = xp.empty_like(dy)
    dg_parts, db_parts = [], []
    for (start, size), c in zip(slices, caches):
        dys = dy[..., start:start + size]
        dzs, dgs, dbs = layernorm_bwd(dys, c)
        dz[..., start:start + size] = dzs
        dg_parts.append(dgs); db_parts.append(dbs)
    dg = xp.concatenate(dg_parts); db = xp.concatenate(db_parts)
    return dz, dg, db


class SpikingSSM2RegionLN(SpikingSSM2):
    """Blok i>=1: LN GLOBAL yerine BÖLGE-DİLİMİ başına. `ln_slices` boşsa (henüz bölge
    büyümediyse) ya da m_eff'i tam kapsamıyorsa GLOBAL LN'e düşer (güvenli varsayılan)."""
    ln_slices = []

    def _slices_cover(self, m_eff):
        return bool(self.ln_slices) and sum(s for _, s in self.ln_slices) == m_eff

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
                if self._slices_cover(m_eff):
                    u, ln_c = layernorm_fwd_slices(cur, g, bb, self.ln_slices)
                else:
                    u, ln_c = layernorm_fwd(cur, g, bb)
            else:
                u, ln_c = cur, None
            q = xp.einsum("tbm,mn->tbn", u, Win)
            a = self._a(blk)
            sc = 1.0 - a
            p = sc * q
            h = _scan_parallel(a, p) if self.scan == "parallel" else _scan_sequential(a, p)
            s, psi = self._spike_refractory(h) if self.reset == "B" else self._spike(h)
            if want_cache:
                cache.append({"u": u, "ln_c": ln_c, "a": a, "h": h, "psi": psi,
                              "Win": Win, "q": q, "sc": sc, "m_eff": m_eff,
                              "sliced": self._slices_cover(m_eff)})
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
            u = c["u"]; q = c["q"]; sc = c["sc"]
            dq = gseq * sc
            dW_in = xp.einsum("tbm,tbn->mn", u, dq)
            h = c["h"]
            h_prev = xp.concatenate([xp.zeros((1,) + h.shape[1:], dtype=F), h[:-1]], axis=0)
            drho_acc = (gseq * (h_prev - q)).sum((0, 1))
            drho = drho_acc * (a * xp.log(a))
            du = xp.einsum("tbn,mn->tbm", dq, Win)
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
