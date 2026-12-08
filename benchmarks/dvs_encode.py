"""
dvs_encode — iç plan G1: DVS girdi-temsili. Ham 2048-boyut DÜZLEŞTİRME uzamsal
yapıyı ve translation-paylaşımını yok ediyor → blok-0 W_in (2048×cap) ~1M parametre, 1077
örnek → aşırı-öğrenme (train→1.0, test~0.75). Çözüm: ağırlık-PAYLAŞIMLI, uzamsal-YEREL
öğrenilebilir patch-embed front-end (az parametre + locality prior → az overfit).

PatchEmbed: girdi (B,T,W,W,2) → örtüşmeyen k×k patch → PAYLAŞIMLI lineer embed (+ReLU) →
(B,T, P·P·d). Ağırlık tüm patch'lerde paylaşımlı (translation yapısı). Kendi Adam'ı;
backward, SpikingSSM2.run(return_dX=True)'in döndürdüğü dL/dX ile beslenir.

Kıyas (gerçek DVS128, GPU):
    DVS_DIR=... NOWA_GPU=1 python dvs_encode.py            # raw vs patch(k4d8) vs patch(k4d16)
"""
import os
import time

import numpy as np

from snn_gpu import xp, F, to_np, backend_name
from spiking_ssm2 import SpikingSSM2

SENSOR = 128
N_CLASSES = 11
NB = 100


class PatchEmbed:
    """Ağırlık-paylaşımlı patch embedding (uzamsal-yapı-koruyan, öğrenilebilir front-end)."""

    def __init__(self, W, k=4, d_embed=8, p_ch=2, lr=1e-3, seed=0, relu=True, norm=False):
        assert W % k == 0, "W patch boyutuna bölünmeli"
        self.W, self.k, self.P = W, k, W // k
        self.pc, self.d, self.relu, self.norm = p_ch, d_embed, relu, norm
        self.patch_dim = k * k * p_ch
        self.n_out = self.P * self.P * d_embed              # SSM'in yeni n_in'i
        self.lr = lr
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(self.patch_dim)
        self.E = xp.asarray(rng.normal(0, s, (self.patch_dim, d_embed)).astype(np.float32))
        self.b = xp.zeros((d_embed,), dtype=F)
        self.mE = xp.zeros_like(self.E); self.vE = xp.zeros_like(self.E)
        self.mb = xp.zeros_like(self.b); self.vb = xp.zeros_like(self.b)
        self._t = 0
        self._cache = None

    def _patchify(self, X):
        """X (B,T,W*W*2) → patches (B,T,P*P,patch_dim). Kanal=(y·W+x)·2+p."""
        B, T, _ = X.shape
        W, k, P, pc = self.W, self.k, self.P, self.pc
        g = X.reshape(B, T, W, W, pc)                       # (b,t,y,x,p)
        g = g.reshape(B, T, P, k, P, k, pc)                 # y→(P,k), x→(P,k)
        g = xp.transpose(g, (0, 1, 2, 4, 3, 5, 6))          # (b,t,Py,Px,ky,kx,p)
        return g.reshape(B, T, P * P, k * k * pc)

    def forward(self, X, cache=True):
        X = xp.asarray(X, dtype=F)
        B, T, _ = X.shape
        patches = self._patchify(X)                         # (B,T,PP,patch_dim)
        pre = xp.einsum("btpk,kd->btpd", patches, self.E) + self.b
        feat = xp.maximum(pre, F(0.0)) if self.relu else pre
        out = feat.reshape(B, T, self.P * self.P * self.d)
        yhat = inv = None
        if self.norm:
            # afin'siz LayerNorm (n_out ekseni): SSM'e giren temsilin ölçeğini init/gain'den
            # BAĞIMSIZ sabitler → seed-1 ölü-SSM basenine düşmeyi önleme adayı.
            mu = out.mean(-1, keepdims=True)
            xc = out - mu
            var = (xc * xc).mean(-1, keepdims=True)
            inv = F(1.0) / xp.sqrt(var + F(1e-5))
            yhat = xc * inv
            out = yhat
        if cache:
            self._cache = (patches, pre, yhat, inv)
        return out

    def backward(self, dfeat):
        """dfeat (B,T,PP*d) = SSM'den gelen dL/dX. E,b günceller (front-end ilk katman)."""
        patches, pre, yhat, inv = self._cache
        B, T, PP, _ = patches.shape
        if self.norm:
            # afin'siz LayerNorm backward (n_out ekseni): dx = inv*(dy - mean(dy) - yhat*mean(dy*yhat))
            mean_d = dfeat.mean(-1, keepdims=True)
            mean_dy = (dfeat * yhat).mean(-1, keepdims=True)
            dfeat = inv * (dfeat - mean_d - yhat * mean_dy)
        dfeat = dfeat.reshape(B, T, PP, self.d)
        if self.relu:
            dfeat = dfeat * (pre > 0).astype(F)
        dE = xp.einsum("btpk,btpd->kd", patches, dfeat)
        db = dfeat.sum((0, 1, 2))
        self._adam(self.E, dE, self.mE, self.vE)
        self._adam(self.b, db, self.mb, self.vb)

    def _adam(self, w, g, m, v):
        self._t += 1
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        m[:] = b1 * m + (1 - b1) * g
        v[:] = b2 * v + (1 - b2) * (g * g)
        w -= F(self.lr) * (m / (1 - b1 ** self._t)) / (xp.sqrt(v / (1 - b2 ** self._t)) + e)

    def n_params(self):
        return int(self.E.size + self.b.size)


class OverlapConvEmbed(PatchEmbed):
    """Ağırlık-paylaşımlı ÖRTÜŞEN conv embed (stride s < kernel k). PatchEmbed'in
    örtüşmeyen (s=k) halinden farkı: örtüşen alıcı-alanlar → daha zengin uzamsal
    komşuluk + daha yoğun ızgara (gerçek conv front-end'e yakın). g1_dvs_repr.md'de
    'örtüşen-conv sınanmadı' açık ipliği. Backward PatchEmbed ile ÖZDEŞ (paylaşımlı
    E,b ilk katman; dL/dX ileri gitmez)."""

    def __init__(self, W, k=4, stride=2, d_embed=8, p_ch=2, lr=1e-3, seed=0, relu=True, norm=False):
        assert (W - k) % stride == 0, "W,k,stride uyumsuz (tam ızgara gerek)"
        self.stride = stride
        # PatchEmbed.__init__ P=W//k varsayar; örtüşen için P'yi override et
        super().__init__(W, k=k, d_embed=d_embed, p_ch=p_ch, lr=lr, seed=seed, relu=relu, norm=norm)
        self.P = (W - k) // stride + 1                       # örtüşen ızgara boyu
        self.n_out = self.P * self.P * d_embed

    def _patchify(self, X):
        """X (B,T,W*W*2) → örtüşen patches (B,T,P*P,k*k*pc). ky,kx üstünde k*k
        strided-slice (küçük W → ucuz), gerçek im2col."""
        B, T, _ = X.shape
        W, k, s, P, pc = self.W, self.k, self.stride, self.P, self.pc
        g = X.reshape(B, T, W, W, pc)                        # (b,t,y,x,p)
        cols = []
        for ky in range(k):
            for kx in range(k):
                sl = g[:, :, ky:ky + s * (P - 1) + 1:s, kx:kx + s * (P - 1) + 1:s, :]
                cols.append(sl.reshape(B, T, P * P, pc))     # (b,t,PP,pc)
        # (b,t,PP, k*k, pc) → (b,t,PP, k*k*pc); PatchEmbed patch_dim sırası ky,kx,p
        stacked = xp.stack(cols, axis=3)                     # (b,t,PP,k*k,pc)
        return stacked.reshape(B, T, P * P, k * k * pc)


class HierPoolEmbed:
    """Havuzlama-hiyerarşisi: OverlapConvEmbed(norm=True) → parametre-SİZ 2×2 max-pool.
    G1'in kararlı örtüşen-conv'unun (research/negative/g1_dvs_repr.md) üstüne gerçek
    translation-invariance (yerel maksimum, kaydırmaya dayanıklı) + boyut-azaltma
    ekler — 'conv katmanı + havuzlama' iki-aşamalı hiyerarşi, tek-katman front-end değil.
    Parametreleri YALNIZ iç embed'de (pool'un öğrenilecek ağırlığı yok); backward,
    maxpool argmax'ından embed çıktısına scatter edip embed.backward'a zincirler."""

    def __init__(self, W, k=4, stride=2, d_embed=16, p_ch=2, lr=1e-3, seed=0, relu=True):
        self.embed = OverlapConvEmbed(W, k=k, stride=stride, d_embed=d_embed, p_ch=p_ch,
                                      lr=lr, seed=seed, relu=relu, norm=True)
        P1 = self.embed.P
        self.P1, self.P1e, self.P2, self.d = P1, (P1 // 2) * 2, P1 // 2, d_embed
        assert self.P2 >= 1, "havuz sonrası ızgara çok küçük, k/stride ayarla"
        self.n_out = self.P2 * self.P2 * d_embed
        self._pool_cache = None

    def forward(self, X, cache=True):
        feat = self.embed.forward(X, cache=cache)          # (B,T, P1*P1*d)
        B, T, _ = feat.shape
        P1, P1e, P2, d = self.P1, self.P1e, self.P2, self.d
        g = feat.reshape(B, T, P1, P1, d)[:, :, :P1e, :P1e, :]
        g = g.reshape(B, T, P2, 2, P2, 2, d)
        g = xp.transpose(g, (0, 1, 2, 4, 3, 5, 6)).reshape(B, T, P2, P2, 4, d)
        idx = xp.argmax(g, axis=4)                          # (B,T,P2,P2,d) ∈ {0..3}
        pooled = xp.max(g, axis=4)                           # (B,T,P2,P2,d)
        if cache:
            self._pool_cache = idx
        return pooled.reshape(B, T, P2 * P2 * d)

    def backward(self, dY):
        idx = self._pool_cache
        B, T, P2, d = idx.shape[0], idx.shape[1], self.P2, self.d
        P1, P1e = self.P1, self.P1e
        dY = dY.reshape(B, T, P2, P2, d)
        four = xp.arange(4, dtype=idx.dtype).reshape(1, 1, 1, 1, 4, 1)
        oh = (four == idx[:, :, :, :, None, :]).astype(F)    # (B,T,P2,P2,4,d)
        dscat = oh * dY[:, :, :, :, None, :]
        dscat = dscat.reshape(B, T, P2, P2, 2, 2, d)
        dscat = xp.transpose(dscat, (0, 1, 2, 4, 3, 5, 6)).reshape(B, T, P1e, P1e, d)
        dfull = xp.zeros((B, T, P1, P1, d), dtype=F)
        dfull[:, :, :P1e, :P1e, :] = dscat
        self.embed.backward(dfull.reshape(B, T, P1 * P1 * d))

    def n_params(self):
        return self.embed.n_params()


def time_surface(X, tau_frac=0.15):
    """Voxel/time-surface temsili (Lagorce 2017 HOTS tarzı, öğrenilmemiş): ikili
    spike tensörünü (B,T,C) kanal-başı NEDENSEL üstel-sönüm yüzeyine çevirir —
    spike geldiğinde 1'e sıçrar, sonraki adımlarda exp(-Δt/tau) söner. Ham
    düzleştirmeden farkı: "ne zaman ateşlendi" bilgisini sürekli-değerli tek
    adımda taşır (voxel-grid'in ayrık-zaman analığı). T boyutunda sıralı
    tarama (T~60-100 küçük → ucuz); B,C boyutu vektörize."""
    X = xp.asarray(X, dtype=F)
    B, T, C = X.shape
    tau = max(tau_frac * T, 1.0)
    decay = F(np.exp(-1.0 / tau))
    out = xp.empty_like(X)
    state = xp.zeros((B, C), dtype=F)
    for t in range(T):
        state = xp.maximum(state * decay, X[:, t, :])
        out[:, t, :] = state
    return out


def _spike_rate(embed, X, sample=200):
    """Blok0'a giren temsilin aktivasyon-yoğunluğu (|.|>1e-3 oranı) — G2/enerji
    hikâyesiyle karşılaştırılabilir tek sayı. embed=None → ham girdinin kendisi."""
    xb = xp.asarray(X[:sample], dtype=F)
    feat = embed.forward(xb, cache=False) if embed is not None else xb
    return float(to_np((xp.abs(feat) > 1e-3).mean()))


# ------------------------------------------------------------------ kıyas sürücüsü
def onehot(y, C):
    t = np.zeros((len(y), C), dtype=np.float32); t[np.arange(len(y)), y] = 1.0
    return t


def _load_dvs_cached(ds=4):
    cache = os.path.join(os.environ.get("TMP", "."), f"_dvscache_ds{ds}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[cache] {cache}", flush=True)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    from dvs_data import load_dvs
    Xtr, ytr, Xte, yte = load_dvs(nb_steps=NB, ds=ds)
    np.savez(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    print(f"[cache-yaz] {cache}", flush=True)
    return Xtr, ytr, Xte, yte


def _eval(net, dm, X, y, embed=None, bs=256):
    h = 0
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        if embed is not None:
            xb = embed.forward(xb, cache=False)
        a, _ = net.run(xb, onehot(y[i:i + bs], N_CLASSES), dm, learn=False)
        h += a * len(xb)
    return h / len(X)


def _train_one(name, Xtr, ytr, Xte, yte, dm, n_in, embed, cap, ep, lr, gain, seed=0, bs=128,
               aug=False, W=None):
    net = SpikingSSM2(n_in, N_CLASSES, capacity=cap, seed=seed, lr=lr, w_in_gain=gain,
                      thr=1.0, scan="parallel"); net.grow(cap)
    w0 = int(net.blocks[0]["W_in"][:n_in, :cap].size)
    fe = embed.n_params() if embed else 0
    rng = np.random.default_rng(seed)
    arng = np.random.default_rng(123)
    if aug:
        from train_dvs_gpu import augment
    t0 = time.time(); best = -1; last_tr = 0
    for e in range(ep):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), bs):
            b = o[i:i + bs]
            xb = Xtr[b]
            if aug:
                xb = augment(xb, arng, W)
            if embed is not None:
                feat = embed.forward(xb)
                _, _, dX = net.run(feat, onehot(ytr[b], N_CLASSES), dm, learn=True, return_dX=True)
                embed.backward(dX)
            else:
                net.run(xb, onehot(ytr[b], N_CLASSES), dm, learn=True)
        if e % 5 == 4 or e == ep - 1:
            last_tr = _eval(net, dm, Xtr[:1200], ytr[:1200], embed)
            te = _eval(net, dm, Xte, yte, embed); best = max(best, te)
            print(f"  [{name}] ep{e+1:2d} train~{last_tr:.3f} test={te:.3f} best={best:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    gap = last_tr - best
    spr = _spike_rate(embed, Xte)
    print(f"  [{name}] SON best={best:.3f} gap(train-test)={gap:.3f} "
          f"params(W_in0+front)={w0}+{fe}={w0+fe} spike-oranı={spr:.3f}", flush=True)
    return {"name": name, "best": best, "gap": gap, "params": w0 + fe, "spike_rate": spr}


def main():
    ds = 4
    W = SENSOR // ds
    ep = int(os.environ.get("G1_EP", "30"))
    print(f"dvs_encode G1 kıyas | backend={backend_name()} | W={W} ep={ep}", flush=True)
    Xtr, ytr, Xte, yte = _load_dvs_cached(ds)
    print(f"veri train={Xtr.shape} test={Xte.shape}", flush=True)
    dm = np.zeros(NB); dm[int(NB * 0.3):] = 1.0
    cap = 512; lr = 1e-3

    aug = os.environ.get("G1_AUG", "0") == "1"
    results = []
    # baseline: ham düzleştirme (yapı-yıkıcı)
    results.append(_train_one("raw-flatten", Xtr, ytr, Xte, yte, dm,
                              n_in=W * W * 2, embed=None, cap=cap, ep=ep, lr=lr, gain=1.0))
    if aug:  # darboğaz temsil mi veri-kıtlığı mı: aug ceiling'i bulur
        results.append(_train_one("raw+aug", Xtr, ytr, Xte, yte, dm,
                                  n_in=W * W * 2, embed=None, cap=cap, ep=ep, lr=lr, gain=1.0,
                                  aug=True, W=W))
    # G1: patch-embed (yapı-koruyan, ağırlık-paylaşımlı)
    for k, d in [(4, 8), (4, 16)]:
        emb = PatchEmbed(W, k=k, d_embed=d, lr=lr, seed=0, relu=True)
        results.append(_train_one(f"patch-k{k}d{d}", Xtr, ytr, Xte, yte, dm,
                                  n_in=emb.n_out, embed=emb, cap=cap, ep=ep, lr=lr, gain=1.0))
        if aug and d == 16:
            emb2 = PatchEmbed(W, k=k, d_embed=d, lr=lr, seed=0, relu=True)
            results.append(_train_one(f"patch-k{k}d{d}+aug", Xtr, ytr, Xte, yte, dm,
                                      n_in=emb2.n_out, embed=emb2, cap=cap, ep=ep, lr=lr,
                                      gain=1.0, aug=True, W=W))
    # G1 (yeni): ÖRTÜŞEN conv (stride<k) — g1_dvs_repr.md'nin tek denenmemiş varyantı
    for k, s, d in [(4, 2, 8), (4, 2, 16)]:
        emb = OverlapConvEmbed(W, k=k, stride=s, d_embed=d, lr=lr, seed=0, relu=True)
        results.append(_train_one(f"ovlp-k{k}s{s}d{d}", Xtr, ytr, Xte, yte, dm,
                                  n_in=emb.n_out, embed=emb, cap=cap, ep=ep, lr=lr, gain=1.0))
    # H1a (geliştirme turu): voxel/time-surface — öğrenilmemiş, nedensel üstel-sönüm
    # (raw-flatten ve öğrenilmiş front-end arasındaki dördüncü hücre; standart
    # DVS-literatür temsili, HOTS/time-surface tarzı)
    Xtr_ts = to_np(time_surface(Xtr)); Xte_ts = to_np(time_surface(Xte))
    results.append(_train_one("time-surface", Xtr_ts, ytr, Xte_ts, yte, dm,
                              n_in=W * W * 2, embed=None, cap=cap, ep=ep, lr=lr, gain=1.0))

    print("\n=== G1 SONUÇ (gerçek DVS128) ===")
    print(f"{'temsil':<16}{'best-test':>10}{'gap':>8}{'params':>12}{'spike-oranı':>13}")
    for r in results:
        print(f"{r['name']:<16}{r['best']:>10.3f}{r['gap']:>8.3f}{r['params']:>12,}"
              f"{r['spike_rate']:>13.3f}")
    base = results[0]["best"]
    win = max(results[1:], key=lambda r: r["best"])
    verdict = ("POZİTİF — yapı-koruyan temsil düzleştirmeyi geçti" if win["best"] > base + 0.01
               else "NEGATİF — patch-embed düzleştirmeyi geçmedi")
    print(f"\n[VERDİCT] {verdict}: raw={base:.3f} vs en-iyi-patch={win['best']:.3f} "
          f"(Δ={win['best']-base:+.3f}); overfit gap raw={results[0]['gap']:.3f} "
          f"vs patch={win['gap']:.3f}")


if __name__ == "__main__":
    main()
