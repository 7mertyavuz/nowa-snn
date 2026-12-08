"""
region_ssm.py — Replay'SİZ yapısal izolasyonun spiking-SSM (Yol 2) tabanına taşınması.

RegionSNN (e-prop tabanı) ile aynı fikir, güçlü ssm2 tabanı üstünde: her görev izole
kanal-bölgesine + kendi okuyucusuna yazılır; eski bölgelere BİT-DÜZEYİNDE dokunulmaz;
test'te görev etiketi yok → denetimsiz routing (input_ncm headline).

SSM2'ye özgü iki izolasyon inceliği (RegionSNN'den farkı):
  1. Adam momentum'u burada da kanal-SÜTUNLARINDA sızar → yeni bölgede eski kanal
     momentum'ları (mW/vW/mR/vR) sıfırlanır (bit-izolasyon).
  2. LayerNorm PAYLAŞIMLI bir normalize edicidir; eğitilmeye devam ederse eski
     bölgelerin çıktısı kayar → bölge-0'dan sonra run(freeze_ln=True) ile sabitlenir.

xp backend (numpy/cupy) ssm2'den alınır → GPU'da da çalışır.
"""
import numpy as np

from spiking_ssm2 import SpikingSSM2, xp, F, to_np
from ssm_core import onehot


def _decision_mask(T):
    dm = np.zeros(T, dtype=np.float64)
    dm[T // 2:] = 1.0
    return dm


class RegionSSM:
    def __init__(self, n_in, n_out, capacity, seed=0, lr=3e-3, w_in_gain=1.0,
                 n_blocks=2, t_steps=20, read_lr=5e-2, sel_dt=None, net_cls=None, topk=0):
        """net_cls: alternatif SpikingSSM2 alt-sınıfı (ör. dvs_sparse_topk_train.
        SpikingSSM2TopKTrain — G2 eğitim-uyumlu top-k gate). topk: net_cls'e sonradan
        atanır (kendi __init__'i topk kabul etmiyorsa bile çalışır)."""
        cls = net_cls or SpikingSSM2
        self.net = cls(n_in, n_out, capacity, n_heads=1, n_blocks=n_blocks,
                       lr=lr, w_in_gain=w_in_gain, seed=seed, sel_dt=sel_dt)
        if topk:
            self.net.topk = topk
        self.n_in, self.n_out, self.cap = n_in, n_out, capacity
        self.read_lr = read_lr
        self.T = t_steps
        self.dm = _decision_mask(t_steps)
        self.regions = []
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ yapı
    def grow_region(self, classes, k):
        start = self.net.n
        self.net.grow(k, n_frozen=start)
        size = self.net.n - start
        Wo = xp.zeros((len(classes), max(size, 1)), dtype=F)
        reg = dict(start=start, size=size, classes=list(classes),
                   Wo=Wo, mWo=xp.zeros_like(Wo), vWo=xp.zeros_like(Wo), tWo=0,
                   cent=None, s_mu=0.0, s_sd=1.0, in_cent=None,
                   in_mu=0.0, in_sd=1.0,                            # hibrit (4.1) z-norm
                   cent_t=None, st_mu=0.0, st_sd=1.0,
                   dec=None, r_mu=0.0, r_sd=1.0,
                   # darboğaz-novelty başlıkları (PCA alt-uzay artığı, yalnız kendi-veri)
                   bz_mu=None, bz_P=None, bz_rmu=0.0, bz_rsd=1.0,   # SSM-öznitelik uzayı
                   bi_mu=None, bi_P=None, bi_rmu=0.0, bi_rsd=1.0,   # girdi uzayı
                   # predictive-coding (durumu ÜRET) + Mahalanobis yoğunluk başlıkları
                   # pc ailesi: l2 (ham t+1), bce (R1 spike t+1), state (R2 öz-çıktı
                   # durum t+1), k (R2 çok-adım t+K). Tüm W'ler YALNIZ kendi-veri lstsq.
                   pc_W=None, pc_rmu=0.0, pc_rsd=1.0,
                   pc_Wb=None, pcb_rmu=0.0, pcb_rsd=1.0,
                   pc_Ws=None, pcs_rmu=0.0, pcs_rsd=1.0,
                   pc_Wk=None, pck_rmu=0.0, pck_rsd=1.0,
                   mh_mu=None, mh_Cinv=None, mh_rmu=0.0, mh_rsd=1.0,
                   # gauss_in: sınıf-koşullu tam-kovaryans Gaussian yoğunluk (Lee 2018
                   # Mahalanobis OOD), zaman-havuzlu girdi-özniteliği üstünde; yalnız kendi-veri
                   gin_mu=None, gin_Cinv=None, gin_rmu=0.0, gin_rsd=1.0)
        self.regions.append(reg)
        if hasattr(self.net, "ln_slices"):     # per-bölge LN (SpikingSSM2RegionLN) — zararsız no-op
            self.net.ln_slices = [(r["start"], r["size"]) for r in self.regions]
        return len(self.regions) - 1

    def _freeze_old_momentum(self, start):
        """Eski (donuk) kanal-sütunlarının Adam moment'lerini sıfırla → g=0 & m=v=0
        ⇒ Adam adımı tam 0 ⇒ eski kanallar BİT-AYNI (RegionSNN ile aynı düzeltme)."""
        if start <= 0:
            return
        for blk in self.net.blocks:
            blk["mW"][:, :start] = 0.0
            blk["vW"][:, :start] = 0.0
            blk["mR"][:start] = 0.0
            blk["vR"][:start] = 0.0
            if self.net.sel_dt:                 # seçici-Δ param'ları da bit-izole (moment sızıntısı)
                blk["mWdt"][:, :start] = 0.0
                blk["vWdt"][:, :start] = 0.0
                blk["mbd"][:start] = 0.0
                blk["vbd"][:start] = 0.0

    # --------------------------------------------------------------- okuyucu
    def _adam_read(self, reg, g):
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        reg["tWo"] += 1
        reg["mWo"][:] = b1 * reg["mWo"] + (1 - b1) * g
        reg["vWo"][:] = b2 * reg["vWo"] + (1 - b2) * (g * g)
        t = reg["tWo"]
        reg["Wo"] -= F(self.read_lr) * (reg["mWo"] / (1 - b1 ** t)) / (
            xp.sqrt(reg["vWo"] / (1 - b2 ** t)) + e)

    def _region_features(self, reg, X):
        S = self.net.features(X, self.dm)          # (B, n_total)
        s, sz = reg["start"], reg["size"]
        return S[:, s:s + sz]

    K_BINS = 4
    D_BNECK = 16         # darboğaz alt-uzay boyutu; ölçülen sweet-spot (E2-SSM-e)

    def _traj_feat(self, reg, X):
        """SSM'in SPIKE-yörüngesini (dinamik!) K zaman-binine böl → timing-koruyan
        öznitelik (B, size*K). Ham girdi değil; SSM'in kendi zamansal durumu."""
        _, _, _, cur = self.net._forward(xp.asarray(X, dtype=F), self.dm, want_cache=False)
        st, sz = reg["start"], reg["size"]
        tr = cur[:, :, st:st + sz]                  # (T, B, sz)
        T = tr.shape[0]
        parts = [tr[b].mean(0) for b in np.array_split(np.arange(T), self.K_BINS)]
        return xp.concatenate(parts, axis=1)        # (B, sz*K)

    def _state_traj(self, reg, X):
        """Bölgenin per-adım gizli durumu (T,B,sz) — predictive-coding için ham dinamik."""
        _, _, _, cur = self.net._forward(xp.asarray(X, dtype=F), self.dm, want_cache=False)
        st, sz = reg["start"], reg["size"]
        return cur[:, :, st:st + sz]

    def _membrane_feat(self, reg, X):
        """Görev 4 (bneck_h): SON bloğun SÜREKLİ zar-durumu h (spike DEĞİL), karar-penceresi
        ortalamalı, bölge dilimi (B, sz). bneck_z'nin bin-lenmiş spike'ından FARKLI: ham
        analog membran → daha zengin novelty adayı. D1 kök-nedeni (durum bilgiyi korur) buna
        da uygulanabilir — yeni yapılı öznitelik olarak açık-küme'de test edilir."""
        _, _, cache, _ = self.net._forward(xp.asarray(X, dtype=F), self.dm, want_cache=True)
        h = cache[-1]["h"]                          # (T,B,n) son blok membranı
        dm = xp.asarray(self.dm.astype(np.float32))
        hm = xp.einsum("tbn,t->bn", h, dm) / (float(self.dm.sum()) + 1e-6)
        st, sz = reg["start"], reg["size"]
        return hm[:, st:st + sz]

    PC_K = 3          # R2 çok-adım tahmin ufku (K-adım ileri)

    # router adı → (mode, W-anahtarı, rmu-anahtarı, rsd-anahtarı)
    _PC_SPEC = {
        "pc":       ("l2",    "pc_W",  "pc_rmu",  "pc_rsd"),
        "pc_bce":   ("bce",   "pc_Wb", "pcb_rmu", "pcb_rsd"),
        "pc_state": ("state", "pc_Ws", "pcs_rmu", "pcs_rsd"),
        "pc_k":     ("k",     "pc_Wk", "pck_rmu", "pck_rsd"),
    }

    def _pc_error(self, reg, X, mode="l2"):
        """Predictive-coding novelty: bölge, GİZLİ DURUMUNDAN ileri-tahmin üretir; zaman-
        ortalamalı tahmin hatası = novelty. Durumu OKUMAK değil ÜRETMEK → D1 kök-nedeninden
        (durum tüm bilgiyi korur) kaçma adayı. mode:
          l2    — bir SONRAKİ ham girdi-adımını tahmin (W:sz→nin), L2 hata (baseline).
          bce   — R1: bir sonraki SPIKE desenini tahmin (sigmoid(sz→nin)), sayısal-kararlı
                  BCE. Event verisi seyrek → L2 kötü ölçüt; spike-uyumlu.
          state — R2 öz-çıktı: bir sonraki bölge-DURUMUNU tahmin (W:sz→sz), L2 hata. Ham
                  seyrek girdi yerine SSM'in KENDİ temsili → sparsity-bağımsız.
          k     — R2 çok-adım: K-adım ileri ham girdiyi tahmin (W:sz→nin), L2 hata."""
        S = self._state_traj(reg, X)                # (T,B,sz)
        T = S.shape[0]; B = S.shape[1]
        if mode == "state":
            W = reg["pc_Ws"]; err = xp.zeros(B, dtype=F)
            for t in range(T - 1):
                pred = S[t] @ W                     # (B,sz)
                err += xp.sqrt(((pred - S[t + 1]) ** 2).sum(1))
            return err / max(T - 1, 1)
        Xt = xp.asarray(X, dtype=F)                 # (B,T,nin)
        if mode == "bce":
            W = reg["pc_Wb"]; err = xp.zeros(B, dtype=F)
            for t in range(T - 1):
                logit = S[t] @ W                    # (B,nin)
                tgt = (Xt[:, t + 1, :] > 0).astype(F)
                # sayısal-kararlı BCE: max(z,0) - z*t + log(1+e^-|z|)
                err += (xp.maximum(logit, F(0.0)) - logit * tgt
                        + xp.log1p(xp.exp(-xp.abs(logit)))).mean(1)
            return err / max(T - 1, 1)
        if mode == "k":
            K = self.PC_K; W = reg["pc_Wk"]; err = xp.zeros(B, dtype=F)
            for t in range(T - K):
                pred = S[t] @ W                     # (B,nin)
                err += xp.sqrt(((pred - Xt[:, t + K, :]) ** 2).sum(1))
            return err / max(T - K, 1)
        W = reg["pc_W"]; err = xp.zeros(B, dtype=F)  # mode == "l2"
        for t in range(T - 1):
            pred = S[t] @ W                         # (B,nin)
            err += xp.sqrt(((pred - Xt[:, t + 1, :]) ** 2).sum(1))
        return err / max(T - 1, 1)

    def _pc_score(self, reg, X, router):
        """pc-ailesi familiarite skoru (yüksek=tanıdık): -(hata - kendi_mu)/kendi_sd.
        Bölge zamansal-fit almadıysa (pc_* None) nötr 0 → sıralamayı bozmaz."""
        mode, wk, muk, sdk = self._PC_SPEC[router]
        if reg.get(wk) is None:
            return xp.zeros(len(X), dtype=F)
        pe = self._pc_error(reg, X, mode=mode)
        return -(pe - F(reg[muk])) / F(reg[sdk])

    @staticmethod
    def _msp_energy_score(logits, router):
        """MSP (max-softmax, Hendrycks 2017) / energy-score (logsumexp, Liu 2020) —
        yüksek=tanıdık. Bölge-başı Wo-logit üstünde (global tek-head varsaymaz)."""
        m = logits.max(1, keepdims=True)
        if router == "msp":
            p = xp.exp(logits - m); p /= p.sum(1, keepdims=True)
            return p.max(1)
        return (xp.log(xp.exp(logits - m).sum(1)) + m[:, 0])

    @staticmethod
    def _mahal(ft, mu, Cinv):
        """Mahalanobis mesafesi: sqrt((f-mu) Cinv (f-mu)) — kovaryans-farkında yoğunluk."""
        Fc = ft - mu
        return xp.sqrt(xp.maximum(((Fc @ Cinv) * Fc).sum(1), 0.0))

    def _pool_feat(self, X):
        """Karar-penceresi zaman-havuzlu girdi-özniteliği (B, nin) — gauss_in için
        dondurulmuş-izole öznitelik temsili. X zamansal (B,T,nin) ise dm-ağırlıklı
        ortalama, değilse aynen döner. (Faz 1'de X = dondurulmuş front-end özniteliği Z.)"""
        X = xp.asarray(X, dtype=F)
        if X.ndim == 3:
            dm = xp.asarray(self.dm.astype(np.float32))
            return xp.einsum("btm,t->bm", X, dm) / (float(self.dm.sum()) + 1e-6)
        return X

    def _gauss_in_dist(self, reg, fp):
        """gauss_in yoğunluk skoru için: en yakın sınıf-koşullu ortalamaya paylaşımlı-
        kovaryans Mahalanobis mesafesi (min over class). Lee 2018 OOD dedektörü."""
        Cinv = reg["gin_Cinv"]; means = reg["gin_mu"]
        best = None
        for li in range(means.shape[0]):
            d = self._mahal(fp, means[li:li + 1], Cinv)
            best = d if best is None else xp.minimum(best, d)
        return best

    @staticmethod
    def _auc(pos, neg):
        """ROC-AUC (rank). pos = bilinen skorları, neg = bilinmeyen skorları (numpy)."""
        pos = np.asarray(pos, dtype=np.float64); neg = np.asarray(neg, dtype=np.float64)
        allv = np.concatenate([pos, neg]); order = allv.argsort(kind="mergesort")
        ranks = np.empty(len(allv), dtype=np.float64); ranks[order] = np.arange(1, len(allv) + 1)
        _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
        csum = np.cumsum(counts); starts = csum - counts
        avg = (starts + csum + 1) / 2.0; ranks = avg[inv]
        n_pos = len(pos); rsum = ranks[:n_pos].sum()
        return float((rsum - n_pos * (n_pos + 1) / 2.0) / (n_pos * len(neg)))

    def _hybrid_auc_weights(self, reg, Xin, y_local):
        """Bölge-içi leave-one-class-out AUC proxy. Yalnız kendi veri → izolasyon korunur."""
        Xn = Xin / (xp.linalg.norm(Xin, axis=1, keepdims=True) + 1e-6)
        sim = Xn @ reg["in_cent"].T
        resid = self._bottleneck_resid(Xin, reg["bi_mu"], reg["bi_P"])
        in_scores = to_np(sim.max(1))
        bn_scores = to_np(-resid)
        auc_in, auc_bn = [], []
        for li in range(len(reg["classes"])):
            m = (y_local == li); kn = to_np(m); un = ~kn
            if not kn.any() or not un.any():
                continue
            auc_in.append(self._auc(in_scores[kn], in_scores[un]))
            auc_bn.append(self._auc(bn_scores[kn], bn_scores[un]))
        return (float(np.mean(auc_in)) if auc_in else 0.5,
                float(np.mean(auc_bn)) if auc_bn else 0.5)

    def _hybrid_scores(self, reg, Xin):
        """Bir girdi seti için z_in ve z_bn skorlarını döndür (numpy).
        Zamansal girdi düzleştirilir (in_cent düzleştirilmiş girdi-uzayında tanımlı)."""
        Xin = xp.asarray(Xin, dtype=F)
        Xin_flat = Xin.reshape(len(Xin), -1)
        Xn = Xin_flat / (xp.linalg.norm(Xin_flat, axis=1, keepdims=True) + 1e-6)
        sim = Xn @ reg["in_cent"].T
        z_in = to_np((sim.max(1) - reg["in_mu"]) / reg["in_sd"])
        resid = self._bottleneck_resid(Xin_flat, reg["bi_mu"], reg["bi_P"])
        z_bn = to_np(-(resid - reg["bi_rmu"]) / reg["bi_rsd"])
        return z_in, z_bn

    def _select_alpha_adaptive(self, reg, alphas=None):
        """Cross-region pseudo-negatiflerle bölge-başı α seç (3.5 devam).
        Pozitif = bölgenin kendi verisi; negatif = diğer bölgelerin _Xtr'si.
        Salt-okunur kalibrasyon → izolasyon korunur."""
        alphas = np.asarray(alphas if alphas is not None else np.linspace(0.0, 1.0, 21), dtype=np.float64)
        pos = reg.get("_Xtr")
        negs = [r.get("_Xtr") for r in self.regions if r is not reg and r.get("_Xtr") is not None]
        if pos is None or len(negs) == 0:
            return float(self.ALPHA)
        z_in_pos, z_bn_pos = self._hybrid_scores(reg, pos)
        z_in_neg = np.concatenate([self._hybrid_scores(reg, n)[0] for n in negs])
        z_bn_neg = np.concatenate([self._hybrid_scores(reg, n)[1] for n in negs])
        best_a, best_auc = float(self.ALPHA), -1.0
        for a in alphas:
            s_pos = a * z_in_pos + (1.0 - a) * z_bn_pos
            s_neg = a * z_in_neg + (1.0 - a) * z_bn_neg
            auc = self._auc(s_pos, s_neg)
            if auc > best_auc:
                best_auc = auc; best_a = float(a)
        return best_a

    # -------------------------------------------------- darboğaz-novelty (PCA)
    @staticmethod
    def _fit_bottleneck(Z, d):
        """Z (B, D) → merkez mu + top-d ana bileşen P (D, d). Bölgenin kendi verisi
        d-boyutlu alt-uzayda yaşar; dağılım-dışı girdinin bu alt-uzay DIŞINDA enerjisi
        (artık) yüksek olur = novelty. GERÇEK darboğaz: d << D (recon'da yoktu)."""
        Zn = to_np(Z).astype(np.float64)
        mu = Zn.mean(0)
        Zc = Zn - mu
        d = int(min(d, Zc.shape[1], max(1, Zc.shape[0] - 1)))
        _, _, Vt = np.linalg.svd(Zc, full_matrices=False)   # ekonomik SVD
        P = Vt[:d].T                                   # (D, d) ana bileşenler
        resid = Zc - (Zc @ P) @ P.T
        err = np.sqrt((resid ** 2).sum(1))
        return (xp.asarray(mu, dtype=F), xp.asarray(P, dtype=F),
                float(err.mean()), float(err.std() + 1e-6))

    @staticmethod
    def _bottleneck_resid(Z, mu, P):
        """Novelty artığı: alt-uzay DIŞINDAKİ enerji ||(z-mu) - (z-mu)PPt||."""
        Zc = Z - mu
        proj = (Zc @ P) @ P.T
        return xp.sqrt(((Zc - proj) ** 2).sum(1))

    # ------------------------------------------------------------- eğitim
    def train_region(self, r, X, y, epochs=3, batch=100, read_epochs=6):
        reg = self.regions[r]
        start = reg["start"]
        cls = reg["classes"]
        self._freeze_old_momentum(start)
        frz_ln = start > 0                          # bölge-0 sonrası LN sabit
        remap = {c: i for i, c in enumerate(cls)}
        y_local = np.array([remap[int(v)] for v in y], dtype=np.int64)
        X = xp.asarray(X, dtype=F)

        # (1) gizli SSM: kesin-gradyan, yalnız bu bölgenin kanalları (n_frozen=start)
        tgt10 = onehot(np.asarray(y), self.n_out)
        for ep in range(epochs):
            order = self.rng.permutation(len(X))
            for i in range(0, len(order), batch):
                idx = order[i:i + batch]
                self.net.run(X[idx], tgt10[idx], self.dm, head_id=0, learn=True,
                             n_frozen=start, freeze_ln=frz_ln)

        # (2) bölge-özel okuyucu: CE + Adam, yalnız reg["Wo"]
        tgt_local = xp.asarray(onehot(y_local, len(cls)), dtype=F)
        for ep in range(read_epochs):
            order = self.rng.permutation(len(X))
            for i in range(0, len(order), batch):
                idx = order[i:i + batch]
                fb = self._region_features(reg, X[idx])
                logits = fb @ reg["Wo"].T
                p = xp.exp(logits - logits.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                g = (p - tgt_local[idx]).T @ fb / F(len(idx))
                self._adam_read(reg, g.astype(F))

        # (3) routing kalibrasyonu: öznitelik-NCM (z) + GİRDİ-prototip (headline)
        fr = self._region_features(reg, X)
        cent = xp.zeros((len(cls), reg["size"]), dtype=F)
        for li in range(len(cls)):
            m = (y_local == li)
            if m.any():
                cent[li] = fr[xp.asarray(m)].mean(0)
        cent /= (xp.linalg.norm(cent, axis=1, keepdims=True) + 1e-6)
        reg["cent"] = cent.astype(F)
        frn = fr / (xp.linalg.norm(fr, axis=1, keepdims=True) + 1e-6)
        own = (frn @ reg["cent"].T).max(1)
        reg["s_mu"] = float(to_np(own.mean())); reg["s_sd"] = float(to_np(own.std()) + 1e-6)
        # girdi-uzayı prototipi: spatiotemporal düzleştir (timing korunur)
        Xin = X.reshape(len(X), -1) if X.ndim == 3 else X
        ic = xp.zeros((len(cls), Xin.shape[1]), dtype=F)
        for li in range(len(cls)):
            m = (y_local == li)
            if m.any():
                ic[li] = Xin[xp.asarray(m)].mean(0)
        ic /= (xp.linalg.norm(ic, axis=1, keepdims=True) + 1e-6)
        reg["in_cent"] = ic.astype(F)
        # HİBRİT (4.1): input_ncm max-kosinüsünün kendi-veri z-norm istatistiği (bneck_in
        # ile aynı ölçeğe taşımak için; yalnız kendi veri → izolasyon korunur)
        Xn_own = Xin / (xp.linalg.norm(Xin, axis=1, keepdims=True) + 1e-6)
        oic = (Xn_own @ reg["in_cent"].T).max(1)
        reg["in_mu"] = float(to_np(oic.mean())); reg["in_sd"] = float(to_np(oic.std()) + 1e-6)
        # SSM-dinamiği routing kalibrasyonu (temporal_ncm): zaman-binli yörünge NCM
        ft = self._traj_feat(reg, X)
        ct = xp.zeros((len(cls), ft.shape[1]), dtype=F)
        for li in range(len(cls)):
            m = (y_local == li)
            if m.any():
                ct[li] = ft[xp.asarray(m)].mean(0)
        ct /= (xp.linalg.norm(ct, axis=1, keepdims=True) + 1e-6)
        reg["cent_t"] = ct.astype(F)
        ftn = ft / (xp.linalg.norm(ft, axis=1, keepdims=True) + 1e-6)
        ot = (ftn @ reg["cent_t"].T).max(1)
        reg["st_mu"] = float(to_np(ot.mean())); reg["st_sd"] = float(to_np(ot.std()) + 1e-6)
        # ÜRETİCİ familiarite (router "recon", darboğazsız): bölge DURUMUNDAN girdiyi kur
        fr_np = to_np(fr); Xin_np = to_np(Xin)
        D, *_ = np.linalg.lstsq(fr_np, Xin_np, rcond=None)    # (size, n_in)
        reg["dec"] = xp.asarray(D, dtype=F)
        rec = fr @ reg["dec"]
        err = xp.sqrt(((rec - Xin) ** 2).sum(1))
        reg["r_mu"] = float(to_np(err.mean())); reg["r_sd"] = float(to_np(err.std()) + 1e-6)
        # DARBOĞAZ-novelty (D1'in işaret ettiği mimari eklenti): recon'un darboğazı
        # YOKTU; burada d<<D PCA alt-uzayı ⇒ dağılım-dışı = yüksek artık.
        # (a) SSM-öznitelik uzayı (dinamik trajektöri ft)  (b) girdi uzayı (Xin)
        reg["bz_mu"], reg["bz_P"], reg["bz_rmu"], reg["bz_rsd"] = self._fit_bottleneck(ft, self.D_BNECK)
        reg["bi_mu"], reg["bi_P"], reg["bi_rmu"], reg["bi_rsd"] = self._fit_bottleneck(Xin, self.D_BNECK)
        # Görev 4 · bneck_h: son-blok SÜREKLİ membran PCA-darboğaz novelty (yalnız kendi-veri)
        hm = self._membrane_feat(reg, X)
        reg["bh_mu"], reg["bh_P"], reg["bh_rmu"], reg["bh_rsd"] = self._fit_bottleneck(hm, self.D_BNECK)
        # HİBRİT-AĞIRLIKLANDIRMA (3.5b): bölge-içi leave-one-class-out AUC proxy.
        w_in_auc, w_bn_auc = self._hybrid_auc_weights(reg, Xin, y_local)
        s = w_in_auc + w_bn_auc
        reg["w_in"] = float(w_in_auc / s if s > 0 else 0.5)
        reg["w_bn"] = float(w_bn_auc / s if s > 0 else 0.5)
        reg["alpha"] = float(self.ALPHA)
        # PREDICTIVE-CODING (durumu ÜRET): bölge durumundan bir-sonraki girdi-adımını tahmin
        # eden lineer W (yalnız kendi veri). Yalnız zamansal (X.ndim==3) girdide anlamlı.
        if X.ndim == 3 and X.shape[1] > 1:
            S = self._state_traj(reg, X)            # (T,B,sz)
            Tn = S.shape[0]
            A = xp.concatenate([S[t] for t in range(Tn - 1)], axis=0)          # durum[t]
            An = to_np(A)
            # (l2) durum[t] → ham girdi[t+1]
            Bt = xp.concatenate([X[:, t + 1, :] for t in range(Tn - 1)], axis=0)
            Wpc, *_ = np.linalg.lstsq(An, to_np(Bt), rcond=None)
            reg["pc_W"] = xp.asarray(Wpc, dtype=F)
            # (R1/bce) durum[t] → SPIKE deseni[t+1] (ikili hedef; lineer prob → sigmoid+BCE)
            Bb = xp.concatenate([(X[:, t + 1, :] > 0).astype(F) for t in range(Tn - 1)], axis=0)
            Wpb, *_ = np.linalg.lstsq(An, to_np(Bb), rcond=None)
            reg["pc_Wb"] = xp.asarray(Wpb, dtype=F)
            # (R2/state) durum[t] → durum[t+1] (öz-çıktı; SSM'in kendi temsili)
            Bs = xp.concatenate([S[t + 1] for t in range(Tn - 1)], axis=0)
            Wps, *_ = np.linalg.lstsq(An, to_np(Bs), rcond=None)
            reg["pc_Ws"] = xp.asarray(Wps, dtype=F)
            # (R2/k) durum[t] → ham girdi[t+K] (çok-adım ileri)
            K = self.PC_K
            if Tn - K >= 1:
                Ak = xp.concatenate([S[t] for t in range(Tn - K)], axis=0)
                Bk = xp.concatenate([X[:, t + K, :] for t in range(Tn - K)], axis=0)
                Wpk, *_ = np.linalg.lstsq(to_np(Ak), to_np(Bk), rcond=None)
                reg["pc_Wk"] = xp.asarray(Wpk, dtype=F)
            # her varyantın kendi-veri hata istatistiği (z-norm için; izolasyon korunur)
            for rt in self._PC_SPEC:
                _, wk, muk, sdk = self._PC_SPEC[rt]
                if reg.get(wk) is None:
                    continue
                pe = self._pc_error(reg, X, mode=self._PC_SPEC[rt][0])
                reg[muk] = float(to_np(pe.mean())); reg[sdk] = float(to_np(pe.std()) + 1e-6)
        # MAHALANOBIS yoğunluk (SSM-öznitelik ft, timing-korur; yalnız kendi veri istatistiği)
        mu_t = ft.mean(0); Fc = ft - mu_t
        C = (Fc.T @ Fc) / F(len(ft)) + F(1e-2) * xp.eye(ft.shape[1], dtype=F)
        reg["mh_mu"] = mu_t.astype(F); reg["mh_Cinv"] = xp.linalg.inv(C).astype(F)
        dmh = self._mahal(ft, reg["mh_mu"], reg["mh_Cinv"])
        reg["mh_rmu"] = float(to_np(dmh.mean())); reg["mh_rsd"] = float(to_np(dmh.std()) + 1e-6)
        # GAUSS_IN (Faz 1 dürüst-artık kapatma): sınıf-koşullu TAM-kovaryans Gaussian yoğunluk
        # (Lee 2018 Mahalanobis OOD dedektörü) — zaman-havuzlu DONDURULMUŞ girdi-özniteliği
        # üstünde. input_ncm'in basit kosinüs-NCM'inin VE bneck_in'in düşük-rank PCA-artığının
        # ötesinde GERÇEK per-bölge yoğunluk. Paylaşımlı-kovaryans + shrink; yalnız kendi-veri.
        fp = self._pool_feat(X)                                   # (B, nin)
        gmeans = xp.zeros((len(cls), fp.shape[1]), dtype=F)
        scat = xp.zeros((fp.shape[1], fp.shape[1]), dtype=F)
        for li in range(len(cls)):
            m = (y_local == li)
            if m.any():
                fm = fp[xp.asarray(m)]; mu = fm.mean(0); gmeans[li] = mu
                d = fm - mu; scat += d.T @ d
        Cg = scat / F(max(len(fp), 1)) + F(1e-2) * xp.eye(fp.shape[1], dtype=F)
        reg["gin_mu"] = gmeans; reg["gin_Cinv"] = xp.linalg.inv(Cg).astype(F)
        dgi = self._gauss_in_dist(reg, fp)
        reg["gin_rmu"] = float(to_np(dgi.mean())); reg["gin_rsd"] = float(to_np(dgi.std()) + 1e-6)
        # kendi veriyi sakla (cross-region pseudo-negatifler + arena-adaptive α için)
        reg["_Xtr"] = X.copy()
        # ARENA-ADAPTİF α (3.5 devam): cross-region pseudo-negatiflerle bölge-başı α seç
        reg["alpha"] = float(self.ALPHA)
        reg["alpha_adaptive"] = self._select_alpha_adaptive(reg)

    # ------------------------------------------------------------- çıkarım
    ROUTERS = ("input_ncm", "bneck_in", "hybrid", "hybrid_max", "hybrid_wauc", "hybrid_alpha", "hybrid_adaptive", "bneck_z", "bneck_h", "pc", "pc_bce", "pc_state", "pc_k", "mahal", "gauss_in", "recon", "temporal_ncm", "ncm_z", "msp", "energy")
    ALPHA = 0.5

    def predict(self, X, batch=500, router="input_ncm"):
        X = xp.asarray(X, dtype=F)
        preds = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), batch):
            xb = X[i:i + batch]
            best = xp.full(len(xb), -1e30, dtype=F)
            best_cls = xp.zeros(len(xb), dtype=xp.int64)
            if router == "input_ncm":
                xin = xb.reshape(len(xb), -1) if xb.ndim == 3 else xb
                xn = xin / (xp.linalg.norm(xin, axis=1, keepdims=True) + 1e-6)
                for reg in self.regions:
                    sim = xn @ reg["in_cent"].T
                    loc = sim.argmax(1); sc = sim.max(1)
                    take = sc > best; best = xp.where(take, sc, best)
                    cls_arr = xp.asarray(reg["classes"], dtype=xp.int64)
                    best_cls = xp.where(take, cls_arr[loc], best_cls)
                preds[i:i + len(xb)] = to_np(best_cls); continue
            if router in ("hybrid", "hybrid_max", "hybrid_wauc", "hybrid_alpha", "hybrid_adaptive"):
                # ARENA-ADAPTİF (4.1): z(input_ncm kosinüs) + z(bneck_in -artık).
                # Her iki terim kendi-veri z-normalize → arenayı bilmeden ikisinin de ayırt
                # ettiği eksende yüksek skor. Sınıf in_cent'ten. Yalnız kendi-veri → izolasyon.
                # mode='max' (3.5): reddetme-odaklı max birleştirme.
                # mode='wauc' (3.5): bölge-içi AUC proxy'sinden öğrenilmiş ağırlıklar.
                # mode='alpha' (3.5): alpha*z_in + (1-alpha)*z_bn.
                # mode='adaptive' (3.5 devam): cross-region pseudo-negatiflerle seçilmiş α.
                xin = xb.reshape(len(xb), -1) if xb.ndim == 3 else xb
                xn = xin / (xp.linalg.norm(xin, axis=1, keepdims=True) + 1e-6)
                if router == "hybrid_max":
                    mode = "max"
                elif router == "hybrid_wauc":
                    mode = "wauc"
                elif router == "hybrid_alpha":
                    mode = "alpha"
                elif router == "hybrid_adaptive":
                    mode = "adaptive"
                else:
                    mode = "sum"
                for reg in self.regions:
                    sim = xn @ reg["in_cent"].T
                    z_in = (sim.max(1) - reg["in_mu"]) / reg["in_sd"]
                    resid = self._bottleneck_resid(xin, reg["bi_mu"], reg["bi_P"])
                    z_bn = -(resid - reg["bi_rmu"]) / reg["bi_rsd"]
                    if mode == "sum":
                        score = z_in + z_bn
                    elif mode == "max":
                        score = xp.maximum(z_in, z_bn)
                    elif mode == "wauc":
                        w_in = F(reg.get("w_in", 0.5)); w_bn = F(reg.get("w_bn", 0.5))
                        score = w_in * z_in + w_bn * z_bn
                    elif mode == "alpha":
                        a = F(reg.get("alpha", 0.5))
                        score = a * z_in + (F(1.0) - a) * z_bn
                    elif mode == "adaptive":
                        a = F(reg.get("alpha_adaptive", reg.get("alpha", 0.5)))
                        score = a * z_in + (F(1.0) - a) * z_bn
                    else:
                        raise ValueError(mode)
                    loc = sim.argmax(1)
                    take = score > best; best = xp.where(take, score, best)
                    cls_arr = xp.asarray(reg["classes"], dtype=xp.int64)
                    best_cls = xp.where(take, cls_arr[loc], best_cls)
                preds[i:i + len(xb)] = to_np(best_cls); continue
            if router in ("bneck_in", "bneck_z", "bneck_h"):
                # DARBOĞAZ-novelty routing: bölgeyi PCA alt-uzay ARTIĞI (novelty) seçer;
                # bölge-İÇİ sınıf in_cent ile → routing sinyalini sınıf-ayrımından izole eder.
                xin = xb.reshape(len(xb), -1) if xb.ndim == 3 else xb
                xn = xin / (xp.linalg.norm(xin, axis=1, keepdims=True) + 1e-6)
                for reg in self.regions:
                    if router == "bneck_in":
                        resid = self._bottleneck_resid(xin, reg["bi_mu"], reg["bi_P"])
                        score = -(resid - reg["bi_rmu"]) / reg["bi_rsd"]
                    elif router == "bneck_h":
                        hm = self._membrane_feat(reg, xb)
                        resid = self._bottleneck_resid(hm, reg["bh_mu"], reg["bh_P"])
                        score = -(resid - reg["bh_rmu"]) / reg["bh_rsd"]
                    else:
                        ft = self._traj_feat(reg, xb)
                        resid = self._bottleneck_resid(ft, reg["bz_mu"], reg["bz_P"])
                        score = -(resid - reg["bz_rmu"]) / reg["bz_rsd"]
                    loc = (xn @ reg["in_cent"].T).argmax(1)
                    take = score > best; best = xp.where(take, score, best)
                    cls_arr = xp.asarray(reg["classes"], dtype=xp.int64)
                    best_cls = xp.where(take, cls_arr[loc], best_cls)
                preds[i:i + len(xb)] = to_np(best_cls); continue
            if router in self._PC_SPEC or router in ("mahal", "gauss_in"):
                # DİNAMİK/yoğunluk-tabanlı routing adayları; bölge-içi sınıf in_cent ile izole edilir.
                xin = xb.reshape(len(xb), -1) if xb.ndim == 3 else xb
                xn = xin / (xp.linalg.norm(xin, axis=1, keepdims=True) + 1e-6)
                for reg in self.regions:
                    if router in self._PC_SPEC:
                        score = self._pc_score(reg, xb, router)
                    elif router == "gauss_in":
                        dgi = self._gauss_in_dist(reg, self._pool_feat(xb))
                        score = -(dgi - reg["gin_rmu"]) / reg["gin_rsd"]
                    else:
                        ft = self._traj_feat(reg, xb)
                        dmh = self._mahal(ft, reg["mh_mu"], reg["mh_Cinv"])
                        score = -(dmh - reg["mh_rmu"]) / reg["mh_rsd"]
                    loc = (xn @ reg["in_cent"].T).argmax(1)
                    take = score > best; best = xp.where(take, score, best)
                    cls_arr = xp.asarray(reg["classes"], dtype=xp.int64)
                    best_cls = xp.where(take, cls_arr[loc], best_cls)
                preds[i:i + len(xb)] = to_np(best_cls); continue
            if router == "recon":
                xin = xb.reshape(len(xb), -1) if xb.ndim == 3 else xb
                for reg in self.regions:
                    fr = self._region_features(reg, xb)
                    rec = fr @ reg["dec"]
                    err = xp.sqrt(((rec - xin) ** 2).sum(1))
                    score = -(err - reg["r_mu"]) / reg["r_sd"]
                    loc = (fr @ reg["Wo"].T).argmax(1)
                    take = score > best; best = xp.where(take, score, best)
                    cls_arr = xp.asarray(reg["classes"], dtype=xp.int64)
                    best_cls = xp.where(take, cls_arr[loc], best_cls)
                preds[i:i + len(xb)] = to_np(best_cls); continue
            if router in ("msp", "energy"):
                # H1c (geliştirme turu): standart açık-küme baseline'ları (Hendrycks'17 MSP,
                # Liu'20 energy-score) — MNIST/RegionSNN kıyasının (Görev 2, BENCHMARKS.md)
                # RegionSSM/DVS-SHD karşılığı. Bölge-başı Wo-logit softmax/logsumexp.
                for reg in self.regions:
                    fr = self._region_features(reg, xb)
                    logits = fr @ reg["Wo"].T
                    score = self._msp_energy_score(logits, router)
                    loc = logits.argmax(1)
                    take = score > best; best = xp.where(take, score, best)
                    cls_arr = xp.asarray(reg["classes"], dtype=xp.int64)
                    best_cls = xp.where(take, cls_arr[loc], best_cls)
                preds[i:i + len(xb)] = to_np(best_cls); continue
            if router == "temporal_ncm":
                for reg in self.regions:
                    ft = self._traj_feat(reg, xb)
                    ftn = ft / (xp.linalg.norm(ft, axis=1, keepdims=True) + 1e-6)
                    sim = ftn @ reg["cent_t"].T
                    loc = sim.argmax(1)
                    sc = (sim.max(1) - reg["st_mu"]) / reg["st_sd"]
                    take = sc > best; best = xp.where(take, sc, best)
                    cls_arr = xp.asarray(reg["classes"], dtype=xp.int64)
                    best_cls = xp.where(take, cls_arr[loc], best_cls)
                preds[i:i + len(xb)] = to_np(best_cls); continue
            S = self.net.features(xb, self.dm)
            for reg in self.regions:
                st, sz = reg["start"], reg["size"]
                fr = S[:, st:st + sz]
                frn = fr / (xp.linalg.norm(fr, axis=1, keepdims=True) + 1e-6)
                sim = frn @ reg["cent"].T
                loc = sim.argmax(1)
                sc = (sim.max(1) - reg["s_mu"]) / reg["s_sd"]
                take = sc > best; best = xp.where(take, sc, best)
                cls_arr = xp.asarray(reg["classes"], dtype=xp.int64)
                best_cls = xp.where(take, cls_arr[loc], best_cls)
            preds[i:i + len(xb)] = to_np(best_cls)
        return preds

    def accuracy(self, X, y, batch=500, router="input_ncm"):
        pred = self.predict(X, batch=batch, router=router)
        return float(np.mean(pred == np.asarray(y, dtype=np.int64)))

    def familiarity(self, X, batch=500, router="input_ncm"):
        """Per-örnek GLOBAL max-familiarite skoru — açık-küme novelty AUC için.
        input_ncm: max kosinüs; bneck_in: max -(girdi-artık_z); bneck_z: max -(SSM-artık_z)."""
        X = xp.asarray(X, dtype=F)
        out = np.empty(len(X), dtype=np.float64)
        for i in range(0, len(X), batch):
            xb = X[i:i + batch]
            best = xp.full(len(xb), -1e30, dtype=F)
            xin = xb.reshape(len(xb), -1) if xb.ndim == 3 else xb
            xn = xin / (xp.linalg.norm(xin, axis=1, keepdims=True) + 1e-6)
            for reg in self.regions:
                if router == "input_ncm":
                    sc = (xn @ reg["in_cent"].T).max(1)
                elif router == "bneck_in":
                    sc = -(self._bottleneck_resid(xin, reg["bi_mu"], reg["bi_P"]) - reg["bi_rmu"]) / reg["bi_rsd"]
                elif router == "bneck_z":
                    ft = self._traj_feat(reg, xb)
                    sc = -(self._bottleneck_resid(ft, reg["bz_mu"], reg["bz_P"]) - reg["bz_rmu"]) / reg["bz_rsd"]
                elif router == "bneck_h":
                    hm = self._membrane_feat(reg, xb)
                    sc = -(self._bottleneck_resid(hm, reg["bh_mu"], reg["bh_P"]) - reg["bh_rmu"]) / reg["bh_rsd"]
                elif router in ("hybrid", "hybrid_max", "hybrid_wauc", "hybrid_alpha", "hybrid_adaptive"):
                    z_in = ((xn @ reg["in_cent"].T).max(1) - reg["in_mu"]) / reg["in_sd"]
                    z_bn = -(self._bottleneck_resid(xin, reg["bi_mu"], reg["bi_P"]) - reg["bi_rmu"]) / reg["bi_rsd"]
                    if router == "hybrid_max":
                        sc = xp.maximum(z_in, z_bn)
                    elif router == "hybrid_wauc":
                        w_in = F(reg.get("w_in", 0.5)); w_bn = F(reg.get("w_bn", 0.5))
                        sc = w_in * z_in + w_bn * z_bn
                    elif router == "hybrid_alpha":
                        a = F(reg.get("alpha", 0.5))
                        sc = a * z_in + (F(1.0) - a) * z_bn
                    elif router == "hybrid_adaptive":
                        a = F(reg.get("alpha_adaptive", reg.get("alpha", 0.5)))
                        sc = a * z_in + (F(1.0) - a) * z_bn
                    else:
                        sc = z_in + z_bn
                elif router in self._PC_SPEC:
                    sc = self._pc_score(reg, xb, router)
                elif router == "gauss_in":
                    dgi = self._gauss_in_dist(reg, self._pool_feat(xb))
                    sc = -(dgi - reg["gin_rmu"]) / reg["gin_rsd"]
                elif router == "mahal":
                    ft = self._traj_feat(reg, xb)
                    sc = -(self._mahal(ft, reg["mh_mu"], reg["mh_Cinv"]) - reg["mh_rmu"]) / reg["mh_rsd"]
                elif router in ("msp", "energy"):
                    fr = self._region_features(reg, xb)
                    sc = self._msp_energy_score(fr @ reg["Wo"].T, router)
                else:
                    raise ValueError(router)
                best = xp.maximum(best, sc)
            out[i:i + len(xb)] = to_np(best)
        return out

    def pc_raw_error(self, X, router="pc", batch=500):
        """TEŞHİS: her örneğin en-iyi-eşleşen bölgeye HAM (z-norm'suz) pc tahmin-hatası
        = min_bölge _pc_error. pc çalışıyorsa bilinen<bilinmeyen (E2-SSM-c 0.4237 vs foreign
        gerçek-veri karşılığı). z-norm'suz → arenalar-arası ölçek de kıyaslanabilir."""
        mode, wk, _, _ = self._PC_SPEC[router]
        X = xp.asarray(X, dtype=F)
        out = np.full(len(X), np.nan, dtype=np.float64)
        for i in range(0, len(X), batch):
            xb = X[i:i + batch]
            best = xp.full(len(xb), F(1e30), dtype=F)
            any_reg = False
            for reg in self.regions:
                if reg.get(wk) is None:
                    continue
                any_reg = True
                best = xp.minimum(best, self._pc_error(reg, xb, mode=mode))
            if any_reg:
                out[i:i + len(xb)] = to_np(best)
        return out

    # ------------------------------------------------------- sertifika kancası
    def snapshot_regions_upto(self, r):
        start_r = self.regions[r]["start"] if r < len(self.regions) else self.net.n
        def _snap(blk):
            d = dict(W_in=to_np(blk["W_in"][:, :start_r]).copy(),
                     rho=to_np(blk["rho"][:start_r]).copy(),
                     ln_g=to_np(blk["ln_g"]).copy(), ln_b=to_np(blk["ln_b"]).copy())
            if self.net.sel_dt:                 # seçici-Δ param'ları da sertifikaya girsin
                d["W_dt"] = to_np(blk["W_dt"][:, :start_r]).copy()
                d["b_dt"] = to_np(blk["b_dt"][:start_r]).copy()
            return d
        blocks = [_snap(blk) for blk in self.net.blocks]
        return dict(blocks=blocks,
                    readouts=[to_np(reg["Wo"]).copy() for reg in self.regions[:r]])
