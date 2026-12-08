"""
region_snn.py — Bölge-izole okuyucu + denetimsiz routing (replay'SİZ sürekli öğrenme).

aura-mind dersi (E2): sürekli öğrenmeyi replay tamponuyla değil, YAPISAL izolasyonla
çöz. Her görev kendi izole nöron bölgesine + kendi okuyucusuna yazılır; eski bölgelere
BİT-DÜZEYİNDE dokunulmaz (bkz. test_locality_certificate.py). Test anında görev etiketi
YOK → girdi tüm bölgelere düşer, en GÜVENLİ yanıt veren bölge kazanır (competitive
routing; aura-mind cortex.py rekabetçi-yönlendirme analoğu).

Mevcut grow_er'e karşı fark:
  - Replay tamponu YOK  → replay↔büyüme çelişkisi (BENCHMARKS B1 bulgusu) hiç doğmaz.
  - Head girişimi YOK   → her bölgenin AYRI okuyucusu; tek-head çöküşü (0.180) ortadan
                          kalkar. Bir bölge eğitilirken eskilerin okuyucusuna dokunulmaz.

Dürüstlük (M6): buradaki hiçbir sayı bu dosyada yok — ölçüm run_region_il.py'de.
Bu sınıf yalnız mekanizmadır. Öğrenme kuralı DEĞİŞMEZ: gizli katman aynı iki-geçişli
e-prop ile öğrenir (ScaledSNN.run); yenilik yalnız OKUYUCU izolasyonu + routing'dir.
"""

import numpy as np

from snn_scaled import ScaledSNN, _quiet_matmul, latency_encode, onehot

F = np.float32


def _decision_mask(T):
    dm = np.zeros(T, dtype=np.float64)
    dm[T // 2:] = 1.0
    return dm


class RegionSNN:
    """Bölgesel yapısal-izolasyonlu sürekli öğrenici (replay'siz).

    Gizli substrat = tek ScaledSNN (paylaşılan nöron havuzu). Her görev bir BÖLGE:
    ardışık nöron aralığı [start, start+size) + o bölgeye özel okuyucu Wo_r ki YALNIZ
    kendi bölgesinin nöron sütunlarını okur ve yalnız kendi sınıflarını üretir.
    """

    def __init__(self, n_in, n_out, capacity, seed=0, lr=5e-3,
                 w_in_gain=5.0, read_lr=5e-2, t_steps=20):
        self.net = ScaledSNN(n_in, n_out, capacity, n_heads=1, seed=seed,
                             lr=lr, w_in_gain=w_in_gain)
        self.n_in, self.n_out, self.cap = n_in, n_out, capacity
        self.read_lr = read_lr
        self.T = t_steps
        self.dm = _decision_mask(t_steps)
        self.regions = []   # her biri: dict(start,size,classes,Wo,mWo,vWo,tWo)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ yapı
    def grow_region(self, classes, k):
        """Yeni görev için izole bölge doğur (eskiler donuk kalır, n_frozen=start)."""
        start = self.net.n
        self.net.grow(k, n_frozen=start)          # eski nöronlar yeni giriş almaz
        size = self.net.n - start                  # kapasite doluysa < k olabilir
        Wo = np.zeros((len(classes), max(size, 1)), dtype=F)
        reg = dict(start=start, size=size, classes=list(classes),
                   Wo=Wo, mWo=np.zeros_like(Wo), vWo=np.zeros_like(Wo), tWo=0,
                   e_mu=0.0, e_sd=1.0,   # kendi-veri aktivasyon-enerjisi
                   cent=None, s_mu=0.0, s_sd=1.0,  # oznitelik-NCM + routing z-istat
                   in_cent=None,                   # sinif-basi GIRDI prototipi (routing)
                   bi_mu=None, bi_P=None, bi_rmu=0.0, bi_rsd=1.0,  # girdi darbogaz-novelty
                   bi_csd=None, bi_mmu=0.0, bi_msd=1.0)  # alt-uzay-içi (Mahalanobis) istat.
        self.regions.append(reg)
        return len(self.regions) - 1

    # --------------------------------------------------------------- okuyucu
    def _adam_read(self, reg, g):
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        reg["tWo"] += 1
        reg["mWo"][:] = b1 * reg["mWo"] + (1 - b1) * g
        reg["vWo"][:] = b2 * reg["vWo"] + (1 - b2) * (g * g)
        t = reg["tWo"]
        reg["Wo"] -= F(self.read_lr) * (reg["mWo"] / (1 - b1 ** t)) / (
            np.sqrt(reg["vWo"] / (1 - b2 ** t)) + e)

    @_quiet_matmul
    def _region_features(self, reg, X):
        """Bölgenin KENDİ nöron sütunlarındaki latent öznitelik (B, size)."""
        sp = latency_encode(X, self.T)
        f = self.net.features(sp, self.dm)          # (B, n_total)
        s, sz = reg["start"], reg["size"]
        return f[:, s:s + sz]

    # ------------------------------------------------------------- eğitim
    @_quiet_matmul
    def train_region(self, r, X, y, epochs=3, batch=100, read_epochs=6):
        """Bölge r'yi eğit: (1) gizli e-prop (n_frozen=start → yalnız bu bölge),
        (2) bölge-özel okuyucu CE (yalnız kendi sütunları). Eski bölgelere DOKUNMAZ."""
        reg = self.regions[r]
        start = reg["start"]
        cls = reg["classes"]
        # BİT-İZOLASYON DÜZELTMESİ: donmuş satırların gradyanı 0 olsa bile Adam
        # momentum'u (mW/vW) ÖNCEKİ bölgeden taşınıp donuk ağırlıkları itebilir.
        # Yeni bölgeye başlamadan eski satırların moment'lerini sıfırla → g=0 & m=v=0
        # ⇒ Adam adımı tam 0 ⇒ eski gizli katman BİT-AYNI kalır (sertifika geçer).
        if start > 0:
            self.net.mW[:start] = 0.0
            self.net.vW[:start] = 0.0
        # yerel etiket (0..len(cls)-1)
        remap = {c: i for i, c in enumerate(cls)}
        y_local = np.array([remap[int(v)] for v in y], dtype=np.int64)

        # --- (1) gizli katman: iki-geçişli e-prop, yalnız bu bölgenin nöronları ---
        tgt10 = onehot(y, self.n_out)               # head[0]'a 10-yollu öğretim sinyali
        for ep in range(epochs):
            order = self.rng.permutation(len(X))
            for i in range(0, len(order), batch):
                xb = X[order[i:i + batch]]
                tb = tgt10[order[i:i + batch]]
                sp = latency_encode(xb, self.T)
                self.net.run(sp, tb, self.dm, head_id=0, learn=True,
                             n_frozen=start, loss="ce")

        # --- (2) bölge-özel okuyucu: CE + Adam, YALNIZ reg["Wo"] güncellenir ---
        tgt_local = onehot(y_local, len(cls))
        for ep in range(read_epochs):
            order = self.rng.permutation(len(X))
            for i in range(0, len(order), batch):
                xb = X[order[i:i + batch]]
                fb = self._region_features(reg, xb)          # (b, size)
                logits = fb @ reg["Wo"].T
                p = np.exp(logits - logits.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                g = (p - tgt_local[order[i:i + batch]]).T @ fb / F(len(xb))
                self._adam_read(reg, g.astype(F))

        # --- (3) routing+sınıflandırma kalibrasyonu: bölge-öznitelik uzayında
        # sınıf-merkezleri (NCM). YALNIZ kendi veri kullanılır → izolasyon korunur.
        # Test: girdinin bölge-öznitelikleri en yakın sınıf-merkezine kosinüsle
        # eşlenir; GLOBAL en yüksek benzerlik hem bölgeyi hem sınıfı seçer. ---
        fr_all = self._region_features(reg, X)          # (N, size)
        cent = np.zeros((len(cls), reg["size"]), dtype=F)
        for li in range(len(cls)):
            m = (y_local == li)
            if m.any():
                cent[li] = fr_all[m].mean(0)
        norm = np.linalg.norm(cent, axis=1, keepdims=True) + 1e-6
        reg["cent"] = (cent / norm).astype(F)            # birim-norm → kosinüs
        # kendi-veri max-kosinüs dağılımı → routing skorunu standartlaştır (bölge
        # ölçeği/recency yanlılığını gider; yalnız kendi veri → izolasyon korunur)
        frn = fr_all / (np.linalg.norm(fr_all, axis=1, keepdims=True) + 1e-6)
        own_sim = (frn @ reg["cent"].T).max(1)
        reg["s_mu"] = float(own_sim.mean())
        reg["s_sd"] = float(own_sim.std() + 1e-6)
        # enerji-familiarite istatistiği (routing ablation "energy_z" için)
        energy = fr_all.sum(1)
        reg["e_mu"] = float(energy.mean())
        reg["e_sd"] = float(energy.std() + 1e-6)
        # girdi-uzayi sinif prototipi (router "input_ncm"): yalniz kendi veri →
        # izolasyon korunur. Ucuz, guclu NCM tabani; SNN izole substrati saglar,
        # router ucuz per-bolge girdi-istatistigini kullanir.
        ic = np.zeros((len(cls), X.shape[1]), dtype=F)
        for li in range(len(cls)):
            m = (y_local == li)
            if m.any():
                ic[li] = X[m].mean(0)
        icn = np.linalg.norm(ic, axis=1, keepdims=True) + 1e-6
        reg["in_cent"] = (ic / icn).astype(F)
        # HİBRİT (4.1) için: input_ncm max-kosinüsünün kendi-veri z-norm istatistiği.
        # bneck_in skoru zaten z-normalize; hibridi adil toplayabilmek için input_ncm'i
        # de aynı ölçeğe taşı. Yalnız kendi veri → izolasyon korunur.
        xn_own = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
        own_incos = (xn_own @ reg["in_cent"].T).max(1)
        reg["in_mu"] = float(own_incos.mean()); reg["in_sd"] = float(own_incos.std() + 1e-6)
        # DARBOĞAZ-novelty (girdi uzayı PCA alt-uzay artığı; yalnız kendi veri → izolasyon)
        reg["bi_mu"], reg["bi_P"], reg["bi_rmu"], reg["bi_rsd"] = \
            self._fit_bottleneck(X, self.D_BNECK)
        # HİBRİT-AĞIRLIKLANDIRMA (3.5b): bölge-içi leave-one-class-out AUC proxy.
        # Her sınıf kendi-veri olarak alınır, bölgedeki diğer sınıflar proxy-bilinmeyen.
        # Yalnız kendi veri → izolasyon korunur.
        w_in_auc, w_bn_auc = self._hybrid_auc_weights(reg, X, y_local)
        s = w_in_auc + w_bn_auc
        reg["w_in"] = float(w_in_auc / s if s > 0 else 0.5)
        reg["w_bn"] = float(w_bn_auc / s if s > 0 else 0.5)
        reg["alpha"] = float(self.ALPHA)
        # alt-uzay-İÇİ konum (özdeğer-normalize Mahalanobis) — PCA-OOD'nin ikinci yarısı
        Zc = X.astype(F) - reg["bi_mu"]; coord = Zc @ reg["bi_P"]
        reg["bi_csd"] = (coord.std(0) + 1e-6).astype(F)
        mah = np.sqrt(((coord / reg["bi_csd"]) ** 2).sum(1))
        reg["bi_mmu"] = float(mah.mean()); reg["bi_msd"] = float(mah.std() + 1e-6)
        reg["_Xtr"] = X.astype(F)   # D_BNECK süpürmesi + cross-region pseudo-negatifler
        # ARENA-ADAPTİF α: cross-region pseudo-negatiflerle bölge-başı α seç
        reg["alpha_adaptive"] = self._select_alpha_adaptive(reg)

    @_quiet_matmul
    def refit_bneck(self, d):
        """Saklı kendi-veriyle bneck başlıklarını d için yeniden fit et (SNN'i RETRAIN ETMEZ)."""
        self.D_BNECK = d
        for reg in self.regions:
            X = reg["_Xtr"]
            reg["bi_mu"], reg["bi_P"], reg["bi_rmu"], reg["bi_rsd"] = self._fit_bottleneck(X, d)
            Zc = X - reg["bi_mu"]; coord = Zc @ reg["bi_P"]
            reg["bi_csd"] = (coord.std(0) + 1e-6).astype(F)
            mah = np.sqrt(((coord / reg["bi_csd"]) ** 2).sum(1))
            reg["bi_mmu"] = float(mah.mean()); reg["bi_msd"] = float(mah.std() + 1e-6)

    # ----------------------------------------------- darboğaz-novelty (PCA, girdi)
    D_BNECK = 16   # ölçülen sweet-spot (E2-SSM-e: 5-holdout×3-seed AUC)

    @staticmethod
    def _auc(pos, neg):
        """ROC-AUC (rank). pos = bilinen skorları, neg = bilinmeyen skorları."""
        pos = np.asarray(pos, dtype=np.float64); neg = np.asarray(neg, dtype=np.float64)
        allv = np.concatenate([pos, neg]); order = allv.argsort(kind="mergesort")
        ranks = np.empty(len(allv), dtype=np.float64); ranks[order] = np.arange(1, len(allv) + 1)
        _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
        csum = np.cumsum(counts); starts = csum - counts
        avg = (starts + csum + 1) / 2.0; ranks = avg[inv]
        n_pos = len(pos); rsum = ranks[:n_pos].sum()
        return float((rsum - n_pos * (n_pos + 1) / 2.0) / (n_pos * len(neg)))

    def _hybrid_auc_weights(self, reg, X, y_local):
        """Bölge-içi leave-one-class-out AUC proxy: input_ncm ve bneck_in'in ayırt ediciliği.
        Yalnız kendi veri; diğer sınıflar proxy-bilinmeyen. Döndürür: (w_in_auc, w_bn_auc)."""
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
        sim = Xn @ reg["in_cent"].T
        resid = self._bottleneck_resid(X, reg["bi_mu"], reg["bi_P"])
        in_scores = sim.max(1)
        bn_scores = -resid
        auc_in, auc_bn = [], []
        for li in range(len(reg["classes"])):
            kn = (y_local == li); un = ~kn
            if kn.sum() == 0 or un.sum() == 0:
                continue
            auc_in.append(self._auc(in_scores[kn], in_scores[un]))
            auc_bn.append(self._auc(bn_scores[kn], bn_scores[un]))
        return float(np.mean(auc_in)) if auc_in else 0.5, float(np.mean(auc_bn)) if auc_bn else 0.5

    def _hybrid_scores(self, reg, X):
        """Bir girdi seti için z_in ve z_bn skorlarını döndür."""
        X = np.asarray(X, dtype=F)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
        sim = Xn @ reg["in_cent"].T
        z_in = (sim.max(1) - reg["in_mu"]) / reg["in_sd"]
        resid = self._bottleneck_resid(X, reg["bi_mu"], reg["bi_P"])
        z_bn = -(resid - reg["bi_rmu"]) / reg["bi_rsd"]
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

    @staticmethod
    def _fit_bottleneck(Z, d):
        """Z (B,D) → mu + top-d ana bileşen P (D,d); kendi-veri alt-uzayı. Dağılım-dışı
        girdinin alt-uzay DIŞI enerjisi (artık) = novelty (gerçek d<<D darboğazı)."""
        Zn = Z.astype(np.float64); mu = Zn.mean(0); Zc = Zn - mu
        d = int(min(d, Zc.shape[1], max(1, Zc.shape[0] - 1)))
        _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
        P = Vt[:d].T
        err = np.sqrt(((Zc - (Zc @ P) @ P.T) ** 2).sum(1))
        return mu.astype(F), P.astype(F), float(err.mean()), float(err.std() + 1e-6)

    @staticmethod
    def _bottleneck_resid(Z, mu, P):
        Zc = Z.astype(F) - mu
        return np.sqrt(((Zc - (Zc @ P) @ P.T) ** 2).sum(1))

    def _bneck_full_fam(self, reg, X):
        """PCA-OOD familiarite: -(z(alt-uzay-DIŞI artık) + z(alt-uzay-İÇİ Mahalanobis)).
        Artık = manifold-dışı enerji; Mahalanobis = manifold-içi tipik-dışılık. İkisi de
        yalnız kendi-veri → izolasyon korunur. Yüksek = tanıdık."""
        Zc = X.astype(F) - reg["bi_mu"]; coord = Zc @ reg["bi_P"]
        resid = np.sqrt(((Zc - coord @ reg["bi_P"].T) ** 2).sum(1))
        mah = np.sqrt(((coord / reg["bi_csd"]) ** 2).sum(1))
        zr = (resid - reg["bi_rmu"]) / reg["bi_rsd"]
        zm = (mah - reg["bi_mmu"]) / reg["bi_msd"]
        return -(zr + zm)

    # ------------------------------------------------------------- çıkarım
    ROUTERS = ("input_ncm", "bneck_in", "hybrid", "hybrid_max", "hybrid_wauc", "hybrid_alpha", "hybrid_adaptive", "bneck_full", "ncm_z", "ncm", "energy_z", "confidence")
    ALPHA = 0.5  # hybrid_alpha router için w_in ağırlığı; --alpha ile değişir

    def _hybrid_score(self, reg, xb, xn, mode="sum"):
        """Arena-adaptif hibrit (4.1): z(input_ncm max-kosinüs) + z(bneck_in -artık).
        Her iki terim kendi-veri z-normalize (aynı ölçek) → arenayı bilmeden ikisinin de
        ayırt ettiği eksende yüksek skor. İkisi de yalnız kendi-veri → izolasyon korunur.
        Sınıf in_cent'ten (girdi-prototip argmax). Yüksek = tanıdık.
        mode='sum'   : z_in + z_bn (default 4.1).
        mode='max'   : max(z_in, z_bn) — reddetme-odaklı varyant (3.5).
        mode='wauc'  : w_in*z_in + w_bn*z_bn, ağırlıklar bölge-içi leave-one-class-out AUC
                       proxy'sinden (3.5b).
        mode='alpha' : alpha*z_in + (1-alpha)*z_bn; alpha = self.ALPHA (3.5 uzatma)."""
        sim = xn @ reg["in_cent"].T
        z_in = (sim.max(1) - reg["in_mu"]) / reg["in_sd"]
        resid = self._bottleneck_resid(xb, reg["bi_mu"], reg["bi_P"])
        z_bn = -(resid - reg["bi_rmu"]) / reg["bi_rsd"]
        if mode == "sum":
            score = z_in + z_bn
        elif mode == "max":
            score = np.maximum(z_in, z_bn)
        elif mode == "wauc":
            w_in = reg.get("w_in", 0.5); w_bn = reg.get("w_bn", 0.5)
            score = w_in * z_in + w_bn * z_bn
        elif mode == "alpha":
            a = reg.get("alpha", 0.5)
            score = a * z_in + (1.0 - a) * z_bn
        elif mode == "adaptive":
            a = reg.get("alpha_adaptive", reg.get("alpha", 0.5))
            score = a * z_in + (1.0 - a) * z_bn
        else:
            raise ValueError(mode)
        return score, sim.argmax(1)

    def _region_score(self, reg, fr, router):
        """(routing_skoru, yerel_sınıf) — bölgenin bu partiye yanıtı. Görev etiketi YOK.

        ncm_z      : standartlaştırılmış max-kosinüs NCM (default; recency-nötr).
        ncm        : ham max-kosinüs NCM (standartlaştırma yok — recency yanlı).
        energy_z   : standartlaştırılmış aktivasyon-enerjisi; sınıf yine okuyucudan.
        confidence : bölge okuyucusunun max-softmax güveni (naif task-inference).
        """
        frn = fr / (np.linalg.norm(fr, axis=1, keepdims=True) + 1e-6)
        sim = frn @ reg["cent"].T
        if router == "ncm":
            return sim.max(1), sim.argmax(1)
        if router == "ncm_z":
            return (sim.max(1) - reg["s_mu"]) / reg["s_sd"], sim.argmax(1)
        if router == "energy_z":
            score = (fr.sum(1) - reg["e_mu"]) / reg["e_sd"]
            return score, (fr @ reg["Wo"].T).argmax(1)      # sınıf: okuyucu
        if router == "confidence":
            logits = fr @ reg["Wo"].T
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            return p.max(1), p.argmax(1)
        raise ValueError(f"bilinmeyen router: {router}")

    @_quiet_matmul
    def predict(self, X, batch=500, router="ncm_z"):
        """Denetimsiz routing: en yüksek skorlu bölge kazanır → global sınıf."""
        preds = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), batch):
            xb = X[i:i + batch]
            best = np.full(len(xb), -1e30, dtype=F)
            best_cls = np.zeros(len(xb), dtype=np.int64)
            if router == "input_ncm":
                xn = xb / (np.linalg.norm(xb, axis=1, keepdims=True) + 1e-6)
                for reg in self.regions:
                    sim = xn @ reg["in_cent"].T          # (b, n_cls) kosinüs (girdi)
                    loc = sim.argmax(1); sc = sim.max(1)
                    take = sc > best; best[take] = sc[take]
                    cls_arr = np.array(reg["classes"], dtype=np.int64)
                    best_cls[take] = cls_arr[loc[take]]
                preds[i:i + len(xb)] = best_cls
                continue
            if router == "bneck_in":
                xn = xb / (np.linalg.norm(xb, axis=1, keepdims=True) + 1e-6)
                for reg in self.regions:
                    resid = self._bottleneck_resid(xb, reg["bi_mu"], reg["bi_P"])
                    sc = -(resid - reg["bi_rmu"]) / reg["bi_rsd"]
                    loc = (xn @ reg["in_cent"].T).argmax(1)   # bölge-içi sınıf
                    take = sc > best; best[take] = sc[take]
                    cls_arr = np.array(reg["classes"], dtype=np.int64)
                    best_cls[take] = cls_arr[loc[take]]
                preds[i:i + len(xb)] = best_cls
                continue
            if router in ("hybrid", "hybrid_max", "hybrid_wauc", "hybrid_alpha", "hybrid_adaptive"):
                xn = xb / (np.linalg.norm(xb, axis=1, keepdims=True) + 1e-6)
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
                    sc, loc = self._hybrid_score(reg, xb, xn, mode=mode)
                    take = sc > best; best[take] = sc[take]
                    cls_arr = np.array(reg["classes"], dtype=np.int64)
                    best_cls[take] = cls_arr[loc[take]]
                preds[i:i + len(xb)] = best_cls
                continue
            if router == "bneck_full":
                xn = xb / (np.linalg.norm(xb, axis=1, keepdims=True) + 1e-6)
                for reg in self.regions:
                    sc = self._bneck_full_fam(reg, xb)
                    loc = (xn @ reg["in_cent"].T).argmax(1)
                    take = sc > best; best[take] = sc[take]
                    cls_arr = np.array(reg["classes"], dtype=np.int64)
                    best_cls[take] = cls_arr[loc[take]]
                preds[i:i + len(xb)] = best_cls
                continue
            sp = latency_encode(xb, self.T)
            f = self.net.features(sp, self.dm)      # (b, n_total)
            for reg in self.regions:
                st, sz, cls = reg["start"], reg["size"], reg["classes"]
                fr = f[:, st:st + sz]
                score, loc = self._region_score(reg, fr, router)
                take = score > best
                best[take] = score[take]
                cls_arr = np.array(cls, dtype=np.int64)
                best_cls[take] = cls_arr[loc[take]]
            preds[i:i + len(xb)] = best_cls
        return preds

    def accuracy(self, X, y, batch=500, router="ncm_z"):
        pred = self.predict(X, batch=batch, router=router)
        return float(np.mean(pred == np.asarray(y, dtype=np.int64)))

    @_quiet_matmul
    def familiarity(self, X, batch=500, router="input_ncm"):
        """Per-örnek GLOBAL max-familiarite skoru (tüm bölgeler üstünde) — açık-küme
        novelty AUC için. input_ncm: max kosinüs; bneck_in: max -(artık_z)."""
        out = np.empty(len(X), dtype=F)
        for i in range(0, len(X), batch):
            xb = X[i:i + batch]
            best = np.full(len(xb), -1e30, dtype=F)
            xn = xb / (np.linalg.norm(xb, axis=1, keepdims=True) + 1e-6)
            for reg in self.regions:
                if router == "input_ncm":
                    sc = (xn @ reg["in_cent"].T).max(1)
                elif router == "bneck_in":
                    resid = self._bottleneck_resid(xb, reg["bi_mu"], reg["bi_P"])
                    sc = -(resid - reg["bi_rmu"]) / reg["bi_rsd"]
                elif router in ("hybrid", "hybrid_max", "hybrid_wauc", "hybrid_alpha", "hybrid_adaptive"):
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
                    sc, _ = self._hybrid_score(reg, xb, xn, mode=mode)
                elif router == "bneck_full":
                    sc = self._bneck_full_fam(reg, xb)
                else:
                    raise ValueError(router)
                best = np.maximum(best, sc)
            out[i:i + len(xb)] = best
        return out

    # ------------------------------------------------------- sertifika kancası
    def snapshot_regions_upto(self, r):
        """Bölge r'den ÖNCEKİ tüm ağırlıkların kopyası (yerellik sertifikası için)."""
        start_r = self.regions[r]["start"] if r < len(self.regions) else self.net.n
        snap = dict(
            hidden=self.net.W[:start_r, :self.n_in + self.net.n].copy(),
            readouts=[reg["Wo"].copy() for reg in self.regions[:r]],
        )
        return snap
