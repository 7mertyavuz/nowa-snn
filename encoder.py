"""
NOW-A — Duyusal Korteks / RETİNA: dış dünyayı spike'a çeviren genel encoder.

NOW-A yalnızca spike (elektrik atımı) anlar. Bu modül kamera pikselini, sürekli
sensör değerini ya da herhangi bir veri akışını biyolojik spike train'lere çevirir.
Üç klasik nöral kodlama:

  • rate (Poisson) : yoğunluk -> ateşleme olasılığı. Görüntü/parlaklık için.
  • latency        : yoğunluk -> ilk-spike zamanı (güçlü uyaran erken ateşler).
  • population     : sürekli skaler -> Gaussian alıcı alanlarıyla nöron popülasyonu.
                     Açı, sıcaklık, fiyat gibi sürekli sensör değerleri için.
  • zscore_topk    : yüksek-boyutlu gömü (embedding) vektörü -> boyut-BAĞIMSIZ
                     seyrek popülasyon kodu. Metin/embedding girdisi için.
                     (EMBER, arXiv:2604.12167 — z-score standardize top-k.)

Hepsi NOW-A'in step() döngüsüne doğrudan beslenebilir: (M, T, n_in).
"""
import numpy as np
import sys

# Windows konsolu (cp1254/cp1252) ✓ ≥ ≤ → gibi karakterlerde UnicodeEncodeError
# verir; CI'da PYTHONIOENCODING=utf-8 var ama çıplak `python <dosya>.py` çöküyordu.
# core.py'deki guardın aynısı (kök modüller benchmarks/'a bağımlı olmasın diye inline).
for _stream in (sys.stdout, sys.stderr):
    _reconf = getattr(_stream, "reconfigure", None)
    if _reconf is not None:
        try:
            _reconf(encoding="utf-8")
        except Exception:
            pass



class SensoryEncoder:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    # --- 1) RATE / POISSON ---------------------------------------------------
    def rate(self, x, T, max_rate=0.6):
        """x:(M,F) [0..1] -> spikes:(M,T,F) ~ Bernoulli(x*max_rate). (Kamera/piksel)"""
        x = np.clip(np.asarray(x, float), 0, 1)
        p = (x * max_rate)[:, None, :]
        return (self.rng.random((x.shape[0], T, x.shape[1])) < p).astype(np.float64)

    # --- 2) LATENCY / TIME-TO-FIRST-SPIKE ------------------------------------
    def latency(self, x, T, t_min=0):
        """x:(M,F) [0..1] -> (M,T,F): güçlü uyaran ERKEN, zayıf GEÇ ateşler.
        x=0 -> hiç ateşlemez. Tek spike/özellik."""
        x = np.clip(np.asarray(x, float), 0, 1)
        M, F = x.shape
        out = np.zeros((M, T, F))
        active = x > 1e-6
        tspk = (t_min + (1 - x) * (T - 1 - t_min)).astype(int)   # yüksek x -> küçük t
        mi, fi = np.nonzero(active)
        out[mi, tspk[mi, fi], fi] = 1.0
        return out

    # --- 3) POPULATION / GAUSSIAN RECEPTIVE FIELDS ---------------------------
    def population(self, values, n_neurons, T, vmin=0.0, vmax=1.0,
                   sigma=None, max_rate=0.8):
        """values:(M,) sürekli skaler -> (M,T,n_neurons). Her nöronun tercih ettiği
        bir değer var; girdiye yakın nöronlar yüksek ateşler. (Sürekli sensör)"""
        values = np.asarray(values, float).reshape(-1)
        centers = np.linspace(vmin, vmax, n_neurons)
        if sigma is None:
            sigma = (vmax - vmin) / n_neurons
        act = np.exp(-((values[:, None] - centers[None, :]) ** 2) / (2 * sigma ** 2))  # (M,n)
        p = (act * max_rate)[:, None, :]
        return (self.rng.random((len(values), T, n_neurons)) < p).astype(np.float64), centers

    # --- 4) Z-SCORE TOP-K POPÜLASYON (boyut-bağımsız gömü kodlaması) ----------
    def zscore_topk(self, embeddings, n_neurons, k, T, proj=None,
                    max_rate=0.9, return_proj=False):
        """embeddings:(M,D) yüksek-boyutlu gömü -> spikes:(M,T,n_neurons).

        EMBER'in (arXiv:2604.12167) z-score standardize top-k popülasyon kodu.
        Neden: bir metin/embedding vektörünü doğrudan Poisson-rate ile kodlamak
        BOYUTA bağlıdır — kosinüs benzerliği dağılımı D büyüdükçe daralır, kod
        istatistiği kayar. Burada her duyusal nöronun rastgele bir 'tercih yönü'
        (anchor) var; girdinin her anchor'a kosinüs benzerliği hesaplanır,
        benzerlikler NÖRONLAR ARASI N(0,1)'e standardize edilir (boyut-bağımlılığı
        kırılır) ve en yüksek k nöron ateşler. Sonuç: seyrek, D'den bağımsız kod.

        proj: (n_neurons, D) sabit anchor matrisi. None ise üretilir; aynı kodu
        tekrar üretmek için `return_proj=True` ile alıp geri verin.
        """
        X = np.asarray(embeddings, float)
        if X.ndim == 1:
            X = X[None, :]
        M, D = X.shape
        if proj is None:
            proj = self.rng.standard_normal((n_neurons, D)) / np.sqrt(D)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        Pn = proj / (np.linalg.norm(proj, axis=1, keepdims=True) + 1e-12)
        sim = Xn @ Pn.T                                             # (M,n) kosinüs
        z = (sim - sim.mean(1, keepdims=True)) / (sim.std(1, keepdims=True) + 1e-12)
        topk = np.argsort(-z, axis=1)[:, :k]                        # (M,k) en yüksek
        mask = np.zeros((M, n_neurons))
        np.put_along_axis(mask, topk, 1.0, axis=1)
        p = (mask * max_rate)[:, None, :]
        spikes = (self.rng.random((M, T, n_neurons)) < p).astype(np.float64)
        if return_proj:
            return spikes, proj
        return spikes


# ----------------------------------------------------------------------------
# Model-bağımsız kod kalitesi metriği (EMBER: "discrimination retention")
# ----------------------------------------------------------------------------
def discrimination_retention(embeddings, codes):
    """Gömü uzayındaki ayrımın ne kadarının kodda korunduğunu ölçen, MODEL-
    BAĞIMSIZ bir metrik (EMBER, arXiv:2604.12167).

    Fikir: iyi bir kod, gömü uzayında birbirine yakın çiftleri kodda da yakın,
    uzak çiftleri uzak tutmalı. Gömü çiftleri arası kosinüs mesafeleri ile kod
    (top-k küme) çiftleri arası Jaccard mesafeleri arasındaki Spearman rank
    korelasyonunu döner. 1.0 = ayrım tamamen korunmuş, 0 = korunmamış.

    embeddings:(M,D) sürekli vektörler.  codes:(M,n) ikili top-k maske.
    Bağımlılık yok — Spearman saf NumPy ile (sıra + Pearson).
    """
    E = np.asarray(embeddings, float)
    C = np.asarray(codes, float) > 0
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    cos = En @ En.T
    inter = (C.astype(float) @ C.astype(float).T)
    ksz = C.sum(1)
    union = ksz[:, None] + ksz[None, :] - inter
    jac = inter / (union + 1e-12)
    iu = np.triu_indices(len(E), k=1)
    emb_dist = 1.0 - cos[iu]           # gömü mesafesi
    code_dist = 1.0 - jac[iu]          # kod mesafesi

    def _rankdata(a):                  # ortalama-sıra (bağlar için)
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(a))
        # bağları ortalama sıraya çek
        _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
        csum = np.cumsum(cnt)
        start = csum - cnt
        avg = (start + csum - 1) / 2.0
        return avg[inv]

    ra, rb = _rankdata(emb_dist), _rankdata(code_dist)
    ra -= ra.mean(); rb -= rb.mean()
    denom = np.sqrt((ra @ ra) * (rb @ rb)) + 1e-12
    return float((ra @ rb) / denom)


# ----------------------------------------------------------------------------
# Doğrulama + "NOW-A ne görüyor" görseli
# ----------------------------------------------------------------------------
def main():
    print("=" * 64)
    print("NOW-A — RETİNA: duyusal encoder doğrulaması")
    print("=" * 64)
    enc = SensoryEncoder(seed=0)
    T = 30

    # rate: yoğunluk arttıkça spike sayısı artmalı (monotonluk)
    inten = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]])
    counts = enc.rate(inten, T, max_rate=0.7).sum(axis=(1, 2))
    print(f"\nrate kodlama spike sayıları (yoğunluk 0->1): {counts.astype(int)}")
    ok_rate = np.all(np.diff(counts) >= 0)

    # latency: yoğunluk arttıkça ilk-spike zamanı erkene kaymalı
    lat = enc.latency(inten, T)
    first = [np.nonzero(lat[i, :, 0])[0] for i in range(5)]
    ftimes = [int(f[0]) if len(f) else -1 for f in first]
    print(f"latency ilk-spike zamanı (yoğunluk 0->1): {ftimes}  (yüksek yoğunluk = erken)")
    ok_lat = ftimes[1] > ftimes[2] > ftimes[3] > ftimes[4]   # 0 hariç azalmalı

    # population: bir değeri kodla, en aktif nöron en yakın merkez olmalı
    val = np.array([0.3])
    pop, centers = enc.population(val, n_neurons=12, T=60, max_rate=0.9)
    winner = centers[np.argmax(pop[0].sum(axis=0))]
    print(f"population: değer=0.30 -> en aktif nöron merkezi={winner:.2f} (yakın olmalı)")
    ok_pop = abs(winner - 0.3) < 0.12

    # zscore_topk: aynı gömü -> aynı kod (deterministik seçim), boyut-bağımsız
    rng = np.random.default_rng(1)
    base = rng.standard_normal((6, 256))                 # 6 kavram, 256-boyut
    proj = enc.rng.standard_normal((64, 256)) / np.sqrt(256)
    s1, _ = enc.zscore_topk(base, n_neurons=64, k=8, T=20, proj=proj, return_proj=True)
    ret = discrimination_retention(base, (enc.zscore_topk(base, 64, 8, 1, proj=proj)[:, 0, :]))
    print(f"zscore_topk: retention (256-boyut, k=8/64) = {ret:.2f} (>0 ayrım korunuyor)")
    ok_zs = ret > 0.3

    print("\nDoğrulama:")
    print(f"  [{'PASS' if ok_rate else 'FAIL'}] rate kodlama yoğunlukla monoton artıyor")
    print(f"  [{'PASS' if ok_lat else 'FAIL'}] latency: güçlü uyaran daha erken ateşliyor")
    print(f"  [{'PASS' if ok_pop else 'FAIL'}] population: doğru nöronu uyarıyor")
    print(f"  [{'PASS' if ok_zs else 'FAIL'}] zscore_topk: gömü ayrımını koruyor")
    assert ok_rate and ok_lat and ok_pop and ok_zs, "Encoder doğrulaması geçilemedi"

    # --- görsel: NOW-A'in duyuları ---
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        import figstyle; figstyle.apply_style()
        from figstyle import ACCENT, NOWA
        from sklearn.datasets import load_digits
        d = load_digits()
        img = d.images[np.nonzero(d.target == 3)[0][0]] / 16.0   # bir '3'
        spk = enc.rate(img.reshape(1, 64), T=40, max_rate=0.7)[0]  # (40,64)

        fig, ax = plt.subplots(2, 2, figsize=(9.5, 6.4))
        ax[0, 0].imshow(img, cmap="gray"); ax[0, 0].set_title("Girdi: MNIST '3' (8x8 piksel)")
        ax[0, 0].axis("off")

        ts, ns = np.nonzero(spk)
        ax[0, 1].scatter(ts, ns, s=6, c=NOWA)
        ax[0, 1].set_title("Rate kodlama: NOW-A'in gördüğü spike raster")
        ax[0, 1].set_xlabel("zaman adımı"); ax[0, 1].set_ylabel("giriş nöronu (piksel)")

        # population: değer süpürmesi -> diagonal sıcaklık haritası
        sweep = np.linspace(0, 1, 40)
        popm, cen = enc.population(sweep, n_neurons=16, T=50, max_rate=0.9)
        heat = popm.sum(axis=1)                                  # (40,16)
        ax[1, 0].imshow(heat.T, aspect="auto", origin="lower",
                        extent=[0, 1, 0, 1], cmap="viridis")
        ax[1, 0].set_title("Population kodlama: sürekli sensör değeri")
        ax[1, 0].set_xlabel("girdi değeri"); ax[1, 0].set_ylabel("nöron tercih değeri")

        # latency: yoğunluk -> ilk spike zamanı eğrisi
        xx = np.linspace(0.02, 1, 30).reshape(-1, 1)
        lt = enc.latency(xx, T=40)
        ft = [np.nonzero(lt[i, :, 0])[0][0] for i in range(30)]
        ax[1, 1].plot(xx[:, 0], ft, "-o", ms=3, color=ACCENT)
        ax[1, 1].set_title("Latency kodlama: güçlü uyaran erken ateşler")
        ax[1, 1].set_xlabel("girdi yoğunluğu"); ax[1, 1].set_ylabel("ilk spike zamanı")
        plt.tight_layout(); plt.savefig("encoder_demo.png", dpi=110)
        print("\n  grafik kaydedildi: encoder_demo.png")
    except Exception as e:
        print(f"\n  (grafik atlandı: {e})")

    print("\n" + "=" * 64)
    print("RETİNA HAZIR ✓ — NOW-A artık kamera/sensör/akış verisini spike olarak okuyabilir")
    print("=" * 64)


if __name__ == "__main__":
    main()
