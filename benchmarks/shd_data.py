"""
SHD (Spiking Heidelberg Digits) yükleyici — gerçek olay/zamansal veriye köprü.

SHD: 700 kanallı yapay-koklea spike-treni, 20 sınıf (0-9 İngilizce + 0-9 Almanca
konuşulan rakamlar), ~8k train / ~2k test. Zenke lab formatı (HDF5):
    f['spikes']['times']  — VLEN dataset, örnek başına spike zamanları (saniye)
    f['spikes']['units']  — VLEN dataset, örnek başına kanal indeksleri (0..699)
    f['labels']           — (N,) sınıf etiketi (0..19)

Bu modül SHD .h5 dosyalarını ScaledSNN'in beklediği (N, T, 700) İKİLİ spike
tensörüne çevirir — yani MNIST'teki latency_encode ile aynı arayüz, ama kodlama
YOK: SHD zaten spike. `ScaledSNN(n_in=700, n_out=20)` doğrudan çalışır.

İndirme (sandbox ağ-kısıtlı; kullanıcı makinesinde):
    zenkelab.org/datasets → shd_train.h5.gz, shd_test.h5.gz  (gunzip)
    → NOW-A/data/shd_train.h5, NOW-A/data/shd_test.h5
Aynalar: ml-cloud-datasets (Tübingen S3), HuggingFace 'SHD'. tonic kütüphanesi de
otomatik indirir: tonic.datasets.SHD(...).

Doğrulama: gerçek veri gelmeden önce `make_synthetic_shd()` geçerli-format bir
mini-SHD h5 üretir; loader + class-IL hattı uçtan uca onunla test edilir.
"""
import os

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

F = np.float32

SHD_DIR = os.environ.get("SHD_DIR",
                         os.path.join(os.path.dirname(__file__), "..", "data"))
N_CHANNELS = 700
N_CLASSES = 20


def _bin_spikes(times, units, nb_steps, t_max, n_channels=N_CHANNELS):
    """Bir örneğin (times, units) spike listesini (nb_steps, n_channels) ikili
    tensöre böler. Aynı bin'e düşen çoklu spike 1'e kırpılır (spike var/yok)."""
    out = np.zeros((nb_steps, n_channels), dtype=F)
    if len(times) == 0:
        return out
    times = np.asarray(times, dtype=np.float64)
    units = np.asarray(units, dtype=np.int64)
    b = np.floor(times / t_max * nb_steps).astype(np.int64)
    np.clip(b, 0, nb_steps - 1, out=b)
    np.clip(units, 0, n_channels - 1, out=units)
    out[b, units] = 1.0
    return out


def load_shd_h5(path, nb_steps=100, t_max=1.4, n_channels=N_CHANNELS, limit=None):
    """SHD .h5 → (X, y). X: (N, nb_steps, 700) float32 ikili spike; y: (N,) int.

    nb_steps : zaman bölme sayısı (T). t_max: pencere (s); SHD örnekleri ≲1.4s.
    limit    : yalnız ilk N örnek (hızlı test / bellek için).
    """
    import h5py
    with h5py.File(path, "r") as f:
        times = f["spikes"]["times"]
        units = f["spikes"]["units"]
        labels = np.asarray(f["labels"][:], dtype=np.int64)
        N = len(labels) if limit is None else min(limit, len(labels))
        X = np.zeros((N, nb_steps, n_channels), dtype=F)
        for i in range(N):
            X[i] = _bin_spikes(times[i], units[i], nb_steps, t_max, n_channels)
        y = labels[:N]
    return X, y


def _find_shd(d):
    """SHD .h5 çiftini <d>/ ya da <d>/SHD/ (tonic'in koyduğu yer) altında ara."""
    for sub in ("", "SHD"):
        tr = os.path.join(d, sub, "shd_train.h5")
        te = os.path.join(d, sub, "shd_test.h5")
        if os.path.exists(tr) and os.path.exists(te):
            return tr, te
    return None, None


def download_shd_via_tonic(save_to=None):
    """tonic ile SHD indir (KULLANICI makinesinde — sandbox ağı engelli).

    tonic, Zenke .h5 dosyalarını <save_to>/SHD/shd_train.h5 & shd_test.h5 olarak
    bırakır (arşivi silmez); format load_shd_h5'in okuduğu standart layout'tur
    (spikes/times, spikes/units, labels). Yani tonic'i yalnız İNDİRİCİ olarak
    kullanıp veriyi kendi hızlı loader'ımızla okuruz.
    """
    import tonic
    d = save_to or SHD_DIR
    os.makedirs(d, exist_ok=True)
    tonic.datasets.SHD(save_to=d, train=True)    # indir + çıkar (train)
    tonic.datasets.SHD(save_to=d, train=False)   # indir + çıkar (test)
    tr, te = _find_shd(d)
    if tr is None:
        raise RuntimeError(f"tonic çalıştı ama .h5 bulunamadı: {d}")
    return tr, te


def load_shd(nb_steps=100, t_max=1.4, limit=None, dir=None, download=True):
    """SHD train+test yükler. Yoksa (download=True) tonic ile otomatik indirir.

    Arama sırası: <dir>/shd_*.h5 → <dir>/SHD/shd_*.h5. Bulunamazsa ve tonic
    kuruluysa indirir; değilse açık talimatla hata verir.

    SHD_DIR tuzağı (dvs_data.py::load_dvs ile aynı düzeltme): modül-seviyesi
    `SHD_DIR` import ANINDA okunur; env burada ÇAĞRI-ZAMANINDA yeniden okunur
    (dir=None ise) → sonradan os.environ["SHD_DIR"]=... yapan çağıranlar da
    doğru dizini görür."""
    d = dir if dir is not None else os.environ.get("SHD_DIR", SHD_DIR)
    tr, te = _find_shd(d)
    if tr is None and download:
        try:
            import tonic  # noqa: F401
        except ImportError:
            tonic = None
        if tonic is not None:
            print(f"SHD .h5 bulunamadı → tonic ile indiriliyor ({d}/SHD/; "
                  f"ilk seferde birkaç dk)...", flush=True)
            tr, te = download_shd_via_tonic(d)
    if tr is None:
        raise FileNotFoundError(
            "SHD .h5 bulunamadı (" + d + "). İki yol:\n"
            "  1) Otomatik: pip install tonic  →  python3 shd_data.py download\n"
            "  2) Elle: zenkelab.org/datasets → shd_train.h5.zip / shd_test.h5.zip "
            "→ çıkar → " + d + "/  (shd_train.h5, shd_test.h5)")
    Xtr, ytr = load_shd_h5(tr, nb_steps, t_max, limit=limit)
    Xte, yte = load_shd_h5(te, nb_steps, t_max, limit=limit)
    print(f"GERÇEK SHD: train={len(Xtr)} test={len(Xte)} T={nb_steps} "
          f"kanal={N_CHANNELS} dir={d}", flush=True)
    return Xtr, ytr, Xte, yte


# ---------------------------------------------------------------- sentetik SHD
def make_synthetic_shd(path, n_per_class=40, n_classes=N_CLASSES,
                       n_channels=N_CHANNELS, seed=0):
    """Geçerli SHD-format bir mini-h5 üretir (VLEN times/units + labels).

    Sınıf ayrımı TAMAMEN ZAMANSAL. Kanallar 5 banda bölünür; her örnekte her band
    tam bir kez ateşler → KANAL-MARJİNALİ (zaman-toplamı) tüm sınıflarda ~ÖZDEŞ.
    Sınıfı ayıran tek şey bandların ateşleme SIRASI (hangi band ne zaman): her sınıf,
    5 bandın 5 zaman-penceresine farklı bir dizilişidir. Böylece rate/zaman-toplamı
    baseline şansa yakın kalır (bilgi zamanda), SNN'in zamansal avantajı test edilir
    — gerçek SHD'nin zorluk-ekseniyle aynı (krş. C1). SHD VEKİLİ: format ve zorluk
    gerçek, ses içeriği değil.
    """
    import h5py
    import itertools
    rng = np.random.default_rng(seed)
    n_bands = 5
    band_size = n_channels // n_bands
    win_centers = np.linspace(0.15, 1.15, n_bands)          # 5 zaman penceresi
    perms = list(itertools.permutations(range(n_bands)))    # 120 diziliş
    step = max(1, len(perms) // n_classes)
    class_perm = [perms[(c * step) % len(perms)] for c in range(n_classes)]

    all_times, all_units, labels = [], [], []
    for c in range(n_classes):
        order = class_perm[c]        # order[w] = w. pencerede ateşleyen band
        for _ in range(n_per_class):
            ts, us = [], []
            for w in range(n_bands):
                band = order[w]
                lo = band * band_size
                ch = lo + rng.integers(0, band_size, 25)
                jit = rng.normal(win_centers[w], 0.03, 25)
                ts.extend(np.clip(jit, 0.0, 1.39))
                us.extend(ch)
            o = np.argsort(ts)
            all_times.append(np.asarray(ts, dtype=np.float32)[o])
            all_units.append(np.asarray(us, dtype=np.int32)[o])
            labels.append(c)
    idx = rng.permutation(len(labels))
    labels = np.asarray(labels, dtype=np.int64)[idx]
    all_times = [all_times[i] for i in idx]
    all_units = [all_units[i] for i in idx]

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with h5py.File(path, "w") as f:
        g = f.create_group("spikes")
        vf = h5py.vlen_dtype(np.dtype("float32"))
        vi = h5py.vlen_dtype(np.dtype("int32"))
        dt = g.create_dataset("times", (len(labels),), dtype=vf)
        du = g.create_dataset("units", (len(labels),), dtype=vi)
        for i in range(len(labels)):
            dt[i] = all_times[i]
            du[i] = all_units[i]
        f.create_dataset("labels", data=labels)
    return path


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        # KULLANICI makinesinde: tonic ile gerçek SHD indir
        print(f"tonic ile SHD indiriliyor → {SHD_DIR}/SHD/ ...")
        tr, te = download_shd_via_tonic()
        print(f"Bitti:\n  {tr}\n  {te}\n"
              f"Artık: python3 run_shd_cil.py  (gerçek veride koşar)")
        sys.exit(0)
    # kendi kendini test: sentetik SHD üret → yükle → şekil/oran doğrula
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "shd_train.h5")
    make_synthetic_shd(p, n_per_class=10)
    X, y = load_shd_h5(p, nb_steps=100, t_max=1.4)
    print(f"sentetik SHD: X={X.shape} y={y.shape} sınıflar={sorted(set(y.tolist()))}")
    print(f"ort. spike/örnek={X.sum()/len(X):.0f}  "
          f"aktif-adım oranı={((X.sum(2)>0).mean()):.3f}  "
          f"kanal-doluluk={(X.sum((0,1))>0).mean():.2f}")
