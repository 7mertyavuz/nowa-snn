"""
run_region_ssm.py — Replay'SİZ yapısal izolasyon, SPIKING-SSM (Yol 2) tabanı (E2-SSM).

RegionSNN (e-prop) izolasyonunun güçlü ssm2 tabanına taşınması. Gerçek zamansal arena
(DVS/temporal) SSM2'nin doğal sahası; izolasyon + bit-sertifika oraya taşınıyor.

DÜRÜST BULGU (sentetik zamansal class-IL, sandbox):
  - Yerellik sertifikası HER görevde geçer — LN dahil bit-aynı (freeze_ln çalışır).
  - input_ncm routing zamanı KORURSA (spatiotemporal düzleştirme) güçlü (~1.0);
    zamanı ortalarsa (mean-over-time) çöker (~0.68) → zamansal veride router
    timing-duyarlı olmalı.
  - ncm_z (SSM-öznitelik routing) şansta (~0.10) — DÜRÜST NEGATİF: SSM'in kendi
    durum-öznitelikleri görevler-arası ayırt edici değil; task-inference'ı SSM
    dinamiğine dayandırmak açık iş (D1 yönü).

Çalıştır:
  python run_region_ssm.py                 # sentetik zamansal (sandbox, veri/GPU yok)
  NOWA_GPU=1 python run_region_ssm.py dvs    # DVS128 (GPU + veri; yoksa sentetik-DVS)
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from region_ssm import RegionSSM


def synth_temporal(seed, nin=16, T=20, nc=10, n_tr=600, n_te=300):
    """Sınıf = (kanal, zaman) spike imzası — bilgi tümüyle ZAMANDA (SSM arenası)."""
    rng = np.random.default_rng(seed)
    sig = [(rng.integers(0, nin), rng.integers(2, T - 2)) for _ in range(nc)]
    def make(n, classes):
        y = rng.integers(0, len(classes), n); gc = np.array(classes)[y]
        X = (rng.random((n, T, nin)) < 0.02).astype(np.float32)
        for b, c in enumerate(gc):
            ch, tt = sig[c]; X[b, tt - 1:tt + 2, ch] = 1.0
        return X, gc.astype(np.int64)
    return make, nin, T, nc


def run(make_fn, nin, T, nc, tasks, seed=0, k_per_task=24, cap=None):
    cap = cap or (k_per_task * len(tasks) + 8)
    net = RegionSSM(nin, nc, capacity=cap, seed=seed, lr=3e-3, w_in_gain=1.0,
                    n_blocks=2, t_steps=T)
    Xte_all, yte_all, cert = [], [], True
    for ti, cls in enumerate(tasks):
        Xtr, ytr = make_fn(600, list(cls)); Xte, yte = make_fn(300, list(cls))
        Xte_all.append(Xte); yte_all.append(yte)
        r = net.grow_region(list(cls), k=k_per_task)
        snap = net.snapshot_regions_upto(r)
        net.train_region(r, Xtr, ytr, epochs=3, batch=100, read_epochs=6)
        post = net.snapshot_regions_upto(r)
        # LN paylaşımlı + yalnız start>0'da donuk (freeze_ln): bölge-0 LN'i meşru kurar
        # (korunacak eski bölge yok) → ln eşitliği yalnız start>0'da istenir. Sentetikte
        # bölge-0 LN'i değişmiyordu (seyrek spike ⇒ gradyan~0), gerçek DVS'te değişir.
        frozen_ln = net.regions[r]["start"] > 0
        bok = all(np.array_equal(a["W_in"], b["W_in"]) and np.array_equal(a["rho"], b["rho"])
                  and (not frozen_ln or (np.array_equal(a["ln_g"], b["ln_g"])
                                         and np.array_equal(a["ln_b"], b["ln_b"])))
                  for a, b in zip(snap["blocks"], post["blocks"]))
        rok = all(np.array_equal(a, b) for a, b in zip(snap["readouts"], post["readouts"]))
        cert = cert and bok and rok
        print(f"  görev {ti} {cls}: bölge={net.regions[r]['size']}k | "
              f"sertifika[blok={bok} okuyucu={rok}]")
    Xall = np.concatenate(Xte_all); yall = np.concatenate(yte_all)
    return net, Xall, yall, cert


def main():
    dvs = "dvs" in sys.argv
    seed = next((int(a) for a in sys.argv[1:] if a.isdigit()), 0)
    t0 = time.time()
    if dvs:
        from dvs_data import load_dvs, make_synthetic_dvs, events_to_tensor
        print("[DVS128] yükleniyor (yoksa sentetik-DVS)...")
        try:
            X, y = load_dvs(nb_steps=60, ds=4, limit=None)
        except Exception as e:
            print(f"  gerçek DVS yok ({e}); sentetik-DVS'e düşülüyor (SAHTE ~1.0 sayılar)")
            ev, y = make_synthetic_dvs(n_per_class=40, ds=4)
            X = np.stack([events_to_tensor(e, 60, 4) for e in ev]).astype(np.float32)
        nc = int(y.max() + 1); T, nin = X.shape[1], X.shape[2]
        cls_list = sorted(set(int(v) for v in y))
        tasks = [tuple(cls_list[i:i + 2]) for i in range(0, len(cls_list), 2)]
        def make(n, classes):
            idx = np.where(np.isin(y, classes))[0]
            idx = np.random.default_rng(seed).permutation(idx)[:n]
            return X[idx], y[idx]
        print(f"  DVS: {len(y)} örnek, {nc} sınıf, T={T}, kanal={nin}, {len(tasks)} görev")
        net, Xall, yall, cert = run(make, nin, nc, nc, tasks, seed=seed,
                                    k_per_task=48, cap=48 * len(tasks) + 16)
    else:
        print("[SENTETİK-ZAMANSAL] sınıf=spike-zamanlaması (sandbox — gerçek sayı DEĞİL)")
        make, nin, T, nc = synth_temporal(seed)
        tasks = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
        net, Xall, yall, cert = run(make, nin, T, nc, tasks, seed=seed)

    print(f"\n  SON class-IL (SSM tabanı, REPLAY YOK):")
    tags = {
        "input_ncm": "  ← headline (girdi-prototip, timing-korur)",
        "bneck_in":  "  ← darboğaz-novelty, girdi uzayı (D1 mimari eklenti)",
        "bneck_z":   "  ← darboğaz-novelty, SSM-öznitelik (D1 mimari eklenti)",
        "pc":        "  ← predictive-coding (durumu ÜRET, D1 kaçış adayı)",
        "mahal":     "  ← Mahalanobis yoğunluk, SSM-öznitelik",
        "recon":     "  (SSM-üretici recon — darboğazsız, dürüst negatif)",
        "temporal_ncm": "  (SSM-dinamik NCM — dürüst negatif)",
        "ncm_z":     "  (SSM-öznitelik NCM — dürüst negatif)",
    }
    for rt in RegionSSM.ROUTERS:
        acc = net.accuracy(Xall, yall, router=rt)
        print(f"    {rt:12s} = {acc:.3f}{tags.get(rt, '')}")
    print(f"  YERELLİK SERTİFİKASI: {'GEÇTİ ✓' if cert else 'KIRILDI ✗'}")
    print(f"  süre: {time.time()-t0:.1f}s")
    if not dvs:
        assert cert, "sertifika kırıldı"


if __name__ == "__main__":
    main()
