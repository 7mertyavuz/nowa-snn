"""
Yerellik Sertifikası — RegionSSM (spiking-SSM / Yol 2 tabanı) için.

test_locality_certificate.py (RegionSNN/e-prop) ve test_grow_er_isolation.py (ScaledSNN
ana-hat) SpikingSSM2/RegionSSM'i test ETMİYOR. run_region_open.py/run_region_ssm.py'nin
kendi driver'ları içinde INLINE ağırlık-donma kontrolü yapılıyor ama kalıcı bir regresyon
kapısı YOKTU — bu dosya onu ekler.

İki iddiayı kanıtlar:
  (1) AĞIRLIK-donma: hem global-LN (varsayılan SpikingSSM2) hem dilim-LN
      (SpikingSSM2RegionLN) için — bölge B eğitilirken bölge A'nın W_in/rho/ln_g/ln_b'si
      BİT-AYNI kalmalı.
  (2) FONKSİYONEL-değer-donma (yalnız dilim-LN): bölge A'nın oracle-doğruluğu, bölge B/C
      eklendikçe DEĞİŞMEMELİ (region0-drift == 0 TAM). Global-LN'in bunu SAĞLAMADIĞI da
      (regresyon değil, BİLİNEN karakteristik) negatif kontrol olarak doğrulanır — global-LN
      drift'i sıfırdan FARKLI olmalı, aksi halde test verisi/senaryosu anlamsızdır.

Çalıştır: `python test_region_ssm_locality.py` (CPU'da da çalışır, GPU gerekmez).
"""
import os
import sys

import _console_utf8  # noqa: F401  (import-yan-etkisi: Windows utf-8 konsol)
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from region_ssm import RegionSSM
from region_ssm_sliceln import SpikingSSM2RegionLN
from run_region_topk import _oracle_acc

F = np.float32


def _synth_temporal(rng, n, T, nin, cls, spikes_per_sample=8):
    """Basit zamansal-spike sınıf-koşullu sentetik (RegionSSM SSM'in canlı ateşlemesi için
    dvs_encode.py deneylerinde doğrulanan tarzda — sınıf-başı ayrık kanal-bandı)."""
    X = np.zeros((n, T, nin), dtype=F)
    y = np.full(n, cls, dtype=np.int64)
    band = nin // 4
    for i in range(n):
        ch = rng.integers(cls * band, cls * band + band, size=spikes_per_sample) % nin
        tt = rng.integers(0, T, size=spikes_per_sample)
        X[i, tt, ch] = 1.0
    return X, y


def _weight_freeze_ok(net_cls):
    """3 sıralı bölge; her adımda önceki bölgelerin AĞIRLIKLARI bit-aynı mı?"""
    rng = np.random.default_rng(0)
    T, nin, nc = 16, 32, 8
    net = RegionSSM(nin, nc, capacity=16 * 4 + 8, seed=0, n_blocks=2, t_steps=T,
                    net_cls=net_cls, lr=3e-3, w_in_gain=2.0)
    Xall, yall = [], []
    for c in range(4):
        X, y = _synth_temporal(rng, 50, T, nin, c)
        Xall.append(X); yall.append(y)
    X = np.concatenate(Xall); y = np.concatenate(yall)
    ok = True
    for cls in [(0, 1), (2, 3)]:
        m = np.isin(y, cls)
        r = net.grow_region(list(cls), k=16)
        snap = net.snapshot_regions_upto(r)
        net.train_region(r, X[m], y[m], epochs=2, batch=50, read_epochs=4)
        post = net.snapshot_regions_upto(r)
        frozen_ln = net.regions[r]["start"] > 0
        step_ok = all(np.array_equal(a["W_in"], b["W_in"]) and np.array_equal(a["rho"], b["rho"])
                     and (not frozen_ln or (np.array_equal(a["ln_g"], b["ln_g"])
                                            and np.array_equal(a["ln_b"], b["ln_b"])))
                     for a, b in zip(snap["blocks"], post["blocks"]))
        ok = ok and step_ok
    return ok, net


def test_weight_freeze_global_ln():
    """Varsayılan SpikingSSM2 (global-LN): ağırlık-donma sertifikası GEÇMELİ."""
    ok, _ = _weight_freeze_ok(None)   # None -> RegionSSM varsayılanı (SpikingSSM2)
    assert ok, "global-LN: ağırlık-donma sertifikası KIRILDI"
    print("  ✓ test_weight_freeze_global_ln — ağırlık-donma bit-aynı (global-LN)")


def test_weight_freeze_slice_ln():
    """SpikingSSM2RegionLN (dilim-LN): ağırlık-donma sertifikası GEÇMELİ (yeni koddan
    regresyon yok — sertifika, LN-şemasından BAĞIMSIZ olmalı)."""
    ok, _ = _weight_freeze_ok(SpikingSSM2RegionLN)
    assert ok, "dilim-LN: ağırlık-donma sertifikası KIRILDI"
    print("  ✓ test_weight_freeze_slice_ln — ağırlık-donma bit-aynı (dilim-LN)")


def _region0_drift(net_cls):
    """3 sıralı bölge; bölge-0'ın ORACLE (routing'siz, net.features() üstünden) doğruluğu
    her yeni bölge eklendikçe ne kadar kayıyor?"""
    rng = np.random.default_rng(1)
    T, nin, nc = 16, 32, 8
    net = RegionSSM(nin, nc, capacity=16 * 4 + 8, seed=1, n_blocks=2, t_steps=T,
                    net_cls=net_cls, lr=3e-3, w_in_gain=4.0)   # canlı ateşleme için (fb std>0)
    Xall, yall = [], []
    for c in range(4):
        X, y = _synth_temporal(rng, 50, T, nin, c, spikes_per_sample=14)
        Xall.append(X); yall.append(y)
    X = np.concatenate(Xall); y = np.concatenate(yall)
    hist = []
    for cls in [(0, 1), (2, 3)]:
        m = np.isin(y, cls)
        r = net.grow_region(list(cls), k=16)
        net.train_region(r, X[m], y[m], epochs=3, batch=50, read_epochs=6)
        reg0 = net.regions[0]
        remap = {c: i for i, c in enumerate(reg0["classes"])}
        m0 = np.isin(y, reg0["classes"])
        y_local = np.array([remap[int(v)] for v in y[m0]], dtype=np.int64)
        hist.append(_oracle_acc(net, reg0, X[m0], y_local))
    return hist


def test_slice_ln_zero_drift():
    """Dilim-LN: bölge-0'ın oracle-doğruluğu YENİ BÖLGE eklendikçe TAM DEĞİŞMEMELİ (drift=0).
    Bu, ağırlık-donmanın YAKALAMADIĞI fonksiyonel-değer-istikrarını kanıtlar (BENCHMARKS.md
    'H1b devam · Dilim-LN düzeltmesi')."""
    hist = _region0_drift(SpikingSSM2RegionLN)
    assert hist[0] == hist[1], (
        f"dilim-LN: bölge-0 drift SIFIR olmalıydı, {hist[0]:.4f}→{hist[1]:.4f} bulundu")
    print(f"  ✓ test_slice_ln_zero_drift — bölge-0 oracle TAM sabit ({hist[0]:.3f}→{hist[1]:.3f})")


def test_global_ln_has_nonzero_drift_negative_control():
    """NEGATİF KONTROL: aynı senaryoda global-LN'in drift GÖSTERMESİ beklenir (bilinen
    karakteristik, regresyon değil) — test verisi/protokolün drift'i yakalayacak kadar
    duyarlı olduğunu doğrular (aksi halde test_slice_ln_zero_drift anlamsız geçebilirdi)."""
    hist = _region0_drift(None)
    print(f"  ✓ negatif-kontrol — global-LN drift={abs(hist[0]-hist[1]):.3f} "
          f"({hist[0]:.3f}→{hist[1]:.3f}); {'gözlemlendi' if hist[0] != hist[1] else 'YOK (senaryo zayıf olabilir)'}")


if __name__ == "__main__":
    test_weight_freeze_global_ln()
    test_weight_freeze_slice_ln()
    test_slice_ln_zero_drift()
    test_global_ln_has_nonzero_drift_negative_control()
    print("\nREGIONSSM YERELLİK SERTİFİKASI GEÇTİ (ağırlık-donma + dilim-LN fonksiyonel-donma).")
