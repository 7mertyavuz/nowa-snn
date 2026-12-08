"""
Yerellik Sertifikası — bölge B eğitilirken bölge A'nın ağırlıkları BİT-AYNI kalmalı.

aura-mind'ın `aura certify` bit-düzeyi izolasyon kanıtının NOW-A karşılığı. RegionSNN'in
"replay'siz yapısal izolasyon" iddiasını sözde değil, ölçülü kanıtlar: yeni bir görev
(bölge) öğrenilirken (a) eski nöronların gizli ağırlıkları ve (b) eski bölgelerin
okuyucuları np.array_equal anlamında DEĞİŞMEMELİDİR.

Bu test aynı zamanda bir REGRESYON kapısıdır: Adam-momentum sızıntısı gibi gelecekteki
bir kaçak bit-farkı üretirse burada kırmızı yanar (bkz. RegionSNN momentum-sıfırlama).

Çalıştır: `python test_locality_certificate.py`  ya da  `pytest test_locality_certificate.py`
"""
import os
import sys

import _console_utf8  # noqa: F401  (import-yan-etkisi: Windows utf-8 konsol)
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from region_snn import RegionSNN

F = np.float32


def _synth(rng, centers, n, classes):
    y = rng.integers(0, len(classes), n)
    gc = np.array(classes)[y]
    X = centers[gc] + 0.25 * rng.normal(0, 1, (n, centers.shape[1])).astype(F)
    X = np.clip((X - X.min()) / (np.ptp(X) + 1e-6), 0, 1).astype(F)
    return X, gc.astype(np.int64)


def test_bit_level_isolation():
    """Her yeni bölge eğitiminden sonra önceki tüm bölgeler bit-aynı olmalı."""
    rng = np.random.default_rng(0)
    DIM, NC = 12, 6
    centers = rng.normal(0, 1, (NC, DIM)).astype(F)
    tasks = [(0, 1), (2, 3), (4, 5)]
    net = RegionSNN(DIM, NC, capacity=90, seed=0, lr=5e-3, w_in_gain=5.0, t_steps=12)

    for cls in tasks:
        Xtr, ytr = _synth(rng, centers, 400, list(cls))
        r = net.grow_region(list(cls), k=30)
        snap = net.snapshot_regions_upto(r)              # eğitimden ÖNCE
        net.train_region(r, Xtr, ytr, epochs=2, batch=100, read_epochs=4)
        post = net.snapshot_regions_upto(r)              # eğitimden SONRA

        assert np.array_equal(snap["hidden"], post["hidden"]), (
            f"gizli katman sızıntısı: bölge {r} eğitimi eski nöronları bozdu")
        for j, (a, b) in enumerate(zip(snap["readouts"], post["readouts"])):
            assert np.array_equal(a, b), (
                f"okuyucu sızıntısı: bölge {r} eğitimi bölge {j} okuyucusunu bozdu")


def test_growth_freezes_old_recurrent_inputs():
    """grow(n_frozen): yeni nöronun eski nöronlara giden geri-bağı 0 olmalı."""
    rng = np.random.default_rng(1)
    DIM, NC = 8, 4
    centers = rng.normal(0, 1, (NC, DIM)).astype(F)
    net = RegionSNN(DIM, NC, capacity=40, seed=1, lr=5e-3, w_in_gain=5.0, t_steps=10)

    X0, y0 = _synth(rng, centers, 300, [0, 1])
    net.grow_region([0, 1], k=15)
    net.train_region(0, X0, y0, epochs=2, batch=100, read_epochs=3)
    start = net.net.n                                     # bölge 1'in başlangıcı
    net.grow_region([2, 3], k=15)
    nin = net.n_in
    # yeni nöronların (>=start) eski nöronlara (<start) giden sütunları 0 mı?
    new_to_old = net.net.W[:start, nin + start:nin + net.net.n]
    assert np.all(new_to_old == 0.0), "yeni→eski geri-bağ sızıntısı (izolasyon deliği)"


if __name__ == "__main__":
    test_bit_level_isolation()
    print("✓ test_bit_level_isolation — eski bölgeler bit-aynı")
    test_growth_freezes_old_recurrent_inputs()
    print("✓ test_growth_freezes_old_recurrent_inputs — yeni→eski geri-bağ = 0")
    print("\nYERELLİK SERTİFİKASI GEÇTİ (replay'siz yapısal izolasyon kanıtlı).")
