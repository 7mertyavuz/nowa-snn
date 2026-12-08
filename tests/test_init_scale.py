"""K1b — init ölçeği ön-tahsis havuzuna bağlı OLMAMALI (`NOWA_INIT_SCALE=pool|ref`).

NEDEN (K1, 2026-07-27; engineering methodology contract tuzak 11). `SpikingSSM2` blok i>0'ın fan-in'ini
ön-tahsis havuzu olarak alır (`m_in = capacity`) ve yeni kanalı `s_in = gin/√m_in`
ile init eder. Havuz bir MUHASEBE parametresidir (kaç slot ayrıldığı), modelin bir
özelliği değil — ama ölçeğe giriyordu. Sonuç: `run_adaptive` (cap = 768) ile
`run_fixed` (cap = sum(blocks) ≈ 512) AYNI mimariyi %22,5 farklı ağırlıkla
başlatıyordu (√(768/512) = 1.2247). Bu, eğitim-bütçesi confound'uyla aynı sınıftan
bir protokol asimetrisidir ve adaptive'i içeren HER karşılaştırmaya biner.

BU TEST İKİ ŞEYİ BİRDEN ÇİVİLER:
  1. `ref` modunda aynı mimari + farklı havuz → init ölçeği AYNI (asimetri yok).
  2. `pool` modunda FARKLI (√ oranı kadar) → varsayılan geriye-uyumlu, yani geçmiş
     sayılar aynı komutla üretilebilir. Bir gün varsayılan `ref` yapılırsa bu test
     kırılır ve o kararın bilinçli verilmesini zorlar.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))

pytest.importorskip("numpy")
from spiking_ssm2 import SpikingSSM2, to_np  # noqa: E402  (to_np: CuPy→NumPy köprüsü)

N_IN, N_OUT, BLOCKS = 32, 4, 2
CAP_A, CAP_F = 768, 512           # adaptive havuzu vs fixed havuzu (gerçek koşum değerleri)
GROWN = 64                        # iki ağda da AYNI mimari (aynı sayıda kanal)


def _net(cap, mode, seed=0):
    return SpikingSSM2(N_IN, N_OUT, capacity=cap, n_blocks=BLOCKS, seed=seed,
                       w_in_gain=1.0, init_scale=mode)


def test_ref_mode_init_scale_is_pool_independent():
    """1. AYNI mimari + FARKLI havuz → `ref` modunda init ölçeği AYNI."""
    a, f = _net(CAP_A, "ref"), _net(CAP_F, "ref")
    assert a.init_sigma(1) == f.init_sigma(1), "ref modunda havuz ölçeğe sızıyor"
    # blok 0 GERÇEK fan-in'dir (n_in) — iki modda da havuzdan bağımsız olmalı
    assert a.init_sigma(0) == f.init_sigma(0) == 1.0 / np.sqrt(N_IN)


def test_pool_mode_is_backward_compatible_and_asymmetric():
    """2. Varsayılan (`pool`) ESKİ davranış: havuz oranının karekökü kadar fark."""
    a, f = _net(CAP_A, "pool"), _net(CAP_F, "pool")
    assert a.init_sigma(1) == pytest.approx(1.0 / np.sqrt(CAP_A))
    assert f.init_sigma(1) == pytest.approx(1.0 / np.sqrt(CAP_F))
    ratio = f.init_sigma(1) / a.init_sigma(1)
    assert ratio == pytest.approx(np.sqrt(CAP_A / CAP_F), rel=1e-6)   # 1.2247 = K1 bulgusu
    assert ratio > 1.2, "K1'in ölçtüğü %22,5'lik asimetri kayboldu — bulguyu doğrula"


def test_default_mode_is_pool():
    """Varsayılan GERİYE UYUMLU olmalı: bayrak verilmezse eski davranış."""
    old = os.environ.pop("NOWA_INIT_SCALE", None)
    try:
        assert SpikingSSM2(N_IN, N_OUT, capacity=CAP_F, n_blocks=BLOCKS).init_scale == "pool"
    finally:
        if old is not None:
            os.environ["NOWA_INIT_SCALE"] = old


def test_env_var_selects_mode():
    """CLI/env köprüsü: `NOWA_INIT_SCALE=ref` yapıcı argümanı olmadan da çalışsın."""
    old = os.environ.get("NOWA_INIT_SCALE")
    os.environ["NOWA_INIT_SCALE"] = "ref"
    try:
        net = SpikingSSM2(N_IN, N_OUT, capacity=CAP_A, n_blocks=BLOCKS)
        assert net.init_scale == "ref"
        assert net.init_sigma(1) == pytest.approx(1.0 / np.sqrt(net.init_ref))
    finally:
        if old is None:
            os.environ.pop("NOWA_INIT_SCALE", None)
        else:
            os.environ["NOWA_INIT_SCALE"] = old


def test_grow_actually_uses_the_declared_sigma():
    """`init_sigma` yalnız bir rapor DEĞİL — `grow()` gerçekten onu kullanmalı.
    Ampirik: büyütülen kanalların ağırlık std'si beklenen σ'ya oturmalı (n büyük)."""
    for mode in ("pool", "ref"):
        net = _net(CAP_A, mode, seed=3)
        net.grow(GROWN)
        w = to_np(net.blocks[1]["W_in"][:, :GROWN])            # (m_in, GROWN); GPU'de de çalışır
        assert w.size > 20000                                   # std hatası < %1
        assert float(w.std()) == pytest.approx(net.init_sigma(1), rel=0.03), mode


def test_ref_mode_removes_asymmetry_end_to_end():
    """K1a'nın kontrolünün kalıcı hâli: iki farklı havuz, AYNI mimari →
    `ref` modunda ampirik ağırlık ölçeği eşleşir, `pool` modunda eşleşmez."""
    def std_of(cap, mode):
        net = _net(cap, mode, seed=7)
        net.grow(GROWN)
        return float(to_np(net.blocks[1]["W_in"][:, :GROWN]).std())

    r = std_of(CAP_A, "ref") / std_of(CAP_F, "ref")
    p = std_of(CAP_A, "pool") / std_of(CAP_F, "pool")
    assert r == pytest.approx(1.0, abs=0.03), "ref modunda havuz hâlâ ölçeğe sızıyor"
    assert p == pytest.approx(np.sqrt(CAP_F / CAP_A), abs=0.03), "pool modu değişmiş"
