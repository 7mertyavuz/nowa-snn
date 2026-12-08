"""
encoder.py — SensoryEncoder + discrimination_retention için izole birim testleri.

Her kodlamanın DAVRANIŞSAL değişmezini ayrı ayrı doğrular (rate monotonluğu,
latency sıralaması, population kazananı, zscore_topk boyut-bağımsız seyrekliği).
core.py/eprop.py'den bağımsız — yalnız NumPy + encoder.
"""
import numpy as np
import pytest

from encoder import SensoryEncoder, discrimination_retention


@pytest.fixture
def enc():
    return SensoryEncoder(seed=0)


# --- rate / Poisson --------------------------------------------------------
def test_rate_shape_and_binary(enc):
    x = np.array([[0.2, 0.8], [0.5, 0.1]])
    spikes = enc.rate(x, T=25)
    assert spikes.shape == (2, 25, 2)
    assert set(np.unique(spikes)).issubset({0.0, 1.0})


def test_rate_monotonic_in_intensity(enc):
    inten = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]])
    counts = enc.rate(inten, T=200, max_rate=0.7).sum(axis=(1, 2))
    assert np.all(np.diff(counts) >= 0)          # yoğunluk arttıkça spike azalmaz
    assert counts[0] == 0                          # x=0 hiç ateşlemez


def test_rate_deterministic_with_seed():
    x = np.array([[0.4, 0.6]])
    a = SensoryEncoder(seed=7).rate(x, T=15)
    b = SensoryEncoder(seed=7).rate(x, T=15)
    assert np.array_equal(a, b)


# --- latency / time-to-first-spike -----------------------------------------
def test_latency_single_spike_per_active_feature(enc):
    x = np.array([[0.0, 0.5, 1.0]])
    out = enc.latency(x, T=30)
    per_feature = out[0].sum(axis=0)             # her özellik için toplam spike
    assert per_feature[0] == 0                     # x=0 -> ateşleme yok
    assert per_feature[1] == 1 and per_feature[2] == 1


def test_latency_stronger_fires_earlier(enc):
    inten = np.array([[0.25], [0.5], [0.75], [1.0]])
    out = enc.latency(inten, T=40)
    first = [int(np.nonzero(out[i, :, 0])[0][0]) for i in range(4)]
    assert first[0] > first[1] > first[2] > first[3]   # güçlü uyaran daha erken


def test_latency_within_time_window(enc):
    out = enc.latency(np.array([[0.3]]), T=20)
    t = np.nonzero(out[0, :, 0])[0]
    assert 0 <= int(t[0]) <= 19


# --- population / Gaussian receptive fields --------------------------------
def test_population_returns_centers(enc):
    _, centers = enc.population(np.array([0.5]), n_neurons=10, T=5)
    assert centers.shape == (10,)
    assert np.isclose(centers[0], 0.0) and np.isclose(centers[-1], 1.0)


def test_population_winner_near_input(enc):
    for val in (0.2, 0.5, 0.8):
        pop, centers = enc.population(np.array([val]), n_neurons=16, T=80, max_rate=0.9)
        winner = centers[np.argmax(pop[0].sum(axis=0))]
        assert abs(winner - val) < 0.12          # en aktif nöron girdiye yakın


# --- zscore_topk (boyut-bağımsız gömü kodu) --------------------------------
def test_zscore_topk_shape(enc):
    emb = np.random.default_rng(0).standard_normal((4, 128))
    spikes = enc.zscore_topk(emb, n_neurons=32, k=6, T=10)
    assert spikes.shape == (4, 10, 32)


def test_zscore_topk_at_most_k_active(enc):
    """Seyreklik değişmezi: her örnekte en fazla k nöron HERHANGİ bir anda ateşler."""
    emb = np.random.default_rng(1).standard_normal((5, 64))
    proj = enc.rng.standard_normal((40, 64)) / np.sqrt(64)
    spikes = enc.zscore_topk(emb, n_neurons=40, k=8, T=50, proj=proj)
    ever_active = (spikes.sum(axis=1) > 0).sum(axis=1)   # örnek başına aktif nöron sayısı
    assert np.all(ever_active <= 8)


def test_zscore_topk_deterministic_with_fixed_proj():
    emb = np.random.default_rng(2).standard_normal((3, 96))
    proj = np.random.default_rng(3).standard_normal((24, 96)) / np.sqrt(96)
    a = SensoryEncoder(seed=5).zscore_topk(emb, 24, 5, T=12, proj=proj)
    b = SensoryEncoder(seed=5).zscore_topk(emb, 24, 5, T=12, proj=proj)
    assert np.array_equal(a, b)


def test_zscore_topk_return_proj_roundtrip(enc):
    emb = np.random.default_rng(4).standard_normal((2, 50))
    _, proj = enc.zscore_topk(emb, 16, 4, T=8, return_proj=True)
    assert proj.shape == (16, 50)


# --- discrimination_retention ----------------------------------------------
def test_retention_in_valid_range(enc):
    emb = np.random.default_rng(6).standard_normal((8, 128))
    codes = enc.zscore_topk(emb, 64, 8, T=1)[:, 0, :]
    ret = discrimination_retention(emb, codes)
    assert -1.0 <= ret <= 1.0


def test_retention_preserves_structure(enc):
    """İyi bir kod gömü ayrımını korumalı: KÜMELİ gömü (4 merkez + gürültü) ->
    top-k kod kümeleri ayırmalı, retention belirgin pozitif olmalı."""
    rng = np.random.default_rng(11)
    centers = rng.standard_normal((4, 256))
    emb = np.repeat(centers, 5, axis=0) + 0.15 * rng.standard_normal((20, 256))
    proj = enc.rng.standard_normal((64, 256)) / np.sqrt(256)
    codes = enc.zscore_topk(emb, 64, 8, T=1, proj=proj)[:, 0, :]
    assert discrimination_retention(emb, codes) > 0.3
