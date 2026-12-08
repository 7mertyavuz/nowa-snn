"""
merge.py — GrowingNet (nörogenez + e-prop) için izole birim testleri.

merge.py'nin kendi `main()`'i uçtan uca "Büyük Birleşme" kapısıdır (büyüyen ağ
sabit-küçüğü geçer mi). Bu dosya AYNI mekanizmayı parçalarına ayırır: büyümenin
eski ağırlığı koruduğu, öz-bağlantının hiç açılmadığı, learn=False'ta ağırlığın
donduğu, kapasitenin aşılamadığı. Bir şey bozulunca hangi parçanın sorumlu
olduğu doğrudan görünsün diye.
"""
import numpy as np

from merge import GrowingNet, make_task, relu


# --- yardımcı --------------------------------------------------------------
def _tiny_task(M=8, C=3, n_in=6, T=12):
    """Küçük, hızlı görev + ona uyan dec_mask (son 4 adım karar penceresi)."""
    rng = np.random.default_rng(0)
    X = np.zeros((M, T, n_in))
    pat = (rng.random((M, n_in)) < 0.4).astype(np.float64)
    for t in range(T - 5):
        X[:, t, :] = pat
    target = np.zeros((M, C))
    target[np.arange(M), rng.integers(0, C, M)] = 1.0
    dec = np.zeros(T)
    dec[-4:] = 1.0
    return X, target, dec, n_in, C


# --- relu ------------------------------------------------------------------
def test_relu_clamps_negatives():
    x = np.array([-2.0, -0.1, 0.0, 0.5, 3.0])
    assert np.array_equal(relu(x), np.array([0.0, 0.0, 0.0, 0.5, 3.0]))


# --- büyüme (nörogenez) ----------------------------------------------------
def test_grow_increases_active_count():
    net = GrowingNet(n_in=6, n_out=3, capacity=16, seed=0)
    assert net.n == 0
    net.grow(5)
    assert net.n == 5 and net.pool.n_active == 5


def test_grow_is_capped_by_capacity():
    """Kapasite bir bütçedir: daha fazlasını istemek sessizce tavanda durmalı."""
    net = GrowingNet(n_in=6, n_out=3, capacity=4, seed=0)
    net.grow(10)
    assert net.n == 4


def test_grow_incremental_equals_bulk_count():
    a = GrowingNet(n_in=6, n_out=3, capacity=16, seed=0); a.grow(8)
    b = GrowingNet(n_in=6, n_out=3, capacity=16, seed=0)
    for _ in range(4):
        b.grow(2)
    assert a.n == b.n == 8


def test_grow_preserves_existing_weights():
    """Nörogenezin çekirdek sözleşmesi: yeni nöron eklemek ESKİ bilgiyi silmez."""
    net = GrowingNet(n_in=6, n_out=3, capacity=16, seed=0)
    net.grow(4)
    before = net.W[:4, :net.n_in + 4].copy()
    net.grow(4)
    after = net.W[:4, :net.n_in + 4]
    assert np.array_equal(before, after)


def test_grow_never_creates_self_connection():
    """Öz-bağlantı yok — büyüme turlarından sonra da diyagonal tam sıfır."""
    net = GrowingNet(n_in=6, n_out=3, capacity=16, seed=1)
    for _ in range(4):
        net.grow(3)
    n, nin = net.n, net.n_in
    diag = np.array([net.W[i, nin + i] for i in range(n)])
    assert np.all(diag == 0.0)


def test_grow_wires_new_neuron_in_both_directions():
    """Yeni nöron hem giriş almalı (satırı) hem çıkış vermeli (sütunu) — izole kalmamalı."""
    net = GrowingNet(n_in=6, n_out=3, capacity=16, seed=2)
    net.grow(3)
    idx = net.n                                   # birazdan eklenecek slot
    net.grow(1)
    nin = net.n_in
    assert np.any(net.W[idx, :nin] != 0.0)        # girişten yeni nörona
    assert np.any(net.W[:idx, nin + idx] != 0.0)  # yeni nörondan eskilere
    assert np.any(net.W_out[:, idx] != 0.0)       # yeni nörondan okuma başına


# --- run() sözleşmesi ------------------------------------------------------
def test_run_return_contract():
    X, target, dec, n_in, C = _tiny_task()
    net = GrowingNet(n_in, C, capacity=8, seed=0); net.grow(8)
    acc, loss, rate = net.run(X, target, dec, learn=False)
    assert 0.0 <= acc <= 1.0
    assert loss >= 0.0 and np.isfinite(loss)
    assert 0.0 <= rate <= 1.0


def test_learn_false_freezes_weights():
    X, target, dec, n_in, C = _tiny_task()
    net = GrowingNet(n_in, C, capacity=8, seed=0); net.grow(8)
    before_W, before_O = net.W.copy(), net.W_out.copy()
    net.run(X, target, dec, learn=False)
    assert np.array_equal(net.W, before_W)
    assert np.array_equal(net.W_out, before_O)


def test_learn_true_updates_weights():
    X, target, dec, n_in, C = _tiny_task()
    net = GrowingNet(n_in, C, capacity=8, seed=0); net.grow(8)
    before = net.W_out.copy()
    net.run(X, target, dec, learn=True)
    assert not np.array_equal(net.W_out, before)


def test_self_connection_stays_zero_after_learning():
    """Öğrenme diyagonali açmamalı (_run içinde açıkça sıfırlanıyor)."""
    X, target, dec, n_in, C = _tiny_task()
    net = GrowingNet(n_in, C, capacity=8, seed=0); net.grow(8)
    for _ in range(5):
        net.run(X, target, dec, learn=True)
    nin = net.n_in
    assert np.all([net.W[i, nin + i] == 0.0 for i in range(net.n)])


def test_run_is_deterministic_for_same_seed():
    X, target, dec, n_in, C = _tiny_task()
    outs = []
    for _ in range(2):
        net = GrowingNet(n_in, C, capacity=8, seed=3); net.grow(8)
        for _ in range(3):
            out = net.run(X, target, dec, learn=True)
        outs.append(out)
    assert outs[0] == outs[1]


def test_firing_rate_stays_bounded_while_training():
    """Homeostatik düzenlileştirme: eğitim boyunca ateşleme patlamamalı."""
    X, target, dec, n_in, C = _tiny_task()
    net = GrowingNet(n_in, C, capacity=12, seed=0); net.grow(12)
    for _ in range(20):
        _, _, rate = net.run(X, target, dec, learn=True)
        assert np.isfinite(rate) and rate < 0.9


def test_learning_reduces_loss():
    """Yön testi: e-prop birkaç epoch'ta kaybı düşürmeli."""
    X, target, dec, n_in, C = _tiny_task(M=12, C=3)
    net = GrowingNet(n_in, C, capacity=24, seed=5); net.grow(24)
    first = net.run(X, target, dec, learn=True)[1]
    for _ in range(60):
        last = net.run(X, target, dec, learn=True)[1]
    assert last < first


def test_growth_opens_capacity():
    """merge.py'nin manşeti, izole: büyüyen ağ sabit-küçüğü GEÇMELİ."""
    X, target, dec, n_in, C = make_task(M=24, C=4, n_in=16, T=40, seed=3)

    small = GrowingNet(n_in, C, capacity=4, seed=3); small.grow(4)
    grown = GrowingNet(n_in, C, capacity=32, seed=3); grown.grow(4)
    for ep in range(160):
        small.run(X, target, dec, learn=True)
        acc_g, _, _ = grown.run(X, target, dec, learn=True)
        if ep in (40, 80) and grown.n < 32:      # kapasite-tetikli nörogenez
            grown.grow(14)
    acc_s, _, _ = small.run(X, target, dec, learn=False)
    acc_g, _, _ = grown.run(X, target, dec, learn=False)
    assert grown.n > small.n
    assert acc_g > acc_s


# --- make_task -------------------------------------------------------------
def test_make_task_shapes_and_onehot():
    X, target, dec, n_in, C = make_task(M=10, C=4, n_in=12, T=30, seed=0)
    assert X.shape == (10, 30, 12)
    assert target.shape == (10, 4)
    assert np.all(target.sum(axis=1) == 1.0)      # tam one-hot
    assert dec.shape == (30,) and dec.sum() > 0


def test_make_task_decision_window_is_after_cue():
    """Karar penceresi ipucu penceresinden SONRA olmalı (görev bellek gerektirsin)."""
    X, _, dec, _, _ = make_task(M=6, C=3, n_in=8, T=40, seed=1)
    cue_last = np.max(np.nonzero(X.sum(axis=(0, 2)))[0])
    dec_first = np.min(np.nonzero(dec)[0])
    assert dec_first > cue_last
