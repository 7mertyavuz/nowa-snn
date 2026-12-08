"""
eprop.py — Adam, EpropNet, make_task için izole birim testleri.

e-prop kuralının SAYISAL doğrulaması benchmarks/tests_equiv.py'de (gradyan
özdeşliği). Burada amaç farklı: sınıfların YAPISAL sözleşmesini ve öğrenmenin
yönünü izole test etmek — init şekilleri, Dale/öz-bağlantı değişmezleri,
learn=False'ta ağırlık sabitliği, birkaç epoch'ta MSE düşüşü.
"""
import numpy as np
import pytest

from eprop import Adam, EpropNet, make_task


# --- Adam ------------------------------------------------------------------
def test_adam_minimizes_quadratic():
    """0.5*w^2 minimizasyonu (grad = w). Adam adımları w'yi 0'a taşımalı."""
    w = np.array([5.0, -3.0])
    opt = Adam(w.shape, lr=0.1)
    for _ in range(500):
        w = opt.step(w, w.copy())                # gradyan = w
    assert np.all(np.abs(w) < 0.5)


def test_adam_shapes_and_step_count():
    opt = Adam((3, 4), lr=1e-3)
    w = np.zeros((3, 4))
    w = opt.step(w, np.ones((3, 4)))
    assert w.shape == (3, 4)
    assert opt.t == 1
    assert np.all(w < 0)                          # pozitif gradyan -> ağırlık azalır


# --- EpropNet init değişmezleri --------------------------------------------
@pytest.fixture
def net():
    return EpropNet(n_in=10, n_rec=20, n_out=2, seed=0)


def test_weight_shapes(net):
    assert net.W_in.shape == (20, 10)
    assert net.W_rec.shape == (20, 20)
    assert net.W_out.shape == (2, 20)


def test_no_self_recurrence(net):
    assert np.all(np.diag(net.W_rec) == 0.0)     # öz-bağlantı yok


def test_leak_constants_in_unit_interval(net):
    assert 0.0 < net.alpha < 1.0
    assert 0.0 < net.kappa < 1.0


# --- run_epoch sözleşmesi ---------------------------------------------------
def test_run_epoch_return_contract(net):
    x, target = make_task(T=50, n_in=10, seed=0)
    mse, y_log, rate = net.run_epoch(x, target, learn=False)
    assert np.isscalar(mse) and mse >= 0
    assert y_log.shape == (50, 2)
    assert 0.0 <= rate <= 1.0


def test_learn_false_freezes_weights(net):
    x, target = make_task(T=50, n_in=10, seed=0)
    before = net.W_rec.copy()
    net.run_epoch(x, target, learn=False)
    assert np.array_equal(net.W_rec, before)     # öğrenme yoksa ağırlık değişmez


def test_learn_true_updates_weights(net):
    x, target = make_task(T=50, n_in=10, seed=0)
    before = net.W_out.copy()
    net.run_epoch(x, target, learn=True)
    assert not np.array_equal(net.W_out, before)


def test_eprop_reduces_loss():
    """Yön testi: birkaç epoch e-prop MSE'yi belirgin düşürmeli (kural çalışıyor)."""
    x, target = make_task(T=200, n_in=20, seed=1)
    net = EpropNet(n_in=20, n_rec=80, n_out=1, lr=3e-3, seed=2)
    init = net.run_epoch(x, target, learn=True)[0]
    for _ in range(120):
        final = net.run_epoch(x, target, learn=True, reg_rate=1e-4)[0]
    assert final < 0.5 * init


def test_recurrent_diagonal_stays_zero_after_learning(net):
    x, target = make_task(T=40, n_in=10, seed=0)
    for _ in range(5):
        net.run_epoch(x, target, learn=True)
    assert np.all(np.diag(net.W_rec) == 0.0)     # güncelleme sonrası da diyagonal 0


# --- make_task -------------------------------------------------------------
def test_make_task_shapes():
    x, y = make_task(T=120, n_in=15, seed=0)
    assert x.shape == (120, 15)
    assert y.shape == (120, 1)


def test_make_task_target_normalized():
    _, y = make_task(T=200, n_in=20, seed=3)
    assert np.isclose(np.max(np.abs(y)), 1.0)    # hedef [-1,1]'e normalize


def test_make_task_one_spike_per_input_neuron():
    x, _ = make_task(T=200, n_in=20, seed=0)
    assert np.all(x.sum(axis=0) == 1.0)          # her input nöronu tam 1 kez ateşler
