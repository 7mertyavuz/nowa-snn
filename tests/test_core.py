"""
core.py — NeuronPool, SynapseStore, Network için izole birim testleri.

core.py'nin kendi _self_test()'i uçtan uca omurgayı doğrular; bu dosya AYNI
değişmezleri parçalara ayırıp izole eder (O(1) genesis/apoptoz, hayalet-bağsız
budama, CSR derleme, Dale magnitude, adım kararlılığı) — bir şey bozulunca hangi
birimin sorumlu olduğu doğrudan görünsün diye.
"""
import numpy as np
import pytest

from core import CapacityError, NeuronPool, SynapseStore, Network


# --- NeuronPool ------------------------------------------------------------
def test_pool_add_activates_slot():
    p = NeuronPool(5, seed=0)
    idx = p.add()
    assert p.alive[idx]
    assert p.n_active == 1


def test_pool_freelist_reuses_slot_o1():
    """Apoptoz sonrası slot free-list'e döner ve bir sonraki genesis onu yeniden kullanır."""
    p = NeuronPool(10, seed=0)
    ids = [p.add() for _ in range(5)]
    p.remove(ids[2])
    reused = p.add()
    assert reused == ids[2]
    assert p.n_active == 5


def test_pool_capacity_error_when_full():
    p = NeuronPool(3, seed=0)
    for _ in range(3):
        p.add()
    with pytest.raises(CapacityError):
        p.add()


def test_pool_remove_idempotent():
    p = NeuronPool(4, seed=0)
    idx = p.add()
    p.remove(idx)
    p.remove(idx)                                 # ikinci kez patlamadan geçmeli
    assert p.n_active == 0


def test_pool_sign_vector_dale():
    p = NeuronPool(6, seed=2, p_inhibitory=0.5)
    for _ in range(6):
        p.add()
    sign = p.sign_vector()
    assert set(np.unique(sign)).issubset({-1.0, 1.0})
    assert np.all(sign[p.is_inhibitory] == -1.0)
    assert np.all(sign[~p.is_inhibitory] == 1.0)


def test_pool_active_indices():
    p = NeuronPool(8, seed=0)
    ids = [p.add() for _ in range(4)]
    p.remove(ids[1])
    assert set(p.active_indices().tolist()) == {ids[0], ids[2], ids[3]}


# --- SynapseStore ----------------------------------------------------------
def test_synapse_add_updates_nnz():
    s = SynapseStore(5, row_cap=8)
    s.add_synapse(0, 1, 0.5)
    s.add_synapse(0, 2, 0.3)
    assert s.nnz == 2
    assert s.row_len[0] == 2


def test_synapse_remove():
    s = SynapseStore(5, row_cap=8)
    s.add_synapse(0, 1, 0.5)
    s.add_synapse(0, 2, 0.3)
    assert s.remove_synapse(0, 1) is True
    assert s.remove_synapse(0, 99) is False      # olmayan sinaps
    assert s.nnz == 1


def test_synapse_row_capacity_error():
    s = SynapseStore(5, row_cap=2)
    s.add_synapse(0, 1, 0.1)
    s.add_synapse(0, 2, 0.1)
    with pytest.raises(CapacityError):
        s.add_synapse(0, 3, 0.1)


def test_prune_removes_fanout_and_fanin():
    """Apoptoz HEM giden HEM gelen sinapsları silmeli — hayalet bağ kalmamalı."""
    s = SynapseStore(10, row_cap=8)
    s.add_synapse(0, 1, 0.5)                      # fan-out
    s.add_synapse(0, 2, 0.3)                      # fan-out
    s.add_synapse(3, 0, 0.7)                      # fan-in
    assert s.nnz == 3
    s.prune_neuron(0)
    assert s.nnz == 0


def test_compile_produces_valid_csr():
    s = SynapseStore(4, row_cap=8)
    s.add_synapse(0, 1, 0.5)
    s.add_synapse(0, 3, 0.2)
    s.add_synapse(2, 1, 0.9)
    nnz = s.compile()
    assert nnz == 3
    assert s._indptr.shape == (5,)               # capacity + 1
    assert s._indptr[-1] == 3
    assert s._indices.shape == (3,)
    assert s._data.shape == (3,)
    assert not s.dirty


def test_propagate_accumulates_weight():
    s = SynapseStore(4, row_cap=8)
    s.add_synapse(0, 1, 0.5)
    s.add_synapse(0, 2, 0.25)
    out = np.zeros(4, dtype=np.float32)
    s.propagate(np.array([0]), out)
    assert np.isclose(out[1], 0.5)
    assert np.isclose(out[2], 0.25)


def test_apply_scaling_keeps_weights_nonnegative():
    """Homeostatik ölçekleme sonrası magnitude negatif olamaz (Dale invaryantı)."""
    s = SynapseStore(6, row_cap=6)
    for src in range(6):
        for dst in range(6):
            if src != dst:
                s.add_synapse(src, dst, 0.5)
    for _ in range(20):
        s.apply_scaling(np.full(6, 0.3, np.float32), target_rate=0.9)
    s.compile()
    assert np.all(s._data >= 0)


# --- Network ---------------------------------------------------------------
def test_connect_stores_magnitude():
    """Dale: connect negatif ağırlığı MAGNITUDE (abs) olarak saklamalı."""
    net = Network(5, seed=0)
    a, b = net.grow_neuron(), net.grow_neuron()
    net.connect(a, b, -0.8)
    net.syn.compile()
    assert np.all(net.syn._data >= 0)
    assert np.isclose(net.syn._data.max(), 0.8)


def test_step_returns_fired_indices():
    net = Network(20, seed=0)
    for _ in range(10):
        net.grow_neuron()
    ext = np.zeros(20, dtype=np.float32)
    ext[net.pool.active_indices()[0]] = 5.0
    fired = net.step(ext)
    assert isinstance(fired, np.ndarray)
    assert np.all(np.isin(fired, net.pool.active_indices()))


def test_network_stable_no_blowup():
    """200 adım boyunca ortalama ateşleme hızı sınırlı kalmalı (patlama yok)."""
    net = Network(20, seed=0)
    for _ in range(10):
        net.grow_neuron()
    for i in range(9):
        net.connect(i, i + 1, 0.4)
    ext = np.zeros(20, dtype=np.float32)
    ext[0] = 2.0
    spikes = 0
    for step in range(200):
        spikes += len(net.step(ext if step < 5 else None))
    mean_rate = spikes / (200 * max(net.pool.n_active, 1))
    assert np.isfinite(mean_rate) and mean_rate < 0.5


def test_kill_neuron_clears_synapses_and_recurrent():
    net = Network(10, seed=0)
    ids = [net.grow_neuron() for _ in range(3)]
    net.connect(ids[0], ids[1], 0.5)
    net.connect(ids[1], ids[0], 0.5)
    net.kill_neuron(ids[1])
    assert not net.pool.alive[ids[1]]
    assert net.syn.nnz == 0                       # ilgili tüm sinapslar gitti
    assert net._rec[ids[1]] == 0.0
