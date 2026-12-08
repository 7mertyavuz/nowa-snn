"""
continual.py — ContinualNet (GROW-PROTECT sürekli öğrenme) için izole birim testleri.

continual.py'nin kendi `main()`'i uçtan uca kapıdır: "sabit ağ A'yı unutur,
GROW-PROTECT korur". Bu dosya o sonucun DAYANDIĞI mekanizmayı izole eder —
izolasyonun gerçekten kurulduğu (dondurulmuş nöronlar yeni nörondan giriş
almaz, eski head'ler yeni nöronu görmez) ve dondurmanın gerçekten donduğu
(n_frozen satırları bit düzeyinde değişmez). Kapı kırmızıya dönerse hangi
parçanın çöktüğü doğrudan görünür.
"""
import numpy as np

from continual import ContinualNet, make_task, relu, train


def _net(n_in=8, n_out=3, capacity=12, n_tasks=2, seed=0):
    return ContinualNet(n_in, n_out, capacity=capacity, n_tasks=n_tasks, seed=seed)


def _tiny_task(M=8, C=3, n_in=8, T=40, seed=0):
    return make_task(M, C, n_in, T, seed)


# --- relu ------------------------------------------------------------------
def test_relu_clamps_negatives():
    assert np.array_equal(relu(np.array([-1.0, 0.0, 2.0])), np.array([0.0, 0.0, 2.0]))


# --- kurulum ---------------------------------------------------------------
def test_init_allocates_one_head_per_task():
    net = _net(n_tasks=3)
    assert len(net.heads) == 3
    assert all(h.shape == (net.n_out, net.cap) for h in net.heads)
    assert net.n == 0


def test_grow_increases_count_and_respects_capacity():
    net = _net(capacity=5)
    net.grow(3)
    assert net.n == 3
    net.grow(10)
    assert net.n == 5                              # kapasite tavanı


def test_grow_never_creates_self_connection():
    net = _net(capacity=12, seed=1)
    net.grow(6)
    nin = net.n_in
    assert np.all([net.W[i, nin + i] == 0.0 for i in range(net.n)])


def test_grow_zeroes_new_column_in_existing_heads():
    """Yeni nöron, ESKİ görevlerin okuma başlarına sızmamalı (head sütunu 0)."""
    net = _net(capacity=12, n_tasks=2, seed=0)
    net.grow(4)
    net.heads[0][:, :4] = 0.7                      # A görevi bir şey öğrenmiş gibi
    idx = net.n
    net.grow(2, n_frozen=4)
    assert np.all(net.heads[0][:, idx:net.n] == 0.0)
    assert np.all(net.heads[0][:, :4] == 0.7)      # eski sütunlar korunmuş


# --- İZOLASYON: nörogenezin sözleşmesi -------------------------------------
def test_growth_isolates_frozen_neurons_from_new_input():
    """Dondurulmuş (eski) nöronlar YENİ nörondan giriş ALMAMALI — geri-bağ = 0.

    continual.py'nin koruma iddiasının tam kalbi: yeni devre eskiyi okuyabilir,
    ama eskiye yazamaz.
    """
    net = _net(capacity=16, seed=2)
    net.grow(6)
    n_frozen = net.n
    net.grow(4, n_frozen=n_frozen)
    nin = net.n_in
    for new_idx in range(n_frozen, net.n):
        assert np.all(net.W[:n_frozen, nin + new_idx] == 0.0), \
            f"yeni nöron {new_idx} dondurulmuş devreye geri-bağ kurmuş"


def test_new_neurons_can_read_old_circuit():
    """İzolasyon TEK YÖNLÜ: yeni nöronlar eskiyi OKUYABİLMELİ (aksi halde
    ileri-transfer imkânsız olurdu)."""
    net = _net(capacity=16, seed=3)
    net.grow(6)
    n_frozen = net.n
    net.grow(4, n_frozen=n_frozen)
    nin = net.n_in
    incoming = net.W[n_frozen:net.n, nin:nin + n_frozen]
    assert np.any(incoming != 0.0)


def test_grow_without_freeze_allows_backward_connections():
    """n_frozen=0 iken izolasyon uygulanmamalı (kontrol: test gerçekten
    mekanizmayı ölçüyor, her koşulda geçen boş bir iddia değil)."""
    net = _net(capacity=16, seed=4)
    net.grow(6)
    net.grow(4, n_frozen=0)
    nin = net.n_in
    back = net.W[:6, nin + 6:nin + net.n]
    assert np.any(back != 0.0)


# --- DONDURMA: eğitimin sözleşmesi -----------------------------------------
def test_training_leaves_frozen_rows_bit_identical():
    """n_frozen satırları eğitim boyunca BİT-AYNI kalmalı (gradyan sıfırlanıyor)."""
    net = _net(n_in=8, n_out=3, capacity=16, seed=5)
    net.grow(8)
    n_frozen = net.n
    net.grow(8, n_frozen=n_frozen)
    task = _tiny_task(n_in=8, seed=11)
    frozen_before = net.W[:n_frozen, :].copy()
    train(net, task, head_id=1, epochs=8, n_frozen=n_frozen)
    assert np.array_equal(net.W[:n_frozen, :], frozen_before)


def test_training_does_update_unfrozen_rows():
    """Kontrol: dondurulmamış satırlar DEĞİŞMELİ (yukarıdaki test boş olmasın)."""
    net = _net(n_in=8, n_out=3, capacity=16, seed=5)
    net.grow(8)
    n_frozen = net.n
    net.grow(8, n_frozen=n_frozen)
    task = _tiny_task(n_in=8, seed=11)
    new_before = net.W[n_frozen:net.n, :].copy()
    train(net, task, head_id=1, epochs=8, n_frozen=n_frozen)
    assert not np.array_equal(net.W[n_frozen:net.n, :], new_before)


def test_training_task_b_leaves_head_a_untouched():
    """B görevini eğitmek A'nın okuma başına dokunmamalı (head'ler ayrık)."""
    net = _net(n_in=8, n_out=3, capacity=16, seed=6)
    net.grow(8)
    task_a, task_b = _tiny_task(n_in=8, seed=1), _tiny_task(n_in=8, seed=2)
    train(net, task_a, head_id=0, epochs=5)
    head_a = net.heads[0].copy()
    train(net, task_b, head_id=1, epochs=5, n_frozen=net.n)
    assert np.array_equal(net.heads[0], head_a)


def test_learn_false_freezes_everything():
    net = _net(n_in=8, n_out=3, capacity=12, seed=7)
    net.grow(6)
    task = _tiny_task(n_in=8, seed=3)
    W0, H0 = net.W.copy(), net.heads[0].copy()
    net.run(task[0], task[1], task[2], head_id=0, learn=False)
    assert np.array_equal(net.W, W0) and np.array_equal(net.heads[0], H0)


def test_self_connection_stays_zero_after_training():
    net = _net(n_in=8, n_out=3, capacity=12, seed=8)
    net.grow(6)
    train(net, _tiny_task(n_in=8, seed=4), head_id=0, epochs=6)
    nin = net.n_in
    assert np.all([net.W[i, nin + i] == 0.0 for i in range(net.n)])


# --- run/acc sözleşmesi ----------------------------------------------------
def test_run_returns_accuracy_in_unit_interval():
    net = _net(n_in=8, n_out=3, capacity=12, seed=9)
    net.grow(6)
    task = _tiny_task(n_in=8, seed=5)
    acc = net.run(task[0], task[1], task[2], head_id=0, learn=False)
    assert 0.0 <= acc <= 1.0


def test_acc_matches_run_without_learning():
    net = _net(n_in=8, n_out=3, capacity=12, seed=10)
    net.grow(6)
    task = _tiny_task(n_in=8, seed=6)
    assert net.acc(task, 0) == net.run(task[0], task[1], task[2], 0, learn=False)


def test_learning_improves_accuracy_on_its_own_task():
    net = _net(n_in=8, n_out=3, capacity=24, seed=12)
    net.grow(24)
    task = _tiny_task(M=12, n_in=8, seed=7)
    before = net.acc(task, 0)
    train(net, task, head_id=0, epochs=120)
    assert net.acc(task, 0) > before


# --- grow-protect vs sabit: mekanizmanın manşeti, küçük ölçekte -----------
def test_grow_protect_retains_task_a_better_than_plastic_net():
    """Aynı görev çiftinde: donmuş+büyüyen ağ A'yı, tümüyle plastik ağdan
    daha iyi korumalı. (main()'in kapısının küçük, hızlı hali.)"""
    n_in, C, T = 12, 3, 40
    A, B = make_task(20, C, n_in, T, seed=10), make_task(20, C, n_in, T, seed=20)

    plastic = ContinualNet(n_in, C, capacity=24, n_tasks=2, seed=1)
    plastic.grow(24)
    train(plastic, A, 0, 120)
    p_before = plastic.acc(A, 0)
    train(plastic, B, 1, 120, n_frozen=0)          # gizli katman serbest -> ezilir
    p_drop = p_before - plastic.acc(A, 0)

    protect = ContinualNet(n_in, C, capacity=24, n_tasks=2, seed=1)
    protect.grow(12)
    train(protect, A, 0, 120)
    g_before = protect.acc(A, 0)
    n_frozen = protect.n
    protect.grow(12, n_frozen=n_frozen)
    train(protect, B, 1, 120, n_frozen=n_frozen)
    g_drop = g_before - protect.acc(A, 0)

    assert g_drop <= p_drop
    assert g_drop < 0.05                            # koruma neredeyse tam


# --- make_task -------------------------------------------------------------
def test_make_task_shapes_and_onehot():
    X, tgt, dm = make_task(10, 4, 12, 40, seed=0)
    assert X.shape == (10, 40, 12) and tgt.shape == (10, 4)
    assert np.all(tgt.sum(axis=1) == 1.0)
    assert dm.shape == (40,) and dm.sum() > 0


def test_make_task_is_deterministic():
    a = make_task(6, 3, 8, 40, seed=42)
    b = make_task(6, 3, 8, 40, seed=42)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_make_task_decision_window_follows_cue():
    X, _, dm = make_task(6, 3, 8, 40, seed=1)
    cue_last = int(np.max(np.nonzero(X.sum(axis=(0, 2)))[0]))
    assert int(np.min(np.nonzero(dm)[0])) > cue_last
