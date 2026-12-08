"""
NOW-A çekirdeği — demo + doğruluk testleri.

Kanıtlamak istediklerimiz:
  1. Nörogenez / apoptoz O(1) ve slot yeniden kullanılıyor.
  2. Sinaps ekleme bütçe içinde O(1); derlenen CSR slack satırlarla BİREBİR aynı.
  3. CSR yayılımı, bağımsız referans yoğun matrisle aynı sonucu veriyor.
  4. Dinamik topoloji altında ağ kararlı çalışıyor (spike üretiyor, patlamıyor).
  5. Yazma yolu (slack insert) yeniden-derlemeden çok daha ucuz (oku/yaz ayrımının amacı).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # kok cekirdek modulleri


import time
import numpy as np
from core import Network, NeuronPool, SynapseStore, CapacityError
import sys

# cp1254 konsol guard'i (console UTF-8 guard). Turkce Windows
# konsolu -> ✓ Δ gibi karakterlerde UnicodeEncodeError. core.py'deki inline
# desenin aynisi; bu dosya benchmarks/ yolunda olmadigi icin import yerine inline.
for _stream in (sys.stdout, sys.stderr):
    _reconf = getattr(_stream, "reconfigure", None)
    if _reconf is not None:
        try:
            _reconf(encoding="utf-8")
        except Exception:
            pass



def check(name, cond):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}")
    assert cond, f"DOĞRULAMA BAŞARISIZ: {name}"


def dense_from_store(syn: SynapseStore) -> np.ndarray:
    """Slack satırlardan referans yoğun matris (test için ground-truth)."""
    M = np.zeros((syn.capacity, syn.capacity), dtype=np.float32)
    for src in range(syn.capacity):
        for k in range(syn.row_len[src]):
            M[src, syn.col[src, k]] += syn.w[src, k]
    return M


def csr_to_dense(syn: SynapseStore) -> np.ndarray:
    """Derlenmiş CSR'den yoğun matris."""
    M = np.zeros((syn.capacity, syn.capacity), dtype=np.float32)
    ip, ind, dat = syn._indptr, syn._indices, syn._data
    for src in range(syn.capacity):
        for j in range(ip[src], ip[src + 1]):
            M[src, ind[j]] += dat[j]
    return M


def test_pool():
    print("\n[1] NeuronPool — pre-alloc + free-list (nörogenez/apoptoz)")
    pool = NeuronPool(capacity=10)
    ids = [pool.add() for _ in range(5)]
    check("ilk 5 nöron sıralı slot aldı (0..4)", ids == [0, 1, 2, 3, 4])
    check("n_active == 5", pool.n_active == 5)

    pool.remove(2)  # apoptoz
    check("apoptoz sonrası n_active == 4", pool.n_active == 4)
    check("slot 2 artık ölü", not pool.alive[2])

    reused = pool.add()  # nörogenez -> boşalan slotu geri almalı
    check("yeni nöron boşalan slot 2'yi yeniden kullandı", reused == 2)
    check("yeniden kullanılan slotun durumu sıfırlandı", pool.v[2] == 0.0)

    # kapasite sınırı
    while pool.n_active < pool.capacity:
        pool.add()
    raised = False
    try:
        pool.add()
    except CapacityError:
        raised = True
    check("havuz dolunca CapacityError", raised)


def test_synapse_readwrite():
    print("\n[2] SynapseStore — slack yazma vs CSR okuma DOĞRULUĞU")
    syn = SynapseStore(capacity=8, row_cap=4)
    edges = [(0, 1, 0.5), (0, 3, 0.2), (1, 2, 0.9), (3, 0, -0.4), (3, 2, 0.7)]
    for s, d, w in edges:
        syn.add_synapse(s, d, w)
    check("nnz == eklenen kenar sayısı", syn.nnz == len(edges))

    syn.compile()  # okuma yolunu derle
    ref = dense_from_store(syn)
    got = csr_to_dense(syn)
    check("derlenen CSR, slack satırlarla BİREBİR aynı", np.allclose(ref, got))
    check("compile dirty bayrağını temizledi", not syn.dirty)

    # rewire: bir sinaps sil, yeni ekle
    syn.remove_synapse(0, 3)
    syn.add_synapse(0, 5, 0.33)
    check("rewire sonrası dirty == True", syn.dirty)
    syn.compile()
    ref2 = dense_from_store(syn)
    got2 = csr_to_dense(syn)
    check("rewire sonrası CSR yine doğru", np.allclose(ref2, got2))
    check("(0,3) silindi", ref2[0, 3] == 0.0)
    check("(0,5) eklendi", np.isclose(ref2[0, 5], 0.33))

    # sinaps bütçesi sınırı
    raised = False
    try:
        for d in range(syn.row_cap + 2):
            syn.add_synapse(7, d, 1.0)
    except CapacityError:
        raised = True
    check("satır bütçesi dolunca CapacityError", raised)


def test_propagation():
    print("\n[3] CSR yayılımı — bağımsız referansla aynı mı?")
    rng = np.random.default_rng(0)
    syn = SynapseStore(capacity=20, row_cap=8)
    for src in range(20):
        for _ in range(rng.integers(0, 6)):
            dst = int(rng.integers(0, 20))
            syn.add_synapse(src, dst, float(rng.normal()))
    syn.compile()
    M = dense_from_store(syn)

    fired = np.array([1, 3, 7, 11], dtype=np.int32)
    out = np.zeros(20, dtype=np.float32)
    syn.propagate(fired, out)
    # referans: ateşleyen satırların toplamı
    ref = M[fired].sum(axis=0)
    check("CSR propagate == yoğun matris çarpımı", np.allclose(out, ref, atol=1e-5))


def test_integration():
    print("\n[4] Entegrasyon — dinamik topoloji altında canlı ALIF ağı")
    net = Network(capacity=200, row_cap=16, leak=0.85, beta=1.2)
    rng = np.random.default_rng(1)

    # başlangıç: 20 nöronlu seyrek rekürren ağ
    for _ in range(20):
        net.grow_neuron()
    for src in range(20):
        for _ in range(3):
            net.connect(src, int(rng.integers(0, 20)), float(rng.normal() * 0.5))

    total_spikes = 0
    for t in range(200):
        ext = np.zeros(net.pool.capacity, dtype=np.float32)
        ext[rng.integers(0, 20)] = 1.5  # rastgele dürtü
        fired = net.step(ext)
        total_spikes += fired.size

        # t=80'de nörogenez: 5 yeni nöron büyüt ve bağla
        if t == 80:
            new = [net.grow_neuron() for _ in range(5)]
            for n in new:
                net.connect(int(rng.integers(0, 20)), n, 1.0)  # giriş bağı
                net.connect(n, int(rng.integers(0, 20)), 0.5)  # çıkış bağı
        # t=120'de apoptoz: bir nöronu öldür
        if t == 120:
            net.kill_neuron(3)

    check("ağ spike üretti (ölü değil)", total_spikes > 0)
    fr = total_spikes / (200 * max(net.pool.n_active, 1))
    check("ateşleme hızı patlamadı (homeostaz öncesi makul)", fr < 0.9)
    check("nörogenez sonrası 24 nöron aktif", net.pool.n_active == 24)
    check("öldürülen nöron 3 ölü", not net.pool.alive[3])
    print(f"      -> toplam spike: {total_spikes}, ort. ateşleme hızı/nöron-adım: {fr:.3f}")
    print(f"      -> CSR yeniden-derleme sayısı: {net.syn.n_compiles}")


def test_readwrite_cost():
    print("\n[5] Oku/yaz ayrımının amacı — yazma ucuz, derleme periyodik")
    cap, row_cap = 5000, 32
    syn = SynapseStore(cap, row_cap)
    rng = np.random.default_rng(2)

    # 50k sinaps ekleme (saf yazma yolu) süresi
    n_writes = 50_000
    t0 = time.perf_counter()
    for _ in range(n_writes):
        src = int(rng.integers(0, cap))
        if syn.row_len[src] < row_cap:
            syn.add_synapse(src, int(rng.integers(0, cap)), 1.0)
    t_write = time.perf_counter() - t0

    # tek bir tam CSR derleme süresi
    t0 = time.perf_counter()
    syn.compile()
    t_compile = time.perf_counter() - t0

    per_write_us = t_write / n_writes * 1e6
    print(f"      -> {n_writes} slack-insert: {t_write*1e3:.1f} ms "
          f"({per_write_us:.2f} µs/insert, O(1))")
    print(f"      -> 1 tam CSR derleme (nnz={syn.nnz}): {t_compile*1e3:.2f} ms")
    check("slack insert sabit-zaman mertebesinde (<5 µs ort.)", per_write_us < 5.0)
    # Politika kanıtı: her yazımda derleseydik maliyet ~ n_writes * t_compile olurdu.
    naive = n_writes * t_compile
    smart = t_write + t_compile
    print(f"      -> her-yazımda-derle (naif): ~{naive:.1f} s  |  "
          f"periyodik-derle (NOW-A): {smart*1e3:.1f} ms  "
          f"=> ~{naive/smart:.0f}x daha ucuz")
    check("oku/yaz ayrımı naif CSR'den çok daha ucuz", smart < naive)


if __name__ == "__main__":
    print("=" * 64)
    print("NOW-A çekirdek doğrulama")
    print("=" * 64)
    test_pool()
    test_synapse_readwrite()
    test_propagation()
    test_integration()
    test_readwrite_cost()
    print("\n" + "=" * 64)
    print("TÜM KONTROLLER GEÇTİ ✓")
    print("=" * 64)
