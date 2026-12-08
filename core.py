"""
NOW-A — Dinamik topolojili SNN için sistem omurgası.

  NeuronPool   : Pre-allocation + SoA + free-list. Nörogenez O(1), Apoptoz O(1).
  SynapseStore : Oku/yaz ayrımı. Yazma -> slack satırlar (O(1)); Okuma -> derlenmiş CSR.
"""

import sys

import numpy as np

# Windows konsolu (cp1254/cp1252) ≥ ≤ → gibi karakterlerde UnicodeEncodeError verir;
# CI'da PYTHONIOENCODING=utf-8 var ama çıplak `python core.py` çöküyordu. Guardlı fix.
for _stream in (sys.stdout, sys.stderr):
    _reconf = getattr(_stream, "reconfigure", None)
    if _reconf is not None:
        try:
            _reconf(encoding="utf-8")
        except Exception:
            pass


class CapacityError(Exception):
    """Önceden ayrılmış bütçe doldu (nöron havuzu ya da bir satırın sinaps slotu)."""


# ----------------------------------------------------------------------------
# 1) NEURON POOL
# ----------------------------------------------------------------------------
class NeuronPool:
    def __init__(self, capacity: int, p_inhibitory: float = 0.2, seed: int = 0):
        self.capacity = capacity
        self.p_inh = p_inhibitory
        self.rng = np.random.default_rng(seed)
        self.v        = np.zeros(capacity, dtype=np.float32)
        self.adapt    = np.zeros(capacity, dtype=np.float32)
        self.thr_base = np.ones(capacity,  dtype=np.float32)
        self.alive    = np.zeros(capacity, dtype=bool)
        self.is_inhibitory = np.zeros(capacity, dtype=bool)   # Dale: kimlik sabit
        self.r_avg         = np.zeros(capacity, dtype=np.float32)
        self._free = list(range(capacity - 1, -1, -1))
        self.n_active = 0

    def add(self) -> int:
        """Nörogenez: O(1)."""
        if not self._free:
            raise CapacityError("Nöron havuzu doldu — kapasiteyi artır ya da rebuild.")
        idx = self._free.pop()
        self.alive[idx] = True
        self.v[idx] = 0.0
        self.adapt[idx] = 0.0
        self.thr_base[idx] = 1.0
        self.is_inhibitory[idx] = self.rng.random() < self.p_inh
        self.r_avg[idx] = 0.0
        self.n_active += 1
        return idx

    def sign_vector(self) -> np.ndarray:
        return np.where(self.is_inhibitory, -1.0, 1.0).astype(np.float32)

    def remove(self, idx: int):
        """Apoptoz: O(1). Slotu havuza geri ver."""
        if not self.alive[idx]:
            return
        self.alive[idx] = False
        self._free.append(idx)
        self.n_active -= 1

    def active_indices(self) -> np.ndarray:
        return np.nonzero(self.alive)[0]


# ----------------------------------------------------------------------------
# 2) SYNAPSE STORE  —  yazma: slack satırlar | okuma: CSR
# ----------------------------------------------------------------------------
class SynapseStore:
    def __init__(self, capacity: int, row_cap: int = 32):
        self.capacity = capacity
        self.row_cap = row_cap
        self.col = np.full((capacity, row_cap), -1, dtype=np.int32)
        self.w   = np.zeros((capacity, row_cap),    dtype=np.float32)
        self.row_len = np.zeros(capacity, dtype=np.int32)
        self._indptr = None
        self._indices = None
        self._data = None
        self.dirty = True
        self.n_compiles = 0
        self.writes_since_compile = 0

    def add_synapse(self, src: int, dst: int, weight: float):
        """O(1) (bütçe içinde)."""
        l = self.row_len[src]
        if l >= self.row_cap:
            raise CapacityError(f"Nöron {src} sinaps bütçesi dolu (row_cap={self.row_cap}).")
        self.col[src, l] = dst
        self.w[src, l] = weight
        self.row_len[src] = l + 1
        self.dirty = True
        self.writes_since_compile += 1

    def remove_synapse(self, src: int, dst: int) -> bool:
        l = self.row_len[src]
        row = self.col[src]
        for k in range(l):
            if row[k] == dst:
                last = l - 1
                self.col[src, k] = self.col[src, last]
                self.w[src, k]   = self.w[src, last]
                self.col[src, last] = -1
                self.w[src, last] = 0.0
                self.row_len[src] = last
                self.dirty = True
                self.writes_since_compile += 1
                return True
        return False

    def prune_neuron(self, idx: int):
        """Apoptoz: HEM fan-out HEM fan-in sinapslarını siler. Fan-in temizliği ŞART —
        aksi halde slot nörogenezle yeniden kullanılınca yeni nöron eski 'hayalet'
        bağlantıları miras alır. Apoptoz nadir olduğundan O(nnz) tarama maliyete değer."""
        # fan-out
        self.row_len[idx] = 0
        self.col[idx, :] = -1
        self.w[idx, :] = 0.0
        # fan-in: idx'i HEDEFLEYEN tüm sinapsları sil
        hit_rows = np.unique(np.nonzero(self.col == idx)[0])
        for r in hit_rows:
            l = int(self.row_len[r]); k = 0
            while k < l:
                if self.col[r, k] == idx:
                    last = l - 1
                    self.col[r, k] = self.col[r, last]
                    self.w[r, k]   = self.w[r, last]
                    self.col[r, last] = -1
                    self.w[r, last] = 0.0
                    l -= 1
                else:
                    k += 1
            self.row_len[r] = l
        self.dirty = True

    def compile(self):
        rl = self.row_len
        nnz = int(rl.sum())
        indptr = np.zeros(self.capacity + 1, dtype=np.int64)
        np.cumsum(rl, out=indptr[1:])
        valid = np.arange(self.row_cap)[None, :] < rl[:, None]
        indices = self.col[valid].astype(np.int32)
        data    = self.w[valid].astype(np.float32)
        self._indptr, self._indices, self._data = indptr, indices, data
        self.dirty = False
        self.n_compiles += 1
        self.writes_since_compile = 0
        return nnz

    def maybe_compile(self, every: int = 64):
        if self._indptr is None or (self.dirty and self.writes_since_compile >= every):
            self.compile()

    def propagate(self, fired: np.ndarray, out: np.ndarray, sign: np.ndarray = None):
        """Dale: ağırlıklar MAGNITUDE; işaret kaynağın kimliğinden gelir."""
        if self.dirty:
            self.compile()
        ip, ind, dat = self._indptr, self._indices, self._data
        for src in fired:
            s, e = ip[src], ip[src + 1]
            if e > s:
                contrib = dat[s:e] if sign is None else sign[src] * dat[s:e]
                np.add.at(out, ind[s:e], contrib)

    def apply_scaling(self, r_avg, target_rate, eta: float = 0.05,
                      is_inhibitory=None, clip=(0.8, 1.2)):
        """Sinaptik ölçekleme (Turrigiano): faktör HEDEF (fan-in) hızına göre, ama store
        fan-out indeksli -> factor[col] ile hedeften gather. Sadece UYARICI sinapslar."""
        factor = 1.0 + eta * (target_rate - r_avg)
        factor = np.clip(factor, clip[0], clip[1])
        valid = np.arange(self.row_cap)[None, :] < self.row_len[:, None]
        tgt = np.clip(self.col, 0, self.capacity - 1)
        f_syn = factor[tgt]
        apply = valid.copy()
        if is_inhibitory is not None:
            apply &= ~is_inhibitory[:, None]
        f_syn = np.where(apply, f_syn, 1.0)
        self.w *= f_syn.astype(np.float32)
        self.dirty = True

    @property
    def nnz(self) -> int:
        return int(self.row_len.sum())


# ----------------------------------------------------------------------------
# 3) NETWORK  —  ALIF + dinamik topoloji + homeostaz
# ----------------------------------------------------------------------------
class Network:
    def __init__(self, capacity: int, row_cap: int = 32,
                 leak: float = 0.9, adapt_decay: float = 0.98, beta: float = 1.5,
                 v_reset: float = 0.0, p_inhibitory: float = 0.2, seed: int = 0,
                 target_rate: float = 0.1, scale_eta: float = 0.05,
                 scale_period: int = 100, r_avg_decay: float = 0.99,
                 homeostasis: bool = True):
        self.pool = NeuronPool(capacity, p_inhibitory=p_inhibitory, seed=seed)
        self.syn = SynapseStore(capacity, row_cap)
        self.leak = leak
        self.adapt_decay = adapt_decay
        self.beta = beta
        self.v_reset = v_reset
        self.target_rate = target_rate
        self.scale_eta = scale_eta
        self.scale_period = scale_period
        self.r_avg_decay = r_avg_decay
        self.homeostasis = homeostasis
        self.t = 0
        self._rec = np.zeros(capacity, dtype=np.float32)   # recurrent giriş tamponu (1-adım gecikme)

    def grow_neuron(self) -> int:
        return self.pool.add()

    def kill_neuron(self, idx: int):
        self.pool.remove(idx)
        self.syn.prune_neuron(idx)
        self._rec[idx] = 0.0

    def connect(self, src: int, dst: int, w: float):
        self.syn.add_synapse(src, dst, abs(w))   # Dale: magnitude sakla

    def disconnect(self, src: int, dst: int) -> bool:
        return self.syn.remove_synapse(src, dst)

    def step(self, ext_input: np.ndarray = None) -> np.ndarray:
        p = self.pool
        alive = p.alive
        I = np.zeros(p.capacity, dtype=np.float32)
        if ext_input is not None:
            I += ext_input

        # 1) leak, SONRA tüm girişleri (dış + recurrent) post-leak ekle.
        #    Recurrent giriş önceki adımın spike'larından gelir (1-adım gecikme),
        #    dış girişle aynı fazda; "çift sızdırma" yok.
        p.v *= self.leak
        p.v += I + self._rec

        # 2) adaptif eşik + spike
        eff_thr = p.thr_base + self.beta * p.adapt
        fired_mask = alive & (p.v >= eff_thr)
        fired = np.nonzero(fired_mask)[0].astype(np.int32)

        # 3) adaptasyon + reset
        p.adapt *= self.adapt_decay
        p.adapt[fired] += 1.0
        p.v[fired] = self.v_reset

        # 4) yayılım -> bir SONRAKİ adımın girişi olarak tampona
        out = np.zeros(p.capacity, dtype=np.float32)
        if fired.size:
            self.syn.propagate(fired, out, sign=p.sign_vector())
        self._rec = out

        # 5) homeostaz
        d = self.r_avg_decay
        p.r_avg *= d
        p.r_avg[fired] += (1.0 - d)
        self.t += 1
        if self.homeostasis and (self.t % self.scale_period == 0):
            self.syn.apply_scaling(p.r_avg, self.target_rate,
                                   eta=self.scale_eta, is_inhibitory=p.is_inhibitory)
        return fired


# ----------------------------------------------------------------------------
# 4) OMURGA SELF-TEST  —  `python core.py` ile çalışır (bağımsız doğrulama)
# ----------------------------------------------------------------------------
def _self_test() -> bool:
    """core.py omurga değişmezlerini bağımlılıksız doğrular; PASS/FAIL basar."""
    ok = True

    # NeuronPool: O(1) nörogenez/apoptoz + free-list slot yeniden kullanımı
    p = NeuronPool(10, seed=0)
    ids = [p.add() for _ in range(5)]
    p.remove(ids[2])
    reused = p.add()
    t1 = (p.n_active == 5 and reused == ids[2])
    print(f"  [{'PASS' if t1 else 'FAIL'}] NeuronPool O(1) genesis/apoptoz "
          f"(n_active={p.n_active}, slot {ids[2]} yeniden kullanıldı)")
    ok &= t1

    # SynapseStore: apoptoz HEM fan-out HEM fan-in siler (hayalet bağ yok)
    s = SynapseStore(10, row_cap=8)
    s.add_synapse(0, 1, 0.5); s.add_synapse(0, 2, 0.3); s.add_synapse(3, 0, 0.7)
    before = s.nnz
    s.prune_neuron(0)
    t2 = (before == 3 and s.nnz == 0)
    print(f"  [{'PASS' if t2 else 'FAIL'}] SynapseStore hayalet-bağsız apoptoz "
          f"(nnz {before} -> {s.nnz}, fan-in de temizlendi)")
    ok &= t2

    # Network: 200 adım boyunca ateşleme hızı sınırlı kalır (patlama yok)
    net = Network(20, seed=0)
    for _ in range(10):
        net.grow_neuron()
    for i in range(9):
        net.connect(i, i + 1, 0.4)
    ext = np.zeros(20, dtype=np.float32); ext[0] = 2.0
    spikes = 0
    for step in range(200):
        spikes += len(net.step(ext if step < 5 else None))
    mean_rate = spikes / (200 * max(net.pool.n_active, 1))
    t3 = np.isfinite(mean_rate) and mean_rate < 0.5
    print(f"  [{'PASS' if t3 else 'FAIL'}] Network kararlı, patlama yok "
          f"(mean_rate={mean_rate:.4f} < 0.5)")
    ok &= t3

    # Dale clamp: sinaps MAGNITUDE hiç negatif olmamalı (homeostatik ölçeklemeden
    # SONRA da); işaret yalnız kaynağın kimliğinden (is_inhibitory) gelmeli →
    # uyarıcı-kaynaklı katkı E≥0, ketleyici-kaynaklı katkı I≤0 (E4b invaryantı).
    pool4 = NeuronPool(6, seed=2, p_inhibitory=0.5)
    ids4 = [pool4.add() for _ in range(6)]
    exc = [i for i in ids4 if not pool4.is_inhibitory[i]]
    inh = [i for i in ids4 if pool4.is_inhibitory[i]]
    s4 = SynapseStore(6, row_cap=6)
    for src in ids4:
        for dst in ids4:
            if src != dst:
                s4.add_synapse(src, dst, 0.5)
    for _ in range(20):                          # homeostatik ölçekleme turları
        s4.apply_scaling(np.full(6, 0.3, np.float32), target_rate=0.9,
                         is_inhibitory=pool4.is_inhibitory)
    s4.compile()
    mag_ok = bool(s4.nnz == 0 or (s4._data >= 0).all())
    sign = pool4.sign_vector()
    out_exc = np.zeros(6, np.float32)
    out_inh = np.zeros(6, np.float32)
    if exc:
        s4.propagate(np.array(exc), out_exc, sign=sign)
    if inh:
        s4.propagate(np.array(inh), out_inh, sign=sign)
    t4 = mag_ok and bool((out_exc >= 0).all()) and bool((out_inh <= 0).all())
    print(f"  [{'PASS' if t4 else 'FAIL'}] Dale clamp: E-kaynak katkı≥0, I-kaynak katkı≤0, "
          f"ölçeklemeden sonra magnitude≥0 (min={float(s4._data.min()) if s4.nnz else 0.0:.3f})")
    ok &= t4

    # Homeostaz YAKINSAMASI: sinaptik ölçekleme ateşleme hızını target_rate'e DOĞRU
    # taşımalı. Düşük-ateşleyen bir ağ + yüksek hedef kur; homeostaz AÇIK, uyarıcı
    # ağırlıkları yukarı ölçekleyip ateşlemeyi hedefe yaklaştırmalı — KAPALI kontrole
    # göre son |r_avg - target| hatası belirgin küçük olmalı. (t3 sadece patlama-yok'u
    # test eder; bu, homeostazın DÜZELTİCİ yönde çalıştığının kanıtı.)
    def _run_homeo(homeo, target, steps=4000, seed=1):
        net = Network(40, p_inhibitory=0.0, target_rate=target, scale_period=50,
                      scale_eta=0.2, seed=seed, homeostasis=homeo)
        ids = [net.grow_neuron() for _ in range(20)]
        rng = np.random.default_rng(0)
        for i in range(20):
            for _ in range(3):
                j = int(rng.integers(0, 20))
                if j != i:
                    net.connect(ids[i], ids[j], 0.5)
        ext = np.zeros(40, dtype=np.float32)
        for i in range(5):
            ext[ids[i]] = 1.2
        for _ in range(steps):
            net.step(ext)
        return float(net.pool.r_avg[net.pool.alive].mean())

    TGT = 0.3
    r_on = _run_homeo(True, TGT)
    r_off = _run_homeo(False, TGT)
    err_on, err_off = abs(r_on - TGT), abs(r_off - TGT)
    # AÇIK, hatayı en az %30 düşürmeli VE ateşlemeyi hedefe doğru (yukarı) taşımalı.
    t5 = np.isfinite(r_on) and (err_on < 0.7 * err_off) and (r_on > r_off)
    print(f"  [{'PASS' if t5 else 'FAIL'}] Homeostaz yakınsama: r_avg AÇIK={r_on:.3f} "
          f"(hata {err_on:.3f}) < KAPALI={r_off:.3f} (hata {err_off:.3f}), hedef={TGT}")
    ok &= t5

    return bool(ok)


if __name__ == "__main__":
    print("=" * 66)
    print("core.py — omurga self-test (NeuronPool + SynapseStore + Network)")
    print("=" * 66)
    passed = _self_test()
    print("-" * 66)
    print("OMURGA SELF-TEST GEÇTİ ✓" if passed else "OMURGA SELF-TEST BAŞARISIZ ✗")
    print("=" * 66)
    raise SystemExit(0 if passed else 1)
