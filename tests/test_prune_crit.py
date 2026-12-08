"""R2 — BUDAMA KRİTERİ (`--prune-crit act|mag`) kapısı (2026-07-28).

NEDEN. R1 (`docs/LITERATUR_KONUM.md`) şunu buldu: "kademeli büyütme + budama"
takvim fikri gradual-pruning hattının (Zhu & Gupta 2017) bilinen pratiğidir ve
NOW-A'in ölçülmemiş tek aday farkı **kriterdir** — literatür ağırlık MAGNİTÜDÜ,
biz nöron AKTİVİTESİ kullanıyoruz. R2 bunu ayıran kontrolle ölçer: aynı kör
takvim, aynı eşik kuralı, aynı bütçe/havuz — tek değişen skor.

Bu dosya üç şeyi çiviler:

  1. VARSAYILAN `act`. Bir gün varsayılan değişirse test kırılır ve karar
     BİLİNÇLİ verilir (K1b'nin `pool` varsayılanı için kurulan desenin aynısı).
     Depodaki TÜM geçmiş sayılar `act` modunda üretilmiştir.
  2. ÖLÇÜM ARACI ÖLÇTÜĞÜNÜ DEĞİŞTİRMEZ. Örtüşme sayımı her koşumda hesaplanır
     (kriterden bağımsız) ama `act` kolunun budama KARARINI değiştirmez →
     P2'nin `p2_blind_fixed` sayıları birebir tekrarlanabilir kalır. L2'nin
     `--verbose-train` deseni.
  3. KONTROL VACUOUS DEĞİL. İki skorun seçtiği kümeler ÖZDEŞ olsaydı kontrol
     boş olurdu (engineering methodology contract tuzak 10 / J1b deseni: kimliğe eşit permütasyon
     vacuous kontrol üretir). Test, iki skorun gerçekten farklı sıralama
     ürettiğini gösterir.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))

import moat_cli  # noqa: E402
from spiking_ssm2 import SpikingSSM2, to_np  # noqa: E402

N_IN, N_OUT, CAP, T = 24, 4, 64, 6


def _parse(argv):
    p = argparse.ArgumentParser()
    moat_cli.add_moat_args(p)
    return p.parse_args(argv)


def _net(seed=0):
    return SpikingSSM2(N_IN, N_OUT, capacity=CAP, n_blocks=2, seed=seed, w_in_gain=1.0)


def _data(n=8, seed=1):
    r = np.random.default_rng(seed)
    X = (r.random((n, T, N_IN)) < 0.3).astype(np.float32)
    dm = np.zeros(T); dm[T // 2:] = 1.0
    return X, dm


# --------------------------------------------------------------- CLI sözleşmesi
def test_prune_crit_cli_overrides_env(monkeypatch):
    """CLI > env > varsayılan (moat_cli sözleşmesi) kriter için de geçerli."""
    monkeypatch.setenv("NOWA_PRUNE_CRIT", "act")
    moat_cli.apply_env(_parse(["--prune-crit", "mag"]))
    assert os.environ["NOWA_PRUNE_CRIT"] == "mag"


def test_prune_crit_absent_leaves_env_alone(monkeypatch):
    """Verilmezse env DOKUNULMAZ — kriter kazayla değişemez."""
    monkeypatch.delenv("NOWA_PRUNE_CRIT", raising=False)
    moat_cli.apply_env(_parse([]))
    assert "NOWA_PRUNE_CRIT" not in os.environ


def test_prune_crit_rejects_unknown_value():
    """Yanlış değer SESSİZCE varsayılana düşmemeli (yanlış deney koşturur)."""
    p = argparse.ArgumentParser()
    moat_cli.add_moat_args(p)
    try:
        p.parse_args(["--prune-crit", "l2norm"])
    except SystemExit:
        return
    raise AssertionError("bilinmeyen kriter kabul edildi")


def test_default_criterion_is_activity(monkeypatch):
    """VARSAYILAN `act` — bu dosyadaki tüm geçmiş sayılar o modda üretildi.
    Varsayılan bir gün değişirse bu test kırılır ve karar bilinçli verilir."""
    monkeypatch.delenv("NOWA_PRUNE_CRIT", raising=False)
    import importlib

    import run_dvs_moat as rd
    importlib.reload(rd)
    assert rd.PRUNE_CRIT == "act"


# ------------------------------------------------- kriterlerin AYRI olduğu (vacuous değil)
def test_magnitude_score_is_not_activity_score():
    """İki skor AYNI sıralamayı üretmiyor. Üretseydi R2 kontrolü vacuous olurdu
    (J1b tuzağı: kimliğe eşit kontrol her zaman 'geçer' ama bilgi taşımaz)."""
    import run_dvs_moat as rd
    net = _net(seed=3); net.grow(24)
    X, dm = _data()
    act = to_np(net.features(X, dm).mean(0))[:net.n]
    mag = rd._neuron_magnitude(net, 0, net.n)
    assert len(act) == len(mag) == net.n
    ra, rm = np.argsort(act), np.argsort(mag)
    assert not np.array_equal(ra, rm), \
        "aktivite ve magnitüd sıralaması ÖZDEŞ → ayıran kontrol vacuous"


def test_magnitude_only_reads_live_fan_in():
    """Magnitüd skoru, forward'ın kullandığı `m_eff` ile AYNI satırları okur.
    Aksi halde havuzun kullanılmayan (sıfır) satırları skora karışır ve büyük
    havuzlu koşumlarda kriter sistematik olarak kayar (K1a asimetrisinin aynısı)."""
    import run_dvs_moat as rd
    net = _net(seed=4); net.grow(10)
    mag = rd._neuron_magnitude(net, 0, net.n)
    # blok 1'in kullanılmayan satırlarını (>= net.n) bozmak skoru DEĞİŞTİRMEMELİ
    net.blocks[1]["W_in"][net.n:, :net.n] = 7.0
    assert np.allclose(mag, rd._neuron_magnitude(net, 0, net.n)), \
        "skor ölü havuz satırlarını okuyor → havuz boyutu kriteri kaydırır"


# ---------------------------------------------- R2b: magnitüd spec ekseni (all|live)
def test_mag_rows_cli_and_default(monkeypatch):
    """VARSAYILAN `all` — R2 turu 1'in sayıları o modda üretildi; CLI env'i ezer."""
    monkeypatch.delenv("NOWA_MAG_ROWS", raising=False)
    moat_cli.apply_env(_parse([]))
    assert "NOWA_MAG_ROWS" not in os.environ
    moat_cli.apply_env(_parse(["--mag-rows", "live"]))
    assert os.environ["NOWA_MAG_ROWS"] == "live"
    import importlib

    import run_dvs_moat as rd
    monkeypatch.delenv("NOWA_MAG_ROWS", raising=False)
    importlib.reload(rd)
    assert rd.MAG_ROWS == "all"


def test_mag_rows_live_excludes_pruned_channels(monkeypatch):
    """`live` modu, BUDANMIŞ kanalların fan-in satırlarını skordan çıkarmalı —
    ve `all` modu onları saymalı. İkisi de meşru bir spec'tir (LN sıfır kanalı
    sabit-bias'a çevirir), bu yüzden ayrı ölçülür; test yalnız ikisinin GERÇEKTEN
    farklı davrandığını çivileyerek R2b kontrolünün vacuous olmadığını gösterir."""
    import run_dvs_moat as rd
    net = _net(seed=7); net.grow(24)
    net.prune(list(range(0, 8)))                    # ilk 8 kanalı buda
    # ölü kanalların SATIRLARINI (blok 1'de) belirgin biçimde büyüt
    net.blocks[1]["W_in"][0:8, 8:24] = 5.0
    monkeypatch.setattr(rd, "MAG_ROWS", "all")
    m_all = rd._neuron_magnitude(net, 8, 24)
    monkeypatch.setattr(rd, "MAG_ROWS", "live")
    m_live = rd._neuron_magnitude(net, 8, 24)
    assert np.all(m_all > m_live), "live modu ölü satırları hâlâ sayıyor"
    assert np.allclose(m_all - m_live, 8 * 5.0), \
        "live modu beklenenden farklı sayıda satır çıkarıyor"


# ------------------------------------- ölçüm aracı ölçtüğünü değiştirmiyor (L2 deseni)
def test_overlap_measurement_does_not_change_act_decision(monkeypatch):
    """Örtüşme sayımı HER koşumda hesaplanır ama `act` kolunun budama kararını
    değiştirmez → P2'nin sayıları birebir tekrarlanabilir kalır."""
    import run_dvs_moat as rd
    monkeypatch.setattr(rd, "PRUNE_CRIT", "act")
    X, dm = _data(n=8)

    net_a = _net(seed=9); net_a.grow(16)
    act = to_np(net_a.features(X, dm).mean(0))[:net_a.n]
    mx = float(act.max())
    expected = int((act < rd.PRUNE_THR * mx).sum()) if mx > 0 else 0

    net_b = _net(seed=9); net_b.grow(16)
    assert rd._prune_block(net_b, X, dm, 0, net_b.n, label="probe") == expected


def test_overlap_measurement_is_budget_and_rng_neutral():
    """Kaynak-düzeyi kapı: magnitüd skoru ve örtüşme sayımı ne `_learn` çağırır
    ne bütçeye dokunur ne de model RNG'sini ilerletir."""
    import inspect

    import run_dvs_moat as rd
    for fn in (rd._neuron_magnitude, rd._thr_select, rd._prune_block):
        src = inspect.getsource(fn)
        assert "_learn(" not in src, f"{fn.__name__} eğitim adımı atıyor → bütçe kirlenir"
        assert "budget" not in src, f"{fn.__name__} bütçe muhasebesine dokunuyor"
        assert "learn=True" not in src, f"{fn.__name__} öğrenen okuma yapıyor"
    net = _net(seed=11); net.grow(12)
    before = net.rng.bit_generator.state
    rd._neuron_magnitude(net, 0, net.n)
    assert net.rng.bit_generator.state == before, "magnitüd skoru RNG'yi ilerletiyor"


def test_overlap_record_is_size_matched(monkeypatch):
    """Örtüşme BOY-EŞLEŞMELİ olmalı: karşı küme, magnitüdün EN DÜŞÜK k tanesidir
    (k = act'ın seçtiği sayı). Aksi halde 'örtüşme oranı' yalnız küme boyu farkını
    yansıtır ve ölçüm anlamsızlaşır."""
    import run_dvs_moat as rd
    monkeypatch.setattr(rd, "PRUNE_CRIT", "act")
    rd.PRUNE_OVERLAP.clear()
    net = _net(seed=13); net.grow(20)
    X, dm = _data(n=8)
    k = rd._prune_block(net, X, dm, 0, net.n, label="probe")
    rec = rd.PRUNE_OVERLAP[-1]
    assert rec["k_act"] == k
    assert 0 <= rec["overlap_k"] <= k, "örtüşme, eşleşmiş küme boyunu aşamaz"
    assert rec["n"] == 20


def _controlled(monkeypatch, n=10):
    """Seçim mantığını KONTROLLÜ bir senaryoda sına: eğitilmemiş oyuncak ağda
    aktivite ~hepsi sıfır olur (max-referanslı eşik ya hiçbirini ya hepsini seçer)
    ve kapı bilgi taşımaz. Burada iki skoru elle TERS sıralamaya kuruyoruz:
    aktivite artan (0,1,...,n−1), magnitüd azalan → örtüşme yapısal olarak minimal
    olmalı. Böylece test emergent davranışa değil, KURALA bakar."""
    import run_dvs_moat as rd
    net = _net(seed=21); net.grow(n)
    act = np.arange(n, dtype=np.float64) * 1.0     # 0,1,2,...  → düşük indeks sessiz
    mag = np.arange(n, dtype=np.float64)[::-1] * 1.0   # tersi   → yüksek indeks zayıf
    monkeypatch.setattr(rd, "_neuron_magnitude", lambda _net, _lo, _hi: mag.copy())

    class _F:
        def mean(self, _axis):
            return act.copy()
    monkeypatch.setattr(net, "features", lambda _X, _dm: _F())
    return rd, net, act, mag


def test_magk_prunes_exactly_as_many_as_activity(monkeypatch):
    """`magk` SAYI-eşleşmeli olmalı: aktivite kuralının budayacağı kadar budar.
    Böylece act↔magk kıyasında kapasite sabit kalır ve tek değişen HANGİ nöronun
    budandığıdır — 'budama var/yok' confound'u kalkar."""
    rd, net, _a, _m = _controlled(monkeypatch)
    X, dm = _data(n=4)
    monkeypatch.setattr(rd, "PRUNE_CRIT", "act")
    rd.PRUNE_OVERLAP.clear()
    k_act = rd._prune_block(net, X, dm, 0, net.n, label="probe")

    rd2, net2, _a, _m = _controlled(monkeypatch)
    monkeypatch.setattr(rd2, "PRUNE_CRIT", "magk")
    k_magk = rd2._prune_block(net2, X, dm, 0, net2.n, label="probe")
    assert k_act > 0, "kurulum budama üretmiyor — kapı bilgi taşımıyor"
    assert k_act == k_magk, "magk aktiviteden farklı SAYIDA nöron buduyor"


def test_magk_selects_different_neurons_than_activity(monkeypatch):
    """...ama AYNI nöronları seçmemeli, yoksa kontrol vacuous (J1b tuzağı).
    Ters sıralamada örtüşme yapısal olarak k'nın çok altında kalmalı."""
    rd, net, _a, _m = _controlled(monkeypatch)
    monkeypatch.setattr(rd, "PRUNE_CRIT", "act")
    rd.PRUNE_OVERLAP.clear()
    X, dm = _data(n=4)
    k = rd._prune_block(net, X, dm, 0, net.n, label="probe")
    rec = rd.PRUNE_OVERLAP[-1]
    assert k > 0
    assert rec["overlap_k"] < k, \
        "magk aktiviteyle ÖZDEŞ küme seçiyor → ayıran kontrol vacuous"
