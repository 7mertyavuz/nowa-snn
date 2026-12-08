"""L2 — `--verbose-train` teşhis modu SONUCU DEĞİŞTİRMEMELİ (2026-07-27).

NEDEN. L2, K1a'nın tohum-4 çöküşünü (`fixed_prune` = 0.155) teşhis etmek için görev
başına train/test ACC + apoptoz dağılımı bastıran bir mod ekledi. Bir teşhis modunun
ölçtüğü şeyi değiştirmesi bu depoda bilimsel hatadır: verbose koşum K1a'nın sayılarını
BİREBİR üretmelidir, yoksa teşhis başka bir deneyi teşhis eder.

İki bağımsız sebep bunu garanti eder ve testler ikisini ayrı ayrı çiviler:

  1. BÜTÇE-NÖTRLÜK — eklenen tüm okumalar `learn=False`; bütçeyi yalnız
     `run_dvs_moat._learn` sayar (engineering methodology contract "deney protokolü muhasebesi" md. 1).
  2. RNG-NÖTRLÜK — `SpikingSSM2.rng` YALNIZ `grow()` içinde çekiliş yapar; `run()` ve
     `features()` onu ilerletmez. Bu yüzden fazladan değerlendirme, sonraki
     `grow()`'un ağırlık çekilişini kaydırmaz. ⚠ Bu, K1a'nın havuz-eşleşmesi
     tuzağının aynısıdır (engineering methodology contract tuzak 11: çekiliş uzunluğu değişince "yeni
     gürültü" doğar) — bir gün `run()` içine RNG girerse bu test kırılmalı.

Ampirik doğrulama (kanıt kaydı): `benchmarks/l2_seed4_diag.log` verbose olarak
koşuldu ve tohum 4 için fixed_prune=0.155 / fixed_discovered=0.345 / adaptive=0.193,
tohum 3 için 0.432 / 0.481 / 0.379 — `k1_poolmatched.log` ile birebir aynı.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))

import moat_cli  # noqa: E402
from spiking_ssm2 import SpikingSSM2  # noqa: E402

N_IN, N_OUT, CAP, T = 24, 4, 64, 6


def _parse(argv):
    p = argparse.ArgumentParser()
    moat_cli.add_moat_args(p)
    return p.parse_args(argv)


# --------------------------------------------------------------- CLI sözleşmesi
def test_verbose_train_flag_sets_env(monkeypatch):
    """Bayrak verilirse env'e "1" yazılır (öncelik sözleşmesi bayraklar için de geçerli)."""
    monkeypatch.delenv("NOWA_VERBOSE_TRAIN", raising=False)
    moat_cli.apply_env(_parse(["--verbose-train"]))
    assert os.environ["NOWA_VERBOSE_TRAIN"] == "1"


def test_verbose_train_absent_leaves_env_alone(monkeypatch):
    """Bayrak verilmezse env DOKUNULMAZ — teşhis modu kazayla açılamaz."""
    monkeypatch.delenv("NOWA_VERBOSE_TRAIN", raising=False)
    moat_cli.apply_env(_parse([]))
    assert "NOWA_VERBOSE_TRAIN" not in os.environ


def test_verbose_train_default_is_off(monkeypatch):
    """Varsayılan KAPALI: normal koşumlar teşhis çıktısı basmaz."""
    monkeypatch.delenv("NOWA_VERBOSE_TRAIN", raising=False)
    assert _parse([]).verbose_train is False


# ------------------------------------------------------- RNG/bütçe nötrlüğü
def _net(seed=0):
    return SpikingSSM2(N_IN, N_OUT, capacity=CAP, n_blocks=2, seed=seed, w_in_gain=1.0)


def _data(n=5, seed=1):
    r = np.random.default_rng(seed)
    X = (r.random((n, T, N_IN)) < 0.3).astype(np.float32)
    y = np.zeros((n, N_OUT), np.float32); y[np.arange(n), r.integers(0, N_OUT, n)] = 1.0
    dm = np.zeros(T); dm[T // 2:] = 1.0
    return X, y, dm


def test_eval_does_not_advance_model_rng():
    """`run(learn=False)` ve `features()` model RNG'sini İLERLETMEZ.
    (Teşhis okumalarının sonraki `grow()` çekilişini kaydırmadığının kanıtı.)"""
    net = _net(); net.grow(8)
    X, y, dm = _data()
    before = net.rng.bit_generator.state
    net.run(X, y, dm, learn=False)
    net.features(X, dm)
    assert net.rng.bit_generator.state == before, \
        "eval model RNG'sini ilerletiyor → verbose koşum farklı ağırlıklar çeker (tuzak 11)"


def test_extra_evals_do_not_change_subsequent_grow_weights():
    """Uçtan uca: fazladan değerlendirme yapılan ağ ile yapılmayan ağ, sonraki
    `grow()`'da BİREBİR aynı ağırlıkları çeker. `_task_diag`/`_prune_block`'un
    teşhis okumaları tam olarak bu araya giriyor."""
    from spiking_ssm2 import to_np
    X, y, dm = _data()

    def weights_after(extra_reads):
        net = _net(seed=5); net.grow(8)
        for _ in range(extra_reads):                 # teşhis okumaları (learn=False)
            net.run(X, y, dm, learn=False)
            net.features(X, dm)
        net.grow(8)                                  # sonraki görevin bloğu
        return to_np(net.blocks[1]["W_in"][:, 8:16]).copy()

    assert np.array_equal(weights_after(0), weights_after(3)), \
        "teşhis okumaları sonraki grow()'un çekilişini kaydırıyor"


def test_verbose_flag_does_not_touch_budget_accounting():
    """`Budget` yalnız `_learn` üzerinden artar; teşhis yolları onu çağırmaz.
    (Kaynak-düzeyi kapı: `_task_diag` ve `_prune_block` `_learn`/`budget` kullanmasın.)"""
    import inspect

    import run_dvs_moat as rd
    for fn in (rd._task_diag, rd._prune_block, rd._nonfinite):
        src = inspect.getsource(fn)
        assert "_learn(" not in src, f"{fn.__name__} eğitim adımı atıyor → bütçe kirlenir"
        assert "budget" not in src, f"{fn.__name__} bütçe muhasebesine dokunuyor"
    # ve teşhis satırı gerçekten yalnız learn=False okur
    assert "learn=True" not in inspect.getsource(rd._task_diag)


def test_prune_rule_identical_regardless_of_verbose(monkeypatch):
    """Apoptoz KURALI verbose'dan bağımsız olmalı — `fixed_prune` ile
    `fixed_discovered`'ın birebir aynı kuralı kullanması J1'in geçerlilik şartı."""
    import run_dvs_moat as rd
    X, _y, dm = _data(n=8)

    def pruned_count(verbose):
        monkeypatch.setattr(rd, "VERBOSE_TRAIN", verbose)
        net = _net(seed=9); net.grow(16)
        return rd._prune_block(net, X, dm, 0, net.n, label="probe" if verbose else None)

    assert pruned_count(False) == pruned_count(True), \
        "verbose apoptoz kararını değiştiriyor → ayrıştırma kontrolü geçersizleşir"
