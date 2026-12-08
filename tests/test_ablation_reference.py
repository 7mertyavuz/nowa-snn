"""Ablation matrisinin REFERANS satırı gerçekten canonical yöntem mi? (F1.6 kapısı)

`benchmarks/ablation_budget.py` her bileşeni tek tek kapatıp `full` ile karşılaştırır
ve `full`'ün bütçesini tüm ablation'lara dağıtır. Bu düzenin tamamı tek bir varsayıma
dayanır: **`full` varyantı, `run_openended.run_adaptive` ile AYNI yöntemdir.**

Bu varsayım sessizce bozulabilir — nitekim bozuldu. İlk yazımda `train_pass` döngüsü
canonical'dan sapmıştı (her batch'te yeni permütasyon çekiyordu); `full` 0.934 yerine
**0.733** veriyordu ve tüm ablation'lar "full'den iyi" görünüyordu. Matris tamamen
yanıltıcıydı ve tablo buna rağmen kendi içinde tutarlı duruyordu — yani gözle
yakalanmazdı.

Bu test o sapmayı yakalar: `full` ile `run_adaptive` aynı tohumda **bit-aynı**
doğruluk, etkin nöron ve bütçe üretmeli.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

oe = pytest.importorskip("run_openended")
ab = pytest.importorskip("ablation_budget")


@pytest.fixture(scope="module")
def small_arena():
    """Küçültülmüş arena — CI'da saniyeler. Sayı üretmez, ÖZDEŞLİK doğrular."""
    old = {k: getattr(oe, k) for k in
           ("N_CLASSES", "CLS_PER_TASK", "N_TASKS", "TASKS", "NCH", "T",
            "PER_CLASS", "EPOCHS", "GROW_BLOCK", "GROW_CAP", "BATCH", "SEED")}
    oe.N_CLASSES, oe.CLS_PER_TASK = 4, 2
    oe.N_TASKS = oe.N_CLASSES // oe.CLS_PER_TASK
    oe.TASKS = [tuple(range(i * oe.CLS_PER_TASK, (i + 1) * oe.CLS_PER_TASK))
                for i in range(oe.N_TASKS)]
    oe.NCH, oe.T, oe.PER_CLASS = 30, 16, 40
    oe.EPOCHS, oe.BATCH = 2, 20
    oe.GROW_BLOCK, oe.GROW_CAP = 10, 30

    Xtr, ytr = oe.make_temporal(n_classes=oe.N_CLASSES, n_ch=oe.NCH, T=oe.T,
                                per_class=oe.PER_CLASS, seed=0)
    Xte, yte = oe.make_temporal(n_classes=oe.N_CLASSES, n_ch=oe.NCH, T=oe.T,
                                per_class=10, seed=100)
    dm = np.zeros(oe.T); dm[int(oe.T * 0.6):] = 1.0
    yield Xtr, ytr, Xte, yte, dm

    for k, v in old.items():
        setattr(oe, k, v)


def test_full_varyanti_canonical_run_adaptive_ile_OZDES(small_arena):
    """`full`, `run_adaptive`'in birebir aynısı olmalı — yoksa matrisin referansı
    yanlış yöntemdir ve TÜM Δ'lar anlamsızdır."""
    Xtr, ytr, Xte, yte, dm = small_arena
    seed = 0

    oe.SEED = seed
    a1, t1, e1, b1, _log = ab.run_variant(Xtr, ytr, Xte, yte, dm, seed)

    oe.SEED = seed
    a2, t2, e2, b2 = oe.run_adaptive(Xtr, ytr, Xte, yte, dm)

    assert a1 == a2, (f"ACC sapması: ablation full={a1:.6f} vs canonical={a2:.6f} — "
                      f"`full` artık run_adaptive ile aynı yöntem DEĞİL, matrisin "
                      f"referansı geçersiz.")
    assert (t1, e1) == (t2, e2), (f"nöron sapması: full=({t1},{e1}) "
                                  f"canonical=({t2},{e2})")
    assert b1.total == b2.total, (f"bütçe sapması: full={b1.total} "
                                 f"canonical={b2.total}")
    assert b1.per_task == b2.per_task, "görev-başı bütçe dizisi farklı"


def test_ablationlar_esit_butce_aliyor(small_arena):
    """Her ablation, full'ün GÖREV BAŞINA bütçesini ±%5 içinde almalı — matrisin
    ölçtüğü şeyin bileşen etkisi olması bunu gerektirir."""
    Xtr, ytr, Xte, yte, dm = small_arena
    seed = 0
    oe.SEED = seed
    _a, tot, _e, b_full, _l = ab.run_variant(Xtr, ytr, Xte, yte, dm, seed)
    fixed_block = max(1, int(round(tot / oe.N_TASKS)))

    for label, g, p, f, r in ab.VARIANTS[1:]:
        _a2, _t2, _e2, b2, _l2 = ab.run_variant(
            Xtr, ytr, Xte, yte, dm, seed, grow=g, prune=p, freeze=f, replay=r,
            task_budget=b_full.per_task, fixed_block=fixed_block)
        rel = abs(b2.total - b_full.total) / b_full.total
        assert rel <= 0.05, (f"{label}: bütçe sapması %{rel*100:.1f} > %5 — "
                            f"ablation farkı bileşene değil eğitim miktarına "
                            f"atfedilebilir hale gelir.")
