"""Eğitim-bütçesi eşleşmesi kapısı — 2026-07'de bulunan hata sınıfının geri sızmasını
engelleyen tek şey budur.

BULUNAN HATA. `run_openended.run_adaptive` büyüme döngüsünün HER turunda fazladan bir
eğitim geçişi yapıyor, `run_fixed` ise sabit `EPOCHS` geçiş yapıyordu → yayınlanan
konfigürasyonda adaptive **2.03× fazla gradyan adımı** görüyordu. "Kapasite tahsisi"
farkını ölçtüğü iddia edilen deney fiilen "kapasite tahsisi + 2× epoch" ölçüyordu ve
üç manşet iddia bu yüzden geri çekildi. Aynı confound `run_dvs_moat.py`'de de vardı
(sentetik yolda ölçülen fark 3.0×).

BU TESTİN SÖZLEŞMESİ (engineering methodology contract "deney protokolü muhasebesi"):
  1. `task_budget=` verildiğinde fixed'ın GÖREV BAŞINA bütçesi adaptive'inkine
     ±%5 içinde eşit olmalı.
  2. LEGACY modda (`task_budget=None`) bütçeler eşit OLMAMALI. Bu ikinci assert
     olmadan birincisi bir şey ölçtüğünü kanıtlayamaz — bütçeler tesadüfen de eşit
     çıkabilirdi. Yani bu test kendi duyarlılığını da test eder.

Gelecekte biri `EPOCHS`'a, büyüme döngüsüne veya `_learn()` muhasebesine dokunursa
CI burada kırılır. Elle doğrulandı: `EPOCHS` sabiti bozulduğunda test kırılıyor
(bkz. commit mesajı).

Arena küçültülmüş (4 sınıf × 2 görev, per_class=40, 60 nöron tavanı) — CI'da
saniyeler sürer, bilimsel sonuç üretmez, yalnız MUHASEBEYİ doğrular.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

oe = pytest.importorskip("run_openended")

TOL = 0.05          # ±%5 — kabul edilen bütçe sapması (kısmi epoch'tan gelir)


@pytest.fixture(scope="module")
def tiny_arena():
    """Küçültülmüş açık-uçlu arena + adaptive'in referans bütçesi.

    `run_openended` modül-düzeyi sabitlerle çalışıyor; TASKS bunlardan türetildiği
    için elle yeniden hesaplanmalı. Fixture modül kapsamlı: adaptive bir kez koşar,
    bütçesi tüm testlerde paylaşılır.
    """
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
    oe.SEED = 0

    Xtr, ytr = oe.make_temporal(n_classes=oe.N_CLASSES, n_ch=oe.NCH, T=oe.T,
                                per_class=oe.PER_CLASS, seed=0)
    Xte, yte = oe.make_temporal(n_classes=oe.N_CLASSES, n_ch=oe.NCH, T=oe.T,
                                per_class=10, seed=100)
    dm = np.zeros(oe.T); dm[int(oe.T * 0.6):] = 1.0

    _acc, _tot, _eff, a_bud = oe.run_adaptive(Xtr, ytr, Xte, yte, dm)
    yield {"X": (Xtr, ytr, Xte, yte), "dm": dm, "a_bud": a_bud}

    for k, v in old.items():          # modül sabitlerini geri koy
        setattr(oe, k, v)


def test_adaptive_butcesi_gorev_basina_raporlaniyor(tiny_arena):
    """Budget muhasebesi hiç çalışmıyorsa geri kalan her assert anlamsız olur."""
    bud = tiny_arena["a_bud"]
    assert len(bud.per_task) == oe.N_TASKS, "her görev için bir bütçe kaydı olmalı"
    assert all(b > 0 for b in bud.per_task), "görev başına bütçe pozitif olmalı"
    assert bud.total == sum(bud.per_task), "toplam, görev-başı bütçelerin toplamı"


def test_eslesmeli_modda_butce_gorev_basina_esit(tiny_arena):
    """SÖZLEŞME 1: task_budget= verilince fixed, adaptive'in bütçesini ±%5 alır."""
    Xtr, ytr, Xte, yte = tiny_arena["X"]
    a_bud = tiny_arena["a_bud"]
    _acc, _tot, _eff, f_bud = oe.run_fixed(10, Xtr, ytr, Xte, yte, tiny_arena["dm"],
                                           task_budget=a_bud.per_task)

    assert len(f_bud.per_task) == len(a_bud.per_task)
    for ti, (want, got) in enumerate(zip(a_bud.per_task, f_bud.per_task)):
        rel = abs(got - want) / want
        assert rel <= TOL, (
            f"görev {ti}: fixed bütçesi {got}, adaptive {want} "
            f"(sapma %{rel*100:.1f} > %{TOL*100:.0f}) — bütçe eşleşmesi BOZUK")
    rel_tot = abs(f_bud.total - a_bud.total) / a_bud.total
    assert rel_tot <= TOL, f"toplam bütçe sapması %{rel_tot*100:.1f}"


def test_ayristirma_kontrolu_de_esit_butce_aliyor(tiny_arena):
    """fixed_prune (prune=True) ayrıştırma kontrolü de eşleşmeli bütçe almalı —
    aksi halde 'taşıyıcı mekanizma büyüt-sonra-buda' sonucu da confound'lu olurdu."""
    Xtr, ytr, Xte, yte = tiny_arena["X"]
    a_bud = tiny_arena["a_bud"]
    _acc, _tot, _eff, p_bud = oe.run_fixed(10, Xtr, ytr, Xte, yte, tiny_arena["dm"],
                                           task_budget=a_bud.per_task, prune=True)
    rel = abs(p_bud.total - a_bud.total) / a_bud.total
    assert rel <= TOL, f"fixed_prune bütçe sapması %{rel*100:.1f} > %{TOL*100:.0f}"


def test_legacy_modda_butceler_esit_DEGIL(tiny_arena):
    """SÖZLEŞME 2 — testin duyarlılık kanıtı.

    task_budget=None (eski protokol) bütçeleri eşitlemez. Bu assert kırılırsa
    yukarıdaki eşitlik testi bir şey ölçmüyor demektir: bütçeler zaten tesadüfen
    eşit olurdu ve eşleşme kodu sessizce devre dışı kalabilirdi.
    """
    Xtr, ytr, Xte, yte = tiny_arena["X"]
    a_bud = tiny_arena["a_bud"]
    _acc, _tot, _eff, l_bud = oe.run_fixed(10, Xtr, ytr, Xte, yte, tiny_arena["dm"],
                                           task_budget=None)
    ratio = a_bud.total / l_bud.total
    assert ratio > 1.0 + TOL, (
        f"LEGACY modda adaptive/fixed bütçe oranı {ratio:.2f}× — confound "
        f"görünmüyor. Ya büyüme döngüsü artık ekstra epoch harcamıyor (o zaman "
        f"bu testi güncelle) ya da bütçe muhasebesi kırılmış.")


def test_learn_disinda_gradyan_adimi_harcanamiyor(tiny_arena):
    """Muhasebe kaçağı kapısı: `ScaledSNN.run(learn=True)` çağrılarının TAMAMI
    `_learn()` üzerinden geçmeli. Aksi halde bir yöntem sayılmayan eğitim yapar —
    bulunan hatanın tam olarak mekanizması buydu.

    `net.run`'ı sarmalayıp learn=True çağrılarını bağımsız sayar ve Budget ile
    karşılaştırır."""
    Xtr, ytr, Xte, yte = tiny_arena["X"]
    from snn_scaled import ScaledSNN

    seen = {"n": 0}
    orig = ScaledSNN.run

    def counting_run(self, X, t_, d, **kw):
        if kw.get("learn"):
            seen["n"] += len(X)
        return orig(self, X, t_, d, **kw)

    ScaledSNN.run = counting_run
    try:
        _acc, _tot, _eff, bud = oe.run_fixed(10, Xtr, ytr, Xte, yte,
                                             tiny_arena["dm"], task_budget=None)
    finally:
        ScaledSNN.run = orig

    assert seen["n"] == bud.total, (
        f"bağımsız sayaç {seen['n']} örnek gördü ama Budget {bud.total} diyor — "
        f"bazı eğitim çağrıları _learn() dışından geçiyor (muhasebe kaçağı)")
