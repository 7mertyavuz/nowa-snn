"""J1/J2 kapısı — "arama maliyeti" muhasebesi ve `fixed_discovered` kontrolü.

NEDEN. Sabit bütçe (`--fixed-budget`) altında eşit-bütçe kıyası İKİ soruyu
karıştırır: adaptive bütçesinin bir kısmını mimariyi ARAMAYA harcar, `fixed_*`
bütçesinin %100'ünü nihai mimariyi EĞİTMEYE harcar. Ayırmak için iki şey gerekir:

  (J2) `run_adaptive` bütçeyi `search` / `train` diye ayırmalı ve ayrım KAPANMALI
       (search + train == budget.total). Kapanmazsa raporlanan "%X arama" sayısı
       uydurmadır — ve o sayı preprint'te amortisman argümanının temeli olacak.
  (J1) `run_fixed(blocks=[...])` adaptive'in BULDUĞU dağılımı BAŞTAN vermeli:
       tam olarak o görev-başı blok sayıları, arama harcaması olmadan. Dağılım
       sessizce üniforma dönerse `fixed_discovered` ile `fixed_prune` aynı şey
       olur ve J1'in ayrımı ANLAMSIZ hale gelir — test bunu yakalar.

Arena kasıtlı olarak minik (T=8, 16 kanal, sınıf başına 3 örnek): burada ölçülen
şey DOĞRULUK DEĞİL, muhasebe kimliğidir.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ⚠ Bu üç env-var run_dvs_moat'ın MODÜL-SEVİYESİ sabitlerini belirler ve import
# ANINDA okunur (engineering methodology contract tuzak: moat_cli önceliği). Import'tan ÖNCE set edilmeli.
os.environ.setdefault("NOWA_GPU", "0")
os.environ["NOWA_MODEL"] = "ssm2"
os.environ["NOWA_GROW_CAP"] = "32"          # 2 blok (GROW_BLOCK=16) → hızlı
os.environ["NOWA_GROW_MODE"] = "plateau"

rdm = pytest.importorskip("run_dvs_moat")

T, NIN, PER_CLASS = 8, 16, 3


@pytest.fixture(scope="module")
def arena():
    rng = np.random.default_rng(0)
    n = rdm.N_CLASSES * PER_CLASS
    y = np.repeat(np.arange(rdm.N_CLASSES), PER_CLASS)
    X = (rng.random((n, T, NIN)) < 0.3).astype(np.float32)
    dm = np.zeros(T); dm[T // 2:] = 1.0
    return X, y, dm


def test_arama_egitim_ayrimi_KAPANIYOR(arena):
    """search + train == toplam bütçe; ikisi de negatif değil.

    Kapanmazsa `arama=%X` satırı ölçüm değil uydurmadır."""
    X, y, dm = arena
    _acc, _tot, _eff, bud, _nc, info = rdm.run_adaptive(
        NIN, X, y, X, y, dm, epochs=1, seed=0, task_cap=200)
    assert info["search"] + info["train"] == bud.total, (
        f"arama({info['search']}) + eğitim({info['train']}) != toplam({bud.total}) — "
        f"bütçe ayrımı kapanmıyor, raporlanan arama oranı geçersiz.")
    # VACUITY KAPANI: `search=toplam, train=0` (ya da tersi) dejenerasyonunda kimlik
    # kendiliğinden sağlanır ve test hiçbir şey ölçmez. Bu arena ikisini de doldurur.
    assert info["search"] > 0 and info["train"] > 0, (
        f"ayrım dejenere (arama={info['search']}, eğitim={info['train']}) — kimlik "
        f"kontrolü vacuous geçiyor; task_cap arenaya göre yeniden ayarlanmalı.")
    assert len(info["search_per_task"]) == len(rdm.TASKS)
    # arama görev-başı bütçeyi AŞAMAZ (arama, o görevin bütçesinin bir alt kümesidir)
    for s_i, b_i in zip(info["search_per_task"], bud.per_task):
        assert s_i <= b_i, f"görev araması {s_i} > görev bütçesi {b_i}"


def test_bulunan_dagilim_gorev_basi_ve_toplam_ile_TUTARLI(arena):
    """`info['blocks']` görev başına bir sayı ve toplamı gerçekten büyütülen nöron.

    Bu liste doğrudan `fixed_discovered`'a beslenir; yanlışsa J1'in tohum eşleşmesi
    sessizce bozulur."""
    X, y, dm = arena
    _acc, tot, _eff, _bud, _nc, info = rdm.run_adaptive(
        NIN, X, y, X, y, dm, epochs=1, seed=0, task_cap=200)
    assert len(info["blocks"]) == len(rdm.TASKS)
    assert sum(info["blocks"]) == tot, (
        f"bulunan dağılım toplamı {sum(info['blocks'])} != büyütülen nöron {tot}")


def test_fixed_discovered_VERİLEN_dagilimi_aynen_aciyor(arena):
    """`run_fixed(blocks=[...])` tam olarak verilen görev-başı bloğu açmalı.

    VACUITY KAPANI: dağılım kasıtlı olarak NON-ÜNİFORM seçilir. Uygulama `blocks`'u
    yok sayıp üniform açsaydı toplam yine tutabilirdi; o yüzden görev-başı büyümeyi
    tek tek yakalıyoruz."""
    X, y, dm = arena
    blocks = [32, 16, 16, 32, 16]                 # non-üniform (toplam 112)
    seen = []
    orig_grow = type(rdm.make_net(NIN, 1, 0)).grow

    def spy(self, k, n_frozen=0):
        seen.append(k)
        return orig_grow(self, k, n_frozen=n_frozen)

    net_cls = type(rdm.make_net(NIN, 1, 0))
    net_cls.grow = spy
    try:
        _acc, total, _eff, bud = rdm.run_fixed(
            0, NIN, X, y, X, y, dm, epochs=1, seed=0,
            task_budget=[150] * len(rdm.TASKS), prune=True, blocks=blocks)
    finally:
        net_cls.grow = orig_grow

    assert seen == blocks, f"açılan görev-başı bloklar {seen} != verilen {blocks}"
    assert total == sum(blocks), f"toplam kapasite {total} != {sum(blocks)}"
    # bütçe eşleşmesi bozulmamalı (fixed_discovered da diğerleriyle aynı bütçeyi alır)
    assert bud.total >= 150 * len(rdm.TASKS)


def test_uniform_yol_DEGISMEDI(arena):
    """`blocks=None` (eski çağrı) hâlâ üniform `block`×görev açmalı — J1 değişikliği
    `fixed_prune`/`fixed_large` baseline'larını kaydırmamalı, yoksa I1 tablosuyla
    karşılaştırma geçersiz olur."""
    X, y, dm = arena
    _acc, total, _eff, _bud = rdm.run_fixed(
        16, NIN, X, y, X, y, dm, epochs=1, seed=0,
        task_budget=[150] * len(rdm.TASKS))
    assert total == 16 * len(rdm.TASKS)
