"""T5 kapısı — EŞLEŞEN PROSEDÜR ÇİFTİ. Bir CI'ı yalnız kendi testiyle kıyasla.

Neden var (ölçülmüş, tahmin değil). `docs/EVIDENCE.md` §C3 R2/H3'te bir karar satırı
şöyle etiketlenmişti:

    act − mag: Δ = −0.045  CI [−0.080, −0.010] 0-DIŞI  p = 0.0522
    ⚠ CI ↔ p ÇELİŞKİSİ → kesinleştirilmez

Çelişki yoktu. İki sayı **aynı istatistiği test etmiyordu**:

    CI      : `paired_bootstrap_diff`  → eşleşmiş farkın ORTALAMASI üzerinde
    p=0.0522: `wilcoxon_signed_rank`   → SIRALAR üzerinde (büyüklüğü atar)

Bootstrap CI'ın eşleşen hipotez testi **işaret-çevirme permütasyonudur** ve aynı
veride **p = 0.0376** verir. Yani "çelişki" bir **prosedür karışımıydı** ve bir
sonucu — üstelik BİZİM ALEYHİMİZE olan bir sonucu (apoptoz doğruluğu düşürüyor) —
gereksiz yere bastırıyordu.

Bu kapı üç şeyi çivi ler:
  1. `sign_flip_permutation` gerçekten CI ile aynı istatistiği test ediyor
     (kesin 2ⁿ sayım, bilinen değerlerde doğrulanmış).
  2. `ci_p_notu` GERÇEK çelişki ile PROSEDÜR FARKINI ayırıyor (iki yönlü).
  3. Regresyon: R2'nin gerçek verisinde dört sayı da beklenen değerde.
"""
import json
import os

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BENCH = os.path.join(_ROOT, "benchmarks")
if _BENCH not in os.sys.path:
    os.sys.path.insert(0, _BENCH)

import moat_aggregate as agg  # noqa: E402
import stats as st  # noqa: E402


def _kol(dosya, alan):
    yol = os.path.join(_BENCH, dosya)
    if not os.path.exists(yol):
        pytest.skip(f"{dosya} yok")
    rows = sorted((json.loads(l) for l in open(yol, encoding="utf-8") if l.strip()),
                  key=lambda r: r["seed"])
    return np.array([r[alan] for r in rows], float)


# --------------------------------------------------------------------------
# 1) Permütasyon testinin kendisi doğru mu
# --------------------------------------------------------------------------
def test_permutasyon_kesin_ve_simetrik():
    d = np.array([0.1, -0.2, 0.3, 0.05, -0.01, 0.4])
    r = st.sign_flip_permutation(d, np.zeros_like(d))
    assert r["exact"] and r["n"] == 6
    # işaretleri topluca çevirmek iki-yönlü p'yi DEĞİŞTİRMEMELİ
    r2 = st.sign_flip_permutation(-d, np.zeros_like(d))
    assert r["p_two_sided"] == pytest.approx(r2["p_two_sided"])
    # ulaşılabilir en küçük iki-yönlü p = 2/2^n
    assert r["min_two_sided_p"] == pytest.approx(2.0 / 64)


def test_permutasyon_uc_durumlar():
    # hepsi aynı yönde ve eşit → en uç: p = min_p
    d = np.ones(6)
    r = st.sign_flip_permutation(d, np.zeros_like(d))
    assert r["p_two_sided"] == pytest.approx(2.0 / 64)
    # tam simetrik veri → p = 1
    d = np.array([1.0, -1.0, 2.0, -2.0])
    r = st.sign_flip_permutation(d, np.zeros_like(d))
    assert r["p_two_sided"] == pytest.approx(1.0)
    # boş
    assert st.sign_flip_permutation([], [])["p_two_sided"] == 1.0


def test_wilcoxon_ile_ayni_sey_degil():
    """İkisi FARKLI istatistik — ayrıştığı bir örnek OLMALI, yoksa ayrım vacuous.

    Büyüklükten gelen etki: az sayıda büyük fark, çok sayıda küçük ters fark.
    Sıra-tabanlı test büyüklüğü attığı için burada daha az güçlüdür.
    """
    d = np.array([-0.15, -0.13, -0.11, -0.08, -0.07, -0.04,
                  -0.03, -0.01, 0.01, 0.03, 0.06, 0.06])
    z = np.zeros_like(d)
    p_perm = st.sign_flip_permutation(d, z)["p_two_sided"]
    p_wilc = st.wilcoxon_signed_rank(d, z)["p_two_sided"]
    assert p_perm < p_wilc, (p_perm, p_wilc)


# --------------------------------------------------------------------------
# 2) ci_p_notu — GERÇEK çelişki ile PROSEDÜR FARKINI ayırıyor mu (İKİ YÖNLÜ)
# --------------------------------------------------------------------------
def test_gercek_celiski_bildiriliyor():
    n = agg.ci_p_notu(dict(excl0=True, p=0.30, p_perm=0.087))
    assert n and "GERÇEK ÇELİŞKİ" in n[0]
    # ters yön de: CI 0 içeriyor ama eşleşen test anlamlı
    n = agg.ci_p_notu(dict(excl0=False, p=0.30, p_perm=0.02))
    assert n and "GERÇEK ÇELİŞKİ" in n[0]


def test_prosedur_farki_celiski_diye_bildirilmiyor():
    n = agg.ci_p_notu(dict(excl0=True, p=0.0522, p_perm=0.0376))
    assert n, "prosedür farkı hiç bildirilmedi — bilgi kayboluyor"
    assert "ÇELİŞKİ DEĞİL" in n[0]
    assert not any("GERÇEK ÇELİŞKİ" in x for x in n)
    # ve satırın nasıl SATILAMAYACAĞI yazılmalı
    assert any("SATILAMAZ" in x for x in n)


def test_uyusan_satir_susuyor():
    """Üçü de anlaşıyorsa not basılmamalı — her satırda çalan uyarı bilgi taşımaz."""
    assert agg.ci_p_notu(dict(excl0=True, p=0.001, p_perm=0.001)) == []
    assert agg.ci_p_notu(dict(excl0=False, p=0.40, p_perm=0.35)) == []


def test_p_perm_yoksa_sessiz():
    """Eski kayıtlar `p_perm` taşımayabilir — kapı çökmemeli."""
    assert agg.ci_p_notu(dict(excl0=True, p=0.09)) == []


# --------------------------------------------------------------------------
# 3) REGRESYON — R2'nin gerçek verisi (T5'in bulduğu dört sayı)
# --------------------------------------------------------------------------
def test_r2_act_mag_dort_sayi():
    """`act − mag`, n=12: CI 0-dışı · perm 0.0376 · wilcoxon 0.0522 · 9/12 aynı yön.

    Bu, T5'in ölçtüğü vakanın kendisidir ve sayılar kayarsa haber vermeli.
    """
    a = _kol("r2_crit_act.jsonl", "adaptive")
    b = _kol("r2_crit_mag.jsonl", "adaptive")
    bs = st.paired_bootstrap_diff(a, b)
    assert bs["excludes_zero"], bs
    assert bs["mean_diff"] == pytest.approx(-0.0448, abs=5e-4)
    assert st.sign_flip_permutation(a, b)["p_two_sided"] == pytest.approx(0.0376, abs=5e-4)
    assert st.wilcoxon_signed_rank(a, b)["p_two_sided"] == pytest.approx(0.0522, abs=5e-4)
    assert int(np.sum((a - b) < 0)) == 9, "aynı yön 9/12 olmalı (3/12 POZİTİF olanların sayısı)"
    # ve bu satır 'prosedür farkı' olarak sınıflanmalı, 'çelişki' değil
    d = dict(excl0=True, p=st.wilcoxon_signed_rank(a, b)["p_two_sided"],
             p_perm=st.sign_flip_permutation(a, b)["p_two_sided"])
    assert "ÇELİŞKİ DEĞİL" in agg.ci_p_notu(d)[0]


def test_i1_blok_ortalamali_gercekten_celisiyor():
    """Karşı örnek: I1'in blok-ortalamalı satırı eşleşen testte DE çelişiyor.

    Eğer T5'in düzeltmesi her satırı kurtarsaydı vacuous olurdu. Bu satırda
    perm p = 0.087 > 0.05 → geri çekme AYAKTA kalır (L3), ve artık doğru
    gerekçeyle. Kapı bu ayrımın gerçek veride çalıştığını kanıtlar.
    """
    # ⚠ run_block_sensitivity IMPORT EDİLMEZ: modül import anında argparse koşuyor
    # ve pytest'in argv'siyle çöküyor. Kayıtları doğrudan okuyoruz.
    a = _kol("k1_pool_12seed.jsonl", "adaptive")
    b = _kol("k1_pool_12seed.jsonl", "fixed_prune")
    p_perm = st.sign_flip_permutation(a, b)["p_two_sided"]
    assert p_perm > 0.05, f"tek-noktalı I1 perm p={p_perm} — beklenen null"
