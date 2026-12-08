"""energy.py muhasebe testleri — enerji iddiası tek bir yanlış çarpımdan ibaret olmasın.

`benchmarks/energy.py` MNIST indirmesi gerektirdiği için CI'da uçtan uca koşamıyor;
bu yüzden ENERJİ MUHASEBESİ (SynOps/MAC formülleri, kesinlik sabitleri, kuantizasyon
ve bellek terimleri) burada veriden bağımsız olarak sabitleniyor. Manşet "~14×"
iddiasının hangi varsayımdan geldiği de bir testle çivileniyor: sabitler değişirse
test kırılır ve dokümandaki sayı sessizce yanlışa düşmez.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

energy = pytest.importorskip("energy")


# ---------------------------------------------------------------------------
# Kesinlik sabitleri (Horowitz ISSCC 2014, 45 nm)
# ---------------------------------------------------------------------------
def test_fp32_mac_toplama_ve_carpmanin_toplami():
    """E_MAC(FP32) = FP32 çarpma (3.7) + FP32 toplama (0.9) = 4.6 pJ."""
    assert energy.E_MAC == pytest.approx(4.6)
    assert energy.E_AC == pytest.approx(0.9)
    assert energy.E_MAC - energy.E_AC == pytest.approx(3.7)


def test_int8_sabitleri_fp32den_belirgin_ucuz():
    """int8 aritmetiği FP32'den ~20-30× ucuz; bu, '14×' iddiasının kırılma noktası."""
    assert energy.E_MAC_INT8 == pytest.approx(0.23)
    assert energy.E_AC_INT8 == pytest.approx(0.03)
    assert energy.E_MAC / energy.E_MAC_INT8 > 15
    assert energy.E_AC / energy.E_AC_INT8 > 15


def test_kesinlik_matrisinin_yonu():
    """Manşet oranın hangi varsayımdan geldiğini sabitle.

    FP32-SNN vs FP32-MLP  → en cömert oran (eski manşet)
    FP32-SNN vs int8-MLP  → en katı (sahadaki gerçek rakip); avantaj ÇÖKER
    int8-SNN vs int8-MLP  → tutarlı; oran FP32-FP32'ye yakın geri gelir
    """
    synops, macs = 1e6, 1e6            # eşit işlem sayısında saf sabit etkisi
    r_fp = (macs * energy.E_MAC) / (synops * energy.E_AC)
    r_mixed = (macs * energy.E_MAC_INT8) / (synops * energy.E_AC)
    r_int = (macs * energy.E_MAC_INT8) / (synops * energy.E_AC_INT8)
    assert r_fp > 1.0, "FP32-FP32'de op-başına SNN lehine olmalı"
    assert r_mixed < 1.0, "int8 ANN'e karşı op-başına SNN AVANTAJI KALMAZ"
    assert r_int > r_fp, "tutarlı int8'de oran geri gelir (hatta artar)"


# ---------------------------------------------------------------------------
# SynOps / MAC formülleri
# ---------------------------------------------------------------------------
def test_synops_formulu():
    """SynOps = giriş_spike×n + rec_spike×n + rec_spike×n_out."""
    got = energy.synops_snn(in_spk=10.0, rec_spk=20.0, n=5, n_out=3)
    assert got == pytest.approx(10 * 5 + 20 * 5 + 20 * 3)


def test_synops_spike_sayisiyla_dogrusal():
    """Ölçüm modeli lineer olmalı: 2× spike = 2× SynOps (apoptoz tasarrufunun temeli)."""
    a = energy.synops_snn(10.0, 20.0, 8, 4)
    b = energy.synops_snn(20.0, 40.0, 8, 4)
    assert b == pytest.approx(2 * a)


def test_sifir_spike_sifir_enerji():
    """Hiç spike yoksa olay-tetikli maliyet 0 — SNN'in tüm argümanı bu."""
    assert energy.synops_snn(0.0, 0.0, 100, 10) == 0.0


def test_mlp_mac_formulu():
    assert energy.macs_ann_mlp(784, 400, 10) == 784 * 400 + 400 * 10


def test_rnn_mac_zamanla_olceklenir():
    """Yoğun RNN her zaman adımında TÜM ağırlıkları çarpar → T ile lineer.
    SNN'in asıl avantajı burada: SynOps T ile değil, SPIKE sayısıyla ölçeklenir."""
    m1 = energy.macs_ann_rnn(784, 100, 10, T=1)
    m20 = energy.macs_ann_rnn(784, 100, 10, T=20)
    assert m20 == 20 * m1


# ---------------------------------------------------------------------------
# Bellek terimi
# ---------------------------------------------------------------------------
def test_bellek_aritmetigi_bastirir():
    """Yeniden-kullanım olmadan (R=1) SRAM okuma, int8 aritmetiğinden ~40× pahalı.
    Bu, 'sadece aritmetik' raporlamanın neden üst-sınır olduğunu gösterir."""
    assert energy.E_SRAM_RD8 / energy.E_MAC_INT8 > 5


def test_yeniden_kullanim_orani_ann_lehine_calisir():
    """ANN ağırlığı tile/batch içinde yeniden kullanır, olay-tetikli SNN daha az.
    R_ann arttıkça ANN'in toplam enerjisi düşer → SNN avantajı erir."""
    ops = 1e6

    def total(ops_, e_arith, reuse):
        return ops_ * e_arith + ops_ / reuse * energy.E_SRAM_RD8

    snn = total(ops, energy.E_AC_INT8, 1)
    ann_r1 = total(ops, energy.E_MAC_INT8, 1)
    ann_r64 = total(ops, energy.E_MAC_INT8, 64)
    assert ann_r1 > snn, "R=1'de SNN hâlâ önde"
    assert ann_r64 < ann_r1, "yeniden-kullanım ANN'i ucuzlatır"
    assert ann_r64 / snn < ann_r1 / snn, "SNN avantajı R_ann ile erir"


# ---------------------------------------------------------------------------
# ISO-ACCURACY yardımcısı (MNIST'siz smoke test)
# ---------------------------------------------------------------------------
def test_train_mlp_ogreniyor_sentetik_veride(monkeypatch):
    """train_mlp gerçekten öğreniyor mu? MNIST indirmeden, ayrılabilir sentetik
    veriyle doğrula (CI ağ erişimsiz koşabilsin). Ayrıca MAC sayımı h ile lineer."""
    rng = np.random.default_rng(0)
    C = 10
    proto = rng.normal(0, 1, (C, 784))
    def synth(n):
        y = rng.integers(0, C, n)
        X = proto[y] + rng.normal(0, 0.35, (n, 784))
        return X.astype(np.float32), y.astype(np.int64)
    Xtr, ytr = synth(2000)
    Xte, yte = synth(500)
    monkeypatch.setattr(energy, "load_mnist", lambda: (Xtr, ytr, Xte, yte))

    acc16, mac16 = energy.train_mlp(16, n_train=2000, epochs=6)
    acc64, mac64 = energy.train_mlp(64, n_train=2000, epochs=6)
    assert acc16 > 0.5, f"ayrılabilir veride şansın (0.1) çok üstünde olmalı, {acc16=}"
    assert acc64 > 0.5
    assert mac64 > mac16, "MAC gizli katman boyutuyla artmalı"
    assert mac16 == energy.macs_ann_mlp(784, 16, 10)
