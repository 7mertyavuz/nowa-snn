"""grow_er (ana-hat ScaledSNN grow/freeze) BİT-İZOLASYON regresyon kapısı — 4.3.

E2'de (region_snn) çözülen Adam-momentum sızıntısı ana-hat grow-protect yolunda da
vardı: run() donuk satırların gradyanını 0'lar (dW[:n_frozen]=0) AMA _adam momentum'u
(mW/vW) o nöronların KENDİ görevinden nonzero taşınır → g=0 iken bile
w -= lr·m/√v donuk gizli ağırlıkları iter (katastrofik unutma / izolasyon-ihlali).

Düzeltme (snn_scaled.ScaledSNN.grow): n_frozen>0 iken mW[:n_frozen]=vW[:n_frozen]=0
⇒ Adam adımı donuk satırlarda tam 0 ⇒ eski nöronlar BİT-AYNI kalır.

Bu test:
  (1) DÜZELTİLMİŞ grow ile eski gizli satırlar bir sonraki görev eğitiminde bit-aynı — GEÇMELİ.
  (2) Momentum-sıfırlama devre-dışı bırakılınca (bug'ın simülasyonu) satırlar KAYAR — hatanın
      gerçekliğini kanıtlar (kapı bug'a duyarlı, boş assert değil).
"""
import _console_utf8  # noqa: F401  (import-yan-etkisi: Windows utf-8 konsol)
import numpy as np
from snn_scaled import ScaledSNN, latency_encode, onehot

T = 20
DM = np.zeros(T); DM[T // 2:] = 1.0


def _tiny_task(rng, cls_a, cls_b, n=60, dim=64):
    """İki sınıflı oyuncak görev: sınıf-koşullu Gauss (deterministik seed)."""
    X = np.zeros((n, dim), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        c = cls_a if i % 2 == 0 else cls_b
        X[i] = np.clip(rng.normal(0.3 if c % 2 == 0 else 0.7, 0.15, dim), 0, 1)
        y[i] = c
    return X, y


def _train_task(net, X, y, n_frozen, epochs=3, batch=30):
    rng = np.random.default_rng(0)
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(order), batch):
            xb, yb = X[order[i:i + batch]], y[order[i:i + batch]]
            sp = latency_encode(xb, T)
            net.run(sp, onehot(yb, 10), DM, learn=True, n_frozen=n_frozen, loss="ce")


def _run(disable_fix=False):
    """task0 eğit → gizli satırları anlık-al → task1 eğit → satırlar değişti mi?
    disable_fix=True: grow'un momentum-sıfırlamasını atlar (bug simülasyonu)."""
    rng = np.random.default_rng(1)
    net = ScaledSNN(64, 10, capacity=400, seed=0, lr=5e-3, w_in_gain=5.0)

    X0, y0 = _tiny_task(rng, 0, 1)
    net.grow(100, n_frozen=0)
    _train_task(net, X0, y0, n_frozen=0)
    n0 = net.n
    W_snap = net.W[:n0].copy()          # donacak gizli satırlar

    X1, y1 = _tiny_task(rng, 2, 3)
    n_frozen = net.n
    net.grow(100, n_frozen=n_frozen)
    if disable_fix:                      # bug'ı geri getir: donuk moment'i nonzero bırak
        net.mW[:n_frozen] = _run._saved_m
        net.vW[:n_frozen] = _run._saved_v
    _train_task(net, X1, y1, n_frozen=n_frozen)

    return np.array_equal(W_snap, net.W[:n0]), float(np.abs(W_snap - net.W[:n0]).max())


def _run_capture_moment():
    """Bug simülasyonu için: task0 sonrası donuk satırların GERÇEK (nonzero) moment'ini
    yakala; _run(disable_fix=True) bunu geri yükleyerek düzeltmesiz davranışı taklit eder."""
    rng = np.random.default_rng(1)
    net = ScaledSNN(64, 10, capacity=400, seed=0, lr=5e-3, w_in_gain=5.0)
    X0, y0 = _tiny_task(rng, 0, 1)
    net.grow(100, n_frozen=0)
    _train_task(net, X0, y0, n_frozen=0)
    n0 = net.n
    _run._saved_m = net.mW[:n0].copy()
    _run._saved_v = net.vW[:n0].copy()
    return n0


def test_grow_er_bit_isolation():
    """DÜZELTİLMİŞ grow: eski gizli satırlar bir sonraki görevde bit-aynı."""
    identical, maxdiff = _run(disable_fix=False)
    assert identical, f"donuk satırlar KAYDI (maxΔ={maxdiff:.2e}) — momentum sızıntısı düzeltilmemiş"
    print(f"  ✓ grow_er bit-izolasyonu: eski gizli satırlar BİT-AYNI (maxΔ=0)")


def test_bug_is_real():
    """Momentum sıfırlaması devre-dışı → satırlar KAYAR (kapı bug'a duyarlı)."""
    _run_capture_moment()
    identical, maxdiff = _run(disable_fix=True)
    assert not identical, "beklenen: düzeltmesiz momentum sızıntısı satırları kaydırmalı"
    print(f"  ✓ bug gerçek: momentum sıfırlanmazsa donuk satırlar kayar (maxΔ={maxdiff:.2e})")


if __name__ == "__main__":
    test_bug_is_real()
    test_grow_er_bit_isolation()
    print("\nGROW_ER YERELLİK SERTİFİKASI GEÇTİ (Adam-momentum sızıntısı düzeltildi, 4.3).")
