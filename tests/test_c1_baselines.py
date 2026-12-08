"""C1 baseline kapısı — "SNN gerekli" saman-adamının geri gelmesini engeller.

BULUNAN HATA (2026-07). C1 tablosu SNN=1.000'i yalnız `rate_linear` (zaman-toplamı +
lineer softmax) ≈0.32 ile kıyaslayıp bundan *"SNN gerekli"* sonucunu çıkarıyordu. Ama
`make_temporal`'da sınıf bilgisi tamamen "hangi kanal NE ZAMAN" zamanlamasındadır ve
kanal marjinali sınıflar arası ~özdeştir: **zaman ekseninde toplam almak bilgiyi
fiziksel olarak yok eder**, yani o baseline tanım gereği başarısız olmak zorundaydı.
Tam koşumda düz **lineer** sınıflandırıcı (`flat_linear`) aynı görevi **1.000** ile
çözüyor. İddia geri çekildi.

BU TESTİN SÖZLEŞMESİ — iki yönlü, çünkü tek yönlüsü yanıltıcı olurdu:
  1. `flat_linear` (zamanı GÖREN, spiking OLMAYAN, lineer) şansın **belirgin**
     üstünde olmalı. Kırılırsa: ya görev değişti ya baseline bozuldu — her iki
     durumda da "SNN gerekli" iddiası sessizce geri sızabilir.
  2. `rate_linear` (zaman-TOPLAMI) düşük kalmalı. Bu, 1'in anlamlı olmasını sağlar:
     görev gerçekten zamansaldır, `flat_linear`'ın başarısı görevin bozulmasından
     değil zamanı görmesinden gelir.

⚠ BU TESTİ YAZARKEN BULUNAN TUZAK (belgelenmeye değer). `make_temporal`'ın
"kanal marjinali sınıf-bağımsız" özelliği **parametreye bağlıdır**, otomatik değil:
generator `step = n_ch // T` kullanır ve rate-körlüğü ancak **step·T == n_ch**
olduğunda sağlanır (o zaman her kanal örnek başına tam ~bir kez ateşler). Aksi
halde faz süpürmesi kanalların yalnız bir alt kümesini gezer, gezilen küme
başlangıç fazına yani SINIFA bağlı olur ve zaman-toplamı sınıfı ele verir.
Ölçüldü: (n_cls=4, n_ch=40, T=24) → step=1, step·T=24≠40 → rate_linear **1.000**
(görev bozulur); (4, 40, 20) → step=2, step·T=40=n_ch → rate_linear **0.283**
(şans 0.250, görev sağlam). Bu yüzden aşağıda invaryant açıkça assert edilir —
biri parametreleri değiştirdiğinde C1 anlatısı sessizce çürümesin.

Küçük veriyle koşar (4 sınıf, per_class=60) — bilimsel sonuç üretmez, tam koşum
`benchmarks/run_temporal.py`'dedir. Buradaki iş yalnız iddiayı kilitlemek.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

temporal_task = pytest.importorskip("temporal_task")

F = np.float32
NCLS, NCH, T = 4, 40, 20   # step=2 → step·T == n_ch (invaryant, aşağıda assert)
CHANCE = 1.0 / NCLS          # 0.25


def _onehot(y, c):
    t = np.zeros((len(y), c), F)
    t[np.arange(len(y)), y] = 1.0
    return t


def _linear_softmax(Ftr, ytr, Fte, yte, epochs=60, lr=0.05):
    """Saf-NumPy lineer softmax — `run_temporal`'daki baseline'ların özü."""
    W = np.zeros((Ftr.shape[1], NCLS), F)
    b = np.zeros(NCLS, F)
    for ep in range(epochs):
        o = np.random.default_rng(ep).permutation(len(Ftr))
        for i in range(0, len(o), 64):
            xb, yb = Ftr[o[i:i + 64]], ytr[o[i:i + 64]]
            z = xb @ W + b
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            d = (p - _onehot(yb, NCLS)) / len(xb)
            W -= lr * xb.T @ d
            b -= lr * d.sum(0)
    return float(((Fte @ W + b).argmax(1) == yte).mean())


@pytest.fixture(scope="module")
def data():
    Xtr, ytr = temporal_task.make_temporal(n_classes=NCLS, n_ch=NCH, T=T,
                                           per_class=60, seed=0)
    Xte, yte = temporal_task.make_temporal(n_classes=NCLS, n_ch=NCH, T=T,
                                           per_class=30, seed=100)
    return Xtr, ytr, Xte, yte


def test_flat_linear_sansin_belirgin_ustunde(data):
    """SÖZLEŞME 1: zamanı gören DÜZ LİNEER sınıflandırıcı görevi çözüyor.

    Bu geçtiği sürece 'bu görev SNN gerektiriyor' denemez."""
    Xtr, ytr, Xte, yte = data
    acc = _linear_softmax(Xtr.reshape(len(Xtr), -1).astype(F), ytr,
                          Xte.reshape(len(Xte), -1).astype(F), yte)
    assert acc > 0.70, (
        f"flat_linear ACC={acc:.3f}, şans={CHANCE:.3f}. Zamanı gören LİNEER "
        f"baseline artık görevi çözemiyor — ya görev değişti ya baseline bozuldu. "
        f"C1'in 'SNN gerekli' saman-adamı bu testle engelleniyordu.")


def test_rate_linear_dusuk_kaliyor(data):
    """SÖZLEŞME 2: zaman-toplamı baseline'ı düşük kalmalı (görev gerçekten zamansal).

    Bu olmadan Sözleşme 1 bir şey kanıtlamaz — görev kolaylaşmış da olabilirdi."""
    Xtr, ytr, Xte, yte = data
    Ftr, Fte = Xtr.sum(1), Xte.sum(1)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    acc = _linear_softmax(((Ftr - mu) / sd).astype(F), ytr,
                          ((Fte - mu) / sd).astype(F), yte)
    assert acc < 0.60, (
        f"rate_linear ACC={acc:.3f} — zaman-toplamı baseline'ı görevi çözüyor. "
        f"Görev artık zamansal DEĞİL; C1 anlatısı baştan gözden geçirilmeli. "
        f"İlk bakılacak yer: step·T == n_ch invaryantı (bkz. modül docstring'i).")


def test_zamansal_bilgi_farki_yonlu(data):
    """İkisini tek assert'te bağla: flat_linear, rate_linear'ı belirgin geçmeli.
    Ölçtüğümüz şey 'zamanı görmenin' değeridir — spiking'in değil."""
    Xtr, ytr, Xte, yte = data
    flat = _linear_softmax(Xtr.reshape(len(Xtr), -1).astype(F), ytr,
                           Xte.reshape(len(Xte), -1).astype(F), yte)
    Ftr, Fte = Xtr.sum(1), Xte.sum(1)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    rate = _linear_softmax(((Ftr - mu) / sd).astype(F), ytr,
                           ((Fte - mu) / sd).astype(F), yte)
    assert flat - rate > 0.25, (
        f"flat_linear({flat:.3f}) − rate_linear({rate:.3f}) = {flat-rate:+.3f}; "
        f"zamanı görmenin katkısı kaybolmuş.")


def test_gorev_invaryanti_step_carpi_T_esittir_n_ch():
    """Rate-körlüğünün ÖN KOŞULU: her kanal örnek başına ~bir kez ateşlemeli.

    `make_temporal` step = n_ch // T kullanır. step·T < n_ch olduğunda faz
    süpürmesi kanalların yalnız bir alt kümesini gezer; gezilen küme başlangıç
    fazına (= sınıfa) bağlı olur ve zaman-toplamı sınıfı ELE VERİR — görev
    sessizce "zamansal" olmaktan çıkar. Ölçülen: (4,40,24) → rate 1.000;
    (4,40,20) → rate 0.283. Bu invaryant kırılırsa C1'in tüm okuması geçersizdir.
    """
    step = NCH // T if NCH >= T else 1
    assert step * T == NCH, (
        f"step({step})·T({T}) = {step*T} != n_ch({NCH}) — görev artık rate-kör "
        f"değil; testin parametreleri C1'in ölçtüğü şeyi ölçmüyor.")
