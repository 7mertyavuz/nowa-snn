"""Nörogenez × e-prop uygunluk izleri — davranışı sabitleyen kapı (F1.5 / B5).

SORU (dış değerlendirmeden, `docs/external audit notes` Üye A-2). Ağ büyürken
uygunluk izlerine ne oluyor — sıfırlanıyor mu, korunuyor mu, yeni nöron eskisinin
izini miras alıyor mu? Cevap, kuralın hâlâ e-prop olup olmadığını belirler ve bir
preprint'te ilk sorulacak sorulardandır.

CEVAP. Soru bu uygulamada oluşmuyor: izler (`zbar`, `zbo`) `run()` gövdesinde tanımlı
**yerel** dizilerdir ve her çağrının başında sıfırdan kurulur — nesne durumu değildir.
Nörogenez/apoptoz ise çağrılar ARASINDA yapılır, hiçbir zaman dizinin ortasında değil.
Dolayısıyla büyüme hiçbir izi kesemez, yeni nöron iz miras alamaz, ve kural e-prop
olarak kalır. Tam muhakeme: `docs/ARCHITECTURE.md` §"Nörogenez × uygunluk izleri".

BU DOSYA o muhakemenin dayandığı üç davranışı kilitler. Biri kırılırsa dokümandaki
argüman da geçersizdir — o yüzden testler assert mesajlarında dokümanı işaret eder.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

snn_scaled = pytest.importorskip("snn_scaled")
ScaledSNN = snn_scaled.ScaledSNN
onehot = snn_scaled.onehot

F = np.float32
NIN, NOUT, CAP, T, B = 6, 3, 24, 8, 4


def _net(n0=6, seed=0):
    net = ScaledSNN(NIN, NOUT, capacity=CAP, seed=seed, lr=1e-2)
    net.grow(n0)
    return net


# ⚠ ISINMA ŞART. `grow()` yeni nöronun head sütununu SIFIRLAR ("head'ler yeni
# nörona kör başlasın"). Geri geçişte G = err @ W_out olduğundan, head sütunu
# sıfırken recurrent gradyan dW TAM SIFIRDIR — tüm nöronları grow() ile eklenmiş
# taze bir ağda ilk çağrı yalnız head'i öğretir. Isınma yapmadan yazılan bir
# "gradyan eşit mi" testi 0 == 0 diye VACUOUS geçerdi (bu dosyanın ilk hâli öyleydi;
# vacuity kapanı yakaladı). O yüzden her test önce ağı ısıtır ve gradyanın
# sıfırdan farklı olduğunu ayrıca assert eder.
def _warmup(net, n_calls=3):
    """Head'e sıfırdan farklı ağırlık kazandır → recurrent yol canlansın."""
    for s in range(n_calls):
        X, tgt, dm = _batch(seed=10 + s)
        net.run(X, tgt, dm, learn=True)
    return net


def _snapshot(net):
    return dict(W=net.W.copy(), heads=[h.copy() for h in net.heads],
                mW=net.mW.copy(), vW=net.vW.copy(),
                mH=[m.copy() for m in net.mH], vH=[v.copy() for v in net.vH],
                tW=net.tW, tH=list(net.tH))


def _restore(net, s):
    net.W[:] = s["W"]
    for h, h0 in zip(net.heads, s["heads"]):
        h[:] = h0
    net.mW[:] = s["mW"]; net.vW[:] = s["vW"]
    for m, m0 in zip(net.mH, s["mH"]):
        m[:] = m0
    for v, v0 in zip(net.vH, s["vH"]):
        v[:] = v0
    net.tW = s["tW"]; net.tH = list(s["tH"])


def _batch(seed=1, zero=False):
    rng = np.random.default_rng(seed)
    X = np.zeros((B, T, NIN), F) if zero else (rng.random((B, T, NIN)) < 0.3).astype(F)
    y = rng.integers(0, NOUT, B)
    dm = np.zeros(T); dm[T // 2:] = 1.0
    return X, onehot(y, NOUT), dm


def test_izler_cagrilar_arasi_TASINMIYOR():
    """(a) Aynı çağrıyı aynı ağırlıklarla iki kez yapmak BİT-AYNI gradyan vermeli.

    İzler nesne durumu olsaydı ikinci çağrı birincinin kalıntısını görür ve farklı
    gradyan üretirdi. Bit-aynılık, izlerin her çağrıda sıfırdan kurulduğunun
    doğrudan kanıtıdır — ve büyümenin (çağrılar ARASINDA olduğu için) hiçbir izi
    kesemeyeceği argümanı buna dayanır.
    """
    net = _warmup(_net())
    X, tgt, dm = _batch()
    snap = _snapshot(net)

    net.run(X, tgt, dm, learn=True)
    dW1 = net.W - snap["W"]

    _restore(net, snap)                 # ağırlık + optimizer durumunu birebir geri al
    net.run(X, tgt, dm, learn=True)
    dW2 = net.W - snap["W"]

    assert np.count_nonzero(dW1) > 0, (
        "recurrent gradyan sıfır — ısınma yetmemiş, test vacuous olurdu "
        "(bkz. _warmup dokümantasyonu).")
    assert np.array_equal(dW1, dW2), (
        f"iki özdeş çağrı farklı gradyan üretti (maxΔ={np.abs(dW1-dW2).max():.3e}) — "
        f"uygunluk izleri çağrılar arasında TAŞINIYOR demektir. Bu doğruysa "
        f"docs/ARCHITECTURE.md §'Nörogenez × uygunluk izleri' argümanı geçersizdir.")


def test_buyume_sonrasi_iz_genisligi_n_in_arti_n():
    """(b) İz tensörünün genişliği topolojiyle birlikte büyümeli (n_in + n).

    `zbar` presinaptik kaynakları indeksler: n_in giriş + n recurrent. Büyümeden
    sonraki ilk çağrıda genişlik güncellenmezse yeni nöronlar kredi atamasına hiç
    giremez (sessiz kapasite kaybı).
    """
    net = _net(n0=6)
    seen = {}
    orig_cat = np.concatenate

    def spy(arrays, axis=0, **kw):
        out = orig_cat(arrays, axis=axis, **kw)
        if axis == 1 and out.ndim == 2 and out.shape[0] == B:
            seen["width"] = out.shape[1]      # run() içindeki `pre` = [x_t, z]
        return out

    X, tgt, dm = _batch()
    np.concatenate = spy
    try:
        net.run(X, tgt, dm, learn=True)
        w_before = seen.get("width")
        net.grow(5)
        net.run(X, tgt, dm, learn=True)
        w_after = seen.get("width")
    finally:
        np.concatenate = orig_cat

    assert w_before == NIN + 6, f"büyüme öncesi iz genişliği {w_before}, beklenen {NIN+6}"
    assert w_after == NIN + 11, f"büyüme sonrası iz genişliği {w_after}, beklenen {NIN+11}"


def test_sifir_girdide_buyuyen_agin_gradyani_TAM_SIFIR():
    """(c) Miras-iz kapanı: hiç girdi yoksa hiç iz birikmemeli → gradyan tam 0.

    Bu, apoptoz sonrası SLOT YENİDEN KULLANIMI için kritik: serbest listeye dönen
    bir slot yeniden dolduğunda yeni nöron eski sakininin izini miras alsaydı,
    sıfır girdi altında bile sıfır-olmayan bir gradyan görürdük. (Ağırlık tarafındaki
    'hayalet bağlantı' riski ayrı; onu prune_neuron'un fan-in temizliği kapatır.)

    ⚠ ÖLÇÜLEN ŞEY GRADYANDIR, AĞIRLIK DEĞİŞİMİ DEĞİL. Isınmış bir ağda Adam
    momentumu (mW/vW) sıfırdan farklıdır; gradyan tam 0 olsa bile
    `w -= lr·m/√v` adımı ağırlığı kaydırır (engineering methodology contract "bilinen tuzaklar" #5 —
    donmuş satırlarda gerçek bir bug olarak da belgelenmiştir). Ölçüldü: bu testin
    ağırlık-farkı ölçen ilk hâlinde sıfır girdide 35 ağırlık maxΔ=7.0e-03 ile
    değişiyordu — iz mirası yüzünden değil, momentum yüzünden. O yüzden `_adam`'a
    giden gradyan doğrudan yakalanır.
    """
    net = _warmup(_net(n0=6))                  # head canlı olsun (yoksa vacuous)
    net.grow(6)                                # slot büyümesi + yeni nöronlar

    grads = []
    orig_adam = type(net)._adam

    def spy_adam(self, w, g, m, v, t):
        if g.shape[1] == self.n_in + self.n:    # recurrent dW (head dWo değil)
            grads.append(np.asarray(g).copy())
        return orig_adam(self, w, g, m, v, t)

    type(net)._adam = spy_adam
    try:
        Xz, tgt, dm = _batch(zero=True)
        net.run(Xz, tgt, dm, learn=True)
        g_zero = grads[-1]
        Xr, tgt_r, dm_r = _batch(zero=False)
        net.run(Xr, tgt_r, dm_r, learn=True)
        g_real = grads[-1]
    finally:
        type(net)._adam = orig_adam

    assert np.count_nonzero(g_zero) == 0, (
        f"sıfır girdide recurrent gradyanın {np.count_nonzero(g_zero)} elemanı "
        f"sıfırdan farklı (max|g|={np.abs(g_zero).max():.3e}) — büyüyen ağ "
        f"sıfırdan farklı bir uygunluk izi görüyor, yani iz mirası var.")

    # VACUITY KAPANI: yukarıdaki assert öğrenme yolu tamamen kırıksa da geçerdi.
    assert np.count_nonzero(g_real) > 0, (
        "gerçek girdide de gradyan sıfır — öğrenme yolu kırık, bu testin "
        "sıfır-girdi assert'i vacuous olarak geçiyordu.")
