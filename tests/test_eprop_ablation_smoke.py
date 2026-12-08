"""`eprop.py --ablation` duman testi — yerellik ablation yolu çalışır durumda kalsın.

NEDEN. "Tamamen yerel" iddiası 2026-07'de daraltıldı: e-prop simetrik geri-besleme
(B = W_out) kullanıyor, bu **ağırlık taşıma** (weight transport) gerektiriyor.
Feedback alignment (sabit rastgele B) ablation'ı bedeli sayıyla verdi: son MSE
0.025 → 0.180 (**7.08×**, 6/6 tohum). Bu ablation, README/one_pager/is_plani'deki
yerellik paragrafının dayanağıdır.

BU TESTİN KAPSAMI — kasıtlı olarak DAR:
  * `feedback="symmetric"` ve `feedback="random"` yollarının İKİSİ de koşuyor mu,
  * ikisi de gerçekten ÖĞRENİYOR mu (MSE düşüyor mu),
  * `ablation()` fonksiyonu uçtan uca çağrılabiliyor mu.

**Bedel oranı (7.08×) BİLEREK assert EDİLMİYOR.** Kısa koşumda varyans yüksektir;
bir eşiğe bağlamak testi kırılgan yapar ve CI'ı gürültüyle doldururdu. Sayının
kendisi `python eprop.py --ablation` ile 6 tohumda üretilir ve dokümana elle
işlenir. Buradaki iş yalnız *yolun çürümesini* engellemek: ablation kodu sessizce
bozulursa yerellik iddiasının dayanağı da sessizce kaybolur.
"""
import io
import os
import sys
from contextlib import redirect_stdout

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

eprop = pytest.importorskip("eprop")

# epochs=100 SEÇİLDİ, keyfi değil: feedback alignment YAVAŞ hizalanır. Ölçüldü
# (T=50, n_rec=20, seed=2): epochs=25'te random MSE 0.1178 -> 0.1398, yani HENÜZ
# DÜŞMÜYOR; 50'de 0.0748, 100'de 0.0207. Daha kısa bir smoke, çalışan kodu
# "bozuk" diye raporlardı. 100 epoch CI'da ~0.2 s sürüyor.
SMOKE = dict(epochs=100, T=50, n_rec=20)


@pytest.mark.parametrize("feedback", ["symmetric", "random", "sign"])
def test_her_iki_geri_besleme_yolu_ogreniyor(feedback):
    """Üç yol da koşmalı ve MSE'yi düşürmeli. `random` kırılırsa yerellik ablation'ı,
    `sign` kırılırsa F1.4'ün "1-bit taşıma yeter" sonucu doğrulanamaz hale gelir."""
    first, last = eprop.train_once(feedback, seed=2, **SMOKE)
    assert last < first, (
        f"feedback={feedback}: MSE düşmüyor ({first:.5f} → {last:.5f}) — "
        f"öğrenme yolu bozuk.")
    assert last == last, f"feedback={feedback}: MSE NaN"      # NaN kapanı


def test_ablation_uctan_uca_calisiyor(monkeypatch):
    """`ablation()` iki tohumla uçtan uca koşabilmeli ve iki yolu da döndürmeli.

    `train_once` kısa-koşum parametreleriyle sarmalanıyor; amaç sayı üretmek değil,
    fonksiyonun (istatistik bloğu dahil) çalıştığını doğrulamak."""
    orig = eprop.train_once
    monkeypatch.setattr(eprop, "train_once",
                        lambda fb, seed, **kw: orig(fb, seed, **SMOKE))

    with redirect_stdout(io.StringIO()):                     # çıktıyı bastır
        res = eprop.ablation(seeds=(0, 1))

    assert set(res) == {"symmetric", "random"}
    for name, arr in res.items():
        assert len(arr) == 2, f"{name}: 2 tohum bekleniyordu, {len(arr)} geldi"
        assert (arr > 0).all(), f"{name}: MSE pozitif olmalı"
