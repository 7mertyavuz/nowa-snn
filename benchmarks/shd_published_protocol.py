"""F1.2 — Yayınlanmış bir baseline'a PROTOKOL EŞİTLENMESİ (SHD).

HEDEF CÜMLE (yol haritası F1.2): *"X makalesinin protokolünde onlar 0.78, biz 0.77."*
Bu script o cümlenin kurulabilmesi için gereken tek şeyi yapar: **aynı protokolde**
ölçmek.

REFERANS — Cramer, Stradmann, Schemmel, Zenke, *The Heidelberg spiking datasets for
the systematic evaluation of spiking neural networks* (arXiv:1910.07407; IEEE TNNLS
2020, DOI 10.1109/TNNLS.2020.3044364). Makalenin kendi PDF'inden okunan SHD **test**
doğrulukları:

    lineer SVM (spike-sayımı)                  ~%55
    RBF-çekirdek SVM (spike-sayımı)            ~%60
    ileri-beslemeli SNN                        SVM'lerin biraz ALTINDA
    **RSNN (recurrent SNN) — ana taban**       **71.4 ± 1.9 %**
    RSNN "best effort" (1024 nöron + girdi
      sıkıştırma + augmentation birlikte)      **83.2 ± 1.3 %**
    LSTM (zamansal histogram)                  **85.7 ± 1.4 %**

Protokol (makaleden): 20 sınıf, 700 kanal, ~8.2k train / ~2.3k test, ve kritik
olarak **konuşmacı-holdout**: 4 ve 5 numaralı konuşmacılar YALNIZ test kümesinde.
Resmi `shd_train.h5` / `shd_test.h5` dosyaları bu bölmeyi zaten taşır — bizim
`shd_data.load_shd()` fonksiyonumuz da onları okur, yani **bölme birebir aynı**.

────────────────────────────────────────────────────────────────────────────────
🔴 BU SCRIPT YAZILIRKEN BULUNAN METODOLOJİ HATASI
────────────────────────────────────────────────────────────────────────────────
Dokümanlardaki **SHD 0.774** sayısı `train_shd_gpu.train_once` tarafından
üretiliyor ve o fonksiyon şunu yapıyor:

    best = max(best, te)      # te = TEST kümesi doğruluğu

Yani **epoch seçimi test kümesi üzerinde** yapılıyor: 20 ölçüm noktasının en
iyisi raporlanıyor. Bu, test kümesini bir doğrulama kümesi gibi kullanmaktır ve
sonucu **iyimser yönde yanlıdır**. Cramer ve ark. ise ayrı bir validation kümesi
kullanır. Dolayısıyla **0.774 ile 71.4 % doğrudan kıyaslanamaz** — bu tam olarak
bu deponun 2026-07'de bütçe confound'unda öğrendiği hata ailesinden: kıyaslanan
iki sayı aynı protokolden gelmiyor.

BU SCRIPT'İN YAPTIĞI (temiz protokol):
  1. Resmi TRAIN kümesinden **konuşmacı-bağımsız olmayan** bir validation dilimi
     ayır (varsayılan %10, sınıf-dengeli, sabit tohum).
  2. Her değerlendirme noktasında validation doğruluğunu ölç.
  3. **En iyi VALIDATION epoch'unu seç**; raporlanan sayı o epoch'taki TEST
     doğruluğudur. Test kümesi model seçiminde HİÇ kullanılmaz.
  4. Karşılaştırma tablosunu yayınlanmış sayılarla birlikte bas.

Çalıştır (GPU önerilir):
    python shd_published_protocol.py                 # 512 nöron, 40 epoch
    python shd_published_protocol.py 512 40 0        # <nöron> <epoch> <aug>
    NOWA_MODEL=ssm2 python shd_published_protocol.py
"""
import os
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

import train_shd_gpu as tg
from shd_data import load_shd
from snn_gpu import backend_name

# Cramer ve ark. (arXiv:1910.07407) SHD TEST doğrulukları — makalenin PDF'inden.
PUBLISHED = [
    ("lineer SVM (spike-sayımı)", 0.55, "~", "spike sayımı, zamansal bilgi yok"),
    ("RBF SVM (spike-sayımı)", 0.60, "~", "spike sayımı, zamansal bilgi yok"),
    ("RSNN — makalenin ana SNN tabanı", 0.714, "±0.019", "recurrent LIF, surrogate grad"),
    ("RSNN best-effort (1024 nöron+aug)", 0.832, "±0.013", "en iyi SNN sonuçları"),
    ("LSTM (zamansal histogram)", 0.857, "±0.014", "spiking DEĞİL — üst referans"),
]


def _val_split(X, y, frac=0.10, seed=0):
    """Sınıf-dengeli validation dilimi. TEST'e DOKUNMAZ."""
    rng = np.random.default_rng(seed)
    idx_tr, idx_va = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = max(1, int(round(frac * len(idx))))
        idx_va.append(idx[:k]); idx_tr.append(idx[k:])
    return np.concatenate(idx_tr), np.concatenate(idx_va)


def train_clean(seed, nN, ep, gain, use_aug, lr, Xtr, ytr, Xva, yva, Xte, yte, dm,
                bs=128, verbose=True):
    """Temiz protokol: epoch seçimi VALIDATION'da, rapor TEST'te.

    Döndürür: (secilen_epoch, val_acc, test_acc_o_epochta, test_best_LEAKY).
    `test_best_LEAKY` yalnız KIYAS için hesaplanır — eski (yanlı) protokolün ne
    kadar iyimser olduğunu göstermek üzere; raporlanan sayı O DEĞİLDİR."""
    t0 = time.time()
    net = tg.Net(700, tg.N_CLASSES, capacity=nN, seed=seed, lr=lr, w_in_gain=gain)
    net.grow(nN)
    arng = np.random.default_rng(123 + seed)
    best_va, best_te_at_va, best_ep = -1.0, -1.0, -1
    leaky_best = -1.0
    for e in range(ep):
        o = np.random.default_rng(seed * 1000 + e).permutation(len(Xtr))
        for i in range(0, len(o), bs):
            b = o[i:i + bs]
            xb = tg.augment(Xtr[b], arng) if use_aug else Xtr[b]
            net.run(xb, tg.onehot(ytr[b], tg.N_CLASSES), dm, learn=True, loss="ce")
        if e % 2 == 1 or e == ep - 1:
            va = tg.evaluate(net, dm, Xva, yva)
            te = tg.evaluate(net, dm, Xte, yte)
            leaky_best = max(leaky_best, te)          # eski protokolün yaptığı
            if va > best_va:                           # SEÇİM YALNIZ VALIDATION'DA
                best_va, best_te_at_va, best_ep = va, te, e + 1
            if verbose:
                print(f"  ep{e+1:2d} val={va:.3f} test={te:.3f} "
                      f"(secili ep{best_ep}: val={best_va:.3f} test={best_te_at_va:.3f}) "
                      f"({time.time()-t0:.0f}s)", flush=True)
    return best_ep, best_va, best_te_at_va, leaky_best


def main():
    args = [a for a in sys.argv[1:] if a.replace('.', '', 1).isdigit()]
    nN = int(args[0]) if args else 512
    ep = int(args[1]) if len(args) > 1 else 40
    use_aug = int(args[2]) if len(args) > 2 else 1
    lr = float(args[3]) if len(args) > 3 else 5e-3
    seed = int(os.environ.get("NOWA_SEED", "0"))

    print("=" * 80)
    print("F1.2 — SHD: YAYINLANMIŞ PROTOKOLE EŞİTLENME (Cramer ve ark. 2020)")
    print("=" * 80)
    print(f"backend={backend_name()} model={tg.MODEL} | {nN} nöron, {ep} epoch, "
          f"aug={use_aug}, lr={lr}, seed={seed}")
    print("Bölme: resmi shd_train.h5 / shd_test.h5 → konuşmacı-holdout (4 ve 5 "
          "yalnız test'te)")
    print("Model seçimi: TRAIN'den ayrılan %10 validation. TEST seçimde KULLANILMAZ.\n")

    # SHD_DIR: veri deponun DIŞINDA duruyorsa (data/ .gitignore'da; worktree'lerde
    # hiç yoktur) buradan gösterilir. Verilmezse loader kendi arama sırasını izler
    # ve gerekirse indirir — worktree'de çalışırken bu 130 MB'lık gereksiz bir
    # indirmeye yol açıyordu.
    shd_dir = os.environ.get("SHD_DIR")
    Xall, yall, Xte, yte = (load_shd(nb_steps=tg.NB, dir=shd_dir) if shd_dir
                            else load_shd(nb_steps=tg.NB))
    itr, iva = _val_split(Xall, yall, frac=0.10, seed=seed)
    Xtr, ytr, Xva, yva = Xall[itr], yall[itr], Xall[iva], yall[iva]
    print(f"veri: train={Xtr.shape[0]} val={Xva.shape[0]} test={Xte.shape[0]} "
          f"({tg.N_CLASSES} sınıf, 700 kanal)\n")

    dm = np.zeros(tg.NB); dm[int(tg.NB * 0.3):] = 1.0
    sel_ep, va, te, leaky = train_clean(seed, nN, ep, 1.0, use_aug, lr,
                                        Xtr, ytr, Xva, yva, Xte, yte, dm)

    print("\n" + "-" * 80)
    print(f"{'yöntem':<38}{'SHD test ACC':>16}{'kaynak':>24}")
    print("-" * 80)
    for name, acc, pm, _note in PUBLISHED:
        print(f"{name:<38}{acc:>10.3f} {pm:<5}{'Cramer 2020':>22}")
    print(f"{'NOW-A (' + tg.MODEL + ', temiz protokol)':<38}{te:>10.3f} "
          f"{'':<5}{'bu koşum':>22}")
    print("-" * 80)
    print(f"Seçilen epoch: {sel_ep} (validation ACC {va:.3f}) — test o epoch'ta {te:.3f}")
    print(f"⚠ Eski (YANLI) protokolün vereceği sayı: {leaky:.3f} "
          f"= tüm epoch'ların en iyi TEST'i, +{leaky-te:.3f} iyimser yanlılık.")
    print("  Dokümanlardaki 0.774 bu yanlı yoldan geliyordu; kıyaslanabilir olan")
    print("  yukarıdaki temiz sayıdır.\n")

    rsnn = 0.714
    if te >= rsnn:
        print(f"SONUÇ: Cramer'ın ana RSNN tabanını ({rsnn:.3f}) GEÇİYORUZ "
              f"({te:.3f}, +{te-rsnn:.3f}).")
    else:
        print(f"SONUÇ: Cramer'ın ana RSNN tabanının ({rsnn:.3f}) ALTINDAYIZ "
              f"({te:.3f}, {te-rsnn:+.3f}).")
    print("  Best-effort RSNN 0.832 ve LSTM 0.857 referansları ayrıca yukarıda.")
    print("  ⚠ Kalan protokol farkları dürüstçe: (a) girdi 100 zaman-adımına")
    print("  binleniyor, (b) hiperparametreler bizim aramamızdan geliyor, (c) tek")
    print("  tohum — Cramer çok-tohum ortalama±std veriyor. Bunlar kapatılmadan")
    print("  'yendik' denmez; kurulabilen cümle 'aynı bölme ve aynı test kümesinde")
    print("  şu sayıyı alıyoruz'dur.")
    print("=" * 80)


if __name__ == "__main__":
    main()
