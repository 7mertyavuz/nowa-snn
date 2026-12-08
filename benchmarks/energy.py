"""
C2 — Enerji ölçüm modeli (SynOps × pJ): "enerji-verimli"yi ÖLÇÜLMÜŞ sayı yap.

Gerekçe (docs/history/GELISTIRME_PLANI_v3.md, Sütun 3): SAFA-SNN (ICLR 2026) baseline'a göre %20
düşük enerji raporluyor; NOW-A'in enerji iddiası şimdiye dek ölçülmemişti. Bu modül
o boşluğu kapatır — dış veri gerektirmez, mevcut eğitilmiş ScaledSNN üzerinde
GERÇEK spike sayımı yapar.

Yöntem (literatür standardı):
  * SNN maliyeti  = SynOps (sinaptik accumulate işlemi) × E_AC
  * ANN maliyeti  = MAC (çarp-topla) × E_MAC
  * Referans enerji (45 nm CMOS, Horowitz ISSCC 2014; SNN-enerji literatüründe
    yaygın kullanılan değerler): 32-bit FP toplama E_AC = 0.9 pJ,
    32-bit FP çarp-topla E_MAC = 4.6 pJ (3.7 çarpma + 0.9 toplama).
  * SynOps sayımı: her PRE-sinaptik spike, bağlı olduğu her POST nörona bir
    accumulate tetikler. Yani katman başına SynOps = Σ_t (#spike_pre) × fan_out.
    Bu, ölçülen gerçek spike sayısından türetilir (tahmin değil).

Üç çıktı:
  (1) Çıkarım-başı enerji: NOW-A-SNN (seyrek, olay-tetikli) vs eşdeğer yoğun ANN.
  (2) Apoptoz enerji kancası: B2'nin "yarı parametre" (250 vs 500 etkin nöron)
      sonucu doğrudan enerji tasarrufu tablosuna döner — SynOps ~ etkin-nöronla
      ölçekleniyor.
  (3) Kodlama enerjisi: TTFS/latency (az spike) vs Poisson (çok spike) —
      coding_compare'in "8× az spike" sonucu enerjiye bağlanır.

Kullanım:
    python3 energy.py            # tam ölçüm (MNIST cache'ten eğitir, ~40 s CPU)
    python3 energy.py fast       # hızlı (daha az eğitim örneği)
"""
import sys
import time

import _console_utf8  # noqa: F401  (Türkçe Windows konsolu cp1254 → ≈ çökertiyordu)
import numpy as np

from snn_scaled import (ScaledSNN, latency_encode, load_mnist, onehot,
                        poisson_encode)

F = np.float32

# --- referans enerji sabitleri (45 nm CMOS, Horowitz ISSCC 2014; pJ) ---------
E_AC = 0.9    # pJ / accumulate (32-bit FP toplama)  → SNN sinaptik işlem
E_MAC = 4.6   # pJ / multiply-accumulate (32-bit FP) → ANN sinaptik işlem
#
# DÜRÜSTLÜK DÜZELTMESİ (2026-07) — yukarıdaki iki sabit FP32'dir ve SNN
# literatürünün standardıdır, ama SAHADA KONUŞLANAN hiçbir edge ANN'i FP32
# koşmaz; int8 kuantizasyon fiilen varsayılandır. FP32 SNN'i FP32 ANN'e karşı
# ölçmek "14×" gibi bir sayı verir, ama gerçek rakip int8 ANN'dir. Ayrıca
# tutarlılık gerekir: ANN'i kuantize ediyorsak SNN'i de kuantize etmeliyiz.
# Aşağıdaki sabitlerle 2×2 kesinlik matrisi basılır ve okuyucu hangi
# karşılaştırmanın hangi sayıyı verdiğini görür.
E_AC_INT8 = 0.03    # pJ / 8-bit tamsayı toplama
E_MAC_INT8 = 0.23   # pJ / 8-bit MAC (0.20 çarpma + 0.03 toplama)
#
# BELLEK — nöromorfik enerji literatürünün bilinen kör noktası. Aritmetik
# genelde toplam enerjinin küçük parçasıdır; ağırlık/durum trafiği baskındır.
# Horowitz 2014, 45 nm: 8 KB SRAM'den 32-bit okuma ≈ 5 pJ, DRAM ≈ 640 pJ.
# Bir SynOp en az bir ağırlık okuması gerektirir. Yeniden-kullanım (reuse)
# faktörü mimariye bağlıdır: yoğun ANN batch/tile ile ağırlığı çok kez kullanır,
# olay-tetikli SNN ise seyrek ve düzensiz eriştiği için daha az yeniden-kullanır.
E_SRAM_RD32 = 5.0   # pJ / 32-bit SRAM okuma (8 KB blok)
E_SRAM_RD8 = 1.25   # pJ / 8-bit SRAM okuma (~genişlikle ölçeklenir)


def count_spikes(net, X, dm, bs=500):
    """Eğitilmiş ScaledSNN'i ileri koşup GERÇEK spike sayılarını toplar.

    Döndürür: örnek-başı ortalama
      in_spk  — girişte ateşleyen (nonzero) toplam spike (tüm T üzerinde)
      rec_spk — recurrent katmandaki toplam spike (tüm T üzerinde)
      T, n    — zaman adımı ve etkin nöron sayısı
    Bu sayılar SynOps'un tek gerçek girdisidir; fan-out ile çarpılıp enerjiye döner.
    """
    n, nin = net.n, net.n_in
    a, thr = net.alpha, net.thr
    Wact = net.W[:n, :nin + n]
    tot_in = 0.0
    tot_rec = 0.0
    N = len(X)
    T = len(dm)
    for i in range(0, N, bs):
        xb = X[i:i + bs]
        sp = latency_encode(xb, T)          # (b, T, nin) binary spike
        b = len(xb)
        v = np.zeros((b, n), F); z = np.zeros((b, n), F)
        tot_in += float(sp.sum())           # her giriş spike'ı bir kez
        for t in range(T):
            pre_x = sp[:, t, :]
            v = a * v + np.concatenate([pre_x, z], 1) @ Wact.T - z * thr
            z = (v > thr).astype(F)
            tot_rec += float(z.sum())
    return tot_in / N, tot_rec / N, T, n


def synops_snn(in_spk, rec_spk, n, n_out):
    """Ölçülen spike sayılarından örnek-başı SynOps (accumulate).

    * giriş→recurrent: her giriş spike'ı n post-nörona bağlanır → in_spk × n
    * recurrent→recurrent: her recurrent spike n post-nörona → rec_spk × n
    * recurrent→head: her recurrent spike n_out çıkışa → rec_spk × n_out
    """
    return in_spk * n + rec_spk * n + rec_spk * n_out


def macs_ann_rnn(nin, n, n_out, T):
    """Aynı topolojide YOĞUN (spike'sız) bir RNN'in örnek-başı MAC'ı: her zaman
    adımında tüm ağırlıklar çarpılır (olay-tetikleme yok). Adil üst-referans."""
    per_step = (nin + n) * n + n * n_out
    return per_step * T


def macs_ann_mlp(nin, h, n_out):
    """Statik yoğun MLP (nin-h-n_out) örnek-başı MAC — tek geçiş, zaman yok."""
    return nin * h + h * n_out


def train_snn(n_neurons, n_train, epochs, seed=0):
    """MNIST'te kısa eğitim — gerçekçi spike oranı için (BENCHMARKS: ~%6-10)."""
    Xtr, ytr, Xte, yte = load_mnist()
    idx = np.random.default_rng(seed).choice(len(Xtr), n_train, replace=False)
    Xtr, ytr = Xtr[idx], ytr[idx]
    T = 20
    dm = np.zeros(T); dm[T // 2:] = 1.0
    net = ScaledSNN(784, 10, capacity=n_neurons, seed=seed, lr=5e-3, w_in_gain=5.0)
    net.grow(n_neurons)
    for ep in range(epochs):
        o = np.random.default_rng(ep).permutation(len(Xtr))
        for i in range(0, len(o), 100):
            b = o[i:i + 100]
            sp = latency_encode(Xtr[b], T)
            net.run(sp, onehot(ytr[b], 10), dm, learn=True, loss="ce")
    # test doğruluğu (bağlam için)
    hits = 0
    for i in range(0, len(Xte), 500):
        sp = latency_encode(Xte[i:i + 500], T)
        a, _ = net.run(sp, onehot(yte[i:i + 500], 10), dm, learn=False)
        hits += a * len(Xte[i:i + 500])
    return net, Xte, yte, dm, hits / len(Xte)


def prune_lowest(net, X, dm, frac, bs=500):
    """B2 apoptoz: en düşük-aktiviteli frac nöronu sustur (head + rec-çıkış 0).
    Susturulan nöron spike üretmez → SynOps'a katkısı sıfır (etkin_n = n−budanan)."""
    n, nin = net.n, net.n_in
    a, thr = net.alpha, net.thr
    Wact = net.W[:n, :nin + n]
    act = np.zeros(n)
    T = len(dm)
    for i in range(0, len(X), bs):
        sp = latency_encode(X[i:i + bs], T)
        v = np.zeros((len(sp), n), F); z = np.zeros((len(sp), n), F)
        for t in range(T):
            v = a * v + np.concatenate([sp[:, t, :], z], 1) @ Wact.T - z * thr
            z = (v > thr).astype(F)
            if dm[t]:
                act += z.sum(0)
    k = int(n * frac)
    kill = np.argsort(act)[:k]              # en düşük aktivite
    net.W[kill, :] = 0.0                    # gelen bağlantı yok
    net.W[:, nin + kill] = 0.0              # giden recurrent yok
    for h in net.heads:
        h[:, kill] = 0.0
    return n - k                            # etkin nöron


def train_mlp(h, n_train, epochs=8, seed=0, lr=3e-3):
    """784-h-10 yoğun MLP (saf NumPy, Adam + softmax-CE). ISO-ACCURACY için:
    SNN %92.8 yapıyorsa onu ~%98'lik büyük bir MLP'ye karşı ölçmek adil değildir;
    bir Pareto eğrisi gerekir. Bu fonksiyon farklı h'lerde MLP eğitip
    (ACC, MAC) noktalarını üretir → aynı doğruluk seviyesinde enerji kıyası."""
    Xtr, ytr, Xte, yte = load_mnist()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Xtr), n_train, replace=False)
    Xtr, ytr = Xtr[idx].astype(np.float64), ytr[idx]
    W1 = rng.normal(0, np.sqrt(2.0 / 784), (784, h)); b1 = np.zeros(h)
    W2 = rng.normal(0, np.sqrt(2.0 / h), (h, 10)); b2 = np.zeros(10)
    ms = [np.zeros_like(p) for p in (W1, b1, W2, b2)]
    vs = [np.zeros_like(p) for p in (W1, b1, W2, b2)]
    step = 0
    Y = np.zeros((len(ytr), 10)); Y[np.arange(len(ytr)), ytr] = 1.0
    for ep in range(epochs):
        o = np.random.default_rng(ep).permutation(len(Xtr))
        for i in range(0, len(o), 128):
            b = o[i:i + 128]
            x, t = Xtr[b], Y[b]
            z1 = x @ W1 + b1; a1 = np.maximum(z1, 0.0)
            z2 = a1 @ W2 + b2
            z2 -= z2.max(1, keepdims=True)
            p = np.exp(z2); p /= p.sum(1, keepdims=True)
            d2 = (p - t) / len(b)
            g = [x.T @ (d2 @ W2.T * (z1 > 0)), ((d2 @ W2.T) * (z1 > 0)).sum(0),
                 a1.T @ d2, d2.sum(0)]
            step += 1
            for k, (par, gr) in enumerate(zip((W1, b1, W2, b2), g)):
                ms[k] = 0.9 * ms[k] + 0.1 * gr
                vs[k] = 0.999 * vs[k] + 0.001 * gr * gr
                par -= lr * (ms[k] / (1 - 0.9 ** step)) / (
                    np.sqrt(vs[k] / (1 - 0.999 ** step)) + 1e-8)
    a1 = np.maximum(Xte.astype(np.float64) @ W1 + b1, 0.0)
    acc = float((np.argmax(a1 @ W2 + b2, 1) == yte).mean())
    return acc, macs_ann_mlp(784, h, 10)


def fmt(pj):
    """pJ → okunur birim."""
    if pj >= 1e6:
        return f"{pj/1e6:.2f} µJ"
    if pj >= 1e3:
        return f"{pj/1e3:.2f} nJ"
    return f"{pj:.1f} pJ"


def main():
    fast = len(sys.argv) > 1 and sys.argv[1] == "fast"
    n_train = 4000 if fast else 8000
    epochs = 2 if fast else 3
    t0 = time.time()

    print("=" * 68)
    print("NOW-A ENERJİ ÖLÇÜMÜ — SynOps × pJ (45 nm; E_AC=0.9 pJ, E_MAC=4.6 pJ)")
    print("=" * 68)

    # --- eğit + gerçek spike sayımı ---
    net, Xte, yte, dm, acc = train_snn(500, n_train, epochs)
    in_spk, rec_spk, T, n = count_spikes(net, Xte, dm)
    print(f"\nEğitilmiş SNN: {n} nöron, T={T}, test ACC={acc:.3f} "
          f"({time.time()-t0:.0f}s)")
    print(f"Ölçülen spike/örnek: giriş={in_spk:.0f}, recurrent={rec_spk:.0f} "
          f"(spike oranı ≈ {rec_spk/(T*n)*100:.1f}%/adım)")

    # --- (1) çıkarım enerjisi: SNN vs yoğun ANN ---
    so = synops_snn(in_spk, rec_spk, n, 10)
    e_snn = so * E_AC
    mac_rnn = macs_ann_rnn(784, n, 10, T)
    e_rnn = mac_rnn * E_MAC
    mac_mlp = macs_ann_mlp(784, 400, 10)
    e_mlp = mac_mlp * E_MAC
    print("\n--- (1) Çıkarım-başı enerji ---")
    print(f"{'model':<26}{'işlem/örnek':>16}{'enerji/örnek':>16}")
    print(f"{'NOW-A-SNN (olay-tetikli)':<26}{so:>13.0f} AC{fmt(e_snn):>16}")
    print(f"{'yoğun RNN (aynı boyut)':<26}{mac_rnn:>12.0f} MAC{fmt(e_rnn):>16}")
    print(f"{'yoğun MLP 784-400-10':<26}{mac_mlp:>12.0f} MAC{fmt(e_mlp):>16}")
    print(f"→ SNN, eşdeğer yoğun RNN'e karşı {e_rnn/e_snn:.1f}× daha az enerji; "
          f"statik MLP'ye karşı {e_mlp/e_snn:.1f}×.  [FP32 vs FP32]")

    # --- (1b) KESİNLİK MATRİSİ — "14×" hangi varsayımdan geliyor? ------------
    # Bu blok, eski tek-sayılı iddiayı bağlamına oturtur. Sahadaki gerçek rakip
    # int8 ANN'dir; ayrıca ANN'i kuantize ediyorsak SNN'i de kuantize etmeliyiz.
    print("\n--- (1b) Kesinlik matrisi: '14×' hangi varsayımla geliyor? ---")
    print("  SNN maliyeti = SynOps × E_AC(kesinlik) | MLP = MAC × E_MAC(kesinlik)")
    print(f"  {'SNN kesinliği':<16}{'MLP kesinliği':<16}{'SNN enerji':>13}"
          f"{'MLP enerji':>13}{'oran':>10}")
    combos = [("FP32", E_AC, "FP32", E_MAC), ("FP32", E_AC, "int8", E_MAC_INT8),
              ("int8", E_AC_INT8, "FP32", E_MAC), ("int8", E_AC_INT8, "int8", E_MAC_INT8)]
    for sp, sc, mp, mc in combos:
        es, em = so * sc, mac_mlp * mc
        flag = ""
        if (sp, mp) == ("FP32", "FP32"):
            flag = "  ← eski manşet (literatür geleneği)"
        if (sp, mp) == ("FP32", "int8"):
            flag = "  ← SAHADAKİ gerçek rakip (kuantize ANN)"
        if (sp, mp) == ("int8", "int8"):
            flag = "  ← tutarlı/adil (ikisi de kuantize)"
        print(f"  {sp:<16}{mp:<16}{fmt(es):>13}{fmt(em):>13}"
              f"{em/es:>9.1f}×{flag}")
    print("  DÜRÜST OKUMA: FP32-vs-FP32 oranı SNN literatürünün geleneğidir ama")
    print("  konuşlanmış bir int8 ANN'e karşı avantaj ÇOK daha küçüktür; SNN de")
    print("  kuantize edilirse oran geri gelir. Tek bir '14×' rakamı yerine bu")
    print("  matrisi raporlayın — hangi varsayımı seçtiğinizi açıkça söyleyin.")

    # --- (1c) BELLEK TRAFİĞİ — literatürün kör noktası -----------------------
    print("\n--- (1c) Aritmetik + bellek (ağırlık okuma) ---")
    print("  Her SynOp/MAC en az bir ağırlık okuması ister. Yoğun ANN ağırlığı")
    print("  tile/batch içinde ÇOK kez yeniden kullanır; olay-tetikli SNN seyrek ve")
    print("  düzensiz eriştiği için daha az. Yeniden-kullanım (R) mimariye bağlıdır:")
    print(f"  {'R_snn':>7}{'R_ann':>7}{'SNN toplam':>14}{'MLP toplam':>14}{'oran':>9}")
    for r_snn, r_ann in [(1, 1), (1, 16), (1, 64), (4, 64)]:
        e_s = so * E_AC_INT8 + so / r_snn * E_SRAM_RD8
        e_m = mac_mlp * E_MAC_INT8 + mac_mlp / r_ann * E_SRAM_RD8
        print(f"  {r_snn:>7}{r_ann:>7}{fmt(e_s):>14}{fmt(e_m):>14}{e_m/e_s:>8.2f}×")
    print("  → Bellek dahil edilince avantaj yeniden-kullanım oranına ÇOK duyarlı.")
    print("  Bu bir tahmindir (silikon ölçümü değil); amaç 'aritmetik-only' sayının")
    print("  üst-sınır olduğunu ve tek başına raporlanmaması gerektiğini göstermek.")

    # --- (1d) ISO-ACCURACY — aynı doğrulukta enerji ---------------------------
    # Eski iddia %92.8'lik SNN'i ~%98'lik MLP'ye karşı ölçüyordu; bu bir Pareto
    # noktası karşılaştırması değil. Burada MLP küçültülüp SNN'in doğruluğuna
    # indirilir ve enerji ORADA karşılaştırılır.
    print("\n--- (1d) ISO-ACCURACY: MLP'yi SNN'in doğruluğuna indir ---")
    print(f"  Referans: NOW-A-SNN ACC={acc:.3f}, {fmt(e_snn)} (FP32) / "
          f"{fmt(so*E_AC_INT8)} (int8)")
    print(f"  {'MLP h':>7}{'ACC':>8}{'MAC':>10}{'FP32':>12}{'int8':>12}")
    iso = None
    for h in (8, 16, 32, 64, 128, 400):
        m_acc, m_mac = train_mlp(h, n_train, epochs=6)
        star = ""
        if iso is None and m_acc >= acc:
            iso = (h, m_acc, m_mac); star = "  ← SNN doğruluğunu ilk geçen h"
        print(f"  {h:>7}{m_acc:>8.3f}{m_mac:>10.0f}{fmt(m_mac*E_MAC):>12}"
              f"{fmt(m_mac*E_MAC_INT8):>12}{star}")
    if iso:
        h, m_acc, m_mac = iso
        print(f"  → ISO-ACCURACY karşılaştırma (h={h}, ACC={m_acc:.3f} ≥ SNN {acc:.3f}):")
        print(f"     FP32-vs-FP32: {m_mac*E_MAC/e_snn:.2f}×   "
              f"int8-MLP vs FP32-SNN: {m_mac*E_MAC_INT8/e_snn:.2f}×   "
              f"int8-vs-int8: {m_mac*E_MAC_INT8/(so*E_AC_INT8):.2f}×")
        print("     Bu, '14×'ten çok farklı ve DÜRÜST olan sayıdır: statik MNIST'te")
        print("     aynı doğruluğu veren küçük MLP zaten çok ucuzdur. SNN'in enerji")
        print("     argümanı statik-görüntüde DEĞİL, olay-tetikli/seyrek zamansal")
        print("     girdide durur — orada MAC sayısı T ile çarpılırken SynOps seyrek kalır.")
    else:
        print(f"  → Test edilen hiçbir h, SNN doğruluğuna ({acc:.3f}) ulaşamadı.")

    # --- (2) apoptoz enerji kancası (B2: 500 → 250 etkin nöron) ---
    # AYNI eğitilmiş ağı farklı seviyelerde budayıp ölçeriz (yeniden eğitim yok) —
    # temiz karşılaştırma: enerji farkı yalnız budamadan gelir.
    import copy
    print("\n--- (2) Apoptoz enerji tasarrufu (B2: etkin nöron ↓) ---")
    print(f"{'etkin nöron':<14}{'SynOps/örnek':>16}{'enerji/örnek':>16}{'tasarruf':>12}")
    base_e = None
    for frac, label in [(0.0, "500 (budama yok)"), (0.3, "350 (p=0.3)"),
                        (0.5, "250 (p=0.5, B2)")]:
        net_p = copy.deepcopy(net)
        if frac > 0:
            eff = prune_lowest(net_p, Xte, dm, frac)
        else:
            eff = net_p.n
        ii, rr, TT, nn = count_spikes(net_p, Xte, dm)
        # budanan nöronların gelen/giden ağırlıkları sıfır → gerçek fan-out = etkin
        # nöron sayısı (eff). Girdi ve recurrent SynOps bu yüzden eff ile ölçeklenir.
        so_p = synops_snn(ii, rr, eff, 10)
        e_p = so_p * E_AC
        if base_e is None:
            base_e = e_p
        sav = f"{(1-e_p/base_e)*100:.0f}%" if base_e else "—"
        print(f"{eff:<14}{so_p:>16.0f}{fmt(e_p):>16}{sav:>12}")
    print("→ Apoptoz, doğruluğu düşürmeden (B2: 0.773→0.789) SynOps'u kısar; "
          "SAFA-SNN'in %20'siyle aynı eksende, ölçülmüş.")

    # --- (3) kodlama enerjisi: TTFS vs Poisson ---
    print("\n--- (3) Kodlama enerjisi: TTFS/latency vs Poisson ---")
    n2, nin2 = net.n, net.n_in
    a, thr = net.alpha, net.thr
    Wact = net.W[:n2, :nin2 + n2]
    for name, enc in [("TTFS/latency", latency_encode),
                      ("Poisson (rate=0.5)", poisson_encode)]:
        tin = trec = 0.0
        Nsub = min(2000, len(Xte))
        for i in range(0, Nsub, 500):
            xb = Xte[i:i + 500]
            sp = enc(xb, T) if name.startswith("TTFS") else enc(xb, T, 0.5)
            v = np.zeros((len(xb), n2), F); z = np.zeros((len(xb), n2), F)
            tin += float(sp.sum())
            for t in range(T):
                v = a * v + np.concatenate([sp[:, t, :], z], 1) @ Wact.T - z * thr
                z = (v > thr).astype(F)
                trec += float(z.sum())
        tin /= Nsub; trec /= Nsub
        so_c = synops_snn(tin, trec, n2, 10)
        print(f"{name:<20} giriş-spike/örnek={tin:>7.0f}  SynOps={so_c:>10.0f}  "
              f"enerji={fmt(so_c*E_AC)}")
    print("→ TTFS ~1 spike/aktif-kanal; Poisson T×rate kat fazla → doğrudan "
          "enerji farkı (coding_compare'in 'az spike' sonucu enerjiye bağlandı).")

    print(f"\nToplam süre: {time.time()-t0:.0f}s")
    print("Not: E_AC/E_MAC 45 nm referans; nöromorfik donanımda (Loihi/Akida) "
          "mutlak pJ farklı, ORAN (SNN/ANN) korunur.")


if __name__ == "__main__":
    main()
