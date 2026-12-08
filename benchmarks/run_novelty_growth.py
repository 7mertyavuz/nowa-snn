"""
run_novelty_growth.py — B: novelty → nörogenez otonom döngüsü.

Görev etiketi VERİLMEDEN, açık-dünya akışta bölgeler büyür. Her yeni örnek için mevcut
bölgeler üzerinde familiarity (bneck_in/hybrid) hesaplanır; düşük familiarity → novelty
buffer'ına atılır. Buffer dolduğunda içindeki örnekler KMeans ile kümelenir, her küme bir
yeni bölge (görev) olarak büyür ve kendi verisiyle eğitilir.

Kalibrasyon (dürüst): eşik, mevcut bölgelerin kendi eğitim verisi familiarity dağılımının
alt-kuyruğundan (örn. %5) alınır. Yani "bilinenlerin %5'i yanlış novelty olarak işaretlenir"
hedefiyle global eşik kurulur. Gerçek OOD örneği yoktur (açık-dünya).

Küme→sınıf eşlemesi: her kümedeki gerçek etiketlerin çoğunluğu o kümenin global sınıf
kimliği olarak kullanılır (yalnızca değerlendirme için; mekanizma karar anında etiket görmez).

Kullanım:
    python run_novelty_growth.py mnist [seed]      # RegionSNN, gerçek MNIST
    python run_novelty_growth.py temporal [seed]   # RegionSSM, sentetik-zamansal
"""
import sys
import time

import numpy as np
from sklearn.cluster import KMeans

from region_snn import RegionSNN
from region_ssm import RegionSSM

F = np.float32

# --- protokol parametreleri -------------------------------------------------
N_CLASSES = 10
CLS_PER_TASK = 2
N_TASKS = N_CLASSES // CLS_PER_TASK
N_PT = 4000          # MNIST task-başı eğitim örneği
N_PT_TEST = 2000     # MNIST task-başı test örneği (tüm test üzerinden)
N_PT_TEMP = 150      # temporal task-başı
EPOCHS = 3
READ_EPOCHS = 6
BATCH = 100
REGION_SIZE = 100    # RegionSNN (MNIST) bölge boyutu
REGION_SIZE_SSM = 32 # RegionSSM (temporal) bölge boyutu
BUF_SIZE = 300       # novelty buffer tetikleme boyutu
FA_RATE = 0.05       # bilinenler içinde %5 yanlış novelty (eşik hedefi)


def load_mnist_tasks(seed):
    from snn_scaled import load_mnist
    Xtr, ytr, Xte, yte = load_mnist()
    rng = np.random.default_rng(seed)
    tasks = [tuple(range(i * CLS_PER_TASK, (i + 1) * CLS_PER_TASK)) for i in range(N_TASKS)]
    train, test = [], []
    for cls in tasks:
        mt = np.isin(ytr, cls); Xt, yt = Xtr[mt], ytr[mt]
        idx = rng.permutation(len(Xt))[:N_PT]
        train.append((Xt[idx], yt[idx]))
        me = np.isin(yte, cls); Xe, ye = Xte[me], yte[me]
        idxe = rng.permutation(len(Xe))[:min(N_PT_TEST, len(Xe))]
        test.append((Xe[idxe], ye[idxe]))
    return train, test, tasks


def load_temporal_tasks(seed):
    from temporal_task import make_temporal
    NCH, T = 100, 50
    Xtr, ytr = make_temporal(n_classes=N_CLASSES, n_ch=NCH, T=T, per_class=N_PT_TEMP, seed=seed)
    Xte, yte = make_temporal(n_classes=N_CLASSES, n_ch=NCH, T=T, per_class=40, seed=seed + 100)
    tasks = [tuple(range(i * CLS_PER_TASK, (i + 1) * CLS_PER_TASK)) for i in range(N_TASKS)]
    train, test = [], []
    for cls in tasks:
        mt = np.isin(ytr, cls); train.append((Xtr[mt], ytr[mt]))
        me = np.isin(yte, cls); test.append((Xte[me], yte[me]))
    return train, test, tasks


def calibrate_threshold(net, router="bneck_in", fa_rate=FA_RATE):
    """Mevcut bölgelerin kendi eğitim verisi familiarity'lerinin fa_rate-kuyruğu."""
    scores = []
    for reg in net.regions:
        Xown = reg.get("_Xtr")
        if Xown is None or len(Xown) == 0:
            continue
        fam = net.familiarity(Xown, router=router, batch=200)
        scores.append(fam)
    if not scores:
        return 0.0
    alls = np.concatenate(scores)
    return float(np.quantile(alls, fa_rate))


def cluster_buffer(Xbuf, ybuf, k=CLS_PER_TASK, seed=0):
    """Buffer'ı k kümeye ayır; her kümenin çoğunluk sınıfı global sınıf kimliği olur.
    Küme boyutu çok küçükse (tek örnek) o küme atılır. Zamansal veri düzleştirilir.
    Eğitim için yalnızca çoğunluk sınıfına ait örnekler kullanılır (küme hatalarını atar)."""
    if len(Xbuf) < k:
        return []
    Xflat = Xbuf.reshape(len(Xbuf), -1)
    km = KMeans(n_clusters=k, random_state=seed, n_init="auto").fit(Xflat)
    out = []
    for c in range(k):
        m = (km.labels_ == c)
        if m.sum() < 2:
            continue
        true_cls = int(np.bincount(ybuf[m]).argmax())
        keep = m & (ybuf == true_cls)
        if keep.sum() < 2:
            continue
        out.append((true_cls, Xbuf[keep], ybuf[keep]))
    return out


def run_novelty_growth(mode, seed=0, router="bneck_in"):
    if mode == "mnist":
        train, test, tasks = load_mnist_tasks(seed)
        net = RegionSNN(n_in=784, n_out=N_CLASSES, capacity=REGION_SIZE * N_CLASSES + 16,
                        seed=seed, lr=5e-3, w_in_gain=5.0, t_steps=20)
    else:
        train, test, tasks = load_temporal_tasks(seed)
        # temporal veri (N,T,C); RegionSSM ile çalışır
        net = RegionSSM(n_in=100, n_out=N_CLASSES, capacity=REGION_SIZE_SSM * N_CLASSES + 16,
                        seed=seed, lr=3e-3, w_in_gain=2.0, n_blocks=2, t_steps=50)

    rng = np.random.default_rng(seed)
    buf_X, buf_y = [], []
    stats = dict(n_grows=0, n_false_positives=0, n_true_positives=0,
                 tasks_detected=[], buffer_evictions=0)
    all_Xte, all_yte = [np.concatenate([t[0] for t in test]), np.concatenate([t[1] for t in test])]

    for ti, (Xtask, ytask) in enumerate(train):
        print(f"\n[task {ti}] {tasks[ti]} | örnek={len(Xtask)}", flush=True)
        order = rng.permutation(len(Xtask))
        for i in order:
            x = Xtask[i:i + 1]; y = ytask[i]
            # mevcut bölgeler varsa familiarity hesapla
            if net.regions:
                tau = calibrate_threshold(net, router=router)
                fam = net.familiarity(x, router=router, batch=1)[0]
            else:
                tau = 0.0; fam = -1e9

            if fam < tau:
                # novelty
                buf_X.append(x[0]); buf_y.append(int(y))
                if int(y) in [c for t in tasks[:ti + 1] for c in t]:
                    # bu göreve aitse TP, önceki göreve aitse FP
                    if int(y) in tasks[ti]:
                        stats["n_true_positives"] += 1
                    else:
                        stats["n_false_positives"] += 1
                # buffer dolunca büyü
                if len(buf_X) >= BUF_SIZE:
                    print(f"  buffer tetiklendi ({len(buf_X)} örnek)", flush=True)
                    Xb = np.stack(buf_X); yb = np.array(buf_y)
                    clusters = cluster_buffer(Xb, yb, k=CLS_PER_TASK, seed=seed)
                    print(f"  keşfedilen kümeler: {len(clusters)}", flush=True)
                    k = REGION_SIZE if mode == "mnist" else REGION_SIZE_SSM
                    existing = set(c for reg in net.regions for c in reg["classes"])
                    grown_now = []
                    for true_cls, Xc, yc in clusters:
                        if true_cls in existing:
                            continue
                        r = net.grow_region([true_cls], k=k)
                        net.train_region(r, Xc, yc, epochs=EPOCHS, batch=min(BATCH, len(Xc)),
                                         read_epochs=READ_EPOCHS)
                        stats["n_grows"] += 1
                        existing.add(true_cls)
                        grown_now.append(true_cls)
                    stats["tasks_detected"].append((ti, grown_now))
                    buf_X, buf_y = [], []
            else:
                stats["buffer_evictions"] += 1  # counted as not novel

        # görev sonu: kalan buffer'daki örneklerle büyü (eğer varsa)
        if buf_X and mode == "temporal":
            # temporal'da her task sonu buffer boşalt (daha kararlı)
            Xb = np.stack(buf_X); yb = np.array(buf_y)
            clusters = cluster_buffer(Xb, yb, k=CLS_PER_TASK, seed=seed)
            k = REGION_SIZE if mode == "mnist" else REGION_SIZE_SSM
            existing = set(c for reg in net.regions for c in reg["classes"])
            for true_cls, Xc, yc in clusters:
                if true_cls in existing:
                    continue
                r = net.grow_region([true_cls], k=k)
                # yerel etiket zaten tek sınıf
                net.train_region(r, Xc, yc, epochs=EPOCHS, batch=min(BATCH, len(Xc)),
                                 read_epochs=READ_EPOCHS)
                stats["n_grows"] += 1
                existing.add(true_cls)
            buf_X, buf_y = [], []

        acc = net.accuracy(all_Xte, all_yte, router="input_ncm", batch=200)
        print(f"  task {ti} sonu acc (input_ncm) = {acc:.3f} | bölgeler={len(net.regions)}", flush=True)

    final_acc = net.accuracy(all_Xte, all_yte, router="input_ncm", batch=200)
    final_hybrid = net.accuracy(all_Xte, all_yte, router="hybrid", batch=200)
    print(f"\nFINAL: input_ncm={final_acc:.3f} hybrid={final_hybrid:.3f} "
          f"bölgeler={len(net.regions)} büyüme={stats['n_grows']}")
    print(f"stats: TP={stats['n_true_positives']} FP={stats['n_false_positives']} "
          f"tasks_detected={stats['tasks_detected']}")
    return final_acc, final_hybrid, stats


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "mnist"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 0
    router = sys.argv[3] if len(sys.argv) > 3 else "bneck_in"
    t0 = time.time()
    run_novelty_growth(mode, seed=seed, router=router)
    print(f"süre: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
