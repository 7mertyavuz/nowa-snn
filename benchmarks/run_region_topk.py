r"""
run_region_topk.py — G2 eğitim-uyumlu top-k gate'in RegionSSM (E2 yapısal-izolasyon) altında
ilk entegrasyon testi.

dvs_sparse_topk_train.py'nin bulgusu (tek-görev DVS128 sınıflandırma): eğitim-uyumlu top-k
dense'i HER seed'de geçiyor (düzenlileştirici etki). Bu script aynı gate'i RegionSSM'e (E2
replay'siz yapısal izolasyon) taşır ve İKİ soruyu ölçer:
  (1) Kapalı-küme routing doğruluğu topk açıkken dense'e göre nasıl değişir?
  (2) KRİTİK — YERELLİK: top-k'nın kendi ağırlığı yok (dinamik eşik, her forward'da mevcut
      aktivasyonlardan hesaplanır) → ağırlık-donma sertifikası (test_locality_certificate)
      hâlâ geçer (bu script DOKUNMADI). AMA top-k PAYLAŞIMLI kanal-ekseninde (tüm bölgeler
      aynı havuzdan top-k seçer) → yeni bölge büyüdükçe ESKİ bölgenin ÇIKTI DEĞERLERİ
      (ağırlık değil, top-k maskesinin seçtiği kanallar) kayabilir mi? Bu, ağırlık-donma
      sertifikasının KAPSAMADIĞI ayrı bir işlevsel-istikrar sorusu — burada ölçülür.

Çalıştır (GPU + DVS_DIR):
    DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_region_topk.py
"""
import time

import numpy as np

from region_ssm import RegionSSM
from dvs_sparse_topk_train import SpikingSSM2TopKTrain
from snn_gpu import _GPU, to_np

F = np.float32


def _load_dvs_cached(ds=4, nb_steps=60):
    import os
    cache = os.path.join(os.environ.get("TMP", "."), f"_dvscache_regtopk_ds{ds}_t{nb_steps}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    from dvs_data import load_dvs
    Xtr, ytr, Xte, yte = load_dvs(nb_steps=nb_steps, ds=ds)
    np.savez(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


def _oracle_acc(net, reg, X, y_local):
    """Bölgenin YEREL sınıflandırıcısı (Wo, net.features() → self.net._forward üzerinden
    geçer → topk mask'ten ETKİLENİR), routing'siz (oracle: hangi bölge olduğu bilinir).
    input_ncm router'ın AKSİNE bu, SSM dinamiğinden geçen gerçek sinyal — topk'nın
    dvs_sparse_topk_train.py'deki bulgusuyla paralel karşılaştırma noktası."""
    fb = net._region_features(reg, X)
    logits = fb @ reg["Wo"].T
    pred = to_np(logits.argmax(1))
    return float(np.mean(pred == y_local))


def _run_e2(topk, seed, X, y, T, nin, nc, cls_per_task=2, cap=48, epochs=3):
    """3 görev sıralı büyüt (input_ncm routing + öz-doğruluk istikrarı). topk=0 → dense (kapalı)."""
    cls_list = sorted(set(int(v) for v in y))
    tasks = [tuple(cls_list[i:i + cls_per_task]) for i in range(0, min(6, len(cls_list)), cls_per_task)]
    rng = np.random.default_rng(seed)
    idx_by_c = {c: rng.permutation(np.where(y == c)[0]) for c in cls_list}

    def split(cls, frac=0.7):
        tr, te = [], []
        for c in cls:
            ci = idx_by_c[c]; k = int(len(ci) * frac)
            tr += list(ci[:k]); te += list(ci[k:])
        return np.array(tr), np.array(te)

    net = RegionSSM(nin, nc, capacity=cap * len(tasks) + 16, seed=seed, n_blocks=2,
                    t_steps=T, net_cls=SpikingSSM2TopKTrain, topk=topk)
    region_of, test_of = [], []
    cert = True

    def region0_oracle():
        """Bölge-0'ın oracle-doğruluğu, ŞU ANKİ self.net.n (tüm büyümüş kanallar) ile.
        top-k eşiği m_eff=self.net.n'e göre hesaplanır → yeni bölge eklendikçe n büyür,
        aynı sabit topk değeri PAYLAŞIMLI havuzda farklı bir kesir seçer → istikrar riski."""
        reg0 = net.regions[0]
        remap = {c: i for i, c in enumerate(reg0["classes"])}
        y_local = np.array([remap[int(v)] for v in y[test_of[0]]], dtype=np.int64)
        return _oracle_acc(net, reg0, X[test_of[0]], y_local)

    r0_history = []
    for cls in tasks:
        tri, tei = split(list(cls))
        r = net.grow_region(list(cls), k=cap)
        snap = net.snapshot_regions_upto(r)
        net.train_region(r, X[tri], y[tri], epochs=epochs, batch=100, read_epochs=6)
        post = net.snapshot_regions_upto(r)
        frozen_ln = net.regions[r]["start"] > 0
        step_ok = all(np.array_equal(a["W_in"], b["W_in"]) and np.array_equal(a["rho"], b["rho"])
                     and (not frozen_ln or (np.array_equal(a["ln_g"], b["ln_g"])
                                            and np.array_equal(a["ln_b"], b["ln_b"])))
                     for a, b in zip(snap["blocks"], post["blocks"]))
        cert = cert and step_ok
        region_of.append(r); test_of.append(tei)
        r0_history.append(region0_oracle())         # her bölge eklendikten sonra bölge-0 izi
    # kapalı-küme genel ROUTING (input_ncm — SSM'den bağımsız, girdi-uzayı; topk'tan etkilenmez,
    # yalnız referans için tutulur) + ORACLE (topk'un GERÇEKTEN test edildiği yer: net.features()
    # → _forward → topk mask üstünden geçen bölge-yerel sınıflandırıcı, routing YOK)
    all_te = np.concatenate(test_of)
    overall_route = net.accuracy(X[all_te], y[all_te], router="input_ncm")
    oracle_accs = []
    for r, tei in zip(region_of, test_of):
        reg = net.regions[r]
        remap = {c: i for i, c in enumerate(reg["classes"])}
        y_local = np.array([remap[int(v)] for v in y[tei]], dtype=np.int64)
        oracle_accs.append(_oracle_acc(net, reg, X[tei], y_local))
    oracle_mean = float(np.mean(oracle_accs))
    return overall_route, oracle_mean, oracle_accs, r0_history, cert


def main():
    print(f"[RegionSSM+topk] backend={'GPU' if _GPU else 'CPU'}", flush=True)
    print("[DVS128] yükleniyor (steps=60, ds=4)...", flush=True)
    Xtr, ytr, Xte, yte = _load_dvs_cached(ds=4, nb_steps=60)
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    T, nin = X.shape[1], X.shape[2]; nc = int(y.max() + 1)
    print(f"  {len(X)} örnek, T={T}, kanal={nin}", flush=True)

    # NOT (15 Tem düzeltme): cap=48 → topk < cap seçildi (24=%50, 12=%25) ki maskeleme bölge-0'ın
    # KENDİ eğitiminden itibaren aktif olsun (önceki tur topk=64/128 >= cap=48 idi → bölge-0'ın
    # ilk eğitiminde topk hiç aktif değildi, yalnız havuz büyüyünce geç devreye giriyordu).
    for topk, tag in [(0, "dense (kapalı, topk=0)"), (24, "topk=24/48 (%50, eğitim-uyumlu)"),
                      (12, "topk=12/48 (%25, eğitim-uyumlu)")]:
        routes, oracles, gaps, certs = [], [], [], []
        t0 = time.time()
        for seed in range(3):
            overall_route, oracle_mean, oracle_accs, r0_hist, cert = _run_e2(
                topk, seed, X, y, T, nin, nc)
            routes.append(overall_route); oracles.append(oracle_mean); certs.append(cert)
            r0_first, r0_last = r0_hist[0], r0_hist[-1]
            gaps.append(r0_first - r0_last)
            print(f"  [{tag}] seed={seed} route-acc={overall_route:.3f} oracle-mean={oracle_mean:.3f} "
                  f"region0-oracle-izi={'/'.join(f'{v:.3f}' for v in r0_hist)} "
                  f"(Δilk-son{r0_first-r0_last:+.3f}) cert={'OK' if cert else 'FAIL'}", flush=True)
        r = np.array(routes); o = np.array(oracles); g = np.array(gaps)
        print(f"{tag:28s} route={r.mean():.3f}±{r.std():.3f}  oracle={o.mean():.3f}±{o.std():.3f}"
              f"  region0-drift={g.mean():+.3f}±{g.std():.3f}  cert={'HEP OK' if all(certs) else 'FAIL VAR'}"
              f"  ({time.time()-t0:.0f}s)\n", flush=True)


if __name__ == "__main__":
    main()
