r"""
run_novelty_on_trained_frontend.py — FAZ 1 (açık-küme kampanyası RİSK-AZALTMA karar kapısı).

SORU: Açık-küme novelty sinyali İYİ (backprop-eğitilmiş) bir temsil üstünde HİÇ hareket
ediyor mu, yoksa darboğaz D1 (SSM durum-invaryansı / mekanizma) mı? pc + seçici-Δ HAM tensör
üstünde düştü (commit 587aab4, DÜRÜST-NEGATİF); burada AYNI router'ları G1'in eğitilmiş-
DONDURULMUŞ front-end'i üstünde koşarız — temsil değişkenini izole eder.

PROTOKOL:
  (1) front-end (DVS: HierPoolEmbed [G1'in pozitifi] / SHD: LinearEmbed [1B analog]) + SSM
      sınıflandırıcı TÜM sınıflarda backprop'la GLOBAL eğitilir, sonra DONDURULUR.
  (2) tüm veri bir kez front-end'den geçirilir → Z (B,T,n_out). Front-end ARTIK sabit.
  (3) mevcut açık-küme protokolü (run_region_open/run_shd_e2 rotasyonlu holdout) Z üstünde
      koşulur: input_ncm/hybrid/bneck_in/bneck_h/pc/pc_state; yerellik sertifikası kontrol.
  (4) karşılaştırma tabanı: RAW (front-end'siz) AYNI protokol → temsilin novelty'ye Δ etkisi.

DÜRÜST ÇEKİNCE (yorum kılavuzu — sonucu okurken UYGULA):
  Front-end GLOBAL (unknown sınıflar DAHİL) eğitildi → temsil için EN LEHTE senaryo (leaky-
  favorable; standart pretrained-backbone OOD kurulumu). Bu yüzden:
    • Novelty AUC hâlâ ~şans (< 0.55, RAW'ı geçmiyor) → D1 sonucu GÜÇLENİR: en lehte temsil
      BİLE novelty'yi açmıyor → darboğaz mekanizma (D1), temsil DEĞİL → FAZ 2'yi ATLA.
    • Novelty belirgin hareket (≥ 0.55 ve RAW'ı net geçiyor) → temsil kaldıraç OLABİLİR, ama
      global-eğitim leakage şüphesi → FAZ 2 (bölge-İZOLE front-end, known-only) doğrulaması ŞART.
  Yerellik sertifikası: front-end global bir modül; bölge-SSM ağırlıkları hâlâ bit-izole →
  sertifika region-SSM üstünde ölçülür (front-end onu etkilemez).

Çalıştır (GPU önerilir):
  DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_novelty_on_trained_frontend.py dvs
  NOWA_GPU=1 python run_novelty_on_trained_frontend.py shd
  NOWA_GPU=1 python run_novelty_on_trained_frontend.py both
Ortam: FE_EP (front-end global epoch, vars. 30), FAZ1_SEED (vars. 0).
"""
import os
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

# Windows konsolu (cp1254) ✓/✗/→ gibi karakterleri kodlayamıyor → UTF-8'e zorla.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

from snn_gpu import xp, F, to_np, backend_name
from spiking_ssm2 import SpikingSSM2
from dvs_encode import HierPoolEmbed, onehot
from region_ssm import RegionSSM

# Faz 1 süpürgesi: girdi-uzayı zayıf-yoğunluk (input_ncm), düşük-rank PCA-artığı (bneck_in),
# hibrit, durum-okuyan (bneck_h), predictive-coding (pc/pc_state) + DÜRÜST-ARTIK KAPATMA:
# gauss_in (per-bölge TAM-kovaryans Gaussian yoğunluk = Lee 2018 Mahalanobis OOD, dondurulmuş
# öznitelik üstünde) ve mahal (SSM-öznitelik uzayı Mahalanobis). "Düzgün yoğunluk modeli de
# çöküyor mu?" sorusunu kapatır → negatifi kurşungeçirmez yapar.
ROUTERS = ["input_ncm", "bneck_in", "hybrid", "bneck_h", "pc", "pc_state", "gauss_in", "mahal"]


# ----------------------------------------------------------------- SHD front-end
class LinearEmbed:
    """SHD (1B, uzamsal-yapısız) için öğrenilebilir front-end analogu: her zaman-adımına
    PAYLAŞIMLI lineer izdüşüm (nin→d) + ReLU + afin'siz LayerNorm. DVS'in HierPoolEmbed'i
    uzamsal-yerel; SHD'de uzamsal ızgara yok → en yalın "öğrenilmiş temsil" = paylaşımlı
    kanal-izdüşümü (öğrenilmiş darboğaz). forward/backward PatchEmbed API'siyle uyumlu
    (dvs_encode._train_one / train_frontend aynı biçimde eğitir)."""

    def __init__(self, nin, d_embed=64, lr=1e-3, seed=0, relu=True, norm=True):
        self.nin, self.d, self.relu, self.norm = nin, d_embed, relu, norm
        self.n_out = d_embed
        self.lr = lr
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(nin)
        self.E = xp.asarray(rng.normal(0, s, (nin, d_embed)).astype(np.float32))
        self.b = xp.zeros((d_embed,), dtype=F)
        self.mE = xp.zeros_like(self.E); self.vE = xp.zeros_like(self.E)
        self.mb = xp.zeros_like(self.b); self.vb = xp.zeros_like(self.b)
        self._t = 0
        self._cache = None

    def forward(self, X, cache=True):
        X = xp.asarray(X, dtype=F)
        pre = xp.einsum("btm,md->btd", X, self.E) + self.b       # (B,T,d)
        feat = xp.maximum(pre, F(0.0)) if self.relu else pre
        out = feat; yhat = inv = None
        if self.norm:
            mu = out.mean(-1, keepdims=True)
            xc = out - mu
            var = (xc * xc).mean(-1, keepdims=True)
            inv = F(1.0) / xp.sqrt(var + F(1e-5))
            yhat = xc * inv
            out = yhat
        if cache:
            self._cache = (X, pre, yhat, inv)
        return out

    def backward(self, dfeat):
        X, pre, yhat, inv = self._cache
        if self.norm:
            mean_d = dfeat.mean(-1, keepdims=True)
            mean_dy = (dfeat * yhat).mean(-1, keepdims=True)
            dfeat = inv * (dfeat - mean_d - yhat * mean_dy)
        if self.relu:
            dfeat = dfeat * (pre > 0).astype(F)
        dE = xp.einsum("btm,btd->md", X, dfeat)
        db = dfeat.sum((0, 1))
        self._adam(self.E, dE, self.mE, self.vE)
        self._adam(self.b, db, self.mb, self.vb)

    def _adam(self, w, g, m, v):
        self._t += 1
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        m[:] = b1 * m + (1 - b1) * g
        v[:] = b2 * v + (1 - b2) * (g * g)
        w -= F(self.lr) * (m / (1 - b1 ** self._t)) / (xp.sqrt(v / (1 - b2 ** self._t)) + e)

    def n_params(self):
        return int(self.E.size + self.b.size)


# --------------------------------------------------------- veri (scratchpad cache)
def _cache_path(tag):
    d = os.environ.get("TMP", ".")
    return os.path.join(d, f"_faz1_{tag}.npz")


def load_arena(arena, T, ds=4):
    """DVS/SHD'yi run_region_open/run_shd_e2 ile AYNI biçimde yükle; scratchpad'e cache'le
    (raw + feature koşuları aynı veriyi paylaşsın, tar/h5 iki kez parse edilmesin)."""
    cp = _cache_path(f"{arena}_T{T}_ds{ds}")
    if os.path.exists(cp):
        z = np.load(cp); print(f"[cache] {cp}", flush=True)
        return z["X"], z["y"]
    if arena == "dvs":
        from dvs_data import load_dvs
        Xtr, ytr, Xte, yte = load_dvs(nb_steps=T, ds=ds, limit=None)
    else:
        from shd_data import load_shd
        Xtr, ytr, Xte, yte = load_shd(nb_steps=T)
    X = np.concatenate([Xtr, Xte]).astype(np.float32)
    y = np.concatenate([ytr, yte]).astype(np.int64)
    np.savez(cp, X=X, y=y); print(f"[cache-yaz] {cp}", flush=True)
    return X, y


# ------------------------------------------------------- front-end global eğitimi
def _dm(T):
    dm = np.zeros(T, dtype=np.float64); dm[T // 2:] = 1.0
    return dm


def train_frontend(X, y, n_classes, frontend, ep, cap=512, lr=1e-3, seed=0, bs=128):
    """Front-end + SSM sınıflandırıcıyı TÜM sınıflarda backprop'la eğit (G1 protokolü);
    yalnız DONDURULMUŞ front-end'i döndür (SSM açık-küme protokolünde bölge-başı yeniden
    kurulur, atılır). return_dX ile dL/dX front-end.backward'a beslenir."""
    T = X.shape[1]
    net = SpikingSSM2(frontend.n_out, n_classes, capacity=cap, seed=seed, lr=lr,
                      w_in_gain=1.0, thr=1.0, scan="parallel"); net.grow(cap)
    dm = _dm(T)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for e in range(ep):
        o = rng.permutation(len(X))
        acc_sum = 0.0
        for i in range(0, len(o), bs):
            b = o[i:i + bs]
            feat = frontend.forward(X[b])
            a, _, dX = net.run(feat, onehot(y[b], n_classes), dm, learn=True, return_dX=True)
            frontend.backward(dX)
            acc_sum += a * len(b)
        if e % 5 == 4 or e == ep - 1:
            print(f"    [FE] ep{e+1:2d} train-acc~{acc_sum/len(o):.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return frontend


def transform_all(frontend, X, bs=256):
    """Dondurulmuş front-end ile tüm veriyi bir kez Z'ye çevir (cache kapalı → sızıntı yok)."""
    outs = []
    for i in range(0, len(X), bs):
        outs.append(to_np(frontend.forward(X[i:i + bs], cache=False)))
    return np.concatenate(outs).astype(np.float32)


# ------------------------------------------------------------- açık-küme protokol
def _auc(pos, neg):
    pos = np.asarray(pos, np.float64); neg = np.asarray(neg, np.float64)
    allv = np.concatenate([pos, neg]); order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts); avg = (csum - counts + csum + 1) / 2.0; ranks = avg[inv]
    n = len(pos)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(neg)))


def _fpr95(pos, neg, tpr=0.95):
    pos = np.asarray(pos, np.float64); neg = np.asarray(neg, np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    tau = np.quantile(pos, 1 - tpr)
    return float(np.mean(neg >= tau))


def open_set(X, y, cls_per_task, cap_per_task, epochs, per_class, seed, routers):
    """run_region_open.run_dvs / run_shd_e2.run_shd ile AYNI rotasyonlu-holdout açık-küme
    protokolü, ama girdi olarak keyfi X (raw VEYA dondurulmuş-FE özniteliği) alır."""
    T, nin = X.shape[1], X.shape[2]
    nc = int(y.max() + 1)
    cls_list = sorted(set(int(v) for v in y))
    all_tasks = [tuple(cls_list[i:i + cls_per_task])
                 for i in range(0, len(cls_list), cls_per_task)]
    rng = np.random.default_rng(seed)
    idx_by_c = {}
    for c in cls_list:
        ci = rng.permutation(np.where(y == c)[0])
        idx_by_c[c] = ci[:per_class + 60] if per_class else ci

    def split(cls, frac=0.7):
        tr, te = [], []
        for c in cls:
            ci = idx_by_c[c]; k = int(len(ci) * frac)
            tr += list(ci[:k]); te += list(ci[k:])
        return np.array(tr), np.array(te)

    acc = {rt: [] for rt in routers}; auc = {rt: [] for rt in routers}
    fpr = {rt: [] for rt in routers}
    cert = True
    for ho in range(len(all_tasks)):
        UNKNOWN = all_tasks[ho]; KNOWN = [t for i, t in enumerate(all_tasks) if i != ho]
        net = RegionSSM(nin, nc, capacity=cap_per_task * len(KNOWN) + 16, seed=seed,
                        n_blocks=2, t_steps=T)
        te_all = []
        for cls in KNOWN:
            tri, tei = split(list(cls)); te_all += list(tei)
            r = net.grow_region(list(cls), k=cap_per_task)
            snap = net.snapshot_regions_upto(r)
            net.train_region(r, X[tri], y[tri], epochs=epochs, batch=100, read_epochs=6)
            post = net.snapshot_regions_upto(r)
            frozen_ln = net.regions[r]["start"] > 0
            bok = all(np.array_equal(a["W_in"], b["W_in"]) and np.array_equal(a["rho"], b["rho"])
                      and (not frozen_ln or (np.array_equal(a["ln_g"], b["ln_g"])
                                             and np.array_equal(a["ln_b"], b["ln_b"])))
                      for a, b in zip(snap["blocks"], post["blocks"]))
            cert = cert and bok
        _, un_te = split(list(UNKNOWN)); te_all = np.array(te_all)
        Xev = np.concatenate([X[te_all], X[un_te]]); yev = np.concatenate([y[te_all], y[un_te]])
        known_cls = [c for t in KNOWN for c in t]
        kn = np.isin(yev, known_cls); un = np.isin(yev, list(UNKNOWN))
        for rt in routers:
            a = net.accuracy(Xev[kn], yev[kn], router=rt)
            fk = net.familiarity(Xev[kn], router=rt); fu = net.familiarity(Xev[un], router=rt)
            acc[rt].append(a); auc[rt].append(_auc(fk, fu)); fpr[rt].append(_fpr95(fk, fu))
        print(f"  holdout {UNKNOWN}: " + " | ".join(
            f"{rt} auc={auc[rt][-1]:.3f}" for rt in routers), flush=True)
    res = {rt: (float(np.mean(acc[rt])), float(np.mean(auc[rt])), float(np.mean(fpr[rt])))
           for rt in routers}
    return res, cert


# ------------------------------------------------------------------- arena sürücü
ARENA_CFG = {
    # (T, cls_per_task, cap_per_task, epochs, per_class, front-end fabrikası)
    "dvs": dict(T=60, cls_per_task=2, cap_per_task=48, epochs=3, per_class=None,
                make_fe=lambda nin, T: HierPoolEmbed(int(round((nin // 2) ** 0.5)),
                                                     k=4, stride=2, d_embed=16, lr=1e-3, seed=0)),
    "shd": dict(T=100, cls_per_task=4, cap_per_task=48, epochs=3, per_class=150,
                make_fe=lambda nin, T: LinearEmbed(nin, d_embed=64, lr=1e-3, seed=0)),
}


def run_arena(arena, fe_ep, seed):
    cfg = ARENA_CFG[arena]
    T = cfg["T"]
    print("=" * 78)
    print(f"FAZ 1 · {arena.upper()} · eğitilmiş-dondurulmuş front-end üstünde novelty "
          f"| backend={backend_name()} seed={seed} FE_EP={fe_ep}")
    print("=" * 78)
    X, y = load_arena(arena, T)
    nin = X.shape[2]; nc = int(y.max() + 1)
    print(f"  veri: {len(X)} örnek, {nc} sınıf, T={T}, kanal={nin}", flush=True)

    # (RAW taban) front-end'siz açık-küme — 587aab4 sayılarını yeniden üretir
    print("\n  [RAW taban] front-end'siz açık-küme protokolü...", flush=True)
    t0 = time.time()
    res_raw, cert_raw = open_set(X, y, cfg["cls_per_task"], cfg["cap_per_task"],
                                 cfg["epochs"], cfg["per_class"], seed, ROUTERS)
    print(f"  [RAW] süre {time.time()-t0:.0f}s cert={'✓' if cert_raw else '✗'}", flush=True)

    # (FEAT) front-end GLOBAL eğit → dondur → dönüştür → aynı protokol
    print(f"\n  [FEAT] front-end GLOBAL eğitiliyor (tüm {nc} sınıf, ep={fe_ep})...", flush=True)
    fe = cfg["make_fe"](nin, T)
    fe = train_frontend(X, y, nc, fe, ep=fe_ep, seed=seed)
    print(f"    front-end DONDURULDU (n_out={fe.n_out}, params={fe.n_params():,}); "
          f"veri dönüştürülüyor...", flush=True)
    Z = transform_all(fe, X)
    print(f"    Z={Z.shape}; açık-küme protokolü Z üstünde...", flush=True)
    t0 = time.time()
    res_feat, cert_feat = open_set(Z, y, cfg["cls_per_task"], cfg["cap_per_task"],
                                   cfg["epochs"], cfg["per_class"], seed, ROUTERS)
    print(f"  [FEAT] süre {time.time()-t0:.0f}s cert={'✓' if cert_feat else '✗'}", flush=True)

    # ---- rapor
    print(f"\n=== FAZ 1 SONUÇ · {arena.upper()} (KAPALI-acc / AÇIK-AUC) ===")
    print(f"  {'router':12s}{'RAW acc':>10s}{'RAW auc':>9s}{'FEAT acc':>10s}"
          f"{'FEAT auc':>10s}{'Δauc':>8s}")
    best = {"raw": (None, -1), "feat": (None, -1)}
    for rt in ROUTERS:
        ra, rau, _ = res_raw[rt]; fa, fau, _ = res_feat[rt]
        if rau > best["raw"][1]:
            best["raw"] = (rt, rau)
        if fau > best["feat"][1]:
            best["feat"] = (rt, fau)
        print(f"  {rt:12s}{ra:>10.3f}{rau:>9.3f}{fa:>10.3f}{fau:>10.3f}{fau-rau:>+8.3f}")
    print(f"  YERELLİK SERTİFİKASI: raw={'✓' if cert_raw else '✗'} "
          f"feat={'✓' if cert_feat else '✗'}")

    b_rt, b_auc = best["feat"]; r_rt, r_auc = best["raw"]
    # İKİ AYRI SORU (v2 dürüstlük düzeltmesi):
    #  (1) Novelty sinyali bu arenada HİÇ eşiği açıyor mu? = max(RAW, FEAT) en iyisi ≥0.55.
    #      Bu, RAW router (ör. gauss_in) tek başına açsa bile yakalanır — eski sürüm bunu
    #      kaçırıyordu (sadece FEAT>RAW soruyordu → gauss_in RAW=0.625'i "D1 doğrulandı"
    #      diye yanlış raporluyordu). TEK-SEED; sistematiklik confirm_gauss_in.py ile.
    #  (2) TEMSİL kaldıraç mı? = FEAT, RAW'ı anlamlı geçiyor mu (Faz 2 kapısı).
    signal_rt, signal_auc = (r_rt, r_auc) if r_auc >= b_auc else (b_rt, b_auc)
    novelty_signal = signal_auc >= 0.55
    repr_lever = b_auc >= 0.55 and b_auc > r_auc + 0.02
    faz2 = "GEREKLİ (temsil RAW'ı geçti)" if repr_lever else "ATLA (temsil kaldıraç değil)"
    karar = (f"NOVELTY SİNYALİ {'VAR' if novelty_signal else 'YOK'} — en iyi router "
             f"{signal_rt}={signal_auc:.3f} ({'RAW' if r_auc>=b_auc else 'FEAT'}); "
             f"eşik(0.55) {'AÇILDI' if novelty_signal else 'açılmadı'}. "
             f"TEMSİL kaldıraç: {'EVET' if repr_lever else 'HAYIR'} "
             f"(FEAT en iyi {b_rt}={b_auc:.3f} vs RAW en iyi {r_rt}={r_auc:.3f}). FAZ 2: {faz2}."
             + (f" NOT: sinyal RAW girdi-uzayı yoğunluğundan ({signal_rt}); durum-okuma DEĞİL → "
                f"D1 durum-uzayında geçerli ama girdi-uzayı yoğunluğu D1'i bypass ediyor."
                if novelty_signal and r_auc >= b_auc else ""))
    print(f"\n  [KARAR · {arena.upper()}] {karar}")
    return dict(arena=arena, res_raw=res_raw, res_feat=res_feat, cert_raw=cert_raw,
                cert_feat=cert_feat, best_raw=best["raw"], best_feat=best["feat"],
                novelty_signal=novelty_signal, repr_lever=repr_lever,
                signal=(signal_rt, signal_auc), karar=karar)


def main():
    arenas = [a for a in ("dvs", "shd") if a in sys.argv]
    if "both" in sys.argv or not arenas:
        arenas = ["dvs", "shd"]
    fe_ep = int(os.environ.get("FE_EP", "30"))
    seed = int(os.environ.get("FAZ1_SEED", "0"))
    T0 = time.time()
    outs = [run_arena(a, fe_ep, seed) for a in arenas]
    print("\n" + "=" * 78)
    print("FAZ 1 KARAR KAPISI — ÖZET")
    print("=" * 78)
    any_moved = False
    for o in outs:
        any_moved = any_moved or o["moved"]
        print(f"  {o['arena'].upper():5s}: {o['karar']}")
    print(f"\n  KAMPANYA KAPISI: " + (
        "en az bir arenada temsil hareket etti → FAZ 2 yap (izole front-end doğrulaması)."
        if any_moved else
        "hiçbir arenada temsil eşiği açmadı → FAZ 2'yi ATLA; D1/mekanizma darboğazı doğrulandı."))
    print(f"  toplam süre: {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
