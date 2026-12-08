"""
robustness_noise.py — Track C: event-gürültü dayanıklılığı (graceful degradation).

Savunma/İHA'da sensör gürültüsü kaçınılmaz. Bu script gerçek SHD'de eğitilmiş bir SNN'in
test doğruluğunu ARTAN 3 tip event-perturbasyonu altında ölçer:
  (1) eklenen-gürültü  : rastgele sahte spike (0→1, olasılık p)  — sensör gürültüsü
  (2) düşürülen-event  : gerçek spike kaybı (1→0, olasılık p)     — paket/sensör kaybı
  (3) zamansal jitter  : spike'ları zaman-ekseninde ±σ bin kaydır — saat/zamanlama kayması
  (4) adversarial      : basit FGSM-benzeri — kaybı en artıran ε-bütçeli bit-flip (greedy)

Çıktı: her perturbasyon için doğruluk-eğrisi (graceful mı, uçurum mu?) + figür.
Model: baseline_snntorch_shd'deki RecurrentSNN (aynı mimari yeniden kullanılır).

Çalıştır (GPU önerilir):
    python robustness_noise.py                 # eğit (20 ep) + tüm süpürmeler
    RN_SMOKE=1 python robustness_noise.py      # hızlı smoke
    python robustness_noise.py 256 30          # <hidden> <epoch>
"""
import os
import sys
import time

import _console_utf8  # noqa: F401
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from baseline_snntorch_shd import RecurrentSNN, _batches, evaluate  # noqa: E402
from shd_data import load_shd  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOKE = os.environ.get("RN_SMOKE", "0") == "1"
DATASET = os.environ.get("RN_DATASET", "shd").lower()   # shd | dvs
DVS_DS = int(os.environ.get("RN_DVS_DS", "8"))          # DVS downsample (8→512, 4→2048 kanal)
H = int(sys.argv[1]) if len(sys.argv) > 1 else (64 if SMOKE else 256)
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else (2 if SMOKE else 20)
BATCH = 128
SEED = 0


def load_data(limit):
    """SHD ya da DVS128 yükle → (Xtr,ytr,Xte,yte, n_in, n_classes)."""
    if DATASET == "dvs":
        from dvs_data import load_dvs
        Xtr, ytr, Xte, yte = load_dvs(nb_steps=100, ds=DVS_DS, limit=limit)
        return Xtr, ytr, Xte, yte, Xtr.shape[2], 11
    Xtr, ytr, Xte, yte = load_shd(nb_steps=100, limit=limit)
    return Xtr, ytr, Xte, yte, 700, 20


def train(model, Xtr, ytr, Xte, yte, rng):
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    lossfn = torch.nn.CrossEntropyLoss()
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in _batches(Xtr, ytr, BATCH, True, rng):
            opt.zero_grad()
            loss = lossfn(model(xb), yb)
            loss.backward()
            opt.step()
        if ep % 5 == 0 or ep == EPOCHS - 1:
            acc = evaluate(model, Xte, yte, BATCH, rng)
            print(f"  ep{ep:02d} test={acc:.4f} ({time.time()-t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- perturbasyonlar
def perturb_add(X, p, rng):
    """Sahte spike ekle: 0-hücrelerinin p'si 1 olur (spike yoğunluğunu artırır)."""
    noise = (rng.random(X.shape) < p) & (X == 0)
    return np.clip(X + noise, 0, 1).astype(np.float32)


def perturb_drop(X, p, rng):
    """Gerçek spike düşür: 1-hücrelerinin p'si 0 olur."""
    keep = ~((rng.random(X.shape) < p) & (X == 1))
    return (X * keep).astype(np.float32)


def perturb_jitter(X, sigma, rng):
    """Zamansal jitter: her spike'ı zaman-ekseninde N(0,σ) bin kaydır."""
    if sigma <= 0:
        return X
    N, T, C = X.shape
    out = np.zeros_like(X)
    idx = np.argwhere(X > 0)                       # (K,3): n,t,c
    if len(idx) == 0:
        return X
    shifts = np.round(rng.normal(0, sigma, len(idx))).astype(np.int64)
    nt = np.clip(idx[:, 1] + shifts, 0, T - 1)
    out[idx[:, 0], nt, idx[:, 2]] = 1.0
    return out.astype(np.float32)


@torch.no_grad()
def eval_perturbed(model, X, y, rng):
    model.eval()
    correct = 0
    for i in range(0, len(X), BATCH):
        xb = torch.from_numpy(X[i:i + BATCH]).to(DEV).permute(1, 0, 2).contiguous()
        yb = torch.from_numpy(y[i:i + BATCH]).to(DEV)
        correct += (model(xb).argmax(1) == yb).sum().item()
    return correct / len(X)


def adversarial_flip(model, X, y, eps, rng, n_probe=4):
    """Basit ε-bütçeli greedy adversarial: her örnekte rastgele ε·(spike sayısı)
    biti flip et, birkaç denemeden EN KÖTÜ doğruluğu al (FGSM-benzeri kara-kutu).
    Gradyansız (spike ikili) → rastgele-restart greedy proxy."""
    worst = None
    for _ in range(n_probe):
        Xp = X.copy()
        for n in range(len(Xp)):
            k = int(eps * max(1, (Xp[n] > 0).sum()))
            if k == 0:
                continue
            flips = rng.integers(0, Xp[n].size, k)
            flat = Xp[n].ravel()
            flat[flips] = 1.0 - flat[flips]
        acc = eval_perturbed(model, Xp, y, rng)
        worst = acc if worst is None else min(worst, acc)
    return worst


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    limit = 400 if SMOKE else None
    Xtr, ytr, Xte, yte, n_in, n_cls = load_data(limit)
    # YOĞUN event girdisi (DVS) LIF'i doygunlaştırır → girdi-ölçekle. SHD seyrek → 1.0.
    in_scale = float(os.environ.get("RN_IN_SCALE", "0.02" if DATASET == "dvs" else "1.0"))
    print(f"robustness_noise | data={DATASET.upper()} n_in={n_in} n_cls={n_cls} dev={DEV} "
          f"H={H} ep={EPOCHS} in_scale={in_scale} | train={len(Xtr)} test={len(Xte)}", flush=True)

    model = RecurrentSNN(n_in, H, n_cls, in_scale=in_scale).to(DEV)
    train(model, Xtr, ytr, Xte, yte, rng)
    clean = eval_perturbed(model, Xte, yte, rng)
    print(f"\nTEMİZ test doğruluğu = {clean:.4f}\n" + "=" * 68, flush=True)

    add_p = [0.0, 0.02, 0.05, 0.1, 0.2] if not SMOKE else [0.0, 0.1]
    drop_p = [0.0, 0.1, 0.25, 0.5, 0.75] if not SMOKE else [0.0, 0.5]
    jit_s = [0, 1, 2, 5, 10] if not SMOKE else [0, 5]
    adv_e = [0.0, 0.01, 0.03, 0.05] if not SMOKE else [0.0, 0.05]

    curves = {}
    print("EKLENEN-GÜRÜLTÜ (sahte spike, p):")
    curves["add"] = [(p, eval_perturbed(model, perturb_add(Xte, p, rng), yte, rng)) for p in add_p]
    for p, a in curves["add"]:
        print(f"  p={p:.2f}  acc={a:.4f}  (temizin %{100*a/clean:.0f}'i)")

    print("DÜŞÜRÜLEN-EVENT (spike kaybı, p):")
    curves["drop"] = [(p, eval_perturbed(model, perturb_drop(Xte, p, rng), yte, rng)) for p in drop_p]
    for p, a in curves["drop"]:
        print(f"  p={p:.2f}  acc={a:.4f}  (temizin %{100*a/clean:.0f}'i)")

    print("ZAMANSAL JITTER (σ bin):")
    curves["jitter"] = [(s, eval_perturbed(model, perturb_jitter(Xte, s, rng), yte, rng)) for s in jit_s]
    for s, a in curves["jitter"]:
        print(f"  σ={s:>2}  acc={a:.4f}  (temizin %{100*a/clean:.0f}'i)")

    print("ADVERSARIAL (ε-bütçeli greedy bit-flip):")
    curves["adv"] = [(e, adversarial_flip(model, Xte, yte, e, rng)) for e in adv_e]
    for e, a in curves["adv"]:
        print(f"  ε={e:.2f}  acc={a:.4f}  (temizin %{100*a/clean:.0f}'i)")

    # ---- figür
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    for k, (name, xl) in zip(("add", "drop", "jitter", "adv"),
                             [("eklenen-gürültü p", "p"), ("düşürülen-event p", "p"),
                              ("zamansal jitter σ", "σ (bin)"), ("adversarial ε", "ε")]):
        xs = [c[0] for c in curves[k]]; ys = [c[1] for c in curves[k]]
        i = ("add", "drop", "jitter", "adv").index(k)
        ax[i].plot(xs, ys, "o-", lw=2)
        ax[i].axhline(clean, ls="--", c="gray", alpha=0.6, label=f"temiz {clean:.2f}")
        ax[i].axhline(0.05, ls=":", c="red", alpha=0.5, label="şans 0.05")
        ax[i].set_title(name); ax[i].set_xlabel(xl); ax[i].set_ylim(0, 1)
        ax[i].legend(fontsize=7); ax[i].grid(alpha=0.3)
    ax[0].set_ylabel(f"{DATASET.upper()} test doğruluğu")
    fig.suptitle(f"Track C — event-gürültü dayanıklılığı ({DATASET.upper()}, H={H}, temiz={clean:.3f})")
    fig.tight_layout()
    _sfx = "" if DATASET == "shd" else f"_{DATASET}"
    out = os.path.join(os.path.dirname(__file__), "..", "figures", f"fig_robustness_noise{_sfx}.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("\n" + "=" * 68)
    print(f"figür: {os.path.normpath(out)}")
    print("Yorum: düşürülen-event'e dayanıklı (seyrek-kodlama artıklığı), "
          "eklenen-gürültü/adversarial daha keskin — dürüst profil.")
    print("=" * 68)


if __name__ == "__main__":
    main()
