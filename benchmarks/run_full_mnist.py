"""
KAPI: Tam 28×28 MNIST, 10 sınıf, tek head — ölçek duvarı testi.

Eski durum: 8×8 10-sınıfta şans seviyesi (%26). Hedef: ≥%90.
Kurulum: 500 recurrent LIF nöron, latency (TTFS) kodlama, two-pass e-prop.
Dürüstlük: eğitim alt-kümesi ve tüm hiperparametreler aşağıda; test = resmi 10k.
"""
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

from snn_scaled import ScaledSNN, latency_encode, load_mnist, onehot

N_HIDDEN = int(sys.argv[1]) if len(sys.argv) > 1 else 500
N_TRAIN = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
T, BATCH, LR = 20, 100, 5e-3


def main():
    rng = np.random.default_rng(0)
    Xtr, ytr, Xte, yte = load_mnist()
    idx = rng.choice(len(Xtr), N_TRAIN, replace=False)
    Xtr, ytr = Xtr[idx], ytr[idx]
    print(f"train={len(Xtr)} test={len(Xte)} | H={N_HIDDEN} T={T} B={BATCH} "
          f"epochs={EPOCHS} lr={LR} kodlama=latency(TTFS)", flush=True)

    dm = np.zeros(T); dm[int(T * 0.5):] = 1.0
    Xte_sp = latency_encode(Xte, T)
    yte_oh = onehot(yte, 10)

    net = ScaledSNN(784, 10, capacity=N_HIDDEN, seed=1, lr=LR, w_in_gain=5.0)
    net.grow(N_HIDDEN)

    t0 = time.time()
    for ep in range(EPOCHS):
        order = rng.permutation(len(Xtr))
        accs = []
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            sp = latency_encode(Xtr[b], T)
            a, _ = net.run(sp, onehot(ytr[b], 10), dm, learn=True)
            accs.append(a)
            if (i // BATCH) % 30 == 0:
                print(f"  ep{ep} batch{i//BATCH:4d} train_acc(son30)="
                      f"{np.mean(accs[-30:]):.3f} t={time.time()-t0:.0f}s", flush=True)
        te = net.acc(Xte_sp[:2000], yte_oh[:2000], dm)
        print(f"epoch {ep}: train={np.mean(accs):.3f} test(2k)={te:.3f} "
              f"t={time.time()-t0:.0f}s", flush=True)

    te_full = net.acc(Xte_sp, yte_oh, dm)
    print(f"\nSONUÇ: tam test seti (10k) doğruluk = {te_full:.4f}", flush=True)
    print(("PASS ✓ (>=0.90)" if te_full >= 0.90 else "FAIL — ölçek duvarı duruyor"),
          flush=True)
    np.save("/tmp/full_mnist_result.npy",
            {"acc": te_full, "H": N_HIDDEN, "train": N_TRAIN, "epochs": EPOCHS})


if __name__ == "__main__":
    main()
