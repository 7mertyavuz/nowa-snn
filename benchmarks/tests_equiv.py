"""
Doğrulama: two-pass e-prop gradyanı == orijinal fe-tensörlü gradyan (continual.py matematiği).
Küçük rastgele ağda dW ve dWo birebir (float64 toleransında) aynı olmalı.
"""
import numpy as np

from snn_scaled import ScaledSNN


def both_grads(net, X, tgt, dm, head_id=0):
    """Aynı ileri geçişten hem fe-tensörlü (referans) hem two-pass dW döndürür."""
    # matmul FPU-bayrağı yalancı-pozitiflerini sustur (sonuç sonlu/doğru).
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return _both_grads(net, X, tgt, dm, head_id)


def _both_grads(net, X, tgt, dm, head_id=0):
    B, T, _ = X.shape
    n, nin = net.n, net.n_in
    a, k, thr, g = float(net.alpha), float(net.kappa), float(net.thr), float(net.gamma)
    W = net.W[:n, :nin + n].astype(np.float64)
    Wo = net.heads[head_id][:, :n].astype(np.float64)
    X = X.astype(np.float64); tgt = tgt.astype(np.float64)

    relu = lambda x: np.maximum(x, 0.0)
    v = np.zeros((B, n)); z = np.zeros((B, n)); y = np.zeros((B, net.n_out))
    zbar = np.zeros((B, nin + n)); fe = np.zeros((B, n, nin + n)); zbo = np.zeros((B, n))
    dW_ref = np.zeros((n, nin + n)); dWo_ref = np.zeros((net.n_out, n))
    psi_s = []; zbar_s = []; err_s = []

    for t in range(T):
        pre = np.concatenate([X[:, t, :], z], axis=1)
        v = a * v + pre @ W.T - z * thr
        z = (v > thr).astype(np.float64)
        psi = (g / thr) * relu(1 - np.abs(v - thr) / thr)
        zbar = a * zbar + pre
        fe = k * fe + psi[:, :, None] * zbar[:, None, :]
        y = k * y + z @ Wo.T
        err = (y - tgt) * dm[t]
        # referans (continual.py):
        L = err @ Wo
        dW_ref += np.einsum('bj,bji->ji', L, fe)
        zbo = k * zbo + z
        dWo_ref += np.einsum('bk,bj->kj', err, zbo)
        # two-pass için kayıt:
        psi_s.append(psi); zbar_s.append(zbar.copy()); err_s.append(err)

    # two-pass geri filtre
    dW_tp = np.zeros((n, nin + n))
    G = np.zeros((B, n))
    for t in range(T - 1, -1, -1):
        G = err_s[t] @ Wo + k * G
        dW_tp += (G * psi_s[t]).T @ zbar_s[t]

    return dW_ref, dW_tp, dWo_ref


def main():
    rng = np.random.default_rng(7)
    net = ScaledSNN(n_in=6, n_out=3, capacity=8, seed=3)
    net.grow(8)
    B, T = 5, 12
    X = (rng.random((B, T, 6)) < 0.35).astype(np.float64)
    ytrue = rng.integers(0, 3, B)
    tgt = np.zeros((B, 3)); tgt[np.arange(B), ytrue] = 1.0
    dm = np.zeros(T); dm[6:] = 1.0
    # head'e rastgele değer ver ki L sinyali sıfır olmasın
    net.heads[0][:, :net.n] = rng.normal(0, 0.5, (3, net.n)).astype(np.float32)

    dW_ref, dW_tp, _ = both_grads(net, X, tgt, dm)
    err = np.max(np.abs(dW_ref - dW_tp)) / (np.max(np.abs(dW_ref)) + 1e-12)
    print(f"max göreli fark (fe-tensör vs two-pass): {err:.3e}")
    assert err < 1e-10, "two-pass gradyan referansla uyuşmuyor!"
    print("PASS — two-pass e-prop, orijinal matematikle özdeş.")


if __name__ == "__main__":
    main()
