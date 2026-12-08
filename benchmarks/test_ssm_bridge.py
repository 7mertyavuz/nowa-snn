"""
test_ssm_bridge — iç plan B: LIF ↔ diagonal-SSM köprüsünün SAYISAL özdeşlik testi.
(e-prop tarafındaki tests_equiv.py'nin spiking-SSM karşılığı; docs/ssm_bridge.md'nin kanıt tabanı.)

Üç iddia doğrulanır:
  T1 · LIF zar dinamiği ≡ 1-kutuplu diagonal SSM. v_t=α·v_{t-1}+I_t  ==  h_t=a·h_{t-1}+x_t
       (a=α, x=I). Yapı gereği özdeş → sayısal olarak ~fp-hassasiyet (<1e-6).
  T2 · Asosiyatif paralel tarama ≡ sıralı tarama (ssm_core._scan_parallel==_scan_sequential),
       O(log T) derinlik, aynı sonuç (<1e-4). → GPU'da sıralı-adım darboğazını kırar, gradyan kesin.
  T3 · Ayrıklaştırma seçenekleri: ZOH-kesin b=(a−1)/λ  vs  DC-normalize b=(1−a) (spiking_ssm2'nin
       kullandığı). İkisi FARKLI süreklidir; ZOH kararlı-durum kazancı −1/λ, DC-normalize 1.0.
       Bu, spiking_ssm2'nin "girdi norm b=(1−a)" seçiminin NEDEN'ini sayıyla belgeler.
  T4 · Parametrizasyon: a=exp(−exp(ρ)) daima (0,1) (kararlı); çok-zaman-ölçekli init a'ları
       [a_min,a_max] arasına yayıyor (LIF tek-τ'suna üstünlük).

Koşum:  NOWA_GPU=0 PYTHONIOENCODING=utf-8 python test_ssm_bridge.py
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import sys

import _console_utf8  # noqa: F401  (import-yan-etkisi: Windows utf-8 konsol)
import numpy as np

os.environ.setdefault("NOWA_GPU", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from snn_gpu import xp, to_np, backend_name          # noqa: E402
from ssm_core import _scan_sequential, _scan_parallel, SSMCore   # noqa: E402

_FAILS = []


def _check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    if not cond:
        _FAILS.append(name)
    print(f"  [{tag}] {name}{('  — ' + detail) if detail else ''}", flush=True)


def t1_lif_is_ssm():
    """LIF zar potansiyeli bir 1-kutuplu diagonal SSM state'idir (özdeşlik)."""
    rng = np.random.default_rng(0)
    T, C = 40, 8
    tau = np.linspace(5.0, 40.0, C).astype(np.float32)     # kanal-başı zaman sabiti
    lam = (-1.0 / tau).astype(np.float32)                  # sürekli kutup λ = −1/τ (reel, <0)
    dt = 1.0
    a = np.exp(dt * lam).astype(np.float32)                # a = exp(Δλ) = klasik LIF decay α
    I = rng.standard_normal((T, C)).astype(np.float32)     # giriş akımı I_t

    # klasik LIF alt-eşik integrasyonu (spike yok): v_t = α·v_{t-1} + I_t
    v = np.zeros(C, np.float32); V = np.empty((T, C), np.float32)
    for t in range(T):
        v = a * v + I[t]
        V[t] = v

    # diagonal-SSM taraması (aynı a, x=I): h_t = a·h_{t-1} + x_t
    a_xp = xp.asarray(a); x_xp = xp.asarray(I.reshape(T, 1, C))
    H = to_np(_scan_sequential(a_xp, x_xp)).reshape(T, C)

    diff = float(np.abs(V - H).max())
    _check("T1 LIF membrane ≡ diagonal-SSM (a=α)", diff < 1e-6, f"max|Δ| = {diff:.2e}")


def t2_scan_equivalence():
    """Paralel (Hillis-Steele, O(log T)) tarama == sıralı referans."""
    rng = np.random.default_rng(1)
    T, B, C = 97, 5, 16
    a = xp.asarray(rng.uniform(0.5, 0.999, C).astype(np.float32))
    x = xp.asarray(rng.standard_normal((T, B, C)).astype(np.float32))
    hs = _scan_sequential(a, x); hp = _scan_parallel(a, x)
    rel = float(xp.abs(hs - hp).max() / (xp.abs(hs).max() + 1e-9))
    _check("T2 paralel-tarama ≡ sıralı-tarama (O(log T))", rel < 1e-4, f"max-rel = {rel:.2e}")


def t3_discretization():
    """ZOH-kesin b=(a−1)/λ vs DC-normalize b=(1−a): kararlı-durum kazancı farkı."""
    print("    (kanal: λ   a=exp(λ)   b_zoh=(a-1)/λ   b_norm=1-a   ss_zoh=-1/λ   ss_norm)")
    ok = True
    for lam in (-0.1, -0.3, -0.7, -1.5):
        a = float(np.exp(lam))
        b_zoh = (a - 1.0) / lam
        b_norm = 1.0 - a
        ss_zoh = b_zoh / (1.0 - a)          # birim-basamak yanıtının kararlı-durumu
        ss_norm = b_norm / (1.0 - a)
        print(f"      λ={lam:+.2f}  a={a:.4f}  b_zoh={b_zoh:.4f}  b_norm={b_norm:.4f}  "
              f"ss_zoh={ss_zoh:.4f}  ss_norm={ss_norm:.4f}")
        ok &= abs(ss_norm - 1.0) < 1e-6 and abs(ss_zoh - (-1.0 / lam)) < 1e-6
    _check("T3 ayrıklaştırma: b_norm→ss=1 (DC-normalize), b_zoh→ss=-1/λ (ZOH-kesin)", ok,
           "spiking_ssm2 b=(1-a) → tüm kanallar aynı DC kazanç, τ'dan bağımsız karşılaştırılabilir")


def t4_parametrization():
    """a=exp(−exp(ρ))∈(0,1) her zaman; çok-zaman-ölçekli init a'ları [a_min,a_max]'e yayıyor."""
    net = SSMCore(n_in=6, n_out=3, d_state=64, seed=0, a_min=0.5, a_max=0.999)
    a = to_np(net._a())
    in_range = bool((a > 0).all() and (a < 1).all())
    spread = bool(a.min() < 0.6 and a.max() > 0.99)      # kısa VE uzun ufuk kanalları var
    _check("T4 a=exp(-exp(ρ))∈(0,1), çok-zaman-ölçekli", in_range and spread,
           f"a∈[{a.min():.3f},{a.max():.3f}], n_uzun(a>0.99)={int((a>0.99).sum())}/{len(a)}")


if __name__ == "__main__":
    print(f"test_ssm_bridge | backend={backend_name()}", flush=True)
    t1_lif_is_ssm()
    t2_scan_equivalence()
    t3_discretization()
    t4_parametrization()
    print(("\nTÜMÜ PASS ✓" if not _FAILS else f"\nFAIL: {_FAILS}"), flush=True)
    sys.exit(1 if _FAILS else 0)
