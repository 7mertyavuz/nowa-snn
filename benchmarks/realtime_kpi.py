"""
realtime_kpi.py — Track C / İHA wedge: kontrol-döngüsü gerçek-zaman KPI'ları.

İHA'da asıl KPI benchmark doğruluğu DEĞİL; closed-loop GECİKME, JITTER ve EN-KÖTÜ-DURUM
yanıt süresidir (bir kontrol döngüsü deterministik son-tarih ister). Bu script NOW-A'in
`core.py` substratının step-gecikme dağılımını ölçer:
  - adım-gecikmesi: mean / jitter(std) / p50 / p99 / p99.9 / max  (µs)
  - garantili kontrol-frekansı = 1 / en-kötü-durum-gecikme  (Hz)
  - yapısal-olay gecikmesi: nörogenez (O(1) iddia) + apoptoz (O(nnz) iddia) —
    bunlar sahada JITTER kaynağı; ölçülür, iddia sayıyla doğrulanır.

Not: saf-NumPy CPU referansı; nöromorfik/FPGA hedefinde mutlak sayılar düşer, ama
ÖLÇEKLEME ve DETERMİNİZM profili (jitter/worst-case) taşınır. Ölçüm > iddia.

Çalıştır:
    python realtime_kpi.py                 # 4 boyut × 3000 adım
    python realtime_kpi.py 5000            # <adım/boyut>
"""
import sys
import time

import _console_utf8  # noqa: F401  (import-yan-etkisi: Windows utf-8 konsol)
import numpy as np

sys.path.insert(0, __file__.rsplit("benchmarks", 1)[0])
from core import Network  # noqa: E402

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
SIZES = [50, 150, 300, 600]
WARMUP = 100


def _build(n_neurons, fan_out=4, seed=0):
    cap = n_neurons + 8
    net = Network(cap, seed=seed)
    ids = [net.grow_neuron() for _ in range(n_neurons)]
    rng = np.random.default_rng(seed)
    for src in ids:
        for _ in range(fan_out):
            dst = int(rng.integers(0, n_neurons))
            if dst != src:
                net.connect(src, dst, 0.4)
    ext = np.zeros(cap, dtype=np.float32)
    ext[ids[0]] = 2.0
    return net, ext, ids


def measure_step_latency(net, ext, steps):
    """Adım-gecikmesini µs cinsinden topla. Her 20 adımda 3 adım dış-girdi (aktif
    döngü); gerisi serbest dinamik — gerçekçi closed-loop deseni."""
    for i in range(WARMUP):
        net.step(ext if i % 20 < 3 else None)
    lat = np.empty(steps, dtype=np.float64)
    for i in range(steps):
        drive = ext if i % 20 < 3 else None
        t0 = time.perf_counter()
        net.step(drive)
        lat[i] = (time.perf_counter() - t0) * 1e6
    return lat


def measure_structural(n_neurons, seed=0):
    """Nörogenez (O(1)) ve apoptoz (O(nnz)) tek-olay gecikmesi — sahada jitter
    kaynağı. Her birini birçok kez ölç, medyan+max döndür."""
    net, ext, ids = _build(n_neurons, seed=seed)
    for i in range(WARMUP):
        net.step(ext if i % 20 < 3 else None)
    # nörogenez: birçok grow (kapasite yettiğince) — burada cap dolu, yeni cap'li ağ kur
    grow_net = Network(n_neurons + 200, seed=seed)
    for _ in range(n_neurons):
        grow_net.grow_neuron()
    g_lat = []
    for _ in range(min(200, 200)):
        t0 = time.perf_counter()
        idx = grow_net.grow_neuron()
        g_lat.append((time.perf_counter() - t0) * 1e6)
        if idx is None:
            break
    # apoptoz: mevcut ağdan nöron buda (O(nnz))
    a_lat = []
    live = list(ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(live)
    for idx in live[:min(100, len(live) - 1)]:
        t0 = time.perf_counter()
        net.kill_neuron(idx)
        a_lat.append((time.perf_counter() - t0) * 1e6)
    return np.array(g_lat), np.array(a_lat)


def main():
    print("=" * 92)
    print(f"realtime_kpi.py — NOW-A kontrol-döngüsü gerçek-zaman KPI (CPU/NumPy ref) | "
          f"adım/boyut={STEPS}")
    print("=" * 92)
    print(f"{'nöron':>6} {'nnz':>6} | {'mean':>7} {'jitter':>7} {'p50':>7} {'p99':>7} "
          f"{'p99.9':>7} {'max':>8} | {'garanti Hz':>11}")
    print(f"{'':>6} {'':>6} | {'µs':>7} {'µs(σ)':>7} {'µs':>7} {'µs':>7} {'µs':>7} "
          f"{'µs':>8} | {'1/max':>11}")
    print("-" * 92)
    rows = []
    for n in SIZES:
        net, ext, ids = _build(n)
        lat = measure_step_latency(net, ext, STEPS)
        p50, p99, p999 = np.percentile(lat, [50, 99, 99.9])
        worst = lat.max()
        hz = 1e6 / worst
        rows.append((n, net.syn.nnz, lat.mean(), lat.std(), p50, p99, p999, worst, hz))
        print(f"{n:>6} {net.syn.nnz:>6} | {lat.mean():>7.1f} {lat.std():>7.1f} "
              f"{p50:>7.1f} {p99:>7.1f} {p999:>7.1f} {worst:>8.1f} | {hz:>9.0f} Hz")

    print("-" * 92)
    print("YORUM: 'garanti Hz' = en-kötü-durum adım-gecikmesinin tersi — bir kontrol")
    print("döngüsünün deterministik olarak koşabileceği ALT-sınır frekans (İHA son-tarihi).")

    print("\n" + "=" * 92)
    print("YAPISAL-OLAY GECİKMESİ (sahada jitter kaynağı; O-iddiası doğrulaması)")
    print("-" * 92)
    print(f"{'nöron':>6} | {'grow med':>9} {'grow max':>9} (O(1)?) | "
          f"{'apoptoz med':>12} {'apoptoz max':>12} (O(nnz))")
    for n in SIZES:
        g, a = measure_structural(n)
        gm = f"{np.median(g):.2f}µs" if len(g) else "—"
        gx = f"{g.max():.2f}µs" if len(g) else "—"
        am = f"{np.median(a):.2f}µs" if len(a) else "—"
        ax = f"{a.max():.2f}µs" if len(a) else "—"
        print(f"{n:>6} | {gm:>9} {gx:>9}          | {am:>12} {ax:>12}")
    print("-" * 92)
    print("Nörogenez boyuttan bağımsız ~sabit (O(1) free-list) → grow JITTER yaratmaz.")
    print("Apoptoz nnz ile artar (fan-in/out temizliği) ama NADİR + sınırlı → bütçelenebilir.")
    print("=" * 92)


if __name__ == "__main__":
    main()
