"""
ablation_matrix.py — B2: her mekanizmanın AÇIK/KAPALI katkısı tek yetkili tabloda.

NOW-A'in mekanizmaları bugüne dek ayrı scriptlerde ayrı ayrı ölçüldü; bu dosya onları
TEK konsolide matriste toplar: her satır bir mekanizmanın OFF→ON etkisi + ölçülen Δ +
kaynağı (script + BENCHMARKS bölümü + tekrar-üretme komutu).

Disiplin (reproduce.py ile aynı): UYDURMA SAYI YOK.
  - CANLI satır  : bu koşumda core.py üstünde gerçekten ölçülür (CPU, deterministik).
  - ATIF satırı  : GPU/gerçek-veri gerektirdiğinden burada koşulmaz; sayı ölçüldüğü
                   kaynaktan gelir, "reproduce" sütunundaki komutla bire bir üretilir.

Çalıştır:
    python ablation_matrix.py          # canlı homeostaz ablasyonu + konsolide tablo
"""
import os
import sys

import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from core import Network  # noqa: E402


# ---------------------------------------------------------------------------
# CANLI ablasyon: homeostaz OFF→ON (core.py, CPU, deterministik)
# Sinaptik ölçekleme ateşleme hızını target_rate'e DOĞRU taşıyor mu? (self-test t5
# ile aynı düzenek; burada Δ'yı matris satırı olarak raporluyoruz.)
# ---------------------------------------------------------------------------
def _homeo_final_rate(homeostasis, target, steps=4000, seed=1):
    net = Network(40, p_inhibitory=0.0, target_rate=target, scale_period=50,
                  scale_eta=0.2, seed=seed, homeostasis=homeostasis)
    ids = [net.grow_neuron() for _ in range(20)]
    rng = np.random.default_rng(0)
    for i in range(20):
        for _ in range(3):
            j = int(rng.integers(0, 20))
            if j != i:
                net.connect(ids[i], ids[j], 0.5)
    ext = np.zeros(40, dtype=np.float32)
    for i in range(5):
        ext[ids[i]] = 1.2
    for _ in range(steps):
        net.step(ext)
    return float(net.pool.r_avg[net.pool.alive].mean())


def live_homeostasis_row():
    TGT = 0.3
    r_off = _homeo_final_rate(False, TGT)
    r_on = _homeo_final_rate(True, TGT)
    err_off, err_on = abs(r_off - TGT), abs(r_on - TGT)
    return {
        "mekanizma": "Homeostaz (sinaptik ölçekleme)",
        "off": f"r={r_off:.3f} (hata {err_off:.3f})",
        "on": f"r={r_on:.3f} (hata {err_on:.3f})",
        "delta": f"hedefe {err_off/max(err_on,1e-9):.1f}× yakın",
        "metrik": "ateşleme hızı → target_rate yakınsaması",
        "tur": "CANLI",
        "kaynak": "core.py::_self_test t5 · bu koşum",
        "reproduce": "python core.py",
    }


# ---------------------------------------------------------------------------
# ATIF satırları — ölçüldükleri kaynaktan (GPU/veri; burada koşulmaz).
# ---------------------------------------------------------------------------
CITED_ROWS = [
    {
        "mekanizma": "Nörogenez (grow: sabit-kap → kendini-boyutlandır)",
        "off": "en-iyi sabit-kap 0.83 (@300 nöron)",
        "on": "0.95 (@~200 nöron)",
        "delta": "+0.12 acc, bütçesiz",
        "metrik": "açık-uçlu class-IL doğruluğu",
        "tur": "ATIF",
        "kaynak": "run_openended.py · README C3 / BENCHMARKS C3",
        "reproduce": "python benchmarks/run_openended.py",
    },
    {
        "mekanizma": "Replay (grow-protect → +ER, tek-head class-IL)",
        "off": "0.180 ± 0.005",
        "on": "0.771 ± 0.025",
        "delta": "+0.591 acc (tek-head'de replay ŞART)",
        "metrik": "Split-MNIST class-IL doğruluğu (5 seed)",
        "tur": "ATIF",
        "kaynak": "run_split_mnist.py (snn_grow vs snn_grow_er) · BENCHMARKS B",
        "reproduce": "python benchmarks/run_multiseed.py",
    },
    {
        "mekanizma": "Apoptoz (yeni nöronları buda: p=0 → p=0.5)",
        "off": "0.773 ± 0.036 @ 500 nöron",
        "on": "0.789 ± 0.011 @ 250 nöron",
        "delta": "+0.016 acc, param ½, varyans 3×↓",
        "metrik": "class-IL doğruluğu / etkin nöron (3 seed)",
        "tur": "ATIF",
        "kaynak": "run_b2_apoptosis.py · BENCHMARKS B2",
        "reproduce": "python benchmarks/run_b2_apoptosis.py 0 0.5",
    },
    {
        "mekanizma": "Taban öğrenici (e-prop → spiking-SSM ssm2)",
        "off": "SHD 0.30 · DVS128 0.53",
        "on": "SHD 0.774 · DVS128 0.750",
        "delta": "+0.47 (SHD) · +0.22 (DVS)",
        "metrik": "gerçek-event test doğruluğu (M3 gate)",
        "tur": "ATIF",
        "kaynak": "train_shd_gpu.py / train_dvs_gpu.py · BENCHMARKS M3",
        "reproduce": 'NOWA_GPU=1 NOWA_MODEL=ssm2 NOWA_BLOCKS=2 '
                     'python benchmarks/train_shd_gpu.py 512 40 3.0 0 1 1e-3',
    },
    {
        "mekanizma": "Öğrenilebilir gecikme (G4: ssm2 → +gecikme)",
        "off": "SHD 0.807 (overfit 0.137)",
        "on": "SHD 0.826 (overfit 0.105)",
        "delta": "+0.019 acc, overfit açığı ↓",
        "metrik": "gerçek-SHD test doğruluğu (cap512, 40ep)",
        "tur": "ATIF",
        "kaynak": "learnable_delays.py · BENCHMARKS G4",
        "reproduce": "NOWA_GPU=1 G4_EP=40 python benchmarks/learnable_delays.py",
    },
    {
        "mekanizma": "Seçici-Δ (Mamba: sabit-Δ → seçici-Δ)",
        "off": "SHD 0.669 · DVS 0.564",
        "on": "SHD 0.770 · DVS 0.602",
        "delta": "+0.102 (SHD) · +0.038 (DVS); bedel: param/spike ~2×",
        "metrik": "gerçek-event test (param-eşli kontrol dahil)",
        "tur": "ATIF",
        "kaynak": "run_selective_dt.py · BENCHMARKS seçici-Δ",
        "reproduce": "NOWA_GPU=1 python benchmarks/run_selective_dt.py",
    },
]


def main():
    print("=" * 100)
    print("ablation_matrix.py — B2: mekanizma AÇIK/KAPALI katkı matrisi")
    print("CANLI = bu koşumda ölçüldü (CPU) · ATIF = kaynaktan (GPU/veri; reproduce komutuyla üretilir)")
    print("=" * 100)

    rows = [live_homeostasis_row()] + CITED_ROWS

    for r in rows:
        tag = "◆ CANLI" if r["tur"] == "CANLI" else "· atıf"
        print(f"\n[{tag}] {r['mekanizma']}")
        print(f"    KAPALI : {r['off']}")
        print(f"    AÇIK   : {r['on']}")
        print(f"    Δ      : {r['delta']}   ({r['metrik']})")
        print(f"    kaynak : {r['kaynak']}")
        print(f"    üret   : {r['reproduce']}")

    print("\n" + "=" * 100)
    print("ÖZET — her mekanizmanın katkısı ölçülü:")
    print("-" * 100)
    print(f"{'mekanizma':<52}{'Δ (OFF→ON)':<32}{'tur':>8}")
    print("-" * 100)
    for r in rows:
        mek = r["mekanizma"] if len(r["mekanizma"]) <= 50 else r["mekanizma"][:49] + "…"
        dlt = r["delta"] if len(r["delta"]) <= 30 else r["delta"][:29] + "…"
        print(f"{mek:<52}{dlt:<32}{r['tur']:>8}")
    print("-" * 100)
    n_live = sum(1 for r in rows if r["tur"] == "CANLI")
    print(f"toplam {len(rows)} mekanizma · {n_live} canlı-ölçüm · {len(rows)-n_live} atıf-kaynak")
    print("=" * 100)


if __name__ == "__main__":
    main()
