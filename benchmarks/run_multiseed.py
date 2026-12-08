"""
Çoklu-seed sürücü (BENCHMARKS A3) — tek seed'le konuşmayı bırak.

run_split_mnist.py'yi her seed için alt-süreçte koşar (kendi /tmp cache'ini
kullanır), sonra yöntem başına final_acc ve avg_forgetting için ortalama±std
üretir. Çıktı hem konsola hem BENCHMARKS'a yapıştırılabilir Markdown tablosuna.

Kullanım:
    python3 run_multiseed.py                 # seed 0..4 (varsayılan)
    python3 run_multiseed.py 0 1 2           # seçili seed'ler
"""
import json
import os
import subprocess
import sys

import numpy as np

from run_split_mnist import cache_path

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [int(s) for s in sys.argv[1:]] or [0, 1, 2, 3, 4]
METHODS = ["mlp_naive", "mlp_ewc", "mlp_er",
           "snn_grow", "snn_grow_er", "snn_grow_er_latent",
           "snn_grow_lat1", "snn_frozen_lat1", "snn_frozen_lat16"]


def run_seed(seed):
    path = cache_path(seed)
    # Eksik yöntemleri tamamlamak için koş (cache varsa atlar).
    subprocess.run([sys.executable, os.path.join(HERE, "run_split_mnist.py"),
                    str(seed)], check=True)
    return json.load(open(path))


def main():
    print(f"Çoklu-seed: {SEEDS}\n", flush=True)
    acc = {m: [] for m in METHODS}
    forg = {m: [] for m in METHODS}
    for seed in SEEDS:
        res = run_seed(seed)
        for m in METHODS:
            if m in res:
                acc[m].append(res[m]["final_acc"])
                forg[m].append(res[m]["avg_forgetting"])

    print("\n| Yöntem | Final ACC (mean±std) | Ort. unutma (mean±std) | n |")
    print("|---|---|---|---|")
    for m in METHODS:
        a, f = np.array(acc[m]), np.array(forg[m])
        if len(a) == 0:
            continue
        print(f"| {m} | {a.mean():.3f} ± {a.std():.3f} "
              f"| {f.mean():.3f} ± {f.std():.3f} | {len(a)} |")


if __name__ == "__main__":
    main()
