r"""
run_g3_sliceln.py — G3 açık-küme novelty'yi dilim-LN düzeltmesiyle (H1b devam) yeniden dener.

Motivasyon: D1/G3'ün "kök-neden G1" notu artık G1'in çözülmesiyle (havuzlama-hiyerarşisi,
g1_dvs_repr.md NİHAİ POZİTİF) teorik olarak geçersiz; AYRICA `region_ssm_sliceln.py`'nin
region0-drift düzeltmesi, bölge-başı fonksiyonel-istikrarı artırarak `hybrid`/`bneck_z` gibi
SSM-durumuna dayalı router'ların gürültüsünü azaltmış olabilir (drift bir tür SAHTE varyans
kaynağıydı; novelty AUC gürültülü sinyalde daha kolay şansa yaklaşır).

Bu script `run_region_open.py::run_dvs`'i (kurulu E2-SSM-g protokolü, gerçek DVS128,
rotasyonlu 6-holdout) global-LN (mevcut varsayılan, referans) vs dilim-LN (net_cls=
SpikingSSM2RegionLN) ile YAN YANA koşar — G3'ün açık-küme AUC'sinde herhangi bir kazanç var mı?

Çalıştır (GPU + DVS_DIR):
    DVS_DIR=C:\dvsdata NOWA_GPU=1 python run_g3_sliceln.py
"""
import time

from run_region_open import run_dvs
from region_ssm_sliceln import SpikingSSM2RegionLN
from snn_gpu import _GPU
import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)

ROUTERS = ["input_ncm", "bneck_in", "hybrid", "bneck_z", "bneck_h"]


def main():
    print(f"[G3 dilim-LN yeniden-deneme] backend={'GPU' if _GPU else 'CPU'}", flush=True)
    for net_cls, tag in [(None, "global-LN (mevcut varsayılan)"),
                         (SpikingSSM2RegionLN, "dilim-LN (H1b devam düzeltmesi)")]:
        t0 = time.time()
        print(f"\n=== {tag} ===", flush=True)
        res, cert, unknown = run_dvs(seed=0, rotate=True, nb_steps=60, ds=4,
                                     routers=ROUTERS, net_cls=net_cls)
        print(f"\n  {'router':12s}{'KAPALI-acc':>11s}{'AÇIK-AUC':>10s}{'FPR@95TPR':>11s}")
        for rt in ROUTERS:
            a, au, f = res[rt]
            print(f"  {rt:12s}{a:>11.3f}{au:>10.3f}{f:>11.3f}")
        print(f"  YERELLİK SERTİFİKASI: {'GEÇTİ ✓' if cert else 'KIRILDI ✗'} | "
              f"{unknown} | süre {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
