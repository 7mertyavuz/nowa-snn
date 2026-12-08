"""
hardware_estimate.py — Track E: nöromorfik donanım enerji+gecikme tahmini (Loihi 2 / Akida).

energy.py generic 45 nm SynOps×pJ verir; bu modül BİR ADIM ÖTE gider: ölçülmüş SynOps
profilini YAYINLANMIŞ nöromorfik per-SOP enerjileriyle + MİMARİ kısıtlarla (çekirdek başı
nöron, mesh-hop, zaman-adımı bariyeri) donanıma eşler. Loihi 2 ve Akida için örnek-başı
enerji VE gecikme tahmini üretir — "toy SynOps×pJ" damgasını kıran adım.

DÜRÜSTLÜK: bu bir TAHMİNDİR, silikon-ölçüm DEĞİL. Sabitler Loihi-1 (Davies 2018, die-ölçüm)
ve Akida (BrainChip yayınları) değerlerinden; Loihi-2 (Intel 4) için ~2× verim iyileşmesiyle
ÖLÇEKLENMİŞ tahmin. Belirsizlik aralık olarak verilir; kesinlik iddia edilmez.

Girdi: energy.py'nin ÖLÇTÜĞÜ NOW-A-SNN profili (500 nöron: 116.6k SynOps / çıkarım; 45nm 105 nJ).
Apoptozlu (250 nöron): ~yarı SynOps.

Çalıştır:
    python hardware_estimate.py               # 500 + 250 nöron, Loihi2 + Akida
    python hardware_estimate.py 116600 500 20 # <synops> <nöron> <T>
"""
import sys

import _console_utf8  # noqa: F401

# --- ÖLÇÜLMÜŞ NOW-A-SNN profili (energy.py, BENCHMARKS C2) ---
SYNOPS = int(sys.argv[1]) if len(sys.argv) > 1 else 116600   # SynOps / çıkarım (500 nöron)
NEURONS = int(sys.argv[2]) if len(sys.argv) > 2 else 500
T_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 20      # algoritmik zaman-adımı

# --- YAYINLANMIŞ nöromorfik sabitler (aralık = belirsizlik) ---
# Loihi 1 (Davies et al., IEEE Micro 2018, 14nm die-ölçüm):
#   ~23.6 pJ / sinaptik-op (SOP, çekirdek-içi overhead dahil, çalışma noktasında)
#   ~52 pJ / nöron-güncelleme; ~ zaman-adımı bariyeri iş-yüküne bağlı µs-ölçek
# Loihi 2 (Intel, Intel 4 süreci, 2021): ~2× verim + ~2× yoğunluk → SOP ~½ ölçekli TAHMİN
LOIHI = {
    "name": "Loihi 2 (tahmin, Loihi-1 die-ölçümünden ölçekli)",
    "E_sop_pj": (10.0, 15.0),      # pJ/SOP (Loihi-1 23.6'nın ~½'i; aralık)
    "E_neuron_pj": (20.0, 30.0),   # pJ/nöron-güncelleme
    "static_uw": (30.0, 100.0),    # µW sızıntı (çekirdek başı, kaba)
    "neurons_per_core": 8192,      # Loihi 2: 8192 compartment/çekirdek
    "cores_per_chip": 128,
    "t_step_us": (1.0, 10.0),      # zaman-adımı bariyeri (µs); iş-yüküne bağlı
    "t_hop_ns": 3.0,               # mesh-hop gecikmesi (~ns)
}
# Akida (BrainChip AKD1000, event-driven; şirket yayınları + bağımsız ölçümler):
#   per-SOP kamuya daha az açık; olay-enerjisi proxy aralığı. Küçük jest/keyword
#   çıkarımı literatürde ~0.1-1 µJ mertebesinde.
AKIDA = {
    "name": "Akida AKD1000 (tahmin, olay-enerji proxy)",
    "E_sop_pj": (3.0, 8.0),        # pJ/SOP proxy (event-driven, düşük)
    "E_neuron_pj": (5.0, 15.0),
    "static_uw": (100.0, 300.0),
    "neurons_per_core": 1024,      # NP başı ~nöron (kaba)
    "cores_per_chip": 80,
    "t_step_us": (0.5, 5.0),
    "t_hop_ns": 5.0,
}


def _rng_energy(hw, synops, neurons, T):
    """(düşük, yüksek) örnek-başı enerji nJ + gecikme µs döndür."""
    n_cores = max(1, -(-neurons // hw["neurons_per_core"]))   # ceil
    hops = 0 if n_cores == 1 else n_cores - 1                  # kaba zincir
    neuron_updates = neurons * T
    out = {}
    for band, i in (("low", 0), ("high", 1)):
        e_syn = synops * hw["E_sop_pj"][i]
        e_neu = neuron_updates * hw["E_neuron_pj"][i]
        lat_us = T * hw["t_step_us"][i] + hops * hw["t_hop_ns"] / 1e3
        e_static = hw["static_uw"][i] * n_cores * lat_us * 1e6 / 1e12 * 1e3  # µW×µs→pJ→...
        # µW × µs = pJ  →  e_static_pj = static_uw * n_cores * lat_us
        e_static_pj = hw["static_uw"][i] * n_cores * lat_us
        total_pj = e_syn + e_neu + e_static_pj
        out[band] = {"dyn_syn_pj": e_syn, "dyn_neu_pj": e_neu,
                     "static_pj": e_static_pj, "total_nj": total_pj / 1e3,
                     "lat_us": lat_us}
    return out, n_cores


def _fmt(nj):
    return f"{nj*1e3:.0f} pJ" if nj < 1 else (f"{nj:.1f} nJ" if nj < 1000 else f"{nj/1e3:.2f} µJ")


def report(synops, neurons, T, tag=""):
    print(f"\n{'='*80}\nProfil{tag}: {synops:,} SynOps · {neurons} nöron · T={T} adım "
          f"(45nm generic ref = {105*neurons/500:.0f} nJ)")
    print("-" * 80)
    for hw in (LOIHI, AKIDA):
        r, n_cores = _rng_energy(hw, synops, neurons, T)
        lo, hi = r["low"], r["high"]
        print(f"{hw['name']}")
        print(f"  çekirdek: {n_cores} (≤{hw['neurons_per_core']} nöron/çekirdek) → "
              f"{'tek-çekirdek, mesh-hop yok' if n_cores==1 else f'{n_cores} çekirdek'}")
        print(f"  enerji/çıkarım : {_fmt(lo['total_nj'])} – {_fmt(hi['total_nj'])}  "
              f"(dinamik-SOP {_fmt(lo['dyn_syn_pj']/1e3)}–{_fmt(hi['dyn_syn_pj']/1e3)}, "
              f"nöron {_fmt(lo['dyn_neu_pj']/1e3)}–{_fmt(hi['dyn_neu_pj']/1e3)})")
        print(f"  gecikme/çıkarım: {lo['lat_us']:.0f} – {hi['lat_us']:.0f} µs "
              f"({T} adım × zaman-bariyeri)")


def main():
    print("=" * 80)
    print("hardware_estimate.py — Track E: nöromorfik enerji+gecikme TAHMİNİ")
    print("UYARI: silikon-ölçüm değil; Loihi-1/Akida yayınlarından ölçekli tahmin, aralıklı.")
    print("=" * 80)
    report(SYNOPS, NEURONS, T_STEPS, tag=" (budama yok)")
    report(SYNOPS // 2, NEURONS // 2, T_STEPS, tag=" (apoptoz p=0.5, ~yarı)")
    print("\n" + "=" * 80)
    print("OKUMA:")
    print("• Enerji ~SynOps ile ölçekleniyor → apoptozun %50 SynOps-azaltması donanımda da")
    print("  ~%50 enerji-azaltmasına dönüşür (generic 45nm ile tutarlı, C2).")
    print("• NOW-A ağları tek Loihi-2/Akida çekirdeğine sığar (≤600 nöron ≪ 8192) → mesh-hop")
    print("  jitter'i YOK; gecikme yalnız T zaman-adımı bariyeriyle sınırlı (İHA-KPI ile uyumlu).")
    print("• Nöromorfik per-SOP enerjileri 45nm E_AC(0.9pJ)'den yüksek (çekirdek overhead'i");
    print("  dahil) ama yoğun-MAC ANN'e karşı avantaj korunur; asıl kazanç OLAY-TETİKLİ seyreklik.")
    print("• Sonraki adım: gerçek Loihi 2 (Lava/NxSDK) ya da Akida MetaTF ile silikon-ölçüm.")
    print("=" * 80)


if __name__ == "__main__":
    main()
