"""
Preprint figür verisi — TEK KAYNAK, BENCHMARKS.md'den izlenebilir.

`make_figures.py` eskiden sayıları literal gömüyordu (ör. `now_a = (..., 200, 0.95)`);
kaynak (BENCHMARKS.md) değişince figür sessizce bayatlıyordu. Bu modül her sayıyı
BENCHMARKS.md'nin HANGİ bölümünden geldiği yorumuyla toplar. Dış veri/GPU gerektirmez:
bunlar zaten koşulmuş, BENCHMARKS.md'de belgelenmiş ölçümlerdir — figür yalnız çizer.

İzlenebilirlik: her blok bir `# BENCHMARKS.md §...` etiketi taşır. Bir sayı değişirse
BENCHMARKS.md'de o satırı güncelle, buraya taşı; figür otomatik yenilenir.
"""

# ── Fig 1 · Açık-uçlu akış moat ──────────────────────────  docs/EVIDENCE.md §C3
# ⚠ 2026-07 YENİDEN ÜRETİMİ. Eski değerler (fixed_small 0.33 / fixed_large 0.83 /
# fixed_xlarge 0.76 / NOW-A 0.95, "2 seed") BÜTÇE-EŞLEŞMEMİŞ protokoldendi ve GERİ
# ÇEKİLDİ: adaptive büyüme döngüsünün her turunda ekstra epoch alıyordu (2.03× gradyan
# adımı). O tablodaki "600 nöron 300'den kötü" anomalisi de bu confound'un eseriydi.
# Aşağıdakiler BÜTÇE-EŞLEŞMELİ 6-tohum koşumundan gelir; ham veri
# `benchmarks/results_c3_openended_6seed.jsonl` ("matched" bloğu), her yöntem
# görev başına adaptive'in harcadığı gradyan adımının aynısını alır (18.500 örnek).
MOAT_MATCHED = [                       # (etiket, etkin nöron, ACC ort, ACC std)
    ("fixed_small", 48, 0.598, 0.095),      # 8/görev   — yetersiz provizyon çöküyor
    ("fixed_oracle", 195, 0.843, 0.107),    # 36/görev  — üniform, budama YOK
    ("fixed_large", 300, 0.918, 0.070),     # 50/görev
    ("fixed_xlarge", 600, 0.953, 0.076),    # 100/görev — eşit bütçede monotonluk döndü
    ("fixed_prune", 191, 0.961, 0.049),     # 83/görev  — üniform + AYNI apoptoz
]
MOAT_NOWA = ("NOW-A (self-sizing)", 194, 0.934, 0.042)   # kapasite önceden bilinmiyor
MOAT_CHANCE = 1 / 12                              # 12 sınıf
MOAT_BUDGET = 18500                               # her yöntem için eşit (örnek/koşum)
# LEGACY (bütçe-eşleşmemiş, yalnız sağ panelde "eski protokol" karşılaştırması için)
MOAT_LEGACY_BUDGET = 9900                         # fixed baseline'ların aldığı
# fixed_prune'un adaptive'i YAKALAMASI bu figürün ana mesajı: taşıyıcı mekanizma
# büyüt-sonra-buda; adaptive'in kalan değeri "83/görev"i kimse söylemeden bulmak.

# ── Fig 2 · Enerji ────────────────────────────────────────  BENCHMARKS.md §C2 (satır 279-301)
# SynOps × pJ, 45 nm CMOS (Horowitz 2014): E_AC=0.9 pJ, E_MAC=4.6 pJ.
ENERGY_MODELS = ["NOW-A-SNN", "dense MLP", "dense RNN"]
ENERGY_NJ = [105, 1460, 59520]                   # nJ (satır 281-283; 1.46 µJ, 59.5 µJ)
# Apoptoz → enerji (aynı ağ, yeniden eğitim yok; fark yalnız budamadan) — satır 290-294
APOPT_NEURONS = ["500\n(none)", "350\n(p=0.3)", "250\n(p=0.5)"]
APOPT_NJ = [105, 73, 52]
APOPT_SAVING = [0, 30, 50]                        # %
# Kodlama enerjisi — satır 301
CODING = [("TTFS", 100), ("Poisson", 589)]       # nJ; TTFS 5.9× ucuz

# ── Fig 3 · Taban öğrenici tavanı ─────────────────────────  BENCHMARKS.md §M2/M3 (satır 520, 869-870)
# e-prop (yerel kural) tavanı → spiking-SSM (ssm2) onu geçiyor. Tek-seed manşet.
BASE_TASKS = ["SHD\n(speech)", "DVS128\n(gesture)"]
BASE_EPROP = [0.30, 0.53]      # e-prop tavanı (satır 869-870)
BASE_SSM2 = [0.774, 0.750]     # spiking-SSM tek-seed (satır 852, 809)
BASE_MLP = [0.50, None]        # rate-MLP referans, SHD (satır 855)
BASE_BPTT = [None, 0.35]       # naif BPTT-SSM negatif kontrol, DVS (satır 812)
BASE_CHANCE = [0.05, 0.091]    # şans (satır 855 / 812)

# ── Fig 4 · Apoptoz (statik class-IL) ─────────────────────  BENCHMARKS.md §Tur3 (satır 542, 546)
# grow-then-prune, yarı nöronda statik-büyümeyi eşitliyor. NOW-A final 0.774.
# DÜZELTME: eski kod static=0.773, MLP+ER=0.889 gömüyordu; BENCHMARKS kanonik değer
# 0.774 (satır 542) ve 0.887 (satır 546). Kanonik alındı; rapora işlendi.
STATIC_PTS = [
    ("static growth", 500, 0.774),   # NOW-A grow-protect+ER final (satır 542)
    ("pruned (p=0.5)", 250, 0.789),  # yarı nöron, eşit/daha iyi ACC
    ("adaptive (auto)", 220, 0.789),
]
STATIC_MLP_ER = 0.887                # MLP+ER dense replay, statik piksel (satır 546)

# ── Fig 5 · DVS moat (gerçek-event) ───────────────────────  docs/EVIDENCE.md §C3 DVS kutusu
# ⚠ 2026-07-25 GÜNCELLEMESİ. Eski değerler 3 tohumluk ve BÜTÇE-EŞLEŞMEMİŞ koşumdandı
# (fixed_small 0.316 / fixed_large 0.331 / adaptive 0.405 → "adaptive eğri üstünde").
# `run_dvs_moat.py` sentetik arenadakiyle aynı confound'u taşıyordu (3.0×). Bütçe
# eşitlenmiş 6-tohum gerçek koşum: ham log `benchmarks/dvs_moat_matched.log`
# (ssm2, thr=0.5, GPU; bütçe yayılımı 1.004× → eşleşme doğrulandı).
DVS_FIXED_SMALL = (60, 0.203, 0.083)   # (etkin nöron, ACC ort, σ)
DVS_FIXED_LARGE = (320, 0.384, 0.021)
DVS_FIXED_PRUNE = (318, 0.411, 0.017)  # üniform + AYNI apoptoz — adaptive'i GEÇİYOR
DVS_ADAPTIVE = (285, 0.359, 0.062)     # σ büyük: 6 tohumun 2'sinde çöküyor
DVS_CHANCE = 0.091
# adaptive − fixed_large: Δ=−0.026 CI[−0.087,+0.027] (0 içinde, null)
# adaptive − fixed_prune: Δ=−0.052 CI[−0.103,−0.004] (0 dışı → fixed_prune üstün)

# ── Fig · Yerellik spektrumu ──────────────────────────────  BENCHMARKS.md §A Naif-BPTT teşhis
# research/negative/bptt_diagnosis.py gerçek ölçüm (CPU-deterministik).
# gain@T=200: SSM 8.6e-2 vs BPTT 1.2e-5 (söner) / ρ=1.007'de patlar.
LOCALITY_GAIN = {"SSM": "8.6e-2", "BPTT_vanish": "1.2e-5", "BPTT_rho": 1.007}
