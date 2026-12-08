"""
Metodoloji makalesi (HAT B) figür verisi — TEK KAYNAK, LOGA İZLENEBİLİR.

`figdata.py` ile aynı sözleşme: hiçbir sayı burada "hesaplanmaz", hepsi koşulmuş bir
logdan gelir ve her blok hangi logun hangi satırından geldiğini yazar. Bir sayı
değişirse önce log yenilenir, sonra buraya taşınır; figür otomatik yenilenir.

⚠ Bu modül mekanizma makalesinin `figdata.py`'sinden AYRIDIR. Metodoloji makalesinin
hiçbir figürü `figures/`'daki mevcut dosyalardan yeniden kullanılamaz — hepsi HAT A
için çizilmişti (docs/PREPRINT_METODOLOJI.md, "Gereken figürler").
"""

# ══════════════════════════════════════════════════ F1 · VARYANS AYRIŞTIRMASI
# Kaynak: benchmarks/block_sens.log ("VARYANS AYRIŞTIRMASI" bloğu, kol=prune)
#         benchmarks/block_sens_disc.log (aynı blok, kol=discovered)
# Koşum: run_block_sensitivity.py, 12 tohum × 5 blok noktası = 120 koşum/kol (M1).
# Tek-yönlü ayrıştırma: σ_k² = tohum-içi varyansların havuzlanmışı;
#                       σ_t² = tohum ortalamalarının varyansı − σ_k²/k.
VAR_SPLIT = [                    # (kol, σ_konfig, σ_tohum, tek-noktalı sd, blok-ort. sd)
    ("fixed_prune",      0.0609, 0.0355, 0.0705, 0.0448),
    ("fixed_discovered", 0.0463, 0.0221, 0.0513, 0.0303),
]
VAR_CONFIG_SHARE = [0.75, 0.81]  # varyansın konfigürasyon payı (aynı loglar)
DECISION_SCALE = 0.05            # karar istatistiklerimizin mertebesi (L3: −0.075…+0.030)

# ══════════════════════════════════════════════════ F2 · KONFİGÜRASYON UÇURUMU
# Kaynak: benchmarks/block_sens.log (per-seed tablo, kol=prune)
BLOCK_OFFSETS = [-4, -2, 0, +2, +4]
# (tohum, taban blok, [5 offset noktasında ACC], yayılım)
BLOCK_TRACES = [
    (0, 102, [0.390, 0.458, 0.417, 0.443, 0.481], 0.091),
    (1,  90, [0.197, 0.341, 0.390, 0.371, 0.364], 0.193),
    (2,  96, [0.458, 0.409, 0.345, 0.402, 0.337], 0.121),
    (3,  93, [0.466, 0.311, 0.432, 0.383, 0.428], 0.155),
    (4, 112, [0.254, 0.439, 0.155, 0.439, 0.280], 0.284),   # L2'nin teşhis ettiği tohum
    (5,  96, [0.436, 0.398, 0.420, 0.371, 0.417], 0.064),   # arenanın EN KARARLI tohumu
    (6, 115, [0.171, 0.314, 0.390, 0.280, 0.311], 0.220),
    (7, 106, [0.417, 0.417, 0.394, 0.455, 0.470], 0.076),
    (8,  83, [0.364, 0.398, 0.398, 0.432, 0.394], 0.068),
    (9, 102, [0.307, 0.348, 0.451, 0.428, 0.394], 0.144),
    (10, 86, [0.428, 0.352, 0.356, 0.303, 0.386], 0.125),
    (11, 99, [0.390, 0.439, 0.333, 0.352, 0.379], 0.106),
]
BLOCK_SPREAD_MEDIAN = 0.123      # block_sens.log: "medyan = 0.123"
BLOCK_SPREAD_RANGE = (0.064, 0.284)

# ══════════════════════════════════════════════════ F3 · VAKA SERİSİ ZAMAN ÇİZELGESİ
# Kaynak: docs/METODOLOJI_KATALOG.md §1–§14 + docs/RETRACTIONS.json + git geçmişi.
# ⚠ Tarih = geri çekmenin/daraltmanın DOKÜMANA girdiği gün (commit tarihi), hatanın
#   yapıldığı gün değil. Sınıf renkleri `make_figures_methodology.CLASS_COLOR`'dan.
# (gün, tur, kısa ad, hata sınıfı, ölçülen sapma metni)
CASES = [
    ("07-25", "F0",     "C3/DVS bütçesi",       "butce",       "2.03× / 3.0× gradyan adımı"),
    ("07-25", "F1.3",   "C1 zamansal görev",    "samanadam",   "lineer okuyucu 1.000"),
    ("07-25", "F1.2",   "SHD 0.774",            "secim",       "+0.035 iyimser yanlılık"),
    ("07-26", "H2→I1",  "Senaryo A (plato)",    "butce",       "~%8 bütçe → Δ'nın ~0.08'i"),
    ("07-27", "K1",     "init ölçeği ↔ havuz",  "asimetri",    "%22,5 init farkı"),
    ("07-27", "K2",     "'BPTT'siz ssm2'",      "etiket",      "nitel; 3 dosyada kalıntı"),
    ("07-27", "L1→L3",  "I1 manşeti",           "aykiri",      "tek tohum işareti çeviriyor"),
    ("07-27", "M1/M2",  "ölçüm çözünürlüğü",    "cozunurluk",  "σ_konfig/σ_tohum = 1.71×"),
    ("07-27", "N1",     "geri çekme kalıntısı", "yayilma",     "4 canlı kalıntı"),
    ("07-28", "O2",     "dozaj-yanıt varsayımı", "dozaj",      "6 noktada monoton DEĞİL"),
    ("07-28", "P1",     "H1b sinyal onarımı",   "ablasyon",    "4,1× bütçe, fayda null"),
    ("07-28", "P2",     "self-sizing kararı",   "karar",       "karar katkısı +0.005 null"),
    ("07-28", "P3",     "'ön-kayıtlı' ifadesi", "surec",       "artefakt aynı commit'te"),
    ("07-28", "S2",     "fazla-hedge'leme",     "hedge",       "eşleşmiş ↔ eşleşmemiş karışması"),
]
CLASS_LABEL = {
    "butce":      "eşleşmemiş bütçe",
    "samanadam":  "saman-adam baseline",
    "secim":      "seçim sızıntısı",
    "etiket":     "yanlış mekanizma etiketi",
    "asimetri":   "gizli protokol asimetrisi",
    "aykiri":     "aykırı-tohum duyarlılığı",
    "cozunurluk": "ölçüm çözünürlüğü",
    "yayilma":    "düzeltmenin yayılmaması",
    "dozaj":      "varsayılmış dozaj-yanıt",
    "ablasyon":   "düzeltmeyi ablate etmemek",
    "karar":      "kararı etkisinden ayırmama",
    "surec":      "doğrulanamayan süreç iddiası",
    "hedge":      "refleksif fazla-hedge'leme",
}

# ══════════════════════════════════════════════════ F4 · LOO DUYARLILIK ŞERİDİ
# Kaynak: benchmarks/k1_pool_12seed.log (n = 12, havuz eşleşmeli, sabit bütçe 44k)
# (satır, Δ, CI_lo, CI_hi, 0-dışı mı, LOO_lo, LOO_hi, çeviren tohumlar)
LOO_ROWS = [
    ("adaptive − fixed_large",           -0.043, -0.095, +0.010, False, -0.057, -0.030, [10, 11]),
    ("adaptive − fixed_prune",           -0.045, -0.097, +0.005, False, -0.060, -0.032, [10, 11]),
    ("adaptive − fixed_discovered\n(arama maliyeti)", -0.075, -0.115, -0.035, True, -0.086, -0.062, []),
    ("fixed_discovered − fixed_prune\n(tahsis kalitesi)", +0.030, -0.016, +0.076, False, +0.015, +0.041, []),
]

# ══════════════════════════════════════════════════ F5 · LİTERATÜR Δ ↔ GÜRÜLTÜ TABANI
# Kaynak: docs/LITERATUR_DELTA.md (14 iş, tam metin ar5iv üzerinden okundu).
# Manşet Δ = işin karşılaştırmalı iddiasının dayandığı sayı, EN GÜÇLÜ baseline'a karşı,
# doğruluk puanı cinsinden. Δ'sı belirtilmemiş (DEN, Maile) ve ölçeği farklı (PNN,
# transfer score) işler tabloda VAR ama bu listede YOK — LITERATUR_DELTA.md sayım kuralı.
LIT_DELTAS = [                    # (kısa ad, |manşet Δ| doğruluk puanı, null-iddia mı)
    ("Han 2015",        0.05, False),
    ("GradMax 2022",    0.50, False),
    ("DSD-SNN 2023",    0.70, False),
    ("PackNet 2018",    1.10, False),
    ("Liu 2022",        2.00, False),
    ("CPG 2019",        2.10, False),
    ("Zhu&Gupta 2017",  4.00, False),
    ("SAFA-SNN 2026",   4.01, False),
    ("Mirzadeh 2022",   9.60, False),
    ("Liu 2019",        0.20, True),      # manşeti bir DENKLİK iddiası
    ("Frankle 2020",    0.00, True),      # manşeti bir DENKLİK iddiası
]
LIT_MEDIAN_POS = 2.0             # pozitif-iddia işleri (n = 9)
LIT_MEDIAN_ALL = 1.1             # null-iddialar dahil (n = 11)
LIT_IQR_POS = (0.70, 4.00)
# Bu deponun ölçtüğü büyüklükler (doğruluk PUANI cinsinden, ×100)
OUR_NOISE_FLOOR = 12.3           # M1 tohum-içi yayılım medyanı (block_sens.log)
OUR_NOISE_MIN = 6.4              # arenanın EN KARARLI tohumu (tohum 5)
OUR_DECISION = 5.0               # karar istatistiklerimizin mertebesi
BLALOCK_QUOTE = 1.0              # "much less than 1%" — Blalock 2020, 81 makale
# Raporlama pratiği (LITERATUR_DELTA.md özet tablosu, n = 14)
PRACTICE = [                     # (kalem, var, kısmi, yok)
    ("tohum sayısı yazıyor",        10, 0, 4),
    ("varyans (sd/CI)",              6, 5, 3),
    ("bütçe eşitlediğini yazıyor",   3, 0, 11),
    ("havuz muhasebesi",             0, 0, 14),
    ("σ_konfig vs σ_tohum",          0, 0, 14),
]

# ══════════════════════════════════════════════════ F6 · BÜTÇE CONFOUND'UNUN ANATOMİSİ
# Kaynak: benchmarks/safa_6seed.log (satır 6: eski +0.171; satır 40: eşleşmiş +0.016)
#         docs/METODOLOJI_KATALOG.md §1 (2.03× / 3.0× gradyan adımı)
SAFA_UNMATCHED = 0.171           # bütçe-eşleşmemiş protokolde ölçülen Δ (GERİ ÇEKİLDİ)
SAFA_MATCHED = 0.016             # eşleşmiş protokol, 6 tohum
SAFA_MATCHED_CI = (-0.032, 0.076)
BUDGET_RATIOS = [                # (arena, adaptive/fixed gradyan adımı oranı)
    ("C3 sentetik\n(run_openended)", 2.03),
    ("DVS128 class-IL\n(run_dvs_moat)", 3.00),
]
BUDGET_AFTER = 1.004             # düzeltmeden sonraki yayılım (dvs_moat_matched.log)
