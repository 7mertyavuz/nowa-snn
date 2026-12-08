"""
Shell-bağımsız CLI argümanları — DVS moat script'leri için (G1, 2026-07-25).

NEDEN. Depodaki tüm komut örnekleri bash sözdizimiydi (`VAR=deger python x.py`).
PowerShell'de bu sözdizimi YOK; kullanıcı üç tuzağa düştü (kanıt: `dvs_moat_acc.log`
ailesi): (1) yanlış dizinden koşum, (2) env-var'lar set EDİLMEDİĞİ için varsayılan
`model=eprop thr=0.6` ile ve boş `DVS_DIR` yüzünden ~2 GB indirmeye başlama,
(3) `Tee-Object`'in UTF-16LE log yazması (grep/insan okuyamaz).

ÇÖZÜM. Env-var'ları KORU (geriye uyum + CI) ama CLI argümanı ekle ve ARGÜMAN
ENV-VAR'I EZSİN. Böylece hiçbir shell'e özgü sözdizimi gerekmez.

ÖNCELİK: CLI argümanı > env-var > varsayılan. `tests/test_moat_cli.py` bunu çivi.

TASARIM. argparse `default=None` → "verilmedi" ayırt edilebilir. `apply_env` yalnız
VERİLEN (non-None) argümanı `os.environ`'a yazar; verilmeyen argümanın env/varsayılanı
olduğu gibi kalır. Bu modül HEAVY import'lardan ÖNCE çağrılmalı: modül-seviyesi
sabitler (`_MODEL`, `_Net`, `GROW_MODE`) ve `snn_gpu` backend seçimi (`NOWA_GPU`),
`dvs_data.DVS_DIR` import ANINDA env okur.

`--out`: script kendi logunu UTF-8 yazar → kullanıcının `Tee-Object` (UTF-16 tuzağı)
kullanmasına gerek kalmaz.
"""
import os
import sys

# (flag, env-var, argparse tipi, help). `--out` özeldir (env karşılığı yok).
_SPECS = [
    ("--grow-mode",        "NOWA_GROW_MODE",        str,   "acc|plateau (varsayılan acc)"),
    ("--model",            "NOWA_MODEL",            str,   "eprop|ssm2 (varsayılan eprop)"),
    ("--thr",              "NOWA_THR",              float, "spike eşiği (varsayılan modele göre)"),
    ("--dvs-dir",          "DVS_DIR",               str,   "DVS128 veri kökü (ör. C:/dvsdata)"),
    ("--gpu",              "NOWA_GPU",              str,   "1=cupy dene, 0=zorla numpy"),
    ("--grow-cap",         "NOWA_GROW_CAP",         int,   "büyüme tavanı (varsayılan 128)"),
    ("--plateau-gain",     "NOWA_PLATEAU_GAIN",     float, "plato min kazanç (varsayılan 0.02)"),
    ("--plateau-patience", "NOWA_PLATEAU_PATIENCE", int,   "plato sabrı (varsayılan 2)"),
    ("--grow-passes",      "NOWA_GROW_PASSES",      int,   "blok başına eğitim pass'i, H1b (varsayılan 3)"),
    ("--grow-smooth",      "NOWA_GROW_SMOOTH",      float, "büyüme sinyali EMA β, H1b (varsayılan 0.5; 0=kapalı)"),
    ("--fixed-budget",     "NOWA_FIXED_BUDGET",     int,   "I1: her yönteme sabit N gradyan adımı (0=kapalı, adaptive-referanslı)"),
    ("--epochs",           "MOAT_EP",               int,   "görev başına epoch (MOAT_EP karşılığı; varsayılan 12)"),
    # K1b: init ölçeği referansı. "pool" = ESKİ davranış (ölçek ön-tahsis havuzuna bağlı,
    # tüm geçmiş sayılar bu modda); "ref" = havuzdan bağımsız sabit referans (asimetri yok).
    ("--init-scale",       "NOWA_INIT_SCALE",       str,   "pool|ref — init ölçeği havuza mı sabit referansa mı bağlı (varsayılan pool = eski)"),
    # O2 (2026-07-27): arama takvimi — arama payını (J2: %69,8) düşürme stratejileri.
    # Yalnız KARAR OKUMASI sayısını değiştirir; bütçe/apoptoz/plato ölçütü aynı kalır.
    ("--search-strategy",  "NOWA_SEARCH_STRATEGY",  str,   "baseline|s1_coarse|s2_exp|s3_warm|s3_s1|s5_blind_matched|s5_blind_fixed — büyüme adım takvimi (varsayılan baseline = eski)"),
    ("--coarse-block",     "NOWA_COARSE_BLOCK",     int,   "s1/s3_s1 kaba adım boyutu (varsayılan 64)"),
    # P2 (2026-07-28): KÖR TAKVİM — büyüme var, karar yok (`s5_blind_*`).
    ("--blind-blocks",     "NOWA_BLIND_BLOCKS",     str,   "s5_blind_fixed: görev-başı kapasite listesi, ör. 80,112,64,48,48 (TÜM tohumlarda aynı)"),
    ("--blind-from",       "NOWA_BLIND_FROM",       str,   "s5_blind_matched: her tohumun takvimini bu JSONL'deki `discovered_blocks` kaydından al"),
    # R2 (2026-07-28): BUDAMA KRİTERİ — literatür konumlandırmasının ayıran kontrolü.
    # docs/LITERATUR_KONUM.md: kademeli takvim fikri gradual-pruning'in (Zhu & Gupta
    # 2017) bilinen pratiği; tek aday farkımız KRİTER (aktivite vs magnitüd). Eşik
    # kuralı, takvim, bütçe ve havuz DEĞİŞMEZ → tek değişken skor olur.
    ("--prune-crit",       "NOWA_PRUNE_CRIT",       str,   "act|mag|magk — apoptoz skoru: aktivite (varsayılan, tüm geçmiş sayılar), magnitüd (aynı eşik kuralı) veya magk (SAYI-eşleşmeli magnitüd: aynı kadar budar, farklı nöron seçer)"),
    # R2b: magnitüd skorunun spec ekseni — ölü (budanmış) kanalların fan-in satırları
    # sayılsın mı? İkisi de meşru (LN sıfır kanalı sabit-bias'a çevirir) → sonucun
    # spec'e dayanıklılığı ÖLÇÜLÜR (M2 protokol-bağımlılık dersi).
    ("--mag-rows",         "NOWA_MAG_ROWS",         str,   "all|live — magnitüd skorunda ölü (budanmış) kanalların satırları sayılsın mı (varsayılan all = R2 turu 1)"),
]
# seçenek kısıtlı olanlar (argparse `choices`); değer tip dönüşümü yerine str tutulur
_CHOICES = {"--grow-mode": ["acc", "plateau"], "--model": ["eprop", "ssm2"], "--gpu": ["0", "1"],
            "--init-scale": ["pool", "ref"],
            "--search-strategy": ["baseline", "s1_coarse", "s2_exp", "s3_warm", "s3_s1",
                                  "s5_blind_matched", "s5_blind_fixed"],
            "--prune-crit": ["act", "mag", "magk"],
            "--mag-rows": ["all", "live"]}

# Bayrak (değer almayan) argümanlar: verilirse env'e "1" yazılır, verilmezse env
# DOKUNULMAZ (öncelik sözleşmesi değersiz bayraklar için de aynı). L2 (2026-07-27):
# `--verbose-train` görev başına her yöntem için train/test ACC + apoptoz dağılımı
# bastırır — tohum-4 çöküşü gibi tek-koşum teşhisleri için. Değerlendirmeler
# `learn=False` olduğu için BÜTÇE-NÖTR'dür ve model RNG'sini ilerletmez (`rng` yalnız
# `grow()`'da kullanılır) → verbose koşum aynı sayıları üretir.
_FLAGS = [
    ("--verbose-train", "NOWA_VERBOSE_TRAIN",
     "görev başına her yöntem için train/test ACC + apoptoz aktivite dağılımı bas (teşhis)"),
]


def add_moat_args(p):
    """Verilen parser'a moat CLI argümanlarını ekle. `default=None` → 'verilmedi'
    ayrımını korur (böylece verilmeyen argüman env/varsayılanı ezmez)."""
    for flag, env, typ, helptext in _SPECS:
        kw = {"default": None, "help": f"{helptext} [env {env}]"}
        if flag in _CHOICES:
            kw["choices"] = _CHOICES[flag]
        else:
            kw["type"] = typ
        p.add_argument(flag, **kw)
    for flag, env, helptext in _FLAGS:
        p.add_argument(flag, action="store_true", help=f"{helptext} [env {env}=1]")
    p.add_argument("--out", default=None,
                   help="log çıktısını bu dosyaya UTF-8 yaz (Tee-Object UTF-16 tuzağını çözer)")
    return p


def apply_env(args):
    """VERİLEN (non-None) her argümanı `os.environ`'a yaz → CLI env-var'ı EZER.
    Verilmeyen argümana dokunulmaz (env/varsayılan korunur). Öncelik sözleşmesi
    (CLI > env > varsayılan) tam olarak burada uygulanır."""
    for flag, env, _typ, _help in _SPECS:
        dest = flag.lstrip("-").replace("-", "_")
        v = getattr(args, dest, None)
        if v is not None:
            os.environ[env] = str(v)
    for flag, env, _help in _FLAGS:        # değersiz bayraklar: verilirse "1", yoksa dokunma
        if getattr(args, flag.lstrip("-").replace("-", "_"), False):
            os.environ[env] = "1"
    return args


class _Tee:
    """stdout'u hem UTF-8 dosyaya hem (mümkünse) konsola yazar. Konsol cp1254
    olduğu için Türkçe/emoji `UnicodeEncodeError` verirse sessizce yut — dosya
    her zaman tam UTF-8 kalır. Böylece pipe (Tee-Object) gerekmez, UTF-16 olmaz."""

    def __init__(self, path, console):
        self.f = open(path, "w", encoding="utf-8")
        self.console = console

    def write(self, s):
        self.f.write(s)
        try:
            self.console.write(s)
        except Exception:
            pass
        return len(s)

    def flush(self):
        self.f.flush()
        try:
            self.console.flush()
        except Exception:
            pass


def install_out(path):
    """`--out` verilmişse `sys.stdout`'u UTF-8 Tee'ye çevir; döndürür: Tee (ya da
    None). Konsol pipe'ı yerine BUNU kullan → log dosyası UTF-8, grep'lenebilir."""
    if not path:
        return None
    tee = _Tee(path, sys.stdout)
    sys.stdout = tee
    return tee
