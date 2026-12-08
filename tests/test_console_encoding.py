"""Konsol kodlama kapısı — cp1254 çökmelerinin geri gelmesini engeller.

BULUNAN HATA (engineering trap #7). Türkçe Windows konsolu cp1254'tür.
`→ ✓ ✗ ≈ ≥ ≤ Δ σ μ ⚠` gibi karakterler bu kod sayfasında TANIMSIZDIR; onları
`print()` eden bir script çıplak koşumda `UnicodeEncodeError` ile ÇÖKER.

NEDEN CI BUNU YAKALAMIYORDU: GitHub runner'ları Linux ve varsayılan kodlama
UTF-8; ayrıca bazı adımlarda `PYTHONIOENCODING=utf-8` set ediliyor. Yani kapı
"yeşil" görünürken geliştiricinin makinesinde koşmuyordu.

BU HATA 2026-07-25 OTURUMUNDA FİİLEN ALTI ÖLÇÜMÜ ÇÖKERTTİ:
  energy.py (A3) · run_temporal.py (A4) · eprop.py --ablation (B4) ·
  nowa_env.py · continual.py · merge.py
İkisi (energy, run_temporal) tüm sayıları hesapladıktan SONRA, özet satırını
basarken çöktü — yani saatlerce süren koşum boşa gitti.

ÇÖZÜM: `benchmarks/_console_utf8.py` import etmek (ya da kök modüllerde
core.py'deki inline reconfigure). Bu test, çalıştırılabilir her script'in
korumalı olmasını zorunlu kılar.
"""
import io
import os
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Guard'ı iki biçimden biriyle sağlayanlar geçerli sayılır:
#   1. `import _console_utf8`            (benchmarks/ altındakiler)
#   2. inline `sys.stdout.reconfigure`   (kök modüller — core.py'nin deseni)
GUARD_MARKERS = ("_console_utf8", "_reconf", "reconfigure(encoding")


def _cp1254_offenders(text):
    """print() satırlarında cp1254'e kodlanamayan karakterler."""
    bad = set()
    for line in text.splitlines():
        if "print(" not in line:
            continue
        for ch in line:
            try:
                ch.encode("cp1254")
            except UnicodeEncodeError:
                bad.add(ch)
    return bad


def _runnable_scripts():
    out = []
    for sub in (".", "benchmarks", "demos"):
        d = ROOT / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.py") if sub != "." else d.glob("*.py")):
            if "__pycache__" in str(p):
                continue
            out.append(p)
    return out


@pytest.mark.parametrize("path", _runnable_scripts(),
                         ids=lambda p: os.path.relpath(p, ROOT).replace("\\", "/"))
def test_calistirilabilir_script_konsol_guardli(path):
    """`__main__` bloğu olan ve cp1254-dışı karakter basan her script korumalı olmalı."""
    src = io.open(path, encoding="utf-8").read()
    if "__main__" not in src:
        pytest.skip("çalıştırılabilir değil (modül)")
    bad = _cp1254_offenders(src)
    if not bad:
        pytest.skip("cp1254-dışı karakter basmıyor")
    assert any(m in src for m in GUARD_MARKERS), (
        f"{os.path.relpath(path, ROOT)} şu karakterleri print ediyor: {''.join(sorted(bad))}\n"
        f"Bunlar cp1254'te tanımsız → Türkçe Windows konsolunda UnicodeEncodeError.\n"
        f"Düzeltme: import bloğuna `import _console_utf8  # noqa: F401` ekleyin "
        f"(kök modüllerde core.py'deki inline reconfigure guard'ını kullanın).")


def test_guard_modulu_gercekten_utf8e_ceviriyor():
    """`_console_utf8` yalnız var olmakla kalmayıp işini yapmalı — yoksa yukarıdaki
    testler bir şey ölçmeyen 'dosyada şu string geçiyor mu' kontrolüne dönerdi."""
    import subprocess
    import sys
    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "import _console_utf8;"
        "print(sys.stdout.encoding.lower())" % str(ROOT / "benchmarks")
    )
    env = dict(os.environ)
    env.pop("PYTHONIOENCODING", None)      # guard'ın kendi başına çalıştığını gör
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, f"guard import edilemedi: {r.stderr[-400:]}"
    assert "utf-8" in r.stdout.lower(), (
        f"guard sonrası stdout kodlaması '{r.stdout.strip()}' — utf-8 bekleniyordu.")
