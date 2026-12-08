"""
Import-smoke: depodaki HER Python dosyası en azından derlenebilir mi + çekirdek
modüller import edilebilir mi?

Neden var: `benchmarks/` 90+ script barındırıyor ama CI bunların yalnız bir
avucunu çalıştırıyor; gerisi sessizce çürüyebiliyor. Nitekim bir marka-geçişi
find/replace'i üç benchmark dosyasına geçersiz identifier (`NOW-A`, tire =
çıkarma operatörü) yazmış ve dosyalar SyntaxError ile hiç çalışmaz hale gelmişti
— hiçbir kapı bunu yakalamadı. Bu test o boşluğu kapatır.

İki seviye:
  1) DERLEME (tüm dosyalar, ucuz)  — sözdizimi/girinti hatası yok.
  2) IMPORT  (yalnız ağır bağımlılığı olmayan çekirdek modüller) — modül
     seviyesindeki kod (sabitler, env okuma, sys.path bootstrap) patlamıyor.

Bilinçli olarak import EDİLMEZ: veri indiren, GPU/cupy isteyen, ağır eğitim
başlatan ya da opsiyonel üçüncü-parti (torch/tonic/akida) isteyen script'ler.
Onlar için derleme kapısı yeterli.
"""
import os
import py_compile
import subprocess
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SKIP_DIRS = {".git", "__pycache__", ".ruff_cache", "data", "figures", "node_modules", ".venv"}


def _all_py_files():
    """Depodaki tüm .py dosyaları (veri/cache dizinleri hariç), köke göre yol."""
    out = []
    for dirpath, dirnames, filenames in os.walk(_ROOT):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fn in filenames:
            if fn.endswith(".py"):
                out.append(os.path.relpath(os.path.join(dirpath, fn), _ROOT))
    return sorted(out)


# --- 1) DERLEME: her dosya sözdizimsel olarak geçerli -----------------------
def test_repo_not_empty():
    """Toplayıcı gerçekten dosya buluyor mu (testin kendisi sessizce boşa düşmesin)."""
    files = _all_py_files()
    assert len(files) > 50, f"beklenenden az .py bulundu ({len(files)}) — toplayıcı bozuk olabilir"


def test_every_python_file_compiles():
    """TÜM .py dosyaları derlenmeli. Sözdizimi hatası = anında kırmızı."""
    broken = []
    for rel in _all_py_files():
        try:
            py_compile.compile(os.path.join(_ROOT, rel), doraise=True, quiet=1)
        except py_compile.PyCompileError as exc:
            broken.append(f"{rel}: {exc.msg.strip().splitlines()[-1]}")
    assert not broken, "derlenmeyen dosya(lar):\n  " + "\n  ".join(broken)


def test_no_hyphenated_identifier_regression():
    """`NOW-A = ...` gibi tire içeren identifier bir daha sızmasın (regresyon kapısı).

    Marka find/replace'i tam olarak bunu yapmıştı; derleme testi de yakalar ama
    bu test hatayı ADIYLA raporlar, teşhis süresini kısaltır.
    """
    import re
    pat = re.compile(r"^\s*[A-Za-z_][\w]*-[A-Za-z_][\w]*\s*=(?!=)", re.M)
    hits = []
    for rel in _all_py_files():
        with open(os.path.join(_ROOT, rel), encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh, 1):
                if pat.match(line):
                    hits.append(f"{rel}:{i}: {line.strip()}")
    assert not hits, "tire içeren (geçersiz) identifier atamaları:\n  " + "\n  ".join(hits)


# --- 2) IMPORT: çekirdek modüller yan etkisiz import edilebiliyor -----------
# Ağır bağımlılık (cupy/torch/tonic) ya da veri indirme İSTEMEYEN modüller.
CORE_MODULES = ["core", "eprop", "encoder", "merge", "continual", "alif_eprop", "nowa_env"]


@pytest.mark.parametrize("modname", CORE_MODULES)
def test_core_module_imports(modname):
    """Her çekirdek modül ayrı bir yorumlayıcıda import edilebilmeli.

    Ayrı süreç: modül seviyesindeki yan etkiler (env okuma, sys.path bootstrap,
    stdout reconfigure) birbirini maskelemesin ve test süreci kirlenmesin.
    """
    res = subprocess.run(
        [sys.executable, "-c", f"import {modname}"],
        cwd=_ROOT, capture_output=True, text=True, timeout=120,
        env={**os.environ, "MPLBACKEND": "Agg", "NOWA_GPU": "0"},
    )
    assert res.returncode == 0, f"`import {modname}` başarısız:\n{res.stderr[-1500:]}"


def test_nowa_env_bridges_legacy_names():
    """Eski `XWX_*` adı, `NOWA_*` tanımlı değilken köprüden geçmeli (uyumluluk)."""
    res = subprocess.run(
        [sys.executable, "-c",
         "import os, nowa_env; print(os.environ.get('NOWA_SMOKE_VAR'))"],
        cwd=_ROOT, capture_output=True, text=True, timeout=60,
        env={**os.environ, "XWX_SMOKE_VAR": "42", "NOWA_GPU": "0"},
    )
    assert res.returncode == 0, res.stderr[-800:]
    assert res.stdout.strip() == "42", f"köprü çalışmadı, çıktı: {res.stdout!r}"


def test_nowa_env_new_name_wins():
    """Yeni ad her zaman öncelikli — eski ad onu EZMEMELİ."""
    res = subprocess.run(
        [sys.executable, "-c",
         "import os, nowa_env; print(os.environ.get('NOWA_SMOKE_VAR'))"],
        cwd=_ROOT, capture_output=True, text=True, timeout=60,
        env={**os.environ, "XWX_SMOKE_VAR": "eski", "NOWA_SMOKE_VAR": "yeni",
             "NOWA_GPU": "0"},
    )
    assert res.returncode == 0, res.stderr[-800:]
    assert res.stdout.strip() == "yeni"
