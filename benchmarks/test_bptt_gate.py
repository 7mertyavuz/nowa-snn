"""
test_bptt_gate — E4b: "BPTT-yok kapısı" regresyon testi (AST taraması, çalıştırma gerektirmez).

NOW-A'in yerel-kural öğrenicileri (eprop.py, alif_eprop.py, snn_scaled.py, region_snn.py) hiçbir
otomatik-türev çatısına (torch/jax/tensorflow) BAĞIMLI DEĞİLDİR ve hiçbir yerde bir framework'ün
`.backward()` metodunu ÇAĞIRMAZ — kendi elle-türetilmiş (e-prop) güncellemelerini kullanırlar
(bkz `docs/locality_claim.md 2`). Bu test o değişmezi kilitler: gelecekte biri "kolaylık olsun"
diye bu dosyalardan birine torch-tabanlı otomatik-türev sokarsa (gerçek BPTT sızıntısı) burada
KIRMIZI yanar.

SSM modülleri (`ssm_core.py`, `spiking_ssm2.py`, `spiking_ssm.py`, `dvs_encode.py`,
`learnable_delays.py`) BİLİNÇLİ olarak zamanda-global (kesin, elle-türetilmiş) bir adjoint kullanır
(paralel/sıralı tarama, `ssm_bridge.md 3`) — bu dosyalar KAPSAM DIŞI tutulur (allowlist); bu kural
onlara UYGULANMAZ, çünkü onların iddiası zaten "yerel" değil "kararlı-global"dır.

Not: `PatchEmbed.backward()` / `DelayLayer.backward()` gibi elle-yazılmış (torch'suz) metod adları
`.backward()` diye ÇAĞRILIR (dvs_encode.py, learnable_delays.py) ama bunlar SSM front-end'leri,
yerel-kural listesinde DEĞİL → bu testin kapsamı dışında, ayrıca hiçbiri autograd değildir.

Çalıştır: python test_bptt_gate.py
"""
import ast
import os
import sys

import _console_utf8  # noqa: F401  (import-yan-etkisi: Windows utf-8 konsol)

_HERE = os.path.dirname(os.path.abspath(__file__))

# yerel-kural modülleri: zamanda-anlık/iz-tabanlı, framework-autograd YASAK
LOCAL_RULE_FILES = ["eprop.py", "alif_eprop.py", "snn_scaled.py", "region_snn.py"]
# bilinçli-global SSM modülleri: bu kuralın DIŞINDA (allowlist, dokümantasyon amaçlı)
SSM_ALLOWLIST = ["ssm_core.py", "spiking_ssm2.py", "spiking_ssm.py", "dvs_encode.py",
                 "learnable_delays.py", "region_ssm.py"]
AUTODIFF_FRAMEWORKS = ("torch", "jax", "tensorflow", "autograd")

_FAILS = []


def _check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    if not cond:
        _FAILS.append(name)
    print(f"  [{tag}] {name}{('  — ' + detail) if detail else ''}", flush=True)


def _find_file(fname):
    """Repo-genelinde ara (bazı dosyalar repo kökünde, bazıları benchmarks/ altında)."""
    for base in (_HERE, os.path.join(_HERE, "..")):
        p = os.path.join(base, fname)
        if os.path.exists(p):
            return p
    return None


def _scan_file(path):
    """Döndürür: (backward_çağrıları, autodiff_importları) — her biri liste[str] (satır:detay)."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src, filename=path)
    backward_calls = []
    autodiff_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "backward":
                backward_calls.append(f"L{node.lineno}: .backward() çağrısı")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in AUTODIFF_FRAMEWORKS:
                    autodiff_imports.append(f"L{node.lineno}: import {alias.name}")
        if isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in AUTODIFF_FRAMEWORKS:
                autodiff_imports.append(f"L{node.lineno}: from {node.module} import ...")
    return backward_calls, autodiff_imports


def test_local_rule_files_have_no_bptt_leak():
    """Yerel-kural modüllerinde: .backward() çağrısı YOK, autodiff-framework import YOK."""
    for fname in LOCAL_RULE_FILES:
        path = _find_file(fname)
        _check(f"{fname} bulunuyor", path is not None, path or "bulunamadı")
        if path is None:
            continue
        backward_calls, autodiff_imports = _scan_file(path)
        _check(f"{fname}: .backward() çağrısı yok", len(backward_calls) == 0,
               "; ".join(backward_calls))
        _check(f"{fname}: torch/jax/tensorflow import yok", len(autodiff_imports) == 0,
               "; ".join(autodiff_imports))


def test_allowlist_files_exist_and_documented():
    """SSM allowlist dosyaları gerçekten var (kapsam-dışı bırakma sessizce yanlış dosyaya
    işaret etmesin) — bu kural onlara UYGULANMAZ, yalnız varlıkları doğrulanır."""
    for fname in SSM_ALLOWLIST:
        path = _find_file(fname)
        _check(f"[allowlist] {fname} bulunuyor (kurala tabi değil)", path is not None,
               path or "bulunamadı")


if __name__ == "__main__":
    print("test_bptt_gate — yerel-kural modüllerinde BPTT/autodiff sızıntısı taraması", flush=True)
    test_local_rule_files_have_no_bptt_leak()
    test_allowlist_files_exist_and_documented()
    print(("\nTÜMÜ PASS ✓" if not _FAILS else f"\nFAIL: {_FAILS}"), flush=True)
    sys.exit(1 if _FAILS else 0)
