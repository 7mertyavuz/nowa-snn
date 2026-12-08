"""Shell-bağımsız CLI sözleşmesi kapısı (G1, 2026-07-25).

NEDEN. DVS moat komut örnekleri bash env-var sözdizimiydi (`VAR=deger python x.py`);
PowerShell'de bu YOK. `moat_cli` CLI argümanı ekliyor ve argüman env-var'ı EZİYOR.
Bu testin çivilediği SÖZLEŞME:
  1. CLI argümanı env-var'ı EZER (öncelik: CLI > env > varsayılan).
  2. Argüman VERİLMEZSE env-var korunur (verilmeyen argüman env'i sıfırlamaz).
  3. Pozisyonel tohumlar (`0 1 2 3`) flag DEĞERLERİNDEN (`--grow-cap 128`) ayrılır —
     eski `[s for s in argv if s.isdigit()]` bug'ı geri gelemez.
  4. Tablodaki her flag doğru env-var'a eşlenir.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

import moat_cli  # noqa: E402


def _parse(argv):
    """Multiseed'in parser'ının aynısı: pozisyonel seeds + tüm moat flag'leri."""
    p = argparse.ArgumentParser()
    p.add_argument("seeds", nargs="*", type=int)
    moat_cli.add_moat_args(p)
    return p.parse_args(argv)


def test_cli_overrides_env(monkeypatch):
    # Sözleşme 1: CLI, mevcut env-var'ı EZER.
    monkeypatch.setenv("NOWA_THR", "0.9")
    moat_cli.apply_env(_parse(["--thr", "0.5"]))
    assert os.environ["NOWA_THR"] == "0.5"


def test_env_preserved_without_cli(monkeypatch):
    # Sözleşme 2: argüman verilmeyince env DOKUNULMAZ.
    monkeypatch.setenv("NOWA_MODEL", "ssm2")
    moat_cli.apply_env(_parse([]))          # --model verilmedi
    assert os.environ["NOWA_MODEL"] == "ssm2"


def test_default_used_when_neither(monkeypatch):
    # Sözleşme 3: ne CLI ne env → apply_env env'e YAZMAZ (varsayılan çağıranda kalır).
    monkeypatch.delenv("NOWA_GROW_MODE", raising=False)
    moat_cli.apply_env(_parse([]))
    assert "NOWA_GROW_MODE" not in os.environ


def test_seeds_not_confused_with_flag_values():
    # Sözleşme 4a: `--grow-cap 128` bir TOHUM değildir.
    args = _parse(["--grow-cap", "128"])
    assert args.seeds == []
    assert args.grow_cap == 128


def test_seeds_positional_preserved():
    # Sözleşme 4b: `0 1 2 ...` tohum listesi olarak korunur, flag'lerle karışmaz.
    args = _parse(["0", "1", "2", "--model", "ssm2"])
    assert args.seeds == [0, 1, 2]
    assert args.model == "ssm2"


def test_all_flags_map_to_env(monkeypatch):
    # Sözleşme 5: her flag doğru env-var'a gider.
    envs = ["NOWA_GROW_MODE", "NOWA_MODEL", "NOWA_THR", "DVS_DIR", "NOWA_GPU",
            "NOWA_GROW_CAP", "NOWA_PLATEAU_GAIN", "NOWA_PLATEAU_PATIENCE", "NOWA_GROW_PASSES",
            "NOWA_GROW_SMOOTH", "NOWA_FIXED_BUDGET", "MOAT_EP"]
    for e in envs:
        monkeypatch.delenv(e, raising=False)
    moat_cli.apply_env(_parse([
        "--grow-mode", "plateau", "--model", "ssm2", "--thr", "0.5",
        "--dvs-dir", "C:/dvsdata", "--gpu", "1", "--grow-cap", "64",
        "--plateau-gain", "0.03", "--plateau-patience", "3", "--grow-passes", "5",
        "--grow-smooth", "0.6", "--fixed-budget", "44000", "--epochs", "12"]))
    assert os.environ["NOWA_GROW_MODE"] == "plateau"
    assert os.environ["NOWA_MODEL"] == "ssm2"
    assert os.environ["NOWA_THR"] == "0.5"
    assert os.environ["DVS_DIR"] == "C:/dvsdata"
    assert os.environ["NOWA_GPU"] == "1"
    assert os.environ["NOWA_GROW_CAP"] == "64"
    assert os.environ["NOWA_PLATEAU_GAIN"] == "0.03"
    assert os.environ["NOWA_PLATEAU_PATIENCE"] == "3"
    assert os.environ["NOWA_GROW_PASSES"] == "5"
    assert os.environ["NOWA_GROW_SMOOTH"] == "0.6"
    assert os.environ["NOWA_FIXED_BUDGET"] == "44000"
    assert os.environ["MOAT_EP"] == "12"
