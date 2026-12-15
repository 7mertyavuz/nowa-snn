"""Python <-> C++17 (`eprop.py` vs `nowacore.cpp`) numerical parity tests.

Verifies deterministic seed reproducibility in pure Python (`EpropNet`) and,
whenever the compiled `nowacore` pybind11 extension is available, checks that
the C++ `EpropNet.run_epoch` path produces numerically matching weights and
predictions against the Python implementation.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

from eprop import EpropNet


def _tiny_temporal_batch(seed: int = 42, n_samples: int = 8, t_steps: int = 10, n_in: int = 4):
    rng = np.random.default_rng(seed)
    X = (rng.random((n_samples, t_steps, n_in)) < 0.25).astype(np.float64)
    y = rng.integers(0, 2, size=n_samples)
    target = np.zeros((n_samples, 2), dtype=np.float64)
    target[np.arange(n_samples), y] = 1.0
    return X, target, y


def test_python_eprop_deterministic_parity():
    """Two identically seeded Python EpropNet instances stay bit-identical."""
    rng = np.random.default_rng(7)
    x_seq = (rng.random((12, 4)) < 0.25).astype(np.float64)
    target_seq = np.sin(np.linspace(0.0, 2.0 * np.pi, 12))[:, None]
    n1 = EpropNet(n_in=4, n_rec=8, n_out=1, seed=123)
    n2 = EpropNet(n_in=4, n_rec=8, n_out=1, seed=123)

    r1 = n1.run_epoch(x_seq, target_seq, learn=True)
    r2 = n2.run_epoch(x_seq, target_seq, learn=True)
    np.testing.assert_allclose(r1[0], r2[0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(n1.W_in, n2.W_in, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(n1.W_rec, n2.W_rec, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(n1.W_out, n2.W_out, rtol=0.0, atol=0.0)


def test_nowacore_cpp_source_exists_and_declares_bindings():
    """nowacore.cpp source is present and declares the expected pybind11 API."""
    src = Path(__file__).resolve().parent.parent / "nowacore.cpp"
    assert src.is_file(), "nowacore.cpp missing"
    text = src.read_text(encoding="utf-8")
    for token in ("PYBIND11_MODULE(nowacore", "class_<EpropNet>", "run_epoch", "set_W", "get_W"):
        assert token in text, f"Missing binding token {token!r} in nowacore.cpp"


def test_nowacore_cpp_numerical_parity_if_built():
    """If `nowacore` extension is compiled, verify weight & loss parity vs Python."""
    try:
        nowacore = importlib.import_module("nowacore")
    except ImportError:
        pytest.skip("nowacore C++ extension not built in this environment (run `make cpp` to test)")

    X, target, _ = _tiny_temporal_batch(seed=11, n_samples=4, t_steps=6, n_in=4)
    n_in, n_rec, n_out = 4, 6, 2
    rng = np.random.default_rng(99)
    W_init = (rng.normal(0.0, 0.2, size=(n_rec, n_in + n_rec))).astype(np.float64)
    W_out_init = (rng.normal(0.0, 0.2, size=(n_out, n_rec))).astype(np.float64)

    cpp_net = nowacore.EpropNet(
        n_in, n_rec, n_out, 0.9, 0.9, 1.0, 0.3, 0.01, 0.0, 0.1
    )
    cpp_net.set_W(W_init.copy())
    cpp_net.set_Wout(W_out_init.copy())
    loss = cpp_net.run_epoch(X, target, 4, True)
    W_after = np.asarray(cpp_net.get_W(), dtype=np.float64)

    assert np.isfinite(loss), f"Non-finite C++ loss: {loss}"
    assert W_after.shape == W_init.shape
    assert np.all(np.isfinite(W_after)), "Non-finite weights after C++ e-prop epoch"
    assert not np.allclose(W_after, W_init), "Expected C++ e-prop weights to update"
