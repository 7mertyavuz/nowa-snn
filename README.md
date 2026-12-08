# `nowa-snn`

**Dynamic-Topology Spiking Neural Networks, Zero-BPTT e-prop Learning, and Reproducibility Audit Gates**

[![CI](https://github.com/7mertyavuz/nowa-snn/actions/workflows/ci.yml/badge.svg)](https://github.com/7mertyavuz/nowa-snn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Core: NumPy Only](https://img.shields.io/badge/core-NumPy%20only-013243.svg)](requirements.txt)

> **Türkçe Özet:** `nowa-snn`, NumPy tabanlı sıfır-BPTT e-prop öğrenme (`eprop.py`, `alif_eprop.py`), çalışma zamanında büyüme/apoptoz nöron havuzu (`core.py`), yapısal sürekli öğrenme/ağırlık birleştirme (`continual.py`, `merge.py`), C++17 `pybind11` çekirdeği (`nowacore.cpp`) ve bilimsel dürüstlüğü koruyan **15 vaka** kataloğu ile **12 geri çekme / 4 daraltma** CI kapılarını bir araya getiren açık kaynak Ar-Ge sürümüdür. Tüm ayrıntılı deney ve negatif/pozitif sonuç kayıtları [BENCHMARKS.md](BENCHMARKS.md), [docs/EVIDENCE.md](docs/EVIDENCE.md) ve [docs/METODOLOJI_KATALOG.md](docs/METODOLOJI_KATALOG.md) dosyalarındadır.

---

## Companion Repositories Ecosystem

The `NOW-A` research effort is split into four clean, focused open-source repositories:

| Repository | Scope | Role |
| :--- | :--- | :--- |
| **`7mertyavuz/nowa-snn`** *(this repo)* | NumPy SNN core, e-prop/ALIF, continual learning, C++17 core, `15 cases` audit ledger | Core Research Codebase |
| [`7mertyavuz/uav-snn-hls`](https://github.com/7mertyavuz/uav-snn-hls) | Fixed-point SNN (`W8/V16/D18`), Vitis HLS C++ kernels, Kria K26 & UAV DVS suppression | Hardware / FPGA Deployment |
| [`7mertyavuz/retraction-guard`](https://github.com/7mertyavuz/retraction-guard) | Zero-dep CLI, SARIF reporter & GitHub Action for claim-residue & count consistency | Extracted Open-Science Tool |
| [`7mertyavuz/snn-hw-bench`](https://github.com/7mertyavuz/snn-hw-bench) | FPGA `DSP48E2/E1` + BRAM/URAM budget, Akida 4-bit mapping & SynOps estimator CLI | Hardware Sizing CLI |

---

## Architecture & Neurogenesis Lifecycle

```mermaid
flowchart LR
    A["Temporal / DVS Event Stream (encoder.py)"] --> B["Dynamic Neuron Pool (core.py: Grow / Apoptose)"]
    B --> C["Local Plasticity (eprop.py / alif_eprop.py)"]
    B --> D["Structural Continual Learning (continual.py / merge.py)"]
    C --> E["Equivalence & Locality Certificates (benchmarks/)"]
    D --> E
    E --> F["Scientific Integrity Gates (12 retractions, 4 narrowings, 15 cases)"]
```

| Dynamic Lifecycle | Zero-BPTT E-prop vs BPTT |
| :---: | :---: |
| ![Lifecycle](figures/diag1_lifecycle.png) | ![E-prop vs BPTT](figures/diag2_eprop_vs_bptt.png) |

| Continual Learning Moat | Event-Driven Energy |
| :---: | :---: |
| ![Continual Moat](figures/fig1_moat.png) | ![Energy Profile](figures/fig2_energy.png) |

---

## Core Modules & Native C++17 Extension

- **`core.py`:** Pure-NumPy LIF / Adaptive-LIF network backbone with runtime neuron allocation (`grow`), activity-based pruning (`apoptose`), and latency/stability self-test.
- **`eprop.py` & `alif_eprop.py`:** Two-pass eligibility-trace e-prop and Adaptive-LIF local learning rules with zero autodiff dependencies (verified by `benchmarks/test_bptt_gate.py`).
- **`encoder.py`:** Temporal latency, delta-modulation, and spike encoding utilities.
- **`continual.py` & `merge.py`:** Structural task-isolation, consolidation, and parameter-merging primitives.
- **`nowacore.cpp`:** Optional C++17 `pybind11` native accelerator ([build instructions](docs/BUILD_CPP.md)).
- **`benchmarks/`:** `110` reproducible experiment scripts spanning SHD, DVS gesture, synthetic ego-motion, OOD robustness, Loihi 2 / Akida estimates, and diagonal spiking state-space models (`spiking_ssm2.py`).

---

## Reproducible Open-Science Discipline

This repository embeds **15 documented failure cases** in [`docs/METODOLOJI_KATALOG.md`](docs/METODOLOJI_KATALOG.md) and **12 retractions / 4 narrowings** tracked canonically in [`docs/RETRACTIONS.json`](docs/RETRACTIONS.json):

1. **Preserve, don't erase:** Superseded claims remain documented inline with `~~strikethrough~~` and `[RETRACTED]` / `[NARROWED]` tags ([`tests/test_retraction_residue.py`](tests/test_retraction_residue.py)).
2. **Canonical count derivation:** Document totals are verified automatically against [`docs/RETRACTIONS.json`](docs/RETRACTIONS.json) and sequential catalog headings ([`tests/test_count_consistency.py`](tests/test_count_consistency.py)).
3. **Matched per-task budgets:** Adaptive vs. fixed-capacity comparisons enforce matched training budgets ([`tests/test_budget_matching.py`](tests/test_budget_matching.py)).
4. **Full preprints & evidence ledgers:** See [`BENCHMARKS.md`](BENCHMARKS.md), [`docs/EVIDENCE.md`](docs/EVIDENCE.md), [`docs/PREPRINT_DRAFT.md`](docs/PREPRINT_DRAFT.md), and [`docs/PREPRINT_METODOLOJI.md`](docs/PREPRINT_METODOLOJI.md).

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 1. Syntax check & full pytest verification suite (including honesty & budget gates)
python -W error::SyntaxWarning -m compileall -q benchmarks demos docs tests .
pytest tests/ -q

# 2. Run core self-tests & locality/equivalence certificates
make gates
```

## License

Released under the [MIT License](LICENSE).
