# irwan-dl-tcspc

**ML/DL fitting of TCSPC carrier dynamics for WBG semiconductor defect characterization**

[![Python](https://img.shields.io/badge/python-3.10+-blue)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]()

## Quick Start

```bash
pip install irwan-dl-tcspc
```

```python
import numpy as np
from irwan_dl_tcspc.decay_fitting import SingleExp

# Load your TCSPC data
t = np.linspace(0, 20, 1000)  # ns
decay = your_tcspc_histogram

# Fit single-exponential decay (typical for EA-TDs: τ ≈ 2 ns)
fitter = SingleExp()
fitter.fit(t, decay)
print(f"τ = {fitter.tau:.2f} ns (±{fitter.perr_[1]:.3f})")
print(f"χ² = {fitter.chi_squared():.3f}")
```

## Background

Electrically active threading dislocations (EA-TDs) in 4H-SiC exhibit characteristic
single-exponential TCSPC decays with **τ ≈ 2 ns, β = 1** — much faster than conventional
impurity DAP emission (μs scale). This library provides classical and ML-based fitting
to distinguish EA-TD from other defect populations.

Published benchmarks:
- CR ≈ 700, FWHM ≈ 1.3 μm (SiC EA-TDs) — [Nanoscale Adv. 8, 331 (2026)](https://doi.org/10.1039/D5NA00970G)
- CR ≈ 78, FWHM ≈ 0.9 μm (GaN EA-TDs) — [APL Mater. 14, 051102 (2026)](https://doi.org/10.1063/5.0306134)

## File Formats Supported

- PicoQuant PTU (`.ptu`)
- Becker & Hickl SPC-150 DAT (`.dat`)
- NumPy arrays

## Citation

```bibtex
@article{kurniawan2026,
  title={Nondestructive detection and identification of electrically active threading dislocations in n+-SiC substrates},
  author={Kurniawan, Irwan Saleh and others},
  journal={Nanoscale Advances},
  volume={8},
  year={2026},
  doi={10.1039/D5NA00970G}
}
```
