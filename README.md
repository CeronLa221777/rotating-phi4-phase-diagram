# Finite-Size Effects on Symmetry Restoration in a Rotating Scalar System

[![arXiv](https://img.shields.io/badge/arXiv-2609.34038-b31b1b.svg)](https://arxiv.org/abs/2609.34038)
[![DOI](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2609.34038-blue.svg)](https://doi.org/10.48550/arXiv.2609.34038)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=c%2B%2B&logoColor=white)](https://isocpp.org/)
[![OpenMP](https://img.shields.io/badge/Parallel-OpenMP-2E8B57.svg)](https://www.openmp.org/)

Numerical simulation and visualization suite accompanying the research paper:

> **Finite-Size Effects on Symmetry Restoration in a Rotating Scalar System with Spatially Dependent Thermal Self-Energy**  
> Jorge David Castaño-Yepes and Larry A. Cerón-Suárez  
> [arXiv:2609.34038 [hep-ph]](https://arxiv.org/abs/2609.34038)

---

## Overview

We investigate $\mathbb{Z}_2$ symmetry restoration in a real $\lambda\phi^4$ theory confined to a finite cylindrical region of radius $R$ undergoing rigid rotation with angular velocity $\Omega$ (subject to the causality constraint $\Omega R < 1$). Imposing Dirichlet boundary conditions at $r = R$ produces a discrete Fourier–Bessel transverse spectrum and an explicit radial dependence in the fluctuation propagator.

Using the background-field method in the high-temperature expansion (HTE), the code computes the spatially resolved one-loop effective potential and incorporates the position-dependent thermal self-energy $\Sigma(r)$ via spectral ring resummation. From the resulting volume-averaged effective potential $\bar{V}_{\mathrm{eff}}(\phi; T, \Omega, R)$, the engine determines the symmetry-restoration critical temperature $T_c(\Omega, R)$ and examines both finite-size modifications and the emergence of boundary-velocity ($\Omega R$) scaling across different transverse radii.

---

## Features

- **Spectral Fourier–Bessel Basis:** Computes Bessel zeros $\gamma_{l,h}$, transverse momenta $k_{\perp,l,h} = \gamma_{l,h}/R$, radial quadrature nodes/weights on $[0, R]$, and radial mode projectors.
- **Ring Resummation with Spatial Dependence:** Evaluates the position-dependent thermal self-energy $\Sigma(r)$, projects it onto the radial basis, and diagonalizes the resummed fluctuation operator via `Eigen::SelfAdjointEigenSolver`.
- **Dynamic Cutoff Convergence Engine:** Iteratively increases spectral cutoffs $(L_{\max}, H_{\max})$ until both $T_c(\Omega)$ and $V_{\mathrm{eff}}(\phi)$ satisfy target tolerances, logging runtime benchmarks and stagnation checks.
- **Production Phase Diagram & Landscape Engine:** Computes $T_c(\Omega, R)$ curves and effective potential landscapes across multiple cylinder radii ($R \in \{1.0, 2.0, 0.5, 0.25\}$) while dynamically enforcing $\Omega R < 1$.
- **Parallel Execution & Visualization:** Multi-threaded C++ simulation kernels powered by OpenMP, paired with parallelized Python post-processing scripts for convergence diagnostics, phase diagrams, and effective potential landscapes.

---

## Repository Structure

```text
.
├── Makefile                    # Build, simulation, and plotting automation
├── qft_physics.hpp             # Core data structures and physics API
├── qft_physics.cpp             # Fourier-Bessel basis, thermal self-energy, ring resummation, Tc solver
├── convergence_main.cpp        # Spectral cutoff (Lmax, Hmax) convergence driver
├── main_phase_diagram.cpp      # Production phase diagram and Veff landscape driver
├── plot_results.py             # Parallelized convergence diagnostics visualizer
├── plot_phase_diagram.py       # Parallelized Tc(Omega, R) and Omega*R scaling visualizer
└── plot_landscape.py           # Parallelized Veff(phi) landscape visualizer
```

---

## Prerequisites

### C++ Toolchain & Libraries
- **C++17 compiler** with OpenMP support (tested with `g++`)
- **Eigen 3** (expected at `/usr/include/eigen3`; adjust `INCLUDES` in `Makefile` if installed elsewhere)
- **Boost.Math** (header-only, used for cylindrical Bessel functions and zeros)

On Debian/Ubuntu systems, install all C++ dependencies via:

```bash
sudo apt update
sudo apt install build-essential libeigen3-dev libboost-math-dev
```

### Python Environment (Visualization)
- **Python 3** with standard scientific plotting packages (e.g., `numpy`, `pandas`, `matplotlib`).

---

## Build & Usage

### 1. Compile Engines

Build both `phase_diagram_engine_convergence` and `phase_diagram_engine`:

```bash
make
```

Compiled with `-O3 -march=native -fopenmp -std=c++17 -Wall`. By default, OpenMP uses all available hardware threads (`omp_get_max_threads()`). You can restrict the thread count via `OMP_NUM_THREADS`:

```bash
OMP_NUM_THREADS=8 make run_phase
```

### 2. Run Simulations

- **Spectral cutoff convergence study:**
  ```bash
  make run_conv
  ```
- **Production phase diagram and effective potential landscapes:**
  ```bash
  make run_phase
  ```

### 3. Generate Figures

Run the parallelized Python visualizers after the corresponding simulation finishes:

```bash
make plot_conv    # Convergence diagnostics (plot_results.py)
make plot_phase   # Critical temperature phase diagrams (plot_phase_diagram.py)
make plot_land    # Effective potential landscapes (plot_landscape.py)
```

### 4. Clean Build Artifacts

Remove object files and compiled binaries (preserves generated data in `resultados_QFT/`):

```bash
make clean
```

---

## Output Data Layout

All simulation outputs are written to `resultados_QFT/` (ignored by Git):

```text
resultados_QFT/
├── Dynamic_Convergence.csv          # Cutoff iteration log (Lmax, Hmax, DeltaTc, DeltaV, timings, status)
├── convergence_result.txt           # Final convergence summary
├── cutoff_used.txt                  # Production (Lmax, Hmax) values
└── R<radius>/                       # Per-radius directories (e.g., R1.00, R2.00, R0.50, R0.25)
    ├── Tc_vs_Omega.csv              # Critical temperature curve Tc(Omega)
    └── Veff_O<omega>_*.csv          # Effective potential landscapes at TcBase, 0.7*Tc, Tc, and 1.3*Tc
```

---

## Citation

If you use this code or data in your work, please cite the accompanying paper:

```bibtex
@article{CastanoYepes:2026rot,
    author        = "Casta{\~n}o-Yepes, Jorge David and Cer{\'o}n-Su{\'a}rez, Larry A.",
    title         = "{Finite-Size Effects on Symmetry Restoration in a Rotating Scalar System with Spatially Dependent Thermal Self-Energy}",
    eprint        = "2609.34038",
    archivePrefix = "arXiv",
    primaryClass  = "hep-ph",
    doi           = "10.48550/arXiv.2609.34038",
    month         = "9",
    year          = "2026"
}
```