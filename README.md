# pinn-swe-dambreak

Code, benchmark records and reference solutions for the paper

> **PINNs for the shallow water equations: accuracy against a verified HLL-Finite Volume
> reference on four dam-break benchmarks**
> Khaled Korichi, Civil Engineering and Environmental Laboratory (LGCE),
> Djillali Liabes University of Sidi Bel Abbes, Algeria.

## What this code does

It solves four dam-break benchmarks twice, once with a physics-informed neural network and
once with a first-order HLL finite-volume scheme, and compares both against the laboratory
records. No measurement enters any training loss. The point of the comparison is that the
finite-volume error sets the floor below which no solution of the shallow water equations
can fall, so a network error should be read against that floor rather than against the
records alone.

The four benchmarks are the ideal one-dimensional dam break, with an exact solution; the
CADAM dam break over a triangular bump; the two-dimensional partial dam break of Fraccarollo
and Toro; and the CADAM channel with a local constriction.

## Quick test

From the repository root:

```
pip install -r requirements.txt
python quicktest.py
```

It runs in about one second on one CPU core, needs no GPU and trains nothing. It solves the
ideal dam break with the finite-volume scheme, compares depth, velocity and shock speed
against the exact Stoker solution, checks mass conservation, and reads the four benchmark
record files. It prints one line per check and exits with status 0 if all pass. Expected
output:

```
1. HLL finite volume against the exact Stoker solution, ideal dam break
  [PASS]  depth RMSE (m)                     0.0301 < 0.15
  [PASS]  velocity RMSE (m/s)                0.0383 < 0.25
  [PASS]  shock speed, relative error        9.395 vs 9.354 m/s, 0.44 %
...
All checks passed.
```

## Reproducing the paper

Open the notebooks from the repository root, in this order:

```
jupyter notebook
```

| Notebook | What it produces |
|---|---|
| `Test1_ideal_dam_break.ipynb` | Test Case 1 against the exact solution, Table 3 |
| `Test2_triangular_bump.ipynb` | Test Case 2, single network and sequential windows, Figure 3 |
| `Test2_window_length.ipynb` | the window-length curve and the three-seed study, Figure 4, Table 4 |
| `Test3_partial_dam_break.ipynb` | Test Case 3, two networks across the breach, Figure 5 |
| `Test4_channel_constriction.ipynb` | Test Case 4, Figure 6 |
| `Test4_loss_experiment.ipynb` | the loss-landscape diagnostic and the three residual norms, Figure 8, Table 7 |
| `Manuscript_figures.ipynb` | all eight figures of the paper |

Each notebook has a `RETRAIN` switch near the top. With `RETRAIN = False`, the default, it
loads the trained weights from `results/` and reproduces every figure and number in seconds.
With `RETRAIN = True` it trains from scratch; the longest case takes about 50 minutes on one
CPU core.

## Layout

Python modules and notebooks sit at the repository root, so the notebooks must be run from
there. Paths can be redirected with the environment variables `PINN_DATA_DIR` and
`PINN_OUT_DIR`.

**Reference solvers and shared code**

| File | Purpose |
|---|---|
| `swe_core.py` | one-dimensional HLL finite-volume solver, exact dam-break solutions, benchmark geometry, record readers |
| `swe_fv2d.py` | two-dimensional HLL solver with a zero-thickness internal wall, for Test Case 3 |
| `swe_fv_width.py` | variable-breadth (A, Q) solver, for Test Case 4 |
| `cases_partial.py` | geometry and gauge coordinates of the partial dam break |

**Networks**

| File | Purpose |
|---|---|
| `pinn_test2.py` | single-network training on the triangular bump |
| `pinn_test2_seq.py` | sequential time windows on the triangular bump |
| `pinn_test3.py` | two networks either side of the dam, partial dam break |
| `pinn_test4.py` | channel constriction, including the four residual norms |

**Diagnostics and plotting**

`loss_landscape_test2.py`, `loss_landscape_test4.py`, `landscape_refine_test4.py` evaluate
the training loss on states constructed in advance. `plot_*.py` and `compare_wet2.py`
produce the individual figures.

**Data**

`data/` holds the benchmark records as CSV, unaltered in value. `results/` holds the trained
weights, the finite-volume reference fields and the training logs.

## Requirements

Python 3.10 or later with the packages in `requirements.txt`. Everything is open source; no
proprietary software is used at any stage. All results in the paper were produced on a single
CPU core.

## License

MIT, see `LICENSE`.

## Citation

Korichi, K., 2026. PINNs for the shallow water equations: accuracy against a verified
HLL-Finite Volume reference on four dam-break benchmarks. Submitted to Computers &
Geosciences.
