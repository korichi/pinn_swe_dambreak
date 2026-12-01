"""Quick test for pinn-swe-dambreak.

Runs in well under a minute on one CPU core and needs no training and no GPU.
It checks the three things the rest of the repository rests on:

  1. the HLL finite-volume solver reproduces the exact Stoker solution of the
     ideal dam break, in depth, in velocity and in shock speed;
  2. the solver conserves mass to the tolerance claimed in the paper;
  3. the benchmark records load and have the expected shape.

Run it from the repository root:

    python quicktest.py

It prints one line per check and exits with status 0 if every check passes.
"""

import sys
import numpy as np

import swe_core as sc

TOL = {"h_rmse": 0.15, "u_rmse": 0.25, "shock": 0.02, "mass": 0.005}
failures = []


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}]  {name:<34} {detail}")
    if not ok:
        failures.append(name)


print("pinn-swe-dambreak quick test")
print()
print("1. HLL finite volume against the exact Stoker solution, ideal dam break")

T_END, N = 10.0, 2000
x_edges = np.linspace(0.0, 200.0, N + 1)
res = sc.fv_solve(
    x_edges,
    bed=lambda xc: np.zeros_like(xc),
    initial_depth=lambda xc: np.where(xc < 100.0, 10.0, 5.0),
    t_end=T_END,
    bc=("open", "open"),
    out_times=(T_END,),
)
x, snaps, mass = res["x"], res["snapshots"], res["mass"]
cpu, steps = res["cpu_s"], res["n_steps"]
h, u = snaps[T_END]
he, ue = sc.exact_dam_break(x, T_END)

h_rmse = float(np.sqrt(np.mean((h - he) ** 2)))
u_rmse = float(np.sqrt(np.mean((u - ue) ** 2)))
check("depth RMSE (m)", h_rmse < TOL["h_rmse"], f"{h_rmse:.4f} < {TOL['h_rmse']}")
check("velocity RMSE (m/s)", u_rmse < TOL["u_rmse"], f"{u_rmse:.4f} < {TOL['u_rmse']}")

_, _, s_exact = sc.star_state()
s_num = (x[np.where(h > 5.0 + 1e-3)[0][-1]] - 100.0) / T_END
err = abs(s_num - s_exact) / s_exact
check("shock speed, relative error", err < TOL["shock"],
      f"{s_num:.3f} vs {s_exact:.3f} m/s, {100 * err:.2f} %")

print()
print("2. Mass conservation")
t_m, M, out = mass
drift = float(np.max(np.abs(M + out - (M[0] + out[0]))) / M[0])
check("mass budget drift", drift < TOL["mass"], f"{100 * drift:.4f} % < {100 * TOL['mass']} %")

print()
print("3. Benchmark records")
for name, expected in (("bump_wet2", 6), ("bump_dry", 7), ("partial_dambreak", 10)):
    try:
        rec = sc.load_long_csv(sc.DATA_DIR / f"{name}.csv")
        check(f"{name}.csv", len(rec) == expected, f"{len(rec)} gauges, expected {expected}")
    except Exception as exc:                                   # noqa: BLE001
        check(f"{name}.csv", False, f"could not be read: {exc}")

try:
    t_c, probes = sc.load_wide_csv(sc.DATA_DIR / "constriction.csv")
    ok = sorted(probes) == ["S1", "S2", "S3", "S4"] and t_c[-1] >= 10.0
    check("constriction.csv", ok, f"{len(probes)} probes over {t_c[0]:.0f} to {t_c[-1]:.0f} s")
except Exception as exc:                                       # noqa: BLE001
    check("constriction.csv", False, f"could not be read: {exc}")

print()
print(f"solver: {steps} time steps in {cpu:.2f} s on one core")
if failures:
    print(f"\nFAILED: {', '.join(failures)}")
    sys.exit(1)
print("\nAll checks passed.")
