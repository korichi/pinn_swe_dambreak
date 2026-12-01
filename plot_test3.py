"""Test 3 figures: the 2D PINN against the finite-volume reference and the gauge records."""
import csv, json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pinn_test3 as p3
from cases_partial import PARTIAL, GAUGES, GAUGES_FROM_FIGURE

ORDER = ["-5A", "-4B", "C", "O", "4", "4A", "5B", "8A", "9B", "10A"]
CONFIGS = [(6, 0.5, "6 windows of 0.5 s", "tab:blue", "-"),
           (12, 0.25, "12 windows of 0.25 s", "tab:purple", "-.")]


def load_all(t_end):
    d = np.load("results/fv_partial_ref.npz")
    exp = {}
    for row in csv.DictReader(open("data/partial_dambreak.csv")):
        exp.setdefault(row["gauge"], []).append((float(row["t_s"]), float(row["h_m"])))
    exp = {k: np.array(v) for k, v in exp.items()}
    runs = {}
    for n_win, dt, label, color, ls in CONFIGS:
        name = f"test3_dt{dt:g}x{n_win}_seed0"
        if not Path(f"results/{name}.json").exists():
            print("missing:", name); continue
        res = json.load(open(f"results/{name}.json"))
        runs[label] = (res, p3.load(name, n_win, dt), color, ls)
    return d, exp, runs


if __name__ == "__main__":
    T_END = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
    fv, exp, runs = load_all(T_END)
    tp = np.linspace(0, T_END, 200)

    # ---- gauge records
    fig, axs = plt.subplots(5, 2, figsize=(11, 11), sharex=True)
    for ax, k in zip(axs.T.ravel(), ORDER):
        gx, gy = GAUGES[k]
        m = exp[k][:, 0] <= T_END
        ax.plot(exp[k][m, 0], exp[k][m, 1], "ko", ms=4, label="measurement")
        tf, hf = fv[f"g_t_{k}"], fv[f"g_h_{k}"]
        ax.plot(tf[tf <= T_END], hf[tf <= T_END], color="tab:green", lw=1.3, label="FV HLL 2D")
        for label, (res, sol, color, ls) in runs.items():
            ax.plot(tp, sol.gauge(gx, gy, tp), ls=ls, color=color, lw=1.2, label=label)
        tag = "  (from Fig. 3)" if k in GAUGES_FROM_FIGURE else ""
        ax.set_title(f"{k}  ({gx:.2f}, {gy:.2f}) m{tag}", fontsize=9)
        ax.set_ylabel("h (m)"); ax.grid(alpha=0.3)
    for ax in axs[-1]:
        ax.set_xlabel("t (s)")
    axs[0, 0].legend(fontsize=7.5)
    fig.suptitle("Partial dam break — PINN trained without data vs 2D reference vs records")
    fig.tight_layout(); fig.savefig("results/test3_gauges.png", dpi=110); plt.close(fig)

    # ---- plan view
    times = [0.5, 1.0, 2.0, 3.0]
    times = [t for t in times if t <= T_END]
    rows = 1 + len(runs)
    fig, axs = plt.subplots(rows, len(times), figsize=(3.3 * len(times), 2.5 * rows),
                            squeeze=False)
    X, Y = np.meshgrid(fv["x"], fv["y"], indexing="ij")
    for j, t in enumerate(times):
        h = fv[f"snap_h_{t}"]
        ax = axs[0, j]
        ax.pcolormesh(fv["x"], fv["y"], np.where(h > 1e-4, h, np.nan).T, cmap="Blues",
                      vmin=0, vmax=0.6, shading="auto")
        ax.set_title(f"t = {t} s")
        if j == 0: ax.set_ylabel("FV reference\ny (m)")
        for i, (label, (res, sol, color, ls)) in enumerate(runs.items(), start=1):
            hp, _, _ = sol.at(X.ravel(), Y.ravel(), t)
            hp = hp.reshape(X.shape)
            ax = axs[i, j]
            ax.pcolormesh(fv["x"], fv["y"], np.where(hp > 1e-4, hp, np.nan).T, cmap="Blues",
                          vmin=0, vmax=0.6, shading="auto")
            if j == 0: ax.set_ylabel(f"{label}\ny (m)")
    for ax in axs.ravel():
        ax.set_aspect("equal")
        ax.plot([1, 1], [0, PARTIAL["breach"][0]], "k-", lw=1.6)
        ax.plot([1, 1], [PARTIAL["breach"][1], 2], "k-", lw=1.6)
    for ax in axs[-1]:
        ax.set_xlabel("x (m)")
    fig.suptitle("Water depth — same colour scale (0 to 0.6 m)")
    fig.tight_layout(); fig.savefig("results/test3_planview.png", dpi=110); plt.close(fig)

    # ---- tables
    print(f"{'gauge':>5s} {'x,y (m)':>13s} " +
          " ".join(f"{lab[:19]:>20s}" for lab in runs) + f" {'FV':>8s}")
    stats = {lab: [] for lab in runs}; fv_stats = []
    for k in ORDER:
        gx, gy = GAUGES[k]
        m = exp[k][:, 0] <= T_END
        te, he = exp[k][m, 0], exp[k][m, 1]
        row = f"{k:>5s} ({gx:4.2f},{gy:4.2f}) "
        for label, (res, sol, color, ls) in runs.items():
            e = float(np.sqrt(np.mean((sol.gauge(gx, gy, te) - he) ** 2)))
            stats[label].append(e); row += f"{e:20.4f} "
        e = float(np.sqrt(np.mean((np.interp(te, fv[f"g_t_{k}"], fv[f"g_h_{k}"]) - he) ** 2)))
        fv_stats.append(e); row += f"{e:8.4f}"
        print(row)
    print(f"{'mean':>5s} {'':>13s} " + " ".join(f"{np.mean(v):20.4f}" for v in stats.values())
          + f" {np.mean(fv_stats):8.4f}")
    print("\n(depth RMSE against the measurements, in metres, over 0-%g s)" % T_END)

    # PINN against the reference field, and symmetry
    print(f"\n{'configuration':>22s} {'epochs':>8s} {'train (s)':>10s} {'RMSE vs FV field':>18s} "
          f"{'max asymmetry':>14s}")
    for label, (res, sol, color, ls) in runs.items():
        errs, asym = [], []
        for t in times:
            hf = fv[f"snap_h_{t}"]
            hp, _, _ = sol.at(X.ravel(), Y.ravel(), t)
            hp = hp.reshape(X.shape)
            errs.append(np.sqrt(np.mean((hp - hf) ** 2)))
            asym.append(np.abs(hp - hp[:, ::-1]).max())
        print(f"{label:>22s} {res['epochs_total']:8d} {res['cpu_s']:10.0f} "
              f"{np.mean(errs):18.4f} {np.max(asym):14.4f}")
