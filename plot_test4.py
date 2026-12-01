"""Test 4 figures and tables: PINN against the variable-width reference and the LNEC records."""
import csv, json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pinn_test4 as p4
from swe_core import CONSTR, constriction_width

SEEDS = [0, 1]
COLORS = ["tab:blue", "tab:orange"]
T_END = CONSTR["t_end"]


def r2(o, p):
    o, p = np.asarray(o), np.asarray(p)
    return 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)


if __name__ == "__main__":
    fv = np.load("results/fv_constriction_ref.npz")
    rows = list(csv.DictReader(open("data/constriction.csv")))
    te = np.array([float(r["t_s"]) for r in rows])
    exp = {k: np.array([float(r[k]) for r in rows]) for k in CONSTR["gauges"]}
    runs = {s: p4.load(seed=s) for s in SEEDS}

    # ---- gauges
    tp = np.linspace(0, T_END, 400)
    fig, axs = plt.subplots(4, 1, figsize=(8.5, 8), sharex=True)
    for ax, (k, xg) in zip(axs, CONSTR["gauges"].items()):
        ax.plot(te, exp[k], ".", ms=3, color="k", label="measurement")
        ax.plot(fv[f"g_t_{k}"], fv[f"g_h_{k}"], color="tab:green", lw=1.3,
                label="FV reference, variable width")
        for s, c in zip(SEEDS, COLORS):
            ax.plot(tp, runs[s][1].gauge(xg, tp), lw=1.1, color=c, label=f"PINN, seed {s}")
        zone = "upstream of the gate" if xg < CONSTR["gate"] else (
               "in the throat" if CONSTR["throat_start"] <= xg <= CONSTR["throat_end"] else
               "downstream of the constriction" if xg > CONSTR["taper_end"] else "approach")
        ax.set_title(f"{k} at x = {xg:.2f} m ({zone})", fontsize=9)
        ax.set_ylabel("h (m)"); ax.grid(alpha=0.3)
    axs[0].legend(ncol=4, fontsize=7.5); axs[-1].set_xlabel("t (s)")
    fig.suptitle("Channel constriction (CADAM / LNEC) — PINN trained without data")
    fig.tight_layout(); fig.savefig("results/test4_gauges.png", dpi=110); plt.close(fig)

    # ---- longitudinal profiles, with the plan view of the channel above
    times = [1.0, 2.0, 4.0, 6.0]
    x = np.linspace(0, CONSTR["length"], 1200)
    fig, axs = plt.subplots(2, len(times), figsize=(3.2 * len(times), 4.6), sharex=True,
                            gridspec_kw={"height_ratios": [1, 2.4]})
    for j, t in enumerate(times):
        b = constriction_width(x) / 2
        axs[0, j].fill_between(x, b, 0.3, color="0.8", lw=0)
        axs[0, j].fill_between(x, -b, -0.3, color="0.8", lw=0)
        axs[0, j].set_ylim(-0.3, 0.3); axs[0, j].set_yticks([])
        axs[0, j].set_title(f"t = {t:g} s")
        for k, xg in CONSTR["gauges"].items():
            axs[0, j].plot(xg, 0, "r|", ms=8)
        ax = axs[1, j]
        ax.plot(fv["x"], fv[f"snap_h_{t}"], color="tab:green", lw=1.3, label="FV reference")
        for s, c in zip(SEEDS, COLORS):
            ax.plot(x, runs[s][1].at(x, t)[0], lw=1.1, color=c, label=f"PINN seed {s}")
        ax.set_xlabel("x (m)"); ax.grid(alpha=0.3); ax.set_ylim(0, 0.32)
        if j == 0:
            ax.set_ylabel("h (m)"); ax.legend(fontsize=7)
    fig.suptitle("Water depth along the channel; the contraction is drawn above")
    fig.tight_layout(); fig.savefig("results/test4_profiles.png", dpi=110); plt.close(fig)

    # ---- tables
    print(f"{'gauge':>5s} {'x (m)':>7s} | " + " ".join(f"{'PINN s'+str(s):>16s}" for s in SEEDS)
          + f" | {'FV reference':>16s}")
    print(f"{'':>5s} {'':>7s} | " + " ".join(f"{'RMSE':>8s}{'R2':>8s}" for s in SEEDS)
          + f" | {'RMSE':>8s}{'R2':>8s}")
    agg = {s: [] for s in SEEDS}; agg_fv = []
    for k, xg in CONSTR["gauges"].items():
        line = f"{k:>5s} {xg:7.2f} | "
        for s in SEEDS:
            hp = runs[s][1].gauge(xg, te)
            e = float(np.sqrt(np.mean((hp - exp[k]) ** 2))); agg[s].append(e)
            line += f"{e:8.4f}{r2(exp[k], hp):8.4f}"
        hi = np.interp(te, fv[f"g_t_{k}"], fv[f"g_h_{k}"])
        e = float(np.sqrt(np.mean((hi - exp[k]) ** 2))); agg_fv.append(e)
        line += f" | {e:8.4f}{r2(exp[k], hi):8.4f}"
        print(line)
    print(f"{'mean':>5s} {'':>7s} | " + " ".join(f"{np.mean(agg[s]):8.4f}{'':>8s}" for s in SEEDS)
          + f" | {np.mean(agg_fv):8.4f}")

    print(f"\n{'quantity':>26s} " + " ".join(f"{'seed '+str(s):>12s}" for s in SEEDS))
    for s in SEEDS:
        pass
    res0 = runs[SEEDS[0]][0]
    print(f"{'epochs (total)':>26s} " + " ".join(f"{runs[s][0]['epochs_total']:12d}" for s in SEEDS))
    print(f"{'training time (s)':>26s} " + " ".join(f"{runs[s][0]['cpu_s']:12.0f}" for s in SEEDS))
    print(f"{'parameters':>26s} " + " ".join(f"{runs[s][0]['n_params_total']:12d}" for s in SEEDS))
    fvm = json.load(open("results/fv_constriction_metrics.json"))
    print(f"{'FV reference time (s)':>26s} {fvm['cpu_s']:12.2f}")

    # profile error against the reference, and mass
    print(f"\n{'t (s)':>6s} " + " ".join(f"{'RMSE vs FV, seed '+str(s):>22s}" for s in SEEDS))
    for t in times:
        line = f"{t:6.1f} "
        for s in SEEDS:
            hp = runs[s][1].at(fv["x"], t)[0]
            line += f"{np.sqrt(np.mean((hp - fv[f'snap_h_{t}']) ** 2)):22.4f}"
        print(line)
    print("\nfigures: results/test4_gauges.png, results/test4_profiles.png")
