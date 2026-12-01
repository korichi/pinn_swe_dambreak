"""Figures and summary table for Test 2 (dam break over a triangular bump).

Usage: python plot_test2.py [t_end ...]      e.g.  python plot_test2.py 10 20
"""
import json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from swe_core import BUMP, bump_bed, bump_initial_depth, load_long_csv, DATA_DIR, OUT_DIR
import pinn_test2 as p2

GAUGES = [2.0, 4.0, 8.0, 10.0, 11.0, 13.0, 20.0]


def load_run(t_end, variant="dry", seed=0, tag=""):
    name = f"test2_{variant}_t{int(t_end)}{tag}_seed{seed}"
    res = json.load(open(Path(OUT_DIR) / f"{name}.json"))
    net = p2.PINN(width=res["width"], depth=res["depth"], t_hat=res["t_end"] / p2.T_REF)
    state = torch.load(Path(OUT_DIR) / f"{name}.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()
    return res, net


def gauge_figure(res, net, fv, exp, t_end, variant="dry"):
    fig, axs = plt.subplots(len(GAUGES), 1, figsize=(8, 1.8 * len(GAUGES)), sharex=True)
    t_plot = np.linspace(0, t_end, 400)
    for ax, xg in zip(axs, GAUGES):
        g = f"G{int(xg)}"
        if g in exp:
            te, he = exp[g]
            m = te <= t_end
            ax.plot(te[m], he[m], ".", ms=3, color="k", label="measurement")
        t_fv, h_fv = fv["gauges"][xg]
        ax.plot(t_fv, h_fv, color="tab:green", lw=1.1, label="FV HLL (dx = 5 cm)")
        ax.plot(t_plot, p2.gauge_series(net, xg, t_plot), "r--", lw=1.3, label="PINN (no data)")
        ax.set_ylabel(f"h {g} (m)")
    axs[0].legend(ncol=3, fontsize=8)
    axs[-1].set_xlabel("t (s)")
    fig.suptitle(f"Triangular bump ({variant}) — gauges, window 0–{t_end:.0f} s — "
                 f"PINN {res['cpu_s']:.0f} s CPU vs FV {fv['cpu_s']:.2f} s CPU")
    fig.tight_layout()
    out = Path(OUT_DIR) / f"test2_{variant}_t{int(t_end)}_gauges.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    return out


def profile_figure(res, net, fv, t_end, variant="dry"):
    times = [t for t in sorted(fv["snapshots"]) if t <= t_end]
    fig, axs = plt.subplots(2, len(times), figsize=(2.6 * len(times), 5.2), sharex=True)
    x = np.linspace(p2.X_MIN, p2.X_MAX, 1500)
    z = bump_bed(x)
    for j, t in enumerate(times):
        h_fv, u_fv = fv["snapshots"][t]
        z_fv = bump_bed(fv["x"])
        h_pinn, u_pinn = p2.predict(net, x, t)
        ax = axs[0, j]
        ax.fill_between(x, 0, z, color="0.75", lw=0)
        ax.plot(fv["x"], z_fv + h_fv, color="tab:green", lw=1.1, label="FV HLL")
        ax.plot(x, z + h_pinn, "r--", lw=1.3, label="PINN")
        ax.set_title(f"t = {t:.0f} s"); ax.set_ylim(0, 0.95)
        if j == 0:
            ax.set_ylabel("free surface z + h (m)"); ax.legend(fontsize=7)
        ax = axs[1, j]
        ax.plot(fv["x"], np.where(h_fv > 1e-3, u_fv, np.nan), color="tab:green", lw=1.1)
        ax.plot(x, np.where(h_pinn > 1e-3, u_pinn, np.nan), "r--", lw=1.3)
        ax.set_xlabel("x from the gate (m)")
        if j == 0:
            ax.set_ylabel("u (m/s)")
    fig.suptitle(f"Triangular bump ({variant}) — profiles, PINN trained on 0–{t_end:.0f} s without data")
    fig.tight_layout()
    out = Path(OUT_DIR) / f"test2_{variant}_t{int(t_end)}_profiles.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    return out


def mass_figure(runs, variant="dry"):
    fig, ax = plt.subplots(figsize=(6, 3))
    for t_end, (res, _) in sorted(runs.items()):
        ax.plot(res["mass_times"], 100 * np.array(res["mass_error"]), "o-", ms=3,
                label=f"PINN, window 0–{t_end:.0f} s")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("t (s)"); ax.set_ylabel("mass budget error (%)")
    ax.set_title("Triangular bump — |M(t) + outflow − M0| / M0")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(OUT_DIR) / f"test2_{variant}_mass.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    return out


if __name__ == "__main__":
    windows = [float(a) for a in sys.argv[1:]] or [10.0, 20.0]
    variant = "dry"
    exp = load_long_csv(Path(DATA_DIR) / f"bump_{variant}.csv")
    runs, outputs = {}, []

    for t_end in windows:
        res, net = load_run(t_end, variant)
        fv = p2.reference(variant, t_end)
        runs[t_end] = (res, net)
        outputs.append(gauge_figure(res, net, fv, exp, t_end, variant))
        outputs.append(profile_figure(res, net, fv, t_end, variant))

    outputs.append(mass_figure(runs, variant))

    # ---- summary table -------------------------------------------------
    print(f"\n{'gauge':>6s} {'x (m)':>6s} " +
          " ".join(f"{'PINN 0-' + str(int(t)) + 's':>14s}" for t in windows) +
          f" {'FV vs exp':>10s}")
    for xg in GAUGES:
        g = f"G{int(xg)}"
        row = f"{g:>6s} {xg:6.1f} "
        for t_end in windows:
            res = runs[t_end][0]
            row += f"{res['metrics_vs_exp'].get(g, float('nan')):14.4f} "
        # FV error against the measurements over the longest window
        fv = p2.reference(variant, max(windows))
        te, he = exp[g]; m = te <= max(windows)
        h_fv_i = np.interp(te[m], *fv["gauges"][xg])
        row += f"{np.sqrt(np.mean((h_fv_i - he[m]) ** 2)):10.4f}"
        print(row)

    print(f"\n{'window':>8s} {'params':>8s} {'train (s)':>10s} {'RMSE vs FV (profiles)':>24s} "
          f"{'max mass error':>16s}")
    for t_end in windows:
        res = runs[t_end][0]
        pr = np.mean(list(res["profile_rmse"].values()))
        print(f"{'0-' + str(int(t_end)) + ' s':>8s} {res['n_params']:8d} {res['cpu_s']:10.0f} "
              f"{pr:24.4f} {100 * np.max(np.abs(res['mass_error'])):15.2f} %")

    print("\nfigures:")
    for o in outputs:
        print(" ", o)
