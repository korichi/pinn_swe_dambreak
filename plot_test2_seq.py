"""Compares the single-window PINN, the sequential-window PINNs, the FV reference and the data."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from swe_core import bump_bed, load_long_csv, DATA_DIR, OUT_DIR
import pinn_test2 as p2
import pinn_test2_seq as seq

GAUGES = [2.0, 4.0, 8.0, 10.0, 11.0, 13.0, 20.0]
T_END = 20.0
VARIANT = "dry"

CONFIGS = [("single network, 0-20 s", "tab:red", "--"),
           ("5 windows of 4 s", "tab:blue", "-"),
           ("10 windows of 2 s", "tab:purple", "-.")]


def load_all():
    out = {}
    name = f"test2_{VARIANT}_t20_seed0"
    res = json.load(open(Path(OUT_DIR) / f"{name}.json"))
    net = p2.PINN(width=res["width"], depth=res["depth"], t_hat=res["t_end"] / p2.T_REF)
    net.load_state_dict(torch.load(Path(OUT_DIR) / f"{name}.pth", map_location="cpu", weights_only=True))
    net.eval()
    out[CONFIGS[0][0]] = (res, net)
    out[CONFIGS[1][0]] = seq.load_sequential(n_windows=5, dt=4.0)
    out[CONFIGS[2][0]] = seq.load_sequential(n_windows=10, dt=2.0)
    return out


if __name__ == "__main__":
    runs = load_all()
    fv = p2.reference(VARIANT, T_END)
    exp = load_long_csv(Path(DATA_DIR) / f"bump_{VARIANT}.csv")
    t_plot = np.linspace(0, T_END, 500)

    # ---- gauges
    fig, axs = plt.subplots(len(GAUGES), 1, figsize=(8.5, 1.8 * len(GAUGES)), sharex=True)
    for ax, xg in zip(axs, GAUGES):
        g = f"G{int(xg)}"
        te, he = exp[g]; m = te <= T_END
        ax.plot(te[m], he[m], ".", ms=3, color="k", label="measurement")
        ax.plot(*fv["gauges"][xg], color="tab:green", lw=1.2, label="FV HLL")
        for label, color, ls in CONFIGS:
            ax.plot(t_plot, p2.gauge_series(runs[label][1], xg, t_plot), ls=ls, color=color,
                    lw=1.2, label=label)
        ax.set_ylabel(f"h {g} (m)"); ax.grid(alpha=0.3)
    axs[0].legend(ncol=3, fontsize=7.5)
    axs[-1].set_xlabel("t (s)")
    fig.suptitle("Triangular bump (dry) — single window vs sequential windows, same training budget")
    fig.tight_layout(); fig.savefig(Path(OUT_DIR) / "test2_seq_gauges.png", dpi=110); plt.close(fig)

    # ---- profiles
    times = [1.0, 5.0, 10.0, 15.0, 20.0]
    x = np.linspace(p2.X_MIN, p2.X_MAX, 1500); z = bump_bed(x)
    fig, axs = plt.subplots(1, len(times), figsize=(3.0 * len(times), 3.1), sharey=True)
    for ax, t in zip(axs, times):
        h_fv, _ = fv["snapshots"][t] if t in fv["snapshots"] else (None, None)
        ax.fill_between(x, 0, z, color="0.75", lw=0)
        if h_fv is not None:
            ax.plot(fv["x"], bump_bed(fv["x"]) + h_fv, color="tab:green", lw=1.3, label="FV HLL")
        for label, color, ls in CONFIGS:
            h, _ = p2.predict(runs[label][1], x, t)
            ax.plot(x, z + h, ls=ls, color=color, lw=1.2, label=label)
        ax.set_title(f"t = {t:.0f} s"); ax.set_xlabel("x from the gate (m)"); ax.grid(alpha=0.3)
        ax.set_ylim(0, 0.9)
    axs[0].set_ylabel("free surface z + h (m)"); axs[0].legend(fontsize=7)
    fig.suptitle("Free surface — same total training budget for the three networks")
    fig.tight_layout(); fig.savefig(Path(OUT_DIR) / "test2_seq_profiles.png", dpi=110); plt.close(fig)

    # ---- mass budget
    fig, ax = plt.subplots(figsize=(6, 3))
    for label, color, ls in CONFIGS:
        res = runs[label][0]
        ax.plot(res["mass_times"], 100 * np.array(res["mass_error"]), ls=ls, color=color,
                lw=1.3, label=label)
    ax.axhline(0, color="k", lw=0.6); ax.grid(alpha=0.3)
    ax.set_xlabel("t (s)"); ax.set_ylabel("mass budget error (%)")
    ax.set_title("$(M(t) + \\mathrm{outflow} - M_0)\\,/\\,M_0$"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(Path(OUT_DIR) / "test2_seq_mass.png", dpi=110); plt.close(fig)

    # ---- tables
    print(f"{'gauge':>6s} {'x (m)':>6s} " + " ".join(f"{lab[:17]:>18s}" for lab, _, _ in CONFIGS)
          + f" {'FV vs exp':>10s}")
    for xg in GAUGES:
        g = f"G{int(xg)}"
        row = f"{g:>6s} {xg:6.1f} "
        for label, _, _ in CONFIGS:
            row += f"{runs[label][0]['metrics_vs_exp'].get(g, float('nan')):18.4f} "
        te, he = exp[g]; m = te <= T_END
        row += f"{np.sqrt(np.mean((np.interp(te[m], *fv['gauges'][xg]) - he[m]) ** 2)):10.4f}"
        print(row)
    print("\n(depth RMSE against the measurements over 0-20 s, in metres)")

    print(f"\n{'configuration':>24s} {'epochs':>8s} {'train (s)':>10s} {'params':>9s} "
          f"{'RMSE vs FV':>12s} {'max mass err':>13s}")
    for label, _, _ in CONFIGS:
        res = runs[label][0]
        ep = res.get("epochs_total", res["epochs"])
        npar = res.get("n_params_total", res["n_params"])
        print(f"{label:>24s} {ep:8d} {res['cpu_s']:10.0f} {npar:9d} "
              f"{np.mean(list(res['profile_rmse'].values())):12.4f} "
              f"{100 * np.max(np.abs(res['mass_error'])):12.2f} %")
