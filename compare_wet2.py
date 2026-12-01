"""Test 2 on the wet2 variant: the same case, the same gauges and the same time window
as Table 5 of the manuscript, so the three columns can honestly be put side by side."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swe_core import load_long_csv, DATA_DIR
import pinn_test2 as p2
import pinn_test2_seq as seq

T_END = 30.0
GAUGES = ["G4", "G10", "G13", "G14", "G15", "G20"]
TABLE5 = {"G4": (0.009765, 0.9947), "G10": (0.012767, 0.9968), "G13": (0.007429, 0.9855),
          "G14": (0.011033, 0.9817), "G15": (0.009140, 0.9912), "G20": (0.008538, 0.9934)}
SEEDS = [0, 1]
PHYSICAL_MAX = 1.0        # the flume is 0.75 m deep; anything above this is a source-file spike


def r2(obs, pred):
    obs = np.asarray(obs); pred = np.asarray(pred)
    return 1 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2)


if __name__ == "__main__":
    exp = load_long_csv(Path(DATA_DIR) / "bump_wet2.csv")
    fv = p2.reference("wet2", T_END)
    runs = {}
    for s in SEEDS:
        name = f"test2seq_wet2_dt2x15_seed{s}"
        res = json.load(open(f"results/{name}.json"))
        _, sol = seq.load_sequential(n_windows=15, dt=2.0, seed=s, variant="wet2")
        runs[s] = (res, sol)

    print(f"Window 0-{T_END:g} s, variant wet2, gauges of Table 5")
    print(f"{'gauge':>6s} | {'manuscript':>18s} | {'this PINN (2 seeds)':>22s} | {'FV reference':>18s}")
    print(f"{'':>6s} | {'RMSE':>9s} {'R2':>8s} | {'RMSE':>12s} {'R2':>9s} | {'RMSE':>9s} {'R2':>8s}")
    agg = {s: [] for s in SEEDS}; agg_fv = []
    for g in GAUGES:
        te, he = exp[g]
        keep = (te <= T_END) & (he < PHYSICAL_MAX)
        n_drop = int(((te <= T_END) & (he >= PHYSICAL_MAX)).sum())
        te, he = te[keep], he[keep]
        xg = float(g[1:])
        e_p, r_p = [], []
        # PINN gauge series
        for s in SEEDS:
            sol = runs[s][1]
            hp = p2.gauge_series(sol, xg, te)
            e_p.append(float(np.sqrt(np.mean((hp - he) ** 2)))); r_p.append(r2(he, hp))
            agg[s].append(e_p[-1])
        tf, hf = fv["gauges"][xg]
        hi = np.interp(te, tf, hf)
        e_f = float(np.sqrt(np.mean((hi - he) ** 2))); agg_fv.append(e_f)
        note = f"   ({n_drop} spike pts dropped)" if n_drop else ""
        print(f"{g:>6s} | {TABLE5[g][0]:9.5f} {TABLE5[g][1]:8.4f} | "
              f"{np.mean(e_p):7.5f}±{np.std(e_p):4.5f} {np.mean(r_p):9.4f} | "
              f"{e_f:9.5f} {r2(he, hi):8.4f}{note}")
    print(f"{'mean':>6s} | {np.mean([v[0] for v in TABLE5.values()]):9.5f} {'':>8s} | "
          f"{np.mean([np.mean(agg[s]) for s in SEEDS]):12.5f} {'':>9s} | {np.mean(agg_fv):9.5f}")

    # ---- figure
    tp = np.linspace(0, T_END, 600)
    fig, axs = plt.subplots(len(GAUGES), 1, figsize=(8.5, 1.8 * len(GAUGES)), sharex=True)
    for ax, g in zip(axs, GAUGES):
        te, he = exp[g]
        keep = (te <= T_END) & (he < PHYSICAL_MAX)
        ax.plot(te[keep], he[keep], ".", ms=3, color="k", label="measurement")
        xg = float(g[1:])
        tf, hf = fv["gauges"][xg]
        ax.plot(tf, hf, color="tab:green", lw=1.2, label="FV HLL reference")
        for s, color in zip(SEEDS, ["tab:blue", "tab:orange"]):
            hp = p2.gauge_series(runs[s][1], xg, tp)
            ax.plot(tp, hp, lw=1.1, color=color, label=f"PINN, seed {s}")
        ax.set_ylabel(f"h {g} (m)"); ax.grid(alpha=0.3)
    axs[0].legend(ncol=4, fontsize=7.5); axs[-1].set_xlabel("t (s)")
    fig.suptitle("Triangular bump, wet2 variant — the configuration the manuscript reports")
    fig.tight_layout(); fig.savefig("results/test2_wet2_gauges.png", dpi=110); plt.close(fig)
    print("\nfigure: results/test2_wet2_gauges.png")
