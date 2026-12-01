"""Figures for Test 3: the 2D finite-volume reference against the gauge records."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cases_partial import PARTIAL, GAUGES, GAUGES_FROM_FIGURE

d = np.load("results/fv_partial_ref.npz")
x, y = d["x"], d["y"]
exp = {}
for row in csv.DictReader(open("data/partial_dambreak.csv")):
    exp.setdefault(row["gauge"], []).append((float(row["t_s"]), float(row["h_m"])))
exp = {k: np.array(v) for k, v in exp.items()}

order = ["-5A", "-4B", "C", "O", "4", "4A", "5B", "8A", "9B", "10A"]
fig, axs = plt.subplots(5, 2, figsize=(11, 11), sharex=True)
for ax, k in zip(axs.T.ravel(), order):
    ax.plot(exp[k][:, 0], exp[k][:, 1], "ko", ms=4, label="measurement")
    ax.plot(d[f"g_t_{k}"], d[f"g_h_{k}"], color="tab:green", lw=1.3, label="FV HLL 2D (dx = 1 cm)")
    tag = "  (position read off Figure 3)" if k in GAUGES_FROM_FIGURE else ""
    ax.set_title(f"{k}  ({GAUGES[k][0]:.2f}, {GAUGES[k][1]:.2f}) m{tag}", fontsize=9)
    ax.set_ylabel("h (m)"); ax.grid(alpha=0.3)
for ax in axs[-1]:
    ax.set_xlabel("t (s)")
axs[0, 0].legend(fontsize=8)
fig.suptitle("Partial dam break (Fraccarollo & Toro 1995) — 2D reference against the records")
fig.tight_layout()
fig.savefig("results/partial_gauges_fv.png", dpi=110); plt.close(fig)

times = [0.25, 0.5, 1.0, 2.0]
fig, axs = plt.subplots(2, len(times), figsize=(3.4 * len(times), 6.2))
for j, t in enumerate(times):
    h = d[f"snap_h_{t}"]; u = d[f"snap_u_{t}"]; v = d[f"snap_v_{t}"]
    ax = axs[0, j]
    im = ax.pcolormesh(x, y, np.where(h > 1e-4, h, np.nan).T, cmap="Blues", vmin=0, vmax=0.6,
                       shading="auto")
    ax.set_title(f"t = {t} s"); ax.set_aspect("equal")
    plt.colorbar(im, ax=ax, fraction=0.025, label="h (m)" if j == len(times) - 1 else "")
    ax = axs[1, j]
    sp = np.sqrt(u ** 2 + v ** 2)
    im = ax.pcolormesh(x, y, np.where(h > 1e-4, sp, np.nan).T, cmap="magma", vmin=0, vmax=3.0,
                       shading="auto")
    s = 14
    ax.quiver(x[::s], y[::s], u[::s, ::s].T, v[::s, ::s].T, scale=40, width=0.004, color="w")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)")
    plt.colorbar(im, ax=ax, fraction=0.025, label="|U| (m/s)" if j == len(times) - 1 else "")
for ax in axs.ravel():
    ax.plot([1, 1], [0, PARTIAL["breach"][0]], "k-", lw=2)
    ax.plot([1, 1], [PARTIAL["breach"][1], 2], "k-", lw=2)
    for k, (gx, gy) in GAUGES.items():
        ax.plot(gx, gy, "r.", ms=4)
axs[0, 0].set_ylabel("y (m)"); axs[1, 0].set_ylabel("y (m)")
fig.suptitle("Partial dam break — 2D reference: depth (top) and speed with velocity vectors (bottom)")
fig.tight_layout()
fig.savefig("results/partial_planview_fv.png", dpi=110); plt.close(fig)
print("written: results/partial_gauges_fv.png, results/partial_planview_fv.png")
