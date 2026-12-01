"""Figure for the Test 4 loss-landscape diagnostic, from the saved results."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pinn_test4 as p4
from pinn_test4 import L_REF, H_REF
from swe_core import CONSTR
import loss_landscape_test4 as ll

T0, DT, SEED = 5.0, 1.0, 0
R_FLOOR_PLOT = 1e-14

if __name__ == "__main__":
    d = json.load(open(f"results/landscape_test4_refined_seed{SEED}.json"))
    x_hat, tau, H, U, out = ll.reference_window(T0, DT)
    Hf, Uf = ll.freeze_downstream(x_hat, H, U)
    _, sol = p4.load(seed=SEED)
    xm = x_hat * L_REF

    def profile(Hx, Ux):
        dx = float(x_hat[1] - x_hat[0]); dt = float(tau[1] - tau[0])
        b = p4.width_hat(x_hat); db = np.gradient(b, dx)
        bh, bhu = b * Hx, b * Hx * Ux
        rm = np.gradient(bh, dt, axis=0) + np.gradient(bhu, dx, axis=1)
        rad = p4.BETA * b * Hx / (p4.BETA * b + 2 * Hx)
        fr = p4.C_FRICTION * b * Hx * np.abs(Ux) * Ux / np.clip(rad, p4.R_FLOOR, None) ** (4 / 3)
        rq = (np.gradient(bhu, dt, axis=0)
              + np.gradient(b * (Hx * Ux * Ux + 0.5 * Hx * Hx), dx, axis=1)
              - 0.5 * Hx * Hx * db + fr)
        w = 1.0 / (1.0 + ll.EPS * np.maximum(-np.gradient(Ux, dx, axis=1), 0.0))
        return ((w * rm) ** 2 + (w * rq) ** 2).mean(0)

    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4))

    ax = axs[0, 0]
    ax.semilogy(xm, H[-1] * H_REF, color="tab:green", lw=1.5, label="reference (correct)")
    ax.semilogy(xm, Hf[-1] * H_REF, color="tab:red", lw=1.3, ls="--", label="frozen downstream")
    ax.semilogy(xm, sol.at(xm, T0 + DT)[0], color="tab:blue", lw=1.2,
                label="PINN of Test 4 (trained)")
    for xc in (CONSTR["throat_start"], CONSTR["throat_end"]):
        ax.axvline(xc, color="k", lw=0.6, alpha=0.4)
    ax.set_xlabel("x (m)"); ax.set_ylabel("h (m)")
    ax.set_title(f"the three states at t = {T0 + DT:g} s", fontsize=10)
    ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)

    ax = axs[0, 1]
    for nm, Hx, Ux, c in (("reference", H, U, "tab:green"), ("frozen", Hf, Uf, "tab:red")):
        ax.semilogy(xm, np.maximum(profile(Hx, Ux), R_FLOOR_PLOT), color=c, lw=1.2, label=nm)
    for xc in (CONSTR["throat_start"], CONSTR["throat_end"]):
        ax.axvline(xc, color="k", lw=0.6, alpha=0.4)
    ax.set_ylim(R_FLOOR_PLOT, None)
    ax.set_xlabel("x (m)"); ax.set_ylabel("mean squared residual")
    r = d["fd_frozen"]["p90"] / d["fd_reference"]["p90"]
    ax.set_title(f"where the equations see a difference (p90 ratio {r:.0f}x)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)

    al, La = np.array(d["alphas"]), np.array(d["L_alpha"])
    i1 = int(np.argmin(np.abs(al - 1.0)))
    ax = axs[1, 0]
    ax.semilogy(al, La / La[i1], "o-", ms=3.5, color="tab:purple")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xlabel(r"$\alpha$   (velocity scaled by $\alpha$)")
    ax.set_ylabel(r"$L_{pde}(\alpha)\,/\,L_{pde}(1)$")
    ax.set_title(r"momentum scaling: factor %.0f at $\alpha=0$" % (La[0] / La[i1]) +
                 "\n(the 2026 finite-volume-informed study reports 7)", fontsize=9.5)
    ax.grid(alpha=0.3)

    ss, Lp = np.array(d["s"]), np.array(d["L_path"])
    ax = axs[1, 1]
    ax.semilogy(ss, Lp / Lp[0], "o-", ms=3.5, color="tab:brown")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xlabel("s   (correct at s = 0, frozen at s = 1)")
    ax.set_ylabel(r"$L_{pde}(s)\,/\,L_{pde}(0)$")
    ax.set_title(f"two minima of near-equal depth ({Lp[-1]/Lp[0]:.2f}x apart),\n"
                 f"separated by a barrier of {Lp.max()/Lp[0]:.0f}x", fontsize=9.5)
    ax.grid(alpha=0.3)

    fig.suptitle("Test 4: the training loss barely distinguishes the correct solution from a "
                 "channel frozen downstream of the throat", fontsize=11)
    fig.tight_layout()
    fig.savefig("results/test4_loss_landscape.png", dpi=150)
    print("results/test4_loss_landscape.png")
