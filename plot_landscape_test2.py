"""Figure for the Test 2 wet2 loss-landscape diagnostic, from the saved results."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pinn_test2 as p2, pinn_test2_seq as p2s
from pinn_test2 import H_REF, T_REF, to_hat
from swe_core import BUMP
import loss_landscape_test2 as ll
import torch

T0, DT, SEED = 14.0, 2.0, 0

if __name__ == "__main__":
    d = json.load(open(f"results/landscape_test2wet2_t{T0:g}_seed{SEED}.json"))
    x_m, tau, H, U, out = ll.reference_window(T0, DT)
    Hs, Us = ll.steady_downstream(x_m, H, U)
    _, sol = p2s.load_sequential(n_windows=15, dt=2.0, seed=SEED, variant="wet2")

    def profile(Hx, Ux):
        x_hat = to_hat(x_m)
        dx = float(x_hat[1] - x_hat[0]); dt = float(tau[1] - tau[0])
        slope = np.gradient(ll.bump_bed(x_m), x_m) * p2.L_REF / H_REF
        Q = Hx * Ux
        rm = np.gradient(Hx, dt, axis=0) + np.gradient(Q, dx, axis=1)
        rad = p2.B_HAT * Hx / (p2.B_HAT + 2 * Hx)
        fr = ll.C_FRICTION * Hx * np.abs(Ux) * Ux / np.clip(rad, p2.R_FLOOR, None) ** (4 / 3)
        rq = (np.gradient(Q, dt, axis=0) + np.gradient(Q * Ux + 0.5 * Hx * Hx, dx, axis=1)
              + Hx * slope + fr)
        w = 1.0 / (1.0 + ll.EPS * np.maximum(-np.gradient(Ux, dx, axis=1), 0.0))
        return ((w * rm) ** 2 + (w * rq) ** 2).mean(0)

    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4))

    ax = axs[0, 0]
    tsnap = -1
    ax.plot(x_m, H[tsnap] * H_REF, color="tab:green", lw=1.5, label="référence (correcte)")
    ax.plot(x_m, Hs[tsnap] * H_REF, color="tab:red", lw=1.3, ls="--",
            label="aval figé (sans transitoire)")
    xh = torch.tensor(to_hat(x_m).reshape(-1, 1), dtype=torch.float32)
    th = torch.full_like(xh, (T0 + DT) / T_REF)
    with torch.no_grad():
        hp, _ = sol(xh, th)
    ax.plot(x_m, hp.numpy().ravel() * H_REF, color="tab:blue", lw=1.2, label="PINN entraîné")
    ax.plot(x_m, ll.bump_bed(x_m), color="0.4", lw=0.8)
    ax.axvline(BUMP["bump_top"], color="k", lw=0.6, alpha=0.4)
    ax.set_xlabel("x (m)"); ax.set_ylabel("h (m)")
    ax.set_title(f"les trois états à t = {T0 + DT:g} s", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axs[0, 1]
    for nm, Hx, Ux, c in (("référence", H, U, "tab:green"), ("aval figé", Hs, Us, "tab:red")):
        ax.semilogy(x_m, np.maximum(profile(Hx, Ux), 1e-14), color=c, lw=1.2, label=nm)
    ax.axvline(BUMP["bump_top"], color="k", lw=0.6, alpha=0.4)
    ax.set_ylim(1e-14, None)
    ax.set_xlabel("x (m)"); ax.set_ylabel("résidu carré moyen")
    r = d["fd_steady"]["p90"] / d["fd_reference"]["p90"]
    ax.set_title(f"où les équations voient une différence (p90 : {r:.0f}x)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axs[1, 0]
    cases = ["Test 2 wet2", "Test 4"]
    fd = [d["fd_steady"]["mean"] / d["fd_reference"]["mean"], 1.17]
    nn = [d["stages"][-1]["L_std"] / d["stages"][-1]["L_cor"], 1.20]
    xpos = np.arange(2)
    ax.bar(xpos - 0.18, fd, 0.34, label="champs bruts", color="tab:green")
    ax.bar(xpos + 0.18, nn, 0.34, label="réseaux ajustés", color="tab:purple")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks(xpos); ax.set_xticklabels(cases)
    ax.set_ylabel("L(état dégradé) / L(correct)")
    ax.set_title("la perte distingue-t-elle les deux états ?", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    ax.text(0.02, 0.94, "1 = aveugle", transform=ax.transAxes, fontsize=8, color="0.3")

    ss, Lp = np.array(d["s"]), np.array(d["L_path"])
    ax = axs[1, 1]
    ax.semilogy(ss, Lp / Lp[0], "o-", ms=3.5, color="tab:brown")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xlabel("s   (correct en s = 0, aval figé en s = 1)")
    ax.set_ylabel(r"$L_{pde}(s)\,/\,L_{pde}(0)$")
    ax.set_title(f"les deux minima ne sont pas à la même hauteur\n"
                 f"({Lp[-1]/Lp[0]:.2f}x d'écart, barrière {Lp.max()/Lp[0]:.0f}x)", fontsize=9.5)
    ax.grid(alpha=0.3)

    fig.suptitle("Test 2 wet2 : contrairement au Test 4, la perte distingue la bonne solution "
                 "d'un aval figé", fontsize=11)
    fig.tight_layout()
    fig.savefig("results/test2wet2_loss_landscape.png", dpi=150)
    print("results/test2wet2_loss_landscape.png")
