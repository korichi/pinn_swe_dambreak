"""Convergence check and figures for the Test 4 loss-landscape diagnostic.

Continues the two fits of loss_landscape_test4.py for two further stages and reports the ratio at
each, so that the reader can see whether L(frozen)/L(correct) settles or keeps drifting; a ratio
that still moves is an artefact of the fit, not a property of the loss.
"""
import json, time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pinn_test4 as p4
from pinn_test4 import PINN, L_REF, H_REF, C_REF, T_REF
from swe_core import CONSTR
import loss_landscape_test4 as ll

T0, DT, SEED = 5.0, 1.0, 0

if __name__ == "__main__":
    torch.set_num_threads(4)
    dt_hat = DT / T_REF
    t_start = time.perf_counter()
    prev = json.load(open(f"results/landscape_test4_t{T0:g}_seed{SEED}.json"))

    x_hat, tau, H, U, out = ll.reference_window(T0, DT)
    Hf, Uf = ll.freeze_downstream(x_hat, H, U)
    probes = {xg: out["gauges"][xg] for xg in CONSTR["gauges"].values()}
    X, T = ll.grid(dt_hat)

    def load(tag):
        n = PINN(width=80, depth=5, t_hat=dt_hat)
        n.load_state_dict(torch.load(f"results/landscape_t{T0:g}_{tag}.pth", weights_only=True))
        return n

    net_c, net_f = load("correct"), load("frozen")
    res, sol = p4.load(seed=SEED)
    net_tr = sol.nets[min(int(T0 / res["dt"]), len(sol.nets) - 1)]
    L_tr = ll.pde_loss(net_tr, X, T)

    print("continuation of the fit (lower learning rate, then L-BFGS)")
    print("  stage            fit RMSE h / u         L_pde(cor)   L_pde(fro)   frozen/cor  train/cor")
    rows = list(prev["stages"])
    for adam, lbfgs in [(4000, 1500), (4000, 1500)]:
        for net, Hx, Ux in ((net_c, H, U), (net_f, Hf, Uf)):
            # low-lr continuation: do not undo the L-BFGS polish
            xx, tt = np.meshgrid(x_hat, tau, indexing="xy")
            Xf = torch.tensor(xx.reshape(-1, 1), dtype=torch.float32)
            Tf = torch.tensor(tt.reshape(-1, 1), dtype=torch.float32)
            Ht = torch.tensor(Hx.reshape(-1, 1), dtype=torch.float32)
            Ut = torch.tensor(Ux.reshape(-1, 1), dtype=torch.float32)

            def mse():
                h, u = net(Xf, Tf)
                return (((h - Ht) ** 2).mean() + ((h * u - Ht * Ut) ** 2).mean()
                        + 0.1 * ((u - Ut) ** 2).mean())
            opt = torch.optim.Adam(net.parameters(), lr=3e-4)
            sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.02 ** (1.0 / adam))
            for _ in range(adam):
                opt.zero_grad(); mse().backward(); opt.step(); sch.step()
            o2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, history_size=50,
                                   line_search_fn="strong_wolfe",
                                   tolerance_grad=1e-12, tolerance_change=1e-15)

            def closure():
                o2.zero_grad(); l = mse(); l.backward(); return l
            o2.step(closure); net.eval()

        def err(net, Hx, Ux):
            xx, tt = np.meshgrid(x_hat, tau, indexing="xy")
            Xf = torch.tensor(xx.reshape(-1, 1), dtype=torch.float32)
            Tf = torch.tensor(tt.reshape(-1, 1), dtype=torch.float32)
            with torch.no_grad():
                h, u = net(Xf, Tf)
            return (float(np.sqrt(((h.numpy().ravel() - Hx.ravel()) ** 2).mean())) * H_REF,
                    float(np.sqrt(((u.numpy().ravel() - Ux.ravel()) ** 2).mean())) * C_REF)

        ec = err(net_c, H, U); ef = err(net_f, Hf, Uf)
        Lc, Lf = ll.pde_loss(net_c, X, T), ll.pde_loss(net_f, X, T)
        rows.append(dict(adam=adam, lbfgs=lbfgs, fit_cor=ec, fit_fro=ef, L_cor=Lc, L_fro=Lf))
        print(f"  {adam:5d}A+{lbfgs:4d}L   {ec[0]*1000:5.2f} mm / {ec[1]*1000:6.2f} mm/s    "
              f"{Lc:.3e}    {Lf:.3e}    {Lf/Lc:9.3f}  {L_tr/Lc:9.3f}", flush=True)

    Dc = ll.data_loss(net_c, probes, dt_hat, T0)
    Df = ll.data_loss(net_f, probes, dt_hat, T0)
    Dt = ll.data_loss(net_tr, probes, dt_hat, T0)
    Lc, Lf = rows[-1]["L_cor"], rows[-1]["L_fro"]
    print(f"\n  data term at the four probes:  correct {Dc:.3e}   frozen {Df:.3e}   trained {Dt:.3e}")
    for w in (0, 20, 100, 1000):
        print(f"    weight {w:5d}:  frozen/correct {(Lf+w*Df)/(Lc+w*Dc):6.2f}   "
              f"trained/correct {(L_tr+w*Dt)/(Lc+w*Dc):6.2f}")

    alphas = np.linspace(0.0, 1.4, 15)
    L_alpha = [ll.pde_loss(ll.Scaled(net_c, float(al)), X, T) for al in alphas]
    ss = np.linspace(0.0, 1.0, 21)
    L_path = [ll.pde_loss(ll.interpolate(net_c, net_f, float(s), dt_hat), X, T) for s in ss]
    i1 = int(np.argmin(np.abs(alphas - 1.0)))
    print(f"\nmomentum scaling L(0)/L(1) = {L_alpha[0]/L_alpha[i1]:.1f}")
    print(f"linear path: peak {max(L_path)/L_path[0]:.1f} x, end {L_path[-1]/L_path[0]:.2f} x")

    # ---------------------------------------------------------------- figures
    xm = x_hat * L_REF
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2))

    ax = axs[0, 0]
    ax.plot(xm, H[-1] * H_REF, color="tab:green", lw=1.4, label="reference (correct)")
    ax.plot(xm, Hf[-1] * H_REF, color="tab:red", lw=1.2, ls="--", label="frozen downstream")
    hp, _ = sol.at(xm, T0 + DT)
    ax.plot(xm, hp, color="tab:blue", lw=1.1, label="PINN of Test 4 (trained)")
    for xc in (CONSTR["throat_start"], CONSTR["throat_end"]):
        ax.axvline(xc, color="k", lw=0.6, alpha=0.4)
    ax.set_xlabel("x (m)"); ax.set_ylabel("h (m)"); ax.set_yscale("log")
    ax.set_title(f"the three states at t = {T0+DT:g} s", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axs[0, 1]
    for nm, Hx, Ux, c in (("reference", H, U, "tab:green"), ("frozen", Hf, Uf, "tab:red")):
        dx = float(x_hat[1] - x_hat[0]); dtm = float(tau[1] - tau[0])
        b = p4.width_hat(x_hat); db = np.gradient(b, dx)
        bh, bhu = b * Hx, b * Hx * Ux
        rm = np.gradient(bh, dtm, axis=0) + np.gradient(bhu, dx, axis=1)
        rad = p4.BETA * b * Hx / (p4.BETA * b + 2 * Hx)
        fr = (p4.C_FRICTION * b * Hx * np.abs(Ux) * Ux
              / np.clip(rad, p4.R_FLOOR, None) ** (4.0 / 3.0))
        rq = (np.gradient(bhu, dtm, axis=0)
              + np.gradient(b * (Hx * Ux * Ux + 0.5 * Hx * Hx), dx, axis=1)
              - 0.5 * Hx * Hx * db + fr)
        w = 1.0 / (1.0 + ll.EPS * np.maximum(-np.gradient(Ux, dx, axis=1), 0.0))
        ax.semilogy(xm, ((w * rm) ** 2 + (w * rq) ** 2).mean(0), color=c, lw=1.1, label=nm)
    for xc in (CONSTR["throat_start"], CONSTR["throat_end"]):
        ax.axvline(xc, color="k", lw=0.6, alpha=0.4)
    ax.set_xlabel("x (m)"); ax.set_ylabel("mean squared residual")
    ax.set_title("where the equations see a difference", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axs[1, 0]
    ax.semilogy(alphas, np.array(L_alpha) / L_alpha[i1], "o-", ms=3, color="tab:purple")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xlabel(r"$\alpha$  (velocity scaled by $\alpha$)")
    ax.set_ylabel(r"$L_{pde}(\alpha)\,/\,L_{pde}(1)$")
    ax.set_title(f"momentum scaling: factor {L_alpha[0]/L_alpha[i1]:.0f} at "
                 r"$\alpha=0$", fontsize=10)
    ax.grid(alpha=0.3)

    ax = axs[1, 1]
    ax.semilogy(ss, np.array(L_path) / L_path[0], "o-", ms=3, color="tab:brown")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xlabel("s   (correct at s = 0, frozen at s = 1)")
    ax.set_ylabel(r"$L_{pde}(s)\,/\,L_{pde}(0)$")
    ax.set_title(f"two minima of equal depth, barrier {max(L_path)/L_path[0]:.0f} x", fontsize=10)
    ax.grid(alpha=0.3)

    fig.suptitle("Test 4: the loss does not distinguish the correct solution from a channel "
                 "frozen downstream of the throat", fontsize=11)
    fig.tight_layout()
    fig.savefig("results/test4_loss_landscape.png", dpi=150)

    json.dump(dict(t0=T0, dt=DT, seed=SEED, stages=rows, L_trained=L_tr,
                   D=dict(correct=Dc, frozen=Df, trained=Dt),
                   alphas=alphas.tolist(), L_alpha=L_alpha, s=ss.tolist(), L_path=L_path,
                   fd_reference=prev["fd_reference"], fd_frozen=prev["fd_frozen"],
                   cpu_s=time.perf_counter() - t_start),
              open(f"results/landscape_test4_refined_seed{SEED}.json", "w"))
    torch.save(net_c.state_dict(), f"results/landscape_t{T0:g}_correct.pth")
    torch.save(net_f.state_dict(), f"results/landscape_t{T0:g}_frozen.pth")
    print(f"\nfigure results/test4_loss_landscape.png, done in {time.perf_counter()-t_start:.0f} s")
