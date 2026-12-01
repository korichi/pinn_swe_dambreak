"""Loss-landscape diagnostic for Test 4.

The networks of Test 4 leave the channel downstream of the throat at its initial 3 mm film for the
whole simulation, while the reference passes water there from t ~ 5.7 s. Two explanations call for
different remedies:

  (a) the loss functional does not prefer the correct solution -- then no optimiser can find it
      and the formulation has to change;
  (b) the loss does prefer it, but only slightly -- the degenerate state sits in a shallow basin
      that an ordinary optimiser falls into, and the remedy is guidance or a better optimiser.

The script decides between them on the window in which water should first arrive downstream, and
it does so twice, because the two measurements answer different questions.

MEASUREMENT 1 -- the fields themselves, no network involved.
    The residual of the Saint-Venant operator is evaluated by finite differences on the reference
    field and on the same field with the channel downstream of the constriction frozen at its
    initial film. This asks whether the *equations* distinguish the two. It carries no fitting
    error. Mean, median and 90th percentile of the squared residual are reported separately,
    because the mean is dominated by the front, where the strong-form residual of a discontinuous
    solution is unbounded by construction and says nothing about the rest of the field.

MEASUREMENT 2 -- the states a network can represent.
    The same physics loss used in training is evaluated on three networks: one fitted to the
    reference, one fitted to the frozen field, and the network actually trained in Test 4. This
    asks whether the *optimisation problem* distinguishes them. A fitted network carries its own
    fitting error into the residual, so the fit is pushed to convergence in stages and the ratio
    is reported at each stage; a ratio that does not move as the fit improves is a property of the
    loss, one that drifts is an artefact of the fit.

Two slices are drawn as well: the momentum scaling u -> alpha u used by the finite-volume-informed
formulation of 2026 (their ratio at alpha = 0 is about 7), and the linear path in parameter space
between the fitted correct and frozen states.

Observations used in the guided variant are values of the finite-volume reference at the four probe
positions, not laboratory measurements: no measurement enters any loss at any point.

Usage: python loss_landscape_test4.py [--t0 5.0] [--dt 1.0] [--seed 0]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

import pinn_test4 as p4
from pinn_test4 import (PINN, L_REF, H_REF, C_REF, T_REF, BETA, C_FRICTION, R_FLOOR,
                        width_hat, residuals)
from swe_core import CONSTR, constriction_width
from swe_fv_width import solve as fv_solve

EPS = 0.1                      # compression weighting, as in training
N_X, N_T = 400, 41             # fixed collocation grid, so a loss is the same number twice
FIT_STAGES = [(1500, 0), (3000, 400), (6000, 1000)]


# --------------------------------------------------------------------------- reference field
def reference_window(t0, dt, n_snap=41, nx=772):
    x_edges = np.linspace(0.0, CONSTR["length"], nx + 1)
    times = np.linspace(t0, t0 + dt, n_snap)
    out = fv_solve(x_edges, constriction_width,
                   lambda x: np.where(x <= CONSTR["gate"], CONSTR["h_up"], CONSTR["h_down"]),
                   t_end=t0 + dt, n_manning=CONSTR["n"], out_times=list(times),
                   gauges=list(CONSTR["gauges"].values()), dt_gauge=0.02)
    keys = sorted(out["snapshots"])
    H = np.stack([out["snapshots"][k][0] for k in keys])          # (n_snap, nx)
    U = np.stack([out["snapshots"][k][1] for k in keys])
    tau = (np.array(keys) - t0) / T_REF
    return out["x"] / L_REF, tau, H / H_REF, U / C_REF, out


def freeze_downstream(x_hat, H, U, x_cut=None, blend=0.3):
    """The reference with the channel downstream of the constriction held at the initial film."""
    x_cut = CONSTR["taper_end"] if x_cut is None else x_cut
    keep = 0.5 * (1.0 - np.tanh((x_hat * L_REF - x_cut) / blend))
    return keep * H + (1.0 - keep) * (CONSTR["h_down"] / H_REF), keep * U


# ------------------------------------------------- measurement 1: residual of the raw fields
def fd_residual(x_hat, tau, H, U):
    """Squared Saint-Venant residual of a field on its own grid, by central differences."""
    dx = float(x_hat[1] - x_hat[0]); dt = float(tau[1] - tau[0])
    b = width_hat(x_hat)                                    # numpy branch
    db = np.gradient(b, dx)
    bh, bhu = b * H, b * H * U
    r_mass = np.gradient(bh, dt, axis=0) + np.gradient(bhu, dx, axis=1)
    radius = BETA * b * H / (BETA * b + 2 * H)
    friction = C_FRICTION * b * H * np.abs(U) * U / np.clip(radius, R_FLOOR, None) ** (4.0 / 3.0)
    flux = b * (H * U * U + 0.5 * H * H)
    r_mom = (np.gradient(bhu, dt, axis=0) + np.gradient(flux, dx, axis=1)
             - 0.5 * H * H * db + friction)
    w = 1.0 / (1.0 + EPS * np.maximum(-np.gradient(U, dx, axis=1), 0.0))
    sq = (w * r_mass) ** 2 + (w * r_mom) ** 2
    core = sq[1:-1, 1:-1]
    return dict(mean=float(core.mean()), median=float(np.median(core)),
                p90=float(np.percentile(core, 90)))


# --------------------------------------------------------------------------- fitting
def fit_field(x_hat, tau, H, U, dt_hat, adam, lbfgs, seed=0, width=80, depth=5, net=None):
    """Fit a Test-4 network to a field. The velocity is fitted directly as well as through hu,
    otherwise it is left almost free wherever the depth sits at the film value."""
    if net is None:
        torch.manual_seed(seed)
        net = PINN(width=width, depth=depth, t_hat=dt_hat)
    xx, tt = np.meshgrid(x_hat, tau, indexing="xy")
    X = torch.tensor(xx.reshape(-1, 1), dtype=torch.float32)
    T = torch.tensor(tt.reshape(-1, 1), dtype=torch.float32)
    Ht = torch.tensor(H.reshape(-1, 1), dtype=torch.float32)
    Ut = torch.tensor(U.reshape(-1, 1), dtype=torch.float32)

    def mse():
        h, u = net(X, T)
        return (((h - Ht) ** 2).mean() + ((h * u - Ht * Ut) ** 2).mean()
                + 0.1 * ((u - Ut) ** 2).mean())

    if adam:
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1.0 / adam))
        for _ in range(adam):
            opt.zero_grad(); mse().backward(); opt.step(); sch.step()
    if lbfgs:
        opt2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, history_size=50,
                                 line_search_fn="strong_wolfe",
                                 tolerance_grad=1e-11, tolerance_change=1e-14)

        def closure():
            opt2.zero_grad(); l = mse(); l.backward(); return l
        opt2.step(closure)
    net.eval()
    with torch.no_grad():
        h, u = net(X, T)
        e_h = float(torch.sqrt(((h - Ht) ** 2).mean())) * H_REF
        e_u = float(torch.sqrt(((u - Ut) ** 2).mean())) * C_REF
    return net, e_h, e_u


# --------------------------------------------------------------------------- the loss
def grid(dt_hat):
    x = torch.linspace(0.005, 0.995, N_X)
    t = torch.linspace(0.0, dt_hat, N_T)
    xx, tt = torch.meshgrid(x, t, indexing="ij")
    return xx.reshape(-1, 1).clone(), tt.reshape(-1, 1).clone()


def pde_loss(net, X, T):
    """Exactly the residual term of the training loss, on the fixed grid."""
    r1, r2 = residuals(net, X.clone(), T.clone(), EPS)
    return float(((r1 ** 2).mean() + (r2 ** 2).mean()).detach())


def data_loss(net, probes, dt_hat, t0, n_t=25):
    tot = 0.0
    for xg, (tg, hg) in probes.items():
        tau = torch.linspace(0.0, dt_hat, n_t).view(-1, 1)
        t_s = tau.numpy().ravel() * T_REF + t0
        h_ref = torch.tensor(np.interp(t_s, tg, hg) / H_REF, dtype=torch.float32).view(-1, 1)
        with torch.no_grad():
            h, _ = net(torch.full_like(tau, xg / L_REF), tau)
        tot += float(((h - h_ref) ** 2).mean())
    return tot / len(probes)


class Scaled(torch.nn.Module):
    def __init__(self, net, alpha):
        super().__init__(); self.net, self.alpha = net, alpha

    def forward(self, x, t):
        h, u = self.net(x, t)
        return h, self.alpha * u


def interpolate(net_a, net_b, s, dt_hat, width=80, depth=5):
    net = PINN(width=width, depth=depth, t_hat=dt_hat)
    sa, sb = net_a.state_dict(), net_b.state_dict()
    net.load_state_dict({k: (1 - s) * sa[k] + s * sb[k] for k in sa})
    net.eval(); return net


# --------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dt_hat = a.dt / T_REF
    t_start = time.perf_counter()
    print(f"Window [{a.t0:g}, {a.t0 + a.dt:g}] s   (water reaches S4 at t ~ 5.7 s)\n", flush=True)

    x_hat, tau, H, U, out = reference_window(a.t0, a.dt)
    probes = {xg: out["gauges"][xg] for xg in CONSTR["gauges"].values()}
    Hf, Uf = freeze_downstream(x_hat, H, U)
    down = x_hat * L_REF > 16.0
    print(f"reference: {H.shape[1]} cells x {H.shape[0]} snapshots; downstream of the throat the "
          f"reference reaches {H[-1][down].max()*H_REF:.4f} m, the frozen field stays at "
          f"{Hf[-1][down].max()*H_REF:.4f} m\n", flush=True)

    # ---------------- measurement 1: the fields, by finite differences
    fd_ref = fd_residual(x_hat, tau, H, U)
    fd_fro = fd_residual(x_hat, tau, Hf, Uf)
    print("MEASUREMENT 1 - squared residual of the raw fields (no network)")
    print("  field       mean          median        p90")
    for nm, r in (("reference", fd_ref), ("frozen", fd_fro)):
        print(f"  {nm:<10s}  {r['mean']:.4e}   {r['median']:.4e}   {r['p90']:.4e}")
    print("  ratio frozen/reference:  "
          + "   ".join(f"{kk}={fd_fro[kk]/fd_ref[kk]:.2f}" for kk in ("mean", "median", "p90")),
          flush=True)

    # ---------------- measurement 2: the networks, fit pushed to convergence in stages
    res, sol = p4.load(seed=a.seed)
    k = min(int(a.t0 / res["dt"]), len(sol.nets) - 1)
    net_trained = sol.nets[k]
    X, T = grid(dt_hat)
    L_tr = pde_loss(net_trained, X, T)
    D_tr = data_loss(net_trained, probes, dt_hat, a.t0)

    print("\nMEASUREMENT 2 - the same physics loss on networks, by fit quality")
    print("  stage            fit RMSE h / u         L_pde(cor)   L_pde(fro)   L_pde(train)"
          "   train/cor  frozen/cor")
    net_c = net_f = None
    stages = []
    for adam, lbfgs in FIT_STAGES:
        net_c, ec_h, ec_u = fit_field(x_hat, tau, H, U, dt_hat, adam, lbfgs, a.seed, net=net_c)
        net_f, ef_h, ef_u = fit_field(x_hat, tau, Hf, Uf, dt_hat, adam, lbfgs, a.seed, net=net_f)
        Lc, Lf = pde_loss(net_c, X, T), pde_loss(net_f, X, T)
        stages.append(dict(adam=adam, lbfgs=lbfgs, fit_cor=(ec_h, ec_u), fit_fro=(ef_h, ef_u),
                           L_cor=Lc, L_fro=Lf))
        print(f"  {adam:5d}A+{lbfgs:4d}L   {ec_h*1000:5.2f} mm / {ec_u*1000:6.1f} mm/s    "
              f"{Lc:.3e}    {Lf:.3e}    {L_tr:.3e}    {L_tr/Lc:8.3f}   {Lf/Lc:8.3f}",
              flush=True)

    Dc = data_loss(net_c, probes, dt_hat, a.t0)
    Df = data_loss(net_f, probes, dt_hat, a.t0)
    tot = lambda L, D: L + 20.0 * D
    tc = tot(stages[-1]["L_cor"], Dc)
    print(f"\n  with four point observations of the reference added (weight 20):")
    print(f"    correct {tc:.4e}   frozen {tot(stages[-1]['L_fro'], Df):.4e} "
          f"({tot(stages[-1]['L_fro'], Df)/tc:.2f} x)   trained {tot(L_tr, D_tr):.4e} "
          f"({tot(L_tr, D_tr)/tc:.2f} x)", flush=True)

    # ---------------- slices
    alphas = np.linspace(0.0, 1.4, 15)
    L_alpha = [pde_loss(Scaled(net_c, float(al)), X, T) for al in alphas]
    i1 = int(np.argmin(np.abs(alphas - 1.0)))
    print(f"\nmomentum scaling on the correct state: L_pde(0)/L_pde(1) = {L_alpha[0]/L_alpha[i1]:.2f}")

    ss = np.linspace(0.0, 1.0, 11)
    L_path = [pde_loss(interpolate(net_c, net_f, float(s), dt_hat), X, T) for s in ss]
    print(f"linear path correct -> frozen: peak {max(L_path)/L_path[0]:.2f} x, "
          f"end {L_path[-1]/L_path[0]:.2f} x", flush=True)

    Path("results").mkdir(exist_ok=True)
    json.dump(dict(t0=a.t0, dt=a.dt, seed=a.seed, window=k, fd_reference=fd_ref, fd_frozen=fd_fro,
                   stages=stages, L_trained=L_tr, D_trained=D_tr, D_cor=Dc, D_fro=Df,
                   alphas=alphas.tolist(), L_alpha=L_alpha, s=ss.tolist(), L_path=L_path,
                   cpu_s=time.perf_counter() - t_start),
              open(f"results/landscape_test4_t{a.t0:g}_seed{a.seed}.json", "w"))
    torch.save(net_c.state_dict(), f"results/landscape_t{a.t0:g}_correct.pth")
    torch.save(net_f.state_dict(), f"results/landscape_t{a.t0:g}_frozen.pth")
    print(f"\ndone in {time.perf_counter()-t_start:.0f} s", flush=True)
