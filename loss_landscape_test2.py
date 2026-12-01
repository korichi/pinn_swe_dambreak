"""Loss-landscape diagnostic for Test 2, wet2 variant.

Companion to loss_landscape_test4.py, written to answer one question: is the mechanism found in
the constriction -- a loss that cannot distinguish the correct solution from one that abandons a
small part of the domain -- also at work on the triangular bump, or is it peculiar to Test 4?

The failure here looks the same from the outside. Over 14 <= t <= 16 s the reference shows the
depth on the downstream face of the bump swinging from 0.064 to 0.141 m as the bore passes, and
the trained network stays flat near 0.06 m. Downstream of the crest its profile RMSE against the
reference is 0.086 m, four times the amplitude of the oscillation it is missing.

The three states compared, and the two measurements made on them, follow
loss_landscape_test4.py exactly, so that the two cases produce comparable numbers:

  CORRECT   a network fitted to the finite-volume reference over the window
  STEADY    a network fitted to the same field with everything downstream of the crest replaced
            by its time average over the window -- the transient and the seiche removed, the mean
            level kept. This is "settles on a plateau" in its pure form.
  TRAINED   the network actually trained in Section 4.3.2

Measurement 1 evaluates the Saint-Venant residual on the raw fields by central differences, with
no network and therefore no fitting error. Measurement 2 evaluates the residual term of the
training loss on networks fitted to each field, which is what the optimiser sees, with the fit
pushed to convergence in stages so that a ratio that drifts can be told from one that has settled.

No measurement enters any loss: the reference is a solution of the same equations.

Usage: python loss_landscape_test2.py [--t0 14.0] [--dt 2.0] [--seed 0]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

import pinn_test2 as p2
import pinn_test2_seq as p2s
from pinn_test2 import PINN, L_REF, H_REF, C_REF, T_REF, B_HAT, R_FLOOR, to_hat, pde_residuals
from swe_core import BUMP, bump_bed, bump_initial_depth, fv_solve

EPS = 0.1
C_FRICTION = 9.81 * BUMP["n_bed"] ** 2 * L_REF / H_REF ** (4.0 / 3.0)
N_X, N_T = 400, 41
FIT_STAGES = [(1500, 0), (3000, 400), (6000, 1000), (4000, 1500), (4000, 1500)]
X_CUT = BUMP["bump_top"]          # the crest: G14, G15 and G20 lie downstream of it
BLEND = 0.5                       # m, smooth junction so no artificial discontinuity is created


def reference_window(t0, dt, n_snap=41, nx=760):
    times = np.linspace(t0, t0 + dt, n_snap)
    out = fv_solve(np.linspace(p2.X_MIN, p2.X_MAX, nx + 1), bump_bed,
                   lambda x: bump_initial_depth(x, "wet2"), t_end=t0 + dt,
                   n_manning=BUMP["n_bed"], width=BUMP["width"], bc=("wall", "wall"),
                   out_times=list(times), dt_gauge=0.05,
                   gauges=[4.0, 10.0, 13.0, 14.0, 15.0, 20.0])
    keys = sorted(out["snapshots"])
    H = np.stack([out["snapshots"][k][0] for k in keys])
    U = np.stack([out["snapshots"][k][1] for k in keys])
    return out["x"], (np.array(keys) - t0) / T_REF, H / H_REF, U / C_REF, out


def steady_downstream(x_m, H, U):
    """The reference with the time variation removed downstream of the crest."""
    keep = 0.5 * (1.0 - np.tanh((x_m - X_CUT) / BLEND))        # 1 upstream, 0 downstream
    return (keep * H + (1 - keep) * H.mean(0, keepdims=True),
            keep * U + (1 - keep) * U.mean(0, keepdims=True))


def fd_residual(x_m, tau, H, U):
    """Squared residual of the Test 2 operator on a field, by central differences."""
    x_hat = to_hat(x_m)
    dx = float(x_hat[1] - x_hat[0]); dt = float(tau[1] - tau[0])
    slope = np.gradient(bump_bed(x_m), x_m) * L_REF / H_REF     # dz_hat/dx_hat
    Q = H * U
    r_mass = np.gradient(H, dt, axis=0) + np.gradient(Q, dx, axis=1)
    radius = B_HAT * H / (B_HAT + 2 * H)
    friction = C_FRICTION * H * np.abs(U) * U / np.clip(radius, R_FLOOR, None) ** (4.0 / 3.0)
    r_mom = (np.gradient(Q, dt, axis=0) + np.gradient(Q * U + 0.5 * H * H, dx, axis=1)
             + H * slope + friction)
    w = 1.0 / (1.0 + EPS * np.maximum(-np.gradient(U, dx, axis=1), 0.0))
    core = ((w * r_mass) ** 2 + (w * r_mom) ** 2)[1:-1, 1:-1]
    return dict(mean=float(core.mean()), median=float(np.median(core)),
                p90=float(np.percentile(core, 90)))


def fit_field(x_m, tau, H, U, dt_hat, adam, lbfgs, seed=0, net=None, width=80, depth=5,
              lr=3e-3):
    if net is None:
        torch.manual_seed(seed)
        net = PINN(width=width, depth=depth, t_hat=dt_hat)
    xx, tt = np.meshgrid(to_hat(x_m), tau, indexing="xy")
    X = torch.tensor(xx.reshape(-1, 1), dtype=torch.float32)
    T = torch.tensor(tt.reshape(-1, 1), dtype=torch.float32)
    Ht = torch.tensor(H.reshape(-1, 1), dtype=torch.float32)
    Ut = torch.tensor(U.reshape(-1, 1), dtype=torch.float32)

    def mse():
        h, u = net(X, T)
        return (((h - Ht) ** 2).mean() + ((h * u - Ht * Ut) ** 2).mean()
                + 0.1 * ((u - Ut) ** 2).mean())

    if adam:
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1.0 / adam))
        for _ in range(adam):
            opt.zero_grad(); mse().backward(); opt.step(); sch.step()
    if lbfgs:
        o2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, history_size=50,
                               line_search_fn="strong_wolfe",
                               tolerance_grad=1e-12, tolerance_change=1e-15)

        def closure():
            o2.zero_grad(); l = mse(); l.backward(); return l
        o2.step(closure)
    net.eval()
    with torch.no_grad():
        h, u = net(X, T)
        return (net, float(torch.sqrt(((h - Ht) ** 2).mean())) * H_REF,
                float(torch.sqrt(((u - Ut) ** 2).mean())) * C_REF)


def grid(dt_hat):
    x = torch.linspace(0.005, 0.995, N_X)
    t = torch.linspace(0.0, dt_hat, N_T)
    xx, tt = torch.meshgrid(x, t, indexing="ij")
    return xx.reshape(-1, 1).clone(), tt.reshape(-1, 1).clone()


def pde_loss(net, X, T):
    r1, r2 = pde_residuals(net, X.clone(), T.clone(), EPS, C_FRICTION)
    return float(((r1 ** 2).mean() + (r2 ** 2).mean()).detach())


def data_loss(net, out, dt_hat, t0, n_t=25):
    tot = 0.0
    for xg, (tg, hg) in out["gauges"].items():
        tau = torch.linspace(0.0, dt_hat, n_t).view(-1, 1)
        h_ref = torch.tensor(np.interp(tau.numpy().ravel() * T_REF + t0, tg, hg) / H_REF,
                             dtype=torch.float32).view(-1, 1)
        with torch.no_grad():
            h, _ = net(torch.full_like(tau, float(to_hat(xg))), tau)
        tot += float(((h - h_ref) ** 2).mean())
    return tot / len(out["gauges"])


class Scaled(torch.nn.Module):
    def __init__(self, net, alpha):
        super().__init__(); self.net, self.alpha = net, alpha

    def forward(self, x, t):
        h, u = self.net(x, t)
        return h, self.alpha * u


def interpolate(a, b, s, dt_hat, width=80, depth=5):
    net = PINN(width=width, depth=depth, t_hat=dt_hat)
    sa, sb = a.state_dict(), b.state_dict()
    net.load_state_dict({k: (1 - s) * sa[k] + s * sb[k] for k in sa})
    net.eval(); return net


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", type=float, default=14.0)
    ap.add_argument("--dt", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--stages", type=int, default=4)
    ap.add_argument("--first-stage", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dt_hat = a.dt / T_REF
    t_start = time.perf_counter()
    print(f"Test 2 wet2, window [{a.t0:g}, {a.t0 + a.dt:g}] s\n", flush=True)

    x_m, tau, H, U, out = reference_window(a.t0, a.dt)
    Hs, Us = steady_downstream(x_m, H, U)
    face = (x_m > 13.5) & (x_m < 16.5)
    print(f"reference on the downstream face: {H[:, face].min()*H_REF:.4f} to "
          f"{H[:, face].max()*H_REF:.4f} m; with the transient removed it is steady at "
          f"{Hs[:, face].mean()*H_REF:.4f} m\n", flush=True)

    fd_ref, fd_std = fd_residual(x_m, tau, H, U), fd_residual(x_m, tau, Hs, Us)
    print("MEASUREMENT 1 - squared residual of the raw fields (no network)")
    print("  field       mean          median        p90")
    for nm, r in (("reference", fd_ref), ("steady", fd_std)):
        print(f"  {nm:<10s}  {r['mean']:.4e}   {r['median']:.4e}   {r['p90']:.4e}")
    print("  ratio steady/reference:  "
          + "   ".join(f"{k}={fd_std[k]/fd_ref[k]:.2f}" for k in ("mean", "median", "p90")),
          flush=True)

    res, sol = p2s.load_sequential(n_windows=15, dt=2.0, seed=a.seed, variant="wet2")
    k = min(int(a.t0 / res["dt"]), len(sol.nets) - 1)
    net_tr = sol.nets[k]
    X, T = grid(dt_hat)
    L_tr, D_tr = pde_loss(net_tr, X, T), data_loss(net_tr, out, dt_hat, a.t0)

    print(f"\nMEASUREMENT 2 - the same physics loss on networks (trained = window {k})")
    print("  stage            fit RMSE h / u         L_pde(cor)   L_pde(std)   L_pde(train)"
          "   train/cor  steady/cor")
    net_c = net_s = None
    rows = []
    if a.resume:
        prev = json.load(open(f"results/landscape_test2wet2_t{a.t0:g}_seed{a.seed}.json"))
        rows = list(prev["stages"])
        for tag in ("correct", "steady"):
            n = PINN(width=80, depth=5, t_hat=dt_hat)
            n.load_state_dict(torch.load(f"results/landscape_t2_t{a.t0:g}_{tag}.pth",
                                         weights_only=True))
            n.eval()
            if tag == "correct":
                net_c = n
            else:
                net_s = n
        for r in rows:
            print(f"  (repris)        {r['fit_cor'][0]*1000:5.2f} mm / "
                  f"{r['fit_cor'][1]*1000:6.2f} mm/s    {r['L_cor']:.3e}    {r['L_std']:.3e}"
                  f"    {L_tr:.3e}    {L_tr/r['L_cor']:8.3f}   {r['L_std']/r['L_cor']:8.3f}")
    for adam, lbfgs in FIT_STAGES[a.first_stage:a.stages]:
        lr = 3e-3 if net_c is None else 3e-4
        net_c, ec_h, ec_u = fit_field(x_m, tau, H, U, dt_hat, adam, lbfgs, a.seed, net=net_c, lr=lr)
        net_s, es_h, es_u = fit_field(x_m, tau, Hs, Us, dt_hat, adam, lbfgs, a.seed, net=net_s, lr=lr)
        Lc, Ls = pde_loss(net_c, X, T), pde_loss(net_s, X, T)
        rows.append(dict(adam=adam, lbfgs=lbfgs, fit_cor=(ec_h, ec_u), fit_std=(es_h, es_u),
                         L_cor=Lc, L_std=Ls))
        print(f"  {adam:5d}A+{lbfgs:4d}L   {ec_h*1000:5.2f} mm / {ec_u*1000:6.2f} mm/s    "
              f"{Lc:.3e}    {Ls:.3e}    {L_tr:.3e}    {L_tr/Lc:8.3f}   {Ls/Lc:8.3f}", flush=True)

    Dc, Ds = data_loss(net_c, out, dt_hat, a.t0), data_loss(net_s, out, dt_hat, a.t0)
    Lc, Ls = rows[-1]["L_cor"], rows[-1]["L_std"]
    print(f"\n  data term at the six gauges: correct {Dc:.3e}  steady {Ds:.3e}  trained {D_tr:.3e}")
    for w in (0, 20, 100, 1000):
        print(f"    weight {w:5d}:  steady/correct {(Ls+w*Ds)/(Lc+w*Dc):6.2f}   "
              f"trained/correct {(L_tr+w*D_tr)/(Lc+w*Dc):6.2f}")

    alphas = np.linspace(0.0, 1.4, 15)
    L_alpha = [pde_loss(Scaled(net_c, float(al)), X, T) for al in alphas]
    i1 = int(np.argmin(np.abs(alphas - 1.0)))
    ss = np.linspace(0.0, 1.0, 21)
    L_path = [pde_loss(interpolate(net_c, net_s, float(s), dt_hat), X, T) for s in ss]
    print(f"\nmomentum scaling L(0)/L(1) = {L_alpha[0]/L_alpha[i1]:.1f}")
    print(f"linear path: peak {max(L_path)/L_path[0]:.1f} x, end {L_path[-1]/L_path[0]:.2f} x",
          flush=True)

    Path("results").mkdir(exist_ok=True)
    json.dump(dict(case="bump_wet2", t0=a.t0, dt=a.dt, seed=a.seed, window=k,
                   fd_reference=fd_ref, fd_steady=fd_std, stages=rows,
                   L_trained=L_tr, D=dict(correct=Dc, steady=Ds, trained=D_tr),
                   alphas=alphas.tolist(), L_alpha=L_alpha, s=ss.tolist(), L_path=L_path,
                   cpu_s=time.perf_counter() - t_start),
              open(f"results/landscape_test2wet2_t{a.t0:g}_seed{a.seed}.json", "w"))
    torch.save(net_c.state_dict(), f"results/landscape_t2_t{a.t0:g}_correct.pth")
    torch.save(net_s.state_dict(), f"results/landscape_t2_t{a.t0:g}_steady.pth")
    print(f"\ndone in {time.perf_counter()-t_start:.0f} s", flush=True)
