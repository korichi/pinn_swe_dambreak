"""Test 2 - dam break over a triangular bump, 1D PINN trained without any data.

This is the first case with a variable bed, bottom friction and a wet/dry front, so three
ingredients are added to the Test 1 formulation:

  * bed slope and Manning friction in the momentum residual, written with the same hydraulic
    radius as the finite-volume reference so that both solve identical equations;
  * a mass *budget* instead of a mass constraint: the domain is open at the downstream end, so
    the constraint imposed is dM/dt + q_out = 0 rather than M = M0;
  * no downstream boundary condition. The outflow is supercritical while the front leaves the
    flume, and a supercritical outlet needs none.

Everything is written in the non-dimensional variables x/L, t*c0/L, h/h0, u/c0 with h0 the
reservoir depth and L the flume length, so all loss terms are O(1).

Measurements are used for evaluation only; the loss contains no data term.

Usage: python pinn_test2.py [--variant dry] [--t-end 20] [--epochs 15000] [--seed 0]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from swe_core import G, BUMP, bump_bed, bump_initial_depth, fv_solve, load_long_csv, DATA_DIR, OUT_DIR

# ---------------------------------------------------------------- scales
X_MIN, X_MAX = BUMP["x_min"], BUMP["x_max"]
L_REF = X_MAX - X_MIN                 # 38 m
H_REF = BUMP["h_res"]                 # 0.75 m
C_REF = np.sqrt(G * H_REF)            # 2.713 m/s
T_REF = L_REF / C_REF                 # 14.0 s
GATE_HAT = (BUMP["gate"] - X_MIN) / L_REF
B_HAT = BUMP["width"] / H_REF         # rectangular channel width, non-dimensional
R_FLOOR = 1e-3                        # keeps the friction term finite as h -> 0


def to_hat(x_m):
    return (np.asarray(x_m, float) - X_MIN) / L_REF


def bed_hat_np(x_hat):
    return bump_bed(np.asarray(x_hat, float) * L_REF + X_MIN) / H_REF


class PINN(nn.Module):
    """Fully connected tanh network: (x_hat, t_hat) -> (h_hat, u_hat), with h_hat >= 0."""

    def __init__(self, width=80, depth=5, t_hat=1.0):
        super().__init__()
        self.t_hat = t_hat
        dims = [2] + [width] * depth + [2]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight); nn.init.zeros_(layer.bias)

    def forward(self, x, t):
        y = torch.cat([2 * x - 1, 2 * t / self.t_hat - 1], 1)
        for layer in self.layers[:-1]:
            y = torch.tanh(layer(y))
        y = self.layers[-1](y)
        return nn.functional.softplus(y[:, :1]), y[:, 1:2]


def d(f, x):
    return torch.autograd.grad(f, x, torch.ones_like(f), create_graph=True)[0]


def bed_hat_torch(x):
    """Bed elevation z/h0 of the triangular bump, from the non-dimensional abscissa."""
    xm = x * L_REF + X_MIN
    up = (xm - BUMP["bump_start"]) / (BUMP["bump_top"] - BUMP["bump_start"])
    dn = (BUMP["bump_end"] - xm) / (BUMP["bump_end"] - BUMP["bump_top"])
    return BUMP["bump_height"] * torch.clamp(torch.minimum(up, dn), min=0.0) / H_REF


CREST_HAT = (BUMP["bump_top"] - X_MIN) / L_REF


def initial_h_hat(x, variant):
    """Initial depth. dry: empty downstream. wet1/wet2: tail water behind the crest."""
    h = torch.where(x <= GATE_HAT, torch.ones_like(x), torch.zeros_like(x))
    if variant in ("wet1", "wet2"):
        tail = BUMP["tail_water"] / H_REF - bed_hat_torch(x)
        h = torch.where(x > CREST_HAT, torch.clamp(tail, min=0.0), h)
    return h


def bed_slope_torch(x):
    """d(z_hat)/d(x_hat) of the triangular bump: piecewise constant, zero outside."""
    xm = x * L_REF + X_MIN
    up = (xm >= BUMP["bump_start"]) & (xm < BUMP["bump_top"])
    dn = (xm >= BUMP["bump_top"]) & (xm <= BUMP["bump_end"])
    s_up = BUMP["bump_height"] / (BUMP["bump_top"] - BUMP["bump_start"])   # dz/dx, dimensional
    s_dn = -BUMP["bump_height"] / (BUMP["bump_end"] - BUMP["bump_top"])
    slope = torch.where(up, torch.full_like(x, s_up), torch.zeros_like(x))
    slope = torch.where(dn, torch.full_like(x, s_dn), slope)
    return slope * L_REF / H_REF                                            # to non-dimensional


def pde_residuals(net, x, t, eps, c_friction):
    """Conservative-form residuals with bed slope and Manning friction."""
    x.requires_grad_(True); t.requires_grad_(True)
    h, u = net(x, t)
    q = h * u
    r_mass = d(h, t) + d(q, x)

    radius = B_HAT * h / (B_HAT + 2 * h)                 # rectangular hydraulic radius
    friction = c_friction * h * torch.abs(u) * u / torch.clamp(radius, min=R_FLOOR) ** (4.0 / 3.0)
    r_mom = d(q, t) + d(q * u + 0.5 * h * h, x) + h * bed_slope_torch(x) + friction

    weight = (1.0 / (1.0 + eps * torch.relu(-d(u, x)))).detach()
    return weight * r_mass, weight * r_mom


def initial_points(n, gen, variant="dry"):
    """Half uniform, half clustered on the gate, where the initial condition jumps."""
    x_uniform = torch.rand(n // 2, 1, generator=gen)
    x_gate = (GATE_HAT + 0.03 * torch.randn(n - n // 2, 1, generator=gen)).clamp(0, 1)
    x = torch.cat([x_uniform, x_gate])
    return x, torch.zeros_like(x), initial_h_hat(x, variant)


def loss_terms(net, gen, n_f, n_ic, n_bc, n_mass, eps, c_friction, xq, wq, m0, t_hat,
               variant="dry"):
    # --- PDE residual on fresh collocation points
    x = torch.rand(n_f, 1, generator=gen)
    t = torch.rand(n_f, 1, generator=gen) * t_hat
    r_mass, r_mom = pde_residuals(net, x, t, eps, c_friction)
    l_pde = (r_mass ** 2).mean() + (r_mom ** 2).mean()

    # --- initial condition: reservoir full, downstream dry, water at rest
    x0, t0, h0 = initial_points(n_ic, gen, variant)
    h, u = net(x0, t0)
    l_ic = ((h - h0) ** 2).mean() + ((h * u) ** 2).mean() + (u ** 2).mean()

    # --- upstream wall: no discharge through it.
    # dry test: nothing downstream, the outlet is a supercritical free overfall.
    # wet tests: the downstream end is closed, so it carries a wall condition too.
    tb = torch.rand(n_bc, 1, generator=gen) * t_hat
    h_w, u_w = net(torch.zeros_like(tb), tb)
    l_bc = ((h_w * u_w) ** 2).mean()
    if variant in ("wet1", "wet2"):
        h_d, u_d = net(torch.ones_like(tb), tb)
        l_bc = l_bc + ((h_d * u_d) ** 2).mean()

    # --- global mass budget: dM/dt + q_out = 0
    tm = (torch.rand(n_mass, 1, generator=gen) * t_hat).requires_grad_(True)
    hm, _ = net(xq.repeat(n_mass, 1), tm.repeat_interleave(len(xq), 0))
    mass = (hm.view(n_mass, -1) * wq.view(1, -1)).sum(1, keepdim=True)
    dmdt = d(mass, tm)
    h_out, u_out = net(torch.ones_like(tm), tm)
    l_mass = ((dmdt + h_out * u_out) ** 2).mean()

    return l_pde, l_ic, l_bc, l_mass


def train(variant="dry", t_end=20.0, epochs=15000, lbfgs=300, seed=0, eps=0.1, threads=1,
          width=80, depth=5, n_f=6000, n_ic=1500, n_bc=400, n_mass=8,
          w_pde=1.0, w_ic=20.0, w_bc=10.0, w_mass=10.0, out_dir=OUT_DIR, tag="", verbose=True):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    t_hat = t_end / T_REF
    c_friction = G * BUMP["n_bed"] ** 2 * L_REF / H_REF ** (4.0 / 3.0)
    net = PINN(width=width, depth=depth, t_hat=t_hat)
    n_params = sum(p.numel() for p in net.parameters())

    nq = 401
    xq = torch.linspace(0, 1, nq).view(-1, 1)
    wq = torch.full((nq,), 1.0 / (nq - 1)); wq[0] = wq[-1] = 0.5 / (nq - 1)
    xq_dense = torch.linspace(0, 1, 2001).view(-1, 1)
    m0 = float(initial_h_hat(xq_dense, variant).mean())   # non-dimensional initial mass

    kwargs = dict(n_f=n_f, n_ic=n_ic, n_bc=n_bc, n_mass=n_mass, eps=eps,
                  c_friction=c_friction, xq=xq, wq=wq, m0=m0, t_hat=t_hat,
                  variant=variant)
    weights = [w_pde, w_ic, w_bc, w_mass]
    total = lambda parts: sum(w * p for w, p in zip(weights, parts))

    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.02 ** (1.0 / epochs))

    history = []; t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        parts = loss_terms(net, gen, **kwargs)
        loss = total(parts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step(); sched.step()
        if ep % 100 == 0 or ep == 1:
            history.append([ep, loss.item()] + [p.item() for p in parts])
        if verbose and (ep % 1000 == 0 or ep == 1):
            print(f"  Adam {ep:6d}  total={loss.item():.3e}  pde={parts[0].item():.3e}  "
                  f"ic={parts[1].item():.3e}  bc={parts[2].item():.3e}  mass={parts[3].item():.3e}  "
                  f"[{time.perf_counter() - t0:.0f} s]", flush=True)
    cpu_adam = time.perf_counter() - t0

    if lbfgs > 0:
        state = gen.get_state()
        opt2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, history_size=50,
                                 line_search_fn="strong_wolfe",
                                 tolerance_grad=1e-9, tolerance_change=1e-12)

        def closure():
            gen.set_state(state)
            opt2.zero_grad()
            loss = total(loss_terms(net, gen, **kwargs))
            loss.backward()
            return loss

        opt2.step(closure)
        gen.set_state(state)
        parts = loss_terms(net, gen, **kwargs)
        if verbose:
            print(f"  L-BFGS done  total={total(parts).item():.3e}  pde={parts[0].item():.3e}  "
                  f"ic={parts[1].item():.3e}  mass={parts[3].item():.3e}", flush=True)
    cpu = time.perf_counter() - t0

    name = f"test2_{variant}_t{int(t_end)}{tag}_seed{seed}"
    Path(out_dir).mkdir(exist_ok=True)
    torch.save(net.state_dict(), Path(out_dir) / f"{name}.pth")
    res = dict(case="bump", variant=variant, t_end=t_end, seed=seed, epochs=epochs, lbfgs=lbfgs,
               n_params=n_params, cpu_s=cpu, cpu_adam_s=cpu_adam, threads=threads, eps=eps,
               width=width, depth=depth, points=dict(n_f=n_f, n_ic=n_ic, n_bc=n_bc, n_mass=n_mass),
               weights=dict(pde=w_pde, ic=w_ic, bc=w_bc, mass=w_mass),
               c_friction=c_friction, history=history, name=name)
    json.dump(res, open(Path(out_dir) / f"{name}.json", "w"))
    return res, net


def predict(net, x_m, t_s):
    """Dimensional prediction h (m), u (m/s) on a numpy grid of positions x_m at time t_s."""
    with torch.no_grad():
        h, u = net(torch.tensor(to_hat(x_m), dtype=torch.float32).view(-1, 1),
                   torch.full((len(np.atleast_1d(x_m)), 1), t_s / T_REF))
    return h.numpy().ravel() * H_REF, u.numpy().ravel() * C_REF


def gauge_series(net, x_m, times):
    """Depth at one gauge over a list of times."""
    return np.array([predict(net, np.array([x_m]), t)[0][0] for t in times])


def reference(variant="dry", t_end=20.0, nx=760):
    """Finite-volume reference on the same case, probed at that variant's own gauges."""
    bc = ("wall", "open") if variant == "dry" else ("wall", "wall")
    gauges = sorted(float(g[1:]) for g in load_long_csv(Path(DATA_DIR) / f"bump_{variant}.csv"))
    return fv_solve(np.linspace(X_MIN, X_MAX, nx + 1), bump_bed,
                    lambda x: bump_initial_depth(x, variant), t_end=t_end,
                    n_manning=BUMP["n_bed"], width=BUMP["width"], bc=bc,
                    gauges=gauges, dt_gauge=0.05, out_times=[1.0, 2.0, 5.0, 10.0, 15.0, 20.0])


def evaluate(net, res, variant="dry", t_end=20.0, verbose=True):
    """PINN against the finite-volume reference and against the measurements."""
    fv = reference(variant, t_end)
    exp = load_long_csv(Path(DATA_DIR) / f"bump_{variant}.csv")
    res["metrics_vs_fv"], res["metrics_vs_exp"] = {}, {}

    if verbose:
        print(f"{'gauge':>6s} {'x (m)':>7s} {'RMSE vs FV':>12s} {'RMSE vs exp':>13s} {'FV vs exp':>11s}")
    for g, (t_exp, h_exp) in exp.items():
        xg = float(g[1:])
        window = t_exp <= t_end
        if window.sum() < 5:
            continue
        te, he = t_exp[window], h_exp[window]
        h_pinn = gauge_series(net, xg, te)
        t_fv, h_fv = fv["gauges"][xg]
        h_fv_i = np.interp(te, t_fv, h_fv)
        rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
        res["metrics_vs_fv"][g] = rmse(h_pinn, h_fv_i)
        res["metrics_vs_exp"][g] = rmse(h_pinn, he)
        if verbose:
            print(f"{g:>6s} {xg:7.1f} {res['metrics_vs_fv'][g]:12.4f} "
                  f"{res['metrics_vs_exp'][g]:13.4f} {rmse(h_fv_i, he):11.4f}")

    # profile error against the finite-volume reference
    res["profile_rmse"] = {}
    for t in sorted(fv["snapshots"]):
        if t > t_end:
            continue
        h_fv, _ = fv["snapshots"][t]
        h_pinn, _ = predict(net, fv["x"], t)
        res["profile_rmse"][str(t)] = float(np.sqrt(np.mean((h_pinn - h_fv) ** 2)))
    if verbose:
        print("profile RMSE vs FV (m):",
              {k: round(v, 4) for k, v in res["profile_rmse"].items()})

    # mass budget: M(t) + outflow should stay at M0
    x = np.linspace(X_MIN, X_MAX, 2001)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    M0 = trapz(bump_initial_depth(x, variant), x)
    times = np.linspace(0, t_end, 41)
    M = np.array([trapz(predict(net, x, t)[0], x) for t in times])
    h_out = np.array([predict(net, np.array([X_MAX]), t)[0][0] for t in times])
    u_out = np.array([predict(net, np.array([X_MAX]), t)[1][0] for t in times])
    outflow = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(times) * (h_out[1:] * u_out[1:] + h_out[:-1] * u_out[:-1]))])
    res["mass_times"] = times.tolist()
    res["mass_error"] = ((M + outflow - M0) / M0).tolist()
    if verbose:
        print(f"mass budget |M + outflow - M0| / M0: max {np.max(np.abs(res['mass_error'])):.4f}, "
              f"at t = {t_end} s: {res['mass_error'][-1]:+.4f}")
    return res, fv, exp


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="dry")
    p.add_argument("--t-end", type=float, default=20.0)
    p.add_argument("--epochs", type=int, default=15000)
    p.add_argument("--lbfgs", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=80)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--n-f", type=int, default=6000)
    p.add_argument("--w-mass", type=float, default=10.0)
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--tag", default="")
    a = p.parse_args()

    print(f"Test 2 - bump, variant {a.variant}, window 0-{a.t_end:.0f} s, "
          f"{a.epochs} Adam epochs + {a.lbfgs} L-BFGS, seed {a.seed}")
    res, net = train(variant=a.variant, t_end=a.t_end, epochs=a.epochs, lbfgs=a.lbfgs, seed=a.seed,
                     eps=a.eps, threads=a.threads, width=a.width, depth=a.depth, n_f=a.n_f,
                     w_mass=a.w_mass, tag=a.tag)
    print(f"parameters={res['n_params']}  training={res['cpu_s']:.0f} s")
    res, fv, exp = evaluate(net, res, a.variant, a.t_end)
    json.dump(res, open(Path(OUT_DIR) / f"{res['name']}.json", "w"))
    print(f"FV reference: {fv['cpu_s']:.2f} s, {fv['n_steps']} steps")
