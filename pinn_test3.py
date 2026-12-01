"""Test 3 - two-dimensional partial dam break, PINN trained without any data.

Two features of this case force the formulation:

  * **A thin impermeable wall.** The dam is a wall of zero thickness at x = 1 m, pierced by a
    0.4 m breach. The depth is discontinuous across it. A single smooth network cannot represent
    that, so the domain is split in two - reservoir and floodplain - with one network each. They
    meet only on the dam line: across the solid part each side sees a wall (hu = 0), and across
    the breach the two solutions are matched.

  * **A dry floodplain.** h = 0 downstream at t = 0, so the depth is produced by a softplus and
    the velocity there is unconstrained until water arrives.

Non-dimensional variables: x/L, y/L with the same L = 4 m so the equations stay isotropic,
t c0 / L, h/h0, (u, v)/c0, with h0 = 0.6 m and c0 = sqrt(g h0).

The loss carries the PDE residual, the initial condition, the walls, the breach matching and a
global mass budget dM/dt + outflow = 0. Measurements are used for evaluation only.

Usage: python pinn_test3.py [--n-windows 4] [--dt 0.5] [--epochs-per-window 3000]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cases_partial import PARTIAL, GAUGES

G = 9.81
L_REF = PARTIAL["lx"]                       # 4 m, used for x and y alike
H_REF = PARTIAL["h_res"]                    # 0.6 m
C_REF = float(np.sqrt(G * H_REF))
T_REF = L_REF / C_REF
X_DAM = PARTIAL["x_dam"] / L_REF            # 0.25
Y_MAX = PARTIAL["ly"] / L_REF               # 0.5
BR = (PARTIAL["breach"][0] / L_REF, PARTIAL["breach"][1] / L_REF)   # (0.2, 0.3)


class Net(nn.Module):
    """(x, y, t) -> (h >= 0, u, v) on one subdomain, inputs mapped to [-1, 1]."""

    def __init__(self, x_lo, x_hi, t_hat, width=64, depth=5):
        super().__init__()
        self.register_buffer("lo", torch.tensor([x_lo, 0.0, 0.0], dtype=torch.float32))
        self.register_buffer("hi", torch.tensor([float(x_hi), float(Y_MAX), float(t_hat)],
                                                dtype=torch.float32))
        dims = [3] + [width] * depth + [3]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight); nn.init.zeros_(layer.bias)

    def forward(self, x, y, t):
        z = torch.cat([x, y, t], 1)
        z = 2 * (z - self.lo) / (self.hi - self.lo) - 1
        for layer in self.layers[:-1]:
            z = torch.tanh(layer(z))
        z = self.layers[-1](z)
        return nn.functional.softplus(z[:, :1]), z[:, 1:2], z[:, 2:3]


def d(f, x):
    return torch.autograd.grad(f, x, torch.ones_like(f), create_graph=True)[0]


def residuals(net, x, y, t, eps):
    """Conservative-form 2D shallow water residuals, flat frictionless bed."""
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    h, u, v = net(x, y, t)
    hu, hv = h * u, h * v
    r_mass = d(h, t) + d(hu, x) + d(hv, y)
    r_x = d(hu, t) + d(hu * u + 0.5 * h * h, x) + d(hu * v, y)
    r_y = d(hv, t) + d(hu * v, x) + d(hv * v + 0.5 * h * h, y)
    # damp the residual where the flow compresses, as in Tests 1 and 2
    div = d(u, x) + d(v, y)
    w = (1.0 / (1.0 + eps * torch.relu(-div))).detach()
    return w * r_mass, w * r_x, w * r_y


def rand(n, lo, hi, gen):
    return lo + (hi - lo) * torch.rand(n, 1, generator=gen)


def quadrature(nx, ny, x_lo, x_hi):
    """Fixed stratified points and weights for the mass integral over one subdomain."""
    gx = (torch.arange(nx) + 0.5) / nx * (x_hi - x_lo) + x_lo
    gy = (torch.arange(ny) + 0.5) / ny * Y_MAX
    X, Y = torch.meshgrid(gx, gy, indexing="ij")
    w = (x_hi - x_lo) * Y_MAX / (nx * ny)
    return X.reshape(-1, 1), Y.reshape(-1, 1), w


class State:
    """Initial condition of a window: the experiment, or the previous window's final state."""

    def __init__(self, prev=None, dt_hat=None):
        self.prev = prev
        self.dt_hat = dt_hat

    def __call__(self, which, x, y):
        if self.prev is None:
            h = torch.ones_like(x) if which == "res" else torch.zeros_like(x)
            return h, torch.zeros_like(x), torch.zeros_like(x)
        with torch.no_grad():
            h, u, v = self.prev[which](x, y, torch.full_like(x, self.dt_hat))
        return h.detach(), u.detach(), v.detach()


def losses(nets, state, gen, dt_hat, n_f, n_ic, n_bc, n_mass, eps, quad, w_cluster=0.3):
    res, flood = nets["res"], nets["flood"]
    out = {}

    # ---- PDE residual, with extra points clustered around the breach on the floodplain side
    l_pde = 0.0
    for name, net, x_lo, x_hi in [("res", res, 0.0, X_DAM), ("flood", flood, X_DAM, 1.0)]:
        n_cl = int(n_f * w_cluster) if name == "flood" else 0
        x = rand(n_f - n_cl, x_lo, x_hi, gen)
        y = rand(n_f - n_cl, 0.0, Y_MAX, gen)
        if n_cl:
            x = torch.cat([x, (X_DAM + 0.08 * torch.rand(n_cl, 1, generator=gen) ** 2).clamp(x_lo, x_hi)])
            y = torch.cat([y, (0.25 + 0.06 * torch.randn(n_cl, 1, generator=gen)).clamp(0, Y_MAX)])
        t = rand(len(x), 0.0, dt_hat, gen)
        r1, r2, r3 = residuals(net, x, y, t, eps)
        l_pde = l_pde + (r1 ** 2).mean() + (r2 ** 2).mean() + (r3 ** 2).mean()
    out["pde"] = l_pde

    # ---- initial condition
    l_ic = 0.0
    for name, net, x_lo, x_hi in [("res", res, 0.0, X_DAM), ("flood", flood, X_DAM, 1.0)]:
        x = rand(n_ic, x_lo, x_hi, gen); y = rand(n_ic, 0.0, Y_MAX, gen)
        h0, u0, v0 = state(name, x, y)
        h, u, v = net(x, y, torch.zeros_like(x))
        l_ic = l_ic + ((h - h0) ** 2).mean() + ((h * u - h0 * u0) ** 2).mean() \
                    + ((h * v - h0 * v0) ** 2).mean()
    out["ic"] = l_ic

    # ---- solid boundaries: reservoir back wall and side walls (no discharge through them)
    t = rand(n_bc, 0.0, dt_hat, gen)
    y = rand(n_bc, 0.0, Y_MAX, gen)
    h, u, _ = res(torch.zeros_like(t), y, t)
    l_bc = ((h * u) ** 2).mean()
    for yw in (0.0, Y_MAX):
        x = rand(n_bc, 0.0, X_DAM, gen); t2 = rand(n_bc, 0.0, dt_hat, gen)
        h, _, v = res(x, torch.full_like(x, yw), t2)
        l_bc = l_bc + ((h * v) ** 2).mean()
    out["bc"] = l_bc

    # ---- the dam: wall on the solid part, matching across the breach
    t = rand(n_bc, 0.0, dt_hat, gen)
    y_wall = torch.where(torch.rand(n_bc, 1, generator=gen) < 0.5,
                         rand(n_bc, 0.0, BR[0], gen), rand(n_bc, BR[1], Y_MAX, gen))
    xd = torch.full_like(t, X_DAM)
    hR, uR, _ = res(xd, y_wall, t)
    hF, uF, _ = flood(xd, y_wall, t)
    out["wall"] = ((hR * uR) ** 2).mean() + ((hF * uF) ** 2).mean()

    t = rand(n_bc, 0.0, dt_hat, gen)
    y_br = rand(n_bc, BR[0], BR[1], gen)
    xd = torch.full_like(t, X_DAM)
    hR, uR, vR = res(xd, y_br, t)
    hF, uF, vF = flood(xd, y_br, t)
    out["breach"] = ((hR - hF) ** 2).mean() + ((hR * uR - hF * uF) ** 2).mean() \
                  + ((hR * vR - hF * vF) ** 2).mean()

    # ---- global mass budget: dM/dt + outflow through the three open sides = 0
    tm = rand(n_mass, 0.0, dt_hat, gen).requires_grad_(True)
    M = 0.0
    for name, net, (qx, qy, qw) in [("res", res, quad["res"]), ("flood", flood, quad["flood"])]:
        n_q = len(qx)
        h, _, _ = net(qx.repeat(n_mass, 1), qy.repeat(n_mass, 1),
                      tm.repeat_interleave(n_q, 0))
        M = M + h.view(n_mass, n_q).sum(1, keepdim=True) * qw
    nb = 41
    yb = ((torch.arange(nb) + 0.5) / nb * Y_MAX).view(-1, 1)
    xb = ((torch.arange(nb) + 0.5) / nb * (1.0 - X_DAM) + X_DAM).view(-1, 1)
    hq, uq, _ = flood(torch.ones(nb * n_mass, 1), yb.repeat(n_mass, 1),
                      tm.repeat_interleave(nb, 0))
    q_out = (hq * uq).view(n_mass, nb).sum(1, keepdim=True) * (Y_MAX / nb)
    for yw, sgn in ((0.0, -1.0), (Y_MAX, 1.0)):
        hq, _, vq = flood(xb.repeat(n_mass, 1), torch.full((nb * n_mass, 1), yw),
                          tm.repeat_interleave(nb, 0))
        q_out = q_out + sgn * (hq * vq).view(n_mass, nb).sum(1, keepdim=True) * ((1.0 - X_DAM) / nb)
    out["mass"] = ((d(M, tm) + q_out) ** 2).mean()
    return out


WEIGHTS = dict(pde=1.0, ic=20.0, bc=10.0, wall=10.0, breach=10.0, mass=5.0)


def train(n_windows=4, dt=0.5, epochs=3000, lbfgs=150, seed=0, eps=0.1, threads=1,
          width=64, depth=5, n_f=3000, n_ic=1500, n_bc=400, n_mass=4,
          out_dir="results", tag="", verbose=True):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dt_hat = dt / T_REF
    quad = dict(res=quadrature(24, 48, 0.0, X_DAM), flood=quadrature(72, 48, X_DAM, 1.0))

    saved, prev, history = [], None, []
    t0 = time.perf_counter()
    for k in range(n_windows):
        nets = {"res": Net(0.0, X_DAM, dt_hat, width, depth),
                "flood": Net(X_DAM, 1.0, dt_hat, width, depth)}
        if prev is not None:
            for key in nets:
                nets[key].load_state_dict(prev[key].state_dict())
        state = State(prev, dt_hat)
        params = [p for n in nets.values() for p in n.parameters()]
        kw = dict(dt_hat=dt_hat, n_f=n_f, n_ic=n_ic, n_bc=n_bc, n_mass=n_mass, eps=eps, quad=quad)
        total = lambda parts: sum(WEIGHTS[k2] * v for k2, v in parts.items())

        opt = torch.optim.Adam(params, lr=2e-3)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.02 ** (1.0 / epochs))
        for ep in range(1, epochs + 1):
            opt.zero_grad()
            parts = losses(nets, state, gen, **kw)
            loss = total(parts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step(); sched.step()
            if ep % 100 == 0 or ep == 1:
                history.append([k, ep, loss.item()] + [v.item() for v in parts.values()])
            if verbose and (ep % 500 == 0 or ep == 1):
                print(f"  window {k} [{k*dt:.2f}-{(k+1)*dt:.2f} s] Adam {ep:5d} total={loss.item():.3e} "
                      + " ".join(f"{k2}={v.item():.2e}" for k2, v in parts.items())
                      + f"  [{time.perf_counter()-t0:.0f} s]", flush=True)

        if lbfgs > 0:
            st = gen.get_state()
            opt2 = torch.optim.LBFGS(params, max_iter=lbfgs, history_size=50,
                                     line_search_fn="strong_wolfe",
                                     tolerance_grad=1e-9, tolerance_change=1e-12)

            def closure():
                gen.set_state(st)
                opt2.zero_grad()
                l = total(losses(nets, state, gen, **kw))
                l.backward()
                return l
            opt2.step(closure)
            gen.set_state(st)
            if verbose:
                print(f"  window {k} L-BFGS done total={total(losses(nets, state, gen, **kw)).item():.3e}",
                      flush=True)
        for n in nets.values():
            n.eval()
        saved.append(nets)
        prev = nets

    cpu = time.perf_counter() - t0
    name = f"test3_dt{dt:g}x{n_windows}{tag}_seed{seed}"
    Path(out_dir).mkdir(exist_ok=True)
    for k, nets in enumerate(saved):
        for key, n in nets.items():
            torch.save(n.state_dict(), Path(out_dir) / f"{name}_w{k}_{key}.pth")
    res = dict(case="partial", mode="sequential", dt=dt, n_windows=n_windows,
               t_end=dt * n_windows, seed=seed, epochs=epochs, epochs_total=epochs * n_windows,
               lbfgs=lbfgs, cpu_s=cpu, threads=threads, eps=eps, width=width, depth=depth,
               n_params_total=sum(sum(p.numel() for p in n.parameters())
                                  for nets in saved for n in nets.values()),
               points=dict(n_f=n_f, n_ic=n_ic, n_bc=n_bc, n_mass=n_mass),
               weights=WEIGHTS, history=history, name=name)
    json.dump(res, open(Path(out_dir) / f"{name}.json", "w"))
    return res, saved


class Solution:
    """The trained windows seen as one solution, in physical units."""

    def __init__(self, saved, dt):
        self.saved = saved
        self.dt = dt

    def at(self, x_m, y_m, t_s):
        k = min(int(t_s / self.dt), len(self.saved) - 1)
        nets = self.saved[k]
        tau = (t_s - k * self.dt) / T_REF
        x = torch.tensor(np.atleast_1d(x_m) / L_REF, dtype=torch.float32).view(-1, 1)
        y = torch.tensor(np.atleast_1d(y_m) / L_REF, dtype=torch.float32).view(-1, 1)
        t = torch.full_like(x, tau)
        h = np.zeros(len(x)); u = np.zeros(len(x)); v = np.zeros(len(x))
        m = (x <= X_DAM).view(-1)
        with torch.no_grad():
            for key, sel in (("res", m), ("flood", ~m)):
                if sel.any():
                    hh, uu, vv = nets[key](x[sel], y[sel], t[sel])
                    h[sel.numpy()] = hh.numpy().ravel() * H_REF
                    u[sel.numpy()] = uu.numpy().ravel() * C_REF
                    v[sel.numpy()] = vv.numpy().ravel() * C_REF
        return h, u, v

    def gauge(self, x_m, y_m, times):
        return np.array([self.at(np.array([x_m]), np.array([y_m]), t)[0][0] for t in times])


def load(name, n_windows, dt, width=64, depth=5, out_dir="results"):
    dt_hat = dt / T_REF
    saved = []
    for k in range(n_windows):
        nets = {}
        for key, lo, hi in (("res", 0.0, X_DAM), ("flood", X_DAM, 1.0)):
            n = Net(lo, hi, dt_hat, width, depth)
            n.load_state_dict(torch.load(Path(out_dir) / f"{name}_w{k}_{key}.pth",
                                         map_location="cpu", weights_only=True))
            n.eval()
            nets[key] = n
        saved.append(nets)
    return Solution(saved, dt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-windows", type=int, default=4)
    p.add_argument("--dt", type=float, default=0.5)
    p.add_argument("--epochs-per-window", type=int, default=3000)
    p.add_argument("--lbfgs", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--n-f", type=int, default=3000)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    print(f"Test 3 - 2D partial dam break, {a.n_windows} windows of {a.dt} s "
          f"(0-{a.n_windows*a.dt:g} s), {a.epochs_per_window} epochs each", flush=True)
    res, saved = train(n_windows=a.n_windows, dt=a.dt, epochs=a.epochs_per_window,
                       lbfgs=a.lbfgs, seed=a.seed, threads=a.threads, n_f=a.n_f, tag=a.tag)
    print(f"training {res['cpu_s']:.0f} s, {res['n_params_total']} parameters in total")
