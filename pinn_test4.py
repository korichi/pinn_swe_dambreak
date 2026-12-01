"""Test 4 - dam break in a channel with a local constriction, PINN trained without any data.

The new ingredient is a varying breadth B(x): a 0.50 m channel tapering over 0.20 m to a 1.00 m
long, 0.10 m wide throat, then opening again. The flow stays one-dimensional in the sense of the
cross-section-averaged equations, which the CADAM sheet explicitly allows, so the residuals are
those of the Saint-Venant equations with variable breadth:

    d_t (b h) + d_x (b h u) = 0
    d_t (b h u) + d_x [ b (h u^2 + h^2 / 2) ] - (h^2 / 2) d_x b + C_f b h |u| u / R^(4/3) = 0

in the non-dimensional variables x/L, t c0/L, h/h0, u/c0 with L = 19.3 m, h0 = 0.3 m,
c0 = sqrt(g h0), and b = B / 0.5 m. The geometric term -(h^2/2) d_x b is what a constant-width
formulation misses; without it a pool at rest in the contraction does not stay at rest.

Sequential time windows throughout, with the first window given its own budget: it alone has to
learn the raw initial condition.

Usage: python pinn_test4.py [--n-windows 10] [--dt 1] [--epochs-per-window 1200]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from swe_core import G, CONSTR

L_REF = CONSTR["length"]
H_REF = CONSTR["h_up"]
B_REF = CONSTR["width"]
C_REF = float(np.sqrt(G * H_REF))
T_REF = L_REF / C_REF
GATE_HAT = CONSTR["gate"] / L_REF
H_DOWN_HAT = CONSTR["h_down"] / H_REF
BETA = B_REF / H_REF
C_FRICTION = G * CONSTR["n"] ** 2 * L_REF / H_REF ** (4.0 / 3.0)
R_FLOOR = 1e-3


def to_hat(x_m):
    return np.asarray(x_m, float) / L_REF


def width_hat(x):
    """b(x) = B(x) / 0.5 m, from the non-dimensional abscissa; torch or numpy."""
    c = CONSTR
    lib = torch if isinstance(x, torch.Tensor) else np
    xm = x * L_REF
    a_in = (xm - c["taper_start"]) / (c["throat_start"] - c["taper_start"])
    a_out = (c["taper_end"] - xm) / (c["taper_end"] - c["throat_end"])
    if lib is torch:
        a = torch.clamp(torch.minimum(torch.clamp(a_in, 0, 1), torch.clamp(a_out, 0, 1)), 0, 1)
    else:
        a = np.clip(np.minimum(np.clip(a_in, 0, 1), np.clip(a_out, 0, 1)), 0, 1)
    return (c["width"] + a * (c["throat_width"] - c["width"])) / B_REF


def initial_h_hat(x):
    return torch.where(x <= GATE_HAT, torch.ones_like(x), torch.full_like(x, H_DOWN_HAT))


class PINN(nn.Module):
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


def residuals(net, x, t, eps, return_state=False):
    x.requires_grad_(True); t.requires_grad_(True)
    h, u = net(x, t)
    b = width_hat(x)
    bh, bhu = b * h, b * h * u
    r_mass = d(bh, t) + d(bhu, x)
    radius = BETA * b * h / (BETA * b + 2 * h)
    friction = C_FRICTION * b * h * torch.abs(u) * u / torch.clamp(radius, min=R_FLOOR) ** (4.0 / 3.0)
    r_mom = d(bhu, t) + d(b * (h * u * u + 0.5 * h * h), x) - 0.5 * h * h * d(b, x) + friction
    w = (1.0 / (1.0 + eps * torch.relu(-d(u, x)))).detach()
    if return_state:
        return w * r_mass, w * r_mom, h, b
    return w * r_mass, w * r_mom


NORMS = ("mse", "log", "relative", "depth")


def aggregate(r1, r2, h, b, norm):
    """Turn the two pointwise residuals into one scalar.

    mse       mean of squares -- the usual choice, and the one Section 4.5.1 found blind to a
              failure confined to a small part of the domain, because the mean is dominated by
              the front.
    log       mean of log(1 + r^2): the extreme values at the front are compressed instead of
              dominating. Smooth, no parameter.
    relative  each residual divided by a local scale built from the solution, so that a 10 %
              violation counts the same in a 3 mm film as in a 30 cm reservoir.
    depth     each residual weighted by the inverse of the local depth, the crudest way of
              giving the shallow region a voice.
    """
    if norm == "mse":
        return (r1 ** 2).mean() + (r2 ** 2).mean()
    if norm == "log":
        return torch.log1p(r1 ** 2).mean() + torch.log1p(r2 ** 2).mean()
    if norm == "relative":
        s1 = (b * h).detach().abs() + 1e-2
        s2 = (b * h * h).detach().abs() + 1e-2
        return ((r1 / s1) ** 2).mean() + ((r2 / s2) ** 2).mean()
    if norm == "depth":
        wd = (1.0 / (h.detach().abs() + 2e-2))
        return ((wd * r1) ** 2).mean() + ((wd * r2) ** 2).mean()
    raise ValueError(f"unknown norm {norm!r}; expected one of {NORMS}")


class State:
    def __init__(self, prev=None, dt_hat=None):
        self.prev, self.dt_hat = prev, dt_hat

    def __call__(self, x):
        if self.prev is None:
            return initial_h_hat(x), torch.zeros_like(x)
        with torch.no_grad():
            h, u = self.prev(x, torch.full_like(x, self.dt_hat))
        return h.detach(), u.detach()


def window_losses(net, state, gen, dt_hat, n_f, n_ic, n_bc, n_mass, eps, xq, wq, bq, first,
                  norm="mse"):
    x = torch.rand(n_f, 1, generator=gen)
    t = torch.rand(n_f, 1, generator=gen) * dt_hat
    r1, r2, h_f, b_f = residuals(net, x, t, eps, return_state=True)
    l_pde = aggregate(r1, r2, h_f, b_f, norm)

    # initial condition: uniform points, plus a cluster on the gate, averaged separately
    sets = [torch.rand(n_ic, 1, generator=gen)]
    if first:
        sets.append((GATE_HAT + 0.02 * torch.randn(n_ic, 1, generator=gen)).clamp(0, 1))
    l_ic = 0.0
    for x0 in sets:
        h_t, u_t = state(x0)
        h, u = net(x0, torch.zeros_like(x0))
        l_ic = l_ic + ((h - h_t) ** 2).mean() + ((h * u - h_t * u_t) ** 2).mean()

    # upstream closed wall; nothing downstream (free overfall, supercritical outflow)
    tb = torch.rand(n_bc, 1, generator=gen) * dt_hat
    h_w, u_w = net(torch.zeros_like(tb), tb)
    l_bc = ((h_w * u_w) ** 2).mean()

    # mass budget: d/dt int b h dx + (b h u) at the outlet = 0
    tm = (torch.rand(n_mass, 1, generator=gen) * dt_hat).requires_grad_(True)
    hm, _ = net(xq.repeat(n_mass, 1), tm.repeat_interleave(len(xq), 0))
    vol = ((hm.view(n_mass, -1) * bq.view(1, -1)) * wq.view(1, -1)).sum(1, keepdim=True)
    h_o, u_o = net(torch.ones_like(tm), tm)
    l_mass = ((d(vol, tm) + width_hat(torch.ones_like(tm)) * h_o * u_o) ** 2).mean()
    return l_pde, l_ic, l_bc, l_mass


WEIGHTS = dict(pde=1.0, ic=20.0, bc=10.0, mass=10.0)


def train(n_windows=10, dt=1.0, epochs=1200, epochs_first=4000, lbfgs=150, seed=0, eps=0.1,
          threads=1, width=80, depth=5, n_f=6000, n_ic=1500, n_bc=400, n_mass=8,
          out_dir="results", verbose=True, norm="mse", resume=False):
    torch.set_num_threads(threads); torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dt_hat = dt / T_REF
    nq = 401
    xq = torch.linspace(0, 1, nq).view(-1, 1)
    wq = torch.full((nq,), 1.0 / (nq - 1)); wq[0] = wq[-1] = 0.5 / (nq - 1)
    bq = width_hat(xq).view(-1)
    total = lambda p: sum(w * v for w, v in zip(WEIGHTS.values(), p))

    name = f"test4_dt{dt:g}x{n_windows}_seed{seed}"
    if norm != "mse":
        name += f"_{norm}"
    Path(out_dir).mkdir(exist_ok=True)
    ckpt = Path(out_dir) / f"{name}_partial.json"

    nets, history, prev = [], [], None
    k_start = 0
    if resume and ckpt.exists():
        done = json.load(open(ckpt))
        history = done["history"]
        for k in range(done["windows_done"]):
            n = PINN(width=width, depth=depth, t_hat=dt_hat)
            n.load_state_dict(torch.load(Path(out_dir) / f"{name}_w{k}.pth", weights_only=True))
            n.eval(); nets.append(n)
        prev = nets[-1] if nets else None
        k_start = done["windows_done"]
        if verbose and k_start:
            print(f"  resuming after window {k_start - 1} "
                  f"({done['cpu_s']:.0f} s already spent)", flush=True)

    t0 = time.perf_counter()
    cpu_before = json.load(open(ckpt))["cpu_s"] if (resume and ckpt.exists()) else 0.0
    for k in range(k_start, n_windows):
        ep_k = epochs_first if k == 0 else epochs
        net = PINN(width=width, depth=depth, t_hat=dt_hat)
        if prev is not None:
            net.load_state_dict(prev.state_dict())
        state = State(prev, dt_hat)
        kw = dict(dt_hat=dt_hat, n_f=n_f, n_ic=n_ic, n_bc=n_bc, n_mass=n_mass, eps=eps,
                  xq=xq, wq=wq, bq=bq, first=(k == 0), norm=norm)
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.02 ** (1.0 / ep_k))
        for ep in range(1, ep_k + 1):
            opt.zero_grad()
            parts = window_losses(net, state, gen, **kw)
            loss = total(parts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step(); sch.step()
            if ep % 100 == 0 or ep == 1:
                history.append([k, ep, loss.item()] + [p.item() for p in parts])
            if verbose and (ep % 1000 == 0 or ep == 1):
                print(f"  window {k} [{k*dt:.0f}-{(k+1)*dt:.0f} s] Adam {ep:5d} total={loss.item():.3e} "
                      f"pde={parts[0].item():.2e} ic={parts[1].item():.2e} mass={parts[3].item():.2e} "
                      f"[{time.perf_counter()-t0:.0f} s]", flush=True)
        if lbfgs > 0:
            st = gen.get_state()
            opt2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, history_size=50,
                                     line_search_fn="strong_wolfe",
                                     tolerance_grad=1e-9, tolerance_change=1e-12)

            def closure():
                gen.set_state(st); opt2.zero_grad()
                l = total(window_losses(net, state, gen, **kw)); l.backward(); return l
            opt2.step(closure); gen.set_state(st)
        net.eval(); nets.append(net); prev = net
        torch.save(net.state_dict(), Path(out_dir) / f"{name}_w{k}.pth")
        json.dump(dict(windows_done=k + 1, history=history,
                       cpu_s=cpu_before + time.perf_counter() - t0), open(ckpt, "w"))

    cpu = cpu_before + time.perf_counter() - t0
    for k, n in enumerate(nets):
        torch.save(n.state_dict(), Path(out_dir) / f"{name}_w{k}.pth")
    res = dict(case="constriction", mode="sequential", norm=norm, dt=dt, n_windows=n_windows,
               t_end=dt * n_windows, seed=seed, epochs=epochs, epochs_first=epochs_first,
               epochs_total=epochs_first + epochs * (n_windows - 1), lbfgs=lbfgs, cpu_s=cpu,
               threads=threads, eps=eps, width=width, depth=depth,
               n_params_total=sum(sum(p.numel() for p in n.parameters()) for n in nets),
               points=dict(n_f=n_f, n_ic=n_ic, n_bc=n_bc, n_mass=n_mass),
               weights=WEIGHTS, history=history, name=name)
    json.dump(res, open(Path(out_dir) / f"{name}.json", "w"))
    return res, Solution(nets, dt)


class Solution:
    def __init__(self, nets, dt):
        self.nets, self.dt = nets, dt

    def at(self, x_m, t_s):
        k = min(int(t_s / self.dt), len(self.nets) - 1)
        tau = (t_s - k * self.dt) / T_REF
        x = torch.tensor(to_hat(np.atleast_1d(x_m)), dtype=torch.float32).view(-1, 1)
        with torch.no_grad():
            h, u = self.nets[k](x, torch.full_like(x, tau))
        return h.numpy().ravel() * H_REF, u.numpy().ravel() * C_REF

    def gauge(self, x_m, times):
        return np.array([self.at(np.array([x_m]), t)[0][0] for t in times])


def load(n_windows=10, dt=1.0, seed=0, width=80, depth=5, out_dir="results",
         norm="mse"):
    name = f"test4_dt{dt:g}x{n_windows}_seed{seed}"
    if norm != "mse":
        name += f"_{norm}"
    res = json.load(open(Path(out_dir) / f"{name}.json"))
    nets = []
    for k in range(res["n_windows"]):
        n = PINN(width=res["width"], depth=res["depth"], t_hat=res["dt"] / T_REF)
        n.load_state_dict(torch.load(Path(out_dir) / f"{name}_w{k}.pth",
                                     map_location="cpu", weights_only=True))
        n.eval(); nets.append(n)
    return res, Solution(nets, res["dt"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-windows", type=int, default=10)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--epochs-per-window", type=int, default=1200)
    p.add_argument("--epochs-first", type=int, default=4000)
    p.add_argument("--lbfgs", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--norm", default="mse", choices=NORMS)
    p.add_argument("--resume", action="store_true",
                   help="continue from the windows already saved")
    a = p.parse_args()
    print(f"Test 4 - constriction, {a.n_windows} windows of {a.dt:g} s, "
          f"window 0: {a.epochs_first} epochs, others: {a.epochs_per_window}, "
          f"residual norm: {a.norm}", flush=True)
    res, sol = train(n_windows=a.n_windows, dt=a.dt, epochs=a.epochs_per_window,
                     epochs_first=a.epochs_first, lbfgs=a.lbfgs, seed=a.seed,
                     threads=a.threads, norm=a.norm, resume=a.resume)
    print(f"training {res['cpu_s']:.0f} s, {res['n_params_total']} parameters")
