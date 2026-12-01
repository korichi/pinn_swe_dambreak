"""Test 2 with sequential time windows.

A single network over 0-20 s loses the flow after a few seconds (see PINN_SWE_Test2.ipynb). The
standard remedy is to cut the horizon into short windows and train one network per window, each
starting from the previous one's final state:

    window 0:  t in [0, dt]      initial condition = the experiment's
    window k:  t in [k dt, (k+1) dt]   initial condition = network k-1 evaluated at its end time

Each network sees only a few seconds, so the solution it must represent is far simpler. The price
is that the error of one window becomes the initial condition of the next.

To keep the comparison fair, the total number of epochs is the same as the single-window run:
5 windows of 3000 epochs against one run of 15000.

Usage: python pinn_test2_seq.py [--n-windows 5] [--dt 4] [--epochs-per-window 3000]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

from swe_core import BUMP, OUT_DIR
import pinn_test2 as p2
from pinn_test2 import PINN, T_REF, GATE_HAT, pde_residuals, d, initial_h_hat


class SequentialSolution:
    """The trained windows seen as one solution: callable like a single network."""

    def __init__(self, nets, dt_hat):
        self.nets = nets
        self.dt_hat = dt_hat

    def __call__(self, x, t):
        idx = torch.clamp((t / self.dt_hat).floor().long(), 0, len(self.nets) - 1)
        h = torch.zeros_like(x)
        u = torch.zeros_like(x)
        for k, net in enumerate(self.nets):
            m = (idx == k).view(-1)
            if m.any():
                hk, uk = net(x[m], t[m] - k * self.dt_hat)
                h[m] = hk
                u[m] = uk
        return h, u

    def eval(self):
        for net in self.nets:
            net.eval()
        return self


def previous_state(prev, x, dt_hat, variant="dry"):
    """Initial condition of a window: the previous network at its final time, detached."""
    if prev is None:
        return initial_h_hat(x, variant), torch.zeros_like(x)
    with torch.no_grad():
        h, u = prev(x, torch.full_like(x, dt_hat))
    return h.detach(), u.detach()


def window_losses(net, prev, gen, dt_hat, n_f, n_ic, n_bc, n_mass, eps, c_friction, xq, wq,
                  first_window, variant="dry"):
    # --- PDE residual
    x = torch.rand(n_f, 1, generator=gen)
    t = torch.rand(n_f, 1, generator=gen) * dt_hat
    r_mass, r_mom = pde_residuals(net, x, t, eps, c_friction)
    l_pde = (r_mass ** 2).mean() + (r_mom ** 2).mean()

    # --- initial condition: the gate jump for window 0, the previous solution afterwards.
    # The two sets are averaged separately. Pooled into one mean, the cluster - which covers
    # about 3 % of the flume but holds half the points - would carry half the weight and starve
    # the rest of the domain, which is what happens to the tail water of the wet tests.
    if first_window:
        sets = [torch.rand(n_ic // 2, 1, generator=gen),
                (GATE_HAT + 0.03 * torch.randn(n_ic - n_ic // 2, 1, generator=gen)).clamp(0, 1)]
    else:
        sets = [torch.rand(n_ic, 1, generator=gen)]
    l_ic = 0.0
    for x0 in sets:
        h_target, u_target = previous_state(prev, x0, dt_hat, variant)
        h, u = net(x0, torch.zeros_like(x0))
        l_ic = l_ic + ((h - h_target) ** 2).mean() + ((h * u - h_target * u_target) ** 2).mean()

    # --- upstream wall, plus the closed downstream end in the wet tests
    tb = torch.rand(n_bc, 1, generator=gen) * dt_hat
    h_w, u_w = net(torch.zeros_like(tb), tb)
    l_bc = ((h_w * u_w) ** 2).mean()
    if variant in ("wet1", "wet2"):
        h_d, u_d = net(torch.ones_like(tb), tb)
        l_bc = l_bc + ((h_d * u_d) ** 2).mean()

    # --- mass budget dM/dt + q_out = 0
    tm = (torch.rand(n_mass, 1, generator=gen) * dt_hat).requires_grad_(True)
    hm, _ = net(xq.repeat(n_mass, 1), tm.repeat_interleave(len(xq), 0))
    mass = (hm.view(n_mass, -1) * wq.view(1, -1)).sum(1, keepdim=True)
    h_out, u_out = net(torch.ones_like(tm), tm)
    l_mass = ((d(mass, tm) + h_out * u_out) ** 2).mean()

    return l_pde, l_ic, l_bc, l_mass


def train_sequential(n_windows=5, dt=4.0, epochs=3000, lbfgs=200, seed=0, eps=0.1, threads=1,
                     epochs_first=None, n_ic_first=None,
                     width=80, depth=5, n_f=6000, n_ic=1500, n_bc=400, n_mass=8,
                     w_pde=1.0, w_ic=20.0, w_bc=10.0, w_mass=10.0, variant="dry",
                     out_dir=OUT_DIR, verbose=True, resume=False):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    dt_hat = dt / T_REF
    c_friction = p2.G * BUMP["n_bed"] ** 2 * p2.L_REF / p2.H_REF ** (4.0 / 3.0)
    nq = 401
    xq = torch.linspace(0, 1, nq).view(-1, 1)
    wq = torch.full((nq,), 1.0 / (nq - 1)); wq[0] = wq[-1] = 0.5 / (nq - 1)
    weights = [w_pde, w_ic, w_bc, w_mass]
    total = lambda parts: sum(w * p for w, p in zip(weights, parts))

    name = f"test2seq_{variant}_dt{int(dt)}x{n_windows}_seed{seed}"
    Path(out_dir).mkdir(exist_ok=True)
    ckpt = Path(out_dir) / f"{name}_partial.json"

    nets, history, prev = [], [], None
    k_start, cpu_before = 0, 0.0
    if resume and ckpt.exists():
        done = json.load(open(ckpt))
        history, k_start, cpu_before = done["history"], done["windows_done"], done["cpu_s"]
        for j in range(k_start):
            n = PINN(width=width, depth=depth, t_hat=dt_hat)
            n.load_state_dict(torch.load(Path(out_dir) / f"{name}_w{j}.pth", weights_only=True))
            n.eval(); nets.append(n)
        prev = nets[-1] if nets else None
        if verbose and k_start:
            print(f"  resuming after window {k_start - 1} "
                  f"({cpu_before:.0f} s already spent)", flush=True)
    t0 = time.perf_counter()

    for k in range(k_start, n_windows):
        # Window 0 is not like the others: it alone has to learn the raw initial condition,
        # which for the wet tests is a 0.75 m jump at the gate plus a thin tail-water layer
        # 20 m away. Later windows inherit a smooth state from their predecessor. A uniform
        # epoch budget starves the first window, so it gets its own.
        ep_k = (epochs_first or epochs) if k == 0 else epochs
        n_ic_k = (n_ic_first or n_ic) if k == 0 else n_ic
        net = PINN(width=width, depth=depth, t_hat=dt_hat)
        if prev is not None:                       # warm start from the previous window
            net.load_state_dict(prev.state_dict())
        kwargs = dict(dt_hat=dt_hat, n_f=n_f, n_ic=n_ic_k, n_bc=n_bc, n_mass=n_mass, eps=eps,
                      c_friction=c_friction, xq=xq, wq=wq, first_window=(k == 0),
                      variant=variant)
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.02 ** (1.0 / ep_k))

        for ep in range(1, ep_k + 1):
            opt.zero_grad()
            parts = window_losses(net, prev, gen, **kwargs)
            loss = total(parts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step(); sched.step()
            if ep % 100 == 0 or ep == 1:
                history.append([k, ep, loss.item()] + [p.item() for p in parts])
            if verbose and (ep % 1000 == 0 or ep == 1):
                print(f"  window {k} [{k * dt:.0f}-{(k + 1) * dt:.0f} s]  Adam {ep:5d}  "
                      f"total={loss.item():.3e}  pde={parts[0].item():.3e}  ic={parts[1].item():.3e}  "
                      f"mass={parts[3].item():.3e}  [{time.perf_counter() - t0:.0f} s]", flush=True)

        if lbfgs > 0:
            state = gen.get_state()
            opt2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, history_size=50,
                                     line_search_fn="strong_wolfe",
                                     tolerance_grad=1e-9, tolerance_change=1e-12)

            def closure():
                gen.set_state(state)
                opt2.zero_grad()
                loss = total(window_losses(net, prev, gen, **kwargs))
                loss.backward()
                return loss

            opt2.step(closure)
            gen.set_state(state)
            if verbose:
                parts = window_losses(net, prev, gen, **kwargs)
                print(f"  window {k} L-BFGS done  total={total(parts).item():.3e}", flush=True)

        net.eval()
        nets.append(net)
        prev = net
        torch.save(net.state_dict(), Path(out_dir) / f"{name}_w{k}.pth")
        json.dump(dict(windows_done=k + 1, history=history,
                       cpu_s=cpu_before + time.perf_counter() - t0), open(ckpt, "w"))

    cpu = cpu_before + time.perf_counter() - t0
    sol = SequentialSolution(nets, dt_hat)
    for k, net in enumerate(nets):
        torch.save(net.state_dict(), Path(out_dir) / f"{name}_w{k}.pth")
    res = dict(case="bump", variant=variant, mode="sequential", dt=dt, n_windows=n_windows,
               t_end=dt * n_windows, seed=seed, epochs=epochs, lbfgs=lbfgs,
               epochs_total=epochs * n_windows, cpu_s=cpu, threads=threads, eps=eps,
               width=width, depth=depth, n_params=sum(p.numel() for p in nets[0].parameters()),
               n_params_total=sum(sum(p.numel() for p in n.parameters()) for n in nets),
               points=dict(n_f=n_f, n_ic=n_ic, n_bc=n_bc, n_mass=n_mass),
               weights=dict(pde=w_pde, ic=w_ic, bc=w_bc, mass=w_mass),
               c_friction=c_friction, history=history, name=name)
    json.dump(res, open(Path(out_dir) / f"{name}.json", "w"))
    return res, sol


def load_sequential(n_windows=5, dt=4.0, seed=0, variant="dry", out_dir=OUT_DIR):
    name = f"test2seq_{variant}_dt{int(dt)}x{n_windows}_seed{seed}"
    res = json.load(open(Path(out_dir) / f"{name}.json"))
    nets = []
    for k in range(res["n_windows"]):
        net = PINN(width=res["width"], depth=res["depth"], t_hat=res["dt"] / T_REF)
        net.load_state_dict(torch.load(Path(out_dir) / f"{name}_w{k}.pth",
                                       map_location="cpu", weights_only=True))
        net.eval()
        nets.append(net)
    return res, SequentialSolution(nets, res["dt"] / T_REF)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-windows", type=int, default=5)
    p.add_argument("--resume", action="store_true",
                   help="continue from the windows already saved")
    p.add_argument("--dt", type=float, default=4.0)
    p.add_argument("--epochs-per-window", type=int, default=3000)
    p.add_argument("--epochs-first", type=int, default=None)
    p.add_argument("--n-ic-first", type=int, default=None)
    p.add_argument("--lbfgs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--variant", default="dry")
    a = p.parse_args()

    t_end = a.dt * a.n_windows
    print(f"Test 2 sequential - {a.n_windows} windows of {a.dt:.0f} s (0-{t_end:.0f} s), "
          f"{a.epochs_per_window} epochs each = {a.epochs_per_window * a.n_windows} total")
    res, sol = train_sequential(n_windows=a.n_windows, dt=a.dt, epochs=a.epochs_per_window,
                                epochs_first=a.epochs_first, n_ic_first=a.n_ic_first,
                                lbfgs=a.lbfgs, seed=a.seed, threads=a.threads, variant=a.variant,
                                resume=a.resume)
    print(f"training={res['cpu_s']:.0f} s, {res['n_params_total']} parameters in total")
    res, fv, exp = p2.evaluate(sol, res, a.variant, t_end)
    json.dump(res, open(Path(OUT_DIR) / f"{res['name']}.json", "w"))
    print(f"FV reference: {fv['cpu_s']:.2f} s")
