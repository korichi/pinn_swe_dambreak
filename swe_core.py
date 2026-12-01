"""Shared core for the PINN shallow-water study: configuration, CADAM data loaders,
benchmark case definitions, the finite-volume reference solver and the exact solutions.

Extracted from PINN_SWE_Test1.ipynb so that every part of the study uses the same code.
"""
import os, csv, json, time, math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ----- user settings -------------------------------------------------------
RETRAIN = os.environ.get("PINN_RETRAIN", "0") == "1"   # True -> train from scratch (~20 min/case)
EPOCHS  = int(os.environ.get("PINN_EPOCHS", 15000))    # Adam epochs, used only when RETRAIN
LBFGS   = int(os.environ.get("PINN_LBFGS", 300))       # L-BFGS iterations after Adam
SEED    = int(os.environ.get("PINN_SEED", 0))
THREADS = int(os.environ.get("PINN_THREADS", 1))       # CPU threads for torch

DATA_DIR = Path(os.environ.get("PINN_DATA_DIR", "data"))        # converted CSV files
OUT_DIR  = Path(os.environ.get("PINN_OUT_DIR", "results"))      # weights, metrics, figures
RAW_DIR  = Path(os.environ.get("PINN_RAW_DIR", "EXPERIMENTAL_DATA"))  # original CADAM folder
DATA_DIR.mkdir(exist_ok=True); OUT_DIR.mkdir(exist_ok=True)

G = 9.81  # gravitational acceleration, m/s^2

# numpy >= 2.0 renamed trapz to trapezoid; keep both working
trapz = getattr(np, "trapezoid", None) or np.trapz

plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 10})

def read_rows(path):
    """Read a tab-separated CADAM file into a list of split lines."""
    with open(path, encoding="latin-1") as f:
        return [line.rstrip("\r\n").split("\t") for line in f]


def parse_paired_columns(path, out_csv):
    """Bump files: a (time, depth) column pair per gauge, gauges ending at different times.

    Writes a long-format CSV with columns gauge, t_s, h_m.
    """
    rows = read_rows(path)
    header = next(i for i, r in enumerate(rows) if r and r[0].strip() == "Time")
    names = [c.strip() for c in rows[header][1::2]]
    series = {n: [] for n in names}
    for r in rows[header + 2:]:
        for k, name in enumerate(names):
            if 2 * k + 1 < len(r) and r[2 * k].strip() and r[2 * k + 1].strip():
                series[name].append((float(r[2 * k]), float(r[2 * k + 1])))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["gauge", "t_s", "h_m"])
        for name in names:
            for t, h in series[name]:
                w.writerow([name, t, h])
    return {n: len(v) for n, v in series.items()}


def parse_single_time_column(path, out_csv):
    """Constriction and bend files: one time column, then one column per gauge."""
    rows = read_rows(path)
    header = next(i for i, r in enumerate(rows) if r and r[0].strip().lower() == "time")
    names = [c.strip() for c in rows[header][1:] if c.strip()]
    n = 0
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t_s"] + names)
        for r in rows[header + 2:]:
            if r and r[0].strip():
                w.writerow([float(x) for x in r[:len(names) + 1]]); n += 1
    return names, n

def load_long_csv(path):
    """Long-format CSV (gauge, t_s, h_m) -> {gauge: (t, h)} arrays."""
    d = {}
    for r in csv.DictReader(open(path)):
        d.setdefault(r["gauge"], []).append((float(r["t_s"]), float(r["h_m"])))
    return {k: (np.array(v)[:, 0], np.array(v)[:, 1]) for k, v in d.items()}


def load_wide_csv(path):
    """Wide-format CSV (t_s, G1, G2, ...) -> (t, {gauge: h})."""
    rows = list(csv.DictReader(open(path)))
    names = [k for k in rows[0] if k != "t_s"]
    t = np.array([float(r["t_s"]) for r in rows])
    return t, {n: np.array([float(r[n]) for r in rows]) for n in names}

# ---- Test 1: ideal dam break ------------------------------------------------
DAM = dict(length=200.0, x_dam=100.0, h_left=10.0, h_right_wet=5.0, h_right_dry=0.0, t_end=10.0)

# ---- Test 2: triangular bump (x measured from the gate) ---------------------
BUMP = dict(x_min=-15.5, x_max=22.5, gate=0.0, h_res=0.75, width=0.75,
            n_bed=0.0125, n_wall=0.011,
            bump_start=10.0, bump_top=13.0, bump_end=16.0, bump_height=0.40,
            tail_water=0.15, t_end=90.0)


def bump_bed(x):
    """Bed elevation z(x) of the symmetric triangular bump."""
    x = np.asarray(x, float); b = BUMP
    rising = (x - b["bump_start"]) / (b["bump_top"] - b["bump_start"])
    falling = (b["bump_end"] - x) / (b["bump_end"] - b["bump_top"])
    return b["bump_height"] * np.clip(np.minimum(rising, falling), 0.0, None)


def bump_initial_depth(x, variant="dry"):
    """Initial water depth. dry: empty downstream. wet1/wet2: tail water behind the bump."""
    x = np.asarray(x, float); z = bump_bed(x)
    h = np.where(x <= BUMP["gate"], BUMP["h_res"], 0.0)
    if variant in ("wet1", "wet2"):
        h = np.where(x > BUMP["bump_top"], np.maximum(BUMP["tail_water"] - z, 0.0), h)
    return h


# ---- Test 4: local constriction ---------------------------------------------
CONSTR = dict(length=19.30, width=0.50, gate=6.10, h_up=0.300, h_down=0.003, n=0.01, t_end=10.0,
              taper_start=13.80, throat_start=14.00, throat_end=15.00, taper_end=15.20,
              throat_width=0.10, gauges={"S1": 5.10, "S2": 12.20, "S3": 14.70, "S4": 16.60})


def constriction_width(x):
    """Channel width B(x): 0.50 m, tapering to a 0.10 m throat and back."""
    x = np.asarray(x, float); c = CONSTR
    entering = np.clip((x - c["taper_start"]) / (c["throat_start"] - c["taper_start"]), 0, 1)
    leaving = np.clip((c["taper_end"] - x) / (c["taper_end"] - c["throat_end"]), 0, 1)
    return c["width"] + np.minimum(entering, leaving) * (c["throat_width"] - c["width"])

def hll_flux(hl, ul, hr, ur, dry=1e-8):
    """HLL flux for the 1D shallow water equations, including dry states."""
    cl, cr = np.sqrt(G * hl), np.sqrt(G * hr)
    sl = np.minimum(ul - cl, ur - cr)
    sr = np.maximum(ul + cl, ur + cr)
    # dry-bed wave speeds (Toro): a dry side is overtaken by the rarefaction of the wet side
    sl = np.where(hl <= dry, ur - 2 * cr, sl); sr = np.where(hl <= dry, ur + cr, sr)
    sr = np.where(hr <= dry, ul + 2 * cl, sr); sl = np.where(hr <= dry, ul - cl, sl)

    ql, qr = hl * ul, hr * ur
    f1l, f1r = ql, qr
    f2l = ql * ul + 0.5 * G * hl ** 2
    f2r = qr * ur + 0.5 * G * hr ** 2
    den = np.where(np.abs(sr - sl) < 1e-12, 1.0, sr - sl)

    f1 = np.where(sl >= 0, f1l, np.where(sr <= 0, f1r, (sr * f1l - sl * f1r + sl * sr * (hr - hl)) / den))
    f2 = np.where(sl >= 0, f2l, np.where(sr <= 0, f2r, (sr * f2l - sl * f2r + sl * sr * (qr - ql)) / den))
    both_dry = (hl <= dry) & (hr <= dry)
    return np.where(both_dry, 0.0, f1), np.where(both_dry, 0.0, f2)

def fv_solve(x_edges, bed, initial_depth, t_end, n_manning=0.0, width=None,
             bc=("wall", "open"), cfl=0.9, out_times=(), gauges=(), dt_gauge=0.05, dry=1e-6):
    """Finite-volume reference solution.

    bc entries are 'wall' (reflective) or 'open' (zero-gradient outflow).
    Returns x, snapshots {t: (h, u)}, gauges {x: (t, h)}, mass (t, M, cumulative outflow),
    cpu_s and the number of time steps.
    """
    xc = 0.5 * (x_edges[1:] + x_edges[:-1])
    dx = np.diff(x_edges)
    z = bed(xc)
    h = initial_depth(xc).astype(float).copy()
    q = np.zeros_like(h)

    t = 0.0; snaps = {}; out_times = sorted(out_times); i_out = 0
    gi = [int(np.argmin(np.abs(xc - xg))) for xg in gauges]
    gauge_t, gauge_h = [], [[] for _ in gauges]; next_gauge = 0.0
    mass_t, mass_M, mass_out = [], [], []; outflow = 0.0
    t0 = time.perf_counter(); n_steps = 0

    while True:
        if t >= next_gauge - 1e-12:
            gauge_t.append(t)
            for k, i in enumerate(gi):
                gauge_h[k].append(h[i])
            mass_t.append(t); mass_M.append(float(np.sum(h * dx))); mass_out.append(outflow)
            next_gauge += dt_gauge
        while i_out < len(out_times) and t >= out_times[i_out] - 1e-12:
            u = np.where(h > dry, q / np.maximum(h, dry), 0.0)
            snaps[out_times[i_out]] = (h.copy(), u.copy()); i_out += 1
        if t >= t_end - 1e-12:
            break

        u = np.where(h > dry, q / np.maximum(h, dry), 0.0)
        smax = np.max(np.abs(u) + np.sqrt(G * h))
        dt = cfl * dx.min() / max(smax, 1e-8)
        targets = [t_end, next_gauge] + ([out_times[i_out]] if i_out < len(out_times) else [])
        dt = min(dt, min(tt for tt in targets if tt > t + 1e-12) - t)

        # ghost cells
        hL, uL = (h[0], -u[0]) if bc[0] == "wall" else (h[0], u[0])
        hR, uR = (h[-1], -u[-1]) if bc[1] == "wall" else (h[-1], u[-1])
        he = np.concatenate([[hL], h, [hR]])
        ue = np.concatenate([[uL], u, [uR]])
        ze = np.concatenate([[z[0]], z, [z[-1]]])

        # hydrostatic reconstruction at the interfaces
        zi = np.maximum(ze[:-1], ze[1:])
        hl = np.maximum(0.0, he[:-1] + ze[:-1] - zi)
        hr = np.maximum(0.0, he[1:] + ze[1:] - zi)
        f1, f2 = hll_flux(hl, ue[:-1], hr, ue[1:])

        # momentum flux seen from each cell, with the pressure correction that carries the bed slope
        f2_right = f2[1:] + 0.5 * G * (h ** 2 - hl[1:] ** 2)
        f2_left = f2[:-1] + 0.5 * G * (h ** 2 - hr[:-1] ** 2)

        h_new = h - dt / dx * (f1[1:] - f1[:-1])
        q_new = q - dt / dx * (f2_right - f2_left)
        outflow += dt * (f1[-1] - f1[0])
        h_new = np.maximum(h_new, 0.0)

        if n_manning > 0:
            R = h_new if width is None else width * h_new / (width + 2 * h_new)
            wet = h_new > dry
            un = np.where(wet, q_new / np.maximum(h_new, dry), 0.0)
            cf = np.where(wet, G * n_manning ** 2 * np.abs(un) / np.maximum(R, dry) ** (4.0 / 3.0), 0.0)
            q_new = q_new / (1.0 + dt * cf)
        q_new = np.where(h_new > dry, q_new, 0.0)

        h, q = h_new, q_new; t += dt; n_steps += 1

    return dict(x=xc, snapshots=snaps,
                gauges={xg: (np.array(gauge_t), np.array(gauge_h[k])) for k, xg in enumerate(gauges)},
                mass=(np.array(mass_t), np.array(mass_M), np.array(mass_out)),
                cpu_s=time.perf_counter() - t0, n_steps=n_steps)

def exact_dam_break(x, t, h_left=10.0, h_right=5.0, x_dam=100.0):
    """Exact solution of the ideal dam break.

    h_right > 0: Stoker (1957), rarefaction + constant state + shock.
    h_right = 0: Ritter (1892), rarefaction reaching the front at speed 2*sqrt(g*h_left).
    """
    from scipy.optimize import brentq
    c0 = np.sqrt(G * h_left)
    xi = (x - x_dam) / t

    if h_right <= 0:  # Ritter
        h = np.where(xi < -c0, h_left, np.where(xi <= 2 * c0, (2 * c0 - xi) ** 2 / (9 * G), 0.0))
        u = np.where(xi < -c0, 0.0, np.where(xi <= 2 * c0, 2 * (c0 + xi) / 3, 0.0))
        return h, u

    # Stoker: match the rarefaction and the shock through the star state h_m
    def jump(hm):
        return 2 * (c0 - np.sqrt(G * hm)) - (hm - h_right) * np.sqrt(G * (hm + h_right) / (2 * hm * h_right))

    hm = brentq(jump, h_right, h_left)
    um = 2 * (c0 - np.sqrt(G * hm))
    shock_speed = hm * um / (hm - h_right)
    tail = um - np.sqrt(G * hm)

    h = np.where(xi < -c0, h_left,
        np.where(xi <= tail, (2 * c0 - xi) ** 2 / (9 * G),
        np.where(xi < shock_speed, hm, h_right)))
    u = np.where(xi < -c0, 0.0,
        np.where(xi <= tail, 2 * (c0 + xi) / 3,
        np.where(xi < shock_speed, um, 0.0)))
    return h, u


def star_state(h_left=10.0, h_right=5.0):
    """Star-state depth, velocity and shock speed of the Stoker solution."""
    from scipy.optimize import brentq
    c0 = np.sqrt(G * h_left)
    hm = brentq(lambda s: 2 * (c0 - np.sqrt(G * s)) - (s - h_right) * np.sqrt(G * (s + h_right) / (2 * s * h_right)),
                h_right, h_left)
    um = 2 * (c0 - np.sqrt(G * hm))
    return hm, um, hm * um / (hm - h_right)
