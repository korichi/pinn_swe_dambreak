"""1D finite-volume reference for a channel of varying breadth B(x).

Conservative variables are the wetted area A = B h and the discharge Q = B h u:

    d_t A + d_x Q = 0
    d_t Q + d_x [ Q u + (g/2) B h^2 ] = (g/2) h^2 d_x B  -  g A n^2 |u| u / R^(4/3)

The pressure term and the geometric source are discretised with the same interface widths, so a
pool at rest in the contraction stays at rest to machine precision - the check a well-balanced
scheme must pass before anything else is believed.

HLL flux with dry-state wave speeds; semi-implicit Manning friction with the hydraulic radius of a
rectangular section. Used as the reference for Test 4 (channel constriction, CADAM/LNEC).
"""
import time
import numpy as np

G = 9.81
DRY = 1e-10


def _hll(hL, uL, hR, uR):
    cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
    sL = np.minimum(uL - cL, uR - cR)
    sR = np.maximum(uL + cL, uR + cR)
    sL = np.where(hL <= DRY, uR - 2 * cR, sL); sR = np.where(hL <= DRY, uR + cR, sR)
    sR = np.where(hR <= DRY, uL + 2 * cL, sR); sL = np.where(hR <= DRY, uL - cL, sL)
    qL, qR = hL * uL, hR * uR
    f1L, f1R = qL, qR
    f2L, f2R = qL * uL + 0.5 * G * hL ** 2, qR * uR + 0.5 * G * hR ** 2
    den = np.where(np.abs(sR - sL) < 1e-12, 1.0, sR - sL)
    f1 = np.where(sL >= 0, f1L, np.where(sR <= 0, f1R, (sR * f1L - sL * f1R + sL * sR * (hR - hL)) / den))
    f2 = np.where(sL >= 0, f2L, np.where(sR <= 0, f2R, (sR * f2L - sL * f2R + sL * sR * (qR - qL)) / den))
    both_dry = (hL <= DRY) & (hR <= DRY)
    return np.where(both_dry, 0.0, f1), np.where(both_dry, 0.0, f2)


def solve(x_edges, width_fun, h0_fun, t_end, n_manning=0.0, bc=("wall", "open"),
          cfl=0.9, out_times=(), gauges=(), dt_gauge=0.05, dry=1e-8):
    """Returns x, snapshots {t: (h, u)}, gauges {x: (t, h)}, mass (t, volume, outflow),
    cpu_s and the number of steps. Volumes are in m^3 (the width is carried)."""
    xc = 0.5 * (x_edges[1:] + x_edges[:-1])
    dx = np.diff(x_edges)
    B = width_fun(xc)                      # cell widths
    Be = width_fun(x_edges)                # interface widths
    h = h0_fun(xc).astype(float)
    u = np.zeros_like(h)
    A = B * h
    Q = A * u

    t = 0.0; snaps = {}; out_times = sorted(out_times); i_out = 0
    gi = [int(np.argmin(np.abs(xc - g))) for g in gauges]
    gt, gh = [], [[] for _ in gauges]
    next_g = 0.0
    mass_t, mass_V, mass_out = [], [], []
    outflow = 0.0
    t0 = time.perf_counter(); n_steps = 0

    while True:
        h = A / B
        u = np.where(A > dry, Q / np.maximum(A, dry), 0.0)
        if t >= next_g - 1e-12:
            gt.append(t)
            for k, i in enumerate(gi):
                gh[k].append(h[i])
            mass_t.append(t); mass_V.append(float(np.sum(A * dx))); mass_out.append(outflow)
            next_g += dt_gauge
        while i_out < len(out_times) and t >= out_times[i_out] - 1e-12:
            snaps[out_times[i_out]] = (h.copy(), u.copy()); i_out += 1
        if t >= t_end - 1e-12:
            break

        smax = np.max(np.abs(u) + np.sqrt(G * np.maximum(h, 0.0)))
        dt = cfl * dx.min() / max(smax, 1e-8)
        targets = [t_end, next_g] + ([out_times[i_out]] if i_out < len(out_times) else [])
        dt = min(dt, min(tt for tt in targets if tt > t + 1e-12) - t)

        hL = np.concatenate([[h[0]], h]); hR = np.concatenate([h, [h[-1]]])
        uL = np.concatenate([[-u[0] if bc[0] == "wall" else u[0]], u])
        uR = np.concatenate([u, [-u[-1] if bc[1] == "wall" else u[-1]]])
        f1, f2 = _hll(hL, uL, hR, uR)
        F1 = Be * f1                        # area flux through an interface of width Be
        F2 = Be * f2                        # momentum flux, pressure included

        dA = -(F1[1:] - F1[:-1]) / dx
        # geometric source, with the same interface widths as the pressure term: a pool at rest
        # (h constant, u = 0) then cancels exactly
        src = 0.5 * G * h ** 2 * (Be[1:] - Be[:-1]) / dx
        dQ = -(F2[1:] - F2[:-1]) / dx + src
        outflow += dt * (F1[-1] - F1[0])

        A_new = np.maximum(A + dt * dA, 0.0)
        Q_new = Q + dt * dQ
        if n_manning > 0:
            h_new = A_new / B
            R = B * h_new / (B + 2 * h_new)
            wet = h_new > dry
            un = np.where(wet, Q_new / np.maximum(A_new, dry), 0.0)
            cf = np.where(wet, G * n_manning ** 2 * np.abs(un) / np.maximum(R, dry) ** (4.0 / 3.0), 0.0)
            Q_new = Q_new / (1.0 + dt * cf)
        Q_new = np.where(A_new > dry, Q_new, 0.0)
        A, Q = A_new, Q_new
        t += dt; n_steps += 1

    return dict(x=xc, B=B, snapshots=snaps,
                gauges={g: (np.array(gt), np.array(gh[k])) for k, g in enumerate(gauges)},
                mass=(np.array(mass_t), np.array(mass_V), np.array(mass_out)),
                cpu_s=time.perf_counter() - t0, n_steps=n_steps)
