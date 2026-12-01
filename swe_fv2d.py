"""Two-dimensional finite-volume reference solver for the shallow water equations.

First-order HLL on a uniform Cartesian grid, with
  * dry-state wave speeds, so wet/dry fronts need no special case;
  * reflective (wall) or transmissive (open) outer boundaries, chosen side by side and,
    along y, switchable at a given x so the reservoir walls can be solid while the
    floodplain is open;
  * an internal thin wall at a given x with a gap (the dam and its breach), imposed as a
    reflective interface rather than as blocked cells, so the breach edge is sharp;
  * exact accounting of the mass leaving the domain, so conservation can be verified.

Used as the reference for Test 3 (partial dam break, Fraccarollo & Toro 1995).
"""
import time
import numpy as np

G = 9.81
DRY = 1e-8


def _hll(hL, uL, vL, hR, uR, vR):
    """HLL flux in the normal direction; v is the transverse velocity."""
    cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
    sL = np.minimum(uL - cL, uR - cR)
    sR = np.maximum(uL + cL, uR + cR)
    sL = np.where(hL <= DRY, uR - 2 * cR, sL)
    sR = np.where(hL <= DRY, uR + cR, sR)
    sR = np.where(hR <= DRY, uL + 2 * cL, sR)
    sL = np.where(hR <= DRY, uL - cL, sL)

    qL, qR = hL * uL, hR * uR
    f1L, f1R = qL, qR
    f2L, f2R = qL * uL + 0.5 * G * hL ** 2, qR * uR + 0.5 * G * hR ** 2
    f3L, f3R = qL * vL, qR * vR
    den = np.where(np.abs(sR - sL) < 1e-12, 1.0, sR - sL)

    def pick(fL, fR, uLc, uRc):
        mid = (sR * fL - sL * fR + sL * sR * (uRc - uLc)) / den
        return np.where(sL >= 0, fL, np.where(sR <= 0, fR, mid))

    f1 = pick(f1L, f1R, hL, hR)
    f2 = pick(f2L, f2R, qL, qR)
    f3 = pick(f3L, f3R, hL * vL, hR * vR)
    both_dry = (hL <= DRY) & (hR <= DRY)
    z = np.zeros_like(f1)
    return np.where(both_dry, z, f1), np.where(both_dry, z, f2), np.where(both_dry, z, f3)


def solve(nx, ny, lx, ly, h0_fun, t_end, bc, dam=None, cfl=0.45,
          out_times=(), gauges=(), dt_gauge=0.05, progress=None):
    """Run the 2D solver.

    bc: dict with 'xmin', 'xmax' in {'wall','open'} and 'y' a callable x -> 'wall'/'open'
        applied to both y = 0 and y = ly (the reservoir walls are solid, the floodplain open).
    dam: None, or dict(x=..., gap=(y0, y1)) - a thin reflective wall at x with an opening.
    gauges: list of (x, y) probe positions, sampled every dt_gauge.
    Returns x, y, snapshots {t: (h, u, v)}, gauges {(x,y): (t, h)}, mass (t, M, outflow),
    cpu_s and the number of steps.
    """
    dx, dy = lx / nx, ly / ny
    xc = (np.arange(nx) + 0.5) * dx
    yc = (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(xc, yc, indexing="ij")

    h = h0_fun(X, Y).astype(float)
    hu = np.zeros_like(h)
    hv = np.zeros_like(h)

    # side walls along y: solid where bc['y'](x) == 'wall'
    y_wall = np.array([bc["y"](x) == "wall" for x in xc])

    # internal dam: reflective x-interface at the index closest to dam['x']
    i_dam = None
    if dam is not None:
        i_dam = int(round(dam["x"] / dx))                     # interface index in 0..nx
        gap = (yc >= dam["gap"][0]) & (yc <= dam["gap"][1])
        dam_face = ~gap                                       # True where the wall is solid

    t = 0.0
    snaps = {}
    out_times = sorted(out_times)
    i_out = 0
    gauge_idx = [(min(int(gx / dx), nx - 1), min(int(gy / dy), ny - 1)) for gx, gy in gauges]
    gauge_t, gauge_h = [], [[] for _ in gauges]
    next_gauge = 0.0
    mass_t, mass_M, mass_out = [], [], []
    outflow = 0.0
    cell = dx * dy
    t0 = time.perf_counter()
    n_steps = 0

    while True:
        if t >= next_gauge - 1e-12:
            gauge_t.append(t)
            for k, (i, j) in enumerate(gauge_idx):
                gauge_h[k].append(h[i, j])
            mass_t.append(t)
            mass_M.append(float(h.sum() * cell))
            mass_out.append(outflow)
            next_gauge += dt_gauge
        while i_out < len(out_times) and t >= out_times[i_out] - 1e-12:
            wet = h > DRY
            snaps[out_times[i_out]] = (h.copy(),
                                       np.where(wet, hu / np.maximum(h, DRY), 0.0),
                                       np.where(wet, hv / np.maximum(h, DRY), 0.0))
            i_out += 1
        if t >= t_end - 1e-12:
            break

        wet = h > DRY
        u = np.where(wet, hu / np.maximum(h, DRY), 0.0)
        v = np.where(wet, hv / np.maximum(h, DRY), 0.0)
        c = np.sqrt(G * h)
        smax = max(np.max(np.abs(u) + c), np.max(np.abs(v) + c), 1e-8)
        dt = cfl * min(dx, dy) / smax
        targets = [t_end, next_gauge] + ([out_times[i_out]] if i_out < len(out_times) else [])
        dt = min(dt, min(tt for tt in targets if tt > t + 1e-12) - t)

        # ---------------- x direction ----------------
        hL = np.vstack([h[:1], h]); hR = np.vstack([h, h[-1:]])
        uL = np.vstack([-u[:1] if bc["xmin"] == "wall" else u[:1], u])
        uR = np.vstack([u, -u[-1:] if bc["xmax"] == "wall" else u[-1:]])
        vL = np.vstack([v[:1], v]); vR = np.vstack([v, v[-1:]])
        f1, f2, f3 = _hll(hL, uL, vL, hR, uR, vR)
        f1l, f2l, f3l = f1.copy(), f2.copy(), f3.copy()   # flux used by the cell on the left
        f1r, f2r, f3r = f1, f2, f3                        # flux used by the cell on the right

        if i_dam is not None:
            # reflective on both faces of the thin wall: only the pressure term survives
            left = h[i_dam - 1] if i_dam > 0 else h[0]
            right = h[i_dam] if i_dam < nx else h[-1]
            f1l[i_dam, dam_face] = 0.0
            f2l[i_dam, dam_face] = 0.5 * G * left[dam_face] ** 2
            f3l[i_dam, dam_face] = 0.0
            f1r[i_dam, dam_face] = 0.0
            f2r[i_dam, dam_face] = 0.5 * G * right[dam_face] ** 2
            f3r[i_dam, dam_face] = 0.0

        dh = -(f1l[1:] - f1r[:-1]) / dx
        dhu = -(f2l[1:] - f2r[:-1]) / dx
        dhv = -(f3l[1:] - f3r[:-1]) / dx
        # mass leaving through the x boundaries
        out_x = 0.0
        if bc["xmax"] == "open":
            out_x += f1l[-1].sum() * dy
        if bc["xmin"] == "open":
            out_x -= f1r[0].sum() * dy

        # ---------------- y direction ----------------
        gL = np.hstack([h[:, :1], h]); gR = np.hstack([h, h[:, -1:]])
        wall0 = y_wall[:, None]
        vLy = np.hstack([np.where(wall0, -v[:, :1], v[:, :1]), v])
        vRy = np.hstack([v, np.where(wall0, -v[:, -1:], v[:, -1:])])
        uLy = np.hstack([u[:, :1], u]); uRy = np.hstack([u, u[:, -1:]])
        g1, g2, g3 = _hll(gL, vLy, uLy, gR, vRy, uRy)      # normal = y, transverse = x
        dh += -(g1[:, 1:] - g1[:, :-1]) / dy
        dhv += -(g2[:, 1:] - g2[:, :-1]) / dy
        dhu += -(g3[:, 1:] - g3[:, :-1]) / dy
        out_y = (g1[:, -1] * ~y_wall).sum() * dx - (g1[:, 0] * ~y_wall).sum() * dx

        h = np.maximum(h + dt * dh, 0.0)
        hu = np.where(h > DRY, hu + dt * dhu, 0.0)
        hv = np.where(h > DRY, hv + dt * dhv, 0.0)
        outflow += dt * (out_x + out_y)
        t += dt
        n_steps += 1
        if progress and n_steps % progress == 0:
            print(f"    t={t:6.3f} s  step {n_steps}  [{time.perf_counter()-t0:.0f} s]", flush=True)

    return dict(x=xc, y=yc, snapshots=snaps,
                gauges={g: (np.array(gauge_t), np.array(gauge_h[k])) for k, g in enumerate(gauges)},
                mass=(np.array(mass_t), np.array(mass_M), np.array(mass_out)),
                cpu_s=time.perf_counter() - t0, n_steps=n_steps, dx=dx, dy=dy)
