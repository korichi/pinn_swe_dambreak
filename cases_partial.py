"""Test 3 - two-dimensional partial dam break (Fraccarollo & Toro 1995).

Geometry as given in the manuscript and confirmed by the published setup: a 1 m x 2 m reservoir
discharging through a 0.4 m breach, centred, into a 3 m x 2 m initially dry floodplain whose three
outer boundaries are open. Horizontal, frictionless bed, reservoir depth 0.6 m.
"""
PARTIAL = dict(lx=4.0, ly=2.0, x_dam=1.0, breach=(0.8, 1.2), h_res=0.6, t_end=10.0)

# Table 2 of the manuscript; 9B is absent there and was measured on its Figure 3.
GAUGES = {"-5A": (0.18, 1.00), "-4B": (0.15, 0.50), "C": (0.48, 0.40),
          "O": (1.00, 1.00), "4": (1.00, 1.16), "4A": (1.32, 1.00),
          "5B": (1.45, 1.25), "8A": (1.72, 1.00), "9B": (1.80, 1.45),
          "10A": (2.02, 1.00)}
GAUGES_FROM_FIGURE = {"9B"}          # not listed in Table 2


def initial_depth(X, Y):
    import numpy as np
    return np.where(X <= PARTIAL["x_dam"], PARTIAL["h_res"], 0.0)


def boundary():
    return dict(xmin="wall", xmax="open",
                y=lambda x: "wall" if x < PARTIAL["x_dam"] else "open")
