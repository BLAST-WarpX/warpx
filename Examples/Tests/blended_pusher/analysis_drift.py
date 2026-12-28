#!/usr/bin/env python3

# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL

# Curvature and grad-B drift of electrons in a toroidal field, at 58 radians of
# cyclotron motion per step, against v_z = m (u_par^2 + u_perp^2/2) / (gamma q B0 R0).
# At large time steps the blended scheme gives about (1 - alpha + alpha^2) of the
# grad-B drift: the orbit it reduces by alpha samples alpha of the gradient.

import numpy as np
from scipy.constants import c, e, m_e

B0, R0 = 30.0, 0.1


def load(name):
    """time, z and gamma of the single electron of a species, every step"""
    path = f"diags/reducedfiles/{name}.txt"
    with open(path) as f:
        cols = [c.split("]")[1].split("(")[0] for c in f.readline().split()]
    data = np.loadtxt(path)
    return [data[:, cols.index(c)] for c in ("time", "zmax", "gmax")]


for name in ("par100", "perp100", "par1000", "perp1000"):
    t, z, gamma = load(name)
    g = gamma[0]
    assert np.all(np.abs(gamma / g - 1) < 1e-10), "B does no work"
    parallel = name.startswith("par")
    theory = -m_e * c**2 * (g**2 - 1) * (1 if parallel else 0.5) / (g * e * B0 * R0)
    if not parallel:
        alpha = 1 / np.sqrt(1 + (0.5 * 58 / g) ** 2)
        theory *= 1 - alpha + alpha**2
    n = len(t) // 4  # averages out the gyration
    drift = (z[-n:].mean() - z[:n].mean()) / (t[-n:].mean() - t[:n].mean())
    print(f"{name}: drift {drift:.5g} m/s, expected {theory:.5g} m/s")
    assert abs(drift / theory - 1) < 0.02
