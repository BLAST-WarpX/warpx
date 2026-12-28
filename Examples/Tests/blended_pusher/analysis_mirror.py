#!/usr/bin/env python3

# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL

# Electrons bouncing in a magnetic mirror at 58 radians of cyclotron motion per
# step: constant energy, turning point where B = B0/sin^2(60 deg), and the bounce
# period 2 pi L / v_perp of the harmonic well mu B0 z^2/L^2.

import numpy as np
from scipy.constants import c

L = 0.067


def load(name):
    """time, z and gamma of the single electron of a species, every step"""
    path = f"diags/reducedfiles/{name}.txt"
    with open(path) as f:
        cols = [c.split("]")[1].split("(")[0] for c in f.readline().split()]
    data = np.loadtxt(path)
    return [data[:, cols.index(c)] for c in ("time", "zmax", "gmax")]


for name in ("e10", "e100", "e1000"):
    t, z, gamma = load(name)
    g = gamma[0]
    assert np.all(np.abs(gamma / g - 1) < 1e-10), "B does no work"
    zturn = L * np.sqrt(1 / 3)
    period = 2 * np.pi * L / (c * np.sqrt(1 - 1 / g**2) * np.sin(np.pi / 3))
    up = np.nonzero((z[:-1] < 0) & (z[1:] >= 0))[0]
    cross = t[up] - z[up] * (t[up + 1] - t[up]) / (z[up + 1] - z[up])
    measured = (cross[-1] - cross[0]) / (len(cross) - 1)
    print(
        f"{name}: zmax {np.abs(z).max():.5g} m, expected {zturn:.5g} m; "
        f"period {measured:.5g} s, expected {period:.5g} s"
    )
    assert abs(measured / period - 1) < 0.03
    assert abs(np.abs(z).max() / zturn - 1) < 0.05
