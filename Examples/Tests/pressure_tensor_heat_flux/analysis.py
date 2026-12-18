#!/usr/bin/env python3

# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL

"""Check the pressure tensor and heat flux diagnostics against the particle data.

The gridded components must equal the central moments computed here from the
particles: nearest-grid-point cell, cell mean of u = gamma*v first, then the moments
about it. In RZ, u is expressed in the local (r, theta, z) basis.
"""

import sys

import numpy as np
import yt
from scipy.constants import m_e, m_p

yt.funcs.mylog.setLevel(50)

PAIRS = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
MASSES = {"electron": m_e, "ion": m_p}

ds = yt.load(sys.argv[1])
ad = ds.all_data()
rz = any(f[1] == "particle_theta" for f in ds.field_list)
dirs = "rtz" if rz else "xyz"
ndim = 2 if rz else 3

ncell = tuple(int(n) for n in ds.domain_dimensions[:ndim])
lo = ds.domain_left_edge.v[:ndim]
dx = ((ds.domain_right_edge - ds.domain_left_edge) / ds.domain_dimensions).v[:ndim]
grid = ds.covering_grid(
    level=0, left_edge=ds.domain_left_edge, dims=ds.domain_dimensions
)
if rz:
    r_lo = lo[0] + np.arange(ncell[0]) * dx[0]
    volume = np.repeat(
        (np.pi * ((r_lo + dx[0]) ** 2 - r_lo**2) * dx[1])[:, None], ncell[1], 1
    ).ravel()
else:
    volume = np.full(np.prod(ncell), np.prod(dx))


def particle_moments(species, mass):
    """P (6 components) and Q (3 components) per cell from the particle data."""
    pos = [ad[(species, f"particle_position_{a}")].v for a in "xyz"[:ndim]]
    u = np.stack([ad[(species, f"particle_momentum_{a}")].v / mass for a in "xyz"])
    if rz:
        theta = ad[(species, "particle_theta")].v
        cos, sin = np.cos(theta), np.sin(theta)
        u = np.stack([cos * u[0] + sin * u[1], -sin * u[0] + cos * u[1], u[2]])
    w = ad[(species, "particle_weight")].v
    idx = [
        np.clip(((p - p0) / h).astype(int), 0, n - 1)
        for p, p0, h, n in zip(pos, lo, dx, ncell)
    ]
    ic = np.ravel_multi_index(idx, ncell)
    nc = volume.size
    W = np.bincount(ic, w, nc)
    um = np.stack([np.bincount(ic, w * u[k], nc) for k in range(3)]) / W
    du = u - um[:, ic]
    du2 = (du**2).sum(axis=0)
    P = np.stack([np.bincount(ic, w * du[i] * du[j], nc) for i, j in PAIRS])
    Q = 0.5 * np.stack([np.bincount(ic, w * du2 * du[k], nc) for k in range(3)])
    return P * mass / volume, Q * mass / volume


# scipy and WarpX may use different CODATA releases for m_e/m_p, which enter the
# particle-side moments through the momentum-to-u conversion (relative change ~1e-10).
rtol = 1e-9

species_list = [s for s in MASSES if (s, "particle_weight") in ds.field_list]
assert species_list
for species in species_list:
    P_names = [f"P{dirs[i]}{dirs[j]}_{species}" for i, j in PAIRS]
    Q_names = [f"Q{d}_{species}" for d in dirs]
    Pg = np.stack([grid[("boxlib", n)].v.ravel() for n in P_names])
    Qg = np.stack([grid[("boxlib", n)].v.ravel() for n in Q_names])
    Pp, Qp = particle_moments(species, MASSES[species])

    err_P = np.abs(Pg - Pp).max() / np.abs(Pp).max()
    err_Q = np.abs(Qg - Qp).max() / np.abs(Qp).max()
    print(
        f"{species}: max relative difference grid vs particles: P {err_P:.2e}, Q {err_Q:.2e}"
    )
    assert err_P < rtol and err_Q < rtol
