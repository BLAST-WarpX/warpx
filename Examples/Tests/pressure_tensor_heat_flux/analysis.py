#!/usr/bin/env python3

# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL

"""Check the pressure tensor and heat flux diagnostics against the particle data.

The gridded components must equal the moments computed here from the particles:
nearest-grid-point cell, cell mean of u = gamma*v first, then each u is Lorentz
transformed to the frame moving with that mean, giving u' and gamma', and
P_ij = (m/V) sum w u'_i u'_j / gamma',  Q_i = (m c^2/V) sum w (gamma' - 1) u'_i / gamma'.
In RZ, u is expressed in the local (r, theta, z) basis. Where T_<species> is also
written, the trace of P must equal 3 n q_e T.
"""

import sys

import numpy as np
import yt
from scipy.constants import c, e, m_e, m_p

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
    up = lorentz_transform(u, um[:, ic])
    up2 = (up**2).sum(axis=0)
    gp = np.sqrt(1.0 + up2 / c**2)
    P = np.stack([np.bincount(ic, w * up[i] * up[j] / gp, nc) for i, j in PAIRS])
    # (gamma - 1) c^2 = u^2/(gamma + 1)
    Q = np.stack(
        [np.bincount(ic, w * up2 / (gp + 1.0) * up[k] / gp, nc) for k in range(3)]
    )
    return P * mass / volume, Q * mass / volume, W / volume


def lorentz_transform(u, U):
    """u = gamma*v of each particle in the frame moving with U = gamma*v (per particle)."""
    U2 = (U**2).sum(axis=0)
    G = np.sqrt(1.0 + U2 / c**2)
    g = np.sqrt(1.0 + (u**2).sum(axis=0) / c**2)
    udotU = (u * U).sum(axis=0)
    # (G - 1)/U^2 = 1/(c^2 (G + 1)), finite at U = 0
    return u + (udotU / (c**2 * (G + 1.0)) - g) * U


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
    Pp, Qp, n = particle_moments(species, MASSES[species])

    err_P = np.abs(Pg - Pp).max() / np.abs(Pp).max()
    err_Q = np.abs(Qg - Qp).max() / np.abs(Qp).max()
    print(
        f"{species}: max relative difference grid vs particles: P {err_P:.2e}, Q {err_Q:.2e}"
    )
    assert err_P < rtol and err_Q < rtol

    if ("boxlib", f"T_{species}") in ds.field_list:
        T = grid[("boxlib", f"T_{species}")].v.ravel()
        trace = Pg[0] + Pg[3] + Pg[5]
        err_T = np.abs(trace - 3.0 * n * e * T).max() / trace.max()
        print(f"{species}: max relative difference trace(P) vs 3 n q_e T: {err_T:.2e}")
        assert err_T < rtol
