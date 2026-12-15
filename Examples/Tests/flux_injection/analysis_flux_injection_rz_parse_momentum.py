#!/usr/bin/env python3

"""
This script tests the flux injection in RZ with a momentum that depends on
the position (momenta in units of m_e*c).

- electron: injected through the plane z = 0 with u_x = k*x, u_y = k*y, u_z = u0,
  where (x, y) is the Cartesian position at injection.
- electron_r: injected through the cylinder r = R with (u_r, u_theta, u_z)
  given by (k*x, k*y, k*z) in the local frame, where x = r and y = 0.
  Hence u_r = k*R and u_theta = 0 for all particles, at any angle theta.

Without fields, each particle moves on a straight line from its injection
point, which can be reconstructed from its current position and momentum.
The script checks that the momentum of every particle matches the expressions
at that point.
"""

import sys

import numpy as np
import yt
from scipy.constants import c, m_e

yt.funcs.mylog.setLevel(0)

# from the input script
k = 0.05
u0 = 0.1
R = 0.5

tolerance = 1.0e-10 * u0

ad = yt.load(sys.argv[1]).all_data()


def read(species):
    r = ad[species, "particle_position_x"].v
    theta = ad[species, "particle_theta"].v
    z = ad[species, "particle_position_y"].v
    u = [ad[species, f"particle_momentum_{d}"].v / (m_e * c) for d in "xyz"]
    print(
        f"{species}: {r.size} particles, theta in [{theta.min():.2f}, {theta.max():.2f}]"
    )
    assert r.size > 100
    # the particles must be spread around the axis for the test to be meaningful
    assert theta.min() < -3.0 and theta.max() > 3.0
    return r, theta, z, u


def check(name, value, expected):
    print(f"  max |{name}|: {np.max(np.abs(value - expected))}")
    assert np.allclose(value, expected, rtol=0.0, atol=tolerance)


# Injection through the plane z = 0
r, theta, z, (ux, uy, uz) = read("electron")
x0 = r * np.cos(theta) - ux * z / uz
y0 = r * np.sin(theta) - uy * z / uz
check("uz - u0", uz, u0)
check("ux - k*x0", ux, k * x0)
check("uy - k*y0", uy, k * y0)

# Injection through the cylinder r = R
r, theta, z, (ux, uy, uz) = read("electron_r")
ur = ux * np.cos(theta) + uy * np.sin(theta)
ut = -ux * np.sin(theta) + uy * np.cos(theta)
z0 = z - uz * (r - R) / ur
check("ut", ut, 0.0)
check("ur - k*R", ur, k * R)
check("uz - k*z0", uz, k * z0)
