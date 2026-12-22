#!/usr/bin/env python3

# Copyright 2026 The Regents of the University of California, through Lawrence
#           Berkeley National Laboratory (subject to receipt of any required
#           approvals from the U.S. Dept. of Energy). All rights reserved.
#
# This file is part of WarpX.
#
# Authors: David Grote, Axel Huebl
# License: BSD-3-Clause-LBNL

"""
This script tests the solenoid lattice element.
The input file sends three electrons through two solenoids.
The final positions and momenta are compared to trajectories that are integrated in the
exact magnetic field of cylindrical current sheets, while the element uses an expansion in the radius.
"""

import sys

import numpy as np
import yt
from scipy.constants import c, e, m_e
from scipy.integrate import solve_ivp
from scipy.special import ellipe, ellipk

yt.funcs.mylog.setLevel(50)

# Start and end of the field, field in the center [T], length and radius of the coil [m], as in the inputs file
solenoids = [(-0.1, 0.5, 0.015, 0.1, 0.025), (0.6, 1.2, -0.01, 0.06, 0.03)]

# Points and weights to integrate over the length of the coil
points, weights = np.polynomial.legendre.leggauss(40)


def magnetic_field(x, y, z):
    """Exact field of the solenoids, as the sum of the fields of current loops"""
    r = np.hypot(x, y)
    Br_over_r = 0.0
    Bz = 0.0
    for start, end, B0, length, radius in solenoids:
        if start <= z <= end:
            dz = z - 0.5 * (start + end) - 0.5 * length * points
            q = (radius + r) ** 2 + dz**2
            p = (radius - r) ** 2 + dz**2
            K = ellipk(4 * radius * r / q)
            E = ellipe(4 * radius * r / q)
            w = 0.5 * length * weights / (2 * np.pi * np.sqrt(q))
            # Scale the field to B0 in the center
            w *= B0 * np.sqrt(1 + (2 * radius / length) ** 2)
            Bz += np.sum(w * (K + (radius**2 - r**2 - dz**2) / p * E))
            Br_over_r += np.sum(
                w * dz / r**2 * ((radius**2 + r**2 + dz**2) / p * E - K)
            )
    return np.array([x * Br_over_r, y * Br_over_r, Bz])


def equation_of_motion(t, state):
    u = state[3:]
    v = u / np.sqrt(1 + np.dot(u, u) / c**2)
    return np.concatenate([v, -e / m_e * np.cross(v, magnetic_field(*state[:3]))])


ds = yt.load(sys.argv[1])
ad = ds.all_data()
x_sim = np.array([ad["electron", f"particle_position_{d}"].v for d in "xyz"]).T
u_sim = np.array([ad["electron", f"particle_momentum_{d}"].v for d in "xyz"]).T / m_e

# Initial positions [m] and momenta gamma*beta, as in the inputs file
x_start = [[0.002, 0.0, 0.0], [0.0, 0.008, 0.0], [-0.005, 0.001, 0.0]]
u_start = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.002, -0.004, 1.0]]
assert len(x_sim) == len(x_start)

# Transform the output to the lab frame, where each particle then has its own time
t_sim = np.full(len(x_sim), float(ds.current_time))
gamma_boost = float(str(ds.parameters.get("warpx.gamma_boost", 1.0)).split("#")[0])
if gamma_boost > 1.0:
    uz_boost = np.sqrt(gamma_boost**2 - 1.0) * c
    gamma = np.sqrt(1.0 + np.sum(u_sim**2, axis=1) / c**2)
    u_sim[:, 2] = gamma_boost * u_sim[:, 2] + uz_boost * gamma
    t_sim, x_sim[:, 2] = (
        gamma_boost * t_sim + uz_boost * x_sim[:, 2] / c**2,
        gamma_boost * x_sim[:, 2] + uz_boost * t_sim,
    )

# Small enough to notice if the non-linear terms of the solenoid field are missing
tolerance = 1.5e-4

for x0, u0 in zip(x_start, u_start):
    trajectory = solve_ivp(
        equation_of_motion,
        (0.0, t_sim.max()),
        np.concatenate([x0, np.array(u0) * c]),
        method="DOP853",
        rtol=1e-9,
        atol=1e-12,
        max_step=5e-11,
        dense_output=True,
    ).sol
    final = trajectory(t_sim).T

    # The order of the particles in the output is not fixed
    i = np.argmin(np.linalg.norm(x_sim - final[:, :3], axis=1))
    x, u = final[i, :3], final[i, 3:]
    error_x = np.linalg.norm(x_sim[i] - x) / np.hypot(x[0], x[1])
    error_u = np.linalg.norm(u_sim[i] - u) / np.hypot(u[0], u[1])
    print(
        f"Error in position: {error_x:.2e}, in momentum: {error_u:.2e}, tolerance: {tolerance}"
    )
    assert error_x < tolerance
    assert error_u < tolerance
