#!/usr/bin/env python3

"""
This script checks the number_density_<species> field diagnostic.

The simulation contains electrons, field-ionizable carbon ions with an
initial ionization level of 2, neutrals and photons, with density profiles
that vary in space. The fields stay zero, so the ions are not ionized and the
particles do not move in x and z.

For each species, the number density must:
- integrate to the total weight of the particles of the species,
- follow the density profile of the species, up to the smoothing by the
  particle shape and the filter,
- be equal to rho_<species>/(Z q_e), since rho_<species> is deposited in the
  same way, but with the charge Z q_e of each particle. For the neutrals and
  the photons, rho_<species> is zero.
"""

import sys

import numpy as np
import yt
from scipy.constants import e

yt.funcs.mylog.setLevel(50)

# Parameters of the simulation, see inputs_test_2d_number_density_diags
L = 32.0e-6
n0 = 1.0e24

filename = sys.argv[1]
ds = yt.load(filename)
grid = ds.covering_grid(
    level=0, left_edge=ds.domain_left_edge, dims=ds.domain_dimensions
)
all_data = ds.all_data()

nx, nz = ds.domain_dimensions[0], ds.domain_dimensions[1]
dx, dz = L / nx, L / nz
x = (np.arange(nx) + 0.5) * dx
z = (np.arange(nz) + 0.5) * dz
X, Z = np.meshgrid(x, z, indexing="ij")

# Density profile and charge of the particles of each species
species_list = {
    "electrons": (n0 * (1 + 0.5 * np.cos(2 * np.pi * X / L)), -e),
    "ions": (0.25 * n0 * (1 + 0.5 * np.sin(2 * np.pi * Z / L)), 2 * e),
    "neutrals": (n0 * (1 + 0.5 * np.cos(2 * np.pi * (X + Z) / L)), 0.0),
    "photons": (0.5 * n0 * (1 + 0.5 * np.sin(2 * np.pi * X / L)), 0.0),
}

for species, (profile, charge) in species_list.items():
    n = grid["boxlib", f"number_density_{species}"].v.squeeze()
    rho = grid["boxlib", f"rho_{species}"].v.squeeze()

    # The number density integrates to the total weight of the particles
    total_weight = all_data[species, "particle_weight"].v.sum()
    error_total = abs(n.sum() * dx * dz - total_weight) / total_weight
    print(f"{species}: relative error of the integral = {error_total:.2e}")
    assert error_total < 1e-12

    # The number density follows the density profile
    error_profile = np.max(np.abs(n - profile)) / np.max(profile)
    print(f"{species}: maximum relative error on the profile = {error_profile:.2e}")
    assert error_profile < 0.03

    # rho_<species> is the number density times the charge of the particles
    if charge == 0.0:
        assert np.all(rho == 0.0)
    else:
        error_rho = np.max(np.abs(rho - charge * n)) / np.max(np.abs(rho))
        print(f"{species}: maximum relative difference with rho/q = {error_rho:.2e}")
        assert error_rho < 1e-12
