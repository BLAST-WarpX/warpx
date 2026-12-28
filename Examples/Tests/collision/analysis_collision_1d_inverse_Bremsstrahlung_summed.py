#!/usr/bin/env python3
# Copyright 2026 The WarpX Community
# License: BSD-3-Clause-LBNL

"""Check the one-step photon losses and species-resolved energy and impulse."""

import sys

import numpy as np
from read_raw_data import read_reduced_diags
from scipy.constants import c, e, epsilon_0, hbar, m_e


def diagnostic(name):
    _, data = read_reduced_diags(f"diags/reducedfiles/particle_{name}.txt")
    np.testing.assert_array_equal(data["step"], [0, 1])
    return data


energy = diagnostic("energy")
momentum = diagnostic("momentum")
number = diagnostic("number")

# For opposite counterstreams, kT = m<u.v>/3. Both ion
# species are in the ln Lambda = 2 regime, so nu_ei is proportional to n_i Z_i^2.
n = 1.0e30
case = sys.argv[1]
assert case in ("unsplit", "split", "hot_cold")
density_fractions = np.array([1.0] if case == "unsplit" else [0.25, 0.75])
u = np.array([0.004, 0.008]) if case == "hot_cold" else 0.004
kT = m_e * c**2 * u**2 / (3 * np.sqrt(1 + u**2))
vth = np.sqrt(kT / m_e)
weighted_ion_density = 5 * n  # sum of n_i Z_i^2
nu = (
    np.sqrt(2)
    * e**4
    * weighted_ion_density
    * 2
    / (12 * np.pi**1.5 * (epsilon_0 * m_e) ** 2 * vth**3)
)
omega_p_sq = e**2 * n / (epsilon_0 * m_e) * (1 + 5 / 100)


def check(label, actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1.0e-7, atol=0, err_msg=label)


beams = [("photons", 0.001)]  # energy in units of m_e c^2
dt = 1.0e-15
if case == "hot_cold":
    beams.append(("photons2", 0.008))
    dt = 5.0e-16

absorbed = 0.0
electron_absorption = np.zeros_like(density_fractions)
impulse = np.zeros(3)
for beam, photon_energy in beams:
    omega = photon_energy * m_e * c**2 / hbar
    rates = 0.5 * omega_p_sq * density_fractions * nu / (omega**2 + nu**2)
    loss = dt * rates.sum()
    for label, values in [
        ("weight", number[f"{beam}_weight"]),
        ("energy", energy[beam]),
    ]:
        check(f"{beam} {label} loss", (values[0] - values[1]) / values[0], loss)

    # Weight each beam's measured loss by its own Drude response before adding.
    dE = energy[beam][0] - energy[beam][1]
    absorbed += dE
    electron_absorption += dE * rates / rates.sum()
    for j, axis in enumerate("xyz"):
        p = momentum[f"{beam}_{axis}"]
        dp = p[0] - p[1]
        check(f"{beam} p{axis} loss", dp / p[0], loss)
        impulse[j] += dp

# Check recipient shares separately from the rate, using the observed photon
# losses. Each ion receives its share of the net impulse from all beams.
for axis, dp in zip("xyz", impulse):
    for ion, fraction in [("ions1", 0.2), ("ions2", 0.8)]:
        p = momentum[f"{ion}_{axis}"]
        check(f"{ion} p{axis} share", (p[1] - p[0]) / dp, fraction)

recoil = sum(energy[ion][1] - energy[ion][0] for ion in ["ions1", "ions2"])
assert 0.003 < recoil / absorbed < 0.004, "ion recoil must be resolved"
for species, fraction in zip(
    ["electrons", "electrons2"], electron_absorption / absorbed
):
    gain = energy[species][1] - energy[species][0]
    check(f"{species} share after recoil", gain / (absorbed - recoil), fraction)
    for axis in "xyz":
        p = momentum[f"{species}_{axis}"]
        np.testing.assert_allclose(
            (p[1] - p[0]) / (absorbed / c),
            0,
            atol=1.0e-7,
            err_msg=f"{species} spurious p{axis} transfer",
        )
