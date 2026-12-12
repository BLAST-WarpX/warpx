#!/usr/bin/env python3
"""
Analysis of the 1D charge exchange tests with background_mcc.

Ions start at E0 = 100 eV in a cold He background (kT = 0.026 eV). In a charge
exchange A+ + B -> A + B+, the simulated ion continues as the new ion B+.

- With the default `forward` scattering angle model, the new ion B+ keeps the
  velocity of the background atom it was formed from, so its energy drops to the
  thermal energy of the gas. The ions that have not yet undergone charge exchange
  keep E0, and the mean ion energy at time t is

      E(t) = E0 * S(t) + 1.5 * k * T * (1 - S(t)),  with  S(t) = exp(-n * sigma * v * t),

  where sigma is the cross section at the center-of-mass energy E0/2 (equal
  masses). This checks the charge exchange rate; the thermal term (about 4e-4 E0)
  is below the statistical noise.

- With `backward` and equal masses, the velocities of the two particles are
  swapped, so the new ion B+ leaves with the velocity of the incoming ion A+.
  The mean ion energy must stay E0.

Usage: analysis_charge_exchange_background_mcc.py [--backward]
"""

import sys

import numpy as np
from scipy.constants import e, k, u

backward = "--backward" in sys.argv[1:]

E0 = 100.0  # initial ion energy [eV]
T = 300.0  # background temperature [K]
n = 1.0e20  # background density [m^-3]
m = 4.002602 * u  # He mass [kg]

cross_section_data = np.loadtxt(
    "../../../../warpx-data/MCC_cross_sections/He/charge_exchange.dat"
)
sigma = np.interp(E0 / 2.0, cross_section_data[:, 0], cross_section_data[:, 1])
v = np.sqrt(2.0 * E0 * e / m)
nu = n * sigma * v

# columns: step, time, total energy, he_ions energy
data = np.loadtxt("diags/reducedfiles/particle_energy.txt")
t = data[:, 1]
energy_ratio = data[:, 2] / data[0, 2]

if backward:
    expected_ratio = np.ones_like(t)
    # Only round-off from the velocity swap is expected.
    tolerance = 1.0e-6
else:
    S = np.exp(-nu * t)
    expected_ratio = S + 1.5 * k * T / (E0 * e) * (1.0 - S)
    # With 64000 ions, the statistical error on S is about 0.002.
    tolerance = 0.01

print("time [s]    E/E0 (simulation)    E/E0 (theory)")
for ti, sim, th in zip(t, energy_ratio, expected_ratio):
    print(f"{ti:.3e}   {sim:.6f}             {th:.6f}")

error = np.max(np.abs(energy_ratio - expected_ratio))
print(f"max |error| = {error:.2e}, tolerance = {tolerance:.0e}")
assert error < tolerance
