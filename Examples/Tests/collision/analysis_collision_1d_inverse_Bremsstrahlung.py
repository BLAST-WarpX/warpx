#!/usr/bin/env python3

# Copyright 2026 The WarpX Community
#
# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL
#
# This analyzes inputs_test_1d_collision_z_inverse_Bremsstrahlung2.
# It compares reduced diagnostics against the cell-uniform analytic update
# used by InverseBremsstrahlung.cpp.

import os

import numpy as np
from scipy import constants


def read_reduced_diag(filename):
    return np.loadtxt(os.path.join("diags", "reducedfiles", filename), skiprows=1)


particle_energy = read_reduced_diag("particle_energy.txt")
particle_momentum = read_reduced_diag("particle_momentum.txt")
particle_number = read_reduced_diag("particle_number.txt")

time = particle_energy[:, 1]
n_steps = particle_energy[:, 0].astype(int)

# Reduced diagnostic column order for species_names = electrons ions photons.
total_energy = particle_energy[:, 2]
electron_energy = particle_energy[:, 3]
ion_energy = particle_energy[:, 4]
photon_energy = particle_energy[:, 5]

total_pz = particle_momentum[:, 4]
electron_pz = particle_momentum[:, 7]
ion_pz = particle_momentum[:, 10]
photon_pz = particle_momentum[:, 13]

electron_weight = particle_number[:, 7]
ion_weight = particle_number[:, 8]
photon_weight = particle_number[:, 9]

# Values from inputs_test_1d_collision_z_inverse_Bremsstrahlung2.
n_e = 5.47e30
n_i = 5.47e31
# n_p = 5.47e28
# L = 1.0e-7
T_e_eV = 2.0
T_i_eV = 2.0
Z_i = 5.0
m_i = 20065.0 * constants.m_e
photon_uz = 0.02 * constants.c

m_e_eV = constants.m_e * constants.c**2 / constants.e
gamma_e = 1.0e6 / m_e_eV + 1.0
electron_uz = constants.c * np.sqrt(gamma_e**2 - 1.0)

dt = time[n_steps > 0][0] / n_steps[n_steps > 0][0]

photon_energy_per_weight = constants.m_e * constants.c * abs(photon_uz)
photon_pz_per_weight = constants.m_e * photon_uz


def debye_length(number_density, temperature_eV, charge, mass):
    temperature_J = temperature_eV * constants.e
    radius = 1.0 / np.cbrt(4.0 / 3.0 * np.pi * number_density)
    e_fermi = (
        constants.hbar**2
        / (2.0 * mass)
        * (3.0 * np.pi**2 * number_density) ** (2.0 / 3.0)
    )
    debye_sq = max(
        constants.epsilon_0
        * (temperature_J + 2.0 / 3.0 * e_fermi)
        / (charge**2 * number_density),
        radius**2,
    )
    return np.sqrt(debye_sq)


debye_e = debye_length(n_e, T_e_eV, constants.e, constants.m_e)
debye_i = debye_length(n_i, T_i_eV, Z_i * constants.e, m_i)
global_debye = 1.0 / np.sqrt(1.0 / debye_e**2 + 1.0 / debye_i**2)

VTe = np.sqrt(constants.e * T_e_eV / constants.m_e)
VTi = np.sqrt(constants.e * T_i_eV / m_i)
electron_rest_energy = constants.m_e * constants.c**2
fermi_energy_e = (
    constants.hbar**2 / (2.0 * constants.m_e) * (3.0 * np.pi**2 * n_e) ** (2.0 / 3.0)
)
mu_norm = m_i / (constants.m_e + m_i)
b0_factor = constants.e**2 / (2.0 * np.pi * constants.epsilon_0 * electron_rest_energy)
bqm_factor = constants.hbar / (2.0 * constants.m_e * constants.c)
nuei_factor = (
    np.sqrt(2.0)
    * constants.e**4
    / (12.0 * np.pi**1.5 * (constants.epsilon_0 * constants.m_e) ** 2)
)

omega_pe_sq = n_e * constants.e**2 / (constants.m_e * constants.epsilon_0)
omega_pi_sq = n_i * (Z_i * constants.e) ** 2 / (m_i * constants.epsilon_0)
global_plasma_frequency = np.sqrt(omega_pe_sq + omega_pi_sq)
eratio = constants.hbar * global_plasma_frequency / photon_energy_per_weight

analytic_photon_weight = np.empty_like(time)
analytic_photon_energy = np.empty_like(time)
analytic_photon_pz = np.empty_like(time)
analytic_ion_energy = np.empty_like(time)
analytic_ion_pz = np.empty_like(time)
analytic_electron_energy = np.empty_like(time)
analytic_electron_pz = np.empty_like(time)
analytic_nuei = np.empty_like(time)
analytic_drude_correction = np.empty_like(time)
analytic_nu_ib = np.empty_like(time)
analytic_absorbed_fraction = np.empty_like(time)

cur_photon_weight = photon_weight[0]
cur_photon_energy = photon_energy[0]
cur_photon_pz = photon_pz[0]
cur_ion_pz = ion_pz[0]
cur_electron_pz = electron_pz[0]
cur_ion_energy = ion_energy[0]
cur_electron_energy = electron_energy[0]


def kinetic_energy_from_pz_per_weight(pz_per_weight, mass):
    u = pz_per_weight / mass
    gamma = np.sqrt(1.0 + u**2 / constants.c**2)
    return mass * u**2 / (1.0 + gamma)


def collision_frequency(electron_uz_local, ion_uz_local):
    g12sq = 3.0 * VTe**2 + 3.0 * VTi**2 + (electron_uz_local - ion_uz_local) ** 2
    g12sq_norm = g12sq / constants.c**2
    b0 = (
        b0_factor
        * Z_i
        / (mu_norm * g12sq_norm + 2.0 * fermi_energy_e / electron_rest_energy)
    )
    bmin_qm = bqm_factor / (mu_norm * np.sqrt(g12sq_norm))
    bmin = max(0.5 * b0, bmin_qm)
    coulomb_log = max(2.0, 0.5 * np.log(1.0 + global_debye**2 / bmin**2))
    return nuei_factor * n_i * Z_i**2 * coulomb_log / VTe**3


assert np.array_equal(n_steps, np.arange(n_steps.size))

for i, step in enumerate(n_steps):
    if step > 0:
        electron_uz_local = cur_electron_pz / (electron_weight[0] * constants.m_e)
        ion_uz_local = cur_ion_pz / (ion_weight[0] * m_i)
        nuei = collision_frequency(electron_uz_local, ion_uz_local)
        wratio = nuei * constants.hbar / photon_energy_per_weight
        drude_correction = nuei / (1.0 + wratio**2)
        nu_ib = 0.5 * eratio**2 * drude_correction
        absorbed_fraction = min(nu_ib * dt, 1.0)

        absorbed_weight = cur_photon_weight * absorbed_fraction
        absorbed_energy = absorbed_weight * photon_energy_per_weight
        absorbed_pz = absorbed_weight * photon_pz_per_weight

        ion_energy_before = ion_weight[0] * kinetic_energy_from_pz_per_weight(
            cur_ion_pz / ion_weight[0], m_i
        )
        cur_ion_pz += absorbed_pz
        ion_energy_after = ion_weight[0] * kinetic_energy_from_pz_per_weight(
            cur_ion_pz / ion_weight[0], m_i
        )
        ion_energy_change = ion_energy_after - ion_energy_before
        cur_ion_energy += ion_energy_change

        electron_energy_change = absorbed_energy - ion_energy_change
        cur_electron_energy += electron_energy_change

        cur_photon_weight -= absorbed_weight
        cur_photon_energy -= absorbed_energy
        cur_photon_pz -= absorbed_pz

    electron_uz_local = cur_electron_pz / (electron_weight[0] * constants.m_e)
    ion_uz_local = cur_ion_pz / (ion_weight[0] * m_i)
    nuei = collision_frequency(electron_uz_local, ion_uz_local)
    wratio = nuei * constants.hbar / photon_energy_per_weight
    drude_correction = nuei / (1.0 + wratio**2)
    nu_ib = 0.5 * eratio**2 * drude_correction

    analytic_photon_weight[i] = cur_photon_weight
    analytic_photon_energy[i] = cur_photon_energy
    analytic_photon_pz[i] = cur_photon_pz
    analytic_ion_pz[i] = cur_ion_pz
    analytic_electron_pz[i] = cur_electron_pz
    analytic_ion_energy[i] = cur_ion_energy
    analytic_electron_energy[i] = cur_electron_energy
    analytic_nuei[i] = nuei
    analytic_drude_correction[i] = drude_correction
    analytic_nu_ib[i] = nu_ib
    analytic_absorbed_fraction[i] = min(nu_ib * dt, 1.0)

analytic_total_energy = (
    analytic_electron_energy + analytic_ion_energy + analytic_photon_energy
)
analytic_total_pz = analytic_electron_pz + analytic_ion_pz + analytic_photon_pz


def assert_close(name, simulated, analytic, rtol, atol=0.0):
    diff = np.max(np.abs(simulated - analytic))
    scale = max(np.max(np.abs(analytic)), atol)
    rel = diff / scale if scale > 0.0 else diff
    print(f"{name}: max abs diff = {diff:.18e}, max rel diff = {rel:.18e}")
    assert np.allclose(simulated, analytic, rtol=rtol, atol=atol)


print(f"dt = {dt:.18e} s")
print(f"initial nuei = {analytic_nuei[0]:.18e} 1/s")
print(f"final nuei = {analytic_nuei[-1]:.18e} 1/s")
print(f"global plasma frequency = {global_plasma_frequency:.18e} rad/s")
print(f"final Drude correction = {analytic_drude_correction[-1]:.18e} 1/s")
print(f"final nu_ib = {analytic_nu_ib[-1]:.18e} 1/s")
print(f"final absorbed fraction per step = {analytic_absorbed_fraction[-1]:.18e}")

absorption_rtol = 1.0e-5
assert_close(
    "photon weight", photon_weight, analytic_photon_weight, rtol=absorption_rtol
)
assert_close(
    "photon energy", photon_energy, analytic_photon_energy, rtol=absorption_rtol
)
assert_close("photon pz", photon_pz, analytic_photon_pz, rtol=absorption_rtol)
assert_close("ion pz", ion_pz, analytic_ion_pz, rtol=absorption_rtol, atol=1.0e-30)
assert_close("electron pz", electron_pz, analytic_electron_pz, rtol=absorption_rtol)
assert_close("ion energy", ion_energy, analytic_ion_energy, rtol=absorption_rtol)
assert_close(
    "electron energy", electron_energy, analytic_electron_energy, rtol=absorption_rtol
)
assert_close("total energy", total_energy, analytic_total_energy, rtol=2.0e-13)
assert_close("total pz", total_pz, analytic_total_pz, rtol=2.0e-13)
