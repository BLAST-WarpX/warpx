#!/usr/bin/env python3

# Copyright 2022 David Grote
#
# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL

# This script tests the ion stopping model.
# It uses the same stopping power formulas and Coulomb logarithm that
# are used in the C++ to check the resulting particle energies.
#
# The species are:
#   ions1, ions2: stopping on electrons, constant and parsed background
#   ions3, ions4: stopping on ions, constant and parsed background
#   ions5: stopping on electrons with a fixed (user supplied) Coulomb logarithm
#   ions6: stopping on electrons with the full Chandrasekhar energy relaxation rate
#   ions7: stopping on ions with the full Chandrasekhar energy relaxation rate

import sys

import numpy as np
import yt
from scipy.constants import e, epsilon_0, hbar, k, m_e, m_p

# Define constants using the WarpX names for the evals below
q_e = e
kb = k

# Tolerance on the error in the final energy (in eV)
tolerance = 1.0e-7

last_filename = sys.argv[1]
last_it = 10


def coulomb_log(n_e, T, qq, m_b, m_a, E):
    """Coulomb logarithm, 1/2 ln[(b_cl^2 + (lambda_De + b_q)^2)/(b_cl^2 + b_q^2)].
    n_e: electron density used for the Debye length
    T: background temperature (J)
    qq: |q_a*q_b|, product of the charge magnitudes (C^2)
    m_b: background particle mass (kg)
    m_a: particle mass (kg)
    E: particle energy (J)
    """
    lambda_De = np.sqrt(epsilon_0 * T / (n_e * e**2))
    u2 = 2.0 * E / m_a + 2.0 * T / m_b
    m_r = m_a * m_b / (m_a + m_b)
    b_cl = qq / (4.0 * np.pi * epsilon_0 * m_r * u2)
    b_q = hbar / (2.0 * m_r * np.sqrt(u2))
    return 0.5 * np.log((b_cl**2 + (lambda_De + b_q) ** 2) / (b_cl**2 + b_q**2))


def chandrasekhar_nu_eps(qq2, loglambda, n_b, m_a, m_b, T, E):
    """Energy relaxation rate, dE/dt = -nu_eps*E, from the NRL Plasma Formulary,
    nu_eps = 2[(m_a/m_b) psi(x) - psi'(x)] nu_0.
    qq2: (q_a*q_b)^2 (C^4)
    T: background temperature (J)
    E: particle energy (J), floored at 1e-3*T
    """
    from scipy.special import erf

    v2 = 2.0 * np.maximum(E, 1.0e-3 * T) / m_a
    v = np.sqrt(v2)
    nu0 = qq2 * loglambda * n_b / (4.0 * np.pi * epsilon_0**2 * m_a**2 * v**3)
    x = m_b * v2 / (2.0 * T)
    dpsi = 2.0 / np.sqrt(np.pi) * np.sqrt(x) * np.exp(-x)
    psi = erf(np.sqrt(x)) - dpsi
    return 2.0 * ((m_a / m_b) * psi - dpsi) * nu0


def stopping_from_electrons(
    dt, ne, Te, Zb, ion_mass, ion_energy, loglambda=None, chandrasekhar=False
):
    """Advance the ion energy one time step, for stopping on electrons.
    Uses equation 14.13 from "Introduction to Plasma Physics",
    Goldston and Rutherford, or the Chandrasekhar rate.
    dt: time step (s)
    ne: electron density
    Te: electron temperature (eV)
    Zb: ion charge state
    ion_mass: (kg)
    ion_energy: (eV)
    loglambda: fixed Coulomb logarithm, calculated if not given
    """
    T = Te * e
    E = ion_energy * e
    if loglambda is None:
        loglambda = coulomb_log(ne, T, Zb * e**2, m_e, ion_mass, E)
    if chandrasekhar:
        nu_eps = chandrasekhar_nu_eps(
            (Zb * e**2) ** 2, loglambda, ne, ion_mass, m_e, T, E
        )
        return ion_energy * np.exp(-nu_eps * dt)
    # Goldston's equation 14.13
    dEdt = (
        -np.sqrt(2.0)
        * ne
        * Zb**2
        * e**4
        * np.sqrt(m_e)
        * loglambda
        / (6.0 * np.pi**1.5 * epsilon_0**2 * ion_mass * T**1.5)
    )
    return ion_energy * np.exp(dEdt * dt)


def stopping_from_ions(
    dt, ni, Ti, mi, Zi, Zb, ion_mass, ion_energy, loglambda=None, chandrasekhar=False
):
    """Advance the ion energy one time step, for stopping on ions.
    ni: background ion density
    Ti: background ion temperature (eV)
    mi: background ion mass
    Zi: background ion charge state
    Zb: ion charge state
    ion_mass: (kg)
    ion_energy: (eV)
    loglambda: fixed Coulomb logarithm, calculated if not given
    """
    T = Ti * e
    E = ion_energy * e
    if loglambda is None:
        # The electrons are assumed quasi-neutral, n_e = Zi*ni, at the temperature Ti
        loglambda = coulomb_log(Zi * ni, T, Zb * Zi * e**2, mi, ion_mass, E)
    if chandrasekhar:
        nu_eps = chandrasekhar_nu_eps(
            (Zb * Zi * e**2) ** 2, loglambda, ni, ion_mass, mi, T, E
        )
        return ion_energy * np.exp(-nu_eps * dt)
    alpha = (
        np.sqrt(2.0)
        * ni
        * Zi**2
        * Zb**2
        * e**4
        * np.sqrt(ion_mass)
        * loglambda
        / (8.0 * np.pi * epsilon_0**2 * mi)
    )
    f1 = np.clip((ion_energy * e) ** (3.0 / 2.0) - 3.0 / 2.0 * alpha * dt, 0.0, None)
    return (f1) ** (2.0 / 3.0) / e


def get_energy(ad, species, mass):
    """Kinetic energy (eV) of each particle of the species"""
    vx = ad[(species, "particle_momentum_x")].to_ndarray() / mass
    vy = ad[(species, "particle_momentum_y")].to_ndarray() / mass
    vz = ad[(species, "particle_momentum_z")].to_ndarray() / mass
    return 0.5 * mass * (vx**2 + vy**2 + vz**2) / e


def get_param(ds, name):
    """A numeric input parameter, with any trailing comment removed"""
    return float(ds.parameters[name].split("#")[0])


# Fetch background parameters and initial particle data
ds0 = yt.load("diags/diag1000000")
ad0 = ds0.all_data()

Zb = 1.0  # Ion charge state

ne = get_param(ds0, "stopping_on_electrons_constant.background_density")
Te = (
    eval(ds0.parameters["stopping_on_electrons_constant.background_temperature"])
    * kb
    / e
)
ion_mass12 = m_p

mi = eval(ds0.parameters["stopping_on_ions_constant.background_mass"])
Zi = get_param(ds0, "stopping_on_ions_constant.background_charge_state")
ni = get_param(ds0, "stopping_on_ions_constant.background_density")
Ti = eval(ds0.parameters["stopping_on_ions_constant.background_temperature"]) * kb / e
ion_mass34 = 4.0 * m_p

# Backgrounds for the additional species (ions5, ions6, ions7)
fixed_log = get_param(ds0, "stopping_on_electrons_fixed_log.coulomb_log")
ne5 = get_param(ds0, "stopping_on_electrons_fixed_log.background_density")
Te5 = (
    eval(ds0.parameters["stopping_on_electrons_fixed_log.background_temperature"])
    * kb
    / e
)
ne6 = get_param(ds0, "stopping_on_electrons_chandrasekhar.background_density")
Te6 = (
    eval(ds0.parameters["stopping_on_electrons_chandrasekhar.background_temperature"])
    * kb
    / e
)
ni7 = get_param(ds0, "stopping_on_ions_chandrasekhar.background_density")
Ti7 = (
    eval(ds0.parameters["stopping_on_ions_chandrasekhar.background_temperature"])
    * kb
    / e
)
mi7 = eval(ds0.parameters["stopping_on_ions_chandrasekhar.background_mass"])
Zi7 = get_param(ds0, "stopping_on_ions_chandrasekhar.background_charge_state")

# For ions1, the background parameters are constants
EE1 = get_energy(ad0, "ions1", ion_mass12)

# For ions2, the background parameters are parsed
xx = ad0[("ions2", "particle_position_x")].to_ndarray() / ion_mass12
yy = ad0[("ions2", "particle_position_y")].to_ndarray() / ion_mass12
ne2 = np.where(xx > 0.0, 1.0e20, 1.0e21)
Te2 = np.where(yy > 0.0, 1.0, 2.0)
EE2 = get_energy(ad0, "ions2", ion_mass12)

# For ions3, the background parameters are constants
EE3 = get_energy(ad0, "ions3", ion_mass34)

# For ions4, the background parameters are parsed
xx = ad0[("ions4", "particle_position_x")].to_ndarray() / ion_mass34
yy = ad0[("ions4", "particle_position_y")].to_ndarray() / ion_mass34
ni4 = np.where(xx > 0.0, 1.0e20, 1.0e21)
Ti4 = np.where(yy > 0.0, 0.05, 0.10)
EE4 = get_energy(ad0, "ions4", ion_mass34)

# For ions5, ions6 and ions7, the background parameters are constants
EE5 = get_energy(ad0, "ions5", ion_mass12)
EE6 = get_energy(ad0, "ions6", ion_mass12)
EE7 = get_energy(ad0, "ions7", ion_mass34)

ds = yt.load(last_filename)
ad = ds.all_data()
dt = ds.current_time.to_value() / last_it

# Step through the same number of time steps
a_EE1 = EE1
a_EE2 = EE2
a_EE3 = EE3
a_EE4 = EE4
a_EE5 = EE5
a_EE6 = EE6
a_EE7 = EE7
for it in range(last_it):
    a_EE1 = stopping_from_electrons(dt, ne, Te, Zb, ion_mass12, a_EE1)
    a_EE2 = stopping_from_electrons(dt, ne2, Te2, Zb, ion_mass12, a_EE2)
    a_EE3 = stopping_from_ions(dt, ni, Ti, mi, Zi, Zb, ion_mass34, a_EE3)
    a_EE4 = stopping_from_ions(dt, ni4, Ti4, mi, Zi, Zb, ion_mass34, a_EE4)
    a_EE5 = stopping_from_electrons(
        dt, ne5, Te5, Zb, ion_mass12, a_EE5, loglambda=fixed_log
    )
    a_EE6 = stopping_from_electrons(
        dt, ne6, Te6, Zb, ion_mass12, a_EE6, chandrasekhar=True
    )
    a_EE7 = stopping_from_ions(
        dt, ni7, Ti7, mi7, Zi7, Zb, ion_mass34, a_EE7, chandrasekhar=True
    )

# Fetch the final particle data
EE1 = get_energy(ad, "ions1", ion_mass12)
EE2 = get_energy(ad, "ions2", ion_mass12)
EE3 = get_energy(ad, "ions3", ion_mass34)
EE4 = get_energy(ad, "ions4", ion_mass34)
EE5 = get_energy(ad, "ions5", ion_mass12)
EE6 = get_energy(ad, "ions6", ion_mass12)
EE7 = get_energy(ad, "ions7", ion_mass34)

error1 = np.abs(EE1 - a_EE1)
error2 = np.abs(EE2 - a_EE2)
error3 = np.abs(EE3 - a_EE3)
error4 = np.abs(EE4 - a_EE4)
error5 = np.abs(EE5 - a_EE5)
error6 = np.abs(EE6 - a_EE6)
error7 = np.abs(EE7 - a_EE7)
print("stopping on electrons error with constant = ", error1)
print("stopping on electrons error with parsed = ", error2)
print("stopping on ions error with constant = ", error3)
print("stopping on ions error with parsed = ", error4)
print("stopping on electrons error with fixed Coulomb log = ", error5)
print("stopping on electrons error with Chandrasekhar = ", error6)
print("stopping on ions error with Chandrasekhar = ", error7)
print("tolerance = ", tolerance)

assert np.all(error1 < tolerance)
assert np.all(error2 < tolerance)
assert np.all(error3 < tolerance)
assert np.all(error4 < tolerance)
assert np.all(error5 < tolerance)
assert np.all(error6 < tolerance)
assert np.all(error7 < tolerance)
