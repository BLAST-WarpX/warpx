#!/usr/bin/env python3

# Copyright 2026
#
# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL

# This script analyses the RZ macroscopic-solver regression test.
#
# A TE11 wave (azimuthal mode m = 1) propagates in a cylindrical waveguide
# that is vacuum for z < z_mat and filled with a lossy dielectric of complex
# relative permittivity eps_r - i eps_i for z > z_mat. The last four outputs
# are a quarter wave period apart, which gives the complex amplitude G(z) of
# Ex on axis in steady state, with Ex(t) = Re[G exp(i omega t)].
#
# The simulation is compared with TE11 waveguide theory, with propagation
# exp(i(omega t - kz z)):
#   vacuum:     kz1 = sqrt(k0^2 - kc^2)
#   dielectric: kz2 = sqrt((eps_r - i eps_i) k0^2 - kc^2)
#   reflection coefficient of the transverse E field at the interface:
#               Gamma = (kz1 - kz2)/(kz1 + kz2)
# The checks are the attenuation constant -Im(kz2), the guide wavenumber
# Re(kz2), and |Gamma|.

import sys

import numpy as np
from openpmd_viewer import OpenPMDTimeSeries
from scipy.constants import c, pi
from scipy.optimize import least_squares

# Test parameters (must match the inputs file)
f0 = 300.0e9
a = 1.5e-3
kc = 1.8411837813406593 / a
z_mat = 3.0e-3
z_end = 7.0e-3
eps_r = 4.0
eps_i = 0.2

k0 = 2 * pi * f0 / c
kz1 = np.sqrt(k0**2 - kc**2)
kz2 = np.sqrt((eps_r - 1j * eps_i) * k0**2 - kc**2)
if kz2.imag > 0:
    kz2 = -kz2
Gamma_th = (kz1 - kz2) / (kz1 + kz2)

# Complex amplitude of Ex on axis from the four outputs
ts = OpenPMDTimeSeries(sys.argv[1])
its = ts.iterations[-4:]
Ex = []
for it in its:
    # Er of mode m = 1 at theta = 0 is Ex; take the first cell above the axis
    F, info = ts.get_field("E", "r", iteration=it, m=1, theta=0.0)
    ir = np.argmin(np.abs(info.r - 0.5 * (info.r[1] - info.r[0])))
    Ex.append(F[:, ir])  # RZ data are written with axes (z, r)
z = info.z
G = 0.5 * (Ex[0] - Ex[2]) + 0.5j * (Ex[3] - Ex[1])

# Attenuation and guide wavenumber in the dielectric, from the slopes of
# log|G| and of the phase of G (away from the interface and the buffer)
mat = (z > z_mat + 0.2e-3) & (z < z_end - 0.2e-3)
alpha_sim = -np.polyfit(z[mat], np.log(np.abs(G[mat])), 1)[0]
beta_sim = -np.polyfit(z[mat], np.unwrap(np.angle(G[mat])), 1)[0]

# Reflection coefficient, from a fit of the standing wave in vacuum:
# G(z) = A [exp(-i k z) + Gamma exp(i k (z - 2 z_mat))]
vac = (z > 0.3e-3) & (z < z_mat - 0.3e-3)


def residual(p):
    A = p[0] + 1j * p[1]
    Gam = p[2] + 1j * p[3]
    k = p[4]
    model = A * (np.exp(-1j * k * z[vac]) + Gam * np.exp(1j * k * (z[vac] - 2 * z_mat)))
    d = model - G[vac]
    return np.concatenate([d.real, d.imag])


A0 = G[vac][0] * np.exp(1j * kz1 * z[vac][0])
fit = least_squares(
    residual, [A0.real, A0.imag, Gamma_th.real, Gamma_th.imag, kz1], x_scale="jac"
)
Gamma_sim = abs(fit.x[2] + 1j * fit.x[3])

alpha_th = -kz2.imag
beta_th = kz2.real
err_alpha = abs(alpha_sim / alpha_th - 1)
err_beta = abs(beta_sim / beta_th - 1)
err_Gamma = abs(Gamma_sim / abs(Gamma_th) - 1)

print(
    f"attenuation (Np/m):   theory {alpha_th:.3f}, simulation {alpha_sim:.3f}, rel. error {err_alpha:.2e}"
)
print(
    f"wavenumber (1/m):     theory {beta_th:.3f}, simulation {beta_sim:.3f}, rel. error {err_beta:.2e}"
)
print(
    f"|Gamma|:              theory {abs(Gamma_th):.4f}, simulation {Gamma_sim:.4f}, rel. error {err_Gamma:.2e}"
)

assert err_alpha < 0.03
assert err_beta < 0.01
assert err_Gamma < 0.03
