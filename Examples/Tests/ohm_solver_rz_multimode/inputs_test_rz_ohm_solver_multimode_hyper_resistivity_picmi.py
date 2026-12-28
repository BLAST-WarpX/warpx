#!/usr/bin/env python3
#
# --- Resistive and hyper-resistive decay of azimuthal modes in RZ geometry with
# --- the hybrid-PIC (Ohm's law) solver.
#
# --- A conducting cylinder of radius a, periodic in z, holds the axial field
# --- B_z = J_m(k r) cos(m theta), uniform in z, for m = 1 and m = 2 at once.
# --- There is no background field and T_e = 0, so that, to first order in the
# --- small amplitude, only the resistive terms of Ohm's law act,
# --- E = eta J - eta_h lap(J):
# ---   dB/dt = (eta / mu0) lap(B) - (eta_h / mu0) lap^2(B).
# --- Each mode decays at
# ---   gamma = (eta k^2 + eta_h k^4) / mu0,   J_m'(k a) = 0,
# --- where the wall condition E_theta(a) = 0 sets k. The current of each mode,
# --- J = curl(B_z z_hat) / mu0, is transverse and, for m = 1, finite on the
# --- axis, so the test checks the resistive term and the vector Laplacian of
# --- the transverse current of the modes m >= 1, including their treatment of
# --- the axis. eta is chosen so that the two terms are comparable for both
# --- modes: eta k^2 / (eta_h k^4) = 1.5 for m = 1 and 0.5 for m = 2.

import json

import numpy as np
from scipy.special import jnp_zeros, jv

from pywarpx import picmi

constants = picmi.constants

# cylinder radius [m], density [m^-3]
a, n0 = 0.1, 1.0e20
# resistivity [Ohm m] and hyper-resistivity [Ohm m^3]
eta = 5.0e-10
eta_h = 1.0e-12
Nr, Nz = 16, 8
dr = a / Nr
dz = dr
Lz = Nz * dz
nmodes = 3
mode_numbers = [1, 2]
# B_z amplitude of each mode [T]; small enough that the Hall term, which is
# quadratic in it, is negligible
amplitude = 1.0e-9

modes = {}
for m in mode_numbers:
    k = jnp_zeros(m, 1)[0] / a
    modes[m] = {"k": k, "gamma": (eta * k**2 + eta_h * k**4) / constants.mu0}

# Run for 1% of the decay time of the slower mode (m = 1), with 10 outputs.
# RK4 is stable for gamma dt < 2.78; the substeps use half of that limit at the
# largest wavenumber of the grid, including m/r next to the axis.
t_end = 0.01 / modes[1]["gamma"]
n_outputs = 10
substeps = 20
kmax2 = (2 / dr) ** 2 + (2 / dz) ** 2 + (2 * (nmodes - 1) / dr) ** 2
gamma_max = (eta * kmax2 + eta_h * kmax2**2) / constants.mu0
dt_max = 0.5 * 2.78 / gamma_max * substeps
steps_per_output = int(np.ceil(t_end / n_outputs / dt_max))
dt = t_end / n_outputs / steps_per_output
max_steps = n_outputs * steps_per_output

grid = picmi.CylindricalGrid(
    number_of_cells=[Nr, Nz],
    n_azimuthal_modes=nmodes,
    lower_bound=[0.0, 0.0],
    upper_bound=[a, Lz],
    lower_boundary_conditions=["none", "periodic"],
    upper_boundary_conditions=["dirichlet", "periodic"],
    lower_boundary_conditions_particles=["none", "periodic"],
    upper_boundary_conditions_particles=["reflecting", "periodic"],
    warpx_max_grid_size=Nr,
)

simulation = picmi.Simulation(
    time_step_size=dt,
    max_steps=max_steps,
    verbose=0,
    particle_shape=1,
    warpx_current_deposition_algo="direct",
)

simulation.solver = picmi.HybridPICSolver(
    grid=grid,
    Te=0.0,
    n0=n0,
    n_floor=n0,
    plasma_resistivity=eta,
    plasma_hyper_resistivity=eta_h,
    substeps=substeps,
)

# A species without macroparticles: the plasma is the uniform density floor,
# at rest.
simulation.add_species(
    picmi.Species(name="ions", charge="q_e", mass=constants.m_p),
    layout=None,
)

field_diag = picmi.FieldDiagnostic(
    name="field_diag",
    grid=grid,
    period=steps_per_output,
    data_list=["B"],
    write_dir="diags",
    warpx_file_prefix="field_diags",
    warpx_format="openpmd",
)
simulation.add_diagnostic(field_diag)

simulation.initialize_inputs()
simulation.initialize_warpx()

# Add the modes to B_z, in the valid and the guard cells (the cos(m theta)
# component of mode m is component 2m - 1). B_z is uniform in z, so div B = 0.
Bz = simulation.fields.get("Bfield_fp", dir="z", level=0)
ng = list(Bz.n_grow_vect)
data = Bz[()]
r = (np.arange(data.shape[0]) - ng[0] + 0.5) * dr
for m, mode in modes.items():
    data[..., 2 * m - 1] += amplitude * jv(m, mode["k"] * r)[:, None]
Bz[()] = data

with open("hyper_resistivity_modes.json", "w") as f:
    json.dump(
        {
            "a": a,
            "k": {str(m): mode["k"] for m, mode in modes.items()},
            "gamma": {str(m): mode["gamma"] for m, mode in modes.items()},
        },
        f,
    )

simulation.step(max_steps)
