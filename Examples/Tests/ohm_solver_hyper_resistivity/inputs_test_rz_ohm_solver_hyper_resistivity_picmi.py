#!/usr/bin/env python3
#
# --- Test of the hyper-resistive term of the hybrid-PIC Ohm's law in RZ
# --- geometry, with a current on the axis.
# --- A uniform plasma (the density floor, without macroparticles, T_e = 0 and
# --- no resistivity) in a conducting cylinder of radius a, periodic in z,
# --- carries the axial current J_z = J0 * J_0(k r), where J_0 is the Bessel
# --- function and k a = 2.405 is its first zero, so that
# --- B_theta = B1 * J_1(k r). With hyper-resistivity eta_h only, Ohm's law
# --- gives E_z = -eta_h * laplacian(J_z) = eta_h k^2 J_z, and Faraday's law
# ---     dB_theta/dt = dE_z/dr = -(eta_h k^4 / mu0) B_theta.
# --- The profile keeps its shape and decays at the rate
# --- gamma = eta_h k^4 / mu0. Nothing depends on z, so the Hall term (a
# --- purely radial field E_r(r)) does not act.

import numpy as np
from scipy.special import j1

from pywarpx import picmi

constants = picmi.constants

# cylinder radius [m], density [m^-3], amplitude of B_theta [T]
a = 0.1
n0 = 1.0e20
B1 = 1.0e-3
# hyper-resistivity [Ohm m^3]
eta_h = 1.0e-6
# first zero of the Bessel function J_0
j01 = 2.404825557695773
k = j01 / a
gamma = eta_h * k**4 / constants.mu0

Nr, Nz = 16, 8
dr = a / Nr
# long cells in z: the z derivatives vanish anyway
dz = a / 2
Lz = Nz * dz

# simulated time: 0.2 decay times
t_end = 0.2 / gamma

# The RK4 substeps (dt / substeps each) are stable for (rate * dt_sub) < 2.78.
# Here the hyper-resistive rates are (eta_h / mu0) * lambda^2, where lambda is
# an eigenvalue of the discrete radial operator of curl curl on B_theta. Its
# row sums bound lambda by 6/dr^2, reached in the cell next to the axis (the
# largest eigenvalue is 4.84/dr^2, not the Cartesian 4/dr^2); a z dependence
# would add at most 4/dz^2. Use half of the limit for each substep.
rate_max = eta_h / constants.mu0 * (6 / dr**2 + 4 / dz**2) ** 2
substeps = 50
dt = 0.5 * 2.78 / rate_max * substeps
max_steps = int(round(t_end / dt))

grid = picmi.CylindricalGrid(
    number_of_cells=[Nr, Nz],
    n_azimuthal_modes=1,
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
    plasma_resistivity=0.0,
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
    period=max_steps,
    data_list=["B"],
    write_dir="diags",
    warpx_file_prefix="field_diags",
    warpx_format="openpmd",
    warpx_openpmd_backend="h5",
)
simulation.add_diagnostic(field_diag)

simulation.initialize_inputs()
simulation.initialize_warpx()

# B_theta = B1 * J_1(k r), in the valid cells and in the guard cells (the
# index "()" selects both). B_theta is cell-centered in r, and J_1 is odd:
# the guard cells below the axis get the mirror image with the opposite sign.
Bt = simulation.fields.get("Bfield_fp", dir="theta", level=0)
with_guards = np.array(Bt[()])
ng_r = (with_guards.shape[0] - Nr) // 2
r = (np.arange(with_guards.shape[0]) - ng_r + 0.5) * dr
profile = B1 * j1(k * r)
Bt[()] = np.broadcast_to(
    profile.reshape((-1,) + (1,) * (with_guards.ndim - 1)), with_guards.shape
).copy()

simulation.step(max_steps)
