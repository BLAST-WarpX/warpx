#!/usr/bin/env python3
#
# --- Test that the Hall term of the hybrid-PIC Ohm's law does no work on the
# --- current in RZ geometry.
# --- A uniform plasma (the density floor, without macroparticles, T_e = 0 and
# --- no resistivity) sits in a uniform axial magnetic field, in a conducting
# --- cylinder that is periodic in z. The only dynamics are whistler waves,
# --- which neither grow nor decay. The run starts from a small random
# --- perturbation of B_theta: it must stay at its initial level. If the Hall
# --- term does numerical work on the current, the grid-scale whistlers in the
# --- first radial cells grow exponentially instead.
# --- With --nmodes N > 1, the azimuthal modes m = 1 ... N-1 are perturbed as
# --- well, which tests the multimode Ohm's law.

import argparse
import sys

import numpy as np

from pywarpx import picmi

constants = picmi.constants

parser = argparse.ArgumentParser()
parser.add_argument("--nmodes", type=int, default=1, help="n_azimuthal_modes")
args, left = parser.parse_known_args()
sys.argv = sys.argv[:1] + left
nmodes = args.nmodes

# cylinder radius and length [m], axial field [T], density [m^-3]
a, Lz = 0.1, 0.2
B0, n0 = 0.1, 1.0e20
Nr, Nz = 16, 32
dr, dz = a / Nr, Lz / Nz

# relative amplitude of the initial perturbation, and simulated time [s]
amplitude = 1.0e-6
# The multimode run is shorter to keep its CI cost low: its time step is
# smaller and each step costs more, and 2 us suffice to detect the growth.
t_end = 4.0e-6 if nmodes == 1 else 2.0e-6

# The whistler frequency is v_H k^2, with v_H = B0 / (mu0 e n). RK4 is stable
# for omega dt < 2.83: use half of that limit, at the largest wavenumber of
# the grid, for each of the substeps. Next to the axis, the azimuthal
# wavenumber m/r of mode m adds up to (2 (N-1) / dr)^2.
v_H = B0 / (constants.mu0 * constants.q_e * n0)
substeps = 20
kmax2 = (2 / dr) ** 2 + (2 / dz) ** 2 + (2 * (nmodes - 1) / dr) ** 2
dt = 0.5 * 2.83 / (v_H * kmax2) * substeps
max_steps = int(round(t_end / dt))

grid = picmi.CylindricalGrid(
    number_of_cells=[Nr, Nz],
    n_azimuthal_modes=nmodes,
    lower_bound=[0.0, 0.0],
    upper_bound=[a, Lz],
    lower_boundary_conditions=["none", "periodic"],
    upper_boundary_conditions=["dirichlet", "periodic"],
    lower_boundary_conditions_particles=["none", "periodic"],
    upper_boundary_conditions_particles=["reflecting", "periodic"],
    warpx_max_grid_size=Nz,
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
    substeps=substeps,
)

simulation.add_applied_field(picmi.AnalyticInitialField(Bz_expression=B0))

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
)
simulation.add_diagnostic(field_diag)

simulation.initialize_inputs()
simulation.initialize_warpx()

# Small random perturbation of B_theta. For m = 0 any B_theta(r, z) is
# divergence-free.
Bt = simulation.fields.get("Bfield_fp", dir="theta", level=0)
perturbed = Bt[...]
rng = np.random.default_rng(1)
if nmodes == 1:
    perturbed += amplitude * B0 * rng.uniform(-1.0, 1.0, size=perturbed.shape)
    Bt[...] = perturbed
else:
    perturbed[..., 0] += (
        amplitude * B0 * rng.uniform(-1.0, 1.0, size=perturbed.shape[:-1])
    )
    # Modes m >= 1: B = curl(A_z z_hat) with a random A_z on the E_z grid
    # (nodal in r, cell-centered in z), which is divergence-free on the Yee
    # grid: B_r = (1/r) dA_z/dtheta, B_theta = -dA_z/dr. A_z,m vanishes on
    # the axis and on the wall. In the stored modes, d/dtheta maps (Re, Im)
    # to (m Im, -m Re). The scale dr/m keeps |B| below about the amplitude.
    Br = simulation.fields.get("Bfield_fp", dir="r", level=0)
    Br_new = Br[...]
    r = np.arange(Nr + 1) * dr
    for m in range(1, nmodes):
        A = amplitude * B0 * dr / m * rng.uniform(-1.0, 1.0, size=(2, Nr + 1, Nz))
        A[:, 0, :] = 0.0
        A[:, -1, :] = 0.0
        dA_re, dA_im = m * A[1], -m * A[0]  # d/dtheta of (Re, Im)
        for c, dA in ((2 * m - 1, dA_re), (2 * m, dA_im)):
            Br_new[1:, :, c] += dA[1:] / r[1:, None]
            if m == 1:
                # finite on the axis: A_z,1 is linear in r there
                Br_new[0, :, c] += dA[1] / dr
        perturbed[..., 2 * m - 1] -= (A[0, 1:] - A[0, :-1]) / dr
        perturbed[..., 2 * m] -= (A[1, 1:] - A[1, :-1]) / dr
    Br[...] = Br_new
    Bt[...] = perturbed

simulation.step(max_steps)
