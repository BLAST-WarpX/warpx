#!/usr/bin/env python3
#
# --- Uniform, magnetized plasma drifting across the field in RZ geometry with
# --- two azimuthal modes and the hybrid-PIC (Ohm's law) solver.
#
# --- Cold ions drift with u = v0 x_hat in B = B0 z_hat. With J = curl(B)/mu0 = 0
# --- and a uniform electron pressure, Ohm's law gives E = -v_i x B = v0 B0 y_hat,
# --- under which the ions are force free: the state is stationary and every
# --- field is uniform. The transverse E is a pure m = 1 field that is finite on
# --- the axis (E_r = v0 B0 sin(theta), E_theta = v0 B0 cos(theta)), so the test
# --- checks the multimode Ohm's law, including its on-axis treatment, against
# --- an exact answer, and checks that B stays uniform (curl E = 0).
#
# --- The ions also drift along B with the same speed, which changes none of the
# --- fields and gives a uniform J_z. On the axis, the solver removes the m >= 1
# --- components that the deposition leaves in rho and J_z. The grids are split
# --- into tiles in z, so that this is also tested at the tile boundaries.

import numpy as np

import pywarpx
from pywarpx import libwarpx, picmi

constants = picmi.constants

# Plasma: protons, n0, B0; drift speed v0 (cold ions)
n0 = 1.0e20  # m^-3
B0 = 1.0  # T
v0 = 1.0e4  # m/s
Te = 10.0  # eV, uniform: no pressure gradient

M = constants.m_p
w_pi = np.sqrt(constants.q_e**2 * n0 / (M * constants.ep0))
d_i = constants.c / w_pi  # ion skin depth
w_ci = constants.q_e * B0 / M

Nr = 32
Nz = 32
Lr = 4.0 * d_i
Lz = 4.0 * d_i
dt = 0.01 / w_ci
max_steps = 4

simulation = picmi.Simulation(
    time_step_size=dt,
    max_steps=max_steps,
    verbose=0,
    particle_shape=1,
    warpx_current_deposition_algo="direct",
    warpx_serialize_initial_conditions=True,
)

grid = picmi.CylindricalGrid(
    number_of_cells=[Nr, Nz],
    n_azimuthal_modes=2,
    lower_bound=[0.0, 0.0],
    upper_bound=[Lr, Lz],
    lower_boundary_conditions=["none", "periodic"],
    upper_boundary_conditions=["dirichlet", "periodic"],
    lower_boundary_conditions_particles=["none", "periodic"],
    upper_boundary_conditions_particles=["reflecting", "periodic"],
    warpx_max_grid_size=16,
)

simulation.solver = picmi.HybridPICSolver(
    grid=grid,
    Te=Te,
    n0=n0,
    gamma=1.0,
    n_floor=0.01 * n0,
    plasma_resistivity=0.0,
    substeps=40,
)
simulation.add_applied_field(picmi.AnalyticInitialField(Bz_expression=B0))

ions = picmi.Species(
    name="ions",
    charge="q_e",
    mass=M,
    initial_distribution=picmi.UniformDistribution(
        density=n0, directed_velocity=[v0, 0.0, v0]
    ),
)
# r, theta, z
simulation.add_species(
    ions, layout=picmi.GriddedLayout(grid=grid, n_macroparticle_per_cell=[4, 8, 2])
)

# For the checksum: only the fields that are not zero in the exact solution
# (B_r, B_theta and E_z are at roundoff level)
simulation.add_diagnostic(
    picmi.FieldDiagnostic(
        name="diag1",
        grid=grid,
        period=max_steps,
        data_list=["Bz", "Er", "Et", "J", "rho"],
    )
)
simulation.add_diagnostic(
    picmi.FieldDiagnostic(
        name="openpmd",
        grid=grid,
        period=max_steps,
        data_list=["B", "E"],
        warpx_format="openpmd",
    )
)

# Tiles of 8 cells in z (the grids have 16), no tiling in r
pywarpx.warpx.get_bucket("fabarray").mfiter_tile_size = [1024000, 8]

simulation.initialize_inputs()
simulation.initialize_warpx()

# Start from the stationary E (otherwise the first ion push sees E = 0).
# Mode 1 of a uniform E_y: Im(E_r,1) = Re(E_theta,1) = E_y.
Ey = v0 * B0
Er = simulation.fields.get("Efield_fp", dir="r", level=0)
Et = simulation.fields.get("Efield_fp", dir="theta", level=0)
a = Er[...]
a[..., 2] = Ey
Er[...] = a
a = Et[...]
a[..., 1] = Ey
Et[...] = a

simulation.step(max_steps)

# Save the deposited rho and J_z on the axis for the analysis: (z, mode component)
rho = simulation.fields.get("rho_fp", level=0)[...]
Jz = simulation.fields.get("current_fp", dir="z", level=0)[...]
if libwarpx.amr.ParallelDescriptor.MyProc() == 0:
    np.savez("axis_rho_Jz.npz", rho=rho[0], Jz=Jz[0])
