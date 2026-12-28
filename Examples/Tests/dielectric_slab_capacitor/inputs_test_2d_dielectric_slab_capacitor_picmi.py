# -*- coding: utf-8 -*-


import pywarpx
from pywarpx import picmi

# This test sets up a half-filled parallel-plate capacitor and computes the
# associated potential by solving Poisson's equation. There are no particles
# in this problem.. The low half of the region inside the plates is vacuum,
# while the high half is filled with a dielectric material with a relative
# permittivity of 10.0. The plates are perpendicular to the "z" direction.
# The gap between the plates and the potential difference across them are
# specified below.

gap = 0.1  # m
tVacuum = gap / 2.0
voltage = 1000.0

##########################
# numerics parameters
##########################

# --- Number of time steps
max_steps = 1

# --- Grid
nx = 8
nz = 128

xmin = 0.0
zmin = 0.0
xmax = gap * nx / nz
zmax = gap


##########################
# numerics components
##########################

grid = picmi.Cartesian2DGrid(
    number_of_cells=[nx, nz],
    warpx_max_grid_size=64,
    lower_bound=[xmin, zmin],
    upper_bound=[xmax, zmax],
    bc_xmin="neumann",
    bc_xmax="neumann",
    bc_ymin="dirichlet",
    bc_ymax="dirichlet",
    lower_boundary_conditions_particles=["absorbing", "absorbing"],
    upper_boundary_conditions_particles=["absorbing", "absorbing"],
    warpx_potential_lo_z=0.0,
    warpx_potential_hi_z=voltage,
)

solver = picmi.ElectrostaticSolver(
    grid=grid,
    method="Multigrid",
    required_precision=1e-6,
    warpx_self_fields_verbosity=0,
)

##########################
# diagnostics
##########################

field_diag = picmi.FieldDiagnostic(
    name="diag1",
    grid=grid,
    period=1,
    data_list=["E", "phi"],
    warpx_format="openpmd",
    # warpx_openpmd_backend="h5"
)

dielectrics = pywarpx.warpx.get_bucket("dielectrics")
dielectrics.names = ["slab"]
slab = pywarpx.warpx.get_bucket("slab")
slab.implicit_function = f"z-({tVacuum})"
slab.permittivity = 10.0

##########################
# simulation setup
##########################

sim = picmi.Simulation(
    solver=solver,
    max_steps=max_steps,
    verbose=False,
    time_step_size=1e-9,
)

sim.add_diagnostic(field_diag)
##########################
# simulation run
##########################
sim.initialize_inputs()
sim.initialize_warpx()

sim.step(max_steps)
