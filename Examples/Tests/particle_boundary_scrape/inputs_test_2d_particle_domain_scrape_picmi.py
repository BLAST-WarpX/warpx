#!/usr/bin/env python3
import numpy as np

from pywarpx import picmi

# -----------------------------
# Simulation parameters
# -----------------------------
nx, nz = 16, 16
x_lo, x_hi = 0.0, 1.0
z_lo, z_hi = 0.0, 1.0
dt = 1.0e-9
max_steps = 3

# Desired coordinate velocities (m/s)
vx_mag = 1.0e6
vz_mag = 0.5e6

# Hit at t = 2.25 * dt (during step 3) so:
#   stepScraped      = 2
#   deltaTimeScraped = 0.25 * dt
#   timeScraped      = 2.25 * dt
t_hit_expected = 2.25 * dt

# Relativistic Lorentz factor so u = gamma * v gives exact velocity v
c = 299792458.0
beta2 = (vx_mag**2 + vz_mag**2) / c**2
gamma = 1.0 / np.sqrt(1.0 - beta2)

# -----------------------------
# Grid & Solver
# -----------------------------
grid = picmi.Cartesian2DGrid(
    number_of_cells=[nx, nz],
    lower_bound=[x_lo, z_lo],
    upper_bound=[x_hi, z_hi],
    lower_boundary_conditions=["dirichlet", "dirichlet"],
    upper_boundary_conditions=["dirichlet", "dirichlet"],
    lower_boundary_conditions_particles=["absorbing", "absorbing"],
    upper_boundary_conditions_particles=["absorbing", "absorbing"],
)

solver = picmi.ElectrostaticSolver(grid=grid, method="Multigrid")

# -----------------------------
# Species: 4 electrons, one aimed at each wall at an angle
# so each crosses at t = 2.25 * dt at the midpoint (0.5) of the wall
# -----------------------------
x0 = np.array(
    [
        x_lo + vx_mag * t_hit_expected,  # hits x_lo
        x_hi - vx_mag * t_hit_expected,  # hits x_hi
        0.5 - vx_mag * t_hit_expected,  # hits z_lo
        0.5 + vx_mag * t_hit_expected,  # hits z_hi
    ]
)
z0 = np.array(
    [
        0.5 - vz_mag * t_hit_expected,  # hits x_lo
        0.5 + vz_mag * t_hit_expected,  # hits x_hi
        z_lo + vz_mag * t_hit_expected,  # hits z_lo
        z_hi - vz_mag * t_hit_expected,  # hits z_hi
    ]
)

ux0 = gamma * np.array([-vx_mag, +vx_mag, +vx_mag, -vx_mag])
uy0 = np.zeros_like(x0)
uz0 = gamma * np.array([+vz_mag, -vz_mag, -vz_mag, +vz_mag])

electrons = picmi.Species(
    particle_type="electron",
    name="electrons",
    initial_distribution=picmi.ParticleListDistribution(
        x=x0,
        z=z0,
        ux=ux0,
        uy=uy0,
        uz=uz0,
        weight=np.ones_like(x0),
    ),
    warpx_save_particles_at_xlo=1,
    warpx_save_particles_at_xhi=1,
    warpx_save_particles_at_zlo=1,
    warpx_save_particles_at_zhi=1,
)

# -----------------------------
# Diagnostics
# -----------------------------
field_diag = picmi.FieldDiagnostic(
    name="diag1",
    grid=grid,
    period=max_steps,
    data_list=["rho"],
    warpx_format="plotfile",
)

boundary_diag = picmi.ParticleBoundaryScrapingDiagnostic(
    name="boundary_diag",
    period=max_steps,
    species=[electrons],
    warpx_format="openpmd",
    warpx_openpmd_backend="h5",
)

# -----------------------------
# Simulation setup & run
# -----------------------------
sim = picmi.Simulation(
    solver=solver,
    time_step_size=dt,
    max_steps=max_steps,
)

sim.add_species(electrons, layout=picmi.PseudoRandomLayout(n_macroparticles=4))
sim.add_diagnostic(field_diag)
sim.add_diagnostic(boundary_diag)

sim.step(max_steps)
