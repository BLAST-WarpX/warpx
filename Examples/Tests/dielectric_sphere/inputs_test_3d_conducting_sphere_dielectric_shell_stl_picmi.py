#!/usr/bin/env python3

# Grounded conducting sphere (radius 0.5) inside a dielectric shell (radius 1),
# placed in a uniform applied field along x. Both objects are read from an STL
# file of the unit sphere, which is written here before the simulation starts.

import numpy as np

import pywarpx
from pywarpx import picmi

STL_FILE = "unit_sphere.stl"


def write_unit_sphere_stl(filename, n_theta=16, n_phi=32):
    """Write a latitude-longitude triangulation of the unit sphere as ASCII STL."""
    theta = np.linspace(0.0, np.pi, n_theta + 1)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi + 1)
    # Rotate the sphere so that its poles and seams are not aligned with the grid
    cos, sin = np.cos(0.3), np.sin(0.3)
    rotation = np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]) @ np.array(
        [[1, 0, 0], [0, cos, -sin], [0, sin, cos]]
    )

    def point(i, j):
        p = np.array(
            [
                np.sin(theta[i]) * np.cos(phi[j]),
                np.sin(theta[i]) * np.sin(phi[j]),
                np.cos(theta[i]),
            ]
        )
        return rotation @ p

    triangles = []
    for i in range(n_theta):
        for j in range(n_phi):
            a, b, c, d = (
                point(i, j),
                point(i + 1, j),
                point(i + 1, j + 1),
                point(i, j + 1),
            )
            # Skip the degenerate triangles at the poles
            if i > 0:
                triangles.append((a, b, d))
            if i < n_theta - 1:
                triangles.append((b, c, d))

    with open(filename, "w") as f:
        f.write("solid unit_sphere\n")
        for tri in triangles:
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            # Order the vertices so that the normal points outward
            if np.dot(normal, sum(tri)) < 0.0:
                tri = (tri[0], tri[2], tri[1])
                normal = -normal
            normal /= np.linalg.norm(normal)
            f.write(
                f"  facet normal {normal[0]:.17g} {normal[1]:.17g} {normal[2]:.17g}\n"
            )
            f.write("    outer loop\n")
            for v in tri:
                f.write(f"      vertex {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}\n")
            f.write("    endloop\n  endfacet\n")
        f.write("endsolid unit_sphere\n")


write_unit_sphere_stl(STL_FILE)

grid = picmi.Cartesian3DGrid(
    number_of_cells=[64, 64, 64],
    lower_bound=[-4.0, -4.0, -4.0],
    upper_bound=[4.0, 4.0, 4.0],
    lower_boundary_conditions=["dirichlet", "neumann", "neumann"],
    upper_boundary_conditions=["dirichlet", "neumann", "neumann"],
    lower_boundary_conditions_particles=["absorbing"] * 3,
    upper_boundary_conditions_particles=["absorbing"] * 3,
    warpx_potential_lo_x=4.0,
    warpx_potential_hi_x=-4.0,
    warpx_max_grid_size=64,
    warpx_blocking_factor=8,
)

solver = picmi.ElectrostaticSolver(
    grid=grid, method="Multigrid", required_precision=1.0e-6
)

conductor = picmi.EmbeddedBoundary(
    stl_file=STL_FILE,
    stl_scale=0.5,
    stl_center=[0.0, 0.0, 0.0],
    potential=0.0,
)

pywarpx.warpx.get_bucket("dielectrics").names = ["shell"]
shell = pywarpx.warpx.get_bucket("shell")
shell.stl_file = STL_FILE
shell.stl_scale = 1.0
shell.permittivity = 5.0

field_diag = picmi.FieldDiagnostic(
    name="diag1",
    grid=grid,
    period=1,
    data_list=[
        "phi",
        "Ex",
        "Ey",
        "Ez",
        "eb_covered",
        "dielectric_epsilon",
        "dielectric_mask",
    ],
)

sim = picmi.Simulation(
    solver=solver,
    max_steps=1,
    time_step_size=1.0e-6,
    verbose=False,
    warpx_embedded_boundary=conductor,
)
sim.add_diagnostic(field_diag)

pywarpx.warpx.abort_on_warning_threshold = "medium"

sim.step(1)
