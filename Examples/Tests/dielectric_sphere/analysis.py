#!/usr/bin/env python3

"""Compare the field around a grounded conductor inside a dielectric shell,
placed in a uniform applied field along x, with the analytic solution.

In 2D the conductor and shell are infinite cylinders, in 3D they are spheres.
Both cases use the same solution with d = 2 or 3:
  shell:   phi = c_s x + k_s x / r^d
  outside: phi = -E0 x + k_o x / r^d
"""

import sys

import numpy as np
import yt

CONDUCTOR_RADIUS = 0.5
DIELECTRIC_RADIUS = 1.0
EPSILON_R = 5.0
APPLIED_FIELD = 1.0

# Per dimension: distance from the domain edges and from the interfaces
# (in cells) excluded from the error, and the error tolerances
# (field, field in the shell, phi)
SETTINGS = {
    2: dict(edge_margin=1.0, interface_cells=3.0, tolerances=(0.03, 0.06, 0.03)),
    3: dict(edge_margin=0.75, interface_cells=1.5, tolerances=(0.08, 0.12, 0.08)),
}


def analytic_solution(coords, dim):
    """Return phi and the E components along coords (x first)."""
    a, b, eps, E0 = CONDUCTOR_RADIUS, DIELECTRIC_RADIUS, EPSILON_R, APPLIED_FIELD
    x = coords[0]
    r2 = sum(c**2 for c in coords)
    r = np.sqrt(r2)

    alpha = (a / b) ** dim
    c_s = -dim * E0 / (eps * (1.0 + (dim - 1) * alpha) + (dim - 1) * (1.0 - alpha))
    k_s = -c_s * a**dim
    k_o = E0 * b**dim + c_s * (b**dim - a**dim)

    phi = np.zeros_like(x)
    E = [np.zeros_like(x) for _ in coords]
    for mask, c, k in (
        ((r > a) & (r < b), c_s, k_s),
        (r >= b, -E0, k_o),
    ):
        rd = r[mask] ** dim
        phi[mask] = c * x[mask] + k * x[mask] / rd
        for i, ci in enumerate(coords):
            E[i][mask] = dim * k * x[mask] * ci[mask] / (rd * r2[mask])
        E[0][mask] += -c - k / rd
    return phi, E


def rms_relative_error(values, exact, mask):
    error = sum(np.mean((v[mask] - e[mask]) ** 2) for v, e in zip(values, exact))
    norm = sum(np.mean(e[mask] ** 2) for e in exact)
    return np.sqrt(error / norm)


filename = sys.argv[1] if len(sys.argv) > 1 else "diags/diag1000001"
ds = yt.load(filename)
dim = ds.dimensionality
settings = SETTINGS[dim]
grid = ds.covering_grid(
    level=0, left_edge=ds.domain_left_edge, dims=ds.domain_dimensions
)
data = {
    field: np.squeeze(grid[field].to_ndarray())
    for field in ["phi", "Ex", "Ey", "Ez", "dielectric_epsilon", "dielectric_mask"]
    + ["eb_covered"]
}

lo = ds.domain_left_edge.to_ndarray()[:dim]
hi = ds.domain_right_edge.to_ndarray()[:dim]
n = ds.domain_dimensions[:dim]
dx = (hi - lo) / n
axes = [lo[i] + (np.arange(n[i]) + 0.5) * dx[i] for i in range(dim)]
coords = np.meshgrid(*axes, indexing="ij")
r = np.sqrt(sum(c**2 for c in coords))

# In 2D, the coordinates are (x, z): the field components in the plane are Ex, Ez
E_names = ["Ex", "Ez"] if dim == 2 else ["Ex", "Ey", "Ez"]
E_sim = [data[name] for name in E_names]
phi_exact, E_exact = analytic_solution(coords, dim)

# Exclude cells near the interfaces and the domain edges
a, b = CONDUCTOR_RADIUS, DIELECTRIC_RADIUS
margin = settings["interface_cells"] * dx.min()
away_from_edges = np.all(
    [
        (c > lo[i] + settings["edge_margin"]) & (c < hi[i] - settings["edge_margin"])
        for i, c in enumerate(coords)
    ],
    axis=0,
)
valid = (r > a + margin) & (np.abs(r - b) > margin) & away_from_edges
shell = valid & (r < b)
deep_core = r < a - margin
deep_shell = (r > a + margin) & (r < b - margin)
far_outside = r > b + margin

field_error = rms_relative_error(E_sim, E_exact, valid)
shell_field_error = rms_relative_error(E_sim, E_exact, shell)
phi_error = rms_relative_error([data["phi"]], [phi_exact], valid)
print(f"Field RMS relative error: {field_error:.6e}")
print(f"Shell field RMS relative error: {shell_field_error:.6e}")
print(f"Phi RMS relative error: {phi_error:.6e}")

field_tol, shell_field_tol, phi_tol = settings["tolerances"]
assert field_error < field_tol
assert shell_field_error < shell_field_tol
assert phi_error < phi_tol

# The field is zero inside the conductor and has no out-of-plane component in 2D
for name in ["phi", "Ex", "Ey", "Ez"]:
    assert np.allclose(data[name][deep_core], 0.0)
if dim == 2:
    assert np.max(np.abs(data["Ey"])) < 1.0e-14

assert np.allclose(data["eb_covered"][deep_core], 1.0)
assert np.allclose(data["eb_covered"][r > a + margin], 0.0)

assert np.allclose(data["dielectric_epsilon"][deep_shell], EPSILON_R)
assert np.allclose(data["dielectric_epsilon"][far_outside], 1.0)

assert np.allclose(data["dielectric_mask"][r < b - margin], 1.0)
assert np.allclose(data["dielectric_mask"][far_outside], 0.0)
assert np.all(
    (data["dielectric_mask"] >= -1.0e-12) & (data["dielectric_mask"] <= 1.0 + 1.0e-12)
)
