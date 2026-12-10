#!/usr/bin/env python3

import numpy as np
from openpmd_viewer import OpenPMDTimeSeries
from scipy.constants import c

# Must match inputs_test_rz_ohm_solver_resistive_drag_species_fields_picmi.py.
# PICMI's directed_velocity is a proper velocity, so the lab-frame drift the
# deposits sample is u/gamma.
u_drift = 1.0e5
v_drift = u_drift / np.sqrt(1.0 + (u_drift / c) ** 2)

ts = OpenPMDTimeSeries("diags/field_diags")
iteration = ts.iterations[-1]


# openPMD-viewer returns RZ fields on the full plane, -r_max..r_max.
def get_field_r_positive(**kwargs):
    """Return the field on the r > 0 half-plane, as a (z, r) array whose
    column 0 is the cell next to the axis."""
    field, info = ts.get_field(iteration=iteration, **kwargs)
    return field[:, info.r > 0]


rho_species = get_field_r_positive(field="rho_ions")
rho_species_sum = get_field_r_positive(field="hybrid_rho_species_sum_fp")

# Arrays are (z, r), from the axis outward. The internal coupling field and the
# diagnostic-time particle deposit represent the same physical species charge
# density in every cell, the axis and the outer wall included.
scale = np.maximum(np.abs(rho_species), np.finfo(float).tiny)
relative_error = np.abs(rho_species_sum - rho_species) / scale

median_error = np.median(relative_error)
max_error = np.max(relative_error)
axis_error = np.max(relative_error[:, 0])

print("RZ per-species physical-density analysis")
print(f"  median relative error = {median_error:.4e}")
print(f"  maximum relative error = {max_error:.4e}")
print(f"  axis relative error = {axis_error:.4e}")

assert median_error < 1.0e-10
assert max_error < 1.0e-8
assert axis_error < 1.0e-8

# The ions carry a uniform axial drift, so the deposited per-species current
# is finite and, with a single charged species, must equal the total current
# density deposited by the plasma. This checks the RZ inverse-volume scaling
# of J_s: a missing or doubled scaling would be an O(1) error at every
# radius. The two fields must agree to round-off in every cell, the axis and
# the outer wall included.
jz = get_field_r_positive(field="j", coord="z")
jz_species = get_field_r_positive(field="current_fp_ions[dir=z]")

scale = np.maximum(np.abs(jz), np.finfo(float).tiny)
relative_error_j = np.abs(jz_species - jz) / scale

median_error_j = np.median(relative_error_j)
max_error_j = np.max(relative_error_j)
axis_error_j = np.max(relative_error_j[:, 0])

print("RZ per-species current-density analysis")
print(f"  median relative error = {median_error_j:.4e}")
print(f"  maximum relative error = {max_error_j:.4e}")
print(f"  axis relative error = {axis_error_j:.4e}")

assert median_error_j < 1.0e-10
assert max_error_j < 1.0e-8
assert axis_error_j < 1.0e-8

# J_s and rho_s must share the same volume scaling, i.e. the bulk velocity
# V_s = J_s / rho_s of the uniformly drifting ions (consumed by the resistive
# drag and the electron-energy sources) must equal the drift everywhere,
# including the axis cells. An inconsistent axis factor in either deposit
# would break this by O(1).
vz = jz_species / rho_species_sum
relative_error_v = np.abs(vz - v_drift) / v_drift

median_error_v = np.median(relative_error_v)
max_error_v = np.max(relative_error_v)
axis_error_v = np.max(relative_error_v[:, 0])

print("RZ per-species bulk-velocity (J_s/rho_s) analysis")
print(f"  median relative error = {median_error_v:.4e}")
print(f"  maximum relative error = {max_error_v:.4e}")
print(f"  axis relative error = {axis_error_v:.4e}")

assert median_error_v < 1.0e-8
assert max_error_v < 1.0e-8
assert axis_error_v < 1.0e-8

print("PASS")
