#!/usr/bin/env python3
#
# --- Analysis script for the hybrid-PIC test of the hyper-resistive term in RZ
# --- geometry: a Bessel-profile current column must keep its shape and decay
# --- at the rate eta_h k^4 / mu0.

import numpy as np
from openpmd_viewer import OpenPMDTimeSeries
from scipy.constants import mu_0
from scipy.special import j1

# Must match inputs_test_rz_ohm_solver_hyper_resistivity_picmi.py.
a = 0.1
B1 = 1.0e-3
eta_h = 1.0e-6
k = 2.404825557695773 / a
gamma = eta_h * k**4 / mu_0

ts = OpenPMDTimeSeries("diags/field_diags")
t = ts.t[-1]

Bt, info = ts.get_field(field="B", coord="t", iteration=ts.iterations[-1])
# The field has the axes (z, r), with r from -a to a: keep one z and r > 0.
r = info.r[info.r > 0]
Bt = Bt[0, info.r > 0]

Bt_exact = B1 * j1(k * r) * np.exp(-gamma * t)
error = Bt / Bt_exact - 1.0

# B_theta in the first cell gives the axial current density on the axis:
# J_z(0) = 4 B_theta(dr/2) / (mu0 dr).
print(f"time = {t:.3e} s = {gamma * t:.3f} / gamma")
print(f"B_theta / exact - 1, first cell: {error[0]:.3e}")
print(f"B_theta / exact - 1, largest   : {np.abs(error).max():.3e}")

# With a wrong Laplacian of J_z on the axis, the current density on the axis
# drops to a fraction of its value, and B_theta in the first cell with it.
# At this resolution the correct scheme is within 0.1 % of the exact solution.
assert np.abs(error).max() < 5.0e-3
