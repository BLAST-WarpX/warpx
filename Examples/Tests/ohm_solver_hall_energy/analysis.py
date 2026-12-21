#!/usr/bin/env python3
#
# --- Analysis script for the hybrid-PIC test of the Hall term in RZ geometry:
# --- a small random perturbation of whistler waves in a uniform plasma must
# --- stay at its initial level.

import numpy as np
from openpmd_viewer import OpenPMDTimeSeries

# Must match inputs_test_rz_ohm_solver_hall_energy_picmi.py.
B0 = 0.1
amplitude = 1.0e-6

ts = OpenPMDTimeSeries("diags/field_diags")
iteration = ts.iterations[-1]

Br, _ = ts.get_field(field="B", coord="r", iteration=iteration)
Bt, _ = ts.get_field(field="B", coord="t", iteration=iteration)

max_Br = np.abs(Br).max() / B0
max_Bt = np.abs(Bt).max() / B0

print(f"time = {ts.t[-1]:.3e} s")
print(f"max |B_r| / B0     = {max_Br:.3e}")
print(f"max |B_theta| / B0 = {max_Bt:.3e}")

# The perturbation was applied and has spread to B_r ...
assert max_Br > 0.1 * amplitude
# ... and it has not grown. Without the radius-weighted average of J_r in the
# Hall term, B_r reaches 4e-3 B0 at this time.
assert max_Br < 10.0 * amplitude
assert max_Bt < 10.0 * amplitude
