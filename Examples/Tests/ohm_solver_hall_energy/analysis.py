#!/usr/bin/env python3
#
# --- Analysis script for the hybrid-PIC test of the Hall term in RZ geometry:
# --- a small random perturbation of whistler waves in a uniform plasma must
# --- stay at its initial level, in every azimuthal mode.

import numpy as np
import openpmd_api as io

# Must match inputs_test_rz_ohm_solver_hall_energy_picmi.py.
B0 = 0.1
amplitude = 1.0e-6

series = io.Series("diags/field_diags/openpmd_%T.%E", io.Access.read_only)
iteration = max(series.iterations)
it = series.iterations[iteration]


def load(comp):
    rc = it.meshes["B"][comp]
    data = rc.load_chunk()
    series.flush()
    # (mode component, z, r): 0 for m = 0, then (Re, Im) for m = 1, 2, ...
    return data * rc.unit_SI


Br = load("r")
Bt = load("t")
nmodes = (Br.shape[0] + 1) // 2

print(f"time = {it.time * it.time_unit_SI:.3e} s, {nmodes} azimuthal mode(s)")
for m in range(nmodes):
    comps = [0] if m == 0 else [2 * m - 1, 2 * m]
    max_Br = np.abs(Br[comps]).max() / B0
    max_Bt = np.abs(Bt[comps]).max() / B0
    print(f"m = {m}: max |B_r| / B0 = {max_Br:.3e}, max |B_theta| / B0 = {max_Bt:.3e}")

    # The perturbation was applied and has spread to B_r ...
    assert max_Br > 0.1 * amplitude
    # ... and it has not grown. Without the radius-weighted average of J_r in
    # the Hall term, B_r of m = 0 reaches 4e-3 B0 with one azimuthal mode and
    # 1e-4 B0 with four, at the end of the run.
    assert max_Br < 10.0 * amplitude
    assert max_Bt < 10.0 * amplitude
