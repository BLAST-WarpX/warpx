#!/usr/bin/env python3
#
# Analysis of the RZ multimode hybrid-PIC hyper-resistivity test: each
# azimuthal mode m = 1, 2 must decay at its analytic rate
# (eta k^2 + eta_h k^4) / mu0.
#
# For each m, the cos(m theta) component of B_z, averaged over z, is projected
# on the radial profile J_m(k r) (with the volume weight r), and the decay rate
# is fitted to the logarithm of this projection.

import json

import numpy as np
import openpmd_api as io
from scipy.special import jv

with open("hyper_resistivity_modes.json") as f:
    ref = json.load(f)

series = io.Series("diags/field_diags/openpmd_%T.%E", io.Access.read_only)
# The output of step 0 is written before the input script adds the modes.
iterations = sorted(series.iterations)[1:]

times, Bz = [], []
for i in iterations:
    it = series.iterations[i]
    times.append(it.time * it.time_unit_SI)
    rc = it.meshes["B"]["z"]
    data = rc.load_chunk()
    series.flush()
    # (mode component, z, r)
    Bz.append(data * rc.unit_SI)
times = np.array(times)
Bz = np.array(Bz)
nr = Bz.shape[-1]
r = (np.arange(nr) + 0.5) * ref["a"] / nr

failed = False
for m_str, gamma in ref["gamma"].items():
    m = int(m_str)
    profile = jv(m, ref["k"][m_str] * r)
    proj = (r * profile * Bz[:, 2 * m - 1].mean(axis=1)).sum(axis=1)
    gamma_num = -np.polyfit(times, np.log(proj), 1)[0]
    error = abs(gamma_num / gamma - 1.0)
    ok = error < 5.0e-4
    failed = failed or not ok
    print(
        f"m = {m}: gamma = {gamma_num:.6e} /s, analytic {gamma:.6e} /s, "
        f"relative error {error:.3e} (tolerance 5.0e-04)  {'ok' if ok else 'FAILED'}"
    )

assert not failed
