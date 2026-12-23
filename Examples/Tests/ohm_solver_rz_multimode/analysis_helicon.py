#!/usr/bin/env python3
#
# Analysis of the RZ multimode hybrid-PIC helicon test: each azimuthal mode
# m = 1, 2, 3 must oscillate at its analytic frequency and keep its magnetic
# energy (there is no dissipation), and the modes must not leak into m = 0.
#
# For each m, B_z of the mode is Fourier-transformed in z, and its k_z
# component is projected on its initial radial profile (with the volume weight
# r). The phase of this projection turns at -omega t. The amplitude of the
# projection is not checked: the initial field also excites, at a level of
# order (T dr)^2, grid modes with the same k_z and nearby frequencies, which
# makes the projection beat while the energy of the mode stays constant.
#
# The energy is checked twice. The output fields are interpolated to the cell
# centers, which changes the energy of a staggered field by a time-dependent
# amount of order (T dr)^2, so the energy of the output is only constant to
# that order. The input script also records the energy on the Yee grid, where
# the linearized scheme conserves it; what remains is the damping, by the RK4
# substeps, of the grid modes mentioned above, and the exchange of energy
# between the modes by the nonlinear Hall term, which scales as
# amplitude / B0.
# B_r on the axis, finite for m = 1, is not part of the conserved sum (see the
# input script): its energy is recorded apart and must stay within 10%. It
# starts from the analytic value, about 1% away from that of the grid mode,
# and this difference does not rotate with the mode.

import json

import numpy as np
import openpmd_api as io

with open("helicon_modes.json") as f:
    ref = json.load(f)
B0 = ref["B0"]
amplitude = ref["amplitude"] * B0

series = io.Series("diags/field_diags/openpmd_%T.%E", io.Access.read_only)
# The output of step 0 is written before the input script adds the modes.
iterations = sorted(series.iterations)[1:]


def load(it, comp):
    rc = it.meshes["B"][comp]
    data = rc.load_chunk()
    series.flush()
    # (mode component, z, r)
    return data * rc.unit_SI


times, Bz, Br, Bt = [], [], [], []
for i in iterations:
    it = series.iterations[i]
    times.append(it.time * it.time_unit_SI)
    Bz.append(load(it, "z"))
    Br.append(load(it, "r"))
    Bt.append(load(it, "t"))
times = np.array(times)
Bz, Br, Bt = np.array(Bz), np.array(Br), np.array(Bt)
nr = Bz.shape[-1]
r = np.arange(nr) + 0.5  # in units of dr; only the weights matter

failed = False


def check(name, value, tol):
    global failed
    ok = value < tol
    failed = failed or not ok
    print(f"{name:50s} {value:.3e}  (tolerance {tol:.1e})  {'ok' if ok else 'FAILED'}")


for m_str, omega in ref["omega"].items():
    m = int(m_str)
    # complex mode c with field = Re[c exp(i m theta)]
    c = Bz[:, 2 * m - 1] - 1j * Bz[:, 2 * m]
    ck = np.fft.fft(c, axis=1)[:, 1, :] / c.shape[1]  # exp(+i kz z) component
    proj = (r * ck * np.conj(ck[0])).sum(axis=1)
    phase = np.unwrap(np.angle(proj))
    omega_num = -np.polyfit(times, phase, 1)[0]
    energy = sum(
        (r * (B[:, 2 * m - 1] ** 2 + B[:, 2 * m] ** 2)).sum(axis=(1, 2))
        for B in (Br, Bt, Bz)
    )
    energy_change = np.abs(energy / energy[0] - 1.0).max()
    print(f"m = {m}: omega = {omega_num:.6e} /s, analytic {omega:.6e} /s")
    check(f"m = {m}: relative frequency error", abs(omega_num / omega - 1.0), 1.5e-2)
    check(f"m = {m}: relative energy change, output", energy_change, 1.0e-2)
    # at each output time: (off the axis, on the axis)
    off_axis, on_axis = np.array(ref["energy"][m_str]).T
    yee_change = np.abs(off_axis / off_axis[0] - 1.0).max()
    check(f"m = {m}: relative energy change, Yee grid", yee_change, 1.0e-6)
    if m == 1:
        axis_change = np.abs(on_axis / on_axis[0] - 1.0).max()
        check(f"m = {m}: relative energy change, B_r on the axis", axis_change, 0.1)

# The modes are independent in linear theory: the transverse m = 0 field stays
# at the level of the nonlinear coupling, which is of order amplitude / B0.
leak = max(np.abs(Br[:, 0]).max(), np.abs(Bt[:, 0]).max()) / amplitude
check("m = 0: max |B_r|, |B_theta| / mode amplitude", leak, 1.0e-3)

assert not failed
