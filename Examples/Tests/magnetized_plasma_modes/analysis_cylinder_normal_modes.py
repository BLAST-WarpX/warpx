#!/usr/bin/env python3
#
# Analysis script for the cylindrical normal mode tests
# (inputs_test_3d_ohm_solver_cylinder_normal_modes_picmi.py and
# inputs_test_3d_darwin_solver_cylinder_normal_modes_picmi.py).
#
# Fits B_r(t) at the probe point, where the mode has its radial and axial
# maximum, with  a * cos(w t + phi) * exp(-g t)  and compares w and a to the
# analytic eigenmode. B_r(t) is plotted against the analytic damping
# envelope.

import dill
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import mu_0
from scipy.optimize import curve_fit

# tolerances on the relative errors of the frequency and starting amplitude
w_tol = 0.10
a_tol = 0.25

with open("sim_parameters.dpkl", "rb") as f:
    sim = dill.load(f)

# columns of the FieldProbe output: 0 step, 1 time, 2-4 x y z, 5-7 E,
# 8-10 B, 11 Poynting flux. Rows are ordered by time, then probe point.
d = np.genfromtxt("diags/z_line_field_peak.txt", skip_header=1)
steps = np.unique(d[:, 0])
d = d.reshape(len(steps), d.shape[0] // len(steps), 12)
t = d[:, 0, 1]
z = d[0, :, 4]

# B_r = B_x on the y = 0 line, at the z where sin(k z) is largest
zi = int(np.argmax(np.abs(np.sin(sim.k_z * z))))
A = 0.581 * sim.E_theta * sim.k_z / sim.omega  # 0.581 is the max of J_1
s = d[:, zi, 8] / (A * np.sin(sim.k_z * z[zi]))

gamma = sim.eta * sim.omega**2 / (2.0 * mu_0 * sim.vA**2)


def model(t, w, g, a, p):
    return a * np.cos(w * t + p) * np.exp(-g * t)


# Fit in time units of 1/w_ci, so that all parameters are of order 1. In SI
# units, the finite-difference step that curve_fit takes for a damping rate
# that starts at 0 (eta = 0) is too small to change the model, so the
# damping rate stays at 0 and biases the amplitude.
tn = t * sim.w_ci
p, _ = curve_fit(model, tn, s, p0=[sim.omega / sim.w_ci, gamma / sim.w_ci, 1.0, 0.0])
w_fit, g_fit, a_fit, ph_fit = p
w_fit *= sim.w_ci
g_fit *= sim.w_ci

n_periods = t[-1] * sim.omega / (2 * np.pi)
w_err = w_fit / sim.omega - 1.0
a_err = a_fit - 1.0

print(f"mode (m, n) = ({sim.m}, {sim.n}), {n_periods:.2f} mode periods fitted")
print(f"omega_analytic / Omega_ci   = {sim.omega / sim.w_ci:.4f}")
print(f"omega_fit / omega_analytic  = {w_fit / sim.omega:.4f}  ({100 * w_err:+.1f}%)")
if gamma > 0:
    print(f"gamma_fit / gamma_analytic  = {g_fit / gamma:.4f}")
else:
    # no resistivity (e.g. the Darwin version of the test): no damping expected
    print(f"amplitude change over run   = {100 * (np.exp(-g_fit * t[-1]) - 1):+.1f}%")
print(f"starting amplitude          = {a_fit:.4f} of analytic")
print(f"phase                       = {ph_fit:+.4f} rad")
resid = np.sqrt(np.mean((s - model(tn, *p)) ** 2))
print(f"fit rms residual            = {resid:.3f}")

# plot B_r(t), normalized by the analytic amplitude, against the analytic
# damping envelope; time in mode periods (top axis: ion cyclotron periods)
periods = t * sim.omega / (2.0 * np.pi)
fig, ax = plt.subplots(figsize=(6, 3), constrained_layout=True)
ax.plot(periods, s, lw=1.0, label=f"WarpX, (m, n) = ({sim.m}, {sim.n})")
ax.plot(periods, model(tn, *p), ":", lw=1.0, color="tab:orange", label="fit")
if gamma > 0:
    ax.plot(periods, np.exp(-gamma * t), "k--", lw=0.8, label=r"$\exp(-\gamma t)$")
ax.set_ylim(-1.1, 1.1)
ax.set_xlabel("mode periods")
ax.set_ylabel(r"$B_r / B_{r,\mathrm{analytic}}$")
ax.legend(loc="lower right", ncol=3, fontsize="small")
to_tci = sim.w_ci / sim.omega  # mode periods -> ion cyclotron periods
sec = ax.secondary_xaxis("top", functions=(lambda x: x * to_tci, lambda x: x / to_tci))
sec.set_xlabel(r"$t\,/\,\tau_{ci}$")
fig.savefig("cylinder_normal_modes.png", dpi=150)

assert abs(w_err) <= w_tol, f"frequency error {w_err:+.3f} exceeds {w_tol}"
assert abs(a_err) <= a_tol, f"starting amplitude error {a_err:+.3f} exceeds {a_tol}"
