#!/usr/bin/env python3
#
# --- Helicon (whistler) eigenmodes of a conducting cylinder in RZ geometry with
# --- several azimuthal modes and the hybrid-PIC (Ohm's law) solver.
#
# --- The plasma is the uniform density floor n0 without macroparticles
# --- (immobile ions), with T_e = 0 and no resistivity, in a uniform axial field
# --- B0, periodic in z. Ohm's law is then E = (J x B) / (e n0), and a small
# --- perturbation b of B0 z_hat obeys db/dt = -v_H curl((curl b) x z_hat) with
# --- v_H = B0 / (mu0 e n0). Force-free fields, curl b = k b, with
# --- b ~ exp(i (m theta + kz z - omega t)), are its eigenmodes, with
# ---   omega = k kz v_H,   b_z = J_m(T r),   T^2 = k^2 - kz^2,
# ---   b_r     =  (i / T^2) [m k J_m(T r) / r + kz T J_m'(T r)],
# ---   b_theta = -(1 / T^2) [k T J_m'(T r) + m kz J_m(T r) / r],
# --- and the conducting wall at r = a requires b_r(a) = 0, which sets T.
# --- The run superposes the lowest modes of m = 1, 2 and 3 and the analysis
# --- checks their frequencies, so it tests the multimode Ohm's law, including
# --- its treatment of the axis, against an exact answer. The Hall term does no
# --- work, so the magnetic energy of each mode must also stay constant; the
# --- script records it on the Yee grid for the analysis.

import json

import numpy as np
from scipy.optimize import brentq
from scipy.special import jv, jvp

from pywarpx import picmi

constants = picmi.constants

# cylinder radius and length [m], axial field [T], density [m^-3]
a, Lz = 0.1, 0.2
B0, n0 = 0.1, 1.0e20
Nr, Nz = 16, 32
dr, dz = a / Nr, Lz / Nz
nmodes = 4
mode_numbers = [1, 2, 3]
# amplitude of b_z of each mode, relative to B0
amplitude = 1.0e-5

kz = 2.0 * np.pi / Lz
v_H = B0 / (constants.mu0 * constants.q_e * n0)


def wall_condition(T, m):
    k = np.sqrt(kz**2 + T**2)
    return m * k * jv(m, T * a) + kz * T * a * jvp(m, T * a)


def lowest_root(m):
    Ta = np.linspace(1.0e-6, 20.0, 20001)
    f = wall_condition(Ta / a, m)
    i = np.nonzero(f[:-1] * f[1:] < 0.0)[0][0]
    return brentq(wall_condition, Ta[i] / a, Ta[i + 1] / a, args=(m,))


def profiles(m, T, r):
    """Complex radial profiles (b_r, b_theta, b_z); valid for r < 0 too, where
    they give the field at (|r|, theta + pi), as WarpX's guard cells below the
    axis hold it."""
    k = np.sqrt(kz**2 + T**2)
    Jm, dJm = jv(m, T * r), jvp(m, T * r)
    safe_r = np.where(r != 0.0, r, 1.0)
    Jm_over_r = np.where(r != 0.0, Jm / safe_r, 0.5 * T if m == 1 else 0.0)
    br = 1j / T**2 * (m * k * Jm_over_r + kz * T * dJm)
    bt = -1.0 / T**2 * (k * T * dJm + m * kz * Jm_over_r)
    return {"r": br, "t": bt, "z": Jm.astype(complex)}


modes = {}
for m in mode_numbers:
    T = lowest_root(m)
    modes[m] = {"T": T, "omega": np.sqrt(kz**2 + T**2) * kz * v_H}

# Run for one period of the slowest mode (m = 1), with 40 outputs. RK4 is
# stable for omega dt < 2.83; the substeps use half of that limit at the
# largest wavenumber of the grid, including m/r next to the axis.
t_end = 2.0 * np.pi / modes[1]["omega"]
n_outputs = 40
substeps = 20
kmax2 = (2 / dr) ** 2 + (2 / dz) ** 2 + (2 * (nmodes - 1) / dr) ** 2
dt_max = 0.5 * 2.83 / (v_H * kmax2) * substeps
steps_per_output = int(np.ceil(t_end / n_outputs / dt_max))
dt = t_end / n_outputs / steps_per_output
max_steps = n_outputs * steps_per_output

grid = picmi.CylindricalGrid(
    number_of_cells=[Nr, Nz],
    n_azimuthal_modes=nmodes,
    lower_bound=[0.0, 0.0],
    upper_bound=[a, Lz],
    lower_boundary_conditions=["none", "periodic"],
    upper_boundary_conditions=["dirichlet", "periodic"],
    lower_boundary_conditions_particles=["none", "periodic"],
    upper_boundary_conditions_particles=["reflecting", "periodic"],
    warpx_max_grid_size=Nz,
)

simulation = picmi.Simulation(
    time_step_size=dt,
    max_steps=max_steps,
    verbose=0,
    particle_shape=1,
    warpx_current_deposition_algo="direct",
)

simulation.solver = picmi.HybridPICSolver(
    grid=grid,
    Te=0.0,
    n0=n0,
    n_floor=n0,
    plasma_resistivity=0.0,
    substeps=substeps,
)

simulation.add_applied_field(picmi.AnalyticInitialField(Bz_expression=B0))

# A species without macroparticles: the plasma is the uniform density floor,
# at rest.
simulation.add_species(
    picmi.Species(name="ions", charge="q_e", mass=constants.m_p),
    layout=None,
)

field_diag = picmi.FieldDiagnostic(
    name="field_diag",
    grid=grid,
    period=steps_per_output,
    data_list=["B"],
    write_dir="diags",
    warpx_file_prefix="field_diags",
    warpx_format="openpmd",
)
simulation.add_diagnostic(field_diag)

simulation.initialize_inputs()
simulation.initialize_warpx()

# Add the modes to B, in the valid and the guard cells. Since b is
# force-free, b = curl(A) with A = b / k; B is the Yee-grid curl of A, which
# keeps the discrete divergence of B zero. The stored mode components of the
# real field Re[c exp(i m theta)] are Re(c) (cos m theta) and -Im(c)
# (sin m theta).


def mode_B(comp, m, T, r, z):
    """Complex B of mode m at the Yee positions (r, z) of component comp."""
    k = np.sqrt(kz**2 + T**2)

    def A(c, rr, zz):
        return profiles(m, T, rr)[c][:, None] / k * np.exp(1j * kz * zz)[None, :]

    hr, hz = 0.5 * dr, 0.5 * dz
    if comp == "r":
        safe_r = np.where(r != 0.0, r, 1.0)[:, None]
        B = (
            1j * m / safe_r * A("z", r, z)
            - (A("t", r, z + hz) - A("t", r, z - hz)) / dz
        )
        # on the axis, the regular limit
        axis = r == 0.0
        B[axis] = profiles(m, T, r[axis])["r"][:, None] * np.exp(1j * kz * z)[None, :]
        return B
    if comp == "t":
        return (A("r", r, z + hz) - A("r", r, z - hz)) / dz - (
            A("z", r + hr, z) - A("z", r - hr, z)
        ) / dr
    return (
        (r + hr)[:, None] * A("t", r + hr, z) - (r - hr)[:, None] * A("t", r - hr, z)
    ) / (r[:, None] * dr) - 1j * m / r[:, None] * A("r", r, z)


staggering = {"r": (0, 1), "t": (1, 1), "z": (1, 0)}  # (r, z): 0 node, 1 cell
for comp, (sr, sz) in staggering.items():
    B = simulation.fields.get("Bfield_fp", dir={"t": "theta"}.get(comp, comp), level=0)
    ng = list(B.n_grow_vect)
    data = B[()]
    r = (np.arange(data.shape[0]) - ng[0] + 0.5 * sr) * dr
    z = (np.arange(data.shape[1]) - ng[1] + 0.5 * sz) * dz
    for m, mode in modes.items():
        c = amplitude * B0 * mode_B(comp, m, mode["T"], r, z)
        data[..., 2 * m - 1] += c.real
        data[..., 2 * m] += -c.imag
    B[()] = data


def mode_energies():
    """Magnetic energy [J] of each mode on the Yee grid, as the pair (off the
    axis, on the axis).

    Each value of B is weighted with the volume of its cell, 2 pi r dr dz; the
    average over theta of the square of a mode gives the factor 1/2. The cell
    of a B_r node on the axis is the disc r < dr/2, and that of a node on the
    wall is the half cell a - dr/2 < r < a.

    The B_r nodes on the axis, where B_r is finite for m = 1, are kept apart.
    They follow from E_theta on the axis, which Ohm's law takes from E_r at
    r = dr/2, and to first order in the amplitude no other value of the fields
    depends on them: the sum that the scheme conserves is the one off the
    axis."""
    energies = {m: np.zeros(2) for m in modes}
    for comp, (sr, sz) in staggering.items():
        B = simulation.fields.get(
            "Bfield_fp", dir={"t": "theta"}.get(comp, comp), level=0
        )
        ng = list(B.n_grow_vect)
        # the valid points in r and one period in z
        data = B[()][ng[0] : ng[0] + Nr + 1 - sr, ng[1] : ng[1] + Nz]
        r = (np.arange(data.shape[0]) + 0.5 * sr) * dr
        # integral of r dr over the cell of each point
        r_dr = r * dr
        if sr == 0:
            r_dr[0] = dr**2 / 8.0
            r_dr[-1] = (a - 0.25 * dr) * 0.5 * dr
        for m in modes:
            b2 = (data[..., 2 * m - 1] ** 2 + data[..., 2 * m] ** 2).sum(axis=1)
            energy = np.pi * r_dr * dz * b2 / (2.0 * constants.mu0)
            if sr == 0:
                energies[m] += [energy[1:].sum(), energy[0]]
            else:
                energies[m][0] += energy.sum()
    return energies


energy_history = [mode_energies()]
for _ in range(n_outputs):
    simulation.step(steps_per_output)
    energy_history.append(mode_energies())

with open("helicon_modes.json", "w") as f:
    json.dump(
        {
            "amplitude": amplitude,
            "B0": B0,
            "omega": {str(m): mode["omega"] for m, mode in modes.items()},
            # for each mode: (off the axis, on the axis) at each output time
            "energy": {str(m): [list(e[m]) for e in energy_history] for m in modes},
        },
        f,
    )
