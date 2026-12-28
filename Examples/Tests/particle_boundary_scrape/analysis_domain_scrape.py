#!/usr/bin/env python3
"""
Analysis script for 2D Cartesian domain boundary buffer backtracking test.
Verifies scraped position (x, z), inward normals (nx, ny, nz),
stepScraped (2), deltaTimeScraped (0.25 * dt), and timeScraped (2.25 * dt)
for particles_at_xlo, particles_at_xhi, particles_at_zlo, and particles_at_zhi.
"""

import os
import sys

import numpy as np
import openpmd_api as io

# Must match inputs_test_2d_domain_boundary_buffer_picmi.py
x_lo, x_hi = 0.0, 1.0
z_lo, z_hi = 0.0, 1.0
dt = 1.0e-9

step_scraped_expected = 3  # WarpX passes step + 1 to gatherParticles*
delta_t_expected = 0.25 * dt
t_hit_expected = (step_scraped_expected - 1) * dt + delta_t_expected  # 2.25 * dt

EXPECTED = {
    "particles_at_xlo": dict(x=x_lo, z=0.5, nx=1.0, ny=0.0, nz=0.0),
    "particles_at_xhi": dict(x=x_hi, z=0.5, nx=-1.0, ny=0.0, nz=0.0),
    "particles_at_zlo": dict(x=0.5, z=z_lo, nx=0.0, ny=0.0, nz=1.0),
    "particles_at_zhi": dict(x=0.5, z=z_hi, nx=0.0, ny=0.0, nz=-1.0),
}


def check_boundary(boundary_dir, bname, exp):
    series_path = os.path.join(boundary_dir, "openpmd_%T.h5")
    series = io.Series(series_path, io.Access.read_only)

    last_iter_key = list(series.iterations)[-1]
    it = series.iterations[last_iter_key]
    particles = it.particles["electrons"]

    x = particles["position"]["x"].load_chunk()
    z = particles["position"]["z"].load_chunk()
    nx = particles["nx"][io.Mesh_Record_Component.SCALAR].load_chunk()
    ny = particles["ny"][io.Mesh_Record_Component.SCALAR].load_chunk()
    nz = particles["nz"][io.Mesh_Record_Component.SCALAR].load_chunk()
    step_s = particles["stepScraped"][io.Mesh_Record_Component.SCALAR].load_chunk()
    delta_t = particles["deltaTimeScraped"][
        io.Mesh_Record_Component.SCALAR
    ].load_chunk()
    time_s = particles["timeScraped"][io.Mesh_Record_Component.SCALAR].load_chunk()

    series.flush()

    assert len(x) == 1, f"[{bname}] Expected 1 scraped particle, got {len(x)}"

    np.testing.assert_allclose(
        x[0], exp["x"], atol=1e-12, err_msg=f"[{bname}] x mismatch"
    )
    np.testing.assert_allclose(
        z[0], exp["z"], atol=1e-12, err_msg=f"[{bname}] z mismatch"
    )
    np.testing.assert_allclose(
        nx[0], exp["nx"], atol=1e-12, err_msg=f"[{bname}] nx mismatch"
    )
    np.testing.assert_allclose(
        ny[0], exp["ny"], atol=1e-12, err_msg=f"[{bname}] ny mismatch"
    )
    np.testing.assert_allclose(
        nz[0], exp["nz"], atol=1e-12, err_msg=f"[{bname}] nz mismatch"
    )
    assert step_s[0] == step_scraped_expected, (
        f"[{bname}] stepScraped mismatch: got {step_s[0]}, expected {step_scraped_expected}"
    )
    np.testing.assert_allclose(
        delta_t[0],
        delta_t_expected,
        rtol=1e-6,
        err_msg=f"[{bname}] deltaTimeScraped mismatch",
    )
    np.testing.assert_allclose(
        time_s[0], t_hit_expected, rtol=1e-6, err_msg=f"[{bname}] timeScraped mismatch"
    )
    print(
        f"[{bname}] OK: x={x[0]:.6f}, z={z[0]:.6f}, n=({nx[0]}, {ny[0]}, {nz[0]}), "
        f"step={step_s[0]}, delta_t={delta_t[0]:.3e}, time={time_s[0]:.3e}"
    )


def main():
    diag_arg = sys.argv[1] if len(sys.argv) > 1 else "diags/diag1000003"
    diags_root = os.path.dirname(os.path.normpath(diag_arg))
    boundary_root = os.path.join(diags_root, "boundary_diag")

    for bname, exp in EXPECTED.items():
        bdir = os.path.join(boundary_root, bname)
        check_boundary(bdir, bname, exp)

    print("All domain boundary buffer checks passed.")


if __name__ == "__main__":
    main()
