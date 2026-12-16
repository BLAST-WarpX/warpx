# Copyright 2026 The WarpX Community
#
# This file is part of WarpX.
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL

import numpy as np
import pytest
from helpers import make_sim

import pywarpx
from pywarpx import picmi

constants = picmi.constants

pytestmark = pytest.mark.skipif(
    pywarpx.libwarpx.geometry_dim != "3d", reason="uses a 3D lens"
)

# A hard-edged lens along z, focusing electrons in x
LENS_START = 0.2  # [m]
LENS_LENGTH = 0.4  # [m]
GRADIENT = 1.0e4  # [V/m^2]


def _add_lattice_lens(element_type):
    get_bucket = pywarpx.warpx.get_bucket
    get_bucket("lattice").elements = ["drift1", "lens1"]
    get_bucket("drift1").type = "drift"
    get_bucket("drift1").ds = LENS_START
    get_bucket("lens1").type = element_type
    get_bucket("lens1").ds = LENS_LENGTH
    get_bucket("lens1").dEdx = GRADIENT


def _add_repeated_plasma_lens():
    # The second and third lens touch at the end of a period and form the same lens
    particles = pywarpx.particles
    particles.E_ext_particle_init_style = "repeated_plasma_lens"
    particles.repeated_plasma_lens_period = 0.5 * LENS_LENGTH
    particles.repeated_plasma_lens_starts = [0.0, 0.0, 0.0]
    particles.repeated_plasma_lens_lengths = [0.5 * LENS_LENGTH] * 3
    particles.repeated_plasma_lens_strengths_E = [0.0, GRADIENT, GRADIENT]
    particles.repeated_plasma_lens_strengths_B = [0.0, 0.0, 0.0]


@pytest.mark.parametrize("z0", [0.01, LENS_START])
@pytest.mark.parametrize("lens", ["quad", "plasmalens", "repeated_plasma_lens"])
def test_residence_correction(lens, z0):
    """An electron must follow the analytic solution of a hard-edged lens.

    The electron moves by about 3 cm per step, so the result depends on the
    residence correction at both ends of the lens. If it starts at the entrance
    of the lens, the result also depends on the half push of the first step.
    """
    dt = 1.0e-9
    n_steps = 45
    sim = make_sim(
        n_cell=[8, 8, 16],
        lower_bound=[-0.2, -0.2, 0.0],
        upper_bound=[0.2, 0.2, 1.6],
        dt=dt,
    )
    sim.add_species(
        picmi.Species(particle_type="electron", name="electrons"), layout=None
    )
    sim.initialize_inputs()
    pywarpx.algo.maxwell_solver = "none"
    if lens == "repeated_plasma_lens":
        _add_repeated_plasma_lens()
    else:
        _add_lattice_lens(lens)
    sim.initialize_warpx()

    x0 = 0.05
    uz = 0.1 * constants.c
    electrons = sim.particles.get("electrons")
    electrons.add_particles(
        x=np.array([x0]),
        y=np.array([0.0]),
        z=np.array([z0]),
        ux=np.array([0.0]),
        uy=np.array([0.0]),
        uz=np.array([uz]),
        w=np.array([1.0]),
        unique_particles=False,
    )
    sim.step(n_steps)

    gamma = np.sqrt(1.0 + (uz / constants.c) ** 2)
    vz = uz / gamma
    k = np.sqrt(constants.q_e * GRADIENT / (gamma * constants.m_e * vz**2))
    lens_end = LENS_START + LENS_LENGTH
    phase = k * (lens_end - max(z0, LENS_START))
    drift = z0 + vz * n_steps * dt - lens_end
    x = x0 * (np.cos(phase) - k * np.sin(phase) * drift)

    x_sim = electrons.to_df()["x"].iloc[0]
    assert np.isclose(x_sim, x, rtol=0.0, atol=1.0e-3 * x0)
