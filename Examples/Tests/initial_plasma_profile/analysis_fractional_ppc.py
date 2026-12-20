#!/usr/bin/env python3

# Checks the injection of a uniform plasma with a fractional number of
# macroparticles per cell (NRandomPerCell): each cell must contain either
# floor(ppc) or floor(ppc)+1 macroparticles, the total number must match the
# expected average within statistical fluctuations, and the weights must be
# computed from the average number of macroparticles per cell.

import sys

import numpy as np
import yt

yt.funcs.mylog.setLevel(0)

ds = yt.load(sys.argv[1])
ad = ds.all_data()

n_cell = ds.domain_dimensions[:2]
lo = ds.domain_left_edge.v[:2]
hi = ds.domain_right_edge.v[:2]
dx = (hi - lo) / n_cell
cell_area = dx[0] * dx[1]  # per unit length along y, in 2D
num_cells = np.prod(n_cell)

# species name: (num_particles_per_cell, density)
species = {"sparse": (0.25, 1.0e24), "dense": (2.5, 2.0e24)}

for name, (ppc, density) in species.items():
    x = ad[name, "particle_position_x"].v
    z = ad[name, "particle_position_y"].v
    w = ad[name, "particle_weight"].v

    # Number of macroparticles in each cell
    counts, _, _ = np.histogram2d(
        x, z, bins=n_cell, range=[[lo[0], hi[0]], [lo[1], hi[1]]]
    )
    ppc_floor = np.floor(ppc)
    print(f"{name}: number of macroparticles per cell: {np.unique(counts)}")
    assert np.all((counts == ppc_floor) | (counts == ppc_floor + 1))

    # The number of cells with ppc_floor+1 macroparticles follows a binomial
    # distribution with probability ppc - ppc_floor.
    p = ppc - ppc_floor
    expected = num_cells * ppc
    sigma = np.sqrt(num_cells * p * (1.0 - p))
    print(f"{name}: {w.size} macroparticles, expected {expected} +/- {sigma:.1f}")
    assert abs(w.size - expected) < 5.0 * sigma

    # The weights use the average number of macroparticles per cell
    expected_weight = density * cell_area / ppc
    print(f"{name}: weights in [{w.min()}, {w.max()}], expected {expected_weight}")
    assert np.allclose(w, expected_weight, rtol=1.0e-12, atol=0.0)
