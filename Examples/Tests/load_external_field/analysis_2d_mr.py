#!/usr/bin/env python3

# Copyright 2026 The WarpX Community
#
# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL
"""
Uniform external fields are applied to the parent grid only
(warpx.maxlevel_extEMfield_init = 0). Check that the parent grid and the
refinement patch both see these fields, at the start and after some time steps.
"""

import sys

import numpy as np
import yt

yt.funcs.mylog.setLevel(50)

B0, E0 = 1.0, 1.0e8
expected = {"Ex": E0, "Ey": 2 * E0, "Ez": 3 * E0, "Bx": B0, "By": 2 * B0, "Bz": 3 * B0}

for filename in sys.argv[1:]:
    ds = yt.load(filename)
    assert ds.index.max_level == 1
    for grid in ds.index.grids:
        for name, value in expected.items():
            data = grid["boxlib", name].v
            tolerance = 1e-5 if data.dtype == np.float32 else 1e-12
            error = np.max(np.abs(data / value - 1.0))
            print(f"{filename} level {grid.Level} {name}: relative error {error:.2e}")
            assert error < tolerance
