#!/usr/bin/env python3

# Copyright 2026 The WarpX Community
#
# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL
"""
Check that the absorbing layer around a refinement patch treats both directions
equally: patch and initial pulse are symmetric in x, so By must stay even in x.
"""

import sys

import numpy as np
import yt

yt.funcs.mylog.setLevel(50)

ds = yt.load(sys.argv[1])
parent = ds.covering_grid(
    level=0, left_edge=ds.domain_left_edge, dims=ds.domain_dimensions
)
fine = ds.covering_grid(
    level=1,
    left_edge=ds.domain_left_edge,
    dims=ds.domain_dimensions * np.array([2, 2, 1]),
)
tolerance = 1e-5 if fine["boxlib", "By"].v.dtype == np.float32 else 1e-12

for name, grid in (("parent grid", parent), ("refined patch", fine)):
    By = grid["boxlib", "By"].v.squeeze()
    asymmetry = np.max(np.abs(By - By[::-1, :])) / np.max(np.abs(By))
    print(f"{name}: relative asymmetry of By = {asymmetry:.3e} (limit {tolerance})")
    assert asymmetry < tolerance
