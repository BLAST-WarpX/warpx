#!/usr/bin/env python3
"""Secondary stability checks; native initialization checks ECT areas directly."""

import argparse
from pathlib import Path

import numpy as np
import yt

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, required=True)
args = parser.parse_args()

energy = np.loadtxt("diags/reducedfiles/energy.txt", ndmin=2)
assert energy.shape[0] == args.steps + 1, "Missing per-step energy samples"
assert np.isfinite(energy).all(), "Nonfinite field energy"
np.testing.assert_array_equal(energy[:, 0], np.arange(args.steps + 1))
assert energy[0, 2] > 0, "The regression must exercise a nonempty field domain"
# Stable controls peak below 1.05; leave margin for donor choices/backend ordering.
assert np.max(energy[:, 2] / energy[0, 2]) <= 1.2, "Unbounded field energy"

plotfile = Path("diags") / f"diag1{args.steps:06d}"
ds = yt.load(str(plotfile))
nonzero = False
for grid in ds.index.grids:
    for field in ("Ex", "Ey", "Ez", "Bx", "By", "Bz"):
        values = np.asarray(grid[field])
        assert np.isfinite(values).all(), f"Nonfinite {field} in {plotfile}"
        nonzero = nonzero or np.any(values != 0)
assert nonzero, "The regression must include active, uncovered cells"
