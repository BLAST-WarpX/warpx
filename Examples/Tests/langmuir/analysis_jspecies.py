#!/usr/bin/env python3

"""
Check the per-species current densities j<c>_<species> against the total j<c>.

With the default warpx.synchronize_velocity_for_diagnostics = 1, the
per-species current is deposited from the positions and momenta at t^n,
while the total current j<c> is the current of the last step, centered at
t^{n-1/2}. With leapfrog, the momenta at t^n are the average of those at
t^{n-1/2} and t^{n+1/2}, so the sum over species at step n must match the
average of the total current at steps n and n+1, up to the particle shape
factors.

Fields are compared relative to the largest total current component: some
components are zero up to round-off (e.g. jt in an axisymmetric wave).
"""

import sys

import numpy as np
import yt

yt.funcs.mylog.setLevel(50)

# The errors are about 1e-5 in the Langmuir tests, while a per-species current
# at t^{n-1/2} instead of t^n is off by 1e-2 (RZ) to 0.2 (3D).
tolerance = 1.0e-4


def load(fn):
    ds = yt.load(fn)
    grid = ds.covering_grid(
        level=0, left_edge=ds.domain_left_edge, dims=ds.domain_dimensions
    )
    fields = [f for (ftype, f) in ds.field_list if ftype == "boxlib"]
    return grid, fields


plotfile, plotfile_next = sys.argv[1], sys.argv[2]
grid, fields = load(plotfile)
grid_next, _ = load(plotfile_next)

totals = [f for f in fields if f in ("jx", "jy", "jz", "jr", "jt")]
assert totals, f"no total current density in {plotfile}"
scale = max(np.max(np.abs(grid["boxlib", f].v)) for f in totals)
assert scale > 0.0, "the total current density is zero everywhere"

for total_name in totals:
    species_names = [f for f in fields if f.startswith(total_name + "_")]
    assert species_names, f"no per-species {total_name}_<species> in {plotfile}"

    species_sum = sum(grid["boxlib", f].v for f in species_names)
    total_at_n = 0.5 * (
        grid["boxlib", total_name].v + grid_next["boxlib", total_name].v
    )
    error = np.max(np.abs(species_sum - total_at_n)) / scale
    print(
        f"{total_name}: max|sum({', '.join(species_names)}) - "
        f"(total(n) + total(n+1))/2| / max|j| = {error:.3e}"
    )
    assert error < tolerance
