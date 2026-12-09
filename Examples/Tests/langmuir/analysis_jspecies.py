#!/usr/bin/env python3

"""
Check the time level of the per-species current densities j<c>_<species>.

The per-species current is written at the time of the diagnostic, t^n, like
the other fields, while the total current j<c> is the current of the last
step, centered at t^{n-1/2}. Hence the sum over species at step n must match
the average of the total current at steps n and n+1.

With the explicit scheme (leapfrog), the momenta synchronized at t^n are the
average of those at t^{n-1/2} and t^{n+1/2}, so this holds up to the particle
shape factors. With an implicit scheme, the momenta at t^n are extrapolated
from the mid-step iterate, so it holds to a larger --tolerance.

Optionally (--reference), also check that the per-species currents equal
those of another run to round-off (e.g. a run with velocity synchronization
for diagnostics turned off).

Fields are compared relative to the largest total current component: some
components are zero up to round-off (e.g. jt in an axisymmetric wave).
"""

import argparse

import numpy as np
import yt

yt.funcs.mylog.setLevel(50)

parser = argparse.ArgumentParser()
parser.add_argument("plotfile", help="diagnostic at step n")
parser.add_argument("plotfile_next", help="diagnostic at step n+1")
parser.add_argument("--reference", help="diagnostic at step n of a reference run")
parser.add_argument(
    "--tolerance",
    type=float,
    default=1.0e-4,
    help="tolerance of the time-centering check, relative to max|j|",
)
args = parser.parse_args()

# Default: explicit scheme, exact up to the particle shape factors (about 1e-5
# in the Langmuir tests), while a per-species current at t^{n-1/2} instead of
# t^n is off by 1e-2 (RZ) to 0.2 (3D) there.
tolerance_centering = args.tolerance
tolerance_reference = 1.0e-12


def load(fn):
    ds = yt.load(fn)
    grid = ds.covering_grid(
        level=0, left_edge=ds.domain_left_edge, dims=ds.domain_dimensions
    )
    fields = [f for (ftype, f) in ds.field_list if ftype == "boxlib"]
    return ds, grid, fields


ds, grid, fields = load(args.plotfile)
ds_next, grid_next, _ = load(args.plotfile_next)

totals = [f for f in fields if f in ("jx", "jy", "jz", "jr", "jt")]
assert totals, f"no total current density in {args.plotfile}"
scale = max(np.max(np.abs(grid["boxlib", f].v)) for f in totals)
assert scale > 0.0, "the total current density is zero everywhere"

if args.reference:
    ds_ref, grid_ref, _ = load(args.reference)

for total_name in totals:
    species_names = [f for f in fields if f.startswith(total_name + "_")]
    assert species_names, f"no per-species {total_name}_<species> in {args.plotfile}"

    species_sum = sum(grid["boxlib", f].v for f in species_names)
    total_at_n = 0.5 * (
        grid["boxlib", total_name].v + grid_next["boxlib", total_name].v
    )
    error = np.max(np.abs(species_sum - total_at_n)) / scale
    print(
        f"{total_name}: max|sum({', '.join(species_names)}) - "
        f"(total(n) + total(n+1))/2| / max|j| = {error:.3e}"
    )
    assert error < tolerance_centering

    if args.reference:
        for f in species_names:
            diff = np.max(np.abs(grid["boxlib", f].v - grid_ref["boxlib", f].v)) / scale
            print(f"{f}: max|{f} - reference| / max|j| = {diff:.3e}")
            assert diff < tolerance_reference
