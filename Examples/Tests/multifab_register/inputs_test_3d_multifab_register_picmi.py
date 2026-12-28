#!/usr/bin/env python3
#
# Test integer fields (iMultiFab) in the field register (MultiFabRegister):
# allocation, aliases, names that are unique across MultiFab and iMultiFab,
# redistribution when load balancing changes the domain decomposition, and
# checkpoint/restart.
#
# The script runs from scratch, or from a checkpoint with amr.restart=...
# All checks are done in this script. The integer fields are filled with a
# function of the global cell index, so that every cell, including guard
# cells, can be compared after load balancing and after restart.

import sys

import numpy as np

from pywarpx import callbacks, picmi
from pywarpx.LoadThirdParty import load_cupy

##########################
# numerics parameters
##########################

max_steps = 20
checkpoint_period = 10

nx = ny = nz = 32
max_grid_size = 8
xmax = 1.0e-5

##########################
# physics components
##########################

# Particles in a single box: the heuristic costs are then very uneven and
# load balancing changes the distribution mapping of the fields.
electrons = picmi.Species(
    particle_type="electron",
    name="electrons",
    initial_distribution=picmi.UniformDistribution(
        density=1.0e20,
        lower_bound=[0.0, 0.0, 0.0],
        upper_bound=[0.25 * xmax, 0.25 * xmax, 0.25 * xmax],
    ),
)

##########################
# numerics components
##########################

grid = picmi.Cartesian3DGrid(
    number_of_cells=[nx, ny, nz],
    lower_bound=[0.0, 0.0, 0.0],
    upper_bound=[xmax, xmax, xmax],
    lower_boundary_conditions=["periodic", "periodic", "periodic"],
    upper_boundary_conditions=["periodic", "periodic", "periodic"],
    lower_boundary_conditions_particles=["periodic", "periodic", "periodic"],
    upper_boundary_conditions_particles=["periodic", "periodic", "periodic"],
    warpx_max_grid_size=max_grid_size,
)

solver = picmi.ElectromagneticSolver(grid=grid, cfl=0.99)

##########################
# diagnostics
##########################

checkpoint = picmi.Checkpoint(
    name="chk",
    period=checkpoint_period,
)

##########################
# simulation setup
##########################

sim = picmi.Simulation(
    solver=solver,
    max_steps=max_steps,
    verbose=1,
    warpx_load_balance_intervals=5,
    warpx_load_balance_costs_update="heuristic",
)

sim.add_species(
    electrons,
    layout=picmi.GriddedLayout(n_macroparticle_per_cell=[2, 2, 2], grid=grid),
)

for arg in sys.argv:
    if arg.startswith("amr.restart"):
        restart_file_name = arg.split("=")[1]
        sim.amr_restart = restart_file_name
        sys.argv.remove(arg)
is_restart = sim.amr_restart is not None

sim.add_diagnostic(checkpoint)

##########################
# integer fields
##########################

# offsets of the integer field values, so that each field has different values
scalar_offset = 0
vector_offset = [10_000_000, 20_000_000, 30_000_000]


def expected_values(box, ncomp, offset):
    """Integer field values in a box: a function of the global cell index"""
    lo = box.small_end
    hi = box.big_end
    i, j, k = np.meshgrid(
        *[np.arange(lo[d], hi[d] + 1) for d in range(3)], indexing="ij"
    )
    # shift by the guard cells, so that all values are positive
    base = offset + (i + 2) + 100 * (j + 2) + 10_000 * (k + 2)
    return np.stack([base + 1_000_000 * c for c in range(ncomp)], axis=-1)


def to_numpy(arr):
    """Copy a NumPy or CuPy array to a NumPy array on the host"""
    if hasattr(arr, "get"):
        return arr.get()
    return np.asarray(arr)


def fill(imf, offset):
    """Set an iMultiFab, including its guard cells, to the expected values"""
    # NumPy on CPU, CuPy on GPU; libwarpx is loaded by now
    xp, _ = load_cupy()
    for mfi in imf:
        arr = imf.array(mfi).to_xp()
        arr[...] = xp.asarray(expected_values(mfi.fabbox(), imf.n_comp, offset))


def check(name, offset, dir=None):
    """Compare an iMultiFab, including its guard cells, to the expected values"""
    imf = sim.fields.get(name, dir=dir, level=0)
    assert isinstance(imf, sim.extension.amr.iMultiFab), type(imf)
    for mfi in imf:
        arr = to_numpy(imf.array(mfi).to_xp())
        np.testing.assert_array_equal(
            arr,
            expected_values(mfi.fabbox(), imf.n_comp, offset),
            err_msg=f"{name} dir={dir}",
        )


def expect_error(func, message):
    """Check that a call to the field register fails with a message"""
    try:
        func()
    except RuntimeError as e:
        assert message in str(e), f"unexpected error message: {e}"
    else:
        raise AssertionError(f"expected an error with message: {message}")


# distribution mapping of the integer fields when they are allocated
initial_processor_map = None


@callbacks.callfromallocdata
def allocate_integer_fields():
    """Register the integer fields, from scratch and at restart"""
    global initial_processor_map

    warpx = sim.extension.warpx
    ba = warpx.boxArray(0)
    dm = warpx.DistributionMap(0)
    initial_processor_map = list(dm.ProcessorMap())

    # scalar integer field with two components
    flags = sim.fields.ialloc_init(
        name="test_flags",
        level=0,
        ba=ba,
        dm=dm,
        ncomp=2,
        ngrow=sim.extension.amr.IntVect(1),
        initial_value=0,
        redistribute=True,
        redistribute_on_remake=True,
        checkpoint_restart=True,
    )
    sim.fields.ialias_init(
        new_name="test_flags_alias",
        alias_name="test_flags",
        level=0,
        initial_value=None,
    )

    # vector integer field, with the same staggering as E
    vflags = []
    for d, dir in enumerate(["x", "y", "z"]):
        Efield = sim.fields.get("Efield_fp", dir=dir, level=0)
        vflags.append(
            sim.fields.ialloc_init(
                name="test_vflags",
                dir=dir,
                level=0,
                ba=Efield.box_array(),
                dm=Efield.dm(),
                ncomp=1,
                ngrow=Efield.n_grow_vect,
                initial_value=0,
                redistribute=True,
                redistribute_on_remake=True,
                checkpoint_restart=True,
            )
        )
        sim.fields.ialias_init(
            new_name="test_vflags_alias",
            alias_name="test_vflags",
            dir=dir,
            level=0,
            initial_value=None,
        )

    # at restart, the values are read from the checkpoint
    if not is_restart:
        fill(flags, scalar_offset)
        for d in range(3):
            fill(vflags[d], vector_offset[d])


##########################
# simulation run
##########################

sim.initialize_inputs()
sim.initialize_warpx()

step_number = sim.extension.warpx.getistep(lev=0)
sim.step(max_steps - step_number)

##########################
# checks
##########################

fields = sim.fields
amr = sim.extension.amr
warpx = sim.extension.warpx

# the integer fields are returned as iMultiFab, the other fields as MultiFab
assert fields.has("test_flags", level=0)
assert fields.is_imultifab("test_flags", level=0)
assert fields.is_imultifab("test_vflags", dir="z", level=0)
assert not fields.is_imultifab("Efield_fp", dir="x", level=0)
assert isinstance(fields.get("Efield_fp", dir="x", level=0), amr.MultiFab)
assert "test_flags[level=0]" in fields.list()
assert "test_vflags[dir=y][level=0]" in fields.list()

# the values survived load balancing, and were read from the checkpoint at restart
check("test_flags", scalar_offset)
check("test_flags_alias", scalar_offset)
for d, dir in enumerate(["x", "y", "z"]):
    check("test_vflags", vector_offset[d], dir=dir)
    check("test_vflags_alias", vector_offset[d], dir=dir)

# the integer fields follow the distribution mapping of the simulation
final_processor_map = list(fields.get("test_flags", level=0).dm().ProcessorMap())
assert final_processor_map == list(warpx.DistributionMap(0).ProcessorMap())
# from scratch, load balancing changes the distribution mapping, so the checks
# above cover the redistribution of the integer fields (a restart starts from
# an already balanced distribution mapping)
if not is_restart and amr.ParallelDescriptor.NProcs() > 1:
    assert final_processor_map != initial_processor_map, (
        "load balancing did not change the distribution mapping"
    )

# names are unique across MultiFab and iMultiFab
ba = warpx.boxArray(0)
dm = warpx.DistributionMap(0)
expect_error(
    lambda: fields.alloc_init(
        name="test_flags",
        level=0,
        ba=ba,
        dm=dm,
        ncomp=1,
        ngrow=amr.IntVect(0),
        initial_value=0.0,
        redistribute=True,
        redistribute_on_remake=True,
    ),
    "already exists as an iMultiFab",
)
expect_error(
    lambda: fields.ialloc_init(
        name="Efield_fp",
        dir="x",
        level=0,
        ba=ba,
        dm=dm,
        ncomp=1,
        ngrow=amr.IntVect(0),
        initial_value=0,
        redistribute=True,
        redistribute_on_remake=True,
    ),
    "already exists as a MultiFab",
)

# an alias has the type of the field it aliases
expect_error(
    lambda: fields.ialias_init(
        new_name="test_bad_alias",
        alias_name="Efield_fp",
        dir="x",
        level=0,
        initial_value=None,
    ),
    "is a MultiFab",
)
expect_error(
    lambda: fields.alias_init(
        new_name="test_bad_alias",
        alias_name="test_flags",
        level=0,
        initial_value=None,
    ),
    "is an iMultiFab",
)
assert not fields.has("test_bad_alias", level=0)

# an alias shares the data of the field it aliases
fields.get("test_flags_alias", level=0).set_val(-7)
assert fields.get("test_flags", level=0).min(0) == -7
assert fields.get("test_flags", level=0).max(1) == -7

# erase an integer field
fields.ialloc_init(
    name="test_tmp",
    level=0,
    ba=ba,
    dm=dm,
    ncomp=1,
    ngrow=amr.IntVect(0),
    initial_value=3,
    redistribute=True,
    redistribute_on_remake=True,
)
assert fields.get("test_tmp", level=0).max(0) == 3
fields.erase("test_tmp", level=0)
assert not fields.has("test_tmp", level=0)
