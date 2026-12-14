#!/usr/bin/env python3

import argparse
import os

import numpy as np
import yt


def check_restart(filename, tolerance=1e-12):
    """
    Compare output data generated from initial run with output data generated after restart.

    Parameters
    ----------
    filename : str
        Name of the plotfile containing the output data generated after restart.
    tolerance : float, optional (default = 1e-12)
        Relative error between restart and original data must be smaller than tolerance.
    """
    # Load output data generated after restart
    ds_restart = yt.load(filename)

    # yt 4.0+ has rounding issues with our domain data:
    # RuntimeError: yt attempted to read outside the boundaries
    # of a non-periodic domain along dimension 0.
    if "force_periodicity" in dir(ds_restart):
        ds_restart.force_periodicity()

    ad_restart = ds_restart.covering_grid(
        level=0,
        left_edge=ds_restart.domain_left_edge,
        dims=ds_restart.domain_dimensions,
    )

    # Load output data generated from initial run
    benchmark = os.path.join(os.getcwd().replace("_restart", ""), filename)
    ds_benchmark = yt.load(benchmark)

    # yt 4.0+ has rounding issues with our domain data:
    # RuntimeError: yt attempted to read outside the boundaries
    # of a non-periodic domain along dimension 0.
    if "force_periodicity" in dir(ds_benchmark):
        ds_benchmark.force_periodicity()

    ad_benchmark = ds_benchmark.covering_grid(
        level=0,
        left_edge=ds_benchmark.domain_left_edge,
        dims=ds_benchmark.domain_dimensions,
    )

    # Separate grid fields from particle fields. Particle fields use the
    # species name as field type; yt's particle unions (e.g. "all", "nbody")
    # duplicate them. A species can be listed without any particle data.
    # (field_list builds the index, which also defines the unions.)
    field_list = ds_benchmark.field_list
    species_types = set(ds_benchmark.particle_types_raw)
    union_types = set(getattr(ds_benchmark, "particle_unions", {})) | {"all"}
    particle_species = {ftype for ftype, _ in field_list if ftype in species_types}
    grid_fields = [
        field for field in field_list if field[0] not in species_types | union_types
    ]

    print(f"\ntolerance = {tolerance}")
    print()

    # Compare grid fields directly (order is deterministic)
    for field in grid_fields:
        dr = ad_restart[field].squeeze().v
        db = ad_benchmark[field].squeeze().v
        error = np.amax(np.abs(dr - db))
        if np.amax(np.abs(db)) != 0.0:
            error /= np.amax(np.abs(db))
        print(f"field: {field}; error = {error}")
        assert error < tolerance

    # Compare particle fields sorted by (particle_cpu, particle_id), since
    # Redistribute() after checkpoint-restart may reorder particles across
    # tiles/ranks. The (cpu, id) pair is the unique particle key in AMReX.
    for species in sorted(particle_species):
        species_fields = [f for f in field_list if f[0] == species]

        id_r = np.atleast_1d(ad_restart[(species, "particle_id")].squeeze().v)
        id_b = np.atleast_1d(ad_benchmark[(species, "particle_id")].squeeze().v)
        cpu_r = np.atleast_1d(ad_restart[(species, "particle_cpu")].squeeze().v)
        cpu_b = np.atleast_1d(ad_benchmark[(species, "particle_cpu")].squeeze().v)

        sort_r = np.lexsort((id_r, cpu_r))
        sort_b = np.lexsort((id_b, cpu_b))

        # Both runs must hold the same particles before attributes are compared
        assert id_r.size == id_b.size, (
            f"{species}: {id_r.size} particles after restart, {id_b.size} in the original run"
        )
        assert np.array_equal(id_r[sort_r], id_b[sort_b]) and np.array_equal(
            cpu_r[sort_r], cpu_b[sort_b]
        ), f"{species}: particle (cpu, id) sets differ between restart and original run"
        if id_b.size == 0:
            print(f"species: {species}; no particles")
            continue

        for field in species_fields:
            if field[1] in ("particle_id", "particle_cpu"):
                continue
            dr = np.atleast_1d(ad_restart[field].squeeze().v)[sort_r]
            db = np.atleast_1d(ad_benchmark[field].squeeze().v)[sort_b]
            error = np.amax(np.abs(dr - db))
            if np.amax(np.abs(db)) != 0.0:
                error /= np.amax(np.abs(db))
            print(f"field: {field}; error = {error}")
            assert error < tolerance
    print()


if __name__ == "__main__":
    # define parser
    parser = argparse.ArgumentParser()

    # add arguments: output file path
    parser.add_argument(
        "--path",
        help="path to output file",
        type=str,
        required=True,
    )

    # add arguments: relative tolerance
    # On GPUs, atomic additions in the deposition make the restarted and the
    # original run differ at round-off level.
    compute_backend = os.getenv("WARPX_COMPUTE", "").upper()
    default_tolerance = 1e-8 if compute_backend in {"CUDA", "HIP", "SYCL"} else 1e-12
    parser.add_argument(
        "--rtol",
        help="relative tolerance between restart and original",
        type=float,
        required=False,
        default=default_tolerance,
    )

    # parse arguments
    args = parser.parse_args()

    # compare restart results against original results
    check_restart(filename=args.path, tolerance=args.rtol)
