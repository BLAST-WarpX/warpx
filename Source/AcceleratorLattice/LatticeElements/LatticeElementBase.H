/* Copyright 2022 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_LATTICEELEMENTBASE_H_
#define WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_LATTICEELEMENTBASE_H_

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

/**
 * \brief The data that all lattice element types have: the extent of the element in z
 *
 * The element types derive from this and add their own parameters. All element types
 * must stay trivially copyable, since they are copied to the device.
 */
struct LatticeElementBase
{
    /* The start and end of the element in z, in the lab frame, in meters.
     * They set the location of the next element and do not include fringe fields. */
    amrex::ParticleReal m_zs = 0;
    amrex::ParticleReal m_ze = 0;

    /**
     * \brief Read in the length of the element and place it at z_location
     *
     * @param[in] pp_element The ParmParse instance to read in the data
     * @param[inout] z_location The current z location in the lattice, moved to the end of the element
     */
    void
    ReadInputs (amrex::ParmParse const & pp_element, amrex::ParticleReal & z_location);

    /** \brief The start of the field in z. Elements with fringe fields define their own. */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::ParticleReal field_start () const { return m_zs; }

    /** \brief The end of the field in z. Elements with fringe fields define their own. */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::ParticleReal field_end () const { return m_ze; }
};

#endif // WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_LATTICEELEMENTBASE_H_
