/* Copyright 2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of WarpX.
 *
 * Authors: David Grote, Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_SOL_H_
#define WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_SOL_H_

#include "CurrentSheetProfile_K.H"
#include "LatticeElementBase.H"
#include "SolenoidExpansion_K.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

/**
 * \brief A solenoid with the fringe fields of a cylindrical current sheet
 *
 * This is the model of the function addnewsolenoid by D. P. Grote in Warp,
 * https://bitbucket.org/berkeleylab/warp/src/19c22cfe887dcbbf1c6ade459109e04b13baeb06/scripts/lattice/solenoid.py
 * A. Friedman et al., https://doi.org/10.1109/TPS.2014.2308546
 */
struct Sol
    : LatticeElementBase
{
    /* The largest supported number of non-linear terms */
    static constexpr int max_nonlinear_terms = 3;

    /* The magnetic field on the axis in the center of the solenoid, in T */
    amrex::ParticleReal m_bscale = 0;
    /* The radius of the current sheet, which is as long as the element, in m */
    amrex::ParticleReal m_coil_radius = 0;
    /* The length of the fringe field on each side of the element, in m */
    amrex::ParticleReal m_fringe_length = 0;
    /* The number of non-linear terms in the expansion in the radius */
    int m_nonlinear_terms = 1;

    /**
     * \brief Read in the element
     *
     * @param[in] pp_element The ParmParse instance to read in the data
     * @param[inout] z_location The current z location in the lattice, moved to the end of the element
     */
    void
    ReadInputs (amrex::ParmParse const & pp_element, amrex::ParticleReal & z_location);

    /** \brief The start of the field in z, including the fringe field */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::ParticleReal field_start () const { return m_zs - m_fringe_length; }

    /** \brief The end of the field in z, including the fringe field */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::ParticleReal field_end () const { return m_ze + m_fringe_length; }

    /**
     * \brief Fetch the field of the element at the given location
     *
     * The field changes smoothly along z and is small at the ends of the fringe fields,
     * so there is no residence correction as for the hard-edged elements.
     * It is zero at and outside of the coil radius, where the expansion does not converge.
     *
     * @param[in] x, y, z the particle position in the lab frame
     * @param[out] Bx, By, Bz the fetched field in the lab frame
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void get_field (const amrex::ParticleReal x,
                    const amrex::ParticleReal y,
                    const amrex::ParticleReal z,
                    amrex::ParticleReal& Bx,
                    amrex::ParticleReal& By,
                    amrex::ParticleReal& Bz) const
    {
        using namespace amrex::literals;

        if (z < field_start() || z > field_end() || x*x + y*y >= m_coil_radius*m_coil_radius) {
            Bx = 0._prt;
            By = 0._prt;
            Bz = 0._prt;
            return;
        }

        constexpr unsigned int max_values = 2*(max_nonlinear_terms + 1);
        amrex::ParticleReal const z_center = 0.5_prt*(m_zs + m_ze);
        auto const B_axis = current_sheet_profile<max_values>(
            z - z_center, m_ze - m_zs, m_coil_radius, 2*(m_nonlinear_terms + 1));
        solenoid_expansion(B_axis, m_nonlinear_terms, x, y, Bx, By, Bz);

        Bx *= m_bscale;
        By *= m_bscale;
        Bz *= m_bscale;
    }
};

#endif // WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_SOL_H_
