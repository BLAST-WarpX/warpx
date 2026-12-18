/* Copyright 2022 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_HARDEDGEDPLASMALENS_H_
#define WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_HARDEDGEDPLASMALENS_H_

#include "LatticeElementBase.H"
#include "HardEdged_K.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

/**
 * \brief A hard-edged plasma lens, an axially uniform, radius dependent radial force
 * within the z extent of the element and zero outside
 */
struct HardEdgedPlasmaLens
    : LatticeElementBase
{
    /* The electric field gradient, in V/m^2 */
    amrex::ParticleReal m_dEdx = 0;
    /* The magnetic field gradient, in T/m */
    amrex::ParticleReal m_dBdx = 0;

    /**
     * \brief Read in the element
     *
     * @param[in] pp_element The ParmParse instance to read in the data
     * @param[inout] z_location The current z location in the lattice, moved to the end of the element
     */
    void
    ReadInputs (amrex::ParmParse const & pp_element, amrex::ParticleReal & z_location);

    /**
     * \brief Fetch the field of the element at the given location
     *
     * @param[in] x, y the particle position in the lab frame
     * @param[in] z_start, z_end the particle z position in the lab frame at the start and end of the momentum push
     * @param[out] Ex, Ey, Bx, By the fetched field in the lab frame
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void get_field (const amrex::ParticleReal x,
                    const amrex::ParticleReal y,
                    const amrex::ParticleReal z_start,
                    const amrex::ParticleReal z_end,
                    amrex::ParticleReal& Ex,
                    amrex::ParticleReal& Ey,
                    amrex::ParticleReal& Bx,
                    amrex::ParticleReal& By) const
    {
        // Calculate the residence correction, the fraction of the time step that the particle
        // spends inside the hard edged element.
        amrex::ParticleReal const frac = hard_edged_fraction(z_start, z_end, m_zs, m_ze);

        const amrex::ParticleReal dEdx = frac*m_dEdx;
        const amrex::ParticleReal dBdx = frac*m_dBdx;

        Ex = +x*dEdx;
        Ey = +y*dEdx;
        Bx = +y*dBdx;
        By = -x*dBdx;
    }
};

#endif // WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_HARDEDGEDPLASMALENS_H_
