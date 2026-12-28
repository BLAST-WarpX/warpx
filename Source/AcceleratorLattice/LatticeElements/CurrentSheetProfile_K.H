/* Copyright 2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of WarpX.
 *
 * Authors: David Grote, Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_CURRENTSHEETPROFILE_K_H_
#define WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_CURRENTSHEETPROFILE_K_H_

#include <AMReX_Array.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>

/**
 * \brief The magnetic field Bz on the axis of a cylindrical current sheet and its derivatives in z
 *
 * Bz(z) = norm * [ (z + length/2)/sqrt((z + length/2)^2 + radius^2) - (z - length/2)/sqrt((z - length/2)^2 + radius^2) ]
 * where norm is such that Bz(0) = 1.
 *
 * @tparam N the size of the returned array
 * @param[in] z the position relative to the center of the current sheet
 * @param[in] length, radius the length and radius of the current sheet
 * @param[in] nvalues the number of values to calculate, 2 <= nvalues <= N
 * @return Bz and its first nvalues-1 derivatives
 */
template <unsigned int N>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::ParticleReal, N>
current_sheet_profile (amrex::ParticleReal const z,
                       amrex::ParticleReal const length,
                       amrex::ParticleReal const radius,
                       int const nvalues)
{
    using namespace amrex::literals;

    amrex::ParticleReal const radius2 = radius*radius;
    amrex::ParticleReal const norm = 0.5_prt*std::sqrt(1._prt + 4._prt*radius2/(length*length));

    amrex::GpuArray<amrex::ParticleReal, N> B{};

    // Add up the contributions from the start and the end of the current sheet
    for (int side = -1; side <= 1; side += 2) {
        amrex::ParticleReal const s = z - static_cast<amrex::ParticleReal>(side)*0.5_prt*length;
        amrex::ParticleReal const weight = -static_cast<amrex::ParticleReal>(side)*norm;
        amrex::ParticleReal const inv_d2 = 1._prt/(s*s + radius2);
        amrex::ParticleReal const inv_d = std::sqrt(inv_d2);

        B[0] += weight*s*inv_d;

        // The derivatives of s/sqrt(s^2 + radius^2) follow from the recurrence relation
        // of the Gegenbauer polynomials with index 3/2
        amrex::ParticleReal previous = 0._prt;
        amrex::ParticleReal derivative = radius2*inv_d*inv_d2;
        B[1] += weight*derivative;
        for (int n = 1; n < nvalues - 1; ++n) {
            amrex::ParticleReal const next = -inv_d2*(
                static_cast<amrex::ParticleReal>(2*n + 1)*s*derivative
                + static_cast<amrex::ParticleReal>(n*n - 1)*previous);
            previous = derivative;
            derivative = next;
            B[n+1] += weight*derivative;
        }
    }

    return B;
}

#endif // WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_CURRENTSHEETPROFILE_K_H_
