/* Copyright 2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of WarpX.
 *
 * Authors: David Grote, Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_SOLENOIDEXPANSION_K_H_
#define WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_SOLENOIDEXPANSION_K_H_

#include <AMReX_Array.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

/**
 * \brief The static, axisymmetric magnetic field that belongs to a given field on the axis
 *
 * This is the expansion in the radius that follows from div(B) = curl(B) = 0:
 *   Bz = B - B'' r^2/4 + B'''' r^4/64 - ...
 *   Br = -B' r/2 + B''' r^3/16 - ...
 *
 * @param[in] B the field Bz on the axis and its derivatives in z, at least 2*(nonlinear_terms + 1) values
 * @param[in] nonlinear_terms the number of terms after the linear one, in both Bz and Br
 * @param[in] x, y the position relative to the axis
 * @param[out] Bx, By, Bz the field
 */
template <unsigned int N>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void solenoid_expansion (amrex::GpuArray<amrex::ParticleReal, N> const & B,
                         int const nonlinear_terms,
                         amrex::ParticleReal const x,
                         amrex::ParticleReal const y,
                         amrex::ParticleReal & Bx,
                         amrex::ParticleReal & By,
                         amrex::ParticleReal & Bz)
{
    using namespace amrex::literals;

    amrex::ParticleReal const r2_over_4 = 0.25_prt*(x*x + y*y);

    amrex::ParticleReal Br_over_r = 0._prt;
    Bz = 0._prt;
    amrex::ParticleReal coefficient = 1._prt; // (-r^2/4)^k / (k!)^2
    for (int k = 0; k <= nonlinear_terms; ++k) {
        auto const k1 = static_cast<amrex::ParticleReal>(k + 1);
        Bz += coefficient*B[2*k];
        Br_over_r -= 0.5_prt*coefficient*B[2*k+1]/k1;
        coefficient *= -r2_over_4/(k1*k1);
    }
    Bx = x*Br_over_r;
    By = y*Br_over_r;
}

#endif // WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_SOLENOIDEXPANSION_K_H_
