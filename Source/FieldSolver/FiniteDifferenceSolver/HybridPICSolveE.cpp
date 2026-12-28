/* Copyright 2023-2024 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Roelof Groenewald (TAE Technologies)
 *          S. Eric Clark (Helion Energy)
 *          Prabhat Kumar (Helion Energy)
 *
 * License: BSD-3-Clause-LBNL
 */

#include "FiniteDifferenceSolver.H"

#include "EmbeddedBoundary/Enabled.H"
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
#   include "FiniteDifferenceAlgorithms/CylindricalYeeAlgorithm.H"
#elif defined(WARPX_DIM_RSPHERE)
#   include "FiniteDifferenceAlgorithms/SphericalYeeAlgorithm.H"
#else
#   include "FiniteDifferenceAlgorithms/CartesianYeeAlgorithm.H"
#   include "FiniteDifferenceAlgorithms/CartesianNodalAlgorithm.H"
#endif
#include "HybridPICModel/HybridPICAzimuthalFT.H"
#include "HybridPICModel/HybridPICModel.H"
#include "Utils/TextMsg.H"
#include "WarpX.H"

#include <ablastr/coarsen/sample.H>

using namespace amrex;
using warpx::fields::FieldType;

#if !defined(WARPX_DIM_RZ) && !defined(WARPX_DIM_RCYLINDER) && !defined(WARPX_DIM_RSPHERE)
namespace
{
    /** Endpoint-min nodal decision density for vacuum_seam_switch_mode =
     *  "node": the minimum nodal rho over the staggered component's edge
     *  endpoints (the same nodes the legacy edge average reads).
     *  Vacuum-favoring: the unguarded Hall branch runs only where every
     *  endpoint is above the floor. */
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real NodalSwitchRho (
        amrex::Array4<amrex::Real const> const& rho,
        amrex::GpuArray<int,3> const& stag,
        int i, int j, int k)
    {
        const int ni = (stag[0] == 0) ? 2 : 1;
        const int nj = (stag[1] == 0) ? 2 : 1;
        const int nk = (stag[2] == 0) ? 2 : 1;
        amrex::Real r = rho(i, j, k);
        for (int kk = 0; kk < nk; ++kk) {
        for (int jj = 0; jj < nj; ++jj) {
        for (int ii = 0; ii < ni; ++ii) {
            r = amrex::min(r, rho(i+ii, j+jj, k+kk));
        }}}
        return r;
    }

    /** Adjacent-cell decision density for vacuum_seam_switch_mode = "cell":
     *  the minimum over the component's adjacent cells of the node-averaged
     *  rho -- one piecewise-constant-per-cell decision for all three E
     *  components, reflection- and C4-equivariant, vacuum-favoring like
     *  "node". */
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real CellSwitchRho (
        amrex::Array4<amrex::Real const> const& rho,
        amrex::GpuArray<int,3> const& stag,
        int i, int j, int k)
    {
        using namespace amrex::literals;
        int off_lo[3] = {0, 0, 0};
        int span[3] = {1, 1, 1};
        int const ic[3] = {i, j, k};
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            off_lo[d] = (stag[d] == 1) ? -1 : 0;
            span[d] = 2;
        }
        // Running minimum over the adjacent cells: max() is the identity
        // element for min (no cell average can exceed it), not an overflow
        // guard. The outer loops visit every cell that touches this E
        // component (two per direction where the component is nodal, one
        // where it is cell-centered); the inner loops form each cell's
        // node-averaged rho (sum/cnt, cnt = 2^AMREX_SPACEDIM); the result is
        // the minimum of those cell averages -- vacuum-favoring.
        amrex::Real rho_cell_min = std::numeric_limits<amrex::Real>::max();
        for (int ok = off_lo[2]; ok <= 0; ++ok) {
        for (int oj = off_lo[1]; oj <= 0; ++oj) {
        for (int oi = off_lo[0]; oi <= 0; ++oi) {
            amrex::Real sum = 0.0_rt;
            int cnt = 0;
            for (int kk = 0; kk < span[2]; ++kk) {
            for (int jj = 0; jj < span[1]; ++jj) {
            for (int ii = 0; ii < span[0]; ++ii) {
                sum += rho(ic[0]+oi+ii, ic[1]+oj+jj, ic[2]+ok+kk);
                cnt += 1;
            }}}
            rho_cell_min = amrex::min(rho_cell_min, sum/static_cast<amrex::Real>(cnt));
        }}}
        return rho_cell_min;
    }
}
#endif

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
namespace
{
    /** One azimuthal mode m >= 1 of a field, as its (cos, sin) coefficients. */
    struct ModePair { amrex::Real re, im; };

    /** The transverse vector Laplacian of the current, for one azimuthal mode
     *  m >= 1, in the form grad(div J) - curl(curl J) on the RZ Yee grid.
     *  J_r sits at (cell r, node z), J_theta at (node r, node z) and J_z at
     *  (node r, cell z), like E. div J is evaluated at the nodes, curl J at the
     *  positions of B, and the result at the positions of E_r and E_theta, so
     *  no component is interpolated to the position of another. The operator is
     *  then self-adjoint and negative semi-definite in the cylindrical volume
     *  measure, so the hyper-resistive term only dissipates. On the axis, div J
     *  of a mode m >= 1 vanishes (a scalar), and the guard cells below the axis
     *  are not read. */
    struct MultimodeVectorLaplacian
    {
        amrex::Array4<amrex::Real const> Jr, Jt, Jz;
        amrex::Real rmin, dr, dz;
        bool domain_has_axis;

        /** d/dtheta of mode m: (cos, sin) -> (m sin, -m cos) */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        static ModePair Dtheta (ModePair f, int m) noexcept
        {
            return {static_cast<amrex::Real>(m)*f.im, -static_cast<amrex::Real>(m)*f.re};
        }

        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        static ModePair Get (amrex::Array4<amrex::Real const> const& F, int i, int j, int m) noexcept
        {
            return {F(i, j, 0, 2*m - 1), F(i, j, 0, 2*m)};
        }

        /** div J at the node (i, j) */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        ModePair Div (int i, int j, int m) const noexcept
        {
            if (domain_has_axis && i == 0) { return {0._rt, 0._rt}; }
            amrex::Real const r_node = rmin + i*dr;
            amrex::Real const rc_hi = r_node + 0.5_rt*dr;
            amrex::Real const rc_lo = r_node - 0.5_rt*dr;
            ModePair const jr_hi = Get(Jr, i, j, m), jr_lo = Get(Jr, i-1, j, m);
            ModePair const dt = Dtheta(Get(Jt, i, j, m), m);
            ModePair const jz_hi = Get(Jz, i, j, m), jz_lo = Get(Jz, i, j-1, m);
            return {(rc_hi*jr_hi.re - rc_lo*jr_lo.re)/(r_node*dr) + dt.re/r_node + (jz_hi.re - jz_lo.re)/dz,
                    (rc_hi*jr_hi.im - rc_lo*jr_lo.im)/(r_node*dr) + dt.im/r_node + (jz_hi.im - jz_lo.im)/dz};
        }

        /** (curl J)_z at (cell r, node z), the position of B_z */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        ModePair CurlZ (int i, int j, int m) const noexcept
        {
            amrex::Real const rn_lo = rmin + i*dr;
            amrex::Real const rn_hi = rn_lo + dr;
            amrex::Real const rc = rn_lo + 0.5_rt*dr;
            ModePair const jt_hi = Get(Jt, i+1, j, m), jt_lo = Get(Jt, i, j, m);
            ModePair const dt = Dtheta(Get(Jr, i, j, m), m);
            return {(rn_hi*jt_hi.re - rn_lo*jt_lo.re)/(rc*dr) - dt.re/rc,
                    (rn_hi*jt_hi.im - rn_lo*jt_lo.im)/(rc*dr) - dt.im/rc};
        }

        /** (curl J)_theta at (cell r, cell z), the position of B_theta */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        ModePair CurlT (int i, int j, int m) const noexcept
        {
            ModePair const jr_hi = Get(Jr, i, j+1, m), jr_lo = Get(Jr, i, j, m);
            ModePair const jz_hi = Get(Jz, i+1, j, m), jz_lo = Get(Jz, i, j, m);
            return {(jr_hi.re - jr_lo.re)/dz - (jz_hi.re - jz_lo.re)/dr,
                    (jr_hi.im - jr_lo.im)/dz - (jz_hi.im - jz_lo.im)/dr};
        }

        /** (curl J)_r at (node r, cell z), the position of B_r; off the axis only */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        ModePair CurlR (int i, int j, int m) const noexcept
        {
            amrex::Real const r_node = rmin + i*dr;
            ModePair const dt = Dtheta(Get(Jz, i, j, m), m);
            ModePair const jt_hi = Get(Jt, i, j+1, m), jt_lo = Get(Jt, i, j, m);
            return {dt.re/r_node - (jt_hi.re - jt_lo.re)/dz,
                    dt.im/r_node - (jt_hi.im - jt_lo.im)/dz};
        }

        /** (lap J)_r at (cell r i+1/2, node z j) */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        ModePair LapR (int i, int j, int m) const noexcept
        {
            amrex::Real const rc = rmin + (i + 0.5_rt)*dr;
            ModePair const div_hi = Div(i+1, j, m), div_lo = Div(i, j, m);
            ModePair const dt = Dtheta(CurlZ(i, j, m), m);
            ModePair const ct_hi = CurlT(i, j, m), ct_lo = CurlT(i, j-1, m);
            return {(div_hi.re - div_lo.re)/dr - dt.re/rc + (ct_hi.re - ct_lo.re)/dz,
                    (div_hi.im - div_lo.im)/dr - dt.im/rc + (ct_hi.im - ct_lo.im)/dz};
        }

        /** (lap J)_theta at the node (i, j), off the axis */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        ModePair LapT (int i, int j, int m) const noexcept
        {
            amrex::Real const r_node = rmin + i*dr;
            ModePair const dt = Dtheta(Div(i, j, m), m);
            ModePair const cr_hi = CurlR(i, j, m), cr_lo = CurlR(i, j-1, m);
            ModePair const cz_hi = CurlZ(i, j, m), cz_lo = CurlZ(i-1, j, m);
            return {dt.re/r_node - (cr_hi.re - cr_lo.re)/dz + (cz_hi.re - cz_lo.re)/dr,
                    dt.im/r_node - (cr_hi.im - cr_lo.im)/dz + (cz_hi.im - cz_lo.im)/dr};
        }
    };
}
#endif

void FiniteDifferenceSolver::CalculateCurrentAmpere (
    ablastr::fields::VectorField & Jfield,
    ablastr::fields::VectorField const& Bfield,
    [[maybe_unused]]std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev )
{
    // Select algorithm (The choice of algorithm is a runtime option,
    // but we compile code for each algorithm, using templates)
    if (m_fdtd_algo == ElectromagneticSolverAlgo::HybridPIC) {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
        CalculateCurrentAmpereCylindrical <CylindricalYeeAlgorithm> (
            Jfield, Bfield, eb_update_E, lev
        );

#elif defined(WARPX_DIM_RSPHERE)
        amrex::ignore_unused(Bfield, lev);
        CalculateCurrentAmpereSpherical <SphericalYeeAlgorithm> (
            Jfield
        );

#else
    if (WarpX::grid_type == GridType::Staggered)
    {
        CalculateCurrentAmpereCartesian <CartesianYeeAlgorithm> (
            Jfield, Bfield, eb_update_E, lev
        );
    } else {
        CalculateCurrentAmpereCartesian <CartesianNodalAlgorithm> (
            Jfield, Bfield, eb_update_E, lev
        );
    }

#endif
    } else {
        amrex::Abort(Utils::TextMsg::Err(
            "CalculateCurrentAmpere: Unknown algorithm choice."));
    }
}

// /**
//   * \brief Calculate total current from Ampere's law without displacement
//   * current i.e. J = 1/mu_0 curl x B.
//   *
//   * \param[out] Jfield  vector of total current MultiFabs at a given level
//   * \param[in] Bfield   vector of magnetic field MultiFabs at a given level
//   * \param[in] eb_update_E specifies where the plasma current should be calculated.
//   * \param[in] lev refinement level
//   */
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
template<typename T_Algo>
void FiniteDifferenceSolver::CalculateCurrentAmpereCylindrical (
    ablastr::fields::VectorField& Jfield,
    ablastr::fields::VectorField const& Bfield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev
)
{
    // for the profiler
    amrex::LayoutData<amrex::Real>* cost = WarpX::getCosts(lev);

    // Loop through the grids, and over the tiles within each grid
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Jfield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        Real wt = static_cast<Real>(amrex::second());

        // Extract field data for this grid/tile
        Array4<Real> const& Jr = Jfield[0]->array(mfi);
        Array4<Real> const& Jtheta = Jfield[1]->array(mfi);
        Array4<Real> const& Jz = Jfield[2]->array(mfi);
        Array4<Real> const& Br = Bfield[0]->array(mfi);
        Array4<Real> const& Btheta = Bfield[1]->array(mfi);
        Array4<Real> const& Bz = Bfield[2]->array(mfi);

        // Extract structures indicating where the fields
        // should be updated, given the position of the embedded boundaries.
        // The plasma current is stored at the same locations as the E-field,
        // therefore the `eb_update_E` multifab also appropriately specifies
        // where the plasma current should be calculated.
        amrex::Array4<int> update_Jr_arr, update_Jtheta_arr, update_Jz_arr;
        if (EB::enabled()) {
            update_Jr_arr = eb_update_E[0]->array(mfi);
            update_Jtheta_arr = eb_update_E[1]->array(mfi);
            update_Jz_arr = eb_update_E[2]->array(mfi);
        }

        // Extract stencil coefficients
        Real const * const AMREX_RESTRICT coefs_r = m_stencil_coefs_r.dataPtr();
        int const n_coefs_r = static_cast<int>(m_stencil_coefs_r.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        int const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        // Extract cylindrical specific parameters
        Real const dr = m_dr;
        int const nmodes = m_nmodes;
        Real const rmin = m_rmin;

        // Extract tileboxes for which to loop with 1 guard cell included
        Box const& tjr  = mfi.tilebox(Jfield[0]->ixType().toIntVect(), IntVect(1));
        Box const& tjtheta  = mfi.tilebox(Jfield[1]->ixType().toIntVect(), IntVect(1));
        Box const& tjz  = mfi.tilebox(Jfield[2]->ixType().toIntVect(), IntVect(1));

        Real const one_over_mu0 = 1._rt / PhysConst::mu0;

        // Calculate the total current, using Ampere's law, on the same grid
        // as the E-field
        amrex::ParallelFor(tjr, tjtheta, tjz,

            // Jr calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Jr_arr && update_Jr_arr(i, j, 0) == 0) { return; }

                // Mode m=0
                Jr(i, j, 0, 0) = one_over_mu0 * (
                    - T_Algo::DownwardDz(Btheta, coefs_z, n_coefs_z, i, j, 0, 0)
                );

                // Higher-order modes
                // r on cell-centered point (Jr is cell-centered in r)
                Real const r = rmin + (i + 0.5_rt)*dr;
                for (int m=1; m<nmodes; m++) {
                    Jr(i, j, 0, 2*m-1) = one_over_mu0 * (
                        - T_Algo::DownwardDz(Btheta, coefs_z, n_coefs_z, i, j, 0, 2*m-1)
                        + m * Bz(i, j, 0, 2*m  ) / r
                    );  // Real part
                    Jr(i, j, 0, 2*m  ) = one_over_mu0 * (
                        - T_Algo::DownwardDz(Btheta, coefs_z, n_coefs_z, i, j, 0, 2*m  )
                        - m * Bz(i, j, 0, 2*m-1) / r
                    ); // Imaginary part
                }
            },

            // Jtheta calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Jtheta_arr && update_Jtheta_arr(i, j, 0) == 0) { return; }

                // r on a nodal point (Jtheta is nodal in r)
                Real const r = rmin + i*dr;
                // Off-axis, regular curl
                if (r > 0.5_rt*dr) {
                    // Mode m=0
                    Jtheta(i, j, 0, 0) = one_over_mu0 * (
                        - T_Algo::DownwardDr(Bz, coefs_r, n_coefs_r, i, j, 0, 0)
                        + T_Algo::DownwardDz(Br, coefs_z, n_coefs_z, i, j, 0, 0)
                    );

                    // Higher-order modes
                    for (int m=1 ; m<nmodes ; m++) { // Higher-order modes
                        Jtheta(i, j, 0, 2*m-1) = one_over_mu0 * (
                            - T_Algo::DownwardDr(Bz, coefs_r, n_coefs_r, i, j, 0, 2*m-1)
                            + T_Algo::DownwardDz(Br, coefs_z, n_coefs_z, i, j, 0, 2*m-1)
                        ); // Real part
                        Jtheta(i, j, 0, 2*m  ) = one_over_mu0 * (
                            - T_Algo::DownwardDr(Bz, coefs_r, n_coefs_r, i, j, 0, 2*m  )
                            + T_Algo::DownwardDz(Br, coefs_z, n_coefs_z, i, j, 0, 2*m  )
                        ); // Imaginary part
                    }
                // r==0: on-axis corrections
                } else {
                    // Ensure that Jtheta remains 0 on axis (except for m=1,
                    // which is set from Jr after this loop)
                    // Mode m=0
                    Jtheta(i, j, 0, 0) = 0.;
                    // Higher-order modes
                    for (int m=2; m<nmodes; m++) {
                        Jtheta(i, j, 0, 2*m-1) = 0.;
                        Jtheta(i, j, 0, 2*m  ) = 0.;
                    }
                }
            },

            // Jz calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Jz_arr && update_Jz_arr(i, j, 0) == 0) { return; }

                // r on a nodal point (Jz is nodal in r)
                Real const r = rmin + i*dr;
                // Off-axis, regular curl
                if (r > 0.5_rt*dr) {
                    // Mode m=0
                    Jz(i, j, 0, 0) = one_over_mu0 * (
                       T_Algo::DownwardDrr_over_r(Btheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 0)
                    );
                    // Higher-order modes
                    for (int m=1 ; m<nmodes ; m++) {
                        Jz(i, j, 0, 2*m-1) = one_over_mu0 * (
                            - m * Br(i, j, 0, 2*m  ) / r
                            + T_Algo::DownwardDrr_over_r(Btheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 2*m-1)
                        ); // Real part
                        Jz(i, j, 0, 2*m  ) = one_over_mu0 * (
                            m * Br(i, j, 0, 2*m-1) / r
                            + T_Algo::DownwardDrr_over_r(Btheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 2*m  )
                        ); // Imaginary part
                    }
                // r==0: on-axis corrections
                } else {
                    // For m==0, Btheta is linear in r, for small r
                    // Therefore, the formula below regularizes the singularity
                    Jz(i, j, 0, 0) = one_over_mu0 * 4 * Btheta(i, j, 0, 0) / dr;
                    // Ensure that Jz remains 0 for higher-order modes
                    for (int m=1; m<nmodes; m++) {
                        Jz(i, j, 0, 2*m-1) = 0.;
                        Jz(i, j, 0, 2*m  ) = 0.;
                    }
                }
            }
        );

        // On the axis, Jtheta for m=1 is set from Jr, with the same logic as
        // in the E-field update of the fully electromagnetic FDTD case. This
        // reads Jr, so it runs after the loop above has finished writing Jr
        // on this tile.
        if (nmodes > 1 && tjtheta.smallEnd(0) <= 0) {
            Box tjtheta_axis = tjtheta;
            tjtheta_axis.setBig(0, 0);
            amrex::ParallelFor(tjtheta_axis, [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Jtheta_arr && update_Jtheta_arr(i, j, 0) == 0) { return; }

                // r on a nodal point (Jtheta is nodal in r)
                Real const r = rmin + i*dr;
                if (r > 0.5_rt*dr) { return; }

                Jtheta(i, j, 0, 1) =  Jr(i, j, 0, 2);
                Jtheta(i, j, 0, 2) = -Jr(i, j, 0, 1);
            });
        }

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }
}

#elif defined(WARPX_DIM_RSPHERE)
template<typename T_Algo>
void FiniteDifferenceSolver::CalculateCurrentAmpereSpherical (
    ablastr::fields::VectorField& Jfield)
{
    Jfield[0]->setVal(0._rt);
    Jfield[1]->setVal(0._rt);
    Jfield[2]->setVal(0._rt);
}

#else

template<typename T_Algo>
void FiniteDifferenceSolver::CalculateCurrentAmpereCartesian (
    ablastr::fields::VectorField& Jfield,
    ablastr::fields::VectorField const& Bfield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev
)
{
    // for the profiler
    amrex::LayoutData<amrex::Real>* cost = WarpX::getCosts(lev);

    // Loop through the grids, and over the tiles within each grid
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Jfield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
        }
        auto wt = static_cast<amrex::Real>(amrex::second());

        // Extract field data for this grid/tile
        Array4<Real> const &Jx = Jfield[0]->array(mfi);
        Array4<Real> const &Jy = Jfield[1]->array(mfi);
        Array4<Real> const &Jz = Jfield[2]->array(mfi);
        Array4<Real const> const &Bx = Bfield[0]->const_array(mfi);
        Array4<Real const> const &By = Bfield[1]->const_array(mfi);
        Array4<Real const> const &Bz = Bfield[2]->const_array(mfi);

        // Extract structures indicating where the fields
        // should be updated, given the position of the embedded boundaries.
        // The plasma current is stored at the same locations as the E-field,
        // therefore the `eb_update_E` multifab also appropriately specifies
        // where the plasma current should be calculated.
        amrex::Array4<int> update_Jx_arr, update_Jy_arr, update_Jz_arr;
        if (EB::enabled()) {
            update_Jx_arr = eb_update_E[0]->array(mfi);
            update_Jy_arr = eb_update_E[1]->array(mfi);
            update_Jz_arr = eb_update_E[2]->array(mfi);
        }

        // Extract stencil coefficients
        Real const * const AMREX_RESTRICT coefs_x = m_stencil_coefs_x.dataPtr();
        auto const n_coefs_x = static_cast<int>(m_stencil_coefs_x.size());
        Real const * const AMREX_RESTRICT coefs_y = m_stencil_coefs_y.dataPtr();
        auto const n_coefs_y = static_cast<int>(m_stencil_coefs_y.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        auto const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        // Extract tileboxes for which to loop with 1 guard cell included
        Box const& tjx = mfi.tilebox(Jfield[0]->ixType().toIntVect(), IntVect(1));
        Box const& tjy = mfi.tilebox(Jfield[1]->ixType().toIntVect(), IntVect(1));
        Box const& tjz = mfi.tilebox(Jfield[2]->ixType().toIntVect(), IntVect(1));

        Real const one_over_mu0 = 1._rt / PhysConst::mu0;

        // Calculate the total current, using Ampere's law, on the same grid
        // as the E-field
        amrex::ParallelFor(tjx, tjy, tjz,

            // Jx calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int k){

                // Skip field update in the embedded boundaries
                if (update_Jx_arr && update_Jx_arr(i, j, k) == 0) { return; }

                Jx(i, j, k) = one_over_mu0 * (
                    - T_Algo::DownwardDz(By, coefs_z, n_coefs_z, i, j, k)
                    + T_Algo::DownwardDy(Bz, coefs_y, n_coefs_y, i, j, k)
                );
            },

            // Jy calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int k){

                // Skip field update in the embedded boundaries
                if (update_Jy_arr && update_Jy_arr(i, j, k) == 0) { return; }

                Jy(i, j, k) = one_over_mu0 * (
                    - T_Algo::DownwardDx(Bz, coefs_x, n_coefs_x, i, j, k)
                    + T_Algo::DownwardDz(Bx, coefs_z, n_coefs_z, i, j, k)
                );
            },

            // Jz calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int k){

                // Skip field update in the embedded boundaries
                if (update_Jz_arr && update_Jz_arr(i, j, k) == 0) { return; }

                Jz(i, j, k) = one_over_mu0 * (
                    - T_Algo::DownwardDy(Bx, coefs_y, n_coefs_y, i, j, k)
                    + T_Algo::DownwardDx(By, coefs_x, n_coefs_x, i, j, k)
                );
            }
        );

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }
}
#endif


void FiniteDifferenceSolver::HybridPICSolveE (
    ablastr::fields::VectorField const& Efield,
    ablastr::fields::VectorField& Jfield,
    ablastr::fields::VectorField const& Jifield,
    ablastr::fields::VectorField const& Bfield,
    amrex::MultiFab const& rhofield,
    amrex::MultiFab const& Pefield,
    [[maybe_unused]]std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev, HybridPICModel const* hybrid_model,
    const bool solve_for_Faraday)
{
    // Select algorithm (The choice of algorithm is a runtime option,
    // but we compile code for each algorithm, using templates)
    if (m_fdtd_algo == ElectromagneticSolverAlgo::HybridPIC) {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)

        if (m_nmodes > 1) {
            HybridPICSolveECylindricalMultiMode <CylindricalYeeAlgorithm> (
                Efield, Jfield, Jifield, Bfield, rhofield, Pefield,
                eb_update_E, lev, hybrid_model, solve_for_Faraday
            );
        } else {
            HybridPICSolveECylindrical <CylindricalYeeAlgorithm> (
                Efield, Jfield, Jifield, Bfield, rhofield, Pefield,
                eb_update_E, lev, hybrid_model, solve_for_Faraday
            );
        }

#elif defined(WARPX_DIM_RSPHERE)

        HybridPICSolveESpherical <SphericalYeeAlgorithm> (
            Efield, Jfield, Jifield, Bfield, rhofield, Pefield,
            lev, hybrid_model, solve_for_Faraday
        );

#else
    if (WarpX::grid_type == GridType::Staggered)
    {
        HybridPICSolveECartesian <CartesianYeeAlgorithm> (
            Efield, Jfield, Jifield, Bfield, rhofield, Pefield,
            eb_update_E, lev, hybrid_model, solve_for_Faraday
        );
    } else {
        HybridPICSolveECartesian <CartesianNodalAlgorithm> (
            Efield, Jfield, Jifield, Bfield, rhofield, Pefield,
            eb_update_E, lev, hybrid_model, solve_for_Faraday
        );
    }
#endif
    } else {
        amrex::Abort(Utils::TextMsg::Err(
            "HybridSolveE: The hybrid-PIC electromagnetic solver algorithm must be used"));
    }
}

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
template<typename T_Algo>
void FiniteDifferenceSolver::HybridPICSolveECylindrical (
    ablastr::fields::VectorField const& Efield,
    ablastr::fields::VectorField const& Jfield,
    ablastr::fields::VectorField const& Jifield,
    ablastr::fields::VectorField const& Bfield,
    amrex::MultiFab const& rhofield,
    amrex::MultiFab const& Pefield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev, HybridPICModel const* hybrid_model,
    const bool solve_for_Faraday )
{
    // Both steps below do not currently support m > 0 and should be
    // modified if such support wants to be added
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        (m_nmodes == 1),
        "Ohm's law solver only support m = 0 azimuthal mode at present.");

    // for the profiler
    amrex::LayoutData<amrex::Real>* cost = WarpX::getCosts(lev);

    using namespace ablastr::coarsen::sample;

    // get hybrid model parameters
    const auto eta = hybrid_model->m_eta;
    const auto eta_h = hybrid_model->m_eta_h;
    const auto rho_floor = hybrid_model->m_n_floor * PhysConst::q_e;
    const auto resistivity_has_J_dependence = hybrid_model->m_resistivity_has_J_dependence;
    const auto hyper_resistivity_has_B_dependence = hybrid_model->m_hyper_resistivity_has_B_dependence;
    const bool include_hyper_resistivity_term = hybrid_model->m_include_hyper_resistivity_term;

    // With the resistive-drag collision active, the resistive terms belong
    // in every E-solve, including the one that builds the particle-push
    // field: the drag (-R_s on each species) and the resistive E
    // (+(rho_s/rho) Sum_t R_t via the Lorentz force) are the two halves of
    // the electron-ion friction, and only their sum conserves momentum.
    // Without the drag they are excluded from the push field, which is
    // exactly equivalent for a global eta (the two halves cancel per
    // species, pointwise). The hyper-resistive term is numerical dissipation
    // with no drag back-reaction and stays in the Faraday solves only.
    const bool include_resistivity =
        solve_for_Faraday || hybrid_model->m_has_resistive_drag;

    // The electron pressure term is curl-free, and is therefore left out of
    // the Faraday solves, only when P_e is a function of n_e alone (the
    // algebraic closure). With the electron energy equation its curl is a
    // grad(n_e) x grad(T_e) source of B.
    const bool include_grad_pe =
        !solve_for_Faraday || hybrid_model->m_solve_electron_energy_equation;

    const bool include_external_fields = hybrid_model->m_add_external_fields;

    const bool holmstrom_vacuum_region = hybrid_model->m_holmstrom_vacuum_region;

    auto & warpx = WarpX::GetInstance();
    const amrex::Real t_new = warpx.gett_new(lev);
    ablastr::fields::VectorField Bfield_external, Efield_external;
    if (include_external_fields) {
        Bfield_external = warpx.m_fields.get_alldirs(FieldType::hybrid_B_fp_external, 0); // lev=0
        Efield_external = warpx.m_fields.get_alldirs(FieldType::hybrid_E_fp_external, 0); // lev=0
    }

    // Index type required for interpolating fields from their respective
    // staggering to the Ex, Ey, Ez locations
    amrex::GpuArray<int, 3> const& Er_stag = hybrid_model->Ex_IndexType;
    amrex::GpuArray<int, 3> const& Etheta_stag = hybrid_model->Ey_IndexType;
    amrex::GpuArray<int, 3> const& Ez_stag = hybrid_model->Ez_IndexType;
    amrex::GpuArray<int, 3> const& Jr_stag = hybrid_model->Jx_IndexType;
    amrex::GpuArray<int, 3> const& Jtheta_stag = hybrid_model->Jy_IndexType;
    amrex::GpuArray<int, 3> const& Jz_stag = hybrid_model->Jz_IndexType;
    amrex::GpuArray<int, 3> const& Br_stag = hybrid_model->Bx_IndexType;
    amrex::GpuArray<int, 3> const& Btheta_stag = hybrid_model->By_IndexType;
    amrex::GpuArray<int, 3> const& Bz_stag = hybrid_model->Bz_IndexType;

    // Parameters for `interp` that maps from Yee to nodal mesh and back
    amrex::GpuArray<int, 3> const& nodal = {1, 1, 1};
    // The "coarsening is just 1 i.e. no coarsening"
    amrex::GpuArray<int, 3> const& coarsen = {1, 1, 1};

    // The E-field calculation is done in 2 steps:
    // 1) The J x B term is calculated on a nodal mesh in order to ensure
    //    energy conservation.
    // 2) The nodal E-field values are averaged onto the Yee grid and the
    //    electron pressure & resistivity terms are added (these terms are
    //    naturally located on the Yee grid).

    // Create a temporary multifab to hold the nodal E-field values
    // Note the multifab has 3 values for Ex, Ey and Ez which we can do here
    // since all three components will be calculated on the same grid.
    // Also note that enE_nodal_mf does not need to have any guard cells since
    // these values will be interpolated to the Yee mesh which is contained
    // by the nodal mesh.
    auto const& ba = convert(rhofield.boxArray(), IntVect::TheNodeVector());
    MultiFab enE_nodal_mf(ba, rhofield.DistributionMap(), 3, IntVect::TheZeroVector());

    // Per-species resistive friction added to Ohm's-law E alongside
    // +eta_global J, as the frozen ion-drift remainder plus the lagged
    // coefficient times the live plasma current (see
    // HybridPICModel::ComputeResistiveOverlay, which fills the registered
    // hybrid_eta_overlay_fp / hybrid_eta_overlay_coef_fp fields read here).
    // The fields are not allocated when no per-species parser is registered.
    const bool has_eta_overlay = hybrid_model->m_has_per_species_eta;
    ablastr::fields::VectorField eta_overlay_mf = {nullptr, nullptr, nullptr};
    ablastr::fields::VectorField eta_coef_mf = {nullptr, nullptr, nullptr};
    if (has_eta_overlay) {
        eta_overlay_mf = warpx.m_fields.get_alldirs("hybrid_eta_overlay_fp", lev);
        eta_coef_mf = warpx.m_fields.get_alldirs("hybrid_eta_overlay_coef_fp", lev);
    }

    // Loop through the grids, and over the tiles within each grid for the
    // initial, nodal calculation of E
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(enE_nodal_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        Real wt = static_cast<Real>(amrex::second());

        Array4<Real> const& enE_nodal = enE_nodal_mf.array(mfi);
        Array4<Real const> const& Jr = Jfield[0]->const_array(mfi);
        Array4<Real const> const& Jtheta = Jfield[1]->const_array(mfi);
        Array4<Real const> const& Jz = Jfield[2]->const_array(mfi);
        Array4<Real const> const& Jir = Jifield[0]->const_array(mfi);
        Array4<Real const> const& Jit = Jifield[1]->const_array(mfi);
        Array4<Real const> const& Jiz = Jifield[2]->const_array(mfi);
        Array4<Real const> const& Br = Bfield[0]->const_array(mfi);
        Array4<Real const> const& Btheta = Bfield[1]->const_array(mfi);
        Array4<Real const> const& Bz = Bfield[2]->const_array(mfi);

        Array4<Real> Br_ext, Btheta_ext, Bz_ext;
        if (include_external_fields) {
            Br_ext = Bfield_external[0]->array(mfi);
            Btheta_ext = Bfield_external[1]->array(mfi);
            Bz_ext = Bfield_external[2]->array(mfi);
        }

        // Extract cylindrical specific parameters
        Real const dr = m_dr;
        Real const rmin = m_rmin;

        // Loop over the cells and update the nodal E field
        amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

            // interpolate the total current and the ion current to a nodal grid

            // J_r is cell-centered in r. Its two neighbors of this node are
            // averaged with their radius as weight. Below, the r component of
            // (J - J_i) x B is averaged back from the nodes to the cell
            // centers with weights 1/2. Under the volume weight r, these two
            // averages are transposes of each other, so with uniform
            // density the J x B part of the nodal E does no work on J.
            // On the axis J_r (m = 0) vanishes by symmetry.
            Real const r_node = rmin + i*dr;
            Real jr_interp = 0._rt;
            Real jir_interp = 0._rt;
            if (r_node > 0.5_rt*dr) {
                jr_interp = T_Algo::DownwardRadiusWeightedAverage(Jr, r_node, dr, i, j, 0, 0);
                jir_interp = T_Algo::DownwardRadiusWeightedAverage(Jir, r_node, dr, i, j, 0, 0);
            }
            auto const jtheta_interp = Interp(Jtheta, Jtheta_stag, nodal, coarsen, i, j, 0, 0);
            auto const jz_interp = Interp(Jz, Jz_stag, nodal, coarsen, i, j, 0, 0);
            auto const jit_interp = Interp(Jit, Jtheta_stag, nodal, coarsen, i, j, 0, 0);
            auto const jiz_interp = Interp(Jiz, Jz_stag, nodal, coarsen, i, j, 0, 0);

            // interpolate the B field to a nodal grid
            auto Br_interp = Interp(Br, Br_stag, nodal, coarsen, i, j, 0, 0);
            auto Btheta_interp = Interp(Btheta, Btheta_stag, nodal, coarsen, i, j, 0, 0);
            auto Bz_interp = Interp(Bz, Bz_stag, nodal, coarsen, i, j, 0, 0);

            if (include_external_fields) {
                Br_interp += Interp(Br_ext, Br_stag, nodal, coarsen, i, j, 0, 0);
                Btheta_interp += Interp(Btheta_ext, Btheta_stag, nodal, coarsen, i, j, 0, 0);
                Bz_interp += Interp(Bz_ext, Bz_stag, nodal, coarsen, i, j, 0, 0);
            }

            // calculate enE = (J - Ji) x B
            enE_nodal(i, j, 0, 0) = (
                (jtheta_interp - jit_interp) * Bz_interp
                - (jz_interp - jiz_interp) * Btheta_interp
            );
            enE_nodal(i, j, 0, 1) = (
                (jz_interp - jiz_interp) * Br_interp
                - (jr_interp - jir_interp) * Bz_interp
            );
            enE_nodal(i, j, 0, 2) = (
                (jr_interp - jir_interp) * Btheta_interp
                - (jtheta_interp - jit_interp) * Br_interp
            );
        });

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }

    // Loop through the grids, and over the tiles within each grid again
    // for the Yee grid calculation of the E field
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Efield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        Real wt = static_cast<Real>(amrex::second());

        // Extract field data for this grid/tile
        Array4<Real> const& Er = Efield[0]->array(mfi);
        Array4<Real> const& Etheta = Efield[1]->array(mfi);
        Array4<Real> const& Ez = Efield[2]->array(mfi);
        Array4<Real const> const& Jr = Jfield[0]->const_array(mfi);
        Array4<Real const> const& Jtheta = Jfield[1]->const_array(mfi);
        Array4<Real const> const& Jz = Jfield[2]->const_array(mfi);
        Array4<Real const> const& enE = enE_nodal_mf.const_array(mfi);
        Array4<Real const> const& rho = rhofield.const_array(mfi);
        Array4<Real const> const& Pe = Pefield.const_array(mfi);
        Array4<Real> const& Br = Bfield[0]->array(mfi);
        Array4<Real> const& Btheta = Bfield[1]->array(mfi);
        Array4<Real> const& Bz = Bfield[2]->array(mfi);
        // Default-constructed (never indexed) unless has_eta_overlay.
        Array4<Real const> eta_overlay_r, eta_overlay_t, eta_overlay_z;
        Array4<Real const> eta_coef_r, eta_coef_t, eta_coef_z;
        if (has_eta_overlay) {
            eta_overlay_r = eta_overlay_mf[0]->const_array(mfi);
            eta_overlay_t = eta_overlay_mf[1]->const_array(mfi);
            eta_overlay_z = eta_overlay_mf[2]->const_array(mfi);
            eta_coef_r = eta_coef_mf[0]->const_array(mfi);
            eta_coef_t = eta_coef_mf[1]->const_array(mfi);
            eta_coef_z = eta_coef_mf[2]->const_array(mfi);
        }

        // Extract structures indicating where the fields
        // should be updated, given the position of the embedded boundaries
        amrex::Array4<int> update_Er_arr, update_Etheta_arr, update_Ez_arr;
        if (EB::enabled()) {
            update_Er_arr = eb_update_E[0]->array(mfi);
            update_Etheta_arr = eb_update_E[1]->array(mfi);
            update_Ez_arr = eb_update_E[2]->array(mfi);
        }

        Array4<Real> Er_ext, Etheta_ext, Ez_ext;
        if (include_external_fields) {
            Er_ext = Efield_external[0]->array(mfi);
            Etheta_ext = Efield_external[1]->array(mfi);
            Ez_ext = Efield_external[2]->array(mfi);
        }

        // Extract stencil coefficients
        Real const * const AMREX_RESTRICT coefs_r = m_stencil_coefs_r.dataPtr();
        int const n_coefs_r = static_cast<int>(m_stencil_coefs_r.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        int const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        // Extract cylindrical specific parameters
        Real const dr = m_dr;
        Real const rmin = m_rmin;

        Box const& ter  = mfi.tilebox(Efield[0]->ixType().toIntVect());
        Box const& tet  = mfi.tilebox(Efield[1]->ixType().toIntVect());
        Box const& tez  = mfi.tilebox(Efield[2]->ixType().toIntVect());

        // Loop over the cells and update the E field
        amrex::ParallelFor(ter, tet, tez,

            // Er calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Er_arr && update_Er_arr(i, j, 0) == 0) { return; }

                // Interpolate to get the appropriate charge density in space
                const Real rho_val = Interp(rho, nodal, Er_stag, coarsen, i, j, 0, 0);

                if (rho_val < rho_floor && holmstrom_vacuum_region) {
                    Er(i, j, 0) = 0._rt;
                } else {
                    // Get the gradient of the electron pressure; see include_grad_pe above
                    const Real grad_Pe = include_grad_pe ?
                        T_Algo::UpwardDr(Pe, coefs_r, n_coefs_r, i, j, 0, 0)
                        : 0._rt;

                    // interpolate the nodal neE values to the Yee grid
                    const auto enE_r = Interp(enE, nodal, Er_stag, coarsen, i, j, 0, 0);

                    // safety condition since we divide by rho
                    const auto rho_val_limited = std::max(rho_val, rho_floor);

                    Er(i, j, 0) = (enE_r - grad_Pe) / rho_val_limited;
                }

                // Resistive terms; see include_resistivity above.
                if (include_resistivity) {
                    Real jtot_val = 0._rt;
                    if (resistivity_has_J_dependence) {
                        // Interpolate current to appropriate staggering to match E field
                        const Real jr_val = Jr(i, j, 0);
                        const Real jtheta_val = Interp(Jtheta, Jtheta_stag, Er_stag, coarsen, i, j, 0, 0);
                        const Real jz_val = Interp(Jz, Jz_stag, Er_stag, coarsen, i, j, 0, 0);
                        jtot_val = std::sqrt(jr_val*jr_val + jtheta_val*jtheta_val + jz_val*jz_val);
                    }

                    Er(i, j, 0) += eta(rho_val, jtot_val, t_new) * Jr(i, j, 0);
                    // Per-species resistive friction (Phys. Plasmas 31, 012902 (2024)):
                    // frozen ion-drift remainder plus the lagged coefficient
                    // times the live plasma current.
                    if (has_eta_overlay) {
                        Er(i, j, 0) += eta_overlay_r(i, j, 0)
                                       + eta_coef_r(i, j, 0) * Jr(i, j, 0);
                    }

                    if (include_hyper_resistivity_term && solve_for_Faraday) {

                        // Interpolate B field to appropriate staggering to match E field
                        Real btot_val = 0._rt;
                        if (hyper_resistivity_has_B_dependence) {
                            const Real br_val = Interp(Br, Br_stag, Er_stag, coarsen, i, j, 0, 0);
                            const Real bt_val = Interp(Btheta, Btheta_stag, Er_stag, coarsen, i, j, 0, 0);
                            const Real bz_val = Interp(Bz, Bz_stag, Er_stag, coarsen, i, j, 0, 0);
                            btot_val = std::sqrt(br_val*br_val + bt_val*bt_val + bz_val*bz_val);
                        }

                        // r on cell-centered point (Jr is cell-centered in r)
                        const Real r = rmin + (i + 0.5_rt)*dr;
                        auto nabla2Jr = T_Algo::Dr_rDr_over_r(Jr, r, dr, coefs_r, n_coefs_r, i, j, 0, 0)
                            + T_Algo::Dzz(Jr, coefs_z, n_coefs_z, i, j, 0, 0) - Jr(i, j, 0)/(r*r);

                        Er(i, j, 0) -= eta_h(rho_val, btot_val) * nabla2Jr;
                    }
                }

                if (include_external_fields && (rho_val >= rho_floor)) {
                    Er(i, j, 0) -= Er_ext(i, j, 0);
                }
            },

            // Etheta calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Etheta_arr && update_Etheta_arr(i, j, 0) == 0) { return; }

                // r on a nodal grid (Etheta is nodal in r)
                Real const r = rmin + i*dr;
                // Mode m=0: // Ensure that Etheta remains 0 on axis
                if (r < 0.5_rt*dr) {
                    Etheta(i, j, 0, 0) = 0.;
                    return;
                }

                // Interpolate to get the appropriate charge density in space
                const Real rho_val = Interp(rho, nodal, Etheta_stag, coarsen, i, j, 0, 0);

                if (rho_val < rho_floor && holmstrom_vacuum_region) {
                    Etheta(i, j, 0) = 0._rt;
                } else {
                    // Get the gradient of the electron pressure
                    // -> d/dt = 0 for m = 0
                    const auto grad_Pe = 0.0_rt;

                    // interpolate the nodal neE values to the Yee grid
                    const auto enE_t = Interp(enE, nodal, Etheta_stag, coarsen, i, j, 0, 1);

                    // safety condition since we divide by rho
                    const auto rho_val_limited = std::max(rho_val, rho_floor);

                    Etheta(i, j, 0) = (enE_t - grad_Pe) / rho_val_limited;
                }

                // Resistive terms; see include_resistivity above.
                if (include_resistivity) {
                    Real jtot_val = 0._rt;
                    if(resistivity_has_J_dependence) {
                        // Interpolate current to appropriate staggering to match E field
                        const Real jr_val = Interp(Jr, Jr_stag, Etheta_stag, coarsen, i, j, 0, 0);
                        const Real jtheta_val = Jtheta(i, j, 0);
                        const Real jz_val = Interp(Jz, Jz_stag, Etheta_stag, coarsen, i, j, 0, 0);
                        jtot_val = std::sqrt(jr_val*jr_val + jtheta_val*jtheta_val + jz_val*jz_val);
                    }

                    Etheta(i, j, 0) += eta(rho_val, jtot_val, t_new) * Jtheta(i, j, 0);
                    if (has_eta_overlay) {
                        Etheta(i, j, 0) += eta_overlay_t(i, j, 0)
                                           + eta_coef_t(i, j, 0) * Jtheta(i, j, 0);
                    }

                    if (include_hyper_resistivity_term && solve_for_Faraday) {

                        // Interpolate B field to appropriate staggering to match E field
                        Real btot_val = 0._rt;
                        if (hyper_resistivity_has_B_dependence) {
                            const Real br_val = Interp(Br, Br_stag, Etheta_stag, coarsen, i, j, 0, 0);
                            const Real bt_val = Interp(Btheta, Btheta_stag, Etheta_stag, coarsen, i, j, 0, 0);
                            const Real bz_val = Interp(Bz, Bz_stag, Etheta_stag, coarsen, i, j, 0, 0);
                            btot_val = std::sqrt(br_val*br_val + bt_val*bt_val + bz_val*bz_val);
                        }

                        // Special handling of the hyper-resistivity term on axis to avoid division by zero
                        // and ensure that Etheta remains 0 on axis for m=0 mode
                        auto nabla2Jtheta = 0.0_rt;
                        if (r > 0.0_rt) {
                            nabla2Jtheta = T_Algo::Dr_rDr_over_r(Jtheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 0)
                                + T_Algo::Dzz(Jtheta, coefs_z, n_coefs_z, i, j, 0, 0) - Jtheta(i, j, 0)/(r*r);
                        }

                        Etheta(i, j, 0) -= eta_h(rho_val, btot_val) * nabla2Jtheta;
                    }
                }

                if (include_external_fields && (rho_val >= rho_floor)) {
                    Etheta(i, j, 0) -= Etheta_ext(i, j, 0);
                }
            },

            // Ez calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Ez_arr && update_Ez_arr(i, j, 0) == 0) { return; }

                // Interpolate to get the appropriate charge density in space
                const Real rho_val = Interp(rho, nodal, Ez_stag, coarsen, i, j, 0, 0);

                if (rho_val < rho_floor && holmstrom_vacuum_region) {
                    Ez(i, j, 0) = 0._rt;
                } else {
                    // Get the gradient of the electron pressure; see include_grad_pe above
                    const Real grad_Pe = include_grad_pe ?
                        T_Algo::UpwardDz(Pe, coefs_z, n_coefs_z, i, j, 0, 0)
                        : 0._rt;

                    // interpolate the nodal neE values to the Yee grid
                    const auto enE_z = Interp(enE, nodal, Ez_stag, coarsen, i, j, 0, 2);

                    // safety condition since we divide by rho
                    const auto rho_val_limited = std::max(rho_val, rho_floor);

                    Ez(i, j, 0) = (enE_z - grad_Pe) / rho_val_limited;
                }

                // Resistive terms; see include_resistivity above.
                if (include_resistivity) {
                    Real jtot_val = 0._rt;
                    if (resistivity_has_J_dependence) {
                        // Interpolate current to appropriate staggering to match E field
                        const Real jr_val = Interp(Jr, Jr_stag, Ez_stag, coarsen, i, j, 0, 0);
                        const Real jtheta_val = Interp(Jtheta, Jtheta_stag, Ez_stag, coarsen, i, j, 0, 0);
                        const Real jz_val = Jz(i, j, 0);
                        jtot_val = std::sqrt(jr_val*jr_val + jtheta_val*jtheta_val + jz_val*jz_val);
                    }

                    Ez(i, j, 0) += eta(rho_val, jtot_val, t_new) * Jz(i, j, 0);
                    if (has_eta_overlay) {
                        Ez(i, j, 0) += eta_overlay_z(i, j, 0)
                                       + eta_coef_z(i, j, 0) * Jz(i, j, 0);
                    }

                    if (include_hyper_resistivity_term && solve_for_Faraday) {

                        // Interpolate B field to appropriate staggering to match E field
                        Real btot_val = 0._rt;
                        if (hyper_resistivity_has_B_dependence) {
                            const Real br_val = Interp(Br, Br_stag, Ez_stag, coarsen, i, j, 0, 0);
                            const Real bt_val = Interp(Btheta, Btheta_stag, Ez_stag, coarsen, i, j, 0, 0);
                            const Real bz_val = Interp(Bz, Bz_stag, Ez_stag, coarsen, i, j, 0, 0);
                            btot_val = std::sqrt(br_val*br_val + bt_val*bt_val + bz_val*bz_val);
                        }

                        // r on nodal point (Jz is nodal in r)
                        const Real r = rmin + i*dr;

                        auto nabla2Jz = T_Algo::Dzz(Jz, coefs_z, n_coefs_z, i, j, 0, 0);
                        if (r > 0.5_rt*dr) {
                            nabla2Jz += T_Algo::Dr_rDr_over_r(Jz, r, dr, coefs_r, n_coefs_r, i, j, 0, 0);
                        } else {
                            // On the axis, (1/r) d/dr (r dJz/dr) is the flux of dJz/dr
                            // through the cylinder of radius dr/2 around the axis,
                            // divided by the area of its cross section:
                            // 2 pi (dr/2) [Jz(dr) - Jz(0)]/dr / (pi dr^2/4).
                            // This is the same on-axis rule as for the curl in Ampere's law,
                            // and it does not read the guard cell below the axis.
                            nabla2Jz += 4._rt*(Jz(i+1, j, 0) - Jz(i, j, 0))/(dr*dr);
                        }

                        Ez(i, j, 0) -= eta_h(rho_val, btot_val) * nabla2Jz;
                    }
                }

                if (include_external_fields && (rho_val >= rho_floor)) {
                    Ez(i, j, 0) -= Ez_ext(i, j, 0);
                }
            }
        );

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }
}

template<typename T_Algo>
void FiniteDifferenceSolver::HybridPICSolveECylindricalMultiMode (
    ablastr::fields::VectorField const& Efield,
    ablastr::fields::VectorField const& Jfield,
    ablastr::fields::VectorField const& Jifield,
    ablastr::fields::VectorField const& Bfield,
    amrex::MultiFab const& rhofield,
    amrex::MultiFab const& Pefield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev, HybridPICModel const* hybrid_model,
    const bool solve_for_Faraday )
{
    // Ohm's law for n_rz_azimuthal_modes > 1. The structure follows
    // HybridPICSolveECylindrical (nodal (J - J_i) x B, then the Yee-grid E),
    // but every product, the division by rho and the resistivity parsers are
    // evaluated on n_theta azimuthal samples: the modal inputs are transformed
    // to the samples, combined pointwise, and transformed back to the modes.
    // Linear operators (derivatives, Laplacians, stagger interpolation) act
    // on each mode directly. Unsupported options are rejected in
    // HybridPICModel::InitData.

    const int nmodes = m_nmodes;
    const int ncomps = 2 * nmodes - 1;
    const int n_theta = HybridPICAzimuthalNTheta(nmodes);
    const AzimuthalFTTable az_tab(nmodes);

    // for the profiler
    amrex::LayoutData<amrex::Real>* cost = WarpX::getCosts(lev);

    using namespace ablastr::coarsen::sample;

    // get hybrid model parameters
    const auto eta = hybrid_model->m_eta;
    const auto eta_h = hybrid_model->m_eta_h;
    const auto rho_floor = hybrid_model->m_n_floor * PhysConst::q_e;
    const auto resistivity_has_J_dependence = hybrid_model->m_resistivity_has_J_dependence;
    const bool include_hyper_resistivity_term = hybrid_model->m_include_hyper_resistivity_term;
    const bool holmstrom_vacuum_region = hybrid_model->m_holmstrom_vacuum_region;

    // Same term selection as HybridPICSolveECylindrical (the energy equation
    // and the resistive drag are not available in multimode).
    const bool include_resistivity = solve_for_Faraday;
    const bool include_grad_pe = !solve_for_Faraday;

    auto const& warpx = WarpX::GetInstance();
    const amrex::Real t_new = warpx.gett_new(lev);

    amrex::GpuArray<int, 3> const& Er_stag     = hybrid_model->Ex_IndexType;
    amrex::GpuArray<int, 3> const& Etheta_stag = hybrid_model->Ey_IndexType;
    amrex::GpuArray<int, 3> const& Ez_stag     = hybrid_model->Ez_IndexType;
    amrex::GpuArray<int, 3> const& Jr_stag     = hybrid_model->Jx_IndexType;
    amrex::GpuArray<int, 3> const& Jtheta_stag = hybrid_model->Jy_IndexType;
    amrex::GpuArray<int, 3> const& Jz_stag     = hybrid_model->Jz_IndexType;
    amrex::GpuArray<int, 3> const& Br_stag     = hybrid_model->Bx_IndexType;
    amrex::GpuArray<int, 3> const& Btheta_stag = hybrid_model->By_IndexType;
    amrex::GpuArray<int, 3> const& Bz_stag     = hybrid_model->Bz_IndexType;

    amrex::GpuArray<int, 3> const& nodal   = {1, 1, 1};
    amrex::GpuArray<int, 3> const& coarsen = {1, 1, 1};

    // The axis conditions apply only when the domain starts at r = 0.
    Real const dr = m_dr;
    Real const rmin = m_rmin;
    const bool domain_has_axis = (rmin == 0._rt);

    // Nodal (J - J_i) x B:
    // component d*ncomps + c holds direction d (r, theta, z), mode component c.
    auto const& ba = convert(rhofield.boxArray(), IntVect::TheNodeVector());
    MultiFab enE_nodal_mf(ba, rhofield.DistributionMap(), 3 * ncomps, IntVect::TheZeroVector());

    // Pass 1: nodal Hall numerator
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(enE_nodal_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        Real wt = static_cast<Real>(amrex::second());

        Array4<Real> const& enE_nodal = enE_nodal_mf.array(mfi);
        Array4<Real const> const& Jr = Jfield[0]->const_array(mfi);
        Array4<Real const> const& Jtheta = Jfield[1]->const_array(mfi);
        Array4<Real const> const& Jz = Jfield[2]->const_array(mfi);
        Array4<Real const> const& Jir = Jifield[0]->const_array(mfi);
        Array4<Real const> const& Jit = Jifield[1]->const_array(mfi);
        Array4<Real const> const& Jiz = Jifield[2]->const_array(mfi);
        Array4<Real const> const& Br = Bfield[0]->const_array(mfi);
        Array4<Real const> const& Btheta = Bfield[1]->const_array(mfi);
        Array4<Real const> const& Bz = Bfield[2]->const_array(mfi);

        amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

            constexpr int NM = 2*MAX_PSEUDO_SPECTRAL_NMODES;
            constexpr int NT = MAX_PSEUDO_SPECTRAL_NTHETA;
            const bool on_axis = domain_has_axis && (i == 0);

            // J_r is cell-centered in r: its two neighbors of this node, at
            // r -/+ dr/2, are averaged with weights proportional to their
            // radius, as in HybridPICSolveECylindrical. This makes the average
            // the adjoint, in the cylindrical volume measure, of the
            // node-to-cell average that Pass 2 applies to the r component of
            // the Hall term, so that with uniform density the Hall term does
            // no work on the current.
            // On the axis the weights are singular and the value follows from
            // the parity of the mode across r = 0, without reading the guard
            // cells below the axis: J_r,m(-dr/2) = (-1)^(m+1) J_r,m(dr/2).
            const Real r_node = rmin + i*dr;

            Real Br_m[NM]{}, Bt_m[NM]{}, Bz_m[NM]{};
            Real dJr_m[NM]{}, dJt_m[NM]{}, dJz_m[NM]{};
            for (int c = 0; c < ncomps; ++c) {
                Br_m[c] = Interp(Br, Br_stag, nodal, coarsen, i, j, 0, c);
                Bt_m[c] = Interp(Btheta, Btheta_stag, nodal, coarsen, i, j, 0, c);
                Bz_m[c] = Interp(Bz, Bz_stag, nodal, coarsen, i, j, 0, c);
                // J - J_i is linear in the modes
                if (on_axis) {
                    const int m = (c + 1) / 2;
                    dJr_m[c] = (m % 2 == 1) ? Jr(i, j, 0, c) - Jir(i, j, 0, c) : 0._rt;
                } else {
                    dJr_m[c] = T_Algo::DownwardRadiusWeightedAverage(Jr, r_node, dr, i, j, 0, c)
                             - T_Algo::DownwardRadiusWeightedAverage(Jir, r_node, dr, i, j, 0, c);
                }
                dJt_m[c] = Interp(Jtheta, Jtheta_stag, nodal, coarsen, i, j, 0, c)
                         - Interp(Jit, Jtheta_stag, nodal, coarsen, i, j, 0, c);
                dJz_m[c] = Interp(Jz, Jz_stag, nodal, coarsen, i, j, 0, c)
                         - Interp(Jiz, Jz_stag, nodal, coarsen, i, j, 0, c);
            }

            if (on_axis) {
                apply_axis_bc_vector_rt(nmodes, Br_m, Bt_m);
                apply_axis_bc_vector_rt(nmodes, dJr_m, dJt_m);
                apply_axis_bc_scalar(nmodes, Bz_m);
                apply_axis_bc_scalar(nmodes, dJz_m);
            }

            Real Br_th[NT]{}, Bt_th[NT]{}, Bz_th[NT]{}, dJr_th[NT]{}, dJt_th[NT]{}, dJz_th[NT]{};
            inverse_az_ft(az_tab, Br_m, Br_th);
            inverse_az_ft(az_tab, Bt_m, Bt_th);
            inverse_az_ft(az_tab, Bz_m, Bz_th);
            inverse_az_ft(az_tab, dJr_m, dJr_th);
            inverse_az_ft(az_tab, dJt_m, dJt_th);
            inverse_az_ft(az_tab, dJz_m, dJz_th);

            Real er_th[NT]{}, et_th[NT]{}, ez_th[NT]{};
            for (int t = 0; t < n_theta; ++t) {
                er_th[t] = dJt_th[t] * Bz_th[t] - dJz_th[t] * Bt_th[t];
                et_th[t] = dJz_th[t] * Br_th[t] - dJr_th[t] * Bz_th[t];
                ez_th[t] = dJr_th[t] * Bt_th[t] - dJt_th[t] * Br_th[t];
            }

            Real out_m[NM]{};
            forward_az_ft(az_tab, er_th, out_m);
            for (int c = 0; c < ncomps; ++c) { enE_nodal(i, j, 0, c) = out_m[c]; }
            forward_az_ft(az_tab, et_th, out_m);
            for (int c = 0; c < ncomps; ++c) { enE_nodal(i, j, 0, ncomps + c) = out_m[c]; }
            forward_az_ft(az_tab, ez_th, out_m);
            for (int c = 0; c < ncomps; ++c) { enE_nodal(i, j, 0, 2*ncomps + c) = out_m[c]; }
        });

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }

    // Pass 2: E on the Yee grid
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Efield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        Real wt = static_cast<Real>(amrex::second());

        Array4<Real> const& Er = Efield[0]->array(mfi);
        Array4<Real> const& Etheta = Efield[1]->array(mfi);
        Array4<Real> const& Ez = Efield[2]->array(mfi);
        Array4<Real const> const& Jr = Jfield[0]->const_array(mfi);
        Array4<Real const> const& Jtheta = Jfield[1]->const_array(mfi);
        Array4<Real const> const& Jz = Jfield[2]->const_array(mfi);
        Array4<Real const> const& enE = enE_nodal_mf.const_array(mfi);
        Array4<Real const> const& rho = rhofield.const_array(mfi);
        Array4<Real const> const& Pe = Pefield.const_array(mfi);

        amrex::Array4<int> update_Er_arr, update_Etheta_arr, update_Ez_arr;
        if (EB::enabled()) {
            update_Er_arr = eb_update_E[0]->array(mfi);
            update_Etheta_arr = eb_update_E[1]->array(mfi);
            update_Ez_arr = eb_update_E[2]->array(mfi);
        }

        Real const * const AMREX_RESTRICT coefs_r = m_stencil_coefs_r.dataPtr();
        int const n_coefs_r = static_cast<int>(m_stencil_coefs_r.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        int const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        Box const& ter = mfi.tilebox(Efield[0]->ixType().toIntVect());
        Box const& tet = mfi.tilebox(Efield[1]->ixType().toIntVect());
        Box const& tez = mfi.tilebox(Efield[2]->ixType().toIntVect());

        // m >= 1 modes of the transverse vector Laplacian of J
        MultimodeVectorLaplacian const vec_lap{Jr, Jtheta, Jz, rmin, dr, 1._rt/m_h_stencil_coefs_z[0], domain_has_axis};

        // Pointwise E on the azimuthal samples, shared by the three components:
        //   E = (enE - grad Pe) / rho                (Hall + pressure)
        // plus eta J - eta_h nabla^2 J in the Faraday solves.
        auto const pointwise_E = [=] AMREX_GPU_DEVICE (
            Real const* enE_th, Real const* gP_th, Real const* rho_th,
            Real const* Jr_th, Real const* Jt_th, Real const* Jz_th,
            Real const* Jc_th, Real const* lapJ_th, Real* E_th)
        {
            for (int t = 0; t < n_theta; ++t) {
                if (rho_th[t] < rho_floor && holmstrom_vacuum_region) {
                    E_th[t] = 0._rt;
                } else {
                    const Real inv_rho = 1._rt / std::max(rho_th[t], rho_floor);
                    const Real grad_Pe = include_grad_pe ? gP_th[t] : 0._rt;
                    E_th[t] = (enE_th[t] - grad_Pe) * inv_rho;
                }
                if (include_resistivity) {
                    Real jtot = 0._rt;
                    if (resistivity_has_J_dependence) {
                        jtot = std::sqrt(Jr_th[t]*Jr_th[t] + Jt_th[t]*Jt_th[t] + Jz_th[t]*Jz_th[t]);
                    }
                    E_th[t] += eta(rho_th[t], jtot, t_new) * Jc_th[t];
                    if (include_hyper_resistivity_term) {
                        // B-dependent eta_h is rejected in InitData
                        E_th[t] -= eta_h(rho_th[t], 0._rt) * lapJ_th[t];
                    }
                }
            }
        };

        amrex::ParallelFor(ter, tet, tez,

            // Er calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                if (update_Er_arr && update_Er_arr(i, j, 0) == 0) { return; }

                constexpr int NM = 2*MAX_PSEUDO_SPECTRAL_NMODES;
                constexpr int NT = MAX_PSEUDO_SPECTRAL_NTHETA;

                // r on cell-centered point (Er is cell-centered in r)
                const Real r = rmin + (i + 0.5_rt)*dr;
                const Real one_over_r2 = 1._rt/(r*r);

                Real enE_m[NM]{}, rho_m[NM]{}, gP_m[NM]{}, Jr_m[NM]{}, Jt_m[NM]{}, Jz_m[NM]{}, lapJ_m[NM]{};
                for (int c = 0; c < ncomps; ++c) {
                    enE_m[c] = Interp(enE, nodal, Er_stag, coarsen, i, j, 0, c);
                    rho_m[c] = Interp(rho, nodal, Er_stag, coarsen, i, j, 0, c);
                    gP_m[c] = T_Algo::UpwardDr(Pe, coefs_r, n_coefs_r, i, j, 0, c);
                    Jr_m[c] = Jr(i, j, 0, c);
                    Jt_m[c] = Interp(Jtheta, Jtheta_stag, Er_stag, coarsen, i, j, 0, c);
                    Jz_m[c] = Interp(Jz, Jz_stag, Er_stag, coarsen, i, j, 0, c);
                    lapJ_m[c] = 0._rt;
                }

                if (include_hyper_resistivity_term && include_resistivity) {
                    // m = 0: (nabla^2 J)_r = nabla^2 J_r - J_r/r^2
                    lapJ_m[0] = T_Algo::Dr_rDr_over_r(Jr, r, dr, coefs_r, n_coefs_r, i, j, 0, 0)
                        + T_Algo::Dzz(Jr, coefs_z, n_coefs_z, i, j, 0, 0)
                        - one_over_r2 * Jr_m[0];
                    // m >= 1: grad(div J) - curl(curl J), which couples J_r and J_theta
                    // without interpolating one to the position of the other
                    for (int m = 1; m < nmodes; ++m) {
                        const ModePair lap = vec_lap.LapR(i, j, m);
                        lapJ_m[2*m - 1] = lap.re;
                        lapJ_m[2*m    ] = lap.im;
                    }
                }

                Real enE_th[NT]{}, rho_th[NT]{}, gP_th[NT]{}, Jr_th[NT]{}, Jt_th[NT]{}, Jz_th[NT]{};
                Real lapJ_th[NT]{}, E_th[NT]{};
                inverse_az_ft(az_tab, enE_m, enE_th);
                inverse_az_ft(az_tab, rho_m, rho_th);
                inverse_az_ft(az_tab, gP_m, gP_th);
                inverse_az_ft(az_tab, Jr_m, Jr_th);
                inverse_az_ft(az_tab, Jt_m, Jt_th);
                inverse_az_ft(az_tab, Jz_m, Jz_th);
                inverse_az_ft(az_tab, lapJ_m, lapJ_th);

                pointwise_E(enE_th, gP_th, rho_th, Jr_th, Jt_th, Jz_th, Jr_th, lapJ_th, E_th);

                Real E_m[NM]{};
                forward_az_ft(az_tab, E_th, E_m);
                for (int c = 0; c < ncomps; ++c) { Er(i, j, 0, c) = E_m[c]; }
            },

            // Etheta calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                if (update_Etheta_arr && update_Etheta_arr(i, j, 0) == 0) { return; }

                // r on a nodal grid (Etheta is nodal in r)
                Real const r = rmin + i*dr;
                // On axis: E_theta,0 = 0 and E_theta,m>=2 = 0; E_theta,1 is set
                // from E_r,1 after this loop.
                if (domain_has_axis && i == 0) {
                    for (int c = 0; c < ncomps; ++c) { Etheta(i, j, 0, c) = 0._rt; }
                    return;
                }

                constexpr int NM = 2*MAX_PSEUDO_SPECTRAL_NMODES;
                constexpr int NT = MAX_PSEUDO_SPECTRAL_NTHETA;
                const Real one_over_r2 = 1._rt/(r*r);

                Real enE_m[NM]{}, rho_m[NM]{}, gP_m[NM]{}, Jr_m[NM]{}, Jt_m[NM]{}, Jz_m[NM]{}, lapJ_m[NM]{};
                for (int c = 0; c < ncomps; ++c) {
                    enE_m[c] = Interp(enE, nodal, Etheta_stag, coarsen, i, j, 0, ncomps + c);
                    rho_m[c] = Interp(rho, nodal, Etheta_stag, coarsen, i, j, 0, c);
                    Jr_m[c] = Interp(Jr, Jr_stag, Etheta_stag, coarsen, i, j, 0, c);
                    Jt_m[c] = Jtheta(i, j, 0, c);
                    Jz_m[c] = Interp(Jz, Jz_stag, Etheta_stag, coarsen, i, j, 0, c);
                    lapJ_m[c] = 0._rt;
                }
                // (grad Pe)_theta = (1/r) dPe/dtheta
                gP_m[0] = 0._rt;
                for (int m = 1; m < nmodes; ++m) {
                    const Real Pe_re = Interp(Pe, nodal, Etheta_stag, coarsen, i, j, 0, 2*m - 1);
                    const Real Pe_im = Interp(Pe, nodal, Etheta_stag, coarsen, i, j, 0, 2*m);
                    gP_m[2*m - 1] =  static_cast<Real>(m) * Pe_im / r;
                    gP_m[2*m    ] = -static_cast<Real>(m) * Pe_re / r;
                }

                if (include_hyper_resistivity_term && include_resistivity) {
                    // m = 0: (nabla^2 J)_theta = nabla^2 J_theta - J_theta/r^2
                    lapJ_m[0] = T_Algo::Dr_rDr_over_r(Jtheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 0)
                        + T_Algo::Dzz(Jtheta, coefs_z, n_coefs_z, i, j, 0, 0)
                        - one_over_r2 * Jt_m[0];
                    // m >= 1: grad(div J) - curl(curl J), as for E_r
                    for (int m = 1; m < nmodes; ++m) {
                        const ModePair lap = vec_lap.LapT(i, j, m);
                        lapJ_m[2*m - 1] = lap.re;
                        lapJ_m[2*m    ] = lap.im;
                    }
                }

                Real enE_th[NT]{}, rho_th[NT]{}, gP_th[NT]{}, Jr_th[NT]{}, Jt_th[NT]{}, Jz_th[NT]{};
                Real lapJ_th[NT]{}, E_th[NT]{};
                inverse_az_ft(az_tab, enE_m, enE_th);
                inverse_az_ft(az_tab, rho_m, rho_th);
                inverse_az_ft(az_tab, gP_m, gP_th);
                inverse_az_ft(az_tab, Jr_m, Jr_th);
                inverse_az_ft(az_tab, Jt_m, Jt_th);
                inverse_az_ft(az_tab, Jz_m, Jz_th);
                inverse_az_ft(az_tab, lapJ_m, lapJ_th);

                pointwise_E(enE_th, gP_th, rho_th, Jr_th, Jt_th, Jz_th, Jt_th, lapJ_th, E_th);

                Real E_m[NM]{};
                forward_az_ft(az_tab, E_th, E_m);
                for (int c = 0; c < ncomps; ++c) { Etheta(i, j, 0, c) = E_m[c]; }
            },

            // Ez calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                if (update_Ez_arr && update_Ez_arr(i, j, 0) == 0) { return; }

                constexpr int NM = 2*MAX_PSEUDO_SPECTRAL_NMODES;
                constexpr int NT = MAX_PSEUDO_SPECTRAL_NTHETA;

                // r on nodal point (Ez is nodal in r)
                const Real r = rmin + i*dr;
                const bool on_axis = domain_has_axis && (i == 0);

                Real enE_m[NM]{}, rho_m[NM]{}, gP_m[NM]{}, Jr_m[NM]{}, Jt_m[NM]{}, Jz_m[NM]{}, lapJ_m[NM]{};
                for (int c = 0; c < ncomps; ++c) {
                    enE_m[c] = Interp(enE, nodal, Ez_stag, coarsen, i, j, 0, 2*ncomps + c);
                    rho_m[c] = Interp(rho, nodal, Ez_stag, coarsen, i, j, 0, c);
                    gP_m[c] = T_Algo::UpwardDz(Pe, coefs_z, n_coefs_z, i, j, 0, c);
                    Jr_m[c] = Interp(Jr, Jr_stag, Ez_stag, coarsen, i, j, 0, c);
                    Jt_m[c] = Interp(Jtheta, Jtheta_stag, Ez_stag, coarsen, i, j, 0, c);
                    Jz_m[c] = Jz(i, j, 0, c);
                    lapJ_m[c] = 0._rt;
                }
                if (on_axis) {
                    // z components and scalars: the m >= 1 modes vanish on the axis
                    apply_axis_bc_scalar(nmodes, enE_m);
                    apply_axis_bc_scalar(nmodes, rho_m);
                    apply_axis_bc_scalar(nmodes, gP_m);
                    apply_axis_bc_scalar(nmodes, Jz_m);
                }

                if (include_hyper_resistivity_term && include_resistivity) {
                    for (int c = 0; c < ncomps; ++c) {
                        const int m = (c + 1) / 2;
                        Real lap = T_Algo::Dzz(Jz, coefs_z, n_coefs_z, i, j, 0, c);
                        if (on_axis) {
                            // On the axis, (1/r) d/dr (r dJz/dr) is the flux of dJz/dr
                            // through the cylinder of radius dr/2 around the axis,
                            // divided by the area of its cross section. Only m = 0
                            // is kept on the axis (below).
                            lap += 4._rt*(Jz(i+1, j, 0, c) - Jz(i, j, 0, c))/(dr*dr);
                        } else {
                            lap += T_Algo::Dr_rDr_over_r(Jz, r, dr, coefs_r, n_coefs_r, i, j, 0, c)
                                - static_cast<Real>(m*m) / (r*r) * Jz_m[c];
                        }
                        lapJ_m[c] = lap;
                    }
                    if (on_axis) { apply_axis_bc_scalar(nmodes, lapJ_m); }
                }

                Real enE_th[NT]{}, rho_th[NT]{}, gP_th[NT]{}, Jr_th[NT]{}, Jt_th[NT]{}, Jz_th[NT]{};
                Real lapJ_th[NT]{}, E_th[NT]{};
                inverse_az_ft(az_tab, enE_m, enE_th);
                inverse_az_ft(az_tab, rho_m, rho_th);
                inverse_az_ft(az_tab, gP_m, gP_th);
                inverse_az_ft(az_tab, Jr_m, Jr_th);
                inverse_az_ft(az_tab, Jt_m, Jt_th);
                inverse_az_ft(az_tab, Jz_m, Jz_th);
                inverse_az_ft(az_tab, lapJ_m, lapJ_th);

                pointwise_E(enE_th, gP_th, rho_th, Jr_th, Jt_th, Jz_th, Jz_th, lapJ_th, E_th);

                Real E_m[NM]{};
                forward_az_ft(az_tab, E_th, E_m);
                if (on_axis) { apply_axis_bc_scalar(nmodes, E_m); }
                for (int c = 0; c < ncomps; ++c) { Ez(i, j, 0, c) = E_m[c]; }
            }
        );

        // On the axis, E_theta,1 = -i E_r,1 (finite transverse field, see
        // apply_axis_bc_vector_rt). E_r is cell-centered in r. Its m = 1 mode
        // is even in r across the axis (E_r,1 = a + b r^2 + ...), so its value
        // at r = dr/2 is the axis value to second order. This runs after the
        // loop above so that E_r is final on this tile.
        if (domain_has_axis && nmodes > 1 && tet.smallEnd(0) == 0) {
            amrex::Box tet_axis = tet;
            tet_axis.setRange(0, 0, 1);
            amrex::ParallelFor(tet_axis, [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){
                if (update_Etheta_arr && update_Etheta_arr(i, j, 0) == 0) { return; }
                Etheta(i, j, 0, 1) =  Er(i, j, 0, 2);
                Etheta(i, j, 0, 2) = -Er(i, j, 0, 1);
            });
        }

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }
}

#elif defined(WARPX_DIM_RSPHERE)
template<typename T_Algo>
void FiniteDifferenceSolver::HybridPICSolveESpherical (
    ablastr::fields::VectorField const& /*Efield*/,
    ablastr::fields::VectorField const& /*Jfield*/,
    ablastr::fields::VectorField const& /*Jifield*/,
    ablastr::fields::VectorField const& /*Bfield*/,
    amrex::MultiFab const& /*rhofield*/,
    amrex::MultiFab const& /*Pefield*/,
    int /*lev*/, HybridPICModel const* /*hybrid_model*/,
    const bool /*solve_for_Faraday*/ )
{
    WARPX_ABORT_WITH_MESSAGE("HybridPICSolveESphrical not fully implemented");
}
#else

template<typename T_Algo>
void FiniteDifferenceSolver::HybridPICSolveECartesian (
    ablastr::fields::VectorField const& Efield,
    ablastr::fields::VectorField const& Jfield,
    ablastr::fields::VectorField const& Jifield,
    ablastr::fields::VectorField const& Bfield,
    amrex::MultiFab const& rhofield,
    amrex::MultiFab const& Pefield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev, HybridPICModel const* hybrid_model,
    const bool solve_for_Faraday )
{
    // for the profiler
    amrex::LayoutData<amrex::Real>* cost = WarpX::getCosts(lev);

    using namespace ablastr::coarsen::sample;

    // get hybrid model parameters
    const auto eta = hybrid_model->m_eta;
    const auto eta_h = hybrid_model->m_eta_h;
    const auto rho_floor = hybrid_model->m_n_floor * PhysConst::q_e;
    const auto resistivity_has_J_dependence = hybrid_model->m_resistivity_has_J_dependence;
    const auto hyper_resistivity_has_B_dependence = hybrid_model->m_hyper_resistivity_has_B_dependence;
    const bool include_hyper_resistivity_term = hybrid_model->m_include_hyper_resistivity_term;

    // Resistive terms in the push field when the drag is active; see the
    // design notes in HybridPICSolveECylindrical.
    const bool include_resistivity =
        solve_for_Faraday || hybrid_model->m_has_resistive_drag;

    // Electron pressure term in the Faraday solves with the electron energy
    // equation; see HybridPICSolveECylindrical.
    const bool include_grad_pe =
        !solve_for_Faraday || hybrid_model->m_solve_electron_energy_equation;

    const bool include_external_fields = hybrid_model->m_add_external_fields;

    const bool holmstrom_vacuum_region = hybrid_model->m_holmstrom_vacuum_region;
    // Decision-density sampling for the vacuum seam (VacuumSeamSwitchMode):
    // Edge is the legacy per-component average; Node and Cell give one
    // decision field for all three E components. The decision drives the
    // holmstrom vacuum branch when that treatment is on and the
    // density-floor selection of the guarded Hall term otherwise.
    const VacuumSeamSwitchMode switch_mode = hybrid_model->m_vacuum_seam_switch_mode;

    auto & warpx = WarpX::GetInstance();
    const amrex::Real t_new = warpx.gett_new(lev);
    ablastr::fields::VectorField Bfield_external, Efield_external;
    if (include_external_fields) {
        Bfield_external = warpx.m_fields.get_alldirs(FieldType::hybrid_B_fp_external, 0); // lev=0
        Efield_external = warpx.m_fields.get_alldirs(FieldType::hybrid_E_fp_external, 0); // lev=0
    }

    // Index type required for interpolating fields from their respective
    // staggering to the Ex, Ey, Ez locations
    amrex::GpuArray<int, 3> const& Ex_stag = hybrid_model->Ex_IndexType;
    amrex::GpuArray<int, 3> const& Ey_stag = hybrid_model->Ey_IndexType;
    amrex::GpuArray<int, 3> const& Ez_stag = hybrid_model->Ez_IndexType;
    amrex::GpuArray<int, 3> const& Jx_stag = hybrid_model->Jx_IndexType;
    amrex::GpuArray<int, 3> const& Jy_stag = hybrid_model->Jy_IndexType;
    amrex::GpuArray<int, 3> const& Jz_stag = hybrid_model->Jz_IndexType;
    amrex::GpuArray<int, 3> const& Bx_stag = hybrid_model->Bx_IndexType;
    amrex::GpuArray<int, 3> const& By_stag = hybrid_model->By_IndexType;
    amrex::GpuArray<int, 3> const& Bz_stag = hybrid_model->Bz_IndexType;

    // Parameters for `interp` that maps from Yee to nodal mesh and back
    amrex::GpuArray<int, 3> const& nodal = {1, 1, 1};
    // The "coarsening is just 1 i.e. no coarsening"
    amrex::GpuArray<int, 3> const& coarsen = {1, 1, 1};

    // The E-field calculation is done in 2 steps:
    // 1) The J x B term is calculated on a nodal mesh in order to ensure
    //    energy conservation.
    // 2) The nodal E-field values are averaged onto the Yee grid and the
    //    electron pressure & resistivity terms are added (these terms are
    //    naturally located on the Yee grid).

    // Create a temporary multifab to hold the nodal E-field values
    // Note the multifab has 3 values for Ex, Ey and Ez which we can do here
    // since all three components will be calculated on the same grid.
    // Also note that enE_nodal_mf does not need to have any guard cells since
    // these values will be interpolated to the Yee mesh which is contained
    // by the nodal mesh.
    auto const& ba = convert(rhofield.boxArray(), IntVect::TheNodeVector());
    MultiFab enE_nodal_mf(ba, rhofield.DistributionMap(), 3, IntVect::TheZeroVector());

    // Per-species resistive friction added to Ohm's-law E alongside
    // +eta_global J: frozen ion-drift remainder plus lagged coefficient
    // times the live plasma current (see HybridPICSolveECylindrical and
    // HybridPICModel::ComputeResistiveOverlay). Not allocated when no
    // per-species parser is registered.
    const bool has_eta_overlay = hybrid_model->m_has_per_species_eta;
    ablastr::fields::VectorField eta_overlay_mf = {nullptr, nullptr, nullptr};
    ablastr::fields::VectorField eta_coef_mf = {nullptr, nullptr, nullptr};
    if (has_eta_overlay) {
        eta_overlay_mf = warpx.m_fields.get_alldirs("hybrid_eta_overlay_fp", lev);
        eta_coef_mf = warpx.m_fields.get_alldirs("hybrid_eta_overlay_coef_fp", lev);
    }

    // Loop through the grids, and over the tiles within each grid for the
    // initial, nodal calculation of E
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(enE_nodal_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        auto wt = static_cast<amrex::Real>(amrex::second());

        Array4<Real> const& enE_nodal = enE_nodal_mf.array(mfi);
        Array4<Real const> const& Jx = Jfield[0]->const_array(mfi);
        Array4<Real const> const& Jy = Jfield[1]->const_array(mfi);
        Array4<Real const> const& Jz = Jfield[2]->const_array(mfi);
        Array4<Real const> const& Jix = Jifield[0]->const_array(mfi);
        Array4<Real const> const& Jiy = Jifield[1]->const_array(mfi);
        Array4<Real const> const& Jiz = Jifield[2]->const_array(mfi);
        Array4<Real const> const& Bx = Bfield[0]->const_array(mfi);
        Array4<Real const> const& By = Bfield[1]->const_array(mfi);
        Array4<Real const> const& Bz = Bfield[2]->const_array(mfi);

        Array4<Real> Bx_ext, By_ext, Bz_ext;
        if (include_external_fields) {
            Bx_ext = Bfield_external[0]->array(mfi);
            By_ext = Bfield_external[1]->array(mfi);
            Bz_ext = Bfield_external[2]->array(mfi);
        }

        // Loop over the cells and update the nodal E field
        amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k){

            // interpolate the total plasma current to a nodal grid
            auto const jx_interp = Interp(Jx, Jx_stag, nodal, coarsen, i, j, k, 0);
            auto const jy_interp = Interp(Jy, Jy_stag, nodal, coarsen, i, j, k, 0);
            auto const jz_interp = Interp(Jz, Jz_stag, nodal, coarsen, i, j, k, 0);

            // interpolate the ion current to a nodal grid
            auto const jix_interp = Interp(Jix, Jx_stag, nodal, coarsen, i, j, k, 0);
            auto const jiy_interp = Interp(Jiy, Jy_stag, nodal, coarsen, i, j, k, 0);
            auto const jiz_interp = Interp(Jiz, Jz_stag, nodal, coarsen, i, j, k, 0);

            // interpolate the B field to a nodal grid
            auto Bx_interp = Interp(Bx, Bx_stag, nodal, coarsen, i, j, k, 0);
            auto By_interp = Interp(By, By_stag, nodal, coarsen, i, j, k, 0);
            auto Bz_interp = Interp(Bz, Bz_stag, nodal, coarsen, i, j, k, 0);

            if (include_external_fields) {
                Bx_interp += Interp(Bx_ext, Bx_stag, nodal, coarsen, i, j, k, 0);
                By_interp += Interp(By_ext, By_stag, nodal, coarsen, i, j, k, 0);
                Bz_interp += Interp(Bz_ext, Bz_stag, nodal, coarsen, i, j, k, 0);
            }

            // calculate enE = (J - Ji) x B
            enE_nodal(i, j, k, 0) = (
                (jy_interp - jiy_interp) * Bz_interp
                - (jz_interp - jiz_interp) * By_interp
            );
            enE_nodal(i, j, k, 1) = (
                (jz_interp - jiz_interp) * Bx_interp
                - (jx_interp - jix_interp) * Bz_interp
            );
            enE_nodal(i, j, k, 2) = (
                (jx_interp - jix_interp) * By_interp
                - (jy_interp - jiy_interp) * Bx_interp
            );
        });

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }

    // Loop through the grids, and over the tiles within each grid again
    // for the Yee grid calculation of the E field
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Efield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        auto wt = static_cast<amrex::Real>(amrex::second());

        // Extract field data for this grid/tile
        Array4<Real> const& Ex = Efield[0]->array(mfi);
        Array4<Real> const& Ey = Efield[1]->array(mfi);
        Array4<Real> const& Ez = Efield[2]->array(mfi);
        Array4<Real const> const& Jx = Jfield[0]->const_array(mfi);
        Array4<Real const> const& Jy = Jfield[1]->const_array(mfi);
        Array4<Real const> const& Jz = Jfield[2]->const_array(mfi);
        Array4<Real const> const& enE = enE_nodal_mf.const_array(mfi);
        Array4<Real const> const& rho = rhofield.const_array(mfi);
        Array4<Real const> const& Pe = Pefield.array(mfi);
        Array4<Real> const& Bx = Bfield[0]->array(mfi);
        Array4<Real> const& By = Bfield[1]->array(mfi);
        Array4<Real> const& Bz = Bfield[2]->array(mfi);
        // Default-constructed (never indexed) unless has_eta_overlay.
        Array4<Real const> eta_overlay_x, eta_overlay_y, eta_overlay_z;
        Array4<Real const> eta_coef_x, eta_coef_y, eta_coef_z;
        if (has_eta_overlay) {
            eta_overlay_x = eta_overlay_mf[0]->const_array(mfi);
            eta_overlay_y = eta_overlay_mf[1]->const_array(mfi);
            eta_overlay_z = eta_overlay_mf[2]->const_array(mfi);
            eta_coef_x = eta_coef_mf[0]->const_array(mfi);
            eta_coef_y = eta_coef_mf[1]->const_array(mfi);
            eta_coef_z = eta_coef_mf[2]->const_array(mfi);
        }

        // Extract structures indicating where the fields
        // should be updated, given the position of the embedded boundaries
        amrex::Array4<int> update_Ex_arr, update_Ey_arr, update_Ez_arr;
        if (EB::enabled()) {
            update_Ex_arr = eb_update_E[0]->array(mfi);
            update_Ey_arr = eb_update_E[1]->array(mfi);
            update_Ez_arr = eb_update_E[2]->array(mfi);
        }

        Array4<Real> Ex_ext, Ey_ext, Ez_ext;
        if (include_external_fields) {
            Ex_ext = Efield_external[0]->array(mfi);
            Ey_ext = Efield_external[1]->array(mfi);
            Ez_ext = Efield_external[2]->array(mfi);
        }

        // Extract stencil coefficients
        Real const * const AMREX_RESTRICT coefs_x = m_stencil_coefs_x.dataPtr();
        auto const n_coefs_x = static_cast<int>(m_stencil_coefs_x.size());
        Real const * const AMREX_RESTRICT coefs_y = m_stencil_coefs_y.dataPtr();
        auto const n_coefs_y = static_cast<int>(m_stencil_coefs_y.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        auto const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        Box const& tex  = mfi.tilebox(Efield[0]->ixType().toIntVect());
        Box const& tey  = mfi.tilebox(Efield[1]->ixType().toIntVect());
        Box const& tez  = mfi.tilebox(Efield[2]->ixType().toIntVect());

        // Loop over the cells and update the E field
        // Ex calculation
        amrex::ParallelFor(tex, [=] AMREX_GPU_DEVICE (int i, int j, int k){

            // Skip field update in the embedded boundaries
            if (update_Ex_arr && update_Ex_arr(i, j, k) == 0) { return; }

            // Interpolate to get the appropriate charge density in space
            const Real rho_val = Interp(rho, nodal, Ex_stag, coarsen, i, j, k, 0);
            // The physics keeps rho_val; only the vacuum-seam decision
            // (holmstrom branch or guarded-floor selection) resamples.
            const Real rho_dec =
                (switch_mode == VacuumSeamSwitchMode::Node) ? NodalSwitchRho(rho, Ex_stag, i, j, k) :
                (switch_mode == VacuumSeamSwitchMode::Cell) ? CellSwitchRho(rho, Ex_stag, i, j, k) :
                rho_val;

            if (rho_dec < rho_floor && holmstrom_vacuum_region) {
                Ex(i, j, k) = 0._rt;
            } else {
                // Get the gradient of the electron pressure; see include_grad_pe above
                const Real grad_Pe = include_grad_pe ?
                    T_Algo::UpwardDx(Pe, coefs_x, n_coefs_x, i, j, k)
                    : 0._rt;

                // interpolate the nodal neE values to the Yee grid
                const auto enE_x = Interp(enE, nodal, Ex_stag, coarsen, i, j, k, 0);

                // Floor selection follows the vacuum-seam decision: a
                // vacuum-decided component divides by the floor, a
                // plasma-decided one by rho_val (still floored for division
                // safety). At mode 0 rho_dec == rho_val and this reduces to
                // the legacy max(rho_val, rho_floor).
                const auto rho_val_limited = (rho_dec < rho_floor)
                    ? rho_floor : std::max(rho_val, rho_floor);

                Ex(i, j, k) = (enE_x - grad_Pe) / rho_val_limited;
            }

            // Resistive terms; see include_resistivity above.
            if (include_resistivity) {
                Real jtot_val = 0._rt;
                if (resistivity_has_J_dependence) {
                    // Interpolate current to appropriate staggering to match E field
                    const Real jx_val = Jx(i, j, k);
                    const Real jy_val = Interp(Jy, Jy_stag, Ex_stag, coarsen, i, j, k, 0);
                    const Real jz_val = Interp(Jz, Jz_stag, Ex_stag, coarsen, i, j, k, 0);
                    jtot_val = std::sqrt(jx_val*jx_val + jy_val*jy_val + jz_val*jz_val);
                }

                Ex(i, j, k) += eta(rho_val, jtot_val, t_new) * Jx(i, j, k);
                // Per-species resistive friction: frozen ion-drift remainder
                // plus the lagged coefficient times the live plasma current.
                if (has_eta_overlay) {
                    Ex(i, j, k) += eta_overlay_x(i, j, k)
                                   + eta_coef_x(i, j, k) * Jx(i, j, k);
                }

                if (include_hyper_resistivity_term && solve_for_Faraday) {

                    // Interpolate B field to appropriate staggering to match E field
                    Real btot_val = 0._rt;
                    if (hyper_resistivity_has_B_dependence) {
                        const Real bx_val = Interp(Bx, Bx_stag, Ex_stag, coarsen, i, j, k, 0);
                        const Real by_val = Interp(By, By_stag, Ex_stag, coarsen, i, j, k, 0);
                        const Real bz_val = Interp(Bz, Bz_stag, Ex_stag, coarsen, i, j, k, 0);
                        btot_val = std::sqrt(bx_val*bx_val + by_val*by_val + bz_val*bz_val);
                    }

                    auto nabla2Jx = T_Algo::Dxx(Jx, coefs_x, n_coefs_x, i, j, k)
                        + T_Algo::Dyy(Jx, coefs_y, n_coefs_y, i, j, k)
                        + T_Algo::Dzz(Jx, coefs_z, n_coefs_z, i, j, k);

                    Ex(i, j, k) -= eta_h(rho_val, btot_val) * nabla2Jx;
                }
            }

            if (include_external_fields && (rho_val >= rho_floor)) {
                Ex(i, j, k) -= Ex_ext(i, j, k);
            }
        });

        // Ey calculation
        amrex::ParallelFor(tey, [=] AMREX_GPU_DEVICE (int i, int j, int k) {

            // Skip field update in the embedded boundaries
            if (update_Ey_arr && update_Ey_arr(i, j, k) == 0) { return; }

            // Interpolate to get the appropriate charge density in space
            const Real rho_val = Interp(rho, nodal, Ey_stag, coarsen, i, j, k, 0);
            // The physics keeps rho_val; only the vacuum-seam decision
            // (holmstrom branch or guarded-floor selection) resamples.
            const Real rho_dec =
                (switch_mode == VacuumSeamSwitchMode::Node) ? NodalSwitchRho(rho, Ey_stag, i, j, k) :
                (switch_mode == VacuumSeamSwitchMode::Cell) ? CellSwitchRho(rho, Ey_stag, i, j, k) :
                rho_val;

            if (rho_dec < rho_floor && holmstrom_vacuum_region) {
                Ey(i, j, k) = 0._rt;
            } else {
                // Get the gradient of the electron pressure; see include_grad_pe above
                const Real grad_Pe = include_grad_pe ?
                    T_Algo::UpwardDy(Pe, coefs_y, n_coefs_y, i, j, k)
                    : 0._rt;

                // interpolate the nodal neE values to the Yee grid
                const auto enE_y = Interp(enE, nodal, Ey_stag, coarsen, i, j, k, 1);

                // Floor selection follows the vacuum-seam decision: a
                // vacuum-decided component divides by the floor, a
                // plasma-decided one by rho_val (still floored for division
                // safety). At mode 0 rho_dec == rho_val and this reduces to
                // the legacy max(rho_val, rho_floor).
                const auto rho_val_limited = (rho_dec < rho_floor)
                    ? rho_floor : std::max(rho_val, rho_floor);

                Ey(i, j, k) = (enE_y - grad_Pe) / rho_val_limited;
            }

            // Resistive terms; see include_resistivity above.
            if (include_resistivity) {
                Real jtot_val = 0._rt;
                if (resistivity_has_J_dependence) {
                    // Interpolate current to appropriate staggering to match E field
                    const Real jx_val = Interp(Jx, Jx_stag, Ey_stag, coarsen, i, j, k, 0);
                    const Real jy_val = Jy(i, j, k);
                    const Real jz_val = Interp(Jz, Jz_stag, Ey_stag, coarsen, i, j, k, 0);
                    jtot_val = std::sqrt(jx_val*jx_val + jy_val*jy_val + jz_val*jz_val);
                }

                Ey(i, j, k) += eta(rho_val, jtot_val, t_new) * Jy(i, j, k);
                if (has_eta_overlay) {
                    Ey(i, j, k) += eta_overlay_y(i, j, k)
                                   + eta_coef_y(i, j, k) * Jy(i, j, k);
                }

                if (include_hyper_resistivity_term && solve_for_Faraday) {

                    // Interpolate B field to appropriate staggering to match E field
                    Real btot_val = 0._rt;
                    if (hyper_resistivity_has_B_dependence) {
                        const Real bx_val = Interp(Bx, Bx_stag, Ey_stag, coarsen, i, j, k, 0);
                        const Real by_val = Interp(By, By_stag, Ey_stag, coarsen, i, j, k, 0);
                        const Real bz_val = Interp(Bz, Bz_stag, Ey_stag, coarsen, i, j, k, 0);
                        btot_val = std::sqrt(bx_val*bx_val + by_val*by_val + bz_val*bz_val);
                    }

                    auto nabla2Jy = T_Algo::Dxx(Jy, coefs_x, n_coefs_x, i, j, k)
                        + T_Algo::Dyy(Jy, coefs_y, n_coefs_y, i, j, k)
                        + T_Algo::Dzz(Jy, coefs_z, n_coefs_z, i, j, k);

                    Ey(i, j, k) -= eta_h(rho_val, btot_val) * nabla2Jy;
                }
            }

            if (include_external_fields && (rho_val >= rho_floor)) {
                Ey(i, j, k) -= Ey_ext(i, j, k);
            }
        });

        // Ez calculation
        amrex::ParallelFor(tez, [=] AMREX_GPU_DEVICE (int i, int j, int k){

            // Skip field update in the embedded boundaries
            if (update_Ez_arr && update_Ez_arr(i, j, k) == 0) { return; }

            // Interpolate to get the appropriate charge density in space
            const Real rho_val = Interp(rho, nodal, Ez_stag, coarsen, i, j, k, 0);
            // The physics keeps rho_val; only the vacuum-seam decision
            // (holmstrom branch or guarded-floor selection) resamples.
            const Real rho_dec =
                (switch_mode == VacuumSeamSwitchMode::Node) ? NodalSwitchRho(rho, Ez_stag, i, j, k) :
                (switch_mode == VacuumSeamSwitchMode::Cell) ? CellSwitchRho(rho, Ez_stag, i, j, k) :
                rho_val;

            if (rho_dec < rho_floor && holmstrom_vacuum_region) {
                Ez(i, j, k) = 0._rt;
            } else {
                // Get the gradient of the electron pressure; see include_grad_pe above
                const Real grad_Pe = include_grad_pe ?
                    T_Algo::UpwardDz(Pe, coefs_z, n_coefs_z, i, j, k)
                    : 0._rt;

                // interpolate the nodal neE values to the Yee grid
                const auto enE_z = Interp(enE, nodal, Ez_stag, coarsen, i, j, k, 2);

                // Floor selection follows the vacuum-seam decision: a
                // vacuum-decided component divides by the floor, a
                // plasma-decided one by rho_val (still floored for division
                // safety). At mode 0 rho_dec == rho_val and this reduces to
                // the legacy max(rho_val, rho_floor).
                const auto rho_val_limited = (rho_dec < rho_floor)
                    ? rho_floor : std::max(rho_val, rho_floor);

                Ez(i, j, k) = (enE_z - grad_Pe) / rho_val_limited;
            }

            // Resistive terms; see include_resistivity above.
            if (include_resistivity) {
                Real jtot_val = 0._rt;
                if (resistivity_has_J_dependence) {
                    // Interpolate current to appropriate staggering to match E field
                    const Real jx_val = Interp(Jx, Jx_stag, Ez_stag, coarsen, i, j, k, 0);
                    const Real jy_val = Interp(Jy, Jy_stag, Ez_stag, coarsen, i, j, k, 0);
                    const Real jz_val = Jz(i, j, k);
                    jtot_val = std::sqrt(jx_val*jx_val + jy_val*jy_val + jz_val*jz_val);
                }

                Ez(i, j, k) += eta(rho_val, jtot_val, t_new) * Jz(i, j, k);
                if (has_eta_overlay) {
                    Ez(i, j, k) += eta_overlay_z(i, j, k)
                                   + eta_coef_z(i, j, k) * Jz(i, j, k);
                }

                if (include_hyper_resistivity_term && solve_for_Faraday) {

                    // Interpolate B field to appropriate staggering to match E field
                    Real btot_val = 0._rt;
                    if (hyper_resistivity_has_B_dependence) {
                        const Real bx_val = Interp(Bx, Bx_stag, Ez_stag, coarsen, i, j, k, 0);
                        const Real by_val = Interp(By, By_stag, Ez_stag, coarsen, i, j, k, 0);
                        const Real bz_val = Interp(Bz, Bz_stag, Ez_stag, coarsen, i, j, k, 0);
                        btot_val = std::sqrt(bx_val*bx_val + by_val*by_val + bz_val*bz_val);
                    }

                    auto nabla2Jz = T_Algo::Dxx(Jz, coefs_x, n_coefs_x, i, j, k)
                        + T_Algo::Dyy(Jz, coefs_y, n_coefs_y, i, j, k)
                        + T_Algo::Dzz(Jz, coefs_z, n_coefs_z, i, j, k);

                    Ez(i, j, k) -= eta_h(rho_val, btot_val) * nabla2Jz;
                }
            }

            if (include_external_fields && (rho_val >= rho_floor)) {
                Ez(i, j, k) -= Ez_ext(i, j, k);
            }
        });

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }
}
#endif
