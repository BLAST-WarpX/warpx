#include "FiniteDifferenceSolver.H"

#if defined(WARPX_DIM_RZ)
#   include "FiniteDifferenceAlgorithms/CylindricalYeeAlgorithm.H"
#elif !defined(WARPX_DIM_RCYLINDER) && !defined(WARPX_DIM_RSPHERE)
#   include "FiniteDifferenceAlgorithms/CartesianYeeAlgorithm.H"
#   include "FiniteDifferenceAlgorithms/CartesianCKCAlgorithm.H"
#   include "FiniteDifferenceAlgorithms/FieldAccessorFunctors.H"
#endif
#include "EmbeddedBoundary/Enabled.H"
#include "MacroscopicProperties/MacroscopicProperties.H"
#include "Utils/TextMsg.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "Utils/WarpXConst.H"

#include <ablastr/coarsen/sample.H>

#include <AMReX.H>
#include <AMReX_Array4.H>
#include <AMReX_Config.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuControl.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IndexType.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <AMReX_BaseFwd.H>

#include <array>
#include <memory>

using namespace amrex;
using namespace ablastr::fields;

void FiniteDifferenceSolver::MacroscopicEvolveE (
    const MacroscopicSolverAlgo macroscopic_solver_algo,
    ablastr::fields::VectorField const& Efield,
    ablastr::fields::VectorField const& Bfield,
    ablastr::fields::VectorField const& Jfield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    amrex::Real const dt,
    std::unique_ptr<MacroscopicProperties> const& macroscopic_properties)
{

    // Select algorithm (The choice of algorithm is a runtime option,
    // but we compile code for each algorithm, using templates)
#if defined(WARPX_DIM_RZ)
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_fdtd_algo == ElectromagneticSolverAlgo::Yee,
        "The macroscopic E field solver in RZ geometry only works with the Yee solver");

    if (macroscopic_solver_algo == MacroscopicSolverAlgo::LaxWendroff) {
        MacroscopicEvolveECylindrical <CylindricalYeeAlgorithm, LaxWendroffAlgo>
                   ( Efield, Bfield, Jfield, eb_update_E, dt, macroscopic_properties);
    } else if (macroscopic_solver_algo == MacroscopicSolverAlgo::BackwardEuler) {
        MacroscopicEvolveECylindrical <CylindricalYeeAlgorithm, BackwardEulerAlgo>
                   ( Efield, Bfield, Jfield, eb_update_E, dt, macroscopic_properties);
    }
#elif defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
    amrex::ignore_unused(macroscopic_solver_algo, Efield, Bfield, Jfield, eb_update_E, dt, macroscopic_properties);

    WARPX_ABORT_WITH_MESSAGE("The macroscopic E field solver does not work in 1D radial geometries");
#else
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_grid_type != GridType::Collocated, "Macroscopic E field solver does not work on collocated grids");


    if (m_fdtd_algo == ElectromagneticSolverAlgo::Yee) {

        if (macroscopic_solver_algo == MacroscopicSolverAlgo::LaxWendroff) {

            MacroscopicEvolveECartesian <CartesianYeeAlgorithm, LaxWendroffAlgo>
                       ( Efield, Bfield, Jfield, eb_update_E, dt, macroscopic_properties);

        }
        if (macroscopic_solver_algo == MacroscopicSolverAlgo::BackwardEuler) {

            MacroscopicEvolveECartesian <CartesianYeeAlgorithm, BackwardEulerAlgo>
                       ( Efield, Bfield, Jfield, eb_update_E, dt, macroscopic_properties);

        }

    } else if (m_fdtd_algo == ElectromagneticSolverAlgo::CKC) {

        // Note : EvolveE is the same for CKC and Yee.
        // In the templated Yee and CKC calls, the core operations for EvolveE is the same.
        if (macroscopic_solver_algo == MacroscopicSolverAlgo::LaxWendroff) {

            MacroscopicEvolveECartesian <CartesianCKCAlgorithm, LaxWendroffAlgo>
                       ( Efield, Bfield, Jfield, eb_update_E, dt, macroscopic_properties);

        } else if (macroscopic_solver_algo == MacroscopicSolverAlgo::BackwardEuler) {

            MacroscopicEvolveECartesian <CartesianCKCAlgorithm, BackwardEulerAlgo>
                       ( Efield, Bfield, Jfield, eb_update_E, dt, macroscopic_properties);

        }

    } else {
        WARPX_ABORT_WITH_MESSAGE(
            "MacroscopicEvolveE: Unknown algorithm");
    }
#endif

}


#if !defined(WARPX_DIM_RZ) && !defined(WARPX_DIM_RCYLINDER) && !defined(WARPX_DIM_RSPHERE)

template<typename T_Algo, typename T_MacroAlgo>
void FiniteDifferenceSolver::MacroscopicEvolveECartesian (
    ablastr::fields::VectorField const& Efield,
    ablastr::fields::VectorField const& Bfield,
    ablastr::fields::VectorField const& Jfield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    amrex::Real const dt,
    std::unique_ptr<MacroscopicProperties> const& macroscopic_properties)
{
    amrex::MultiFab& sigma_mf = macroscopic_properties->getsigma_mf();
    amrex::MultiFab& epsilon_mf = macroscopic_properties->getepsilon_mf();
    amrex::MultiFab& mu_mf = macroscopic_properties->getmu_mf();

    // Index type required for calling ablastr::coarsen::sample::Interp to interpolate macroscopic
    // properties from their respective staggering to the Ex, Ey, Ez locations
    amrex::GpuArray<int, 3> const& sigma_stag = macroscopic_properties->sigma_IndexType;
    amrex::GpuArray<int, 3> const& epsilon_stag = macroscopic_properties->epsilon_IndexType;
    amrex::GpuArray<int, 3> const& macro_cr     = macroscopic_properties->macro_cr_ratio;
    amrex::GpuArray<int, 3> const& Ex_stag = macroscopic_properties->Ex_IndexType;
    amrex::GpuArray<int, 3> const& Ey_stag = macroscopic_properties->Ey_IndexType;
    amrex::GpuArray<int, 3> const& Ez_stag = macroscopic_properties->Ez_IndexType;

    // Loop through the grids, and over the tiles within each grid
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Efield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {

        // Extract field data for this grid/tile
        Array4<Real> const& Ex = Efield[0]->array(mfi);
        Array4<Real> const& Ey = Efield[1]->array(mfi);
        Array4<Real> const& Ez = Efield[2]->array(mfi);
        Array4<Real> const& Bx = Bfield[0]->array(mfi);
        Array4<Real> const& By = Bfield[1]->array(mfi);
        Array4<Real> const& Bz = Bfield[2]->array(mfi);
        Array4<Real> const& jx = Jfield[0]->array(mfi);
        Array4<Real> const& jy = Jfield[1]->array(mfi);
        Array4<Real> const& jz = Jfield[2]->array(mfi);

        amrex::Array4<int> update_Ex_arr, update_Ey_arr, update_Ez_arr;
        if (EB::enabled()) {
            update_Ex_arr = eb_update_E[0]->array(mfi);
            update_Ey_arr = eb_update_E[1]->array(mfi);
            update_Ez_arr = eb_update_E[2]->array(mfi);
        }

        // material prop //
        amrex::Array4<amrex::Real> const& sigma_arr = sigma_mf.array(mfi);
        amrex::Array4<amrex::Real> const& eps_arr = epsilon_mf.array(mfi);
        amrex::Array4<amrex::Real> const& mu_arr = mu_mf.array(mfi);

        // Extract stencil coefficients
        Real const * const AMREX_RESTRICT coefs_x = m_stencil_coefs_x.dataPtr();
        auto const n_coefs_x = static_cast<int>(m_stencil_coefs_x.size());
        Real const * const AMREX_RESTRICT coefs_y = m_stencil_coefs_y.dataPtr();
        auto const n_coefs_y = static_cast<int>(m_stencil_coefs_y.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        auto const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        // This functor computes Hx = Bx/mu
        // Note that mu is cell-centered here and will be interpolated/averaged
        // to the location where the B-field and H-field are defined
        FieldAccessorMacroscopic const Hx(Bx, mu_arr);
        FieldAccessorMacroscopic const Hy(By, mu_arr);
        FieldAccessorMacroscopic const Hz(Bz, mu_arr);

        // Extract tileboxes for which to loop
        Box const& tex  = mfi.tilebox(Efield[0]->ixType().toIntVect());
        Box const& tey  = mfi.tilebox(Efield[1]->ixType().toIntVect());
        Box const& tez  = mfi.tilebox(Efield[2]->ixType().toIntVect());
        // starting component to interpolate macro properties to Ex, Ey, Ez locations
        const int scomp = 0;
        // Loop over the cells and update the fields
        // Ex update
        amrex::ParallelFor(tex, [=] AMREX_GPU_DEVICE (int i, int j, int k){

            // Skip field push in the embedded boundaries
            if (update_Ex_arr && update_Ex_arr(i, j, k) == 0) { return; }

            // Interpolate conductivity, sigma, to Ex position on the grid
            amrex::Real const sigma_interp = ablastr::coarsen::sample::Interp(sigma_arr, sigma_stag,
                                                                                Ex_stag, macro_cr, i, j, k, scomp);
            // Interpolated permittivity, epsilon, to Ex position on the grid
            amrex::Real const epsilon_interp = ablastr::coarsen::sample::Interp(eps_arr, epsilon_stag,
                                                                                Ex_stag, macro_cr, i, j, k, scomp);
            const amrex::Real alpha = T_MacroAlgo::alpha( sigma_interp, epsilon_interp, dt);
            const amrex::Real beta = T_MacroAlgo::beta( sigma_interp, epsilon_interp, dt);
            Ex(i, j, k) = alpha * Ex(i, j, k)
                        + beta * ( - T_Algo::DownwardDz(Hy, coefs_z, n_coefs_z, i, j, k,0)
                                    + T_Algo::DownwardDy(Hz, coefs_y, n_coefs_y, i, j, k,0)
                                    ) - beta * jx(i, j, k);
        });

        // Ey update
        amrex::ParallelFor(tey, [=] AMREX_GPU_DEVICE (int i, int j, int k){

            // Skip field push in the embedded boundaries
            if (update_Ey_arr && update_Ey_arr(i, j, k) == 0) { return; }

            // Interpolate conductivity, sigma, to Ey position on the grid
            amrex::Real const sigma_interp = ablastr::coarsen::sample::Interp(sigma_arr, sigma_stag,
                                                                                Ey_stag, macro_cr, i, j, k, scomp);
            // Interpolated permittivity, epsilon, to Ey position on the grid
            amrex::Real const epsilon_interp = ablastr::coarsen::sample::Interp(eps_arr, epsilon_stag,
                                                                                Ey_stag, macro_cr, i, j, k, scomp);
            const amrex::Real alpha = T_MacroAlgo::alpha( sigma_interp, epsilon_interp, dt);
            const amrex::Real beta = T_MacroAlgo::beta( sigma_interp, epsilon_interp, dt);

            Ey(i, j, k) = alpha * Ey(i, j, k)
                        + beta * ( - T_Algo::DownwardDx(Hz, coefs_x, n_coefs_x, i, j, k,0)
                                    + T_Algo::DownwardDz(Hx, coefs_z, n_coefs_z, i, j, k,0)
                                    ) - beta * jy(i, j, k);
        });

        // Ez update
        amrex::ParallelFor(tez, [=] AMREX_GPU_DEVICE (int i, int j, int k){

            // Skip field push in the embedded boundaries
            if (update_Ez_arr && update_Ez_arr(i, j, k) == 0) { return; }

            // Interpolate conductivity, sigma, to Ez position on the grid
            amrex::Real const sigma_interp = ablastr::coarsen::sample::Interp(sigma_arr, sigma_stag,
                                                                                Ez_stag, macro_cr, i, j, k, scomp);
            // Interpolated permittivity, epsilon, to Ez position on the grid
            amrex::Real const epsilon_interp = ablastr::coarsen::sample::Interp(eps_arr, epsilon_stag,
                                                                                Ez_stag, macro_cr, i, j, k, scomp);
            const amrex::Real alpha = T_MacroAlgo::alpha( sigma_interp, epsilon_interp, dt);
            const amrex::Real beta = T_MacroAlgo::beta( sigma_interp, epsilon_interp, dt);

            Ez(i, j, k) = alpha * Ez(i, j, k)
                        + beta * ( - T_Algo::DownwardDy(Hx, coefs_y, n_coefs_y, i, j, k,0)
                                    + T_Algo::DownwardDx(Hy, coefs_x, n_coefs_x, i, j, k,0)
                                    ) - beta * jz(i, j, k);
        });
    }
}

#elif defined(WARPX_DIM_RZ)

template<typename T_Algo, typename T_MacroAlgo>
void FiniteDifferenceSolver::MacroscopicEvolveECylindrical (
    ablastr::fields::VectorField const& Efield,
    ablastr::fields::VectorField const& Bfield,
    ablastr::fields::VectorField const& Jfield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    amrex::Real const dt,
    std::unique_ptr<MacroscopicProperties> const& macroscopic_properties)
{
    // In RZ, the medium is assumed to be axisymmetric: sigma and epsilon are
    // single-component MultiFabs, and the same coefficients apply to all
    // azimuthal modes. The permeability is that of vacuum (checked in
    // MacroscopicProperties::InitData), so that H = B/mu0.
    amrex::MultiFab& sigma_mf = macroscopic_properties->getsigma_mf();
    amrex::MultiFab& epsilon_mf = macroscopic_properties->getepsilon_mf();

    amrex::GpuArray<int, 3> const& sigma_stag = macroscopic_properties->sigma_IndexType;
    amrex::GpuArray<int, 3> const& epsilon_stag = macroscopic_properties->epsilon_IndexType;
    amrex::GpuArray<int, 3> const& macro_cr     = macroscopic_properties->macro_cr_ratio;
    amrex::GpuArray<int, 3> const& Er_stag = macroscopic_properties->Ex_IndexType;
    amrex::GpuArray<int, 3> const& Et_stag = macroscopic_properties->Ey_IndexType;
    amrex::GpuArray<int, 3> const& Ez_stag = macroscopic_properties->Ez_IndexType;

    Real constexpr inv_mu0 = 1._rt / PhysConst::mu0;

    // Loop through the grids, and over the tiles within each grid
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Efield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {

        // Extract field data for this grid/tile
        Array4<Real> const& Er = Efield[0]->array(mfi);
        Array4<Real> const& Etheta = Efield[1]->array(mfi);
        Array4<Real> const& Ez = Efield[2]->array(mfi);
        Array4<Real> const& Br = Bfield[0]->array(mfi);
        Array4<Real> const& Btheta = Bfield[1]->array(mfi);
        Array4<Real> const& Bz = Bfield[2]->array(mfi);
        Array4<Real> const& jr = Jfield[0]->array(mfi);
        Array4<Real> const& jtheta = Jfield[1]->array(mfi);
        Array4<Real> const& jz = Jfield[2]->array(mfi);

        // Extract structures indicating whether the E field should be updated
        amrex::Array4<int> update_Er_arr, update_Etheta_arr, update_Ez_arr;
        if (EB::enabled()) {
            update_Er_arr = eb_update_E[0]->array(mfi);
            update_Etheta_arr = eb_update_E[1]->array(mfi);
            update_Ez_arr = eb_update_E[2]->array(mfi);
        }

        amrex::Array4<amrex::Real> const& sigma_arr = sigma_mf.array(mfi);
        amrex::Array4<amrex::Real> const& eps_arr = epsilon_mf.array(mfi);

        // Extract stencil coefficients
        Real const * const AMREX_RESTRICT coefs_r = m_stencil_coefs_r.dataPtr();
        auto const n_coefs_r = static_cast<int>(m_stencil_coefs_r.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        auto const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        // Extract cylindrical specific parameters
        Real const dr = m_dr;
        int const nmodes = m_nmodes;
        Real const rmin = m_rmin;

        // Extract tileboxes for which to loop
        Box const& ter  = mfi.tilebox(Efield[0]->ixType().toIntVect());
        Box const& tet  = mfi.tilebox(Efield[1]->ixType().toIntVect());
        Box const& tez  = mfi.tilebox(Efield[2]->ixType().toIntVect());

        // starting component to interpolate macro properties to Er, Etheta, Ez locations
        int const scomp = 0;

        // Loop over the cells and update the fields.
        // The update is E^{n+1} = alpha E^n + beta (curl(B)/mu0 - J), where the
        // curl is computed as in FiniteDifferenceSolver::EvolveECylindrical.
        amrex::ParallelFor(ter, tet, tez,

            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field push in the embedded boundaries
                if (update_Er_arr && update_Er_arr(i, j, 0) == 0) { return; }

                Real const sigma_interp = ablastr::coarsen::sample::Interp(sigma_arr, sigma_stag,
                                                                           Er_stag, macro_cr, i, j, 0, scomp);
                Real const epsilon_interp = ablastr::coarsen::sample::Interp(eps_arr, epsilon_stag,
                                                                             Er_stag, macro_cr, i, j, 0, scomp);
                Real const alpha = T_MacroAlgo::alpha(sigma_interp, epsilon_interp, dt);
                Real const beta = T_MacroAlgo::beta(sigma_interp, epsilon_interp, dt);

                Real const r = rmin + (i + 0.5_rt)*dr; // r on cell-centered point (Er is cell-centered in r)
                Er(i, j, 0, 0) = alpha * Er(i, j, 0, 0) + beta * (
                    - T_Algo::DownwardDz(Btheta, coefs_z, n_coefs_z, i, j, 0, 0) * inv_mu0
                    - jr(i, j, 0, 0) ); // Mode m=0
                for (int m=1; m<nmodes; m++) { // Higher-order modes
                    Er(i, j, 0, 2*m-1) = alpha * Er(i, j, 0, 2*m-1) + beta * (
                        ( - T_Algo::DownwardDz(Btheta, coefs_z, n_coefs_z, i, j, 0, 2*m-1)
                          + m * Bz(i, j, 0, 2*m  )/r ) * inv_mu0
                        - jr(i, j, 0, 2*m-1) );  // Real part
                    Er(i, j, 0, 2*m  ) = alpha * Er(i, j, 0, 2*m  ) + beta * (
                        ( - T_Algo::DownwardDz(Btheta, coefs_z, n_coefs_z, i, j, 0, 2*m  )
                          - m * Bz(i, j, 0, 2*m-1)/r ) * inv_mu0
                        - jr(i, j, 0, 2*m  ) ); // Imaginary part
                }
            },

            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field push in the embedded boundaries
                if (update_Etheta_arr && update_Etheta_arr(i, j, 0) == 0) { return; }

                Real const r = rmin + i*dr; // r on a nodal grid (Etheta is nodal in r)
                if (r != 0) { // Off-axis, regular Maxwell equations
                    Real const sigma_interp = ablastr::coarsen::sample::Interp(sigma_arr, sigma_stag,
                                                                               Et_stag, macro_cr, i, j, 0, scomp);
                    Real const epsilon_interp = ablastr::coarsen::sample::Interp(eps_arr, epsilon_stag,
                                                                                 Et_stag, macro_cr, i, j, 0, scomp);
                    Real const alpha = T_MacroAlgo::alpha(sigma_interp, epsilon_interp, dt);
                    Real const beta = T_MacroAlgo::beta(sigma_interp, epsilon_interp, dt);

                    for (int comp=0; comp<2*nmodes-1; comp++) { // All modes, real and imaginary parts
                        Etheta(i, j, 0, comp) = alpha * Etheta(i, j, 0, comp) + beta * (
                            ( - T_Algo::DownwardDr(Bz, coefs_r, n_coefs_r, i, j, 0, comp)
                              + T_Algo::DownwardDz(Br, coefs_z, n_coefs_z, i, j, 0, comp) ) * inv_mu0
                            - jtheta(i, j, 0, comp) );
                    }
                } else { // r==0: on-axis corrections, same as in EvolveECylindrical
                    // Ensure that Etheta remains 0 on axis (except for m=1)
                    Etheta(i, j, 0, 0) = 0.; // Mode m=0
                    for (int m=1; m<nmodes; m++) { // Higher-order modes
                        if (m == 1){
                            // Etheta(r=0,m=1) = -i*Er(r=0,m=1), so that the fields
                            // are independent of theta on axis
                            Etheta(i,j,0,2*m-1) =  Er(i,j,0,2*m  );
                            Etheta(i,j,0,2*m  ) = -Er(i,j,0,2*m-1);
                        } else {
                            Etheta(i, j, 0, 2*m-1) = 0.;
                            Etheta(i, j, 0, 2*m  ) = 0.;
                        }
                    }
                }
            },

            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field push in the embedded boundaries
                if (update_Ez_arr && update_Ez_arr(i, j, 0) == 0) { return; }

                Real const sigma_interp = ablastr::coarsen::sample::Interp(sigma_arr, sigma_stag,
                                                                           Ez_stag, macro_cr, i, j, 0, scomp);
                Real const epsilon_interp = ablastr::coarsen::sample::Interp(eps_arr, epsilon_stag,
                                                                             Ez_stag, macro_cr, i, j, 0, scomp);
                Real const alpha = T_MacroAlgo::alpha(sigma_interp, epsilon_interp, dt);
                Real const beta = T_MacroAlgo::beta(sigma_interp, epsilon_interp, dt);

                Real const r = rmin + i*dr; // r on a nodal grid (Ez is nodal in r)
                if (r != 0) { // Off-axis, regular Maxwell equations
                    Ez(i, j, 0, 0) = alpha * Ez(i, j, 0, 0) + beta * (
                        T_Algo::DownwardDrr_over_r(Btheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 0) * inv_mu0
                        - jz(i, j, 0, 0) ); // Mode m=0
                    for (int m=1 ; m<nmodes ; m++) { // Higher-order modes
                        Ez(i, j, 0, 2*m-1) = alpha * Ez(i, j, 0, 2*m-1) + beta * (
                            ( - m * Br(i, j, 0, 2*m  )/r
                              + T_Algo::DownwardDrr_over_r(Btheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 2*m-1) ) * inv_mu0
                            - jz(i, j, 0, 2*m-1) ); // Real part
                        Ez(i, j, 0, 2*m  ) = alpha * Ez(i, j, 0, 2*m  ) + beta * (
                            ( m * Br(i, j, 0, 2*m-1)/r
                              + T_Algo::DownwardDrr_over_r(Btheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 2*m  ) ) * inv_mu0
                            - jz(i, j, 0, 2*m  ) ); // Imaginary part
                    }
                } else { // r==0: on-axis corrections
                    // For m==0, Btheta is linear in r, for small r
                    // Therefore, the formula below regularizes the singularity
                    Ez(i, j, 0, 0) = alpha * Ez(i, j, 0, 0) + beta * (
                        4*Btheta(i, j, 0, 0)/dr * inv_mu0 // regularization
                        - jz(i, j, 0, 0) );
                    // Ensure that Ez remains 0 for higher-order modes
                    for (int m=1; m<nmodes; m++) {
                        Ez(i, j, 0, 2*m-1) = 0.;
                        Ez(i, j, 0, 2*m  ) = 0.;
                    }
                }
            }

        ); // end of loop over cells
    } // end of loop over grid/tiles
}

#endif
