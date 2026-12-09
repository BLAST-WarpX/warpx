/* Copyright 2019-2024 Arianna Formenti, Remi Lehe
 *
 * This file is part of ABLASTR.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "IntegratedGreenFunctionSolver.H"

#include <ablastr/constant.H>
#include <ablastr/warn_manager/WarnManager.H>

#include <AMReX_Arena.H>
#include <AMReX_Array4.H>
#include <AMReX_BaseFab.H>
#include <AMReX_BLassert.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Config.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FabArray.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_FFT.H>
#include <AMReX_GpuControl.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IntVect.H>
#include <AMReX_MFIter.H>
#include <AMReX_MLLinOp.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

namespace ablastr::fields {

void
computePhiIGF ( amrex::MultiFab const & rho,
                amrex::MultiFab & phi,
                std::array<amrex::Real, 3> const & cell_size,
                bool const is_igf_2d_slices)
{
    using namespace amrex::literals;

    BL_PROFILE("ablastr::fields::computePhiIGF");

    // Define box that encompasses the valid (nodal) domain of the source.
    //   Note: we intentionally do NOT grow by phi.nGrowVect() here.
    //   Guard/ghost values of phi are filled by the caller later on,
    //   e.g., in FillBoundary.
    amrex::Box const domain = rho.boxArray().minimalBox();

    int nprocs = amrex::ParallelDescriptor::NProcs();
    {
        amrex::ParmParse pp("ablastr");
        pp.queryAdd("nprocs_igf_fft", nprocs);
        nprocs = std::max(1,std::min(nprocs, amrex::ParallelDescriptor::NProcs()));
    }

    static std::unique_ptr<amrex::FFT::OpenBCSolver<amrex::Real>> obc_solver;
    if (!obc_solver) {
        amrex::ExecOnFinalize([&] () { obc_solver.reset(); });
    }
    if (!obc_solver || obc_solver->Domain() != domain) {
        amrex::FFT::Info info{};
        if (is_igf_2d_slices) { info.setTwoDMode(true); } // do 2D FFTs
        info.setNumProcs(nprocs);
        obc_solver = std::make_unique<amrex::FFT::OpenBCSolver<amrex::Real>>(domain, info);
    }

    auto const& lo = domain.smallEnd();
    amrex::Real const dx = cell_size[0];
    amrex::Real const dy = cell_size[1];
    amrex::Real const dz = cell_size[2];

    // A cell corner is shared by the cells around it, so the integrated potential is
    // computed once per corner and stored, for the cells this process needs.
    amrex::Box corner_box = obc_solver->greensFunctionBox();
    amrex::FArrayBox corner_potential;
    amrex::Real const fac = 1._rt/(4._rt*ablastr::constant::math::pi*ablastr::constant::SI::epsilon_0);

    if (!is_igf_2d_slices){
        // fully 3D solver

        // Element (i,j,k) is for the corner of cell (i,j,k) at +dx/2, +dy/2, +dz/2.
        if (corner_box.ok()) {
            corner_box.setSmall(corner_box.smallEnd() - 1);
            corner_potential.resize(corner_box, 1, amrex::The_Async_Arena());
            auto const& pot = corner_potential.array();
            amrex::ParallelForOMP(corner_box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                amrex::Real const x = (i - lo[0] + 0.5_rt)*dx;
                amrex::Real const y = (j - lo[1] + 0.5_rt)*dy;
                amrex::Real const z = (k - lo[2] + 0.5_rt)*dz;

                pot(i,j,k) = IntegratedPotential3D(x, y, z);
            });
        }

        auto const& pot = corner_potential.const_array();
        obc_solver->setGreensFunction(
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::Real
        {
            // Returns the value of the Integrated Green Function (IGF),
            // which can be expressed as a signed sum over the eight corners of the cell
            return fac * (
                  pot(i  ,j  ,k  )
                - pot(i-1,j  ,k  )
                - pot(i  ,j-1,k  )
                + pot(i-1,j-1,k  )
                - pot(i  ,j  ,k-1)
                + pot(i-1,j  ,k-1)
                + pot(i  ,j-1,k-1)
                - pot(i-1,j-1,k-1)
                );
        });
    }else{
        // 2D sliced solver

        // Element (i,j,k) is for the corner of cell (i,j) at +dx/2, +dy/2.
        // The solver's z index k does not matter here.
        if (corner_box.ok()) {
            corner_box.growLo(0, 1).growLo(1, 1);
            corner_potential.resize(corner_box, 1, amrex::The_Async_Arena());
            auto const& pot = corner_potential.array();
            amrex::ParallelForOMP(corner_box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                amrex::Real const x = (i - lo[0] + 0.5_rt)*dx;
                amrex::Real const y = (j - lo[1] + 0.5_rt)*dy;

                pot(i,j,k) = IntegratedPotential2D(x, y);
            });
        }

        auto const& pot = corner_potential.const_array();
        obc_solver->setGreensFunction(
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::Real
        {
            // Returns the value of the Integrated Green Function (IGF),
            // which can be expressed as a signed sum over the four corners of the cell
            return fac * (
                  pot(i  ,j  ,k)
                - pot(i  ,j-1,k)
                - pot(i-1,j  ,k)
                + pot(i-1,j-1,k)
                );
        });
    }

    obc_solver->solve(phi, rho);
} // computePhiIGF

} // namespace ablastr::fields
