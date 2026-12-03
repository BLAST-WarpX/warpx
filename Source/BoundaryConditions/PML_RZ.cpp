/* Copyright 2021 David Grote
 *
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "PML_RZ.H"

#include "BoundaryConditions/PML_RZ.H"
#include "Fields.H"
#ifdef WARPX_USE_FFT
#   include "FieldSolver/SpectralSolver/SpectralFieldDataRZ.H"
#endif
#include "Utils/WarpXConst.H"

#include <ablastr/utils/Communication.H>

#include <AMReX.H>
#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_BoxList.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_Geometry.H>
#include <AMReX_IndexType.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>
#include <AMReX_RealVect.H>
#include <AMReX_VisMF.H>

#include <cmath>
#include <memory>

using namespace amrex::literals;
using warpx::fields::FieldType;
using ablastr::fields::Direction;

PML_RZ::PML_RZ (int lev, amrex::BoxArray const& grid_ba, amrex::DistributionMapping const& grid_dm,
                amrex::Geometry const* geom, ablastr::fields::MultiFabRegister& fields,
                int ncell, int do_pml_in_domain)
    : m_ncell(ncell),
      m_do_pml_in_domain(do_pml_in_domain),
      m_geom(geom)
{
    using ablastr::fields::Direction;

    amrex::MultiFab const& Er_fp = *fields.get(FieldType::Efield_fp, Direction{0}, lev);
    amrex::MultiFab const& Et_fp = *fields.get(FieldType::Efield_fp, Direction{1}, lev);
    amrex::BoxArray const ba_Er = amrex::convert(grid_ba, Er_fp.ixType().toIntVect());
    amrex::BoxArray const ba_Et = amrex::convert(grid_ba, Et_fp.ixType().toIntVect());
    fields.alloc_init(FieldType::pml_E_fp, Direction{0}, lev, ba_Er, grid_dm, Er_fp.nComp(), Er_fp.nGrowVect(), 0.0_rt);
    fields.alloc_init(FieldType::pml_E_fp, Direction{1}, lev, ba_Et, grid_dm, Et_fp.nComp(), Et_fp.nGrowVect(), 0.0_rt);

    amrex::MultiFab const& Br_fp = *fields.get(FieldType::Bfield_fp,Direction{0},lev);
    amrex::MultiFab const& Bt_fp = *fields.get(FieldType::Bfield_fp,Direction{1},lev);
    amrex::BoxArray const ba_Br = amrex::convert(grid_ba, Br_fp.ixType().toIntVect());
    amrex::BoxArray const ba_Bt = amrex::convert(grid_ba, Bt_fp.ixType().toIntVect());
    fields.alloc_init(FieldType::pml_B_fp, Direction{0}, lev, ba_Br, grid_dm, Br_fp.nComp(), Br_fp.nGrowVect(), 0.0_rt);
    fields.alloc_init(FieldType::pml_B_fp, Direction{1}, lev, ba_Bt, grid_dm, Bt_fp.nComp(), Bt_fp.nGrowVect(), 0.0_rt);

}

void
PML_RZ::FillCornersMF (amrex::MultiFab& mf, amrex::Periodicity const& period)
{
    // Same technique as the PMLRZ_flag block of shiftMF (Utils/WarpXMovingWindow.cpp):
    // alias mf with a MultiFab whose boxes are grown radially by the radial guard cells,
    // so that those cells become "valid", then FillBoundary fills the longitudinal guard
    // cells of the whole radial extent, corners included, from the neighbouring boxes.
    amrex::BoxArray const& ba = mf.boxArray();
    amrex::IntVect const& ng = mf.nGrowVect();
    if (ng[0] == 0 || ng[1] == 0) { return; }

    amrex::BoxList bl(ba.ixType());
    auto const ba_size = static_cast<int>(ba.size());
    for (int i = 0; i < ba_size; ++i) {
        bl.push_back(amrex::grow(ba[i], 0, ng[0]));
    }
    amrex::BoxArray const rba(std::move(bl));
    amrex::MultiFab rmf(rba, mf.DistributionMap(), mf.nComp(), amrex::IntVect(0, ng[1]),
                        amrex::MFInfo().SetAlloc(false));
    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
        rmf.setFab(mfi, amrex::FArrayBox(mf[mfi], amrex::make_alias, 0, mf.nComp()));
    }
    rmf.FillBoundary(period);
}

void
PML_RZ::FillCorners (ablastr::fields::MultiFabRegister& fields, int lev) const
{
    using ablastr::fields::Direction;
    amrex::Periodicity const& period = m_geom->periodicity();
    for (int dim = 0; dim < 3; ++dim) {
        FillCornersMF(*fields.get(FieldType::Efield_fp, Direction{dim}, lev), period);
        FillCornersMF(*fields.get(FieldType::Bfield_fp, Direction{dim}, lev), period);
    }
    for (int dim = 0; dim < 2; ++dim) {
        FillCornersMF(*fields.get(FieldType::pml_E_fp, Direction{dim}, lev), period);
        FillCornersMF(*fields.get(FieldType::pml_B_fp, Direction{dim}, lev), period);
    }
}

void
PML_RZ::ApplyDamping (amrex::MultiFab* Et_fp, amrex::MultiFab* Ez_fp,
                      amrex::MultiFab* Bt_fp, amrex::MultiFab* Bz_fp,
                      amrex::Real dt, ablastr::fields::MultiFabRegister& fields)
{
    using ablastr::fields::Direction;

    amrex::Real const dr = m_geom->CellSize(0);
    amrex::Real const cdt_over_dr = PhysConst::c*dt/dr;

    amrex::MultiFab* pml_Et = fields.get(FieldType::pml_E_fp, Direction{1}, 0);
    amrex::MultiFab* pml_Bt = fields.get(FieldType::pml_B_fp, Direction{1}, 0);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( amrex::MFIter mfi(*Et_fp, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        amrex::Array4<amrex::Real> const& Et_arr = Et_fp->array(mfi);
        amrex::Array4<amrex::Real> const& Ez_arr = Ez_fp->array(mfi);
        amrex::Array4<amrex::Real> const& Bt_arr = Bt_fp->array(mfi);
        amrex::Array4<amrex::Real> const& Bz_arr = Bz_fp->array(mfi);

        amrex::Array4<amrex::Real> const& pml_Et_arr = pml_Et->array(mfi);
        amrex::Array4<amrex::Real> const& pml_Bt_arr = pml_Bt->array(mfi);

        // Tilebox including the guard cells at the edges of the valid box
        // (Et, Ez, Bt and Bz have the same index type)
        amrex::Box tilebox = mfi.tilebox(Et_fp->ixType().toIntVect(), Et_fp->nGrowVect());

        // Box for the whole simulation domain
        amrex::Box const& domain = m_geom->Domain();
        int const nr_domain = domain.bigEnd(0);

        // Set tilebox to only include the upper radial cells
        int const nr_damp = m_ncell;
        int const nr_damp_min = (m_do_pml_in_domain)?(nr_domain - nr_damp):(nr_domain);
        tilebox.setSmall(0, amrex::max(tilebox.smallEnd(0), nr_damp_min + 1));
        if (!tilebox.ok()) { continue; }

        amrex::ParallelFor( tilebox, Et_fp->nComp(),
            [=] AMREX_GPU_DEVICE (int i, int j, int k, int icomp)
            {
                auto const rr = static_cast<amrex::Real>(i - nr_damp_min);
                amrex::Real const wr = rr/nr_damp;
                amrex::Real const damp_factor = std::exp( -4._rt * cdt_over_dr * wr*wr );

                // Substract the theta PML fields from the regular theta fields
                Et_arr(i,j,k,icomp) -= pml_Et_arr(i,j,k,icomp);
                Bt_arr(i,j,k,icomp) -= pml_Bt_arr(i,j,k,icomp);
                // Damp the theta PML fields
                pml_Et_arr(i,j,k,icomp) *= damp_factor;
                pml_Bt_arr(i,j,k,icomp) *= damp_factor;
                // Add the theta PML fields back to the regular theta fields
                Et_arr(i,j,k,icomp) += pml_Et_arr(i,j,k,icomp);
                Bt_arr(i,j,k,icomp) += pml_Bt_arr(i,j,k,icomp);
                // Damp the z fields
                Bz_arr(i,j,k,icomp) *= damp_factor;
                Ez_arr(i,j,k,icomp) *= damp_factor;
            });
    }
}

void
PML_RZ::FillBoundaryE (ablastr::fields::MultiFabRegister& fields, PatchType patch_type,
    const bool do_single_precision_comms, const std::optional<bool> nodal_sync)
{
    using ablastr::fields::Direction;

    amrex::MultiFab * pml_Er = fields.get(FieldType::pml_E_fp, Direction{0}, 0);
    amrex::MultiFab * pml_Et = fields.get(FieldType::pml_E_fp, Direction{1}, 0);

    if (patch_type == PatchType::fine && pml_Er->nGrowVect().max() > 0)
    {
        amrex::Periodicity const& period = m_geom->periodicity();
        const amrex::Vector<amrex::MultiFab*> mf = {pml_Er, pml_Et};
        ablastr::utils::communication::FillBoundary(mf, do_single_precision_comms, period, nodal_sync);
    }
}

void
PML_RZ::FillBoundaryB (ablastr::fields::MultiFabRegister& fields, PatchType patch_type,
    const bool do_single_precision_comms, const std::optional<bool> nodal_sync)
{
    if (patch_type == PatchType::fine)
    {
        using ablastr::fields::Direction;

        amrex::MultiFab * pml_Br = fields.get(FieldType::pml_B_fp, Direction{0}, 0);
        amrex::MultiFab * pml_Bt = fields.get(FieldType::pml_B_fp, Direction{1}, 0);

        amrex::Periodicity const& period = m_geom->periodicity();
        const amrex::Vector<amrex::MultiFab*> mf = {pml_Br, pml_Bt};
        ablastr::utils::communication::FillBoundary(mf, do_single_precision_comms, period, nodal_sync);
    }
}

void
PML_RZ::CheckPoint (ablastr::fields::MultiFabRegister& fields, std::string const& dir) const
{
    using ablastr::fields::Direction;

    if (fields.has(FieldType::pml_E_fp, Direction{0}, 0)) {
        amrex::VisMF::AsyncWrite(*fields.get(FieldType::pml_E_fp, Direction{0}, 0), dir+"_Er_fp");
        amrex::VisMF::AsyncWrite(*fields.get(FieldType::pml_E_fp, Direction{1}, 0), dir+"_Et_fp");
        amrex::VisMF::AsyncWrite(*fields.get(FieldType::pml_B_fp, Direction{0}, 0), dir+"_Br_fp");
        amrex::VisMF::AsyncWrite(*fields.get(FieldType::pml_B_fp, Direction{1}, 0), dir+"_Bt_fp");
    }
}

void
PML_RZ::Restart (ablastr::fields::MultiFabRegister& fields, std::string const& dir)
{
    using ablastr::fields::Direction;

    if (fields.has(FieldType::pml_E_fp, Direction{0}, 0)) {
        amrex::VisMF::Read(*fields.get(FieldType::pml_E_fp, Direction{0}, 0), dir+"_Er_fp");
        amrex::VisMF::Read(*fields.get(FieldType::pml_E_fp, Direction{1}, 0), dir+"_Et_fp");
        amrex::VisMF::Read(*fields.get(FieldType::pml_B_fp, Direction{0}, 0), dir+"_Br_fp");
        amrex::VisMF::Read(*fields.get(FieldType::pml_B_fp, Direction{1}, 0), dir+"_Bt_fp");
    }
}

#ifdef WARPX_USE_FFT
void
PML_RZ::PushPSATD (int lev, ablastr::fields::MultiFabRegister& fields, SpectralSolverRZ& spec_solver)
{
    using ablastr::fields::Direction;

    SpectralFieldIndex const& Idx = spec_solver.m_spectral_index;
    amrex::MultiFab * pml_Er = fields.get(FieldType::pml_E_fp, Direction{0}, 0);
    amrex::MultiFab * pml_Et = fields.get(FieldType::pml_E_fp, Direction{1}, 0);
    amrex::MultiFab * pml_Br = fields.get(FieldType::pml_B_fp, Direction{0}, 0);
    amrex::MultiFab * pml_Bt = fields.get(FieldType::pml_B_fp, Direction{1}, 0);

    // Perform forward Fourier transforms
    spec_solver.ForwardTransform(lev, *pml_Er, Idx.Er_pml, *pml_Et, Idx.Et_pml);
    spec_solver.ForwardTransform(lev, *pml_Br, Idx.Br_pml, *pml_Bt, Idx.Bt_pml);

    // Advance fields in spectral space
    bool const doing_pml = true;
    spec_solver.pushSpectralFields(doing_pml);

    // Perform backward Fourier transforms
    spec_solver.BackwardTransform(lev, *pml_Er, Idx.Er_pml, *pml_Et, Idx.Et_pml);
    spec_solver.BackwardTransform(lev, *pml_Br, Idx.Br_pml, *pml_Bt, Idx.Bt_pml);
}

#endif
