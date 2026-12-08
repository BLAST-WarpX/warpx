/* This file is part of WarpX.
 *
 * Authors: Roelof Groenewald
 * License: BSD-3-Clause-LBNL
 */

#include "JFunctor.H"

#include "Fields.H"
#include "Parallelization/WarpXSumGuardCells.H"
#include "Particles/MultiParticleContainer.H"
#include "Particles/WarpXParticleContainer.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "WarpX.H"

#include <ablastr/fields/MultiFabRegister.H>
#include <ablastr/utils/Communication.H>

#include <AMReX.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace amrex::literals;
using warpx::fields::FieldType;

namespace
{
    /** Momenta (ux, uy, uz) of one species on one level, saved tile by tile. */
    using SavedMomenta = std::map<std::pair<int,int>,
                                  std::array<amrex::Gpu::DeviceVector<amrex::ParticleReal>, 3>>;

    constexpr std::array<int, 3> momentum_comps {PIdx::ux, PIdx::uy, PIdx::uz};

    SavedMomenta
    SaveMomenta (WarpXParticleContainer& pc, int lev)
    {
        SavedMomenta saved;
        for (auto& [key, ptile] : pc.GetParticles(lev)) {
            auto& soa = ptile.GetStructOfArrays();
            auto& dst = saved[key];
            for (int i = 0; i < 3; ++i) {
                auto const& u = soa.GetRealData(momentum_comps[i]);
                dst[i].resize(u.size());
                amrex::Gpu::copyAsync(amrex::Gpu::deviceToDevice, u.begin(), u.end(), dst[i].begin());
            }
        }
        amrex::Gpu::streamSynchronize();
        return saved;
    }

    void
    RestoreMomenta (WarpXParticleContainer& pc, int lev, SavedMomenta const& saved)
    {
        for (auto& [key, ptile] : pc.GetParticles(lev)) {
            auto& soa = ptile.GetStructOfArrays();
            auto const& src = saved.at(key);
            for (int i = 0; i < 3; ++i) {
                auto& u = soa.GetRealData(momentum_comps[i]);
                WARPX_ALWAYS_ASSERT_WITH_MESSAGE(u.size() == src[i].size(),
                    "JFunctor: particle count changed while computing per-species current");
                amrex::Gpu::copyAsync(amrex::Gpu::deviceToDevice, src[i].begin(), src[i].end(), u.begin());
            }
        }
        amrex::Gpu::streamSynchronize();
    }
}

JFunctor::JFunctor (const int dir, int lev,
                   amrex::IntVect crse_ratio,
                   bool convertRZmodes2cartesian,
                   bool deposit_current,
                   int ncomp, int species_index)
    : ComputeDiagFunctor((species_index >= 0) ? 3*ncomp : ncomp, crse_ratio), m_dir(dir), m_lev(lev),
      m_convertRZmodes2cartesian(convertRZmodes2cartesian),
      m_deposit_current(deposit_current),
      m_species_index(species_index),
      m_ncomp_per_dir(ncomp)
{ }

std::vector<std::string>
JFunctor::DirectionNames ()
{
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
    return {"r", "t", "z"};
#elif defined(WARPX_DIM_RSPHERE)
    return {"r", "t", "p"};
#else
    return {"x", "y", "z"};
#endif
}

void
JFunctor::operator() (amrex::MultiFab& mf_dst, int dcomp, const int /*i_buffer*/) const
{
    using ablastr::fields::Direction;

    auto& warpx = WarpX::GetInstance();

    if (m_species_index >= 0) {
        // Per-species current: deposit one species into temporary MultiFabs shaped
        // like current_fp, which holds the total current used by the field solver,
        // and write all three directions.
        std::array<amrex::MultiFab, 3> tmp_j;
        for (int idim = 0; idim < 3; ++idim) {
            amrex::MultiFab const& live_j =
                *warpx.m_fields.get(FieldType::current_fp, Direction{idim}, m_lev);
            tmp_j[idim].define(live_j.boxArray(), live_j.DistributionMap(),
                               live_j.nComp(), live_j.nGrowVect());
            tmp_j[idim].setVal(0.0_rt);
        }
        ablastr::fields::MultiLevelVectorField const jspec {
            ablastr::fields::VectorField{ &tmp_j[0], &tmp_j[1], &tmp_j[2] }
        };

        auto& pc = warpx.GetPartContainer().GetParticleContainer(m_species_index);
        amrex::Real const dt = warpx.getdt(m_lev);

        // Deposit at the time of the diagnostic, t^n, like the other fields:
        // positions and momenta at t^n, relative_time = 0. (The total j is the
        // current of the last step, centered at t^{n-1/2}.) With the explicit
        // scheme, the momenta lag the positions by dt/2 unless they were
        // synchronized for the diagnostics: push them forward by dt/2, as the
        // synchronization does, and restore the saved values afterwards, so that
        // the simulation is unchanged by this diagnostic.
        bool const push_momenta = (warpx.evolve_scheme == EvolveScheme::Explicit)
                                  && !warpx.getis_synchronized();
        SavedMomenta saved;
        if (push_momenta) {
            saved = SaveMomenta(pc, m_lev);
            warpx.PrepareFieldsForMomentumPush();
            pc.PushP(m_lev, 0.5_rt*dt,
                *warpx.m_fields.get(FieldType::Efield_aux, Direction{0}, m_lev),
                *warpx.m_fields.get(FieldType::Efield_aux, Direction{1}, m_lev),
                *warpx.m_fields.get(FieldType::Efield_aux, Direction{2}, m_lev),
                *warpx.m_fields.get(FieldType::Bfield_aux, Direction{0}, m_lev),
                *warpx.m_fields.get(FieldType::Bfield_aux, Direction{1}, m_lev),
                *warpx.m_fields.get(FieldType::Bfield_aux, Direction{2}, m_lev),
                MomentumPushType::Full);
        }
        pc.DepositCurrent(jspec, dt, 0.0_rt);
        if (push_momenta) {
            RestoreMomenta(pc, m_lev, saved);
        }

        // Same post-processing as the total current, except the filter: sum the
        // guard cells, apply the field boundary conditions and, in RZ, the
        // inverse cell-volume scaling.
        for (auto& J : tmp_j) {
            WarpXSumGuardCells(J, warpx.Geom(m_lev).periodicity(), J.nGrowVect(), 0, J.nComp());
        }
        warpx.FinalizeJOnLevel(m_lev, &tmp_j[0], &tmp_j[1], &tmp_j[2], PatchType::fine);

        for (int idim = 0; idim < 3; ++idim) {
            InterpolateMFForDiag(
                mf_dst, tmp_j[idim], dcomp + idim*m_ncomp_per_dir,
                warpx.DistributionMap(m_lev), m_convertRZmodes2cartesian, m_ncomp_per_dir);
        }
        return;
    }

    /** pointer to source multifab (can be multi-component) */
    amrex::MultiFab* m_mf_src = warpx.m_fields.get(FieldType::current_fp,Direction{m_dir},m_lev);

    // Deposit current if no solver or the electrostatic solver is being used
    if (m_deposit_current)
    {
        // allocate temporary multifab to deposit current density into
        ablastr::fields::MultiLevelVectorField current_fp_temp {
            warpx.m_fields.get_alldirs(FieldType::current_fp, m_lev)
        };

        auto& mypc = warpx.GetPartContainer();
        mypc.DepositCurrent(current_fp_temp, warpx.getdt(m_lev), 0.0);

        // Sum deposited guard contributions without filtering.
        for (int idim = 0; idim < 3; ++idim) {
            auto& J = *current_fp_temp[0][idim];
            WarpXSumGuardCells(J, warpx.Geom(m_lev).periodicity(), J.nGrowVect(), 0, J.nComp());
        }

        warpx.FinalizeJOnLevel(m_lev,
            current_fp_temp[0][0], current_fp_temp[0][1], current_fp_temp[0][2],
            PatchType::fine);
    }

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_mf_src != nullptr, "m_mf_src can't be a nullptr.");
    AMREX_ASSUME(m_mf_src != nullptr);

    InterpolateMFForDiag(
        mf_dst, *m_mf_src, dcomp,
        warpx.DistributionMap(m_lev), m_convertRZmodes2cartesian);
}
