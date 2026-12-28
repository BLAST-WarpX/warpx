/* This file is part of WarpX.
 *
 * Authors: Roelof Groenewald
 * License: BSD-3-Clause-LBNL
 */

#include "JFunctor.H"

#include "Fields.H"
#include "Parallelization/WarpXSumGuardCells.H"
#include "Particles/MultiParticleContainer.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "WarpX.H"

#include <ablastr/fields/MultiFabRegister.H>
#include <ablastr/utils/Communication.H>

#include <AMReX.H>
#include <AMReX_Extension.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <optional>
#include <string>
#include <utility>

using namespace amrex::literals;
using warpx::fields::FieldType;

JFunctor::JFunctor (const int dir, int lev,
                   amrex::IntVect crse_ratio,
                   bool convertRZmodes2cartesian,
                   bool deposit_current, int ncomp,
                   std::string species_name)
    : ComputeDiagFunctor(ncomp, crse_ratio), m_dir(dir), m_lev(lev),
      m_convertRZmodes2cartesian(convertRZmodes2cartesian),
      m_deposit_current(deposit_current),
      m_species_name(std::move(species_name))
{ }

void
JFunctor::operator() (amrex::MultiFab& mf_dst, int dcomp, const int /*i_buffer*/) const
{
    using ablastr::fields::Direction;

    auto& warpx = WarpX::GetInstance();

    // The current density of one species has its own field, since FieldType::current_fp holds
    // the total current density used by the field solver.
    std::string const species_field_name = "J_" + m_species_name;

    // Deposit current if no solver or the electrostatic solver is being used,
    // and always for the current density of one species
    if (m_deposit_current)
    {
        ablastr::fields::MultiLevelVectorField current_fp;
        if (m_species_name.empty()) {
            current_fp = {warpx.m_fields.get_alldirs(FieldType::current_fp, m_lev)};
        } else {
            if (!warpx.m_fields.has(species_field_name, Direction{0}, m_lev)) {
                for (int idim = 0; idim < 3; ++idim) {
                    amrex::MultiFab const& J_total =
                        *warpx.m_fields.get(FieldType::current_fp, Direction{idim}, m_lev);
                    warpx.m_fields.alloc_init(species_field_name, Direction{idim}, m_lev,
                        J_total.boxArray(), J_total.DistributionMap(), J_total.nComp(),
                        J_total.nGrowVect(), 0.0_rt, /*remake=*/true, /*redistribute_on_remake=*/false);
                }
            }
            current_fp = {warpx.m_fields.get_alldirs(species_field_name, m_lev)};
        }

        auto& mypc = warpx.GetPartContainer();
        mypc.DepositCurrent(current_fp, warpx.getdt(m_lev), 0.0_rt,
                            PushType::Explicit, std::nullopt, m_species_name);

        // Sum deposited guard contributions without filtering.
        for (int idim = 0; idim < 3; ++idim) {
            auto& J = *current_fp[0][idim];
            WarpXSumGuardCells(J, warpx.Geom(m_lev).periodicity(), J.nGrowVect(), 0, J.nComp());
        }

        warpx.FinalizeJOnLevel(m_lev,
            current_fp[0][0], current_fp[0][1], current_fp[0][2],
            PatchType::fine);
    }

    /** pointer to source multifab (can be multi-component) */
    amrex::MultiFab* m_mf_src = m_species_name.empty()
        ? warpx.m_fields.get(FieldType::current_fp, Direction{m_dir}, m_lev)
        : warpx.m_fields.get(species_field_name, Direction{m_dir}, m_lev);

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_mf_src != nullptr, "m_mf_src can't be a nullptr.");
    AMREX_ASSUME(m_mf_src != nullptr);

    InterpolateMFForDiag(
        mf_dst, *m_mf_src, dcomp,
        warpx.DistributionMap(m_lev), m_convertRZmodes2cartesian);
}
