/* Copyright 2025 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "InverseBremsstrahlung.H"

#include "Particles/Collision/BinaryCollision/ParticleShufflers.H"
#include "Particles/ParticleCreation/FilterCopyTransform.H"
#include "Particles/ParticleCreation/SmartCopy.H"
#include "Utils/Parser/ParserUtils.H"
#include "Utils/TextMsg.H"
#include "Utils/ParticleUtils.H"
#include "WarpX.H"

#include <ablastr/profiler/ProfilerWrapper.H>

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <string>

using warpx::fields::FieldType;

InverseBremsstrahlung::InverseBremsstrahlung (std::string const& collision_name, MultiParticleContainer const * mypc)
    : CollisionBase(collision_name)
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_species_names.empty(),
                                     "Inverse Bremsstrahlung does not use the species input parameter.");

    const amrex::ParmParse pp_collisions("collisions");
    const amrex::ParmParse pp_collision_name(collision_name);

    bool const photons_specified = pp_collision_name.queryarr("photon_species", m_photon_names);
    bool const electrons_specified = pp_collision_name.queryarr("electron_species", m_electron_names);
    bool const ions_specified = pp_collision_name.queryarr("ion_species", m_ion_names);

    for (auto const & species_name : mypc->GetSpeciesNames()) {
        auto& species = mypc->GetParticleContainerFromName(species_name);
        if (species.AmIA<PhysicalSpecies::photon>()) {
            if (!photons_specified) {
                m_photon_names.push_back(species_name);
            }
        } else if (species.AmIA<PhysicalSpecies::electron>() or species.getMass() == PhysConst::m_e) {
            if (!electrons_specified) {
                m_electron_names.push_back(species_name);
            }
        } else if (species.getCharge() != 0.) {
            if (!ions_specified) {
                m_ion_names.push_back(species_name);
            }
        }
    }

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(!m_photon_names.empty(), "InverseBremsstrahlung: No photon species found");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(!m_electron_names.empty(), "InverseBremsstrahlung: No electron species found");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(!m_ion_names.empty(), "InverseBremsstrahlung: No ion species found");

    pp_collisions.query("energy_fraction", m_energy_fraction);
    pp_collision_name.query("energy_fraction", m_energy_fraction);

    m_shuffling_method = ParticleShufflingMethod::Default;
    pp_collisions.query_enum_sloppy("shuffling_method", m_shuffling_method, "-_");
    pp_collision_name.query_enum_sloppy("shuffling_method", m_shuffling_method, "-_");

    if (m_shuffling_method == ParticleShufflingMethod::Modulus) {
        m_modulus_rounds = 5;
        pp_collisions.query("modulus_rounds", m_modulus_rounds);
        pp_collision_name.query("modulus_rounds", m_modulus_rounds);
    }

}

void
InverseBremsstrahlung::AllocData ()
{
    WarpX & warpx = WarpX::GetInstance();

    for (int lev = 0; lev <= warpx.finestLevel(); ++lev) {

        amrex::BoxArray const & ba = warpx.boxArray(lev);
        amrex::DistributionMapping const & dmap = warpx.DistributionMap(lev);
        const amrex::IntVect ng = amrex::IntVect::TheZeroVector();
        const bool remake = true;
        const bool redistribute_on_remake = false;

        if (!warpx.m_fields.has(warpx::fields::FieldType::global_plasma_frequency, lev)) {
            const int ncomps = 1;
            warpx.m_fields.alloc_init(warpx::fields::FieldType::global_plasma_frequency, lev, ba, dmap, ncomps, ng, 0.,
                                      remake, redistribute_on_remake);
        }

        if (!warpx.m_fields.has(warpx::fields::FieldType::global_nuei, lev)) {
            const int ncomps = 1;
            warpx.m_fields.alloc_init(warpx::fields::FieldType::global_nuei, lev, ba, dmap, ncomps, ng, 0.,
                                      remake, redistribute_on_remake);
        }

        if (!warpx.m_fields.has(warpx::fields::FieldType::nuei, lev)) {
            const int ncomps = 1;
            warpx.m_fields.alloc_init(warpx::fields::FieldType::nuei, lev, ba, dmap, ncomps, ng, 0.,
                                      remake, redistribute_on_remake);
        }

        if (!warpx.m_fields.has(FieldType::photon_absorption, lev)) {
            const int ncomps = 4;
            warpx.m_fields.alloc_init(FieldType::photon_absorption, lev, ba, dmap, ncomps, ng, 0.,
                                      remake, redistribute_on_remake);
        }
    }
}

void
InverseBremsstrahlung::doCollisions (amrex::Real /*cur_time*/, amrex::Real dt, MultiParticleContainer* mypc)
{
    ABLASTR_PROFILE("InverseBremsstrahlung::doCollisions()");
    using namespace amrex::literals;

    WarpX & warpx = WarpX::GetInstance();

    for (int lev = 0; lev <= warpx.finestLevel(); ++lev) {

        for (std::string const & photons_name : m_photon_names) {
            auto& photons = mypc->GetParticleContainerFromName(photons_name);

            for (std::string const & electron_name : m_electron_names) {
                auto& electrons = mypc->GetParticleContainerFromName(electron_name);

                // Zero out the global_plasma_frequency and global_nuei MultiFab
                amrex::MultiFab & global_plasma_frequency_mf = *warpx.m_fields.get(FieldType::global_plasma_frequency, lev);
                amrex::MultiFab & global_nuei_mf = *warpx.m_fields.get(FieldType::global_nuei, lev);
                amrex::MultiFab & nuei_mf = *warpx.m_fields.get(FieldType::nuei, lev);
                amrex::MultiFab & photon_absorption_mf = *warpx.m_fields.get(FieldType::photon_absorption, lev);

                global_plasma_frequency_mf.setVal(amrex::Real(0.0));
                global_nuei_mf.setVal(amrex::Real(0.0));
                photon_absorption_mf.setVal(amrex::Real(0.0));

                // Add the electron plasma frequency
                electrons.AddPlasmaFrequency(lev, global_plasma_frequency_mf);

                // Sum over the ion species for the current electron species
                for (std::string const & ion_name : m_ion_names) {
                    auto& ions = mypc->GetParticleContainerFromName(ion_name);
                    ions.AddPlasmaFrequency(lev, global_plasma_frequency_mf);
                    ions.AddNuei(global_nuei_mf, electrons, lev);
                }

                handlePhotonAbsorption<false>(dt, lev, photons);

                for (std::string const & ion_name : m_ion_names) {
                    auto& ions = mypc->GetParticleContainerFromName(ion_name);
                    nuei_mf.setVal(amrex::Real(0.0));
                    ions.AddNuei(nuei_mf, electrons, lev);
                    distributeMomentumToIons(lev, ions);
                }

                distributeEnergyToElectrons(lev, electrons);

                handlePhotonAbsorption<true>(dt, lev, photons);

            }
        }
    }
}

template <bool do_absorption>
void InverseBremsstrahlung::handlePhotonAbsorption (
        amrex::Real dt, int lev, WarpXParticleContainer & photons) const
{
    using namespace amrex::literals;

    WarpX & warpx = WarpX::GetInstance();

    amrex::MultiFab const & global_nuei_mf = *warpx.m_fields.get(FieldType::global_nuei, lev);
    amrex::MultiFab const & global_plasma_frequency_mf = *warpx.m_fields.get(FieldType::global_plasma_frequency, lev);
    amrex::MultiFab & photon_absorption_mf = *warpx.m_fields.get(FieldType::photon_absorption, lev);

    auto *cost = WarpX::getCosts(lev);

    // Enable tiling
    amrex::MFItInfo info;
    if (WarpXParticleContainer::do_tiling && amrex::Gpu::notInLaunchRegion()) {
        info.EnableTiling(WarpXParticleContainer::tile_size);
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(photon_absorption_mf, info); mfi.isValid(); ++mfi){
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
        }
        auto wt = static_cast<amrex::Real>(amrex::second());

        amrex::Array4<const amrex::Real> const & global_nuei = global_nuei_mf.const_array(mfi);
        amrex::Array4<const amrex::Real> const & global_plasma_frequency = global_plasma_frequency_mf.const_array(mfi);
        amrex::Array4<amrex::Real> const & photon_absorption = photon_absorption_mf.array(mfi);

        const amrex::Box tilebox = mfi.tilebox();

        ParticleTileType& ptile_photons = photons.ParticlesAt(lev, mfi);
        auto np_photons = ptile_photons.numParticles();

        // Find the particles that are in each cell of this tile
        ParticleBins bins_photons = ParticleUtils::findParticlesInEachCell(photons.Geom(lev), mfi, ptile_photons);

        const auto soa_photons = ptile_photons.getParticleTileData();
        index_type const* AMREX_RESTRICT bins_photons_ptr = bins_photons.binsPtr();

        amrex::ParticleReal * const AMREX_RESTRICT w_photons = soa_photons.m_rdata[PIdx::w];
        amrex::ParticleReal * const AMREX_RESTRICT ux_photons = soa_photons.m_rdata[PIdx::ux];
        amrex::ParticleReal * const AMREX_RESTRICT uy_photons = soa_photons.m_rdata[PIdx::uy];
        amrex::ParticleReal * const AMREX_RESTRICT uz_photons = soa_photons.m_rdata[PIdx::uz];
        uint64_t * AMREX_RESTRICT idcpu_photons = soa_photons.m_idcpu;

        // Loop over photons.
        // amrex::For: iterations scatter-add into shared per-cell sums (no SIMD pragma, see issue #7097)
        amrex::For(np_photons,
            [=] AMREX_GPU_DEVICE (int ip) noexcept
            {
                const int i_cell = bins_photons_ptr[ip];
                const amrex::IntVect global_index = tilebox.atOffset(i_cell);

                amrex::ParticleReal const cell_global_wpe = global_plasma_frequency(global_index);
                amrex::ParticleReal const cell_Eglobal_wpe_J = PhysConst::hbar*cell_global_wpe;

                amrex::ParticleReal const cell_global_nuei = global_nuei(global_index);

                amrex::ParticleReal const wp = w_photons[ip];
                amrex::ParticleReal const upx = ux_photons[ip];
                amrex::ParticleReal const upy = uy_photons[ip];
                amrex::ParticleReal const upz = uz_photons[ip];

                amrex::ParticleReal const Ephoton_J = Algorithms::KineticEnergyPhotons(upx, upy, upz);

                amrex::ParticleReal const wratio = cell_global_nuei*PhysConst::hbar/Ephoton_J;
                amrex::ParticleReal const Drude_correction = cell_global_nuei/(1._prt + wratio*wratio);

                amrex::ParticleReal const Eratio = cell_Eglobal_wpe_J/Ephoton_J;
                amrex::ParticleReal const global_nuIB = 0.5_prt*std::pow(Eratio, 2._prt)*Drude_correction;

                // update photon weight based on absorption
                auto const dt_prt = static_cast<amrex::ParticleReal>(dt);
                amrex::ParticleReal const global_dw = wp*std::min(global_nuIB*dt_prt, 1.0_prt); // weight to be removed from photon

                if constexpr (!do_absorption) {

                    // update total energy and momentum lost
                    // note that the photon upx, y, z is scaled by m_e
                    auto constexpr m_e_prt = static_cast<amrex::ParticleReal>(PhysConst::m_e);
                    amrex::Gpu::Atomic::AddNoRet(&photon_absorption(global_index,0), (amrex::Real)(global_dw*Ephoton_J));
                    amrex::Gpu::Atomic::AddNoRet(&photon_absorption(global_index,1), (amrex::Real)(global_dw*upx*m_e_prt));
                    amrex::Gpu::Atomic::AddNoRet(&photon_absorption(global_index,2), (amrex::Real)(global_dw*upy*m_e_prt));
                    amrex::Gpu::Atomic::AddNoRet(&photon_absorption(global_index,3), (amrex::Real)(global_dw*upz*m_e_prt));

                } else {

                    // Remove weight from the photon
                    if (global_dw < wp) {
                        w_photons[ip] -= global_dw;
                    } else {
                        // set kill tag for photon if weight is too small
                        w_photons[ip] = 0.0_prt;
                        idcpu_photons[ip] = amrex::ParticleIdCpus::Invalid;
                    }

                }

                // update probe for energy gain via absorption
                /* m_deltaE_IBremsstrahlung += sum_deltaE_J*PhysConst::q_e; // Joules */

            });

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add(&(*cost)[mfi.index()], wt);
        }
    }
}

template void InverseBremsstrahlung::handlePhotonAbsorption<false> (
    amrex::Real dt, int lev, WarpXParticleContainer & photons) const;

template void InverseBremsstrahlung::handlePhotonAbsorption<true> (
    amrex::Real dt, int lev, WarpXParticleContainer & photons) const;

void InverseBremsstrahlung::distributeMomentumToIons (int lev, WarpXParticleContainer & ions) const
{
    using namespace amrex::literals;

    WarpX & warpx = WarpX::GetInstance();

    amrex::MultiFab const & global_nuei_mf = *warpx.m_fields.get(FieldType::global_nuei, lev);
    amrex::MultiFab const & nuei_mf = *warpx.m_fields.get(FieldType::nuei, lev);
    amrex::MultiFab & photon_absorption_mf = *warpx.m_fields.get(FieldType::photon_absorption, lev);

    auto *cost = WarpX::getCosts(lev);

    const amrex::ParticleReal mass_ions = ions.getMass();

    // Enable tiling
    amrex::MFItInfo info;
    if (WarpXParticleContainer::do_tiling && amrex::Gpu::notInLaunchRegion()) {
        info.EnableTiling(WarpXParticleContainer::tile_size);
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(photon_absorption_mf, info); mfi.isValid(); ++mfi){
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
        }
        auto wt = static_cast<amrex::Real>(amrex::second());

        amrex::Array4<const amrex::Real> const & global_nuei = global_nuei_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & nuei = nuei_mf.array(mfi);
        amrex::Array4<amrex::Real> const & photon_absorption = photon_absorption_mf.array(mfi);
        const amrex::Box tilebox = mfi.tilebox();

        ParticleTileType& ptile_ions = ions.ParticlesAt(lev, mfi);
        auto np_ions = ptile_ions.numParticles();

        // Find the particles that are in each cell of this tile
        ParticleBins bins_ions = ParticleUtils::findParticlesInEachCell(ions.Geom(lev), mfi, ptile_ions);

        auto const n_cells = static_cast<int>(bins_ions.numBins());

        const auto soa_ions = ptile_ions.getParticleTileData();
        index_type const* AMREX_RESTRICT bins_ions_ptr = bins_ions.binsPtr();

        amrex::Gpu::DeviceVector<amrex::ParticleReal> w_sum_ions_vec(n_cells, 0._prt);

        amrex::ParticleReal* AMREX_RESTRICT w_sum_ions_in_each_cell = w_sum_ions_vec.dataPtr();

        amrex::ParticleReal * const AMREX_RESTRICT w_ions = soa_ions.m_rdata[PIdx::w];
        amrex::ParticleReal * const AMREX_RESTRICT ux_ions = soa_ions.m_rdata[PIdx::ux];
        amrex::ParticleReal * const AMREX_RESTRICT uy_ions = soa_ions.m_rdata[PIdx::uy];
        amrex::ParticleReal * const AMREX_RESTRICT uz_ions = soa_ions.m_rdata[PIdx::uz];

        // Need total weights to determine how much momentum is given to each particle.
        // amrex::For: iterations scatter-add into shared per-cell sums (no SIMD pragma, see issue #7097)
        amrex::For(np_ions,
            [=] AMREX_GPU_DEVICE (int ii) noexcept
            {
                const int i_cell = bins_ions_ptr[ii];
                amrex::Gpu::Atomic::AddNoRet(&w_sum_ions_in_each_cell[i_cell], w_ions[ii]);
            });

        // Distribute momentum absorbed from photons to ions.
        // amrex::For: iterations scatter-add into shared per-cell sums (no SIMD pragma, see issue #7097)
        amrex::For(np_ions,
            [=] AMREX_GPU_DEVICE (int ii) noexcept
            {
                const int i_cell = bins_ions_ptr[ii];
                const amrex::IntVect global_index = tilebox.atOffset(i_cell);
                if (global_nuei(global_index) == 0.) { return; }

                amrex::ParticleReal const KE_before = Algorithms::KineticEnergy(ux_ions[ii],
                                                                                uy_ions[ii],
                                                                                uz_ions[ii],
                                                                                mass_ions);

                amrex::ParticleReal const nuei_ratio = nuei(global_index)/global_nuei(global_index);

                ux_ions[ii] += nuei_ratio*photon_absorption(global_index,1)/(w_sum_ions_in_each_cell[i_cell]*mass_ions);
                uy_ions[ii] += nuei_ratio*photon_absorption(global_index,2)/(w_sum_ions_in_each_cell[i_cell]*mass_ions);
                uz_ions[ii] += nuei_ratio*photon_absorption(global_index,3)/(w_sum_ions_in_each_cell[i_cell]*mass_ions);

                amrex::ParticleReal const KE_after = Algorithms::KineticEnergy(ux_ions[ii],
                                                                               uy_ions[ii],
                                                                               uz_ions[ii],
                                                                               mass_ions);

                // Update the energy in the cell by subracting off the energy added to the electrons
                amrex::ParticleReal const KE_change = KE_after - KE_before;
                amrex::Gpu::Atomic::AddNoRet(&photon_absorption(global_index,0), (amrex::Real)(-w_ions[ii]*KE_change));

            });

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add(&(*cost)[mfi.index()], wt);
        }
    }

}

void InverseBremsstrahlung::distributeEnergyToElectrons (int lev, WarpXParticleContainer & electrons) const
{
    using namespace amrex::literals;

    WarpX & warpx = WarpX::GetInstance();
    amrex::MultiFab & photon_absorption_mf = *warpx.m_fields.get(FieldType::photon_absorption, lev);

    auto *cost = WarpX::getCosts(lev);

    const amrex::ParticleReal mass_electrons = electrons.getMass();

    // Enable tiling
    amrex::MFItInfo info;
    if (WarpXParticleContainer::do_tiling && amrex::Gpu::notInLaunchRegion()) {
        info.EnableTiling(WarpXParticleContainer::tile_size);
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(photon_absorption_mf, info); mfi.isValid(); ++mfi){
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
        }
        auto wt = static_cast<amrex::Real>(amrex::second());

        amrex::Array4<amrex::Real> const & photon_absorption = photon_absorption_mf.array(mfi);
        const amrex::Box tilebox = mfi.tilebox();

        ParticleTileType& ptile_electrons = electrons.ParticlesAt(lev, mfi);
        auto np_electrons = ptile_electrons.numParticles();

        // Find the particles that are in each cell of this tile
        ParticleBins bins_electrons = ParticleUtils::findParticlesInEachCell(electrons.Geom(lev), mfi, ptile_electrons);

        auto const n_cells = static_cast<int>(bins_electrons.numBins());

        const auto soa_electrons = ptile_electrons.getParticleTileData();
        index_type const* AMREX_RESTRICT bins_electrons_ptr = bins_electrons.binsPtr();
        index_type const* AMREX_RESTRICT cell_offsets_electrons = bins_electrons.offsetsPtr();
        index_type* AMREX_RESTRICT indices_electrons = bins_electrons.permutationPtr();

        amrex::Gpu::DeviceVector<amrex::ParticleReal> w_sum_electrons_vec(n_cells, 0._prt);

        amrex::ParticleReal* AMREX_RESTRICT w_sum_electrons_in_each_cell = w_sum_electrons_vec.dataPtr();

        amrex::ParticleReal * const AMREX_RESTRICT w_electrons = soa_electrons.m_rdata[PIdx::w];
        amrex::ParticleReal * const AMREX_RESTRICT ux_electrons = soa_electrons.m_rdata[PIdx::ux];
        amrex::ParticleReal * const AMREX_RESTRICT uy_electrons = soa_electrons.m_rdata[PIdx::uy];
        amrex::ParticleReal * const AMREX_RESTRICT uz_electrons = soa_electrons.m_rdata[PIdx::uz];

        // Need total weights to determine how much momentum is given to each particle.
        // amrex::For: iterations scatter-add into shared per-cell sums (no SIMD pragma, see issue #7097)
        amrex::For(np_electrons,
            [=] AMREX_GPU_DEVICE (int ie) noexcept
            {
                const int i_cell = bins_electrons_ptr[ie];
                amrex::Gpu::Atomic::AddNoRet(&w_sum_electrons_in_each_cell[i_cell], w_electrons[ie]);
            });

        // Shuffle the electrons so that the pairs used below are randomized
        if (m_shuffling_method == ParticleShufflingMethod::Modulus) {
            ModulusShuffle(n_cells, np_electrons, m_modulus_rounds, cell_offsets_electrons, indices_electrons);
        } else if (m_shuffling_method == ParticleShufflingMethod::FisherYates) {
            FisherYatesShuffle(n_cells, cell_offsets_electrons, indices_electrons);
        }

        amrex::Gpu::Buffer<amrex::Long> failed_corrections({0});
        amrex::Long* failed_corrections_ptr = failed_corrections.data();

        const amrex::ParticleReal energy_fraction = m_energy_fraction;

        // Distribute any remaining energy to the electrons using the pairwise
        // operation (that does not affect the total momentum).
        // amrex::For: iterations share the failed-corrections counter, which gates
        // the fallback below (no SIMD pragma, see issue #7097)
        amrex::For(n_cells,
            [=] AMREX_GPU_DEVICE (int i_cell) noexcept
            {
                const amrex::IntVect global_index = tilebox.atOffset(i_cell);

                index_type const cell_start_electrons = cell_offsets_electrons[i_cell];
                index_type const cell_stop_electrons  = cell_offsets_electrons[i_cell + 1];
                amrex::ParticleReal deltaEp_subtract = -photon_absorption(global_index,0);

                if (deltaEp_subtract != 0.) {
                    // Adjust electrons to absorb deltaEp_subtract.
                    const bool correction_failed =
                         ParticleUtils::ModifyEnergyPairwise(ux_electrons, uy_electrons, uz_electrons, w_electrons,
                                                             indices_electrons,
                                                             cell_start_electrons, cell_stop_electrons, mass_electrons,
                                                             energy_fraction, deltaEp_subtract);
                    photon_absorption(global_index,0) = -deltaEp_subtract;
                    if (correction_failed) {
                        amrex::Gpu::Atomic::Add(failed_corrections_ptr, amrex::Long(1));
                    }
                }

            }
        );

        amrex::Long const num_failed_corrections = *(failed_corrections.copyToHost());

        if (num_failed_corrections > 0) {
            ablastr::warn_manager::WMRecordWarning("InverseBremsstrahlung::doInverseBremsstrahlungWithinTile",
                "Pair-wise energy distribution failed, resorting to method that does not conserve momentum");

            // Distribute the remaining energy among the electrons without conserving momentum
            // Note that this only works if the particle energy is nonzero
            amrex::ParallelFor(np_electrons,
                [=] AMREX_GPU_DEVICE (int ie) noexcept
                {
                    const int i_cell = bins_electrons_ptr[ie];
                    const amrex::IntVect global_index = tilebox.atOffset(i_cell);

                    amrex::ParticleReal const dKE = photon_absorption(global_index,0)/w_sum_electrons_in_each_cell[i_cell];
                    if (dKE == 0.) { return; }

                    amrex::ParticleReal constexpr c2 = PhysConst::c2;

                    amrex::ParticleReal const dgamma = dKE/(mass_electrons*c2);

                    amrex::ParticleReal const u2 = ux_electrons[ie]*ux_electrons[ie]
                                                 + uy_electrons[ie]*uy_electrons[ie]
                                                 + uz_electrons[ie]*uz_electrons[ie];
                    if (u2 == 0.) { return; }

                    amrex::ParticleReal const gamma = std::sqrt(1._prt + u2/c2);
                    amrex::ParticleReal const gamma_new = gamma + dgamma;
                    amrex::ParticleReal const fsq = (gamma_new + 1._prt)*(u2/(1._prt + gamma) + dgamma*c2)/u2;
                    amrex::ParticleReal const f = std::sqrt(fsq);

                    ux_electrons[ie] *= f;
                    uy_electrons[ie] *= f;
                    uz_electrons[ie] *= f;

                });

        }

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add(&(*cost)[mfi.index()], wt);
        }

    }

}
