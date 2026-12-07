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

InverseBremsstrahlung::InverseBremsstrahlung (std::string const& collision_name, MultiParticleContainer const * mypc)
    : CollisionBase(collision_name)
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_species_names.empty(),
                                     "Inverse Bremsstrahlung does not use the species input parameter.");

    const amrex::ParmParse pp_collisions("collisions");
    const amrex::ParmParse pp_collision_name(collision_name);

    bool const photons_specified = pp_collision_name.queryarr("species", m_photon_names);
    bool const electrons_specified = pp_collision_name.queryarr("species", m_electron_names);
    bool const ions_specified = pp_collision_name.queryarr("species", m_ion_names);

    for (auto const & species : *mypc) {
        if (species->AmIA<PhysicalSpecies::photon>()) {
            if (!photons_specified) {
                m_photon_names.push_back(species->getName());
            }
        } else if (species->AmIA<PhysicalSpecies::electron>() or species->getMass() == PhysConst::m_e) {
            if (!electrons_specified) {
                m_electron_names.push_back(species->getName());
            }
        } else if (species->getCharge() != 0.) {
            if (!ions_specified) {
                m_ion_names.push_back(species->getName());
            }
        }
    }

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
InverseBremsstrahlung::CalculateGlobalNuei (MultiParticleContainer const * mypc)
{
    WarpX & warpx = WarpX::GetInstance();

    auto const & electrons0 = mypc->GetParticleContainerFromName(m_electron_names[0]);
    int const finest_level = electrons0.finestLevel();

    for (int lev = 0 ; lev <= finest_level ; lev++) {

        if (!warpx.m_fields.has(warpx::fields::FieldType::global_nuei, lev)) {
            amrex::BoxArray const & ba = warpx.boxArray(lev);
            amrex::DistributionMapping const & dmap = warpx.DistributionMap(lev);
            const int ncomps = 1;
            const amrex::IntVect ng = amrex::IntVect::TheZeroVector();
            const bool remake = true;
            const bool redistribute_on_remake = false;
            warpx.m_fields.alloc_init(warpx::fields::FieldType::global_nuei, lev, ba, dmap, ncomps, ng, 0.,
                                      remake, redistribute_on_remake);
        }

        amrex::MultiFab & global_nuei_mf = *warpx.m_fields.get(warpx::fields::FieldType::global_nuei, lev);
        global_nuei_mf.setVal(amrex::Real(0.0));

        for (std::string const & electron_name : m_electron_names) {
            auto & electrons = mypc->GetParticleContainerFromName(electron_name);

            for (std::string const & ion_name : m_ion_names) {
                auto & ions = mypc->GetParticleContainerFromName(ion_name);

                ions.CalculateNuei(global_nuei_mf, electrons, lev);
            }
        }
    }

}

void
InverseBremsstrahlung::doCollisions (amrex::Real /*cur_time*/, amrex::Real dt, MultiParticleContainer* mypc)
{
    ABLASTR_PROFILE("InverseBremsstrahlung::doCollisions()");
    using namespace amrex::literals;

    if (m_photon_names.empty() or
        m_electron_names.empty() or
        m_ion_names.empty()) {
        return;
    }

    mypc->GenerateGlobalPlasmaFrequency();

    // Calculate the Coulomb collision frequency summing over all electron-ion species pairs
    CalculateGlobalNuei(mypc);

    WarpX & warpx = WarpX::GetInstance();

    // Enable tiling
    amrex::MFItInfo info;
    if (WarpXParticleContainer::do_tiling && amrex::Gpu::notInLaunchRegion()) {
        info.EnableTiling(WarpXParticleContainer::tile_size);
    }

    for (std::string const & photons_name : m_photon_names) {
        auto& photons = mypc->GetParticleContainerFromName(photons_name);
        auto const finest_level = photons.finestLevel();

        for (std::string const & electron_name : m_electron_names) {
            auto& electrons = mypc->GetParticleContainerFromName(electron_name);

            for (std::string const & ion_name : m_ion_names) {
                auto& ions = mypc->GetParticleContainerFromName(ion_name);

                // Loop over refinement levels
                for (int lev = 0; lev <= finest_level; ++lev) {

                    auto *cost = WarpX::getCosts(lev);

                    std::string const nuei_field_name = "nuei";
                    if (!warpx.m_fields.has(nuei_field_name, lev)) {
                        amrex::BoxArray const & ba = warpx.boxArray(lev);
                        amrex::DistributionMapping const & dmap = warpx.DistributionMap(lev);
                        const int ncomps = 1;
                        const amrex::IntVect ng = amrex::IntVect::TheZeroVector();
                        const bool remake = true;
                        const bool redistribute_on_remake = false;
                        warpx.m_fields.alloc_init(nuei_field_name, lev, ba, dmap, ncomps, ng, 0.,
                                                  remake, redistribute_on_remake);
                    }

                    amrex::MultiFab & nuei_mf = *warpx.m_fields.get(nuei_field_name, lev);
                    nuei_mf.setVal(amrex::Real(0.0));

                    ions.CalculateNuei(nuei_mf, electrons, lev);

                    // Loop over all grids/tiles at this level
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for (amrex::MFIter mfi(nuei_mf, info); mfi.isValid(); ++mfi){
                        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
                            amrex::Gpu::synchronize();
                        }
                        auto wt = static_cast<amrex::Real>(amrex::second());

                        doInverseBremsstrahlungWithinTile(dt, lev, mfi, photons, electrons, ions);

                        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
                            amrex::Gpu::synchronize();
                            wt = static_cast<amrex::Real>(amrex::second()) - wt;
                            amrex::HostDevice::Atomic::Add(&(*cost)[mfi.index()], wt);
                        }
                    }
                }
            }
        }

        // Now that all of the electron-ion pairs have been handled, the photons
        // absorption can now be done.
        for (int lev = 0; lev <= finest_level; ++lev) {

            auto *cost = WarpX::getCosts(lev);

            amrex::MultiFab const & global_plasma_frequency_mf = *warpx.m_fields.get(warpx::fields::FieldType::global_plasma_frequency, lev);

            // Loop over all grids/tiles at this level
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (amrex::MFIter mfi(global_plasma_frequency_mf, info); mfi.isValid(); ++mfi){
                if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
                    amrex::Gpu::synchronize();
                }
                auto wt = static_cast<amrex::Real>(amrex::second());

                absorbPhotonsWithinTile(dt, lev, mfi, photons);

                if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
                    amrex::Gpu::synchronize();
                    wt = static_cast<amrex::Real>(amrex::second()) - wt;
                    amrex::HostDevice::Atomic::Add(&(*cost)[mfi.index()], wt);
                }
            }
        }
    }
}

void InverseBremsstrahlung::doInverseBremsstrahlungWithinTile (
        amrex::Real dt, int lev, amrex::MFIter const& mfi,
        WarpXParticleContainer & photons,
        WarpXParticleContainer & electrons,
        WarpXParticleContainer & ions) const
{
    using namespace amrex::literals;

    ParticleTileType& ptile_photons = photons.ParticlesAt(lev, mfi);
    ParticleTileType& ptile_electrons = electrons.ParticlesAt(lev, mfi);
    ParticleTileType& ptile_ions = ions.ParticlesAt(lev, mfi);
    auto np_photons = ptile_photons.numParticles();
    auto np_electrons = ptile_electrons.numParticles();
    auto np_ions = ptile_ions.numParticles();

    // Find the particles that are in each cell of this tile
    ParticleBins bins_photons = ParticleUtils::findParticlesInEachCell(photons.Geom(lev), mfi, ptile_photons);
    ParticleBins bins_electrons = ParticleUtils::findParticlesInEachCell(electrons.Geom(lev), mfi, ptile_electrons);
    ParticleBins bins_ions = ParticleUtils::findParticlesInEachCell(ions.Geom(lev), mfi, ptile_ions);

    auto const n_cells = static_cast<int>(bins_photons.numBins());

    const auto soa_photons = ptile_photons.getParticleTileData();
    const auto soa_electrons = ptile_electrons.getParticleTileData();
    const auto soa_ions = ptile_ions.getParticleTileData();
    index_type const* AMREX_RESTRICT bins_photons_ptr = bins_photons.binsPtr();
    index_type const* AMREX_RESTRICT bins_electrons_ptr = bins_electrons.binsPtr();
    index_type const* AMREX_RESTRICT bins_ions_ptr = bins_ions.binsPtr();
    index_type const* AMREX_RESTRICT cell_offsets_electrons = bins_electrons.offsetsPtr();
    index_type* AMREX_RESTRICT indices_electrons = bins_electrons.permutationPtr();

    const amrex::ParticleReal mass_electrons = electrons.getMass();
    const amrex::ParticleReal mass_ions = ions.getMass();

    WarpX & warpx = WarpX::GetInstance();
    amrex::MultiFab const & nuei_mf = *warpx.m_fields.get("nuei", lev);
    amrex::FArrayBox const & nuei_fab = nuei_mf[mfi];
    amrex::Real const * nuei_data = nuei_fab.dataPtr();

    amrex::MultiFab const & global_nuei_mf = *warpx.m_fields.get(warpx::fields::FieldType::global_nuei, lev);
    amrex::FArrayBox const & global_nuei_fab = global_nuei_mf[mfi];
    amrex::Real const * global_nuei_data = global_nuei_fab.dataPtr();

    amrex::MultiFab const & global_plasma_frequency_mf = *warpx.m_fields.get(warpx::fields::FieldType::global_plasma_frequency, lev);
    amrex::FArrayBox const & global_plasma_frequency_fab = global_plasma_frequency_mf[mfi];
    amrex::Real const * global_plasma_frequency_data = global_plasma_frequency_fab.dataPtr();

    amrex::Gpu::DeviceVector<amrex::ParticleReal> KE_vec(n_cells, 0._prt);
    amrex::Gpu::DeviceVector<amrex::ParticleReal> px_vec(n_cells, 0._prt);
    amrex::Gpu::DeviceVector<amrex::ParticleReal> py_vec(n_cells, 0._prt);
    amrex::Gpu::DeviceVector<amrex::ParticleReal> pz_vec(n_cells, 0._prt);
    amrex::Gpu::DeviceVector<amrex::ParticleReal> w_sum_electrons_vec(n_cells, 0._prt);
    amrex::Gpu::DeviceVector<amrex::ParticleReal> w_sum_ions_vec(n_cells, 0._prt);

    amrex::ParticleReal* AMREX_RESTRICT KE_in_each_cell = KE_vec.dataPtr();
    amrex::ParticleReal* AMREX_RESTRICT px_in_each_cell = px_vec.dataPtr();
    amrex::ParticleReal* AMREX_RESTRICT py_in_each_cell = py_vec.dataPtr();
    amrex::ParticleReal* AMREX_RESTRICT pz_in_each_cell = pz_vec.dataPtr();
    amrex::ParticleReal* AMREX_RESTRICT w_sum_electrons_in_each_cell = w_sum_electrons_vec.dataPtr();
    amrex::ParticleReal* AMREX_RESTRICT w_sum_ions_in_each_cell = w_sum_ions_vec.dataPtr();

    amrex::ParticleReal * const AMREX_RESTRICT w_photons = soa_photons.m_rdata[PIdx::w];
    amrex::ParticleReal * const AMREX_RESTRICT ux_photons = soa_photons.m_rdata[PIdx::ux];
    amrex::ParticleReal * const AMREX_RESTRICT uy_photons = soa_photons.m_rdata[PIdx::uy];
    amrex::ParticleReal * const AMREX_RESTRICT uz_photons = soa_photons.m_rdata[PIdx::uz];

    amrex::ParticleReal * const AMREX_RESTRICT w_electrons = soa_electrons.m_rdata[PIdx::w];
    amrex::ParticleReal * const AMREX_RESTRICT ux_electrons = soa_electrons.m_rdata[PIdx::ux];
    amrex::ParticleReal * const AMREX_RESTRICT uy_electrons = soa_electrons.m_rdata[PIdx::uy];
    amrex::ParticleReal * const AMREX_RESTRICT uz_electrons = soa_electrons.m_rdata[PIdx::uz];

    amrex::ParticleReal * const AMREX_RESTRICT w_ions = soa_ions.m_rdata[PIdx::w];
    amrex::ParticleReal * const AMREX_RESTRICT ux_ions = soa_ions.m_rdata[PIdx::ux];
    amrex::ParticleReal * const AMREX_RESTRICT uy_ions = soa_ions.m_rdata[PIdx::uy];
    amrex::ParticleReal * const AMREX_RESTRICT uz_ions = soa_ions.m_rdata[PIdx::uz];

    // Loop over photons.
    // amrex::For: iterations scatter-add into shared per-cell sums (no SIMD pragma, see issue #7097)
    amrex::For(np_photons,
        [=] AMREX_GPU_DEVICE (int ip) noexcept
        {
            const int i_cell = bins_photons_ptr[ip];

            amrex::ParticleReal const cell_global_wpe = global_plasma_frequency_data[i_cell];
            amrex::ParticleReal const cell_Eglobal_wpe_J = PhysConst::hbar*cell_global_wpe;

            amrex::ParticleReal const cell_nuei = nuei_data[i_cell];
            amrex::ParticleReal const cell_global_nuei = global_nuei_data[i_cell];

            amrex::ParticleReal const wp = w_photons[ip];
            amrex::ParticleReal const upx = ux_photons[ip];
            amrex::ParticleReal const upy = uy_photons[ip];
            amrex::ParticleReal const upz = uz_photons[ip];

            // adjust weight based on abosrpotion
            // tabulate total momentum and energy absorbed

            // compute photon energy
            amrex::ParticleReal const Ephoton_J = Algorithms::KineticEnergyPhotons(upx, upy, upz);
            amrex::ParticleReal const global_nuIB = std::pow(cell_Eglobal_wpe_J/Ephoton_J, 2._prt)*cell_global_nuei*0.5_prt;

            // update photon weight based on absorption
            auto const dt_prt = static_cast<amrex::ParticleReal>(dt);
            /* amrex::ParticleReal const global_dw = -wp*std::expm1(-global_nuIB*dt_prt); // weight to be removed from photon */
            amrex::ParticleReal const global_dw = wp*std::min(global_nuIB*dt_prt, 1.0_prt); // weight to be removed from photon
            amrex::ParticleReal const dw = cell_nuei/cell_global_nuei*global_dw;

            // update total energy and momentum lost
            // note that the photon upx, y, z is scaled by m_e
            auto constexpr m_e_prt = static_cast<amrex::ParticleReal>(PhysConst::m_e);
            amrex::Gpu::Atomic::AddNoRet(&KE_in_each_cell[i_cell], dw*Ephoton_J);
            amrex::Gpu::Atomic::AddNoRet(&px_in_each_cell[i_cell], dw*upx*m_e_prt);
            amrex::Gpu::Atomic::AddNoRet(&py_in_each_cell[i_cell], dw*upy*m_e_prt);
            amrex::Gpu::Atomic::AddNoRet(&pz_in_each_cell[i_cell], dw*upz*m_e_prt);

            // update probe for energy gain via absorption
            /* m_deltaE_IBremsstrahlung += sum_deltaE_J*PhysConst::q_e; // Joules */

        });

    // Need total weights to determine how much momentum is given to each particle.
    // amrex::For: iterations scatter-add into shared per-cell sums (no SIMD pragma, see issue #7097)
    amrex::For(np_electrons + np_ions,
        [=] AMREX_GPU_DEVICE (int i) noexcept
        {
            if (i < np_electrons) {
                const int ie = i;
                const int i_cell = bins_electrons_ptr[ie];
                amrex::Gpu::Atomic::AddNoRet(&w_sum_electrons_in_each_cell[i_cell], w_electrons[ie]);
            } else {
                const int ii = i - np_electrons;
                const int i_cell = bins_ions_ptr[ii];
                amrex::Gpu::Atomic::AddNoRet(&w_sum_ions_in_each_cell[i_cell], w_ions[ii]);
            }
        });

    // Distribute momentum absorbed from photons to ions.
    // amrex::For: iterations scatter-add into shared per-cell sums (no SIMD pragma, see issue #7097)
    amrex::For(np_ions,
        [=] AMREX_GPU_DEVICE (int ii) noexcept
        {
            const int i_cell = bins_ions_ptr[ii];

            amrex::ParticleReal const KE_before = Algorithms::KineticEnergy(ux_ions[ii],
                                                                            uy_ions[ii],
                                                                            uz_ions[ii],
                                                                            mass_ions);

            ux_ions[ii] += px_in_each_cell[i_cell]/(w_sum_ions_in_each_cell[i_cell]*mass_ions);
            uy_ions[ii] += py_in_each_cell[i_cell]/(w_sum_ions_in_each_cell[i_cell]*mass_ions);
            uz_ions[ii] += pz_in_each_cell[i_cell]/(w_sum_ions_in_each_cell[i_cell]*mass_ions);

            amrex::ParticleReal const KE_after = Algorithms::KineticEnergy(ux_ions[ii],
                                                                           uy_ions[ii],
                                                                           uz_ions[ii],
                                                                           mass_ions);

            // Update the energy in the cell by subracting off the energy added to the electrons
            amrex::ParticleReal const KE_change = KE_after - KE_before;
            amrex::Gpu::Atomic::AddNoRet(&KE_in_each_cell[i_cell], -w_ions[ii]*KE_change);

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

            index_type const cell_start_electrons = cell_offsets_electrons[i_cell];
            index_type const cell_stop_electrons  = cell_offsets_electrons[i_cell + 1];
            amrex::ParticleReal deltaEp_subtract = -KE_in_each_cell[i_cell];

            if (deltaEp_subtract != 0.) {
                // Adjust electrons to absorb deltaEp_subtract.
                const bool correction_failed =
                     ParticleUtils::ModifyEnergyPairwise(ux_electrons, uy_electrons, uz_electrons, w_electrons,
                                                         indices_electrons,
                                                         cell_start_electrons, cell_stop_electrons, mass_electrons,
                                                         energy_fraction, deltaEp_subtract);
                KE_in_each_cell[i_cell] = -deltaEp_subtract;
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
                amrex::ParticleReal const dKE = KE_in_each_cell[i_cell]/w_sum_electrons_in_each_cell[i_cell];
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

}

void InverseBremsstrahlung::absorbPhotonsWithinTile (
        amrex::Real dt, int lev, amrex::MFIter const& mfi,
        WarpXParticleContainer & photons) const
{
    using namespace amrex::literals;

    ParticleTileType& ptile_photons = photons.ParticlesAt(lev, mfi);
    auto np_photons = ptile_photons.numParticles();

    // Find the particles that are in each cell of this tile
    ParticleBins bins_photons = ParticleUtils::findParticlesInEachCell(photons.Geom(lev), mfi, ptile_photons);

    const auto soa_photons = ptile_photons.getParticleTileData();
    index_type const* AMREX_RESTRICT bins_photons_ptr = bins_photons.binsPtr();

    WarpX & warpx = WarpX::GetInstance();
    amrex::MultiFab const & global_nuei_mf = *warpx.m_fields.get(warpx::fields::FieldType::global_nuei, lev);
    amrex::FArrayBox const & global_nuei_fab = global_nuei_mf[mfi];
    amrex::Real const * global_nuei_data = global_nuei_fab.dataPtr();

    amrex::MultiFab const & global_plasma_frequency_mf = *warpx.m_fields.get(warpx::fields::FieldType::global_plasma_frequency, lev);
    amrex::FArrayBox const & global_plasma_frequency_fab = global_plasma_frequency_mf[mfi];
    amrex::Real const * global_plasma_frequency_data = global_plasma_frequency_fab.dataPtr();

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

            amrex::ParticleReal const cell_global_wpe = global_plasma_frequency_data[i_cell];
            amrex::ParticleReal const cell_Eglobal_wpe_J = PhysConst::hbar*cell_global_wpe;

            amrex::ParticleReal const cell_global_nuei = global_nuei_data[i_cell];

            amrex::ParticleReal const wp = w_photons[ip];
            amrex::ParticleReal const upx = ux_photons[ip];
            amrex::ParticleReal const upy = uy_photons[ip];
            amrex::ParticleReal const upz = uz_photons[ip];

            // adjust weight based on abosrpotion
            // tabulate total momentum and energy absorbed

            // compute photon energy
            amrex::ParticleReal const Ephoton_J = Algorithms::KineticEnergyPhotons(upx, upy, upz);
            amrex::ParticleReal const global_nuIB = std::pow(cell_Eglobal_wpe_J/Ephoton_J, 2._prt)*cell_global_nuei*0.5_prt;

            // update photon weight based on absorption
            auto const dt_prt = static_cast<amrex::ParticleReal>(dt);
            /* amrex::ParticleReal const global_dw = -wp*std::expm1(-global_nuIB*dt_prt); // weight to be removed from photon */
            amrex::ParticleReal const global_dw = wp*std::min(global_nuIB*dt_prt, 1.0_prt); // weight to be removed from photon

            if (global_dw < wp) {
                // Remove weight from the photon
                w_photons[ip] -= global_dw;
            } else {
                // set kill tag for photon if weight is too small
                w_photons[ip] = 0.0_prt;
                idcpu_photons[ip] = amrex::ParticleIdCpus::Invalid;
            }

        });

}
