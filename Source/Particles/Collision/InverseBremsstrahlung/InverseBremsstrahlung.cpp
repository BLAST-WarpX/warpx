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

    auto const ne = static_cast<int>(m_electron_names.size());
    auto const ni = static_cast<int>(m_ion_names.size());
    for (int lev = 0; lev <= warpx.finestLevel(); ++lev) {
        auto & omega_p = *warpx.m_fields.get(FieldType::global_plasma_frequency, lev);
        auto & global_nuei = *warpx.m_fields.get(FieldType::global_nuei, lev);
        auto & absorption = *warpx.m_fields.get(FieldType::photon_absorption, lev);
        auto const & ba = absorption.boxArray();
        auto const & dm = absorption.DistributionMap();
        // Per-electron plasma frequencies, per-electron total collision frequencies,
        // then the electron-ion pair frequencies (electron-major).
        amrex::MultiFab rates(ba, dm, 2*ne + ne*ni, 0);
        rates.setVal(0._rt);
        omega_p.setVal(0._rt);
        for (auto const & name : m_ion_names) {
            mypc->GetParticleContainerFromName(name).AddPlasmaFrequency(lev, omega_p);
        }
        for (int e = 0; e < ne; ++e) {
            auto & electrons = mypc->GetParticleContainerFromName(m_electron_names[e]);
            amrex::MultiFab electron_omega(rates, amrex::make_alias, e, 1);
            electrons.AddPlasmaFrequency(lev, electron_omega);
            for (int i = 0; i < ni; ++i) {
                amrex::MultiFab pair_rate(rates, amrex::make_alias, 2*ne+e*ni+i, 1);
                mypc->GetParticleContainerFromName(m_ion_names[i]).AddNuei(pair_rate, electrons, lev);
            }
        }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(rates, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const data = rates.array(mfi);
            auto const plasma = omega_p.array(mfi);
            auto const nuei = global_nuei.array(mfi);
            amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int x, int y, int z) noexcept {
                amrex::Real electron_omega_sq = 0._rt;
                amrex::Real total_nu = 0._rt;
                for (int e = 0; e < ne; ++e) {
                    auto const omega = data(x,y,z,e);
                    electron_omega_sq += omega*omega;
                    amrex::Real nu = 0._rt;
                    for (int i = 0; i < ni; ++i) { nu += data(x,y,z,2*ne+e*ni+i); }
                    data(x,y,z,ne+e) = nu;
                    total_nu += nu;
                }
                nuei(x,y,z) = total_nu;
                auto const ion_omega = plasma(x,y,z);
                plasma(x,y,z) = std::sqrt(electron_omega_sq + ion_omega*ion_omega);
                // Share the ion susceptibility in proportion to each population's
                // electron susceptibility, so splitting electrons does not duplicate it.
                auto const scale = electron_omega_sq > 0._rt ? plasma(x,y,z)/std::sqrt(electron_omega_sq) : 0._rt;
                for (int e = 0; e < ne; ++e) { data(x,y,z,e) *= scale; }
            });
        }

        // One energy component per electron population, three impulse components per ion population.
        amrex::MultiFab shares(ba, dm, ne + 3*ni, 0);
        shares.setVal(0._rt);
        absorption.setVal(0._rt);
        for (std::string const & photons_name : m_photon_names) {
            auto& photons = mypc->GetParticleContainerFromName(photons_name);
            handlePhotonAbsorption(dt, lev, photons, rates, shares);
        }
        amrex::MultiFab recoil(ba, dm, 1, 0);
        recoil.setVal(0._rt);
        for (int i = 0; i < ni; ++i) {
            distributeMomentumToIons(lev, mypc->GetParticleContainerFromName(m_ion_names[i]), shares, ne+3*i, recoil);
        }
        for (int e = 0; e < ne; ++e) {
            distributeEnergyToElectrons(lev, mypc->GetParticleContainerFromName(m_electron_names[e]), shares, e, recoil);
        }
    }
}

void InverseBremsstrahlung::handlePhotonAbsorption (
        amrex::Real dt, int lev, WarpXParticleContainer & photons,
        amrex::MultiFab const & rates, amrex::MultiFab & shares) const
{
    using namespace amrex::literals;

    WarpX & warpx = WarpX::GetInstance();

    auto const ne = static_cast<int>(m_electron_names.size());
    auto const ni = static_cast<int>(m_ion_names.size());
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

        auto const rate_data = rates.const_array(mfi);
        auto const share_data = shares.array(mfi);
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

                amrex::ParticleReal const wp = w_photons[ip];
                amrex::ParticleReal const upx = ux_photons[ip];
                amrex::ParticleReal const upy = uy_photons[ip];
                amrex::ParticleReal const upz = uz_photons[ip];

                amrex::ParticleReal const Ephoton_J = Algorithms::KineticEnergyPhotons(upx, upy, upz);

                if (Ephoton_J <= 0._prt || wp <= 0._prt) { return; }

                auto const inv_omega = PhysConst::hbar/Ephoton_J;
                auto const drude_rate = [&](int e) -> amrex::Real {
                    auto const nu = rate_data(global_index, ne+e);
                    if (nu <= 0._rt) { return 0._rt; }
                    auto const wratio = nu * inv_omega;
                    auto const Eratio = rate_data(global_index, e) * inv_omega;
                    return 0.5_rt * Eratio * Eratio * (nu / (1._rt + wratio*wratio));
                };
                amrex::Real total_rate = 0._rt;
                for (int e = 0; e < ne; ++e) {
                    total_rate += drude_rate(e);
                }
                if (total_rate <= 0._rt) { return; }

                auto const dw = static_cast<amrex::ParticleReal>(wp * std::min(total_rate*dt, 1._rt));
                if (dw <= 0._prt) { return; }
                auto const energy = dw * Ephoton_J;
                // Photon u is momentum normalized by the electron mass.
                constexpr auto m_e = static_cast<amrex::ParticleReal>(PhysConst::m_e);
                amrex::ParticleReal const momentum[3] = {
                    dw * upx * m_e, dw * upy * m_e, dw * upz * m_e};
                amrex::Gpu::Atomic::AddNoRet(&photon_absorption(global_index, 0), static_cast<amrex::Real>(energy));
                for (int d = 0; d < 3; ++d) {
                    amrex::Gpu::Atomic::AddNoRet(&photon_absorption(global_index, 1+d), static_cast<amrex::Real>(momentum[d]));
                }

                for (int e = 0; e < ne; ++e) {
                    auto const fraction = drude_rate(e) / total_rate;
                    if (fraction <= 0._rt) { continue; }
                    amrex::Gpu::Atomic::AddNoRet(&share_data(global_index, e), static_cast<amrex::Real>(fraction * energy));
                    auto const nu = rate_data(global_index, ne+e);
                    for (int i = 0; i < ni; ++i) {
                        auto const nu_ei = rate_data(global_index, 2*ne+e*ni+i);
                        if (nu_ei <= 0._rt) { continue; }
                        auto const pair_fraction = fraction * (nu_ei / nu);
                        for (int d = 0; d < 3; ++d) {
                            amrex::Gpu::Atomic::AddNoRet(&share_data(global_index, ne+3*i+d),
                                                        static_cast<amrex::Real>(pair_fraction * momentum[d]));
                        }
                    }
                }

                w_photons[ip] = wp - dw;
                if (dw == wp) {
                    idcpu_photons[ip] = amrex::ParticleIdCpus::Invalid;
                }
            });

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add(&(*cost)[mfi.index()], wt);
        }
    }
}

void InverseBremsstrahlung::distributeMomentumToIons (int lev, WarpXParticleContainer & ions,
    amrex::MultiFab const & shares, int momentum_comp, amrex::MultiFab & recoil) const
{
    using namespace amrex::literals;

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
    for (amrex::MFIter mfi(shares, info); mfi.isValid(); ++mfi){
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
        }
        auto wt = static_cast<amrex::Real>(amrex::second());

        auto const momentum = shares.const_array(mfi, momentum_comp);
        auto const recoil_energy = recoil.array(mfi);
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
                auto const px = momentum(global_index,0);
                auto const py = momentum(global_index,1);
                auto const pz = momentum(global_index,2);
                auto const weight = w_sum_ions_in_each_cell[i_cell];
                if (weight == 0. || (px == 0. && py == 0. && pz == 0.)) { return; }

                amrex::ParticleReal const KE_before = Algorithms::KineticEnergy(ux_ions[ii],
                                                                                uy_ions[ii],
                                                                                uz_ions[ii],
                                                                                mass_ions);

                auto const weighted_mass = weight * mass_ions;
                ux_ions[ii] += px / weighted_mass;
                uy_ions[ii] += py / weighted_mass;
                uz_ions[ii] += pz / weighted_mass;

                amrex::ParticleReal const KE_after = Algorithms::KineticEnergy(ux_ions[ii],
                                                                               uy_ions[ii],
                                                                               uz_ions[ii],
                                                                               mass_ions);

                amrex::ParticleReal const KE_change = KE_after - KE_before;
                amrex::Gpu::Atomic::AddNoRet(&recoil_energy(global_index), static_cast<amrex::Real>(w_ions[ii]*KE_change));

            });

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add(&(*cost)[mfi.index()], wt);
        }
    }

}

void InverseBremsstrahlung::distributeEnergyToElectrons (int lev, WarpXParticleContainer & electrons,
    amrex::MultiFab const & shares, int energy_comp, amrex::MultiFab const & recoil) const
{
    using namespace amrex::literals;

    WarpX & warpx = WarpX::GetInstance();
    amrex::MultiFab const & photon_absorption_mf = *warpx.m_fields.get(FieldType::photon_absorption, lev);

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

        auto const photon_absorption = photon_absorption_mf.const_array(mfi);
        auto const energy_share = shares.const_array(mfi, energy_comp);
        auto const recoil_energy = recoil.const_array(mfi);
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

        amrex::Gpu::DeviceVector<amrex::ParticleReal> residual_per_weight_vec(n_cells);
        auto * const residual_per_weight = residual_per_weight_vec.dataPtr();

        amrex::ParticleReal * const AMREX_RESTRICT w_electrons = soa_electrons.m_rdata[PIdx::w];
        amrex::ParticleReal * const AMREX_RESTRICT ux_electrons = soa_electrons.m_rdata[PIdx::ux];
        amrex::ParticleReal * const AMREX_RESTRICT uy_electrons = soa_electrons.m_rdata[PIdx::uy];
        amrex::ParticleReal * const AMREX_RESTRICT uz_electrons = soa_electrons.m_rdata[PIdx::uz];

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
                residual_per_weight[i_cell] = 0._prt;
                auto const total = photon_absorption(global_index,0);
                auto const share = energy_share(global_index);
                if (total == 0. || share == 0.) { return; }
                amrex::ParticleReal deltaEp_subtract = -(share / total) * (total - recoil_energy(global_index));

                if (deltaEp_subtract != 0.) {
                    // Adjust electrons to absorb deltaEp_subtract.
                    const bool correction_failed =
                         ParticleUtils::ModifyEnergyPairwise(ux_electrons, uy_electrons, uz_electrons, w_electrons,
                                                             indices_electrons,
                                                             cell_start_electrons, cell_stop_electrons, mass_electrons,
                                                             energy_fraction, deltaEp_subtract);
                    if (correction_failed) {
                        amrex::ParticleReal weight = 0._prt;
                        for (auto i = cell_start_electrons; i < cell_stop_electrons; ++i) {
                            weight += w_electrons[indices_electrons[i]];
                        }
                        if (weight != 0._prt) {
                            residual_per_weight[i_cell] = -deltaEp_subtract / weight;
                        }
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
                    amrex::ParticleReal const dKE = residual_per_weight[i_cell];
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
