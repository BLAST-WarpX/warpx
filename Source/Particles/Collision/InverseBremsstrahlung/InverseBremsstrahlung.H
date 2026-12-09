/* Copyright 2025 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_PARTICLES_COLLISION_INVERSEBREMSSTRAHLUNG_H_
#define WARPX_PARTICLES_COLLISION_INVERSEBREMSSTRAHLUNG_H_

#include "Particles/MultiParticleContainer.H"
#include "Particles/Collision/CollisionBase.H"
#include "Particles/Collision/ScatteringProcess.H"

#include <AMReX_Parser.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>
#include <AMReX_GpuContainers.H>

#include <memory>
#include <string>

class InverseBremsstrahlung final
    : public CollisionBase
{

    using ParticleTileType = WarpXParticleContainer::ParticleTileType;
    using ParticleTileDataType = ParticleTileType::ParticleTileDataType;
    using ParticleBins = amrex::DenseBins<ParticleTileDataType>;
    using index_type = ParticleBins::index_type;

public:
    InverseBremsstrahlung (std::string const& collision_name, MultiParticleContainer const * mypc);

    ~InverseBremsstrahlung () override = default;

    InverseBremsstrahlung ( InverseBremsstrahlung const &)             = delete;
    InverseBremsstrahlung& operator= ( InverseBremsstrahlung const & ) = delete;
    InverseBremsstrahlung ( InverseBremsstrahlung&& )                  = delete;
    InverseBremsstrahlung& operator= ( InverseBremsstrahlung&& )       = delete;

    void AllocData () override;

    /** \brief Perform the collisions
     *
     * @param cur_time Current time
     * @param dt Time step size
     * @param mypc Container of species involved
     */
    void doCollisions (amrex::Real cur_time, amrex::Real dt, MultiParticleContainer* mypc) override;

    /** \brief Calculate the absorption rate of photons and either gather the data
     *         of absorb the photons
     *
     * @param dt time step size
     * @param lev refinement lev
     * @param photons the photons particle container
     * @tparam do_absorption whether absorption is done or gathering of the absorption data
     */
    template <bool do_absorption>
    void handlePhotonAbsorption (amrex::Real dt, int lev, WarpXParticleContainer & photons) const;

    /** \brief Distribute a fraction of the absorbed momentum to the ion species
     *
     * @param lev refinement lev
     * @param ions the ions particle container
     */
    void distributeMomentumToIons (int lev, WarpXParticleContainer & ions) const;

    /** \brief Distribute the absorbed energy to the electron species
     *
     * @param lev refinement lev
     * @param electons the electons particle container
     */
    void distributeEnergyToElectrons (int lev, WarpXParticleContainer & electrons) const;

    [[nodiscard]] bool uses_global_debye_length () const override { return true; }

private:

    amrex::Vector<std::string> m_photon_names;
    amrex::Vector<std::string> m_electron_names;
    amrex::Vector<std::string> m_ion_names;

    amrex::ParticleReal m_energy_fraction = 0.05;

    ParticleShufflingMethod m_shuffling_method;
    int m_modulus_rounds;

};

#endif // WARPX_PARTICLES_COLLISION_INVERSEBREMSSTRAHLUNG_H
