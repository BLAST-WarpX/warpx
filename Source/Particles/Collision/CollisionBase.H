/* Copyright 2020 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_PARTICLES_COLLISION_COLLISIONBASE_H_
#define WARPX_PARTICLES_COLLISION_COLLISIONBASE_H_

#include "Particles/MultiParticleContainer_fwd.H"

#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <string>

enum class CollisionSteppingMode { Supercycle, Subcycle };

class CollisionBase
{
public:

    explicit CollisionBase (const std::string& collision_name);

    virtual void AllocData () {}

    virtual void doCollisions (amrex::Real /*cur_time*/, amrex::Real /*dt*/, MultiParticleContainer* /*mypc*/ ){}

    CollisionBase(CollisionBase const &) = delete;
    CollisionBase(CollisionBase &&) = delete;
    CollisionBase & operator=(CollisionBase const &) = delete;
    CollisionBase & operator=(CollisionBase const &&) = delete;

    virtual ~CollisionBase() = default;

    void BackwardCompatibility ();

    [[nodiscard]] int get_ndt() const { return m_ndt; }

    [[nodiscard]] int get_start_step() const { return m_start_step; }

    [[nodiscard]] CollisionSteppingMode get_collision_stepping_mode() const
        { return m_collision_stepping_mode; }

    [[nodiscard]] virtual bool uses_global_debye_length () const { return false; }

    /** Whether this collision runs at PIC step `step`:
     *  - not before its start step;
     *  - when subcycled, on every step;
     *  - when supercycled, once every `ndt` steps from the start step.
     */
    [[nodiscard]] bool is_due (int step) const
    {
        if (step < m_start_step) { return false; }
        if (m_collision_stepping_mode == CollisionSteppingMode::Subcycle) { return true; }
        return (step - m_start_step) % m_ndt == 0;
    }

protected:

    std::string m_collision_name;
    amrex::Vector<std::string> m_species_names;
    int m_ndt = 1;
    int m_start_step = 0;
    CollisionSteppingMode m_collision_stepping_mode = CollisionSteppingMode::Supercycle;

};

#endif // WARPX_PARTICLES_COLLISION_COLLISIONBASE_H_
