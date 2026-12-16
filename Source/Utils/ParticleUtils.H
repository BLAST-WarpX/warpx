/* Copyright 2019-2020 Neil Zaim, Yinjian Zhao
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_PARTICLE_UTILS_H_
#define WARPX_PARTICLE_UTILS_H_

#include "Particles/WarpXParticleContainer.H"
#include "Utils/ScatteringUtils.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "Utils/WarpXConst.H"

#include <AMReX_DenseBins.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuBuffer.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Particles.H>
#include <AMReX_Math.H>
#include <AMReX_Scan.H> // brings in cub (CUDA) or rocprim (HIP)

#include <AMReX_BaseFwd.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace ParticleUtils {

    // Define shortcuts for frequently-used type names
    using ParticleTileType = typename WarpXParticleContainer::ParticleTileType;
    using ParticleTileDataType = typename ParticleTileType::ParticleTileDataType;

    /**
     * \brief Find the particles and count the particles that are in each cell. More specifically
     * this function returns an amrex::DenseBins object containing an offset array and a permutation
     * array which can be used to loop over all the cells in a tile and apply an algorithm to
     * particles of a given species present in each cell.
     * Note that this does *not* rearrange particle arrays.
     *
     * @param[in] geom_lev the geometry of the current refinement level.
     * @param[in] mfi the MultiFAB iterator.
     * @param[in] ptile the particle tile.
     */
    amrex::DenseBins<ParticleTileDataType>
    findParticlesInEachCell (amrex::Geometry const& geom_lev,
                             amrex::MFIter const & mfi,
                             WarpXParticleContainer::ParticleTileType & ptile);

    /**
     * \brief Return (relativistic) collision energy assuming the target (with
     * mass M) is stationary and the projectile is approaching with the
     * the given speed and mass m. Note the use of `double` since this
     * calculation is prone to error with single precision.
     *
     * @param[in] u2 square of particle speed (i.e. u dot u where u = gamma*v)
     * @param[in] m, M mass of projectile and target, respectively
     * @param[out] gamma relativistic factor of the particle
     * @param[out] energy particle energy in eV
     */
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    void getCollisionEnergy ( amrex::ParticleReal const u2, double const m,
                              double const M, double& gamma, double& energy )
    {
        using std::sqrt;
        using namespace amrex::literals;

        gamma = sqrt(1.0_rt + u2 * PhysConst::inv_c2);
        energy = (
            2.0_rt * m * M * u2 / (gamma + 1.0_rt)
            / (M + m + sqrt(m*m + M*M + 2.0_rt * m * M * gamma))
        ) / PhysConst::q_e;
    }

    /**
     * \brief Perform a Lorentz transformation of the given velocity
     * to a frame moving with velocity (Vx, Vy, Vz) relative to the present one.
     *
     * @param[in,out] ux,uy,uz components of velocity vector in the current
                      frame - importantly these quantities are gamma * velocity
     * @param[in] Vx,Vy,Vz velocity of the new frame relative to the current one,
                      NOT gamma*velocity!
     */
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    void doLorentzTransform ( amrex::ParticleReal& ux, amrex::ParticleReal& uy,
                              amrex::ParticleReal& uz,
                              amrex::ParticleReal const Vx, amrex::ParticleReal const Vy,
                              amrex::ParticleReal const Vz )
    {
        using namespace amrex::literals;

        // precompute repeatedly used quantities
        const auto V2 = (Vx*Vx + Vy*Vy + Vz*Vz);
        const auto gamma_V = 1.0_prt / std::sqrt(1.0_prt - V2 * PhysConst::inv_c2);
        const auto gamma_u = std::sqrt(1.0_prt + (ux*ux + uy*uy + uz*uz)* PhysConst::inv_c2);

        // copy velocity vector values
        const auto vx = ux;
        const auto vy = uy;
        const auto vz = uz;

        ux = vx * (1.0_prt + (gamma_V - 1.0_prt) * Vx*Vx/V2)
             + vy * (gamma_V - 1.0_prt) * Vx*Vy/V2
             + vz * (gamma_V - 1.0_prt) * Vx*Vz/V2
             - gamma_V * Vx * gamma_u;

        uy = vy * (1.0_prt + (gamma_V - 1.0_prt) * Vy*Vy/V2)
             + vx * (gamma_V - 1.0_prt) * Vx*Vy/V2
             + vz * (gamma_V - 1.0_prt) * Vy*Vz/V2
             - gamma_V * Vy * gamma_u;

        uz = vz * (1.0_prt + (gamma_V - 1.0_prt) * Vz*Vz/V2)
             + vx * (gamma_V - 1.0_prt) * Vx*Vz/V2
             + vy * (gamma_V - 1.0_prt) * Vy*Vz/V2
             - gamma_V * Vz * gamma_u;
    }

    /**
     * \brief Perform a Lorentz transformation of the given velocity
     * to a frame moving with gamma*velocity (Ux, Uy, Uz) relative to the present one.
     *
     * @param[in,out] ux,uy,uz components of velocity vector in the current
                      frame - importantly these quantities are gamma * velocity
     * @param[in] Ux,Uy,Uz velocity of the new frame relative to the current one,
                      importantly these quantities are gamma * velocity
     */
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    void doLorentzTransformWithU ( amrex::ParticleReal& ux, amrex::ParticleReal& uy,
                                   amrex::ParticleReal& uz,
                                   amrex::ParticleReal const Ux, amrex::ParticleReal const Uy,
                                   amrex::ParticleReal const Uz )
    {
        using namespace amrex::literals;

        constexpr auto c2 = PhysConst::c2;

        amrex::ParticleReal const Usq = Ux*Ux + Uy*Uy + Uz*Uz;
        amrex::ParticleReal const U = std::sqrt(Usq);
        if (U > 0._prt) {
            amrex::ParticleReal const gamma = std::sqrt(1._prt + Usq/c2);
            // A nice way of calculating (gamma - 1) when it is small
            amrex::ParticleReal const gammam1 = Usq/c2/(gamma + 1.0_prt);
            amrex::ParticleReal const Ux_hat = Ux/U;
            amrex::ParticleReal const Uy_hat = Uy/U;
            amrex::ParticleReal const Uz_hat = Uz/U;
            amrex::ParticleReal const P0 = std::sqrt(1._prt + (ux*ux + uy*uy + uz*uz)/c2);
            amrex::ParticleReal const udotn = ux*Ux_hat + uy*Uy_hat + uz*Uz_hat;
            ux = ux + gammam1*udotn*Ux_hat - Ux*P0;
            uy = uy + gammam1*udotn*Uy_hat - Uy*P0;
            uz = uz + gammam1*udotn*Uz_hat - Uz*P0;
        }

    }

    /**
     * \brief Perform a Lorentz transformation of the given momentum
     * to a frame moving with gamma*velocity (Ux, Uy, Uz) relative to the present one.
     *
     * @param[in,out] px,py,pz components of momentum vector in the current frame
     * @param[in] mass the particle mass
     * @param[in] Ux,Uy,Uz velocity of the new frame relative to the current one,
                      importantly these quantities are gamma * velocity
     */
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    void doLorentzTransformWithP ( amrex::ParticleReal& px, amrex::ParticleReal& py,
                                   amrex::ParticleReal& pz, amrex::ParticleReal mass,
                                   amrex::ParticleReal const Ux, amrex::ParticleReal const Uy,
                                   amrex::ParticleReal const Uz )
    {
        using namespace amrex::literals;

        constexpr auto c2 = PhysConst::c2;

        amrex::ParticleReal const Usq = Ux*Ux + Uy*Uy + Uz*Uz;
        amrex::ParticleReal const U = std::sqrt(Usq);
        if (U > 0._prt) {
            amrex::ParticleReal const gamma = std::sqrt(1._prt + Usq/c2);
            // A nice way of calculating (gamma - 1) when it is small
            amrex::ParticleReal const gammam1 = Usq/c2/(gamma + 1.0_prt);
            amrex::ParticleReal const Ux_hat = Ux/U;
            amrex::ParticleReal const Uy_hat = Uy/U;
            amrex::ParticleReal const Uz_hat = Uz/U;
            amrex::ParticleReal const P0 = std::sqrt(px*px + py*py + pz*pz + mass*mass*c2);
            amrex::ParticleReal const pdotn = px*Ux_hat + py*Uy_hat + pz*Uz_hat;
            px = px + gammam1*pdotn*Ux_hat - Ux*P0/PhysConst::c;
            py = py + gammam1*pdotn*Uy_hat - Uy*P0/PhysConst::c;
            pz = pz + gammam1*pdotn*Uz_hat - Uz*P0/PhysConst::c;
        }

    }

    /**
     * \brief Rotate a vector by polar angle theta and azimuthal angle phi, with theta measured from
     *        the original vector. The magnitude of the vector is preserved.
     *
     * @tparam T floating-point type of the vector components and angles
     * @param[in,out] ux x-component of the vector
     * @param[in,out] uy y-component of the vector
     * @param[in,out] uz z-component of the vector
     * @param[in] phi azimuthal angle phi in [0, 2pi)
     * @param[in] costh cosine of polar angle theta; must be in [-1, 1]
     */
    template <typename T>
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    void rotateVector (T& ux, T& uy, T& uz, T phi, T costh)
    {
        AMREX_ASSERT(costh >= -T(1) && costh <= T(1));
        const auto [sinph, cosph] = amrex::Math::sincos(phi);
        const T sinth = std::sqrt(std::max(T(0), T(1) - costh*costh));

        const T ux0 = ux;
        const T uy0 = uy;
        const T uz0 = uz;
        const T u = std::sqrt(ux0*ux0 + uy0*uy0 + uz0*uz0);
        const T uperp = std::sqrt(ux0*ux0 + uy0*uy0);

        if (uperp == T(0)) {
            ux = u*sinth*cosph;
            uy = u*sinth*sinph;
            uz = uz0*costh;
        }
        else {
            const T nx = ux0/uperp;
            const T ny = uy0/uperp;
            ux = uz0*nx*sinth*cosph - u*ny*sinth*sinph + ux0*costh;
            uy = uz0*ny*sinth*cosph + u*nx*sinth*sinph + uy0*costh;
            uz = -uperp*sinth*cosph + uz0*costh;
        }
    }

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void transform_momentum_to_curvilinear (
        amrex::ParticleReal& ux, amrex::ParticleReal& uy,
        [[maybe_unused]] amrex::ParticleReal& uz,
        amrex::ParticleReal const theta,
        [[maybe_unused]] amrex::ParticleReal const phi)
    {
        amrex::ParticleReal const ux_save = ux;
        amrex::ParticleReal const uy_save = uy;
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
        ux = ux_save*std::cos(theta) + uy_save*std::sin(theta);
        uy = -ux_save*std::sin(theta) + uy_save*std::cos(theta);
#elif defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal const uz_save = uz;
        ux = +ux_save*std::cos(theta)*std::cos(phi) + uy_save*std::sin(theta)*std::cos(phi) + uz_save*std::sin(phi);
        uy = -ux_save*std::sin(theta) + uy_save*std::cos(theta);
        uz = -ux_save*std::cos(theta)*std::sin(phi) - uy_save*std::sin(theta)*std::sin(phi) + uz_save*std::cos(phi);
#endif
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void transform_momentum_to_cartesian (
        amrex::ParticleReal& ux, amrex::ParticleReal& uy,
        [[maybe_unused]] amrex::ParticleReal& uz,
        amrex::ParticleReal const theta,
        [[maybe_unused]] amrex::ParticleReal const phi)
    {
        amrex::ParticleReal const ux_save = ux;
        amrex::ParticleReal const uy_save = uy;
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
        ux = ux_save*std::cos(theta) - uy_save*std::sin(theta);
        uy = ux_save*std::sin(theta) + uy_save*std::cos(theta);
#elif defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal const uz_save = uz;
        ux = +ux_save*std::cos(theta)*std::cos(phi) - uy_save*std::sin(theta) - uz_save*std::cos(theta)*std::sin(phi);
        uy = +ux_save*std::sin(theta)*std::cos(phi) + uy_save*std::cos(theta) - uz_save*std::sin(theta)*std::sin(phi);
        uz = +ux_save*std::sin(phi) + uz_save*std::cos(phi);
#endif
    }
#endif

    /**
     * \brief Generate a random angle with isotropic or anisotropic distribution.
     *
     * @param[in] engine the random engine
     * @param[in] scattering_angle_model the scattering angle distribution to use
     * @param[in] anisotropic_coefficients table of coefficients for anisotropic scattering
     * @param[in] collision_energy center-of-mass collision energy in eV
     * @param[out] energy_range_status per-event status: -1 below, 0 within, 1 above
     */
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    amrex::ParticleReal getRandomCosTheta (
        amrex::RandomEngine const& engine,
        ScatteringAngleModel scattering_angle_model,
        ScatteringUtils::AnisotropicCoefficientTable const& anisotropic_coefficients,
        amrex::ParticleReal const collision_energy,
        int* const energy_range_status)
    {
        using namespace amrex::literals;
        amrex::ParticleReal cos_theta = 1.0_prt;
        if (scattering_angle_model == ScatteringAngleModel::Backward) {
            cos_theta = -1.0_prt;
        }
        else if (scattering_angle_model == ScatteringAngleModel::Isotropic) {
            // Isotropic scattering: the angle of emission of the products in the center of mass frame is random
            cos_theta = 2.0_prt * amrex::Random(engine) - 1.0_prt;  // opposite sign of that in Higginson's paper
        }
        else if (scattering_angle_model == ScatteringAngleModel::Legendre) {
            cos_theta = ScatteringUtils::sampleCosTheta(anisotropic_coefficients, collision_energy, amrex::Random(engine), energy_range_status);
        }
        return cos_theta;
    }

    /**
     * \brief Generate a random unit vector with isotropic distribution.
     *
     * @param[out] x x-component of the random unit vector
     * @param[out] y y-component of the random unit vector
     * @param[out] z z-component of the random unit vector
     * @param[in] engine the random engine
     */
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    void getRandomVector ( amrex::ParticleReal& x, amrex::ParticleReal& y,
                           amrex::ParticleReal& z, amrex::RandomEngine const& engine)
    {
        using namespace amrex::literals;

        auto const phi = 2.0_prt * MathConst::pi * amrex::Random(engine);
        auto const cos_theta = 2.0_prt * amrex::Random(engine) - 1.0_prt;
        auto const sin_theta = std::sqrt(1.0_prt - cos_theta*cos_theta);
        auto const [sin_phi, cos_phi] = amrex::Math::sincos(phi);
        x = sin_theta * cos_phi;
        y = sin_theta * sin_phi;
        z = cos_theta;
    }

    /** \brief Function to perform scattering of a particle that results in a
     * random velocity vector with given magnitude. This is used in isotropic
     * collision events.
     *
     * @param[in,out] ux, uy, uz colliding particle's velocity
     * @param[in] vp velocity magnitude of the colliding particle after collision.
     * @param[in] engine the random-engine
     */
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    void RandomizeVelocity ( amrex::ParticleReal& ux, amrex::ParticleReal& uy,
                             amrex::ParticleReal& uz,
                             const amrex::ParticleReal vp,
                             amrex::RandomEngine const& engine)
    {
        amrex::ParticleReal x, y, z;
        // generate random unit vector for the new velocity direction
        getRandomVector(x, y, z, engine);

        // scale new vector to have the desired magnitude
        ux = x * vp;
        uy = y * vp;
        uz = z * vp;
    }

    /* \brief Determines whether the point is within the tilebox, inclusive of the boundaries.
     *        Note that this routine is needed since tilebox.contains excludes the boundaries.
     * \param[in] tilebox The tilebox being checked
     * \param[in] point The point being checked
     * \result true if the point with within the boundary, otherwise false
     */
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    bool containsInclusive (amrex::RealBox const& tilebox,
                            [[maybe_unused]]amrex::Real x,
                            [[maybe_unused]]amrex::Real y,
                            [[maybe_unused]]amrex::Real z) {
        const auto *const xlo = tilebox.lo();
        const auto *const xhi = tilebox.hi();
#if defined(WARPX_DIM_3D)
        const amrex::Real px = x;
        const amrex::Real py = y;
        const amrex::Real pz = z;
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
        const amrex::Real px = x;
        const amrex::Real py = z;
#elif defined(WARPX_DIM_1D_Z)
        const amrex::Real px = z;
#elif defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        const amrex::Real px = x;
#endif
        return  AMREX_D_TERM((xlo[0] <= px) && (px <= xhi[0]),
                          && (xlo[1] <= py) && (py <= xhi[1]),
                          && (xlo[2] <= pz) && (pz <= xhi[2]));
    }

    /* \brief Crops the position at the specified boundary if do_cropping is true, 1D version
     * \param[in] x0 The initial particle position
     * \param[in/out] x1 The final particle position, with the returned value being cropped
     * \param[in] xmin The lower boundary of the domain in grid units
     * \param[in] xmax The upper boundary of the domain in grid units
     * \param[in] do_cropping Whether to crop at each of the boundaries
     */
    template <typename T>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void crop_at_boundary(T & x1,
                          T xmin, T xmax, amrex::GpuArray<bool,2> const& do_cropping) {
        if (do_cropping[0] && x1 < xmin) {
            x1 = xmin;
        }
        else if (do_cropping[1] && x1 > xmax) {
            x1 = xmax;
        }
    }

    /* \brief Crops the position at the specified boundary if do_cropping is true, 2D version
     * \param[in] x0, z0 The initial particle position
     * \param[in/out] x1, z1 The final particle position, with the returned value being cropped
     * \param[in] xmin The lower boundary of the domain in grid units
     * \param[in] xmax The upper boundary of the domain in grid units
     * \param[in] do_cropping Whether to crop at each of the boundaries
     */
    template <typename T>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void crop_at_boundary(T x0, T z0,
                          T & x1, T & z1,
                          T xmin, T xmax, amrex::GpuArray<bool,2> const& do_cropping) {
        if (do_cropping[0] && x1 < xmin) {
            T const fx = ((x0 - x1) != 0. ? (x0 - xmin)/(x0 - x1) : 0.);
            x1 = xmin;
            z1 = z0 + fx*(z1 - z0);
        }
        else if (do_cropping[1] && x1 > xmax) {
            T const fx = ((x0 - x1) != 0. ? (xmax - x0)/(x1 - x0) : 0.);
            x1 = xmax;
            z1 = z0 + fx*(z1 - z0);
        }
    }

    /* \brief Crops the position at the specified boundary if do_cropping is true, 3D version
     * \param[in] x0, y0, z0 The initial particle position
     * \param[in/out] x1, y1, z1 The final particle position, with the returned value being cropped
     * \param[in] xmin The lower boundary of the domain in grid units
     * \param[in] xmax The upper boundary of the domain in grid units
     * \param[in] do_cropping Whether to crop at each of the boundaries
     */
    template <typename T>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void crop_at_boundary(T x0, T y0, T z0,
                          T & x1, T & y1, T & z1,
                          T xmin, T xmax, amrex::GpuArray<bool,2> const& do_cropping) {
        if (do_cropping[0] && x1 < xmin) {
            T const fx = ((x0 - x1) != 0. ? (x0 - xmin)/(x0 - x1) : 0.);
            x1 = xmin;
            y1 = y0 + fx*(y1 - y0);
            z1 = z0 + fx*(z1 - z0);
        }
        else if (do_cropping[1] && x1 > xmax) {
            T const fx = ((x0 - x1) != 0. ? (xmax - x0)/(x1 - x0) : 0.);
            x1 = xmax;
            y1 = y0 + fx*(y1 - y0);
            z1 = z0 + fx*(z1 - z0);
        }
    }

    /* \brief Check if the particle position is out of bounds at a boundary
     *        where orbit cropping is being performed.
     * \param[in] xp, yp, zp      The particle position
     * \param[in] dinv            3D cell size inverse
     * \param[in] xyzmin          Physical lower bounds of domain
     * \param[in] domain_double   The domain boundary indicies cast to double values
     * \param[in] do_cropping     Whether to crop particle orbits at domain boundaries
     * return whether position is out of bounds
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool is_out_of_bounds ([[maybe_unused]] double xp,
                           [[maybe_unused]] double yp,
                           [[maybe_unused]] double zp,
                           const amrex::XDim3 & dinv,
                           const amrex::XDim3 & xyzmin,
                           const amrex::GpuArray<amrex::GpuArray<double,2>, AMREX_SPACEDIM> & domain_double,
                           const amrex::GpuArray<amrex::GpuArray<bool,2>, AMREX_SPACEDIM> & do_cropping)
    {

        // Store logical particle position (in grid units) in temporary array
        amrex::GpuArray<double,AMREX_SPACEDIM> xp_grid;
#if defined(WARPX_DIM_3D)
        xp_grid[0] = (xp - xyzmin.x)*dinv.x;
        xp_grid[1] = (yp - xyzmin.y)*dinv.y;
        xp_grid[2] = (zp - xyzmin.z)*dinv.z;
#elif defined(WARPX_DIM_XZ)
        xp_grid[0] = (xp - xyzmin.x)*dinv.x;
        xp_grid[1] = (zp - xyzmin.z)*dinv.z;
#elif defined(WARPX_DIM_1D_Z)
        xp_grid[0] = (zp - xyzmin.z)*dinv.z;
#elif defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
        const double rp = std::sqrt(xp*xp + yp*yp);
        xp_grid[0] = (rp - xyzmin.x)*dinv.x;
#if defined(WARPX_DIM_RZ)
        xp_grid[1] = (zp - xyzmin.z)*dinv.z;
#endif
#elif defined(WARPX_DIM_RSPHERE)
        const double rp = std::sqrt(xp*xp + yp*yp + zp*zp);
        xp_grid[0] = (rp - xyzmin.x)*dinv.x;
#endif

        // Check if particle's position is out of bounds
        for (int dim = 0; dim < AMREX_SPACEDIM; dim++) {
            if ( (do_cropping[dim][0] && xp_grid[dim] <= domain_double[dim][0]) ||
                 (do_cropping[dim][1] && xp_grid[dim] >= domain_double[dim][1])) {
                return true;
            }
        }
        return false;

    }

    /* \brief Add or subtract a small percent of energy from a
     *        pair of particles such that momentum is not disturbed.
     *
     * This is done by treating it as an inelastic scattering event
     * with potential U = deltaE and zero scattering angle
     * deltaE > 0 ==> need to take energy away
     * deltaE < 0 ==> need to add energy
     *
     * \param[in/out] uxp, uyp, uzp momenta of the particles
     * \param[in] w weight of the particles
     * \param[in] indices indices of particles, listed in cell order
     * \param[in] cell_start start index of particles in the cell
     * \param[in] cell_stop start index of particles in the next cell
     * \param[in] mass mass of the particles
     * \param[in] energy_fraction fraction of pair's relative energy to change
     * \param[in/out] deltaE amount of energy to be distributed in this species
     */
    template <typename T_index>
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    bool ModifyEnergyPairwise (amrex::ParticleReal * const AMREX_RESTRICT uxp, //NOLINT(readability-non-const-parameter)
                               amrex::ParticleReal * const AMREX_RESTRICT uyp, //NOLINT(readability-non-const-parameter)
                               amrex::ParticleReal * const AMREX_RESTRICT uzp, //NOLINT(readability-non-const-parameter)
                               const amrex::ParticleReal * const AMREX_RESTRICT w,
                               T_index const * const AMREX_RESTRICT indices,
                               T_index const cell_start,
                               T_index const cell_stop,
                               amrex::ParticleReal const mass,
                               amrex::ParticleReal const energy_fraction,
                               amrex::ParticleReal & deltaE )
    {
        using namespace amrex::literals;

        constexpr auto c2 = PhysConst::c2;

        int const numCell = (cell_stop - cell_start);

        if (numCell < 2) {
            return true;
        }

        // Adjust particle's momentum to absorb deltaE.
        // This loops over the particles, two at a time, distributing
        // the energy until all of it has been distributed or failing if not.
        // The loop is setup to switch between even first and odd first pairs
        // each loop over the particles.
        int loop_count = 0;
        int const max_loop_count = 10;
        int pair_offset = 0;
        T_index i1 = cell_start + pair_offset;
        bool correction_failed = false;
        while (true) {

            T_index i2 = i1 + 1;
            if (i2 == cell_stop) {
                // If i1 is the last particle, set the other particle, i2, to be the first particle
                i2 = cell_start;
            }

            int const sign = (deltaE < 0.0_prt ? -1 : 1);

            const amrex::ParticleReal ux1 = uxp[ indices[i1] ];
            const amrex::ParticleReal uy1 = uyp[ indices[i1] ];
            const amrex::ParticleReal uz1 = uzp[ indices[i1] ];
            const amrex::ParticleReal ux2 = uxp[ indices[i2] ];
            const amrex::ParticleReal uy2 = uyp[ indices[i2] ];
            const amrex::ParticleReal uz2 = uzp[ indices[i2] ];
            const amrex::ParticleReal wpmp1 = mass*w[ indices[i1] ];
            const amrex::ParticleReal wpmp2 = mass*w[ indices[i2] ];

            // For the calculations below, since it involves taking differences
            // between similar numbers, which can lose precision, to achieve machine
            // level accuracy on the energy conservation long double precision would
            // be required. However, long double is implemented inconsistently across
            // platforms, so standard precision is used here with the accordant loss
            // of precision. For practical purposes however, the loss of precision is negligible.

            const amrex::ParticleReal ux = ux1 - ux2;
            const amrex::ParticleReal uy = uy1 - uy2;
            const amrex::ParticleReal uz = uz1 - uz2;
            const amrex::ParticleReal dbetasq = (ux*ux + uy*uy + uz*uz)/c2;
            const amrex::ParticleReal gbsq1 = (ux1*ux1 + uy1*uy1 + uz1*uz1)/c2;
            const amrex::ParticleReal gbsq2 = (ux2*ux2 + uy2*uy2 + uz2*uz2)/c2;
            const amrex::ParticleReal gamma1 = std::sqrt(1.0_prt + gbsq1);
            const amrex::ParticleReal gamma2 = std::sqrt(1.0_prt + gbsq2);
            const amrex::ParticleReal E1 = wpmp1*gamma1*c2;
            const amrex::ParticleReal E2 = wpmp2*gamma2*c2;
            const amrex::ParticleReal Etot = E1 + E2;
            const amrex::ParticleReal pxtot = wpmp1*ux1 + wpmp2*ux2;
            const amrex::ParticleReal pytot = wpmp1*uy1 + wpmp2*uy2;
            const amrex::ParticleReal pztot = wpmp1*uz1 + wpmp2*uz2;
            const amrex::ParticleReal Ecm = std::sqrt(Etot*Etot - (pxtot*pxtot + pytot*pytot + pztot*pztot)*c2);
            const amrex::ParticleReal Erel = Ecm - wpmp1*c2 - wpmp2*c2;

            if (Erel > 0.0_prt) {

                // Set the amount of energy change for this pair based on the
                // relative energy in the center of momentum.
                bool deltaE_finishes = false;
                amrex::ParticleReal deltaEpair = static_cast<amrex::ParticleReal>(sign*energy_fraction)*Erel;
                if (std::abs(deltaEpair) >= std::abs(deltaE)) {
                    deltaEpair = deltaE;
                    deltaE_finishes = true;
                }

                const amrex::ParticleReal A = Etot - deltaEpair;
                const amrex::ParticleReal D = A*A + E2*E2 - E1*E1;
                const amrex::ParticleReal p2dotu = wpmp2*(ux2*ux + uy2*uy + uz2*uz);
                const amrex::ParticleReal ptdotu = pxtot*ux + pytot*uy + pztot*uz;

                // Compute coefficients for quadratic equation for alpha.
                const amrex::ParticleReal a = A*A*dbetasq - ptdotu*ptdotu;
                const amrex::ParticleReal b = D*ptdotu - 2.0_prt*A*A*p2dotu;
                // Factor A*A*E2*E2 - D*D/4 to retain small energy corrections
                // without subtracting nearly equal rest-energy-scale quantities.
                const amrex::ParticleReal c = 0.25_prt*deltaEpair
                    *(2.0_prt*E1 - deltaEpair)*(2.0_prt*E2 - deltaEpair)
                    *(2.0_prt*Etot - deltaEpair);

                const amrex::ParticleReal root = b*b - 4.0_prt*a*c;
                if (std::isfinite(a) && std::isfinite(b) && std::isfinite(c) &&
                    std::isfinite(root) && root >= 0.0_prt && amrex::Math::abs(a) > 0.0_prt) {

                    // Preserve the selected root while avoiding cancellation when b > 0.
                    const amrex::ParticleReal sqrt_root = std::sqrt(root);
                    const amrex::ParticleReal alpha = (b > 0.0_prt)
                        ? -2.0_prt*c/(b + sqrt_root)
                        : (-b + sqrt_root)/(2.0_prt*a);
                    if (std::isfinite(alpha)) {

                        // Update particle velocities.
                        const amrex::ParticleReal ratio1 = alpha/(wpmp1*c2);
                        const amrex::ParticleReal ratio2 = alpha/(wpmp2*c2);
                        uxp[ indices[i1] ] += ratio1*ux;
                        uyp[ indices[i1] ] += ratio1*uy;
                        uzp[ indices[i1] ] += ratio1*uz;
                        uxp[ indices[i2] ] -= ratio2*ux;
                        uyp[ indices[i2] ] -= ratio2*uy;
                        uzp[ indices[i2] ] -= ratio2*uz;

                        if (deltaE_finishes) {
                            deltaE = 0.0_prt;
                            break;
                        }

                        // Update energy violation.
                        deltaE -= deltaEpair;
                    }

                }

            }

            // Update particle 1 index.
            if (i1 < cell_stop - 2) {
                i1 = i2 + 1;
            } else {
                loop_count++;
                if (loop_count >= max_loop_count) {
                    correction_failed = true;
                    break;
                }

                pair_offset = 1 - pair_offset; // 0, 1, 0, 1, ...
                i1 = cell_start + pair_offset;
            }
        }

        return correction_failed;
    }

    /**
     * \brief A GPU compartible sort of a index vector vector
     * based on another GPU vector's values, sorting to decreasing order.
     * The heap-sort functions below were obtained from
     * https://www.geeksforgeeks.org/iterative-heap-sort/ and
     * modified for the current purpose. It achieves the same as
     * ```
     * std::sort(
     *    sorted_indices_data + cell_start, sorted_indices_data + cell_stop,
     *    [&momentum_bin_number_data](size_t i1, size_t i2) {
     *        return momentum_bin_number_data[i1] > momentum_bin_number_data[i2];
     *    }
     * );
     * ```
     * but with support for device execution.
    */
    struct HeapSortDecreasing {

        template <typename T_index>
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void operator() (T_index index_array[], const amrex::ParticleReal bin_array[], const T_index start, const T_index n) const
        {
            // sort index_array into a max heap structure
            for (T_index i = 1; i < n; i++)
            {
                auto j = i;
                // move child through heap if it is less than its parent
                while (j > 0 && bin_array[index_array[j+start]] < bin_array[index_array[(j - 1)/2 + start]]) {
                    // swap child and parent until branch is properly ordered
                    amrex::Swap(index_array[j+start], index_array[(j - 1)/2 + start]);
                    j = (j - 1) / 2;
                }
            }

            for (T_index i = n - 1; i > 0; i--)
            {
                // swap value of first (now the smallest value) to the new end point
                amrex::Swap(index_array[start], index_array[i+start]);

                // remake the max heap
                T_index j = 0, index;
                while (j < i) {
                    index = 2 * j + 1;

                    // if left child is larger than right child, point index variable to right child
                    if (index + 1 < i && bin_array[index_array[index+start]] > bin_array[index_array[index+1+start]]) {
                        index++;
                    }
                    // if parent is larger than child, swap parent with child having lower value
                    if (index < i && bin_array[index_array[j+start]] > bin_array[index_array[index+start]]) {
                        amrex::Swap(index_array[j+start], index_array[index+start]);
                    }
                    j = index;
                }
            }
        }
    };

    /**
     * \brief Sort, within each cell, the particle indices in decreasing order of weight.
     *
     * On entry, `indices[cell_offsets[i]:cell_offsets[i+1]]` holds the indices of the
     * particles in cell `i` (in any order). On exit, each of those ranges is ordered so
     * that `w[indices[j]]` is decreasing (stable for equal weights on GPU).
     *
     * On CUDA and HIP this is one segmented radix sort over all the particles of the tile
     * (cub / rocprim). This replaces a serial heap sort done by a single GPU thread per cell,
     * which leaves the GPU almost idle and is latency bound when there are many particles
     * per cell. On other backends, the per-cell heap sort is used.
     *
     * \param[in] n_cells number of cells (segments)
     * \param[in] np number of particles, i.e. length of `indices`
     * \param[in] cell_offsets cell offsets into `indices`, of length `n_cells+1`
     * \param[in,out] indices particle indices, grouped by cell
     * \param[in] w particle weights, indexed by particle index
     */
    template <typename T_index>
    void SortIndicesByDecreasingWeightInEachCell (int n_cells, T_index np,
                                                  T_index const * cell_offsets,
                                                  T_index * indices,
                                                  amrex::ParticleReal const * w)
    {
        if (n_cells <= 0 || np <= 1) { return; }

#if defined(AMREX_USE_CUDA) || defined(AMREX_USE_HIP)
        static_assert(std::is_integral_v<T_index>, "SortIndicesByDecreasingWeightInEachCell: T_index must be integral");

        amrex::Gpu::DeviceVector<amrex::ParticleReal> keys_in_vec(np);
        amrex::Gpu::DeviceVector<amrex::ParticleReal> keys_out_vec(np);
        amrex::Gpu::DeviceVector<T_index> values_in_vec(np);
        amrex::ParticleReal * const AMREX_RESTRICT keys_in = keys_in_vec.dataPtr();
        amrex::ParticleReal * const AMREX_RESTRICT keys_out = keys_out_vec.dataPtr();
        T_index * const AMREX_RESTRICT values_in = values_in_vec.dataPtr();

        // Gather the weights in cell order, and copy the indices (the sort is out of place)
        amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (T_index j) noexcept
        {
            T_index const ip = indices[j];
            values_in[j] = ip;
            keys_in[j] = w[ip];
        });

        auto const num_items = static_cast<int>(np);
        std::size_t temp_bytes = 0;
#   if defined(AMREX_USE_CUDA)
        AMREX_CUDA_SAFE_CALL(cub::DeviceSegmentedRadixSort::SortPairsDescending(
            nullptr, temp_bytes, keys_in, keys_out, values_in, indices,
            num_items, n_cells, cell_offsets, cell_offsets + 1,
            0, static_cast<int>(8*sizeof(amrex::ParticleReal)), amrex::Gpu::gpuStream()));
#   else
        AMREX_HIP_SAFE_CALL(rocprim::segmented_radix_sort_pairs_desc(
            nullptr, temp_bytes, keys_in, keys_out, values_in, indices,
            static_cast<unsigned int>(num_items), static_cast<unsigned int>(n_cells),
            cell_offsets, cell_offsets + 1,
            0, static_cast<unsigned int>(8*sizeof(amrex::ParticleReal)), amrex::Gpu::gpuStream()));
#   endif

        void * temp_storage = amrex::The_Arena()->alloc(std::max(temp_bytes, std::size_t(1)));

#   if defined(AMREX_USE_CUDA)
        AMREX_CUDA_SAFE_CALL(cub::DeviceSegmentedRadixSort::SortPairsDescending(
            temp_storage, temp_bytes, keys_in, keys_out, values_in, indices,
            num_items, n_cells, cell_offsets, cell_offsets + 1,
            0, static_cast<int>(8*sizeof(amrex::ParticleReal)), amrex::Gpu::gpuStream()));
#   else
        AMREX_HIP_SAFE_CALL(rocprim::segmented_radix_sort_pairs_desc(
            temp_storage, temp_bytes, keys_in, keys_out, values_in, indices,
            static_cast<unsigned int>(num_items), static_cast<unsigned int>(n_cells),
            cell_offsets, cell_offsets + 1,
            0, static_cast<unsigned int>(8*sizeof(amrex::ParticleReal)), amrex::Gpu::gpuStream()));
#   endif

        // The temporaries must outlive the asynchronous sort
        amrex::Gpu::streamSynchronize();
        amrex::The_Arena()->free(temp_storage);
#else
        auto heapSortDecreasing = HeapSortDecreasing();
        amrex::ParallelFor(n_cells, [=] AMREX_GPU_DEVICE (int i_cell) noexcept
        {
            T_index const cell_start = cell_offsets[i_cell];
            T_index const n = cell_offsets[i_cell+1] - cell_start;
            if (n > 1) { heapSortDecreasing(indices, w, cell_start, n); }
        });
#endif
    }

    /**
     * \brief Check if particle position (for gather/deposit) is within the local nodal field domain
     *
     * \param xp_n    Particle x position at time n
     * \param yp_n    Particle y position at time n
     * \param zp_n    Particle z position at time n
     * \param xp_nph  Particle x position at time n+1/2
     * \param yp_nph  Particle y position at time n+1/2
     * \param zp_nph  Particle z position at time n+1/2
     * \param dinv    3D cell size inverse
     * \param xyzmin  Physical lower bounds of domain
     * \param lo      Index lower bounds of domain
     * \param nodal_lo  Lower nodal field domain bounds
     * \param nodal_hi  Upper nodal field domain bounds
     * \return true if particle position is within bounds, false otherwise
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool isImplicitParticlePositionInBounds (
        amrex::ParticleReal const xp_n,
        amrex::ParticleReal const yp_n,
        amrex::ParticleReal const zp_n,
        amrex::ParticleReal const xp_nph,
        amrex::ParticleReal const yp_nph,
        amrex::ParticleReal const zp_nph,
        amrex::XDim3 const & dinv,
        amrex::XDim3 const & xyzmin,
        amrex::Dim3 const & lo,
        amrex::Dim3 const & nodal_lo,
        amrex::Dim3 const & nodal_hi)
    {
        using namespace amrex::literals;
        [[maybe_unused]] amrex::ParticleReal const xp_np1 = 2.0_prt*xp_nph - xp_n;
        [[maybe_unused]] amrex::ParticleReal const yp_np1 = 2.0_prt*yp_nph - yp_n;
        [[maybe_unused]] amrex::ParticleReal const zp_np1 = 2.0_prt*zp_nph - zp_n;

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
        double const x_new = lo.x + (std::sqrt(xp_np1*xp_np1 + yp_np1*yp_np1) - xyzmin.x)*dinv.x;
#elif defined(WARPX_DIM_RSPHERE)
        double const x_new = lo.x +
            (std::sqrt(xp_np1*xp_np1 + yp_np1*yp_np1 + zp_np1*zp_np1) - xyzmin.x)*dinv.x;
#elif !defined(WARPX_DIM_1D_Z)
        double const x_new = lo.x + (xp_np1 - xyzmin.x)*dinv.x;
#endif
#if !defined(WARPX_DIM_1D_Z)
        bool const x_in_bounds = x_new >= nodal_lo.x && x_new <= nodal_hi.x;
#else
        bool const x_in_bounds = true;
#endif

#if defined(WARPX_DIM_3D)
        double const y_new = lo.y + (yp_np1 - xyzmin.y)*dinv.y;
        bool const y_in_bounds = y_new >= nodal_lo.y && y_new <= nodal_hi.y;
#else
        bool const y_in_bounds = true;
#endif

#if defined(WARPX_DIM_3D)
        double const z_new = lo.z + (zp_np1 - xyzmin.z)*dinv.z;
        bool const z_in_bounds = z_new >= nodal_lo.z && z_new <= nodal_hi.z;
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
        double const z_new = lo.y + (zp_np1 - xyzmin.z)*dinv.z;
        bool const z_in_bounds = z_new >= nodal_lo.y && z_new <= nodal_hi.y;
#elif defined(WARPX_DIM_1D_Z)
        double const z_new = lo.x + (zp_np1 - xyzmin.z)*dinv.z;
        bool const z_in_bounds = z_new >= nodal_lo.x && z_new <= nodal_hi.x;
#else
        bool const z_in_bounds = true;
#endif

        return x_in_bounds && y_in_bounds && z_in_bounds;
    }

    /**
     * \brief Check for grid crossing errors after Villasenor mass matrix deposition and abort if any found
     *
     * \param grid_crossing_error_count  Buffer containing three error counts in x, y, z order
     * \param max_grid_crossings  Maximum allowed crossings per direction
     */
    AMREX_INLINE
    void CheckGridCrossingErrors (amrex::Gpu::Buffer<int>& grid_crossing_error_count,
                                  const int max_grid_crossings)
    {
        const int* h_errors = grid_crossing_error_count.copyToHost();
        const int h_error_x = h_errors[0];
        const int h_error_y = h_errors[1];
        const int h_error_z = h_errors[2];
        if (h_error_x > 0 || h_error_y > 0 || h_error_z > 0) {
            std::string error_msg = "Villasenor mass matrix deposition error: particles exceeded max_grid_crossings.\n";
            if (h_error_x > 0) {
                error_msg += "  X-direction: " + std::to_string(h_error_x) + " particles\n";
            }
            if (h_error_y > 0) {
                error_msg += "  Y-direction: " + std::to_string(h_error_y) + " particles\n";
            }
            if (h_error_z > 0) {
                error_msg += "  Z-direction: " + std::to_string(h_error_z) + " particles\n";
            }
            error_msg += "Consider decreasing time step or increasing particles.max_grid_crossings (current: " +
                         std::to_string(max_grid_crossings) + ")";
            WARPX_ABORT_WITH_MESSAGE(error_msg);
        }
    }
}

#endif // WARPX_PARTICLE_UTILS_H_
