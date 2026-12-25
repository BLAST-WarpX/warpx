/* Copyright 2021 Andrew Myers, Eya Dammak
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */

#include "WarpX.H"
#include "EmbeddedBoundary/Enabled.H"
#include "EmbeddedBoundary/DistanceToEB.H"
#include "Particles/ParticleBoundaryBuffer.H"
#include "Particles/MultiParticleContainer.H"
#include "Utils/TextMsg.H"
#include "Particles/Pusher/GetAndSetPosition.H"
#include "Particles/Pusher/UpdatePosition.H"

#include <ablastr/particles/NodalFieldGather.H>
#include <ablastr/profiler/ProfilerWrapper.H>

#include <AMReX_Geometry.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Reduce.H>
#include <AMReX_Tuple.H>
#include <AMReX.H>
#include <AMReX_Algorithm.H>
#include <AMReX_RealVect.H>

using namespace amrex::literals;


struct IsOutsideDomainBoundary {
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_plo;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_phi;
    int m_idim;
    int m_iside;

    template <typename SrcData>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int operator() (const SrcData& src,
                    int ip, const amrex::RandomEngine& /*engine*/) const noexcept
    {
        const auto& p = src.getSuperParticle(ip);
        if (m_iside == 0) {
            if (p.pos(m_idim) < m_plo[m_idim]) { return 1; }
        } else {
            if (p.pos(m_idim) >= m_phi[m_idim]) { return 1; }
        }
        return 0;
    }
};

struct FindEmbeddedBoundaryIntersection {
    int m_step_index;
    int m_delta_index;
    int m_time_index;
    int m_normal_index;
    int m_step;
    amrex::Real m_cur_time;
    amrex::Real m_dt;
    amrex::Array4<const amrex::Real> m_phiarr;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_dxi;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_plo;
    amrex::ParticleReal m_mass;

    template <typename DstData, typename SrcData>
    AMREX_GPU_HOST_DEVICE
    void operator() (const DstData& dst, const SrcData& src,
                     int src_i, int dst_i) const noexcept
    {
        // Copy all particle attributes, from the source to the destination
        dst.m_idcpu[dst_i] = src.m_idcpu[src_i];
        for (int j = 0; j < SrcData::NAR; ++j) {
            dst.m_rdata[j][dst_i] = src.m_rdata[j][src_i];
        }
        for (int j = 0; j < src.m_num_runtime_real; ++j) {
            dst.m_runtime_rdata[j][dst_i] = src.m_runtime_rdata[j][src_i];
        }
        for (int j = 0; j < src.m_num_runtime_int; ++j) {
            dst.m_runtime_idata[j][dst_i] = src.m_runtime_idata[j][src_i];
        }

        // Modify the position of the destination particle:
        // Move it to the point of intersection with the embedded boundary
        // (which is found by using a bisection algorithm)

        const auto& p = dst.getSuperParticle(dst_i);
        amrex::ParticleReal xp, yp, zp;
        get_particle_position( p, xp, yp, zp );
        amrex::ParticleReal const ux = dst.m_rdata[PIdx::ux][dst_i];
        amrex::ParticleReal const uy = dst.m_rdata[PIdx::uy][dst_i];
        amrex::ParticleReal const uz = dst.m_rdata[PIdx::uz][dst_i];

        // Temporary variables to avoid implicit capture
        amrex::Real const dt = m_dt;
        amrex::Array4<amrex::Real const> const phiarr = m_phiarr;
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const dxi = m_dxi;
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const plo = m_plo;
        amrex::ParticleReal const mass = m_mass;

        // Bisection algorithm to find the point where phi(x,y,z)=0 (i.e. on the embedded boundary)
        amrex::Real const dt_fraction = amrex::bisect( 0.0, 1.0,
            [=] (amrex::Real dt_frac) {
                int i, j, k;
                amrex::Real W[AMREX_SPACEDIM][2];
                amrex::ParticleReal x_temp=xp, y_temp=yp, z_temp=zp;
                UpdatePosition(x_temp, y_temp, z_temp, ux, uy, uz, -dt_frac*dt, mass);
                ablastr::particles::compute_weights<amrex::IndexType::NODE>(
                    x_temp, y_temp, z_temp, plo, dxi, i, j, k, W);
                amrex::Real const phi_value = ablastr::particles::interp_field_nodal(i, j, k, W, phiarr);
                return phi_value;
            } );

        // Also record the real time on the destination
        dst.m_runtime_idata[m_step_index][dst_i] = m_step;
        dst.m_runtime_rdata[m_delta_index][dst_i] = (1._rt- dt_fraction)*m_dt;
        dst.m_runtime_rdata[m_time_index][dst_i] = m_cur_time - dt_fraction*m_dt;

        // Now that dt_fraction has be obtained (with bisect)
        // Save the corresponding position of the particle at the boundary
        amrex::ParticleReal x_temp=xp, y_temp=yp, z_temp=zp;
        UpdatePosition(x_temp, y_temp, z_temp, ux, uy, uz, -dt_fraction*m_dt, m_mass);

        // Compute the surface normal (in 3D Cartesian coordinates) at the intersection point
        auto const n3d = DistanceToEB::interp_normal(x_temp, y_temp, z_temp, plo, dxi, phiarr);

        // record the position of the intersection point on the destination
#if (defined WARPX_DIM_3D)
        dst.m_rdata[PIdx::x][dst_i] = x_temp;
        dst.m_rdata[PIdx::y][dst_i] = y_temp;
        dst.m_rdata[PIdx::z][dst_i] = z_temp;
#elif (defined WARPX_DIM_XZ)
        dst.m_rdata[PIdx::x][dst_i] = x_temp;
        dst.m_rdata[PIdx::z][dst_i] = z_temp;
#elif (defined WARPX_DIM_RZ)
        dst.m_rdata[PIdx::r][dst_i] = std::sqrt(x_temp*x_temp + y_temp*y_temp);
        dst.m_rdata[PIdx::z][dst_i] = z_temp;
        dst.m_rdata[PIdx::theta][dst_i] = std::atan2(y_temp, x_temp);
#elif (defined WARPX_DIM_1D_Z)
        dst.m_rdata[PIdx::z][dst_i] = z_temp;
#elif (defined WARPX_DIM_RCYLINDER)
        dst.m_rdata[PIdx::r][dst_i] = std::sqrt(x_temp*x_temp + y_temp*y_temp);
#elif (defined WARPX_DIM_RSPHERE)
        dst.m_rdata[PIdx::r][dst_i] = std::sqrt(x_temp*x_temp + y_temp*y_temp + z_temp*z_temp);
#endif

        // record the surface normal (in 3D Cartesian coordinates) on the destination
        dst.m_runtime_rdata[m_normal_index][dst_i]   = n3d[0];
        dst.m_runtime_rdata[m_normal_index+1][dst_i] = n3d[1];
        dst.m_runtime_rdata[m_normal_index+2][dst_i] = n3d[2];

        // flip id to positive in destination
        amrex::ParticleIDWrapper{dst.m_idcpu[dst_i]}.make_valid();
    }
};

struct CopyAndTimestamp {
    int m_step_index;
    int m_delta_index;
    int m_time_index;
    int m_normal_index;
    int m_step;
    amrex::Real m_cur_time;
    amrex::Real m_dt;
    int m_idim;
    int m_iside;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_plo;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_phi;

    template <typename DstData, typename SrcData>
    AMREX_GPU_HOST_DEVICE
    void operator() (const DstData& dst, const SrcData& src,
                     int src_i, int dst_i) const noexcept
    {
        dst.m_idcpu[dst_i] = src.m_idcpu[src_i];
        for (int j = 0; j < SrcData::NAR; ++j) {
            dst.m_rdata[j][dst_i] = src.m_rdata[j][src_i];
        }
        for (int j = 0; j < src.m_num_runtime_real; ++j) {
            dst.m_runtime_rdata[j][dst_i] = src.m_runtime_rdata[j][src_i];
        }
        for (int j = 0; j < src.m_num_runtime_int; ++j) {
            dst.m_runtime_idata[j][dst_i] = src.m_runtime_idata[j][src_i];
        }

        // --- 1. Inward-pointing unit normal ---
        // iside == 0 (lo) -> +1.0, iside == 1 (hi) -> -1.0
        amrex::GpuArray<amrex::Real, 3> n = {0._rt, 0._rt, 0._rt};
        n[m_idim] = amrex::Real(1 - 2 * m_iside);

        // In 2D (AMREX_SPACEDIM == 2), idim == 1 corresponds to z (index 2 in nx,ny,nz)
#if defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
        dst.m_runtime_rdata[m_normal_index][dst_i]     = (m_idim == 0) ? n[0] : 0._rt;
        dst.m_runtime_rdata[m_normal_index + 1][dst_i] = 0._rt;
        dst.m_runtime_rdata[m_normal_index + 2][dst_i] = (m_idim == 1) ? n[1] : 0._rt;
#else
        dst.m_runtime_rdata[m_normal_index][dst_i]     = n[0];
        dst.m_runtime_rdata[m_normal_index + 1][dst_i] = n[1];
        dst.m_runtime_rdata[m_normal_index + 2][dst_i] = n[2];
#endif

        // --- 2. Relativistic velocity v = u / gamma ---
        const amrex::Real ux = dst.m_rdata[PIdx::ux][dst_i];
        const amrex::Real uy = dst.m_rdata[PIdx::uy][dst_i];
        const amrex::Real uz = dst.m_rdata[PIdx::uz][dst_i];
        const amrex::Real inv_c2 = 1._rt / (PhysConst::c * PhysConst::c);
        const amrex::Real inv_gamma = 1._rt / std::sqrt(1._rt + (ux*ux + uy*uy + uz*uz) * inv_c2);

        const amrex::Real vx = ux * inv_gamma;
        const amrex::Real vy = uy * inv_gamma;
        const amrex::Real vz = uz * inv_gamma;

        // Velocity component along the boundary axis
#if defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
        const amrex::Real v_axis = (m_idim == 0) ? vx : vz;
#else
        const amrex::Real v_axis = (m_idim == 0) ? vx : ((m_idim == 1) ? vy : vz);
#endif

        // --- 3. Exact backtrack to the boundary plane ---
        const amrex::Real pos_wall = (m_iside == 0) ? m_plo[m_idim] : m_phi[m_idim];
        const amrex::Real pos_axis = dst.m_rdata[m_idim][dst_i];
        const amrex::Real d_past = pos_axis - pos_wall;

        amrex::Real dt_since_hit = (v_axis != 0._rt) ? (d_past / v_axis) : 0._rt;
        // Clamp to [0, m_dt] to guard against numerical edge cases
        dt_since_hit = amrex::max(0._rt, amrex::min(m_dt, dt_since_hit));

        // Snap the boundary axis exactly to the wall and backtrack the other axes
#if defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
        dst.m_rdata[0][dst_i] = (m_idim == 0) ? pos_wall : (dst.m_rdata[0][dst_i] - vx * dt_since_hit);
        dst.m_rdata[1][dst_i] = (m_idim == 1) ? pos_wall : (dst.m_rdata[1][dst_i] - vz * dt_since_hit);
#else
        dst.m_rdata[0][dst_i] = (m_idim == 0) ? pos_wall : (dst.m_rdata[0][dst_i] - vx * dt_since_hit);
        dst.m_rdata[1][dst_i] = (m_idim == 1) ? pos_wall : (dst.m_rdata[1][dst_i] - vy * dt_since_hit);
        dst.m_rdata[2][dst_i] = (m_idim == 2) ? pos_wall : (dst.m_rdata[2][dst_i] - vz * dt_since_hit);
#endif

        // --- 4. Store timestamps ---
        // Remaining time in the step after hitting the wall
        const amrex::Real delta_t = m_dt - dt_since_hit;
        dst.m_runtime_idata[m_step_index][dst_i] = m_step;
        dst.m_runtime_rdata[m_delta_index][dst_i] = delta_t;
        dst.m_runtime_rdata[m_time_index][dst_i] = m_cur_time - dt_since_hit;

        // flip id to positive in destination
        amrex::ParticleIDWrapper{dst.m_idcpu[dst_i]}.make_valid();
    }
};


ParticleBoundaryBuffer::ParticleBoundaryBuffer ()
{
    m_particle_containers.resize(numBoundaries());
    m_do_boundary_buffer.resize(numBoundaries());
    m_do_any_boundary.resize(numBoundaries(), 0);
    m_boundary_names.resize(numBoundaries());

    for (int i = 0; i < numBoundaries(); ++i)
    {
        m_particle_containers[i].resize(numSpecies());
        m_do_boundary_buffer[i].resize(numSpecies(), 0);
    }

#if defined(WARPX_DIM_1D_Z)
    constexpr auto idx_zlo = 0;
    constexpr auto idx_zhi = 1;
#elif (defined WARPX_DIM_RCYLINDER) || (defined WARPX_DIM_RSPHERE)
    constexpr auto idx_xlo = 0;
    constexpr auto idx_xhi = 1;
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
    constexpr auto idx_xlo = 0;
    constexpr auto idx_xhi = 1;
    constexpr auto idx_zlo = 2;
    constexpr auto idx_zhi = 3;
#else
    constexpr auto idx_xlo = 0;
    constexpr auto idx_xhi = 1;
    constexpr auto idx_ylo = 2;
    constexpr auto idx_yhi = 3;
    constexpr auto idx_zlo = 4;
    constexpr auto idx_zhi = 5;
#endif

    bool const eb_enabled = EB::enabled();

    for (int ispecies = 0; ispecies < numSpecies(); ++ispecies)
    {
        const amrex::ParmParse pp_species(getSpeciesNames()[ispecies]);
#if defined(WARPX_DIM_1D_Z)
        pp_species.query("save_particles_at_zlo", m_do_boundary_buffer[idx_zlo][ispecies]);
        pp_species.query("save_particles_at_zhi", m_do_boundary_buffer[idx_zhi][ispecies]);
#elif (defined WARPX_DIM_RCYLINDER) || (defined WARPX_DIM_RSPHERE)
        pp_species.query("save_particles_at_xlo", m_do_boundary_buffer[idx_xlo][ispecies]);
        pp_species.query("save_particles_at_xhi", m_do_boundary_buffer[idx_xhi][ispecies]);
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
        pp_species.query("save_particles_at_xlo", m_do_boundary_buffer[idx_xlo][ispecies]);
        pp_species.query("save_particles_at_xhi", m_do_boundary_buffer[idx_xhi][ispecies]);
        pp_species.query("save_particles_at_zlo", m_do_boundary_buffer[idx_zlo][ispecies]);
        pp_species.query("save_particles_at_zhi", m_do_boundary_buffer[idx_zhi][ispecies]);
#else
        pp_species.query("save_particles_at_xlo", m_do_boundary_buffer[idx_xlo][ispecies]);
        pp_species.query("save_particles_at_xhi", m_do_boundary_buffer[idx_xhi][ispecies]);
        pp_species.query("save_particles_at_ylo", m_do_boundary_buffer[idx_ylo][ispecies]);
        pp_species.query("save_particles_at_yhi", m_do_boundary_buffer[idx_yhi][ispecies]);
        pp_species.query("save_particles_at_zlo", m_do_boundary_buffer[idx_zlo][ispecies]);
        pp_species.query("save_particles_at_zhi", m_do_boundary_buffer[idx_zhi][ispecies]);
#endif

        if (eb_enabled) { pp_species.query("save_particles_at_eb", m_do_boundary_buffer[AMREX_SPACEDIM*2][ispecies]); }

        // Set the flag whether the boundary is active or any species
        for (int i = 0; i < numBoundaries(); ++i) {
            if (m_do_boundary_buffer[i][ispecies]) { m_do_any_boundary[i] = 1; }
        }
    }

#if defined(WARPX_DIM_1D_Z)
    m_boundary_names[idx_zlo] = "zlo";
    m_boundary_names[idx_zhi] = "zhi";
#elif (defined WARPX_DIM_RCYLINDER) || (defined WARPX_DIM_RSPHERE)
    m_boundary_names[idx_xlo] = "xlo";
    m_boundary_names[idx_xhi] = "xhi";
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
    m_boundary_names[idx_xlo] = "xlo";
    m_boundary_names[idx_xhi] = "xhi";
    m_boundary_names[idx_zlo] = "zlo";
    m_boundary_names[idx_zhi] = "zhi";
#else
    m_boundary_names[idx_xlo] = "xlo";
    m_boundary_names[idx_xhi] = "xhi";
    m_boundary_names[idx_ylo] = "ylo";
    m_boundary_names[idx_yhi] = "yhi";
    m_boundary_names[idx_zlo] = "zlo";
    m_boundary_names[idx_zhi] = "zhi";
#endif
    if (eb_enabled) { m_boundary_names[AMREX_SPACEDIM*2] = "eb"; }
}

void ParticleBoundaryBuffer::printNumParticles () const {
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
    {
        for (int iside = 0; iside < 2; ++iside)
        {
            const auto& buffer = m_particle_containers[2*idim+iside];
            for (int i = 0; i < numSpecies(); ++i)
            {
                const auto np = buffer[i].isDefined() ? buffer[i].TotalNumberOfParticles(false) : 0;
                amrex::Print() << Utils::TextMsg::Info(
                    "Species " + getSpeciesNames()[i] + " has "
                    + std::to_string(np) + " particles in the boundary buffer "
                    + "for side " + std::to_string(iside) + " of dim " + std::to_string(idim)
                );
            }
        }
    }

    if (EB::enabled()) {
        auto const & buffer = m_particle_containers[2 * AMREX_SPACEDIM];
        for (int i = 0; i < numSpecies(); ++i) {
            const auto np = buffer[i].isDefined() ? buffer[i].TotalNumberOfParticles(false) : 0;
            amrex::Print() << Utils::TextMsg::Info(
                    "Species " + getSpeciesNames()[i] + " has "
                    + std::to_string(np) + " particles in the EB boundary buffer"
            );
        }
    }
}

void ParticleBoundaryBuffer::redistribute () {
    for (int i = 0; i < numBoundaries(); ++i)
    {
        auto& buffer = m_particle_containers[i];
        for (int ispecies = 0; ispecies < numSpecies(); ++ispecies)
        {
            auto& species_buffer = buffer[ispecies];
            if (species_buffer.isDefined()) {
                // do not remove particles with negative ids
                species_buffer.Redistribute(0, -1, 0, 0, false);
            }
        }
    }
}

const std::vector<std::string>& ParticleBoundaryBuffer::getSpeciesNames() const
{
    if (!m_species_names_initialized)
    {
        const amrex::ParmParse pp_particles("particles");
        pp_particles.queryarr("species_names", m_species_names);
        m_species_names_initialized = true;
    }
    return m_species_names;
}

void ParticleBoundaryBuffer::clearParticles () {
    for (int i = 0; i < numBoundaries(); ++i)
    {
        clearParticles(i);
    }
}

void ParticleBoundaryBuffer::clearParticles (int const i) {
    auto& buffer = m_particle_containers[i];
    for (int ispecies = 0; ispecies < numSpecies(); ++ispecies)
    {
        auto& species_buffer = buffer[ispecies];
        if (species_buffer.isDefined()) { species_buffer.clearParticles(); }
    }
}

void ParticleBoundaryBuffer::gatherParticlesFromDomainBoundaries (
    MultiParticleContainer& mypc,
    int step_scraped, amrex::Real cur_time)
{
    ABLASTR_PROFILE("ParticleBoundaryBuffer::gatherParticles");

    using PIter = amrex::ParConstIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>;
    const auto& warpx_instance = WarpX::GetInstance();
    const amrex::Geometry& geom = warpx_instance.Geom(0);
    auto plo = geom.ProbLoArray();
    auto phi = geom.ProbHiArray();
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
    {
        if (geom.isPeriodic(idim)) { continue; }
        for (int iside = 0; iside < 2; ++iside)
        {
            auto& buffer = m_particle_containers[2*idim+iside];
            for (int i = 0; i < numSpecies(); ++i)
            {
                if (!m_do_boundary_buffer[2*idim+iside][i]) { continue; }
                const WarpXParticleContainer& pc = mypc.GetParticleContainer(i);
                if (!buffer[i].isDefined())
                {
                    buffer[i] = pc.make_alike<>();
                    buffer[i].SetArena(amrex::The_Pinned_Arena());
                    buffer[i].AddIntComp("stepScraped", true);
                    buffer[i].AddRealComp("deltaTimeScraped", true);
                    buffer[i].AddRealComp("timeScraped", true);
                    buffer[i].AddRealComp("nx", true);
                    buffer[i].AddRealComp("ny", true);
                    buffer[i].AddRealComp("nz", true);
                }

                auto& species_buffer = buffer[i];
                for (int lev = 0; lev < pc.numLevels(); ++lev){
                    for(PIter pti(pc, lev); pti.isValid(); ++pti){
                        species_buffer.DefineAndReturnParticleTile(
                            lev, pti.index(), pti.LocalTileIndex());
                    }
                }

                for (int lev = 0; lev < pc.numLevels(); ++lev)
                {
                    for (PIter pti(pc, lev); pti.isValid(); ++pti) {
                        species_buffer.DefineAndReturnParticleTile(
                            lev, pti.index(), pti.LocalTileIndex());
                    }

                    const auto& plevel = pc.GetParticles(lev);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for(PIter pti(pc, lev); pti.isValid(); ++pti)
                    {
                        auto index = std::make_pair(pti.index(), pti.LocalTileIndex());

                        auto& ptile_buffer =
                            species_buffer.ParticlesAt(lev, pti.index(), pti.LocalTileIndex());

                        const auto& ptile = plevel.at(index);
                        auto np = ptile.numParticles();
                        if (np == 0) { continue; }

                        auto predicate = IsOutsideDomainBoundary{plo, phi, idim, iside};

                        const auto ptile_data = ptile.getConstParticleTileData();

                        amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
                        amrex::ReduceData<int> reduce_data(reduce_op);
                        {
                          ABLASTR_PROFILE("ParticleBoundaryBuffer::gatherParticles::count_out_of_bounds");
#ifdef AMREX_USE_GPU
                          const amrex::RandomEngine rng{nullptr};
#else
                          const amrex::RandomEngine rng{};
#endif
                          reduce_op.eval(np, reduce_data, [=] AMREX_GPU_HOST_DEVICE (int ip)
                                         { return predicate(ptile_data, ip, rng) ? 1 : 0; });
                        }

                        auto dst_index = ptile_buffer.numParticles();
                        {
                          ABLASTR_PROFILE("ParticleBoundaryBuffer::gatherParticles::resize");
                          auto np_to_add = amrex::get<0>(reduce_data.value());
                          auto new_np = dst_index + np_to_add;
                          const amrex::Long capacity = ptile_buffer.capacity() / species_buffer.superParticleSize();
                          // reserve space to avoid many small resize operations for performance reasons
                          // the resize below will not shrink the capacity
                          if (new_np > capacity) { ptile_buffer.reserve(2*new_np); }
                          ptile_buffer.resize(new_np);
                        }
                        {
                          ABLASTR_PROFILE("ParticleBoundaryBuffer::gatherParticles::filterAndTransform");
                          auto& warpx = WarpX::GetInstance();
                          const auto dt = warpx.getdt(pti.GetLevel());
                          auto & buf = buffer[i];
                          const int step_scraped_index = buf.GetIntCompIndex("stepScraped") - WarpXParticleContainer::NArrayInt;
                          const int delta_index = buf.GetRealCompIndex("deltaTimeScraped") - WarpXParticleContainer::NArrayReal;
                          const int time_scraped_index = buf.GetRealCompIndex("timeScraped") - WarpXParticleContainer::NArrayReal;
                          const int normal_index = buf.GetRealCompIndex("nx") - WarpXParticleContainer::NArrayReal;
                          amrex::filterAndTransformParticles(ptile_buffer, ptile,
                                                             predicate,
                                                             CopyAndTimestamp{step_scraped_index, delta_index, time_scraped_index, normal_index,
                                                                    step_scraped, cur_time, dt, idim, iside, plo, phi},
                                                             0, dst_index);
                        }
                    }
                }
            }
        }
    }
}

void ParticleBoundaryBuffer::gatherParticlesFromEmbeddedBoundaries (
    MultiParticleContainer& mypc, ablastr::fields::MultiLevelScalarField const& distance_to_eb,
    int step_scraped, amrex::Real cur_time)
{
    if (EB::enabled()) {
        ABLASTR_PROFILE("ParticleBoundaryBuffer::gatherParticles::EB");


        using PIter = amrex::ParConstIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>;
        const auto &warpx_instance = WarpX::GetInstance();
        const amrex::Geometry &geom = warpx_instance.Geom(0);
        auto plo = geom.ProbLoArray();

        auto& buffer = m_particle_containers[m_particle_containers.size()-1];
        for (int i = 0; i < numSpecies(); ++i)
        {
            if (!m_do_boundary_buffer[AMREX_SPACEDIM*2][i]) { continue; }
            const auto& pc = mypc.GetParticleContainer(i);
            if (!buffer[i].isDefined())
            {
                buffer[i] = pc.make_alike<>();
                buffer[i].SetArena(amrex::The_Pinned_Arena());
                buffer[i].AddIntComp("stepScraped", true);
                buffer[i].AddRealComp("deltaTimeScraped", true);
                buffer[i].AddRealComp("timeScraped", true);
                buffer[i].AddRealComp("nx", true);
                buffer[i].AddRealComp("ny", true);
                buffer[i].AddRealComp("nz", true);

            }

            auto& species_buffer = buffer[i];
            for (int lev = 0; lev < pc.numLevels(); ++lev) {
                for (PIter pti(pc, lev); pti.isValid(); ++pti) {
                    species_buffer.DefineAndReturnParticleTile(
                        lev, pti.index(), pti.LocalTileIndex());
                }
            }

            for (int lev = 0; lev < pc.numLevels(); ++lev)
            {
                const auto& plevel = pc.GetParticles(lev);
                auto dxi = warpx_instance.Geom(lev).InvCellSizeArray();
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for (PIter pti(pc, lev); pti.isValid(); ++pti) {
                    auto phiarr = (*distance_to_eb[lev])[pti].array();  // signed distance function
                    auto index = std::make_pair(pti.index(), pti.LocalTileIndex());
                    if (!plevel.contains(index)) { continue; }

                    const auto getPosition = GetParticlePosition<PIdx>(pti);
                    auto &ptile_buffer = species_buffer.DefineAndReturnParticleTile(lev, pti.index(),
                                                                                    pti.LocalTileIndex());
                    const auto &ptile = plevel.at(index);
                    auto np = ptile.numParticles();
                    if (np == 0) { continue; }

                    using SrcData = WarpXParticleContainer::ParticleTileType::ConstParticleTileDataType;
                    auto predicate = [=] AMREX_GPU_HOST_DEVICE(const SrcData & /*src*/, const int ip)
                            /* NVCC 11.3.109 chokes in C++17 on this: noexcept */
                    {
                        amrex::ParticleReal xp, yp, zp;
                        getPosition(ip, xp, yp, zp);

                        amrex::Real const phi_value = ablastr::particles::doGatherScalarFieldNodal(
                            xp, yp, zp, phiarr, dxi, plo
                        );
                        return phi_value < 0.0 ? 1 : 0;
                    };

                    const auto ptile_data = ptile.getConstParticleTileData();

                    amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
                    amrex::ReduceData<int> reduce_data(reduce_op);
                    {
                        ABLASTR_PROFILE("ParticleBoundaryBuffer::gatherParticles::count_out_of_boundsEB");
                        reduce_op.eval(np, reduce_data,
                                       [=] AMREX_GPU_HOST_DEVICE(int ip) { return predicate(ptile_data, ip) ? 1 : 0; });
                    }

                    auto dst_index = ptile_buffer.numParticles();
                    {
                        ABLASTR_PROFILE("ParticleBoundaryBuffer::gatherParticles::resize_eb");
                        auto np_to_add = amrex::get<0>(reduce_data.value());
                        auto new_np = dst_index + np_to_add;
                        const amrex::Long capacity = ptile_buffer.capacity() / species_buffer.superParticleSize();
                        // reserve space to avoid many small resize operations for performance reasons
                          // the resize below will not shrink the capacity
                        if (new_np > capacity) { ptile_buffer.reserve(2*new_np); }
                        ptile_buffer.resize(new_np);
                    }
                    auto &warpx = WarpX::GetInstance();
                    const auto dt = warpx.getdt(pti.GetLevel());
                    auto & buf = buffer[i];
                    const int step_scraped_index = buf.GetIntCompIndex("stepScraped") - WarpXParticleContainer::NArrayInt;
                    const int delta_index = buf.GetRealCompIndex("deltaTimeScraped") - WarpXParticleContainer::NArrayReal;
                    const int time_scraped_index = buf.GetRealCompIndex("timeScraped") - WarpXParticleContainer::NArrayReal;
                    const int normal_index = buf.GetRealCompIndex("nx") - WarpXParticleContainer::NArrayReal;

                    {
                        ABLASTR_PROFILE("ParticleBoundaryBuffer::gatherParticles::filterTransformEB");
                        amrex::filterAndTransformParticles(ptile_buffer, ptile, predicate,
                                                           FindEmbeddedBoundaryIntersection{step_scraped_index, delta_index,
                                                                                            time_scraped_index, normal_index,
                                                                                            step_scraped, cur_time, dt, phiarr, dxi, plo,
                                                                                            pc.getMass()},
                                                           0, dst_index);

                    }
                }
            }
        }
    }
}

int ParticleBoundaryBuffer::getNumParticlesInContainer(
        const std::string& species_name, int boundary, bool local) {

    auto& buffer = m_particle_containers[boundary];
    auto index = WarpX::GetInstance().GetPartContainer().getSpeciesID(species_name);

    if (buffer[index].isDefined()){
        return static_cast<int>(buffer[index].TotalNumberOfParticles(false, local));
    }
    else{
        return 0;
    }
}

WarpXParticleContainer::Base &
ParticleBoundaryBuffer::getParticleBuffer(const std::string& species_name, int boundary) {

    auto& buffer = m_particle_containers[boundary];
    auto index = WarpX::GetInstance().GetPartContainer().getSpeciesID(species_name);

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_do_boundary_buffer[boundary][index],
                                     "Attempted to get particle buffer for boundary "
                                     + std::to_string(boundary) + ", which is not used!");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(buffer[index].isDefined(),
                                     "Tried to get a buffer that is not defined!");

    return buffer[index];
}

WarpXParticleContainer::Base *
ParticleBoundaryBuffer::getParticleBufferPointer(const std::string& species_name, int boundary) {

    auto& buffer = m_particle_containers[boundary];
    auto index = WarpX::GetInstance().GetPartContainer().getSpeciesID(species_name);

    return &buffer[index];
}
