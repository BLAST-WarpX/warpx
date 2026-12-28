/* Copyright 2019-2020 Andrew Myers, Axel Huebl, David Grote
 * Jean-Luc Vay, Luca Fedeli, Maxence Thevenet
 * Michael Rowan, Remi Lehe, Revathi Jambunathan
 * Weiqun Zhang, Yinjian Zhao, levinem
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "WarpXParticleContainer.H"

#include "ablastr/particles/DepositCharge.H"
#include "Deposition/ChargeDeposition.H"
#include "Deposition/CurrentDeposition.H"
#include "Deposition/VarianceAccumulationBuffer.H"
#include "Deposition/TemperatureDeposition.H"
#include "Deposition/MassMatricesDeposition.H"
#include "Deposition/SharedDepositionUtils.H"
#include "EmbeddedBoundary/Enabled.H"
#include "Fields.H"
#include "Pusher/GetAndSetPosition.H"
#include "Pusher/UpdatePosition.H"
#include "ParticleBoundaries_K.H"
#include "Utils/TextMsg.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "Utils/WarpXConst.H"
#include "Utils/Parser/ParserUtils.H"
#include "WarpX.H"

#include <ablastr/coarsen/average.H>
#include <ablastr/profiler/ProfilerWrapper.H>
#include <ablastr/utils/Communication.H>

#include <AMReX.H>
#include <AMReX_AmrCore.H>
#include <AMReX_AmrParGDB.H>
#include <AMReX_BLassert.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Config.H>
#include <AMReX_Dim3.H>
#include <AMReX_Extension.H>
#include <AMReX_FabArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuAllocators.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuBuffer.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuControl.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IndexType.H>
#include <AMReX_IntVect.H>
#include <AMReX_LayoutData.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_PODVector.H>
#include <AMReX_ParGDB.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Particle.H>
#include <AMReX_ParticleContainerBase.H>
#include <AMReX_ParticleTile.H>
#include <AMReX_ParticleTransformation.H>
#include <AMReX_ParticleUtil.H>
#include <AMReX_Random.H>
#include <AMReX_Utility.H>
#ifdef AMREX_USE_EB
#   include "EmbeddedBoundary/ParticleBoundaryProcess.H"
#   include "EmbeddedBoundary/ParticleScraper.H"
#endif

#ifdef AMREX_USE_OMP
#   include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <optional>
#include <string>

using namespace amrex;

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
namespace
{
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
}
#endif

WarpXParIter::WarpXParIter (ContainerType& pc, int level)
    : amrex::ParIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>(pc, level,
             MFItInfo().SetDynamic(WarpX::do_dynamic_scheduling))
{
}

WarpXParIter::WarpXParIter (ContainerType& pc, int level, const MFItInfo& info)
    : amrex::ParIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>(pc, level, info)
{
}

WarpXParticleContainer::WarpXParticleContainer (AmrCore* amr_core, int ispecies, const std::string& name)
    : amrex::ParticleContainerPureSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>(amr_core->GetParGDB())
    , species_id(ispecies), species_name(name)
{
    SetArena(amrex::The_Arena());
    SetParticleSize();
    SetSoACompileTimeNames(
                           {PIdx::names.begin(), PIdx::names.end()},
                           {IntIdx::names.begin(), IntIdx::names.end()}
                           );
    ReadParameters();

    // Reading the external fields needs to be here since ReadParameters
    // is static but the m_E_external_particle and B are not
    const ParmParse pp_particles("particles");

    // allocating and initializing default values of external fields for particles
    m_E_external_particle.resize(3, 0.);
    m_B_external_particle.resize(3, 0.);

    utils::parser::queryArrWithParser(pp_particles, "E_external_particle", m_E_external_particle);
    utils::parser::queryArrWithParser(pp_particles, "B_external_particle", m_B_external_particle);
#if defined(WARPX_DIM_RSPHERE)
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_B_external_particle[0] == 0. &&
        m_B_external_particle[1] == 0. &&
        m_B_external_particle[2] == 0.,
        "RSPHERE does not support external magnetic fields: "
        "particles.B_external_particle must be 0 0 0.");
#endif

    // Initialize temporary local arrays for charge/current deposition
#ifdef AMREX_USE_OMP
    int num_threads = 1;
#pragma omp parallel
#pragma omp single
    num_threads = omp_get_num_threads();
#else
    const int num_threads = 1;
#endif

    local_rho.resize(num_threads);
    local_jx.resize(num_threads);
    local_jy.resize(num_threads);
    local_jz.resize(num_threads);
    local_Sxx.resize(num_threads);
    local_Sxy.resize(num_threads);
    local_Sxz.resize(num_threads);
    local_Syx.resize(num_threads);
    local_Syy.resize(num_threads);
    local_Syz.resize(num_threads);
    local_Szx.resize(num_threads);
    local_Szy.resize(num_threads);
    local_Szz.resize(num_threads);

    // The boundary conditions are read in in ReadBCParams but a child class
    // can allow these value to be overwritten if different boundary
    // conditions are desired for a specific species
#ifndef WARPX_DIM_1D_Z
    m_boundary_conditions.SetBoundsX(WarpX::particle_boundary_lo[0], WarpX::particle_boundary_hi[0]);
#endif
#ifdef WARPX_DIM_3D
    m_boundary_conditions.SetBoundsY(WarpX::particle_boundary_lo[1], WarpX::particle_boundary_hi[1]);
    m_boundary_conditions.SetBoundsZ(WarpX::particle_boundary_lo[2], WarpX::particle_boundary_hi[2]);
#elif WARPX_DIM_XZ || WARPX_DIM_RZ
    m_boundary_conditions.SetBoundsZ(WarpX::particle_boundary_lo[1], WarpX::particle_boundary_hi[1]);
#elif defined(WARPX_DIM_1D_Z)
    m_boundary_conditions.SetBoundsZ(WarpX::particle_boundary_lo[0], WarpX::particle_boundary_hi[0]);
#endif
    m_boundary_conditions.BuildReflectionModelParsers();

    pp_particles.query("crop_on_PEC_boundary", m_crop_on_PEC_boundary);
}

void
WarpXParticleContainer::ReadParameters ()
{
    // do_tiling is a static of the
    // AMReX particle container base, so a process-lifetime guard would make
    // every WarpX instance after the first ignore particles.do_tiling.
    const ParmParse pp_particles("particles");
    pp_particles.query("do_tiling", do_tiling);
}

void
WarpXParticleContainer::AllocData ()
{
    // have to resize here, not in the constructor because grids have not
    // been built when constructor was called.
    reserveData();
    resizeData();
}

void
WarpXParticleContainer::AddNParticles (int /*lev*/, long n,
                                       amrex::Vector<amrex::ParticleReal> const & x,
                                       amrex::Vector<amrex::ParticleReal> const & y,
                                       amrex::Vector<amrex::ParticleReal> const & z,
                                       amrex::Vector<amrex::ParticleReal> const & ux,
                                       amrex::Vector<amrex::ParticleReal> const & uy,
                                       amrex::Vector<amrex::ParticleReal> const & uz,
                                       const int nattr_real,
                                       amrex::Vector<amrex::Vector<amrex::ParticleReal>> const & attr_real,
                                       const int nattr_int,
                                       amrex::Vector<amrex::Vector<int>> const & attr_int,
                                       int uniqueparticles, amrex::Long id)
{
    using namespace amrex::literals;
    using warpx::fields::FieldType;

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE((PIdx::nattribs + nattr_real - 1) <= NumRealComps(),
                                     "Too many real attributes specified");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(nattr_int <= NumIntComps(),
                                     "Too many integer attributes specified");

    long ibegin = 0;
    long iend = n;
    if (!uniqueparticles) {
        const int myproc = amrex::ParallelDescriptor::MyProc();
        const int nprocs = amrex::ParallelDescriptor::NProcs();
        const auto navg = n/nprocs;
        const auto nleft = n - navg * nprocs;
        if (myproc < nleft) {
            ibegin = myproc*(navg+1);
            iend = ibegin + navg+1;
        } else {
            ibegin = myproc*navg + nleft;
            iend = ibegin + navg;
        }
    }

    //  Add to grid 0 and tile 0
    // Redistribute() will move them to proper places.
    auto& particle_tile = DefineAndReturnParticleTile(0, 0, 0);

    using PinnedTile = typename ContainerLike<amrex::PolymorphicArenaAllocator>::ParticleTileType;
    PinnedTile pinned_tile;
    auto soa_rdata_names = GetRealSoANames();
    auto soa_idata_names = GetIntSoANames();
    pinned_tile.define(NumRuntimeRealComps(), NumRuntimeIntComps(), &soa_rdata_names, &soa_idata_names, amrex::The_Pinned_Arena());

    const std::size_t np = iend-ibegin;

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
    amrex::Vector<amrex::ParticleReal> r(np);
    amrex::Vector<amrex::ParticleReal> theta(np);
#elif defined(WARPX_DIM_RSPHERE)
    amrex::Vector<amrex::ParticleReal> r(np);
    amrex::Vector<amrex::ParticleReal> theta(np);
    amrex::Vector<amrex::ParticleReal> phi(np);
#endif

    for (auto i = ibegin; i < iend; ++i)
    {
        auto & idcpu_data = pinned_tile.GetStructOfArrays().GetIdCPUData();

        amrex::Long current_id = id;  // copy input
        if (id == -1) {
            current_id = ParticleType::NextID();
        }
        idcpu_data.push_back(amrex::SetParticleIDandCPU(current_id, ParallelDescriptor::MyProc()));

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
        r[i-ibegin] = std::sqrt(x[i]*x[i] + y[i]*y[i]);
        theta[i-ibegin] = std::atan2(y[i], x[i]);
#elif defined(WARPX_DIM_RSPHERE)
        r[i-ibegin] = std::sqrt(x[i]*x[i] + y[i]*y[i] + z[i]*z[i]);
        theta[i-ibegin] = std::atan2(y[i], x[i]);
        const amrex::ParticleReal rxy = std::sqrt(x[i]*x[i] + y[i]*y[i]);
        phi[i-ibegin] = std::atan2(z[i], rxy);
#endif
    }

    if (np > 0)
    {
#if defined(WARPX_DIM_3D)
        pinned_tile.push_back_real(PIdx::x, x.data() + ibegin, x.data() + iend);
        pinned_tile.push_back_real(PIdx::y, y.data() + ibegin, y.data() + iend);
        pinned_tile.push_back_real(PIdx::z, z.data() + ibegin, z.data() + iend);
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
        amrex::ignore_unused(y);
#ifdef WARPX_DIM_RZ
        pinned_tile.push_back_real(PIdx::r, r.data(), r.data() + np);
#else
        pinned_tile.push_back_real(PIdx::x, x.data() + ibegin, x.data() + iend);
#endif
        pinned_tile.push_back_real(PIdx::z, z.data() + ibegin, z.data() + iend);
#elif defined(WARPX_DIM_1D_Z)
        amrex::ignore_unused(x,y);
        pinned_tile.push_back_real(PIdx::z, z.data() + ibegin, z.data() + iend);
#elif defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        pinned_tile.push_back_real(PIdx::r, r.data(), r.data() + np);
        amrex::ignore_unused(y,z);
#endif

        pinned_tile.push_back_real(PIdx::w, attr_real[0].data() + ibegin, attr_real[0].data() + iend);
        pinned_tile.push_back_real(PIdx::ux, ux.data() + ibegin, ux.data() + iend);
        pinned_tile.push_back_real(PIdx::uy, uy.data() + ibegin, uy.data() + iend);
        pinned_tile.push_back_real(PIdx::uz, uz.data() + ibegin, uz.data() + iend);

        if ( (NumRuntimeRealComps()>0) || (NumRuntimeIntComps()>0) ){
            DefineAndReturnParticleTile(0, 0, 0);
        }

        for (int comp = PIdx::uz+1; comp < PIdx::nattribs; ++comp)
        {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
            if (comp == PIdx::theta) {
                pinned_tile.push_back_real(comp, theta.data(), theta.data() + np);
            }
#if defined(WARPX_DIM_RSPHERE)
            else if (comp == PIdx::phi) {
                pinned_tile.push_back_real(comp, phi.data(), phi.data() + np);
            }
#endif
            else {
                pinned_tile.push_back_real(comp, np, 0.0_prt);
            }
#else
            pinned_tile.push_back_real(comp, np, 0.0_prt);
#endif
        }

        // Initialize nattr_real - 1 runtime real attributes from data in the attr_real array
        for (int j = PIdx::nattribs; j < PIdx::nattribs + nattr_real - 1; ++j)
        {
            // get the next attribute from attr_real array
            pinned_tile.push_back_real(
                j, attr_real[j - PIdx::nattribs + 1].data() + ibegin, attr_real[j - PIdx::nattribs + 1].data() + iend
            );
        }

        // Initialize nattr_int runtime integer attributes from data in the attr_int array
        for (int j = 0; j < nattr_int; ++j)
        {
            // get the next attribute from attr_int array
            pinned_tile.push_back_int(j, attr_int[j].data() + ibegin, attr_int[j].data() + iend);
        }

        pinned_tile.resize(np);
        // Default initialize the other real and integer runtime attributes
        DefaultInitializeRuntimeAttributes(pinned_tile, nattr_real - 1, nattr_int);

        auto old_np = particle_tile.numParticles();
        auto new_np = old_np + pinned_tile.numParticles();
        particle_tile.resize(new_np);
        amrex::copyParticles(
            particle_tile, pinned_tile, 0, old_np, pinned_tile.numParticles()
        );
    }

    // Move particles to their appropriate tiles
    Redistribute();

    // Remove particles that are inside the embedded boundaries
#ifdef AMREX_USE_EB
    if (EB::enabled() && WarpX::eb_particle_boundary != ParticleBoundaryType::Transparent) {
        auto & warpx = WarpX::GetInstance();
        scrapeParticlesAtEB(
            *this,
            warpx.m_fields.get_mr_levels(FieldType::distance_to_eb, warpx.finestLevel()),
            ParticleBoundaryProcess::Absorb());
        deleteInvalidParticles();
    }
#endif
}

void
WarpXParticleContainer::deleteInvalidParticles () {
    const int nLevels = finestLevel();
    for (int lev = 0; lev <= nLevels; ++lev) {
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
        for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti) {
            ParticleTileType& ptile = ParticlesAt(lev, pti);
            removeInvalidParticles( ptile );
        }
    }
}

/* \brief Current Deposition for thread thread_num
 * \param pti         Particle iterator
 * \param wp          Array of particle weights
 * \param uxp uyp uzp Array of particle momenta
 * \param ion_lev     Pointer to array of particle ionization level. This is
                      required to have the charge of each macroparticle
                      since q is a scalar. For non-ionizable species,
                      ion_lev is a null pointer. Like wp, it covers all the particles
                      of the tile, starting at index 0 (not at offset).
 * \param jx jy jz    Full array of current density
 * \param offset      Index of first particle for which current is deposited
 * \param np_to_deposit Number of particles for which current is deposited.
                        Particles [offset,offset+np_to_deposit] deposit current
 * \param thread_num  Thread number (if tiling)
 * \param lev         Level of box that contains particles
 * \param depos_lev   Level on which particles deposit (if buffers are used)
 * \param dt          Time step for particle level
 * \param relative_time  Time at which to deposit J, relative to the time of the
 *                       current positions of the particles. When different than 0,
 *                       the particle position will be temporarily modified to match
 *                       the time of the deposition.
 * \param push_type   Type of particle push used with the deposition
 * \param particle_shape Order of the particle shape factors used for the deposition
 */
void
WarpXParticleContainer::DepositCurrent (WarpXParIter& pti,
                                        RealVector const & wp, RealVector const & uxp,
                                        RealVector const & uyp, RealVector const & uzp,
                                        int const * const ion_lev,
                                        amrex::MultiFab * const jx, amrex::MultiFab * const jy, amrex::MultiFab * const jz,
                                        long const offset, long const np_to_deposit,
                                        int const thread_num, const int lev, int const depos_lev,
                                        amrex::Real const dt, amrex::Real const relative_time, PushType push_type,
                                        int const particle_shape)
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE((depos_lev==(lev-1)) ||
                                     (depos_lev==(lev  )),
                                     "Deposition buffers only work for lev-1");

    // If no particles, do not do anything
    if (np_to_deposit == 0) { return; }

    // If user decides not to deposit
    if (do_not_deposit) { return; }

    // Number of guard cells for local deposition of J
    const WarpX& warpx = WarpX::GetInstance();

    const amrex::IntVect& ng_J = warpx.get_ng_depos_J();

    // Extract deposition order and check that particles shape fits within the guard cells.
    // NOTE: In specific situations where the staggering of J and the current deposition algorithm
    // are not trivial, this check might be too relaxed and we might include a particle that should
    // deposit part of its current in a neighboring box. However, this should catch particles
    // traveling many cells away, for example with algorithms that allow for large time steps.
    const amrex::IntVect shape_extent(particle_shape/2);

    // On CPU: particles deposit on tile arrays, which have a small number of guard cells ng_J
    // On GPU: particles deposit directly on the J arrays, which usually have a larger number of guard cells
#ifndef AMREX_USE_GPU
    const amrex::IntVect range = ng_J - shape_extent;
#else
    // Jx, Jy and Jz have the same number of guard cells, hence it is sufficient to check for Jx
    const amrex::IntVect range = jx->nGrowVect() - shape_extent;
#endif
    amrex::ignore_unused(range); // for release builds
    AMREX_ASSERT_WITH_MESSAGE(
        amrex::numParticlesOutOfRange(pti, range) == 0,
        "Particles shape does not fit within tile (CPU) or guard cells (GPU) used for current deposition");

    const amrex::XDim3 dinv = WarpX::InvCellSize(std::max(depos_lev,0));

    const amrex::ParticleReal q = this->m_charge;

    ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCurrent::Sorting", blp_sort);
    ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCurrent::FindMaxTilesize",
            blp_get_max_tilesize);
    ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCurrent::DirectCurrentDepKernel",
            direct_current_dep_kernel);
    ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCurrent::EsirkepovCurrentDepKernel",
            esirkepov_current_dep_kernel);
    ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCurrent::VillasenorCurrentDepKernel",
            villasenor_current_dep_kernel);
    ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCurrent::VayCurrentDepKernel",
            vay_current_dep_kernel);
    ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCurrent::CurrentDeposition", blp_deposit);
    ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCurrent::Accumulate", blp_accumulate);

    // Get tile box where current is deposited.
    // The tile box is different when depositing in the buffers (depos_lev<lev)
    // or when depositing inside the level (depos_lev=lev)
    Box tilebox;
    if (lev == depos_lev) {
        tilebox = pti.tilebox();
    } else {
        const IntVect& ref_ratio = WarpX::RefRatio(depos_lev);
        tilebox = amrex::coarsen(pti.tilebox(),ref_ratio);
    }

    std::optional<amrex::Gpu::Buffer<int>> position_error_count;
    amrex::Dim3 implicit_nodal_lo{};
    amrex::Dim3 implicit_nodal_hi{};
    int* position_error_count_ptr = nullptr;
    const ParticleReal* xp_n_data = nullptr;
    const ParticleReal* yp_n_data = nullptr;
    const ParticleReal* zp_n_data = nullptr;
    const ParticleReal* uxp_n_data = nullptr;
    const ParticleReal* uyp_n_data = nullptr;
    const ParticleReal* uzp_n_data = nullptr;
    if (push_type == PushType::Implicit)
    {
        // Limit trial positions to max_grid_crossings beyond the valid nodal box.
        // The remaining field guard cells are reserved for the deposition stencil.
        Box nodal_position_box = amrex::surroundingNodes(tilebox);
        nodal_position_box.grow(WarpX::particle_max_grid_crossings);

        position_error_count.emplace(std::initializer_list<int>{0});
        implicit_nodal_lo = amrex::lbound(nodal_position_box);
        implicit_nodal_hi = amrex::ubound(nodal_position_box);
        position_error_count_ptr = position_error_count->data();

#if !defined(WARPX_DIM_1D_Z)
        xp_n_data = pti.GetAttribs("x_n").dataPtr() + offset;
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        yp_n_data = pti.GetAttribs("y_n").dataPtr() + offset;
#endif
#if !defined(WARPX_DIM_RCYLINDER)
        zp_n_data = pti.GetAttribs("z_n").dataPtr() + offset;
#endif
        uxp_n_data = pti.GetAttribs("ux_n").dataPtr() + offset;
        uyp_n_data = pti.GetAttribs("uy_n").dataPtr() + offset;
        uzp_n_data = pti.GetAttribs("uz_n").dataPtr() + offset;
    }

#ifndef AMREX_USE_GPU
    // Staggered tile boxes (different in each direction)
    Box tbx = convert( tilebox, jx->ixType().toIntVect() );
    Box tby = convert( tilebox, jy->ixType().toIntVect() );
    Box tbz = convert( tilebox, jz->ixType().toIntVect() );
#endif

    tilebox.grow(ng_J);

#ifdef AMREX_USE_GPU
    amrex::ignore_unused(thread_num);
    // GPU, no tiling: j<xyz>_arr point to the full j<xyz> arrays
    auto & jx_fab = jx->get(pti);
    auto & jy_fab = jy->get(pti);
    auto & jz_fab = jz->get(pti);
    Array4<Real> const& jx_arr = jx->array(pti);
    Array4<Real> const& jy_arr = jy->array(pti);
    Array4<Real> const& jz_arr = jz->array(pti);
#else
    tbx.grow(ng_J);
    tby.grow(ng_J);
    tbz.grow(ng_J);

    // CPU, tiling: j<xyz>_arr point to the local_j<xyz>[thread_num] arrays
    local_jx[thread_num].resize(tbx, jx->nComp());
    local_jy[thread_num].resize(tby, jy->nComp());
    local_jz[thread_num].resize(tbz, jz->nComp());

    // local_jx[thread_num] is set to zero
    local_jx[thread_num].setVal(0.0);
    local_jy[thread_num].setVal(0.0);
    local_jz[thread_num].setVal(0.0);

    auto & jx_fab = local_jx[thread_num];
    auto & jy_fab = local_jy[thread_num];
    auto & jz_fab = local_jz[thread_num];
    Array4<Real> const& jx_arr = local_jx[thread_num].array();
    Array4<Real> const& jy_arr = local_jy[thread_num].array();
    Array4<Real> const& jz_arr = local_jz[thread_num].array();
#endif

    const auto GetPosition = GetParticlePosition<PIdx>(pti, offset);
    // Like the other particle attributes, ion_lev points to the start of the tile:
    // offset it so that the kernels deposit particles [offset, offset+np_to_deposit)
    int const * const ion_lev_offset = (ion_lev != nullptr) ? ion_lev + offset : nullptr;

    // Lower corner of tile box physical domain
    // Note that this includes guard cells since it is after tilebox.ngrow
    const Dim3 lo = lbound(tilebox);
    // Take into account Galilean shift
    const amrex::XDim3 xyzmin = WarpX::LowerCorner(tilebox, depos_lev, 0.5_rt*dt);

    amrex::Box domain_box = warpx.Geom(depos_lev).Domain();

    // Make sure that domain_box includes the upper boundary node
    domain_box.surroundingNodes();

    auto const & field_boundary_lo = warpx.GetFieldBoundaryLo();
    auto const & field_boundary_hi = warpx.GetFieldBoundaryHi();

    amrex::GpuArray<amrex::GpuArray<bool,2>, AMREX_SPACEDIM> do_cropping;
    amrex::GpuArray<amrex::GpuArray<double,2>, AMREX_SPACEDIM> domain_double;
    for (int idim=0; idim < AMREX_SPACEDIM; ++idim) {
        do_cropping[idim][0] = m_crop_on_PEC_boundary &&
                                (tilebox.smallEnd(idim) <= domain_box.smallEnd(idim) &&
                                 (field_boundary_lo[idim] == FieldBoundaryType::PEC
                               || field_boundary_lo[idim] == FieldBoundaryType::PEC_Insulator));
        do_cropping[idim][1] = m_crop_on_PEC_boundary &&
                                (tilebox.bigEnd(idim) >= domain_box.bigEnd(idim) &&
                                 (field_boundary_hi[idim] == FieldBoundaryType::PEC
                               || field_boundary_hi[idim] == FieldBoundaryType::PEC_Insulator));

        domain_double[idim][0] = static_cast<double>(domain_box.smallEnd(idim) - tilebox.smallEnd(idim));
        domain_double[idim][1] = static_cast<double>(domain_box.bigEnd(idim) - tilebox.smallEnd(idim));
    }

    if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Esirkepov ||
        WarpX::current_deposition_algo == CurrentDepositionAlgo::Villasenor) {
        if (WarpX::grid_type == GridType::Collocated) {
          WARPX_ABORT_WITH_MESSAGE("Charge-conserving current depositions (Esirkepov and Villasenor) cannot be used with a collocated grid.");
        }
    }

    ABLASTR_PROFILE_VAR_START(blp_deposit);

    // If doing shared mem current deposition, get tile info.
    // The shared-memory kernel bins particles on the grid of level lev, so it cannot deposit
    // in the buffers of the coarser level (depos_lev<lev): the normal kernels are used instead.
    if (WarpX::do_shared_mem_current_deposition && (depos_lev == lev)) {
        const Geometry& geom = Geom(lev);
        const auto dxi = geom.InvCellSizeArray();
        const auto plo = geom.ProbLoArray();
        const auto domain = geom.Domain();

        Box box = pti.validbox();
        box.grow(ng_J);
        const amrex::IntVect bin_size = WarpX::shared_tilesize;

        //sort particles by bin
        ABLASTR_PROFILE_VAR_START(blp_sort);
        amrex::DenseBins<ParticleTileType::ParticleTileDataType> bins;
        {
            auto& ptile = ParticlesAt(lev, pti);
            auto ptd = ptile.getParticleTileData();

            const int ntiles = numTilesInBox(box, true, bin_size);

            // Only bin the particles [offset, offset+np_to_deposit): the bin permutation then
            // indexes from offset, like GetPosition and the particle attributes in the kernel.
            bins.build(np_to_deposit, ptd, ntiles,
                    [=] AMREX_GPU_HOST_DEVICE (ParticleTileType::ParticleTileDataType const & a_ptd,
                                               long const ip) -> unsigned int
                    {
                        Box tbox;
                        auto iv = getParticleCell(a_ptd, static_cast<int>(ip + offset),
                                                  plo, dxi, domain);
                        AMREX_ASSERT(box.contains(iv));
                        auto tid = getTileIndex(iv, box, true, bin_size, tbox);
                        return static_cast<unsigned int>(tid);
                    });
        }
        ABLASTR_PROFILE_VAR_STOP(blp_sort);
        ABLASTR_PROFILE_VAR_START(blp_get_max_tilesize);
        //get the maximum size necessary for shared mem
#if AMREX_SPACEDIM > 0
        const int sizeX = getMaxTboxAlongDim(box.size()[0], WarpX::shared_tilesize[0]);
#endif
#if AMREX_SPACEDIM > 1
        const int sizeZ = getMaxTboxAlongDim(box.size()[1], WarpX::shared_tilesize[1]);
#endif
#if AMREX_SPACEDIM > 2
        const int sizeY = getMaxTboxAlongDim(box.size()[2], WarpX::shared_tilesize[2]);
#endif
        const amrex::IntVect max_tbox_size( AMREX_D_DECL(sizeX,sizeZ,sizeY) );
        ABLASTR_PROFILE_VAR_STOP(blp_get_max_tilesize);

        // Now pick current deposition algorithm
        if (push_type == PushType::Implicit) {
            amrex::Abort("Cannot do shared memory deposition with implicit algorithm");
        }
        if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Vay) {
            ABLASTR_PROFILE_VAR_START(vay_current_dep_kernel);

            const int threads_per_block = WarpX::shared_mem_current_tpb;

            amrex::AnyCTO(
                amrex::TypeList<amrex::CompileTimeOptions<1,2,3,4>>{}, {WarpX::nox},
                [&](auto depos_order) {
                    doVayDepositionSharedShapeN<depos_order.value>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, dt, relative_time, dinv, xyzmin, lo, q,
                        bins, box, geom, max_tbox_size, threads_per_block, bin_size);
                });
            ABLASTR_PROFILE_VAR_STOP(vay_current_dep_kernel);
        }
        else if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Villasenor) {
            ABLASTR_PROFILE_VAR_START(villasenor_current_dep_kernel);

            const int threads_per_block = WarpX::shared_mem_current_tpb;

            amrex::AnyCTO(
                amrex::TypeList<amrex::CompileTimeOptions<1,2,3,4>>{}, {WarpX::nox},
                [&](auto depos_order) {
                    doVillasenorDepositionSharedShapeN<depos_order.value>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, dt, relative_time, dinv, xyzmin,
                        domain_double, do_cropping, lo, q, WarpX::n_rz_azimuthal_modes,
                        bins, box, geom, max_tbox_size, threads_per_block, bin_size);
                });
            ABLASTR_PROFILE_VAR_STOP(villasenor_current_dep_kernel);
        }
        else if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Esirkepov) {
            ABLASTR_PROFILE_VAR_START(esirkepov_current_dep_kernel);

            const int threads_per_block = WarpX::shared_mem_current_tpb;

            amrex::Array4<const int> eb_reduce_particle_shape;
            if (EB::enabled()) {
                eb_reduce_particle_shape = (*warpx.GetEBReduceParticleShapeFlag()[lev])[pti].array();
            }

            amrex::AnyCTO(
                amrex::TypeList<amrex::CompileTimeOptions<1,2,3,4>>{}, {WarpX::nox},
                [&](auto depos_order) {
                    doEsirkepovDepositionSharedShapeN<depos_order.value>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, dt, relative_time, dinv, xyzmin, lo, q,
                        WarpX::n_rz_azimuthal_modes, eb_reduce_particle_shape, EB::enabled(),
                        bins, box, geom, max_tbox_size, threads_per_block, bin_size);
                });
            ABLASTR_PROFILE_VAR_STOP(esirkepov_current_dep_kernel);
        }
        else {
            ABLASTR_PROFILE_VAR_START(direct_current_dep_kernel);

            const int threads_per_block = WarpX::shared_mem_current_tpb;

            if        (particle_shape == 1){
                doDepositionSharedShapeN<1>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, relative_time, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes,
                        bins, box, max_tbox_size, threads_per_block, bin_size);
            } else if (particle_shape == 2){
                doDepositionSharedShapeN<2>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, relative_time, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes,
                        bins, box, max_tbox_size, threads_per_block, bin_size);
            } else if (particle_shape == 3){
                doDepositionSharedShapeN<3>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, relative_time, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes,
                        bins, box, max_tbox_size, threads_per_block, bin_size);
            } else if (particle_shape == 4){
                doDepositionSharedShapeN<4>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, relative_time, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes,
                        bins, box, max_tbox_size, threads_per_block, bin_size);
            }
            ABLASTR_PROFILE_VAR_STOP(direct_current_dep_kernel);
        }

        // The shared kernels run asynchronously and read the bins, which are freed at the end of
        // this scope: wait for it, so that their memory cannot be reused while it runs.
        amrex::Gpu::streamSynchronize();
    }
    // If not doing shared memory deposition (or depositing in the buffers), call normal kernels
    else {
        if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Esirkepov) {
            if (push_type == PushType::Explicit) {

                amrex::Array4<const int> eb_reduce_particle_shape;
                if (EB::enabled()) {
                    eb_reduce_particle_shape = (*warpx.GetEBReduceParticleShapeFlag()[lev])[pti].array();
                }

                if      (particle_shape == 1){
                    doEsirkepovDepositionShapeN<1>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr,
                        np_to_deposit, dt, relative_time, dinv, xyzmin, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        eb_reduce_particle_shape, EB::enabled() );
                } else if (particle_shape == 2){
                    doEsirkepovDepositionShapeN<2>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr,
                        np_to_deposit, dt, relative_time, dinv, xyzmin, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        eb_reduce_particle_shape, EB::enabled() );
                } else if (particle_shape == 3){
                    doEsirkepovDepositionShapeN<3>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr,
                        np_to_deposit, dt, relative_time, dinv, xyzmin, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        eb_reduce_particle_shape, EB::enabled() );
                } else if (particle_shape == 4){
                    doEsirkepovDepositionShapeN<4>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr,
                        np_to_deposit, dt, relative_time, dinv, xyzmin, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        eb_reduce_particle_shape, EB::enabled() );
                }

            } else if (push_type == PushType::Implicit) {
                if        (particle_shape == 1){
                    doChargeConservingDepositionShapeNImplicit<1>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                } else if (particle_shape == 2){
                    doChargeConservingDepositionShapeNImplicit<2>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                } else if (particle_shape == 3){
                    doChargeConservingDepositionShapeNImplicit<3>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                } else if (particle_shape == 4){
                    doChargeConservingDepositionShapeNImplicit<4>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                }
            }
        } else if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Villasenor) {
            if (push_type == PushType::Implicit) {
                if (particle_shape == 1){
                    doVillasenorDepositionShapeNImplicit<1>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                } else if (particle_shape == 2){
                    doVillasenorDepositionShapeNImplicit<2>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                } else if (particle_shape == 3){
                    doVillasenorDepositionShapeNImplicit<3>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                } else if (particle_shape == 4){
                    doVillasenorDepositionShapeNImplicit<4>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, q,
                        WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                }
            }
            else {
                if (particle_shape == 1){
                    doVillasenorDepositionShapeNExplicit<1>(
                        GetPosition, wp.dataPtr() + offset,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, relative_time, dinv, xyzmin,
                        domain_double, do_cropping, lo, q, WarpX::n_rz_azimuthal_modes);
                } else if (particle_shape == 2){
                    doVillasenorDepositionShapeNExplicit<2>(
                        GetPosition, wp.dataPtr() + offset,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, relative_time, dinv, xyzmin,
                        domain_double, do_cropping, lo, q, WarpX::n_rz_azimuthal_modes);
                } else if (particle_shape == 3){
                    doVillasenorDepositionShapeNExplicit<3>(
                        GetPosition, wp.dataPtr() + offset,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, relative_time, dinv, xyzmin,
                        domain_double, do_cropping, lo, q, WarpX::n_rz_azimuthal_modes);
                } else if (particle_shape == 4){
                    doVillasenorDepositionShapeNExplicit<4>(
                        GetPosition, wp.dataPtr() + offset,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_arr, jy_arr, jz_arr, np_to_deposit, dt, relative_time, dinv, xyzmin,
                        domain_double, do_cropping, lo, q, WarpX::n_rz_azimuthal_modes);
                }
            }
        } else if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Vay) {
            if (push_type == PushType::Implicit) {
                WARPX_ABORT_WITH_MESSAGE("The Vay algorithm cannot be used with implicit algorithm.");
            }
            if        (particle_shape == 1){
                doVayDepositionShapeN<1>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                    uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, dt, relative_time, dinv, xyzmin, lo, q,
                        WarpX::n_rz_azimuthal_modes);
            } else if (particle_shape == 2){
                doVayDepositionShapeN<2>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                    uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, dt, relative_time, dinv, xyzmin, lo, q,
                        WarpX::n_rz_azimuthal_modes);
            } else if (particle_shape == 3){
                doVayDepositionShapeN<3>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                    uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, dt, relative_time, dinv, xyzmin, lo, q,
                        WarpX::n_rz_azimuthal_modes);
            } else if (particle_shape == 4){
                doVayDepositionShapeN<4>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, dt, relative_time, dinv, xyzmin, lo, q,
                        WarpX::n_rz_azimuthal_modes);
            }
        } else { // Direct deposition
            if (push_type == PushType::Explicit) {
                if        (particle_shape == 1){
                    doDepositionShapeN<1>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, relative_time, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes);
                } else if (particle_shape == 2){
                    doDepositionShapeN<2>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, relative_time, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes);
                } else if (particle_shape == 3){
                    doDepositionShapeN<3>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, relative_time, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes);
                } else if (particle_shape == 4){
                    doDepositionShapeN<4>(
                        GetPosition, wp.dataPtr() + offset, uxp.dataPtr() + offset,
                        uyp.dataPtr() + offset, uzp.dataPtr() + offset, ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, relative_time, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes);
                }
            } else if (push_type == PushType::Implicit) {
                if        (particle_shape == 1){
                    doDepositionShapeNImplicit<1>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                        ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                } else if (particle_shape == 2){
                    doDepositionShapeNImplicit<2>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                        ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                } else if (particle_shape == 3){
                    doDepositionShapeNImplicit<3>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                        ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                } else if (particle_shape == 4){
                    doDepositionShapeNImplicit<4>(
                        xp_n_data, yp_n_data, zp_n_data,
                        GetPosition, wp.dataPtr() + offset,
                        uxp_n_data, uyp_n_data, uzp_n_data,
                        uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                        ion_lev_offset,
                        jx_fab, jy_fab, jz_fab, np_to_deposit, dinv,
                        xyzmin, lo, q, WarpX::n_rz_azimuthal_modes,
                        implicit_nodal_lo, implicit_nodal_hi, position_error_count_ptr);
                }
            }
        }
    }

    if (position_error_count) {
        const int h_position_error_count = *position_error_count->copyToHost();
        if (h_position_error_count > 0) {
            amrex::Abort("Implicit current deposition: Particle position exceeds the permitted range for " +
                         std::to_string(h_position_error_count) + " particle(s).");
        }
    }

    ABLASTR_PROFILE_VAR_STOP(blp_deposit);

#ifndef AMREX_USE_GPU
    // CPU, tiling: atomicAdd local_j<xyz> into j<xyz>
    ABLASTR_PROFILE_VAR_START(blp_accumulate);
    (*jx)[pti].lockAdd(local_jx[thread_num], tbx, tbx, 0, 0, jx->nComp());
    (*jy)[pti].lockAdd(local_jy[thread_num], tby, tby, 0, 0, jy->nComp());
    (*jz)[pti].lockAdd(local_jz[thread_num], tbz, tbz, 0, 0, jz->nComp());
    ABLASTR_PROFILE_VAR_STOP(blp_accumulate);
#endif
}

/* \brief Current + mass matrices deposition for thread thread_num
 * \param pti           Particle iterator
 * \param wp            Array of particle weights
 * \param uxp uyp uzp   Array of particle momenta
 * \param Sxx Sxy Sxz   Full array of mass matrices for Jx
 * \param Syx Syy Syz   Full array of mass matrices for Jy
 * \param Szx Szy Szz   Full array of mass matrices for Jz
 * \param Bx By Bz      Full array of magnetic field
 * \param offset        Index of first particle for which current is deposited
 * \param np_to_deposit Number of particles for which current is deposited.
                        Particles [offset,offset+np_to_deposit] deposit current
 * \param thread_num    Thread number (if tiling)
 * \param lev           Level of box that contains particles
 * \param depos_lev     Level on which particles deposit (if buffers are used)
 * \param dt            Time step for particle level
 * \param implicit_options Implicit solver options (mass matrices stencil and particle shape)
 */
void
WarpXParticleContainer::DepositMassMatrices (WarpXParIter& pti, const RealVector& wp,
                                       const RealVector& uxp, const RealVector& uyp, const RealVector& uzp,
                                       amrex::MultiFab* Sxx, amrex::MultiFab* Sxy, amrex::MultiFab* Sxz,
                                       amrex::MultiFab* Syx, amrex::MultiFab* Syy, amrex::MultiFab* Syz,
                                       amrex::MultiFab* Szx, amrex::MultiFab* Szy, amrex::MultiFab* Szz,
                                       const amrex::FArrayBox* Bx, const amrex::FArrayBox* By, const amrex::FArrayBox* Bz,
                                       long offset, long np_to_deposit, int thread_num, int lev, int depos_lev,
                                       amrex::Real dt,
                                       ImplicitOptions const& implicit_options)
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE((depos_lev==(lev-1)) ||
                                     (depos_lev==(lev  )),
                                     "Deposition buffers only work for lev-1");

    // If no particles, do not do anything
    if (np_to_deposit == 0) { return; }

    // If user decides not to deposit
    if (do_not_deposit) { return; }

    // Number of guard cells for local deposition of J
    const WarpX& warpx = WarpX::GetInstance();

    const amrex::IntVect& ng_J = warpx.get_ng_depos_J();

    const amrex::XDim3 dinv = WarpX::InvCellSize(std::max(depos_lev,0));

    const amrex::ParticleReal qs = this->m_charge;
    const amrex::ParticleReal mass = this->m_mass;

    // Get tile box where current is deposited.
    // The tile box is different when depositing in the buffers (depos_lev<lev)
    // or when depositing inside the level (depos_lev=lev)
    Box tilebox;
    if (lev == depos_lev) {
        tilebox = pti.tilebox();
    } else {
        const IntVect& ref_ratio = WarpX::RefRatio(depos_lev);
        tilebox = amrex::coarsen(pti.tilebox(),ref_ratio);
    }

#ifndef AMREX_USE_GPU
    // Staggered tile boxes (different in each direction)
    Box tbx = convert( tilebox, Sxx->ixType().toIntVect() );
    Box tby = convert( tilebox, Syy->ixType().toIntVect() );
    Box tbz = convert( tilebox, Szz->ixType().toIntVect() );
#endif

    tilebox.grow(ng_J);

#ifdef AMREX_USE_GPU
    amrex::ignore_unused(thread_num);
    // GPU, no tiling: S<xyz>_arr point to the full S<xyz> arrays
    auto & Sxx_fab = Sxx->get(pti);
    auto & Syy_fab = Syy->get(pti);
    auto & Szz_fab = Szz->get(pti);

    Array4<Real> const& Sxx_arr = Sxx->array(pti);
    Array4<Real> const& Sxy_arr = Sxy->array(pti);
    Array4<Real> const& Sxz_arr = Sxz->array(pti);
    Array4<Real> const& Syx_arr = Syx->array(pti);
    Array4<Real> const& Syy_arr = Syy->array(pti);
    Array4<Real> const& Syz_arr = Syz->array(pti);
    Array4<Real> const& Szx_arr = Szx->array(pti);
    Array4<Real> const& Szy_arr = Szy->array(pti);
    Array4<Real> const& Szz_arr = Szz->array(pti);
#else
    tbx.grow(ng_J);
    tby.grow(ng_J);
    tbz.grow(ng_J);

    auto & Sxx_fab = local_Sxx[thread_num];
    auto & Syy_fab = local_Syy[thread_num];
    auto & Szz_fab = local_Szz[thread_num];

    // CPU, tiling: S<xyz>_arr point to the local_S<xyz>[thread_num] arrays
    local_Sxx[thread_num].resize(tbx, Sxx->nComp());
    local_Sxy[thread_num].resize(tbx, Sxy->nComp());
    local_Sxz[thread_num].resize(tbx, Sxz->nComp());
    local_Syx[thread_num].resize(tby, Syx->nComp());
    local_Syy[thread_num].resize(tby, Syy->nComp());
    local_Syz[thread_num].resize(tby, Syz->nComp());
    local_Szx[thread_num].resize(tbz, Szx->nComp());
    local_Szy[thread_num].resize(tbz, Szy->nComp());
    local_Szz[thread_num].resize(tbz, Szz->nComp());

    // local_Sxx[thread_num] is set to zero
    local_Sxx[thread_num].setVal(0.0);
    local_Sxy[thread_num].setVal(0.0);
    local_Sxz[thread_num].setVal(0.0);
    local_Syx[thread_num].setVal(0.0);
    local_Syy[thread_num].setVal(0.0);
    local_Syz[thread_num].setVal(0.0);
    local_Szx[thread_num].setVal(0.0);
    local_Szy[thread_num].setVal(0.0);
    local_Szz[thread_num].setVal(0.0);
    Array4<Real> const& Sxx_arr = local_Sxx[thread_num].array();
    Array4<Real> const& Sxy_arr = local_Sxy[thread_num].array();
    Array4<Real> const& Sxz_arr = local_Sxz[thread_num].array();
    Array4<Real> const& Syx_arr = local_Syx[thread_num].array();
    Array4<Real> const& Syy_arr = local_Syy[thread_num].array();
    Array4<Real> const& Syz_arr = local_Syz[thread_num].array();
    Array4<Real> const& Szx_arr = local_Szx[thread_num].array();
    Array4<Real> const& Szy_arr = local_Szy[thread_num].array();
    Array4<Real> const& Szz_arr = local_Szz[thread_num].array();
#endif

    const amrex::IntVect ncomp_xx = implicit_options.ncomp_xx;
    const amrex::IntVect ncomp_yy = implicit_options.ncomp_yy;
    const amrex::IntVect ncomp_zz = implicit_options.ncomp_zz;
    const int particle_shape = implicit_options.particle_shape;

    const auto GetPosition = GetParticlePosition<PIdx>(pti, offset);

    // Lower corner of tile box physical domain
    // Note that this includes guard cells since it is after tilebox.ngrow
    const Dim3 lo = lbound(tilebox);
    // Take into account Galilean shift
    const amrex::XDim3 xyzmin = WarpX::LowerCorner(tilebox, depos_lev, 0.5_rt*dt);

    amrex::Box domain_box = warpx.Geom(depos_lev).Domain();

    // Make sure that domain_box includes the upper boundary node
    domain_box.surroundingNodes();

    auto const & field_boundary_lo = warpx.GetFieldBoundaryLo();
    auto const & field_boundary_hi = warpx.GetFieldBoundaryHi();

    amrex::GpuArray<amrex::GpuArray<bool,2>, AMREX_SPACEDIM> do_cropping;
    amrex::GpuArray<amrex::GpuArray<double,2>, AMREX_SPACEDIM> domain_double;
    for (int idim=0; idim < AMREX_SPACEDIM; ++idim) {
        do_cropping[idim][0] = m_crop_on_PEC_boundary &&
                                (tilebox.smallEnd(idim) <= domain_box.smallEnd(idim) &&
                                 (field_boundary_lo[idim] == FieldBoundaryType::PEC
                               || field_boundary_lo[idim] == FieldBoundaryType::PEC_Insulator));
        do_cropping[idim][1] = m_crop_on_PEC_boundary &&
                                (tilebox.bigEnd(idim) >= domain_box.bigEnd(idim) &&
                                 (field_boundary_hi[idim] == FieldBoundaryType::PEC
                               || field_boundary_hi[idim] == FieldBoundaryType::PEC_Insulator));

        domain_double[idim][0] = static_cast<double>(domain_box.smallEnd(idim) - tilebox.smallEnd(idim));
        domain_double[idim][1] = static_cast<double>(domain_box.bigEnd(idim) - tilebox.smallEnd(idim));
    }

    if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Esirkepov ||
        WarpX::current_deposition_algo == CurrentDepositionAlgo::Vay) {
        WARPX_ABORT_WITH_MESSAGE("mass matrices cannot be used with Esirkepov or Vay depositions.");
    }
    if (WarpX::grid_type == GridType::Collocated) {
        WARPX_ABORT_WITH_MESSAGE("mass matrices cannot be used with a collocated grid.");
    }

    // If doing shared mem current deposition, get tile info
    if (WarpX::do_shared_mem_current_deposition) {
        amrex::Abort("Cannot do shared memory deposition with implicit algorithm");
    }

    // Get magnetic field arrays and types
    const amrex::Array4<const amrex::Real>& Bx_arr = Bx->array();
    const amrex::Array4<const amrex::Real>& By_arr = By->array();
    const amrex::Array4<const amrex::Real>& Bz_arr = Bz->array();
    const amrex::IndexType Bx_type = Bx->box().ixType();
    const amrex::IndexType By_type = By->box().ixType();
    const amrex::IndexType Bz_type = Bz->box().ixType();

    const auto getExternalEB = GetExternalEBField(pti, offset, implicit_options.field_time);

    // Get uniform external B-field
    const amrex::ParticleReal Bx_ext = m_B_external_particle[0];
    const amrex::ParticleReal By_ext = m_B_external_particle[1];
    const amrex::ParticleReal Bz_ext = m_B_external_particle[2];

    auto& uxp_n = pti.GetAttribs("ux_n");
    auto& uyp_n = pti.GetAttribs("uy_n");
    auto& uzp_n = pti.GetAttribs("uz_n");

    // This flag controls whether the full set of mass matrices with the full stencil width
    // are deposited, or a reduce subset that is only used for the PC.
    const bool full_mass_matrices = implicit_options.use_mass_matrices_jacobian;

    const int* nsuborbits = (HasiAttrib("nsuborbits") ? pti.GetiAttribs("nsuborbits").dataPtr() + offset : nullptr);

    // Not doing shared memory deposition, call normal kernels
    if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Villasenor) {

#if !defined(WARPX_DIM_1D_Z)
        auto& xp_n = pti.GetAttribs("x_n");
        const ParticleReal* xp_n_data = xp_n.dataPtr() + offset;
#else
        const ParticleReal* xp_n_data = nullptr;
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        auto& yp_n = pti.GetAttribs("y_n");
        const ParticleReal* yp_n_data = yp_n.dataPtr() + offset;
#else
        const ParticleReal* yp_n_data = nullptr;
#endif
#if !defined(WARPX_DIM_RCYLINDER)
        auto& zp_n = pti.GetAttribs("z_n");
        const ParticleReal* zp_n_data = zp_n.dataPtr() + offset;
#else
        const ParticleReal* zp_n_data = nullptr;
#endif

        if (particle_shape == 1 && full_mass_matrices) {
            doVillasenorSigmaDeposition<1,true,WarpX::villasenor_mass_matrices_max_grid_crossings>(
                    xp_n_data, yp_n_data, zp_n_data,
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    WarpX::particle_max_grid_crossings,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx, ncomp_yy, ncomp_zz,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, qs, mass);
        } else if (particle_shape == 1 && !full_mass_matrices) {
            doVillasenorSigmaDeposition<1,false,WarpX::villasenor_mass_matrices_max_grid_crossings>(
                    xp_n_data, yp_n_data, zp_n_data,
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    WarpX::particle_max_grid_crossings,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx, ncomp_yy, ncomp_zz,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, qs, mass);
        } else if (particle_shape == 2 && full_mass_matrices) {
            doVillasenorSigmaDeposition<2,true,WarpX::villasenor_mass_matrices_max_grid_crossings>(
                    xp_n_data, yp_n_data, zp_n_data,
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    WarpX::particle_max_grid_crossings,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx, ncomp_yy, ncomp_zz,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, qs, mass);
        } else if (particle_shape == 2 && !full_mass_matrices) {
            doVillasenorSigmaDeposition<2,false,WarpX::villasenor_mass_matrices_max_grid_crossings>(
                    xp_n_data, yp_n_data, zp_n_data,
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    WarpX::particle_max_grid_crossings,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx, ncomp_yy, ncomp_zz,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, qs, mass);
        } else if (particle_shape == 3 && full_mass_matrices) {
            doVillasenorSigmaDeposition<3,true,WarpX::villasenor_mass_matrices_max_grid_crossings>(
                    xp_n_data, yp_n_data, zp_n_data,
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    WarpX::particle_max_grid_crossings,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx, ncomp_yy, ncomp_zz,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, qs, mass);
        } else if (particle_shape == 3 && !full_mass_matrices) {
            doVillasenorSigmaDeposition<3,false,WarpX::villasenor_mass_matrices_max_grid_crossings>(
                    xp_n_data, yp_n_data, zp_n_data,
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    WarpX::particle_max_grid_crossings,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx, ncomp_yy, ncomp_zz,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, qs, mass);
        } else if (particle_shape == 4 && full_mass_matrices) {
            doVillasenorSigmaDeposition<4,true,WarpX::villasenor_mass_matrices_max_grid_crossings>(
                    xp_n_data, yp_n_data, zp_n_data,
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    WarpX::particle_max_grid_crossings,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx, ncomp_yy, ncomp_zz,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, qs, mass);
        } else if (particle_shape == 4 && !full_mass_matrices) {
            doVillasenorSigmaDeposition<4,false,WarpX::villasenor_mass_matrices_max_grid_crossings>(
                    xp_n_data, yp_n_data, zp_n_data,
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    WarpX::particle_max_grid_crossings,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx, ncomp_yy, ncomp_zz,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, domain_double, do_cropping, lo, qs, mass);
        }

    } else { // Direct deposition

        // Note that Sij types are the same as Ji
        amrex::IntVect const Sxx_type = Sxx_fab.box().type();
        amrex::IntVect const Syy_type = Syy_fab.box().type();
        amrex::IntVect const Szz_type = Szz_fab.box().type();

        if        (particle_shape == 1 && full_mass_matrices) {
            doDirectSigmaDeposition<1,true>(
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx,
                    Sxx_type, Syy_type, Szz_type,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, lo, qs, mass);
        } else if  (particle_shape == 1 && !full_mass_matrices) {
            doDirectSigmaDeposition<1,false>(
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx,
                    Sxx_type, Syy_type, Szz_type,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, lo, qs, mass);
        } else if (particle_shape == 2 && full_mass_matrices) {
            doDirectSigmaDeposition<2,true>(
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx,
                    Sxx_type, Syy_type, Szz_type,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, lo, qs, mass);
        } else if (particle_shape == 2 && !full_mass_matrices) {
            doDirectSigmaDeposition<2,false>(
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx,
                    Sxx_type, Syy_type, Szz_type,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, lo, qs, mass);
        } else if (particle_shape == 3 && full_mass_matrices) {
            doDirectSigmaDeposition<3,true>(
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx,
                    Sxx_type, Syy_type, Szz_type,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, lo, qs, mass);
        } else if (particle_shape == 3 && !full_mass_matrices) {
            doDirectSigmaDeposition<3,false>(
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx,
                    Sxx_type, Syy_type, Szz_type,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, lo, qs, mass);
        } else if (particle_shape == 4 && full_mass_matrices) {
            doDirectSigmaDeposition<4,true>(
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx,
                    Sxx_type, Syy_type, Szz_type,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, lo, qs, mass);
        } else if (particle_shape == 4 && !full_mass_matrices) {
            doDirectSigmaDeposition<4,false>(
                    GetPosition, nsuborbits, wp.dataPtr() + offset,
                    uxp_n.dataPtr() + offset, uyp_n.dataPtr() + offset, uzp_n.dataPtr() + offset,
                    uxp.dataPtr() + offset, uyp.dataPtr() + offset, uzp.dataPtr() + offset,
                    Sxx_arr, Sxy_arr, Sxz_arr,
                    Syx_arr, Syy_arr, Syz_arr,
                    Szx_arr, Szy_arr, Szz_arr,
                    ncomp_xx,
                    Sxx_type, Syy_type, Szz_type,
                    getExternalEB, Bx_ext, By_ext, Bz_ext,
                    Bx_arr, By_arr, Bz_arr, Bx_type, By_type, Bz_type,
                    np_to_deposit, dt, dinv, xyzmin, lo, qs, mass);
        }

    }

#ifndef AMREX_USE_GPU
    // CPU, tiling: atomicAdd local_S<xyz> into S<xyz>
    (*Sxx)[pti].lockAdd(local_Sxx[thread_num], tbx, tbx, 0, 0, Sxx->nComp());
    (*Sxy)[pti].lockAdd(local_Sxy[thread_num], tbx, tbx, 0, 0, Sxy->nComp());
    (*Sxz)[pti].lockAdd(local_Sxz[thread_num], tbx, tbx, 0, 0, Sxz->nComp());
    (*Syx)[pti].lockAdd(local_Syx[thread_num], tby, tby, 0, 0, Syx->nComp());
    (*Syy)[pti].lockAdd(local_Syy[thread_num], tby, tby, 0, 0, Syy->nComp());
    (*Syz)[pti].lockAdd(local_Syz[thread_num], tby, tby, 0, 0, Syz->nComp());
    (*Szx)[pti].lockAdd(local_Szx[thread_num], tbz, tbz, 0, 0, Szx->nComp());
    (*Szy)[pti].lockAdd(local_Szy[thread_num], tbz, tbz, 0, 0, Szy->nComp());
    (*Szz)[pti].lockAdd(local_Szz[thread_num], tbz, tbz, 0, 0, Szz->nComp());
#endif
}

void
WarpXParticleContainer::DepositCurrent (
    ablastr::fields::MultiLevelVectorField const & J,
    const amrex::Real dt, const amrex::Real relative_time,
    const PushType push_type, const std::optional<int> particle_shape)
{
    const int shape = particle_shape.value_or(WarpX::nox);

    // Loop over the refinement levels
    auto const finest_level = static_cast<int>(J.size() - 1);
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        // Loop over particle tiles and deposit current on each level
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
        {
        const int thread_num = omp_get_thread_num();
#else
        const int thread_num = 0;
#endif
        for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
        {
            const long np = pti.numParticles();
            const auto & wp = pti.GetAttribs(PIdx::w);
            const auto & uxp = pti.GetAttribs(PIdx::ux);
            const auto & uyp = pti.GetAttribs(PIdx::uy);
            const auto & uzp = pti.GetAttribs(PIdx::uz);

            int* AMREX_RESTRICT ion_lev = nullptr;
            if (do_field_ionization)
            {
                ion_lev = pti.GetiAttribs("ionizationLevel").dataPtr();
            }

            DepositCurrent(pti, wp, uxp, uyp, uzp, ion_lev,
                           J[lev][0], J[lev][1], J[lev][2],
                           0, np, thread_num, lev, lev, dt, relative_time, push_type, shape);
        }
#ifdef AMREX_USE_OMP
        }
#endif
    }
}

void WarpXParticleContainer::DepositCurrentOnLevel (
    const std::string& mf_name, int lev, const amrex::Real dt, const amrex::Real relative_time
) {
    auto& warpx = WarpX::GetInstance();
    // allocate temporary multifab to deposit current density into
    const ablastr::fields::MultiLevelVectorField current {
        warpx.m_fields.get_alldirs(mf_name, lev)
    };

    DepositCurrent(current, dt, relative_time);

    // Sum guard cells
    warpx.SyncCurrent(mf_name);
}

/* \brief Charge Deposition for thread thread_num
 * \param pti         Particle iterator
 * \param wp          Array of particle weights
 * \param ion_lev     Pointer to array of particle ionization level. This is
                      required to have the charge of each macroparticle
                      since q is a scalar. For non-ionizable species,
                      ion_lev is a null pointer. Like wp, it covers all the particles
                      of the tile, starting at index 0 (not at offset).
 * \param rho         Full array of charge density
 * \param icomp       Component of rho into which charge is deposited.
                      0: old value (before particle push).
                      1: new value (after particle push).
 * \param offset      Index of first particle for which charge is deposited
 * \param np_to_deposit Number of particles for which charge is deposited.
                        Particles [offset,offset+np_to_deposit) deposit charge
 * \param thread_num  Thread number (if tiling)
 * \param lev         Level of box that contains particles
 * \param depos_lev   Level on which particles deposit (if buffers are used)
 */
void
WarpXParticleContainer::DepositCharge (WarpXParIter& pti, RealVector const& wp,
                                       const int * const ion_lev,
                                       amrex::MultiFab* rho, const int icomp,
                                       const long offset, const long np_to_deposit,
                                       const int thread_num, const int lev, const int depos_lev)
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        rho->nComp() >= (icomp + 1) * WarpX::ncomps,
        "Cannot deposit charge in rho component icomp=" + std::to_string(icomp) +
        ": not enough components allocated (" + std::to_string(rho->nComp()) + "!"
    );

    // The shared-memory kernel bins particles on the grid of level lev, so it cannot deposit
    // in the buffers of the coarser level (depos_lev<lev): the kernels below are used instead.
    if (WarpX::do_shared_mem_charge_deposition && (depos_lev == lev))
    {
        // If no particles, do not do anything
        if (np_to_deposit == 0) { return; }

        // Number of guard cells for local deposition of rho
        const WarpX& warpx = WarpX::GetInstance();
        const amrex::IntVect& ng_rho = warpx.get_ng_depos_rho();

        // Extract deposition order and check that particles shape fits within the guard cells.
        // NOTE: In specific situations where the staggering of rho and the charge deposition algorithm
        // are not trivial, this check might be too strict and we might need to relax it, as currently
        // done for the current deposition.

#if   defined(WARPX_DIM_1D_Z)
        const amrex::IntVect shape_extent = amrex::IntVect(static_cast<int>(WarpX::noz/2));
#elif defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        const amrex::IntVect shape_extent = amrex::IntVect(static_cast<int>(WarpX::nox/2));
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
        const amrex::IntVect shape_extent = amrex::IntVect(static_cast<int>(WarpX::nox/2+1),
                                                           static_cast<int>(WarpX::noz/2+1));
#elif defined(WARPX_DIM_3D)
        const amrex::IntVect shape_extent = amrex::IntVect(static_cast<int>(WarpX::nox/2+1),
                                                           static_cast<int>(WarpX::noy/2+1),
                                                           static_cast<int>(WarpX::noz/2+1));
#endif

        // On CPU: particles deposit on tile arrays, which have a small number of guard cells ng_rho
        // On GPU: particles deposit directly on the rho array, which usually have a larger number of guard cells
#ifndef AMREX_USE_GPU
        const amrex::IntVect range = ng_rho - shape_extent;
#else
        const amrex::IntVect range = rho->nGrowVect() - shape_extent;
#endif

        AMREX_ASSERT_WITH_MESSAGE(
                                  amrex::numParticlesOutOfRange(pti, range) == 0,
                                  "Particles shape does not fit within tile (CPU) or guard cells (GPU) used for charge deposition");
        amrex::ignore_unused(range); // In case the assertion isn't compiled

        const Real q = this->m_charge;

        ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCharge::Sorting", blp_sort);
        ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCharge::ChargeDeposition", blp_ppc_chd);
        ABLASTR_PROFILE_VAR_NS("WarpXParticleContainer::DepositCharge::Accumulate", blp_accumulate);

        // Get tile box where charge is deposited.
        Box tilebox = pti.tilebox();

        const auto ix_type = rho->ixType().toIntVect();
#ifndef AMREX_USE_GPU
        // Staggered tile box
        Box tb = amrex::convert( tilebox, ix_type );
#endif

        tilebox.grow(ng_rho);

        const int nc = WarpX::ncomps;

#ifdef AMREX_USE_GPU
        amrex::ignore_unused(thread_num);
        // GPU, no tiling: rho_fab points to the full rho array
        MultiFab rhoi(*rho, amrex::make_alias, icomp*nc, nc);
        auto & rho_fab = rhoi.get(pti);
#else
        tb.grow(ng_rho);

        // CPU, tiling: rho_fab points to local_rho[thread_num]
        local_rho[thread_num].resize(tb, nc);

        // local_rho[thread_num] is set to zero
        local_rho[thread_num].setVal(0.0);

        auto & rho_fab = local_rho[thread_num];
#endif

        // Lower corner of tile box physical domain
        // Note that this includes guard cells since it is after tilebox.ngrow
        // Take into account Galilean shift
        const Real dt = warpx.getdt(lev);
        const amrex::Real time_shift_delta = (icomp == 0 ? 0.0_rt : dt);
        const amrex::XDim3 xyzmin = WarpX::LowerCorner(tilebox, depos_lev, time_shift_delta);

        // Indices of the lower bound
        const Dim3 lo = lbound(tilebox);

        const amrex::XDim3 dinv = WarpX::InvCellSize(std::max(depos_lev,0));

        // HACK - sort particles by bin here.
        ABLASTR_PROFILE_VAR_START(blp_sort);
        amrex::DenseBins<ParticleTileType::ParticleTileDataType> bins;
        {
            const Geometry& geom = Geom(lev);
            const auto dxi = geom.InvCellSizeArray();
            const auto plo = geom.ProbLoArray();
            const auto domain = geom.Domain();

            auto& ptile = ParticlesAt(lev, pti);
            auto ptd = ptile.getParticleTileData();

            Box box = pti.validbox();
            box.grow(ng_rho);
            const amrex::IntVect bin_size = WarpX::shared_tilesize;
            const int ntiles = numTilesInBox(box, true, bin_size);

            // Only bin the particles [offset, offset+np_to_deposit): the bin permutation then
            // indexes from offset, like GetPosition, wp and ion_lev in the deposition kernel.
            bins.build(np_to_deposit, ptd, ntiles,
                       [=] AMREX_GPU_HOST_DEVICE (ParticleTileType::ParticleTileDataType const & a_ptd,
                                                  long const ip) -> unsigned int
                       {
                           Box tbx;
                           auto iv = getParticleCell(a_ptd, static_cast<int>(ip + offset),
                                                     plo, dxi, domain);
                           AMREX_ASSERT(box.contains(iv));
                           auto tid = getTileIndex(iv, box, true, bin_size, tbx);
                           return static_cast<unsigned int>(tid);
                       });
        }
        ABLASTR_PROFILE_VAR_STOP(blp_sort);

        // get tile boxes
        amrex::Gpu::DeviceVector<Box> tboxes(bins.numBins(), amrex::Box());
        {
            const Geometry& geom = Geom(lev);
            const auto dxi = geom.InvCellSizeArray();
            const auto plo = geom.ProbLoArray();
            const auto domain = geom.Domain();

            auto& ptile = ParticlesAt(lev, pti);
            auto ptd = ptile.getParticleTileData();

            Box box = pti.validbox();
            box.grow(ng_rho);
            const amrex::IntVect bin_size = WarpX::shared_tilesize;

            auto *const offsets_ptr = bins.offsetsPtr();
            auto *tbox_ptr = tboxes.dataPtr();
            auto *permutation = bins.permutationPtr();
            amrex::ParallelFor(bins.numBins(),
                               [=] AMREX_GPU_DEVICE (int ibin) {
                                   const auto bin_start = offsets_ptr[ibin];
                                   const auto bin_stop = offsets_ptr[ibin+1];
                                   if (bin_start < bin_stop) {
                                       // static_cast until https://github.com/AMReX-Codes/amrex/pull/3684
                                       auto const i = static_cast<int>(permutation[bin_start] + offset);
                                       Box tbx;
                                       auto iv = getParticleCell(ptd, i, plo, dxi, domain);
                                       AMREX_ASSERT(box.contains(iv));
                                       [[maybe_unused]] auto tid = getTileIndex(iv, box, true, bin_size, tbx);
                                       AMREX_ASSERT(tid == ibin);
                                       AMREX_ASSERT(tbx.contains(iv));
                                       tbox_ptr[ibin] = tbx;
                                   }
                               });
        }

        // compute max tile box size in each direction
        amrex::IntVect max_tbox_size;
        {
            ReduceOps<AMREX_D_DECL(ReduceOpMax, ReduceOpMax, ReduceOpMax)> reduce_op;
            ReduceData<AMREX_D_DECL(int, int, int)> reduce_data(reduce_op);
            using ReduceTuple = typename decltype(reduce_data)::Type;

            auto *const boxes_ptr = tboxes.dataPtr();
            reduce_op.eval(tboxes.size(), reduce_data,
                           [=] AMREX_GPU_DEVICE (int i) -> ReduceTuple
                           {
                               const Box& box = boxes_ptr[i];
                               if (box.ok()) {
                                   IntVect si = box.length();
                                   return {AMREX_D_DECL(si[0], si[1], si[2])};
                               } else {
                                   return {AMREX_D_DECL(0, 0, 0)};
                               }
                           });

            ReduceTuple hv = reduce_data.value();

            max_tbox_size = IntVect(AMREX_D_DECL(amrex::get<0>(hv),
                                                 amrex::get<1>(hv),
                                                 amrex::get<2>(hv)));
        }

        ABLASTR_PROFILE_VAR_START(blp_ppc_chd);

        const auto GetPosition = GetParticlePosition<PIdx>(pti, offset);
        // Like the other particle attributes, ion_lev points to the start of the tile:
        // offset it so that the kernels deposit particles [offset, offset+np_to_deposit)
        int const * const ion_lev_offset = (ion_lev != nullptr) ? ion_lev + offset : nullptr;
        Box box = pti.validbox();
        box.grow(ng_rho);

        if (WarpX::nox == 1){
            doChargeDepositionSharedShapeN<1>(GetPosition, wp.dataPtr()+offset, ion_lev_offset,
                                              rho_fab, ix_type, np_to_deposit, dinv, xyzmin, lo, q,
                                              WarpX::n_rz_azimuthal_modes,
                                              bins, box, max_tbox_size,
                                              WarpX::shared_tilesize);
        } else if (WarpX::nox == 2){
            doChargeDepositionSharedShapeN<2>(GetPosition, wp.dataPtr()+offset, ion_lev_offset,
                                              rho_fab, ix_type, np_to_deposit, dinv, xyzmin, lo, q,
                                              WarpX::n_rz_azimuthal_modes,
                                              bins, box, max_tbox_size,
                                              WarpX::shared_tilesize);
        } else if (WarpX::nox == 3){
            doChargeDepositionSharedShapeN<3>(GetPosition, wp.dataPtr()+offset, ion_lev_offset,
                                              rho_fab, ix_type, np_to_deposit, dinv, xyzmin, lo, q,
                                              WarpX::n_rz_azimuthal_modes,
                                              bins, box, max_tbox_size,
                                              WarpX::shared_tilesize);
        } else if (WarpX::nox == 4){
            doChargeDepositionSharedShapeN<4>(GetPosition, wp.dataPtr()+offset, ion_lev_offset,
                                              rho_fab, ix_type, np_to_deposit, dinv, xyzmin, lo, q,
                                              WarpX::n_rz_azimuthal_modes,
                                              bins, box, max_tbox_size,
                                              WarpX::shared_tilesize);
        }
        // The kernel runs asynchronously and reads the bins, which are freed at the end of
        // this scope: wait for it, so that their memory cannot be reused while it runs.
        amrex::Gpu::streamSynchronize();
#ifndef AMREX_USE_GPU
        // CPU, tiling: atomicAdd local_rho into rho
        ABLASTR_PROFILE_VAR_START(blp_accumulate);
        (*rho)[pti].lockAdd(local_rho[thread_num], tb, tb, 0, icomp*nc, nc);
        ABLASTR_PROFILE_VAR_STOP(blp_accumulate);
#endif
    } else {

        const WarpX& warpx = WarpX::GetInstance();

        // deposition guards
        //   note: this is smaller than rho->nGrowVect() for PSATD
        const amrex::IntVect& ng_rho = warpx.get_ng_depos_rho();

        amrex::IntVect ref_ratio;
        if (lev == depos_lev) {
            ref_ratio = IntVect(AMREX_D_DECL(1, 1, 1 ));
        } else {
            ref_ratio = WarpX::RefRatio(depos_lev);
        }
        const int nc = WarpX::ncomps;

        // Get tile box where charge is deposited.
        // The tile box is different when depositing in the buffers (depos_lev<lev)
        // or when depositing inside the level (depos_lev=lev)
        amrex::Box tilebox;
        if (lev == depos_lev) {
            tilebox = pti.tilebox();
        } else {
            tilebox = amrex::coarsen(pti.tilebox(), ref_ratio);
        }
        tilebox.grow(ng_rho);

        // Lower corner of tile box physical domain
        // Note that this includes guard cells since it is after tilebox.ngrow
        // Take into account Galilean shift
        const amrex::Real dt = warpx.getdt(lev);
        const amrex::Real time_shift_delta = (icomp == 0 ? 0.0_rt : dt);
        const amrex::XDim3 xyzmin = WarpX::LowerCorner(tilebox, depos_lev, time_shift_delta);
        const amrex::XDim3 dinv = WarpX::InvCellSize(std::max(depos_lev,0));

        AMREX_ALWAYS_ASSERT(WarpX::nox == WarpX::noy);
        AMREX_ALWAYS_ASSERT(WarpX::nox == WarpX::noz);

        ablastr::particles::deposit_charge<WarpXParticleContainer>(
                pti, wp, this->m_charge, ion_lev,
                rho, local_rho[thread_num],
                WarpX::noz, dinv, xyzmin, WarpX::n_rz_azimuthal_modes,
                ng_rho, depos_lev, ref_ratio,
                offset, np_to_deposit,
                icomp, nc);
    }
}

void
WarpXParticleContainer::DepositCharge (const ablastr::fields::MultiLevelScalarField& rho,
                                       const bool local, const bool reset,
                                       const bool interpolate_across_levels,
                                       const int icomp)
{
    ABLASTR_PROFILE("WarpXParticleContainer::DepositCharge");

    // Loop over the refinement levels
    auto const finest_level = static_cast<int>(rho.size() - 1);
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        DepositChargeOnLevel (
            rho[lev], lev, local, reset, icomp
        );
    }

    // Now that the charge has been deposited at each level,
    // we average down from fine to crse
    if (interpolate_across_levels)
    {
        for (int lev = finest_level - 1; lev >= 0; --lev) {
            const DistributionMapping& fine_dm = rho[lev+1]->DistributionMap();
            BoxArray coarsened_fine_BA = rho[lev+1]->boxArray();
            coarsened_fine_BA.coarsen(m_gdb->refRatio(lev));
            const IntVect ngrow = (rho[lev+1]->nGrowVect()+1)/m_gdb->refRatio(lev);
            MultiFab coarsened_fine_data(coarsened_fine_BA, fine_dm, rho[lev+1]->nComp(), ngrow );
            coarsened_fine_data.setVal(0.0);

            ablastr::coarsen::average::Coarsen(coarsened_fine_data, *rho[lev + 1], m_gdb->refRatio(lev) );
            ablastr::utils::communication::ParallelAdd(*rho[lev], coarsened_fine_data, 0, 0,
                                                       rho[lev]->nComp(),
                                                       amrex::IntVect::TheZeroVector(),
                                                       amrex::IntVect::TheZeroVector(),
                                                       WarpX::do_single_precision_comms,
                                                       m_gdb->Geom(lev).periodicity());
        }
    }
}

void
WarpXParticleContainer::DepositChargeOnLevel (amrex::MultiFab* rho,
                                       const int lev, const bool local, const bool reset,
                                       const int icomp)
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        rho->nComp() >= (icomp + 1) * WarpX::ncomps,
        "Cannot deposit charge in rho component icomp=" + std::to_string(icomp) +
        ": not enough components allocated (" + std::to_string(rho->nComp()) + "!"
    );

    // Reset the rho array if reset is True
    int const nc = WarpX::ncomps;
    if (reset) { rho->setVal(0., icomp*nc, nc, rho->nGrowVect()); }

    // Loop over particle tiles and deposit charge on each level
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
    {
    const int thread_num = omp_get_thread_num();
#else
    const int thread_num = 0;
#endif
    for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
    {
        const long np = pti.numParticles();
        auto const & wp = pti.GetAttribs(PIdx::w);

        int* AMREX_RESTRICT ion_lev = nullptr;
        if (do_field_ionization)
        {
            ion_lev = pti.GetiAttribs("ionizationLevel").dataPtr();
        }

        DepositCharge(pti, wp, ion_lev, rho, icomp, 0, np, thread_num, lev, lev);
    }
#ifdef AMREX_USE_OMP
    }
#endif

    // Exchange guard cells
    if ( !local ) {
        // Possible performance optimization:
        // pass less than `rho->nGrowVect()` in the fifth input variable `dst_ng`
        ablastr::utils::communication::SumBoundary(
            *rho, 0, rho->nComp(), rho->nGrowVect(), rho->nGrowVect(),
            WarpX::do_single_precision_comms,
            m_gdb->Geom(lev).periodicity()
        );
    }
}

std::unique_ptr<MultiFab>
WarpXParticleContainer::GetChargeDensityOnLevel (int lev, bool local, bool finalize)
{

    const auto& ba = m_gdb->ParticleBoxArray(lev);
    const auto& dm = m_gdb->DistributionMap(lev);
    BoxArray nba = ba;

#ifdef WARPX_DIM_RZ
    const bool is_PSATD_RZ =
        (WarpX::electromagnetic_solver_id == ElectromagneticSolverAlgo::PSATD);
#else
    const bool is_PSATD_RZ = false;
#endif
    if( !is_PSATD_RZ ) {
        nba.surroundingNodes();
    }

    // Number of guard cells for local deposition of rho
    const WarpX& warpx = WarpX::GetInstance();
    const int ng_rho = warpx.get_ng_depos_rho().max();

    auto rho = std::make_unique<MultiFab>(nba, dm, WarpX::ncomps,ng_rho);
    DepositChargeOnLevel(rho.get(), lev, local, /*reset=*/true, /*icomp=*/0);
    if (finalize) { // Apply boundary conditions to rho, and then apply volume scaling
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !local,
            "GetChargeDensityOnLevel requires local=false when finalize=true.");
        WarpX::GetInstance().FinalizeRhoOnLevel(lev, rho.get(), PatchType::fine);
    }
    return rho;
}

/* \brief Calculate temperature from the particles.
 *        The result is put in the MultiFab registry.
 * \param lev Level of box that contains particles
 */
void
WarpXParticleContainer::DepositTotalNGPTemperature (int lev)
{
    using namespace amrex::literals;
    using warpx::fields::FieldType;
    using ablastr::fields::Direction;

    // Thermodynamic temperature is not defined for massless particles
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_mass > 0.,
        "DepositTotalNGPTemperature: The temperature can not be calculated for a massless species.");

    WarpX & warpx = WarpX::GetInstance();

    const auto plo = Geom(lev).ProbLoArray();
    const auto dxi = Geom(lev).InvCellSizeArray();

    std::string const T_field_name = "T_" + species_name;
    std::string const N_field_name = "N_" + species_name;
    std::string const u_field_name = "u_" + species_name;

    // Create cell centered MultiFab with no guard cells
    auto const& ba = m_gdb->ParticleBoxArray(lev);
    auto const& dm = m_gdb->DistributionMap(lev);
    int const ncomps = 1;
    amrex::IntVect const ng = amrex::IntVect::TheZeroVector();
    bool const remake = true;
    bool const redistribute_on_remake = false;
    if (!warpx.m_fields.has(T_field_name, lev)) {
        warpx.m_fields.alloc_init(T_field_name, lev, ba, dm, ncomps, ng, 0.,
                                  remake, redistribute_on_remake);
    }
    if (!warpx.m_fields.has(N_field_name, lev)) {
        warpx.m_fields.alloc_init(N_field_name, lev, ba, dm, ncomps, ng, 0.,
                                  remake, redistribute_on_remake);
    }
    if (!warpx.m_fields.has(u_field_name, Direction{0}, lev)) {
        warpx.m_fields.alloc_init(u_field_name, Direction{0}, lev, ba, dm, ncomps, ng, 0., remake, redistribute_on_remake);
        warpx.m_fields.alloc_init(u_field_name, Direction{1}, lev, ba, dm, ncomps, ng, 0., remake, redistribute_on_remake);
        warpx.m_fields.alloc_init(u_field_name, Direction{2}, lev, ba, dm, ncomps, ng, 0., remake, redistribute_on_remake);
    }

    amrex::MultiFab & temperature = *warpx.m_fields.get(T_field_name, lev);
    temperature.setVal(0., 0, temperature.nComp(), temperature.nGrowVect());

    amrex::MultiFab & particle_number = *warpx.m_fields.get(N_field_name, lev);
    particle_number.setVal(0., 0, particle_number.nComp(), particle_number.nGrowVect());

    amrex::MultiFab & ux_mf = *warpx.m_fields.get(u_field_name, Direction{0}, lev);
    amrex::MultiFab & uy_mf = *warpx.m_fields.get(u_field_name, Direction{1}, lev);
    amrex::MultiFab & uz_mf = *warpx.m_fields.get(u_field_name, Direction{2}, lev);
    ux_mf.setVal(0., 0, ux_mf.nComp(), ux_mf.nGrowVect());
    uy_mf.setVal(0., 0, uy_mf.nComp(), uy_mf.nGrowVect());
    uz_mf.setVal(0., 0, uz_mf.nComp(), uz_mf.nGrowVect());

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
    {
        const long np = pti.numParticles();
        auto& tile = pti.GetParticleTile();
        auto ptd = tile.getParticleTileData();
        amrex::ParticleReal const * wp = pti.GetAttribs(PIdx::w).dataPtr();
        amrex::ParticleReal const * uxp = pti.GetAttribs(PIdx::ux).dataPtr();
        amrex::ParticleReal const * uyp = pti.GetAttribs(PIdx::uy).dataPtr();
        amrex::ParticleReal const * uzp = pti.GetAttribs(PIdx::uz).dataPtr();
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal const * thetap = pti.GetAttribs(PIdx::theta).dataPtr();
#endif
#if defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal const * phip = pti.GetAttribs(PIdx::phi).dataPtr();
#endif

        amrex::Array4<amrex::Real> const& N_array = particle_number.array(pti);
        amrex::Array4<amrex::Real> const& ux_array = ux_mf.array(pti);
        amrex::Array4<amrex::Real> const& uy_array = uy_mf.array(pti);
        amrex::Array4<amrex::Real> const& uz_array = uz_mf.array(pti);

        // amrex::For: iterations scatter-add into shared cells (no SIMD pragma, see issue #7097)
        amrex::For(np,
            [=] AMREX_GPU_DEVICE (long ip) {
                // Get position in AMReX convention to calculate corresponding index.
                const auto p = WarpXParticleContainer::ParticleType(ptd, ip);
                const auto [ii, jj, kk] = getParticleCell(p, plo, dxi).dim3();

                const amrex::ParticleReal w = wp[ip];
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
                amrex::ParticleReal ux = uxp[ip];
                amrex::ParticleReal uy = uyp[ip];
                amrex::ParticleReal uz = uzp[ip];
                const amrex::ParticleReal theta = thetap[ip];
#if defined(WARPX_DIM_RSPHERE)
                const amrex::ParticleReal phi = phip[ip];
#else
                const amrex::ParticleReal phi = 0._prt;
#endif
                // transform [ux,uy,uz] to [ur,uth,uz] for RZ/RCYLINDER geometry
                // or to [ur,uth,uph] for RSPHERE geometry
                transform_momentum_to_curvilinear(ux, uy, uz, theta, phi);
#else
                const amrex::ParticleReal ux = uxp[ip];
                const amrex::ParticleReal uy = uyp[ip];
                const amrex::ParticleReal uz = uzp[ip];
#endif
                amrex::Gpu::Atomic::AddNoRet(&N_array(ii, jj, kk), (amrex::Real)(w));
                amrex::Gpu::Atomic::AddNoRet(&ux_array(ii, jj, kk), (amrex::Real)(w*ux));
                amrex::Gpu::Atomic::AddNoRet(&uy_array(ii, jj, kk), (amrex::Real)(w*uy));
                amrex::Gpu::Atomic::AddNoRet(&uz_array(ii, jj, kk), (amrex::Real)(w*uz));
            });

    }

    // Divide value by number of particles for average
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(temperature, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& box = mfi.tilebox();
        amrex::Array4<amrex::Real> const& N_array = particle_number.array(mfi);
        amrex::Array4<amrex::Real> const& ux_array = ux_mf.array(mfi);
        amrex::Array4<amrex::Real> const& uy_array = uy_mf.array(mfi);
        amrex::Array4<amrex::Real> const& uz_array = uz_mf.array(mfi);
        amrex::ParallelFor(box,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (N_array(i,j,k) == 0._rt) { return; }
                    const amrex::Real invsum = 1._rt/N_array(i,j,k);
                    ux_array(i,j,k) *= invsum;
                    uy_array(i,j,k) *= invsum;
                    uz_array(i,j,k) *= invsum;
                });
    }

    // Calculate the sum of the squares, subtracting the averages
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
    {
        const long np = pti.numParticles();
        auto& tile = pti.GetParticleTile();
        auto ptd = tile.getParticleTileData();
        amrex::ParticleReal const * wp = pti.GetAttribs(PIdx::w).dataPtr();
        amrex::ParticleReal const * uxp = pti.GetAttribs(PIdx::ux).dataPtr();
        amrex::ParticleReal const * uyp = pti.GetAttribs(PIdx::uy).dataPtr();
        amrex::ParticleReal const * uzp = pti.GetAttribs(PIdx::uz).dataPtr();
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal const * thetap = pti.GetAttribs(PIdx::theta).dataPtr();
#endif
#if defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal const * phip = pti.GetAttribs(PIdx::phi).dataPtr();
#endif

        amrex::Array4<amrex::Real> const& ux_array = ux_mf.array(pti);
        amrex::Array4<amrex::Real> const& uy_array = uy_mf.array(pti);
        amrex::Array4<amrex::Real> const& uz_array = uz_mf.array(pti);
        amrex::Array4<amrex::Real> const& temp_array = temperature.array(pti);

        // amrex::For: iterations scatter-add into shared cells (no SIMD pragma, see issue #7097)
        amrex::For(np,
            [=] AMREX_GPU_DEVICE (long ip) {
                // Get position in AMReX convention to calculate corresponding index.
                const auto p = WarpXParticleContainer::ParticleType(ptd, ip);
                const auto [ii, jj, kk] = getParticleCell(p, plo, dxi).dim3();

                const amrex::ParticleReal w = wp[ip];
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
                amrex::ParticleReal ux = uxp[ip];
                amrex::ParticleReal uy = uyp[ip];
                amrex::ParticleReal uz = uzp[ip];
                const amrex::ParticleReal theta = thetap[ip];
#if defined(WARPX_DIM_RSPHERE)
                const amrex::ParticleReal phi = phip[ip];
#else
                const amrex::ParticleReal phi = 0._prt;
#endif
                // transform [ux,uy,uz] to [ur,uth,uz] for RZ/RCYLINDER geometry
                // or to [ur,uth,uph] for RSPHERE geometry
                transform_momentum_to_curvilinear(ux, uy, uz, theta, phi);
#else
                amrex::ParticleReal ux = uxp[ip];
                amrex::ParticleReal uy = uyp[ip];
                amrex::ParticleReal uz = uzp[ip];
#endif
                const amrex::ParticleReal mean_ux = ux_array(ii, jj, kk);
                const amrex::ParticleReal mean_uy = uy_array(ii, jj, kk);
                const amrex::ParticleReal mean_uz = uz_array(ii, jj, kk);
                ParticleUtils::doLorentzTransformWithU(ux, uy, uz, mean_ux, mean_uy, mean_uz);
                amrex::ParticleReal const usq = ux*ux + uy*uy + uz*uz;
                amrex::ParticleReal const gaminv = 1._rt/std::sqrt(1._rt + usq/(PhysConst::c2));
                const auto gammausq = (amrex::Real)(w*gaminv*usq);
                amrex::Gpu::Atomic::AddNoRet(&temp_array(ii, jj, kk), gammausq);
            });
    }

    // Divide the squares by number of particles for average and calculate the temperature
    const amrex::ParticleReal mass = m_mass;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(temperature, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& box = mfi.tilebox();
        amrex::Array4<amrex::Real> const& N_array = particle_number.array(mfi);
        amrex::Array4<amrex::Real> const& temp_array = temperature.array(mfi);
        amrex::ParallelFor(box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (N_array(i,j,k) == 0._rt) { return; }
                // This operation order reduces the risk of underflow in single precision.
                temp_array(i,j,k) *= (mass/(3._rt*PhysConst::q_e))/N_array(i,j,k);
            });
    }

}

/* \brief Calculate the Debye legth
 * \param lev Level of box that contains particles
 */
std::unique_ptr<amrex::MultiFab>
WarpXParticleContainer::GetDebyeLength (int lev)
{

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_mass*m_charge != 0.,
        "The Debye length can not be calculated for a massless or neutral species.");

    WarpX & warpx = WarpX::GetInstance();

    // This assumes that this is the first place these are needed each step
    // In addition to the temperature, this also calculates Vbar and N
    DepositTotalNGPTemperature(lev);
    amrex::MultiFab & particle_number = *warpx.m_fields.get("N_" + species_name, lev);
    amrex::MultiFab & temperature = *warpx.m_fields.get("T_" + species_name, lev);

    amrex::BoxArray const & ba = temperature.boxArray();
    amrex::DistributionMapping const & dm = temperature.DistributionMap();
    int const ncomps = 1;
    int const ng = 0;
    auto debye_length = std::make_unique<amrex::MultiFab>(ba, dm, ncomps, ng);

    auto const rmass = static_cast<amrex::Real>(m_mass);
    auto const rcharge = static_cast<amrex::Real>(m_charge);
    amrex::Real const Aconst = PhysConst::epsilon_0/(rcharge*rcharge);

    auto const dV = AMREX_D_TERM(Geom(lev).CellSize(0), *Geom(lev).CellSize(1), *Geom(lev).CellSize(2));

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(*debye_length, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& box = mfi.tilebox();

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        int const box_lo_r = box.smallEnd(0);
        amrex::XDim3 const xyzmin = WarpX::LowerCorner(box, lev, 0._rt);
        amrex::Real const rmin = xyzmin.x;
        amrex::Real const dr = Geom(lev).CellSize(0);
#endif

        amrex::Array4<amrex::Real> const& num_array = particle_number.array(mfi);
        amrex::Array4<amrex::Real> const& temp_array = temperature.array(mfi);
        amrex::Array4<amrex::Real> const& debye_array = debye_length->array(mfi);

        amrex::ParallelFor(box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {

                amrex::Real const N = num_array(i,j,k);  // number of particles
                if (N == 0._rt) { return; }

                amrex::Real const T = temp_array(i,j,k)*PhysConst::q_e;  // temp_array is in eV

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
                // Return the radial factor for the volume element, dV
                amrex::Real const r = rmin + (i - box_lo_r)*dr;
                // This is (pi*(r+dr)**2 - pi*r**2)/dr
                amrex::Real const volume_factor = MathConst::pi*(2.0_rt*r + dr);
#elif defined(WARPX_DIM_RSPHERE)
                // Return the radial factor for the volume element, dV
                amrex::Real const r = rmin + (i - box_lo_r)*dr;
                // This is (4/3*pi*(r+dr)**3 - 4/3*pi*r**3)/dr, leaving out the
                // highest order term
                amrex::Real const r_cell = r + 0.5_rt*dr;
                amrex::Real const volume_factor = 4.0_rt*MathConst::pi*r_cell*r_cell;
#else
                // No factor is needed for Cartesian
                amrex::Real constexpr volume_factor = 1._rt;
#endif

                // Calculate number density
                amrex::Real const n = N/(dV*volume_factor);
                amrex::Real const R = 1.0_rt/std::cbrt(4.0_rt/3.0_rt*MathConst::pi*n); // atomic spacing [m]

                // compute the fermi energy. Should only be used for fermions such as
                // electrons and ions with an odd number of nucleons, but its easiest just
                // to include it for all charged species and it is insignificant for ions.
                // EF = hbar^2/(2*mass)*(3*pi^2*n)^(2/3)
                amrex::Real const EF = PhysConst::hbar/(2.0_rt*rmass)*
                                       std::pow(3.0_rt*MathConst::pi*MathConst::pi*n, 2.0_rt/3.0_rt)*PhysConst::hbar;

                // Debye length squared
                amrex::Real const LDe_sq = std::max(Aconst*(T + 2.0_rt/3.0_rt*EF)/n, R*R); // [m^2]

                debye_array(i,j,k) = std::sqrt(LDe_sq);

            });
    }

    return debye_length;
}

/* \brief Calculate the electron-ion scattering rate.
 *        This routine should only be called for ion species.
 *        The result is added to the input MultiFab.
 * \param species_nuei The MultiFab that the result is added to
 * \param electron_species The electron to scatter against.
 * \param lev Level of box that contains particles
 */
void
WarpXParticleContainer::CalculateNuei(amrex::MultiFab & species_nuei,
                                      WarpXParticleContainer const & electron_species, int lev)
{
    using ablastr::fields::Direction;

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_mass*m_charge != 0.,
        "The nuei can not be calculated for a massless or neutral species.");

    // This assumes that all of these quantities have already been calculated
    // from the call to GenerateGlobalDebyeLength at the start of the collisions
    WarpX & warpx = WarpX::GetInstance();
    amrex::MultiFab const & uxi_mf = *warpx.m_fields.get("u_" + species_name, Direction{0}, lev);
    amrex::MultiFab const & uyi_mf = *warpx.m_fields.get("u_" + species_name, Direction{1}, lev);
    amrex::MultiFab const & uzi_mf = *warpx.m_fields.get("u_" + species_name, Direction{2}, lev);
    amrex::MultiFab const & uxe_mf = *warpx.m_fields.get("u_" + electron_species.species_name, Direction{0}, lev);
    amrex::MultiFab const & uye_mf = *warpx.m_fields.get("u_" + electron_species.species_name, Direction{1}, lev);
    amrex::MultiFab const & uze_mf = *warpx.m_fields.get("u_" + electron_species.species_name, Direction{2}, lev);
    amrex::MultiFab const & Ti_mf = *warpx.m_fields.get("T_" + species_name, lev);
    amrex::MultiFab const & Te_mf = *warpx.m_fields.get("T_" + electron_species.species_name, lev);
    amrex::MultiFab const & Ni_mf = *warpx.m_fields.get("N_" + species_name, lev);
    amrex::MultiFab const & Ne_mf = *warpx.m_fields.get("N_" + electron_species.species_name, lev);
    amrex::MultiFab const & global_debye_length = *warpx.m_fields.get(warpx::fields::FieldType::global_debye_length, lev);

    auto const rimass = static_cast<amrex::Real>(m_mass);
    auto const Zi = static_cast<amrex::Real>(m_charge)/PhysConst::q_e;

    auto const dV = AMREX_D_TERM(Geom(lev).CellSize(0), *Geom(lev).CellSize(1), *Geom(lev).CellSize(2));

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(species_nuei, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        amrex::Box const & box = mfi.tilebox();

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        int const box_lo_r = box.smallEnd(0);
        amrex::XDim3 const xyzmin = WarpX::LowerCorner(box, lev, 0._rt);
        amrex::Real const rmin = xyzmin.x;
        amrex::Real const dr = Geom(lev).CellSize(0);
#endif

        amrex::Array4<const amrex::Real> const & uxi_array = uxi_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & uyi_array = uyi_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & uzi_array = uzi_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & uxe_array = uxe_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & uye_array = uye_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & uze_array = uze_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & Ti_array = Ti_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & Te_array = Te_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & Ni_array = Ni_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & Ne_array = Ne_mf.array(mfi);
        amrex::Array4<const amrex::Real> const & debye_array = global_debye_length.array(mfi);
        amrex::Array4<amrex::Real> const & nuei_array = species_nuei.array(mfi);

        constexpr amrex::Real m_e_J = PhysConst::m_e*PhysConst::c2;

        amrex::ParallelFor(box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {

                amrex::Real const Ni = Ni_array(i,j,k); // particle number
                if (Ni == 0.0) { return; }

                amrex::Real const Ne = Ne_array(i,j,k); // particle number
                if (Ne == 0.0) { return; }

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
                // Return the radial factor for the volume element, dV
                amrex::Real const r = rmin + (i - box_lo_r)*dr;
                // This is (pi*(r+dr)**2 - pi*r**2)/dr
                amrex::Real const volume_factor = MathConst::pi*(2.0_rt*r + dr);
#elif defined(WARPX_DIM_RSPHERE)
                // Return the radial factor for the volume element, dV
                amrex::Real const r = rmin + (i - box_lo_r)*dr;
                // This is (4/3*pi*(r+dr)**3 - 4/3*pi*r**3)/dr, leaving out the
                // highest order term
                amrex::Real const r_cell = r + 0.5_rt*dr;
                amrex::Real const volume_factor = 4.0_rt*MathConst::pi*r_cell*r_cell;
#else
                // No factor is needed for Cartesian
                amrex::Real constexpr volume_factor = 1._rt;
#endif

                // Calculate number density
                amrex::Real const ni = Ni/(dV*volume_factor);
                amrex::Real const ne = Ne/(dV*volume_factor);

                amrex::Real const LDe = debye_array(i,j,k);
                amrex::Real const Te_eV = std::max(Te_array(i,j,k), 0.01_rt);
                amrex::Real const VTe = std::sqrt(PhysConst::q_e*Te_eV/PhysConst::m_e); // [m/s]

                amrex::Real const EF = PhysConst::hbar/(2.0_rt*PhysConst::m_e)*
                                       std::pow(3.0_rt*MathConst::pi*MathConst::pi*ne, 2.0_rt/3.0_rt)*PhysConst::hbar; // [J]

                // compute Coulomb logarithm

                // compute ion temperature and thermal speed
                amrex::Real const Ti_eV = std::max(Ti_array(i,j,k), 0.01_rt);
                amrex::Real const VTi = std::sqrt(PhysConst::q_e*Ti_eV/rimass); // [m/s]

                // Nanbu 1998: gab^2 = 3*Ta/ma + 3*Tb/mb + |Ua - Ub|^2
                amrex::Real const g12sq = 3.0_rt*VTe*VTe + 3.0_rt*VTi*VTi
                                          + std::pow(uxe_array(i,j,k) - uxi_array(i,j,k), 2._rt)
                                          + std::pow(uye_array(i,j,k) - uyi_array(i,j,k), 2._rt)
                                          + std::pow(uze_array(i,j,k) - uzi_array(i,j,k), 2._rt);
                amrex::Real const g12sq_norm = g12sq*PhysConst::inv_c2;
                amrex::Real constexpr b0_factor = PhysConst::q_e/
                                                  (2.0_rt*MathConst::pi*PhysConst::epsilon_0*m_e_J)*PhysConst::q_e; // [m]
                // reduced mass normalized by m_e, as b0_factor and bqm_factor are
                amrex::Real const mu_norm = rimass/(PhysConst::m_e + rimass);
                amrex::Real const b0 = b0_factor*Zi/(mu_norm*g12sq_norm + 2.0_rt*EF/m_e_J); // [m]

                // set the Coulomb logarithm
                amrex::Real constexpr bqm_factor = PhysConst::hbar/(2.0_rt*PhysConst::m_e*PhysConst::c); // [m]
                amrex::Real const bmin_qm = bqm_factor/(mu_norm*std::sqrt(g12sq_norm));
                amrex::Real const bmin = std::max(b0/2.0_rt, bmin_qm); // b90 = b0/2.0
                amrex::Real const Clog = std::max(2.0_rt, 0.5_rt*std::log(1.0_rt + LDe*LDe/bmin/bmin));

                // compute nuei in this cell for this ion species and add to the total
                amrex::Real const nuei_factor = std::sqrt(2.0_rt)*std::pow(PhysConst::q_e, 4._rt)/
                                                (12.0_rt*std::pow(MathConst::pi, 1.5_rt)*std::pow(PhysConst::epsilon_0*PhysConst::m_e, 2._rt));

                amrex::Real const nuei_local = nuei_factor*ni*Zi*Zi*Clog/std::pow(VTe, 3._rt); // [Hz]
                nuei_array(i,j,k) += nuei_local;

            });
    }
}

void
WarpXParticleContainer::DepositNGPPressureTensor (const int lev)
{
    using namespace amrex::literals;
    using ablastr::fields::Direction;

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_mass > 0.,
        "The pressure tensor can not be calculated for a massless species.");

    WarpX & warpx = WarpX::GetInstance();

    // First pass: the per-cell weight sum N_<species> and the mean velocity
    // u_<species> are exactly the moments deposited by
    // DepositTotalNGPTemperature, so they are reused here rather than
    // recomputed. Note that this also computes T_<species>, which the pressure
    // tensor does not need; see the note on the declaration in the header.
    DepositTotalNGPTemperature(lev);

    std::string const u_field_name = "u_" + species_name;
    std::string const P_field_name = "P_" + species_name;

    auto const& ba = m_gdb->ParticleBoxArray(lev);
    auto const& dm = m_gdb->DistributionMap(lev);
    int const ncomps = 6;
    amrex::IntVect const ng = amrex::IntVect::TheZeroVector();
    bool const remake = true;
    bool const redistribute_on_remake = false;
    if (!warpx.m_fields.has(P_field_name, lev)) {
        warpx.m_fields.alloc_init(P_field_name, lev, ba, dm, ncomps, ng, 0.,
                                  remake, redistribute_on_remake);
    }

    amrex::MultiFab & ptensor = *warpx.m_fields.get(P_field_name, lev);
    ptensor.setVal(0., 0, ptensor.nComp(), ptensor.nGrowVect());

    amrex::MultiFab const & ux_mf = *warpx.m_fields.get(u_field_name, Direction{0}, lev);
    amrex::MultiFab const & uy_mf = *warpx.m_fields.get(u_field_name, Direction{1}, lev);
    amrex::MultiFab const & uz_mf = *warpx.m_fields.get(u_field_name, Direction{2}, lev);

    const auto plo = Geom(lev).ProbLoArray();
    const auto dxi = Geom(lev).InvCellSizeArray();

    // Second pass: accumulate sum(w * u_i * u_j / gamma), u in the local rest frame, into the 6 tensor
    // components, ordered xx, xy, xz, yy, yz, zz (rr, rt, rz, tt, tz, zz in
    // RZ/RCYLINDER; rr, rt, rp, tt, tp, pp in RSPHERE).
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
    {
        const long np = pti.numParticles();
        auto& tile = pti.GetParticleTile();
        auto ptd = tile.getParticleTileData();
        amrex::ParticleReal const * wp = pti.GetAttribs(PIdx::w).dataPtr();
        amrex::ParticleReal const * uxp = pti.GetAttribs(PIdx::ux).dataPtr();
        amrex::ParticleReal const * uyp = pti.GetAttribs(PIdx::uy).dataPtr();
        amrex::ParticleReal const * uzp = pti.GetAttribs(PIdx::uz).dataPtr();
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal const * thetap = pti.GetAttribs(PIdx::theta).dataPtr();
#endif
#if defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal const * phip = pti.GetAttribs(PIdx::phi).dataPtr();
#endif

        amrex::Array4<const amrex::Real> const& ux_array = ux_mf.const_array(pti);
        amrex::Array4<const amrex::Real> const& uy_array = uy_mf.const_array(pti);
        amrex::Array4<const amrex::Real> const& uz_array = uz_mf.const_array(pti);
        amrex::Array4<amrex::Real> const& pt_array = ptensor.array(pti);

        // amrex::For: iterations scatter-add into shared cells (no SIMD pragma, see issue #7097)
        amrex::For(np,
            [=] AMREX_GPU_DEVICE (long ip) {
                const auto p = WarpXParticleContainer::ParticleType(ptd, ip);
                const auto [ii, jj, kk] = getParticleCell(p, plo, dxi).dim3();

                const amrex::ParticleReal w   = wp[ip];
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
                amrex::ParticleReal ux = uxp[ip];
                amrex::ParticleReal uy = uyp[ip];
                amrex::ParticleReal uz = uzp[ip];
#if defined(WARPX_DIM_RSPHERE)
                const amrex::ParticleReal phi = phip[ip];
#else
                const amrex::ParticleReal phi = 0._prt;
#endif
                // The mean velocity from the first pass is in the local curvilinear basis
                // ([ur,uth,uz] in RZ/RCYLINDER, [ur,uth,uph] in RSPHERE), so the particle
                // velocity is transformed to the same basis before the Lorentz transform.
                transform_momentum_to_curvilinear(ux, uy, uz, thetap[ip], phi);
#else
                amrex::ParticleReal ux = uxp[ip];
                amrex::ParticleReal uy = uyp[ip];
                amrex::ParticleReal uz = uzp[ip];
#endif
                // As for the temperature, the moments are taken in the local rest frame,
                // reached by a Lorentz transform with the cell's mean u.
                ParticleUtils::doLorentzTransformWithU(ux, uy, uz,
                    ux_array(ii, jj, kk), uy_array(ii, jj, kk), uz_array(ii, jj, kk));
                amrex::ParticleReal const gaminv =
                    1._prt/std::sqrt(1._prt + (ux*ux + uy*uy + uz*uz)/PhysConst::c2);
                // w*gamma*v_i*v_j, with the rest-frame velocity v = u/gamma
                amrex::ParticleReal const wg = w*gaminv;

                amrex::Gpu::Atomic::AddNoRet(&pt_array(ii, jj, kk, 0), (amrex::Real)(wg*ux*ux)); // xx
                amrex::Gpu::Atomic::AddNoRet(&pt_array(ii, jj, kk, 1), (amrex::Real)(wg*ux*uy)); // xy
                amrex::Gpu::Atomic::AddNoRet(&pt_array(ii, jj, kk, 2), (amrex::Real)(wg*ux*uz)); // xz
                amrex::Gpu::Atomic::AddNoRet(&pt_array(ii, jj, kk, 3), (amrex::Real)(wg*uy*uy)); // yy
                amrex::Gpu::Atomic::AddNoRet(&pt_array(ii, jj, kk, 4), (amrex::Real)(wg*uy*uz)); // yz
                amrex::Gpu::Atomic::AddNoRet(&pt_array(ii, jj, kk, 5), (amrex::Real)(wg*uz*uz)); // zz
            });
    }

    // Finalize: divide by the cell volume and multiply by the mass, giving Pa.
    const amrex::ParticleReal mass = m_mass;
    auto const dV = AMREX_D_TERM(Geom(lev).CellSize(0), *Geom(lev).CellSize(1), *Geom(lev).CellSize(2));
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(ptensor, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& box = mfi.tilebox();

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        int const box_lo_r = box.smallEnd(0);
        amrex::XDim3 const xyzmin = WarpX::LowerCorner(box, lev, 0._rt);
        amrex::Real const rmin = xyzmin.x;
        amrex::Real const dr = Geom(lev).CellSize(0);
#endif

        amrex::Array4<amrex::Real> const& pt_array = ptensor.array(mfi);
        amrex::ParallelFor(box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
                amrex::Real const r = rmin + (i - box_lo_r)*dr;
                // This is (pi*(r+dr)**2 - pi*r**2)/dr
                amrex::Real const volume_factor = MathConst::pi*(2.0_rt*r + dr);
#elif defined(WARPX_DIM_RSPHERE)
                amrex::Real const r = rmin + (i - box_lo_r)*dr;
                amrex::Real const r_cell = r + 0.5_rt*dr;
                amrex::Real const volume_factor = 4.0_rt*MathConst::pi*r_cell*r_cell;
#else
                amrex::Real constexpr volume_factor = 1._rt;
#endif
                const amrex::Real factor = mass / (dV * volume_factor);
                for (int comp = 0; comp < 6; ++comp) {
                    pt_array(i,j,k,comp) *= factor;
                }
            });
    }

}

void
WarpXParticleContainer::DepositNGPHeatFlux (const int lev)
{
    using namespace amrex::literals;
    using ablastr::fields::Direction;

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_mass > 0.,
        "The heat flux can not be calculated for a massless species.");

    WarpX & warpx = WarpX::GetInstance();

    // See the note in DepositNGPPressureTensor: the first-pass moments
    // N_<species> and u_<species> are reused from the temperature deposition.
    DepositTotalNGPTemperature(lev);

    std::string const u_field_name = "u_" + species_name;
    std::string const Q_field_name = "Q_" + species_name;

    auto const& ba = m_gdb->ParticleBoxArray(lev);
    auto const& dm = m_gdb->DistributionMap(lev);
    int const ncomps = 3;
    amrex::IntVect const ng = amrex::IntVect::TheZeroVector();
    bool const remake = true;
    bool const redistribute_on_remake = false;
    if (!warpx.m_fields.has(Q_field_name, lev)) {
        warpx.m_fields.alloc_init(Q_field_name, lev, ba, dm, ncomps, ng, 0.,
                                  remake, redistribute_on_remake);
    }

    amrex::MultiFab & heatflux = *warpx.m_fields.get(Q_field_name, lev);
    heatflux.setVal(0., 0, heatflux.nComp(), heatflux.nGrowVect());

    amrex::MultiFab const & ux_mf = *warpx.m_fields.get(u_field_name, Direction{0}, lev);
    amrex::MultiFab const & uy_mf = *warpx.m_fields.get(u_field_name, Direction{1}, lev);
    amrex::MultiFab const & uz_mf = *warpx.m_fields.get(u_field_name, Direction{2}, lev);

    const auto plo = Geom(lev).ProbLoArray();
    const auto dxi = Geom(lev).InvCellSizeArray();

    // Second pass: accumulate sum(w * (gamma - 1) * c^2 * u_i / gamma), u in the local rest
    // frame, into Qx, Qy, Qz.
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
    {
        const long np = pti.numParticles();
        auto& tile = pti.GetParticleTile();
        auto ptd = tile.getParticleTileData();
        amrex::ParticleReal const * wp = pti.GetAttribs(PIdx::w).dataPtr();
        amrex::ParticleReal const * uxp = pti.GetAttribs(PIdx::ux).dataPtr();
        amrex::ParticleReal const * uyp = pti.GetAttribs(PIdx::uy).dataPtr();
        amrex::ParticleReal const * uzp = pti.GetAttribs(PIdx::uz).dataPtr();
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal const * thetap = pti.GetAttribs(PIdx::theta).dataPtr();
#endif
#if defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal const * phip = pti.GetAttribs(PIdx::phi).dataPtr();
#endif

        amrex::Array4<const amrex::Real> const& ux_array = ux_mf.const_array(pti);
        amrex::Array4<const amrex::Real> const& uy_array = uy_mf.const_array(pti);
        amrex::Array4<const amrex::Real> const& uz_array = uz_mf.const_array(pti);
        amrex::Array4<amrex::Real> const& hf_array = heatflux.array(pti);

        // amrex::For: iterations scatter-add into shared cells (no SIMD pragma, see issue #7097)
        amrex::For(np,
            [=] AMREX_GPU_DEVICE (long ip) {
                const auto p = WarpXParticleContainer::ParticleType(ptd, ip);
                const auto [ii, jj, kk] = getParticleCell(p, plo, dxi).dim3();

                const amrex::ParticleReal w   = wp[ip];
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
                amrex::ParticleReal ux = uxp[ip];
                amrex::ParticleReal uy = uyp[ip];
                amrex::ParticleReal uz = uzp[ip];
#if defined(WARPX_DIM_RSPHERE)
                const amrex::ParticleReal phi = phip[ip];
#else
                const amrex::ParticleReal phi = 0._prt;
#endif
                // The mean velocity from the first pass is in the local curvilinear basis
                // ([ur,uth,uz] in RZ/RCYLINDER, [ur,uth,uph] in RSPHERE), so the particle
                // velocity is transformed to the same basis before the Lorentz transform.
                transform_momentum_to_curvilinear(ux, uy, uz, thetap[ip], phi);
#else
                amrex::ParticleReal ux = uxp[ip];
                amrex::ParticleReal uy = uyp[ip];
                amrex::ParticleReal uz = uzp[ip];
#endif
                // As for the temperature, the moments are taken in the local rest frame,
                // reached by a Lorentz transform with the cell's mean u.
                ParticleUtils::doLorentzTransformWithU(ux, uy, uz,
                    ux_array(ii, jj, kk), uy_array(ii, jj, kk), uz_array(ii, jj, kk));
                amrex::ParticleReal const usq = ux*ux + uy*uy + uz*uz;
                amrex::ParticleReal const gamma = std::sqrt(1._prt + usq/PhysConst::c2);
                // w*(gamma - 1)*c^2*v_i (kinetic energy times rest-frame velocity v = u/gamma),
                // with (gamma - 1)*c^2 = usq/(gamma + 1) to avoid cancellation when gamma ~ 1
                amrex::ParticleReal const wke = w*usq/((gamma + 1._prt)*gamma);

                amrex::Gpu::Atomic::AddNoRet(&hf_array(ii, jj, kk, 0), (amrex::Real)(wke*ux)); // Qx
                amrex::Gpu::Atomic::AddNoRet(&hf_array(ii, jj, kk, 1), (amrex::Real)(wke*uy)); // Qy
                amrex::Gpu::Atomic::AddNoRet(&hf_array(ii, jj, kk, 2), (amrex::Real)(wke*uz)); // Qz
            });
    }

    // Finalize: divide by the cell volume and multiply by the mass, giving W/m^2.
    const amrex::ParticleReal mass = m_mass;
    auto const dV = AMREX_D_TERM(Geom(lev).CellSize(0), *Geom(lev).CellSize(1), *Geom(lev).CellSize(2));
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(heatflux, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& box = mfi.tilebox();

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        int const box_lo_r = box.smallEnd(0);
        amrex::XDim3 const xyzmin = WarpX::LowerCorner(box, lev, 0._rt);
        amrex::Real const rmin = xyzmin.x;
        amrex::Real const dr = Geom(lev).CellSize(0);
#endif

        amrex::Array4<amrex::Real> const& hf_array = heatflux.array(mfi);
        amrex::ParallelFor(box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
                amrex::Real const r = rmin + (i - box_lo_r)*dr;
                // This is (pi*(r+dr)**2 - pi*r**2)/dr
                amrex::Real const volume_factor = MathConst::pi*(2.0_rt*r + dr);
#elif defined(WARPX_DIM_RSPHERE)
                amrex::Real const r = rmin + (i - box_lo_r)*dr;
                amrex::Real const r_cell = r + 0.5_rt*dr;
                amrex::Real const volume_factor = 4.0_rt*MathConst::pi*r_cell*r_cell;
#else
                amrex::Real constexpr volume_factor = 1._rt;
#endif
                const amrex::Real factor = mass / (dV * volume_factor);
                for (int comp = 0; comp < 3; ++comp) {
                    hf_array(i,j,k,comp) *= factor;
                }
            });
    }

}

/* \brief Calculate number density from the particles
 * \param number_density Full array of number density
 * \param lev         Level of box that contains particles
 */
void
WarpXParticleContainer::DepositNumberDensity (amrex::MultiFab* number_density, const int lev)
{

    // Calculate the number density
    ParticleToMesh(*this, *number_density, lev,
            [=] AMREX_GPU_DEVICE (const WarpXParticleContainer::SuperParticleType& p,
                amrex::Array4<amrex::Real> const& num_array,
                amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> const& plo,
                amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> const& dxi)
            {
                // Get position in AMReX convention to calculate corresponding index.
                const auto [ii, jj, kk] = amrex::getParticleCell(p, plo, dxi).dim3();
                const amrex::ParticleReal w = p.rdata(PIdx::w);
                amrex::Gpu::Atomic::AddNoRet(&num_array(ii, jj, kk), (amrex::Real)(w));
            });

    auto const dV = AMREX_D_TERM(Geom(lev).CellSize(0), *Geom(lev).CellSize(1), *Geom(lev).CellSize(2));

    // Divide value by the volume to get the density
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(*number_density, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& box = mfi.tilebox();

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        int const box_lo_r = box.smallEnd(0);
        amrex::XDim3 const xyzmin = WarpX::LowerCorner(box, lev, 0._rt);
        amrex::Real const rmin = xyzmin.x;
        amrex::Real const dr = Geom(lev).CellSize(0);
#endif

        amrex::Array4<amrex::Real> const& num_array = number_density->array(mfi);
        amrex::ParallelFor(box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
                // Return the radial factor for the volume element, dV
                amrex::Real const r = rmin + (i - box_lo_r)*dr;
                // This is (pi*(r+dr)**2 - pi*r**2)/dr
                amrex::Real const volume_factor = MathConst::pi*(2.0_rt*r + dr);
#elif defined(WARPX_DIM_RSPHERE)
                // Return the radial factor for the volume element, dV
                amrex::Real const r = rmin + (i - box_lo_r)*dr;
                // This is (4/3*pi*(r+dr)**3 - 4/3*pi*r**3)/dr, leaving out the
                // highest order term
                amrex::Real const r_cell = r + 0.5_rt*dr;
                amrex::Real const volume_factor = 4.0_rt*MathConst::pi*r_cell*r_cell;
#else
                // No factor is needed for Cartesian
                amrex::Real constexpr volume_factor = 1._rt;
#endif
                num_array(i,j,k) /= dV*volume_factor;
            });
    }
}

std::unique_ptr<amrex::MultiFab>
WarpXParticleContainer::GetNumberDensity (int lev)
{
    auto const& ba = m_gdb->ParticleBoxArray(lev);
    auto const& dm = m_gdb->DistributionMap(lev);

    // Create cell centered MultiFab with no guard cells
    int const ncomps = 1;
    int const ng = 0;
    auto number_density = std::make_unique<amrex::MultiFab>(ba, dm, ncomps, ng);
    number_density->setVal(0., 0, ncomps, number_density->nGrowVect());
    DepositNumberDensity(number_density.get(), lev);

    return number_density;
}

std::unique_ptr<amrex::MultiFab>
WarpXParticleContainer::GetPlasmaFrequency (int lev)
{

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_mass*m_charge != 0.,
        "The plasma frequency can not be calculated for a massless or neutral species.");

    std::unique_ptr<amrex::MultiFab> number_density = GetNumberDensity(lev);

    amrex::BoxArray const & ba = number_density->boxArray();
    amrex::DistributionMapping const & dm = number_density->DistributionMap();
    int const ncomps = 1;
    int const ng = 0;
    auto plasma_frequency = std::make_unique<amrex::MultiFab>(ba, dm, ncomps, ng);

    auto const rmass = (amrex::Real)(m_mass);
    auto const rcharge = (amrex::Real)(m_charge);
    amrex::Real const Aconst = rcharge*rcharge/(rmass*PhysConst::epsilon_0);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(*plasma_frequency, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& box = mfi.tilebox();

        amrex::Array4<amrex::Real> const& num_array = number_density->array(mfi);
        amrex::Array4<amrex::Real> const& omegap_array = plasma_frequency->array(mfi);

        amrex::ParallelFor(box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {

                amrex::Real const N = num_array(i,j,k);

                // plasma frequency squared
                amrex::Real const ompegap_sq = Aconst*N;

                omegap_array(i,j,k) = std::sqrt(ompegap_sq);

            });
    }

    return plasma_frequency;
}

std::pair<amrex::ParticleReal, amrex::ParticleReal> WarpXParticleContainer::sumParticleWeightAndEnergy (bool local) const {

    // Get mass (used only for particles other than photons, see below)
    const amrex::Real mass = this->m_mass;

    using PType = typename WarpXParticleContainer::SuperParticleType;

    amrex::Real Etot = 0.0_rt;
    amrex::Real Ws   = 0.0_rt;

    // Use amrex::ParticleReduce to compute the sum of energies and weights of all particles
    // held by the current MPI rank for this species (loop over all boxes held by this MPI rank):
    // the result r is the tuple (Etot, Ws)
    amrex::ReduceOps<ReduceOpSum, ReduceOpSum> reduce_ops;
    if(this->AmIA<PhysicalSpecies::photon>())
    {
        auto r = amrex::ParticleReduce<amrex::ReduceData<Real, Real>>(
            *this,
            [=] AMREX_GPU_DEVICE(const PType& p) noexcept -> amrex::GpuTuple<Real, Real>
            {
                const amrex::ParticleReal w  = p.rdata(PIdx::w);
                const amrex::ParticleReal ux = p.rdata(PIdx::ux);
                const amrex::ParticleReal uy = p.rdata(PIdx::uy);
                const amrex::ParticleReal uz = p.rdata(PIdx::uz);
                return {w*Algorithms::KineticEnergyPhotons(ux,uy,uz),w};
            },
            reduce_ops);

        Etot = amrex::get<0>(r);
        Ws   = amrex::get<1>(r);
    }
    else // particle other than photons
    {
        auto r = amrex::ParticleReduce<amrex::ReduceData<Real, Real>>(
            *this,
            [=] AMREX_GPU_DEVICE(const PType& p) noexcept -> amrex::GpuTuple<Real, Real>
            {
                const amrex::ParticleReal w  = p.rdata(PIdx::w);
                const amrex::ParticleReal ux = p.rdata(PIdx::ux);
                const amrex::ParticleReal uy = p.rdata(PIdx::uy);
                const amrex::ParticleReal uz = p.rdata(PIdx::uz);

                return {w*Algorithms::KineticEnergy(ux,uy,uz,mass), w};
            },
            reduce_ops);

        Etot = amrex::get<0>(r);
        Ws   = amrex::get<1>(r);
    }

    if (!local) { ParallelDescriptor::ReduceRealSum({Etot,Ws}); }
    return {Etot,Ws};
}

amrex::ParticleReal WarpXParticleContainer::sumParticleEnergy (bool local) const {

    auto [total_energy, total_weight] = this->sumParticleWeightAndEnergy(local);
    return total_energy;
}

amrex::ParticleReal WarpXParticleContainer::sumParticleWeight (bool local) const {

    auto [total_energy, total_weight] = this->sumParticleWeightAndEnergy(local);
    return total_weight;
}

amrex::ParticleReal WarpXParticleContainer::sumParticleCharge (bool local) const {

    return this->sumParticleWeight(local) * this->m_charge;
}

std::array<ParticleReal, 3> WarpXParticleContainer::meanParticleVelocity(bool local) {

    amrex::ParticleReal vx_total = 0.0_prt;
    amrex::ParticleReal vy_total = 0.0_prt;
    amrex::ParticleReal vz_total = 0.0_prt;

    amrex::Long np_total = 0;

    constexpr auto inv_c2 = PhysConst::inv_c2_v<amrex::ParticleReal>;

    const int nLevels = finestLevel();

#ifdef AMREX_USE_GPU
    if (Gpu::inLaunchRegion())
    {
        ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> reduce_op;
        ReduceData<ParticleReal, ParticleReal, ParticleReal> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;
        for (int lev = 0; lev <= nLevels; ++lev) {
            for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
            {
                const auto uxp = pti.GetAttribs(PIdx::ux).data();
                const auto uyp = pti.GetAttribs(PIdx::uy).data();
                const auto uzp = pti.GetAttribs(PIdx::uz).data();

                const long np = pti.numParticles();
                np_total += np;

                reduce_op.eval(np, reduce_data,
                               [=] AMREX_GPU_DEVICE (int i) -> ReduceTuple
                               {
                                   amrex::ParticleReal usq = (uxp[i]*uxp[i] +
                                                              uyp[i]*uyp[i] +
                                                              uzp[i]*uzp[i])*inv_c2;
                                   const amrex::ParticleReal gaminv = 1.0_prt/std::sqrt(1.0_prt + usq);
                                   return {uxp[i]*gaminv,  uyp[i]*gaminv, uzp[i]*gaminv};
                               });
            }
        }

        ReduceTuple hv = reduce_data.value();
        vx_total = amrex::get<0>(hv);
        vy_total = amrex::get<1>(hv);
        vz_total = amrex::get<2>(hv);
    }
    else
#endif
    {
        for (int lev = 0; lev <= nLevels; ++lev) {
#ifdef AMREX_USE_OMP
#pragma omp parallel reduction(+:vx_total, vy_total, vz_total, np_total)
#endif
            for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
            {
                auto& ux = pti.GetAttribs(PIdx::ux);
                auto& uy = pti.GetAttribs(PIdx::uy);
                auto& uz = pti.GetAttribs(PIdx::uz);

                np_total += pti.numParticles();

                for (unsigned long i = 0; i < ux.size(); i++) {
                    const amrex::ParticleReal usq = (ux[i]*ux[i] + uy[i]*uy[i] + uz[i]*uz[i])*inv_c2;
                    const amrex::ParticleReal gaminv = 1.0_prt/std::sqrt(1.0_prt + usq);
                    vx_total += ux[i]*gaminv;
                    vy_total += uy[i]*gaminv;
                    vz_total += uz[i]*gaminv;
                }
            }
        }
    }

    if (!local) {
        ParallelDescriptor::ReduceRealSum<ParticleReal>({vx_total,vy_total,vz_total});
        ParallelDescriptor::ReduceLongSum(np_total);
    }

    std::array<amrex::ParticleReal, 3> mean_v = {0,0,0};
    if (np_total > 0) {
        mean_v[0] = vx_total / np_total;
        mean_v[1] = vy_total / np_total;
        mean_v[2] = vz_total / np_total;
    }

    return mean_v;
}

amrex::ParticleReal WarpXParticleContainer::maxParticleDtInv(bool local) {

    constexpr auto inv_c2 = PhysConst::inv_c2_v<amrex::ParticleReal>;
    ReduceOps<ReduceOpMax> reduce_op;
    ReduceData<ParticleReal> reduce_data(reduce_op);

    amrex::Long np_total = 0;

    const int nLevels = finestLevel();

#ifdef AMREX_USE_OMP
#pragma omp parallel reduction(+:np_total) if (amrex::Gpu::notInLaunchRegion())
#endif
    for (int lev = 0; lev <= nLevels; ++lev) {
        for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
        {
            const amrex::Long np = pti.numParticles();
            if (np == 0) { continue; }

            np_total += np;

            auto *const ux = pti.GetAttribs(PIdx::ux).data();
            auto *const uy = pti.GetAttribs(PIdx::uy).data();
            auto *const uz = pti.GetAttribs(PIdx::uz).data();

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
            const auto GetPosition = GetParticlePosition<PIdx>(pti);
#endif

            const XDim3 dxi = WarpX::InvCellSize(lev);

            reduce_op.eval(np, reduce_data,
                [=] AMREX_GPU_DEVICE (int ip)
                {

                const amrex::ParticleReal usq = ux[ip]*ux[ip] + uy[ip]*uy[ip] + uz[ip]*uz[ip];
                const amrex::ParticleReal gaminv = 1.0_prt/std::sqrt(1.0_prt + usq * inv_c2);

#if defined(WARPX_DIM_3D)
                const amrex::ParticleReal dt_inv = gaminv *
                                                   amrex::max(std::abs(ux[ip]) * dxi.x,
                                                              std::abs(uy[ip]) * dxi.y,
                                                              std::abs(uz[ip]) * dxi.z);
#elif defined(WARPX_DIM_XZ)
                const amrex::ParticleReal dt_inv = gaminv *
                                                   amrex::max(std::abs(ux[ip]) * dxi.x,
                                                              std::abs(uz[ip]) * dxi.z);
#elif defined(WARPX_DIM_1D_Z)
                const amrex::ParticleReal dt_inv = gaminv * std::abs(uz[ip]) * dxi.z;
#elif defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
                amrex::ParticleReal rp, tp, zp;
                GetPosition.AsStored(ip, rp, tp, zp);
                const amrex::ParticleReal ur = ux[ip]*std::cos(tp) + uy[ip]*std::sin(tp);
#if defined(WARPX_DIM_RCYLINDER)
                const amrex::ParticleReal dt_inv = gaminv * std::abs(ur) * dxi.x;
#else
                const amrex::ParticleReal dt_inv = gaminv *
                                                   amrex::max(std::abs(ur) * dxi.x,
                                                              std::abs(uz[ip]) * dxi.z);
#endif
#elif defined(WARPX_DIM_RSPHERE)
                amrex::ParticleReal rp, tp, pp;
                GetPosition.AsStored(ip, rp, tp, pp);
                const amrex::ParticleReal costh = std::cos(tp);
                const amrex::ParticleReal sinth = std::sin(tp);
                const amrex::ParticleReal cosph = std::cos(pp);
                const amrex::ParticleReal sinph = std::sin(pp);
                const amrex::ParticleReal ur = ux[ip]*costh*cosph + uy[ip]*sinth*cosph + uz[ip]*sinph;
                const amrex::ParticleReal dt_inv = gaminv * std::abs(ur) * dxi.x;
#endif
                return dt_inv;
                });
        }
    }

    amrex::ParticleReal max_dt_inv = (np_total > 0 ? amrex::get<0>(reduce_data.value()) : 0._prt);
    if (!local) { ParallelAllReduce::Max(max_dt_inv, ParallelDescriptor::Communicator()); }

    return max_dt_inv;
}

void
WarpXParticleContainer::TransformMomentumToCurvilinear ([[maybe_unused]]bool forward)
{
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
    using namespace amrex::literals;

    const int nLevels = finestLevel();
    for (int lev = 0; lev <= nLevels; ++lev) {

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    {
        for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
        {

            // momenta are stored as a struct of array, in `attribs`
            auto& attribs = pti.GetAttribs();
            amrex::ParticleReal * AMREX_RESTRICT ux = attribs[PIdx::ux].dataPtr();
            amrex::ParticleReal * AMREX_RESTRICT uy = attribs[PIdx::uy].dataPtr();
            amrex::ParticleReal * AMREX_RESTRICT uz = attribs[PIdx::uz].dataPtr();
            amrex::ParticleReal * AMREX_RESTRICT theta_data = attribs[PIdx::theta].dataPtr();
#if defined(WARPX_DIM_RSPHERE)
            amrex::ParticleReal * AMREX_RESTRICT phi_data = attribs[PIdx::phi].dataPtr();
#endif

            if (forward) {

                // Loop over the particles, rotating to the curvilinear frame
                amrex::ParallelFor(pti.numParticles(),
                    [=] AMREX_GPU_DEVICE (long i) {
                        const amrex::ParticleReal theta = theta_data[i];
#if defined(WARPX_DIM_RSPHERE)
                        const amrex::ParticleReal phi = phi_data[i];
#else
                        const amrex::ParticleReal phi = 0._prt;
#endif
                        transform_momentum_to_curvilinear(ux[i], uy[i], uz[i], theta, phi);
                    }
                );

            } else {

                // Loop over the particles, rotating to the Cartesian frame
                amrex::ParallelFor(pti.numParticles(),
                    [=] AMREX_GPU_DEVICE (long i) {
                        const amrex::ParticleReal theta = theta_data[i];
#if defined(WARPX_DIM_RSPHERE)
                        const amrex::ParticleReal phi = phi_data[i];
#else
                        const amrex::ParticleReal phi = 0._prt;
#endif
                        transform_momentum_to_cartesian(ux[i], uy[i], uz[i], theta, phi);
                    }
                );

            }
        }
    }
    }
#endif
}

void
WarpXParticleContainer::PushX (amrex::Real dt)
{
    const int nLevels = finestLevel();
    for (int lev = 0; lev <= nLevels; ++lev) {
        PushX(lev, dt);
    }
}

void
WarpXParticleContainer::PushX (int lev, amrex::Real dt)
{
    ABLASTR_PROFILE("WarpXParticleContainer::PushX()");

    if (do_not_push) { return; }

    amrex::LayoutData<amrex::Real>* costs = WarpX::getCosts(lev);

    // local copy for device lambda capture
    amrex::ParticleReal const mass = this->m_mass;

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    {

        for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
        {
            if (costs && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
            {
                amrex::Gpu::synchronize();
            }
            auto wt = static_cast<amrex::Real>(amrex::second());

            //
            // Particle Push
            //

            const auto GetPosition = GetParticlePosition<PIdx>(pti);
                  auto SetPosition = SetParticlePosition<PIdx>(pti);

            // - momenta are stored as a struct of array, in `attribs`
            auto& attribs = pti.GetAttribs();
            ParticleReal* AMREX_RESTRICT ux = attribs[PIdx::ux].dataPtr();
            ParticleReal* AMREX_RESTRICT uy = attribs[PIdx::uy].dataPtr();
            ParticleReal* AMREX_RESTRICT uz = attribs[PIdx::uz].dataPtr();

            // Loop over the particles and update their position
            amrex::ParallelFor( pti.numParticles(),
                [=] AMREX_GPU_DEVICE (long i) {
                                    ParticleReal x, y, z;
                                    GetPosition(i, x, y, z);
                                    UpdatePosition(x, y, z, ux[i], uy[i], uz[i], dt, mass);
                                    SetPosition(i, x, y, z);
                }
            );

            if (costs && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
            {
                amrex::Gpu::synchronize();
                wt = static_cast<amrex::Real>(amrex::second()) - wt;
                amrex::HostDevice::Atomic::Add( &(*costs)[pti.index()], wt);
            }
        }
    }
}

// When using runtime components, AMReX requires to touch all tiles
// in serial and create particles tiles with runtime components if
// they do not exist (or if they were defined by default, i.e.,
// without runtime component).
void WarpXParticleContainer::defineAllParticleTiles () noexcept
{
    for (int lev = 0; lev <= finestLevel(); ++lev)
    {
        for (auto mfi = MakeMFIter(lev); mfi.isValid(); ++mfi)
        {
            const int grid_id = mfi.index();
            const int tile_id = mfi.LocalTileIndex();
            DefineAndReturnParticleTile(lev, grid_id, tile_id);
        }
    }
}

// This function is called in Redistribute, just after locate
void
WarpXParticleContainer::particlePostLocate(ParticleType& p,
                                           const ParticleLocData& pld,
                                           const int lev)
{
    if (not do_splitting) { return; }

    // Tag particle if it goes to a higher level.
    // It will be split later in the loop
    if (pld.m_lev == lev+1
        and p.id() != amrex::LongParticleIds::NoSplitParticleID
        and p.id() >= 0)
    {
        p.id() = amrex::LongParticleIds::DoSplitParticleID;
    }

    if (pld.m_lev == lev-1){
        // For the moment, do not do anything if particles goes
        // to lower level.
    }
}

void
WarpXParticleContainer::ApplyBoundaryConditions ()
{
    ABLASTR_PROFILE("WarpXParticleContainer::ApplyBoundaryConditions()");

    // Periodic boundaries are handled in AMReX code
    if (m_boundary_conditions.CheckAll(ParticleBoundaryType::Periodic)) { return; }

    auto boundary_conditions = m_boundary_conditions.data;

    for (int lev = 0; lev <= finestLevel(); ++lev)
    {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti)
        {
            auto GetPosition = GetParticlePosition<PIdx>(pti);
            auto SetPosition = SetParticlePosition<PIdx>(pti);
            amrex::XDim3 gridmin{};
            amrex::XDim3 gridmax{};
#ifndef WARPX_DIM_1D_Z
            gridmin.x = Geom(lev).ProbLo(0);
            gridmax.x = Geom(lev).ProbHi(0);
#endif
#ifdef WARPX_DIM_3D
            gridmin.y = Geom(lev).ProbLo(1);
            gridmax.y = Geom(lev).ProbHi(1);
#endif
#if defined(WARPX_ZINDEX)
            gridmin.z = Geom(lev).ProbLo(WARPX_ZINDEX);
            gridmax.z = Geom(lev).ProbHi(WARPX_ZINDEX);
#endif

            ParticleTileType& ptile = ParticlesAt(lev, pti);

            auto& soa = ptile.GetStructOfArrays();
            uint64_t * const AMREX_RESTRICT idcpu = soa.GetIdCPUData().data();
            amrex::ParticleReal * const AMREX_RESTRICT ux = soa.GetRealData(PIdx::ux).data();
            amrex::ParticleReal * const AMREX_RESTRICT uy = soa.GetRealData(PIdx::uy).data();
            amrex::ParticleReal * const AMREX_RESTRICT uz = soa.GetRealData(PIdx::uz).data();

            // Loop over particles and apply BC to each particle
            amrex::ParallelForRNG(
                pti.numParticles(),
                [=] AMREX_GPU_DEVICE (long i, amrex::RandomEngine const& engine) {
                    // skip particles that are already flagged for removal
                    auto pidw = amrex::ParticleIDWrapper{idcpu[i]};
                    if (!pidw.is_valid()) { return; }

                    ParticleReal x, y, z;
                    GetPosition.AsStored(i, x, y, z);
                    // Note that for RZ and RCYLINDER, (x, y, z) is actually (r, theta, z),
                    // and for RSPHERE (r, theta, phi).

                    bool particle_lost = false;

                    bool outside_domain = false;
#ifndef WARPX_DIM_1D_Z
                    outside_domain = (x < gridmin.x || x > gridmax.x);
#endif
#ifdef WARPX_DIM_3D
                    outside_domain |= (y < gridmin.y || y > gridmax.y);
#endif
#ifdef WARPX_ZINDEX
                    outside_domain |= (z < gridmin.z || z > gridmax.z);
#endif

                    if (outside_domain) {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
                        transform_momentum_to_curvilinear(ux[i], uy[i], uz[i], y, z);
#endif
                        ApplyParticleBoundaries::apply_boundaries(x, y, z, gridmin, gridmax,
                                                                  ux[i], uy[i], uz[i], particle_lost,
                                                                  boundary_conditions, engine);
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
                        transform_momentum_to_cartesian(ux[i], uy[i], uz[i], y, z);
#endif
                    }

                    if (particle_lost) {
                        pidw.make_invalid();
                    } else {
                        SetPosition.AsStored(i, x, y, z);
                    }
                }
            );
        }
    }
}

void
WarpXParticleContainer::FinishImplicitParticleUpdate (
    ablastr::fields::MultiFabRegister& fields,
    int lev, amrex::Real t, amrex::Real dt)
{
    using namespace amrex::literals;

    amrex::ignore_unused(fields, t, dt);

    // The implicit advance routines use the time-centered position and
    // momentum to advance the system in time. Thus, at the end of the
    // step we need to transform the particle position and momentum from
    // time n+1/2 to time n+1.

#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
    {

    for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti) {

        const auto getPosition = GetParticlePosition(pti);
        const auto setPosition = SetParticlePosition(pti);

        auto& attribs = pti.GetAttribs();
        amrex::ParticleReal* const AMREX_RESTRICT ux = attribs[PIdx::ux].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT uy = attribs[PIdx::uy].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT uz = attribs[PIdx::uz].dataPtr();

#if !defined(WARPX_DIM_1D_Z)
        amrex::ParticleReal* x_n = pti.GetAttribs("x_n").dataPtr();
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal* y_n = pti.GetAttribs("y_n").dataPtr();
#endif
#if !defined(WARPX_DIM_RCYLINDER)
        amrex::ParticleReal* z_n = pti.GetAttribs("z_n").dataPtr();
#endif
        amrex::ParticleReal* ux_n = pti.GetAttribs("ux_n").dataPtr();
        amrex::ParticleReal* uy_n = pti.GetAttribs("uy_n").dataPtr();
        amrex::ParticleReal* uz_n = pti.GetAttribs("uz_n").dataPtr();

        const long np = pti.numParticles();

        amrex::ParallelFor( np, [=] AMREX_GPU_DEVICE (long ip)
        {
            amrex::ParticleReal xp, yp, zp;
            getPosition(ip, xp, yp, zp);

            // Extrapolate position: x^{n+1} = 2 x^{n+1/2} - x^n
#if !defined(WARPX_DIM_1D_Z)
            xp = 2._rt*xp - x_n[ip];
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
            yp = 2._rt*yp - y_n[ip];
#endif
#if !defined(WARPX_DIM_RCYLINDER)
            zp = 2._rt*zp - z_n[ip];
#endif

            // Extrapolate momentum: u^{n+1} = 2 u^{n+1/2} - u^n
            ux[ip] = 2._rt*ux[ip] - ux_n[ip];
            uy[ip] = 2._rt*uy[ip] - uy_n[ip];
            uz[ip] = 2._rt*uz[ip] - uz_n[ip];

            setPosition(ip, xp, yp, zp);
        });

    }

    }
}

void
WarpXParticleContainer::ResetImplicitParticleData (int lev)
{
    using namespace amrex::literals;

    // If the implicit advance fails, substepping is done. This resets the particle data
    // to the values are the start of the step so that the step can be retried with
    // a smaller step size.

#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
    {

    for (WarpXParIter pti(*this, lev); pti.isValid(); ++pti) {

        const auto setPosition = SetParticlePosition(pti);

        auto& attribs = pti.GetAttribs();
        amrex::ParticleReal* const AMREX_RESTRICT ux = attribs[PIdx::ux].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT uy = attribs[PIdx::uy].dataPtr();
        amrex::ParticleReal* const AMREX_RESTRICT uz = attribs[PIdx::uz].dataPtr();

#if !defined(WARPX_DIM_1D_Z)
        amrex::ParticleReal* x_n = pti.GetAttribs("x_n").dataPtr();
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        amrex::ParticleReal* y_n = pti.GetAttribs("y_n").dataPtr();
#endif
#if !defined(WARPX_DIM_RCYLINDER)
        amrex::ParticleReal* z_n = pti.GetAttribs("z_n").dataPtr();
#endif
        amrex::ParticleReal* ux_n = pti.GetAttribs("ux_n").dataPtr();
        amrex::ParticleReal* uy_n = pti.GetAttribs("uy_n").dataPtr();
        amrex::ParticleReal* uz_n = pti.GetAttribs("uz_n").dataPtr();

        int *nsuborbits = (HasiAttrib("nsuborbits") ? pti.GetiAttribs("nsuborbits").dataPtr() : nullptr);

        const long np = pti.numParticles();

        amrex::ParallelFor( np, [=] AMREX_GPU_DEVICE (long ip)
        {
#if !defined(WARPX_DIM_1D_Z)
            amrex::ParticleReal const xp = x_n[ip];
#else
            amrex::ParticleReal const xp = 0.0_prt;
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
            amrex::ParticleReal const yp = y_n[ip];
#else
            amrex::ParticleReal const yp = 0.0_prt;
#endif
#if !defined(WARPX_DIM_RCYLINDER)
            amrex::ParticleReal const zp = z_n[ip];
#else
            amrex::ParticleReal const zp = 0.0_prt;
#endif

            ux[ip] = ux_n[ip];
            uy[ip] = uy_n[ip];
            uz[ip] = uz_n[ip];

            if (nsuborbits) {
                nsuborbits[ip] = 1;
            }

            setPosition(ip, xp, yp, zp);
        });

    }

    }
}
