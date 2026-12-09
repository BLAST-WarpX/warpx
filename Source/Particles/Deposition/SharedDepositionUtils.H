/* Copyright 2022 Noah Kaplan, Andrew Myers, Phil Miller
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_SHAREDDEPOSITIONUTILS_H_
#define WARPX_SHAREDDEPOSITIONUTILS_H_

#include "Particles/Pusher/GetAndSetPosition.H"
#include "Particles/ShapeFactors.H"
#include "Utils/TextMsg.H"
#include "Utils/WarpXAlgorithmSelection.H"
#include "Utils/WarpXConst.H"
#ifdef WARPX_DIM_RZ
#   include "Utils/WarpX_Complex.H"
#endif

#include <AMReX.H>
#include <AMReX_Algorithm.H>
#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_ConstexprFor.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuMemory.H>
#include <AMReX_IntVect.H>
#include <AMReX_ParticleUtil.H>

#include <cstddef>

/**
 * \brief Atomically add a value into an element of the per-block temporary
 * deposition buffer that lives in GPU shared/local memory (j_buff, backed by
 * amrex::Gpu::Handler::sharedMemory() on SYCL).
 *
 * AMReX's Gpu::Atomic::AddNoRet defaults its SYCL address_space template
 * parameter to global_space; against an address that actually lives in SYCL
 * local memory (a sycl::local_accessor allocation), that mismatch corrupts
 * the address on PVC and crashes with a GPU-side atomic page fault. Target
 * local_space explicitly here instead.
 *
 * \param[in,out] address pointer to the shared/local-memory buffer element
 * \param[in] value value to add atomically
 */

#if defined(AMREX_USE_SYCL)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void addToSharedBuffer (amrex::Real* const address, amrex::Real const value) noexcept
{
    amrex::Gpu::Atomic::AddNoRet<amrex::Real, sycl::access::address_space::local_space>(
        address, value);
}
#else
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void addToSharedBuffer (amrex::Real* const address, amrex::Real const value) noexcept
{
    amrex::Gpu::Atomic::AddNoRet(address, value);
}
#endif

/*
 * \brief gets the maximum width, height, or length of a tilebox. In number of cells.
 * \param nCells : Number of cells in the direction to be considered
 * \param tilesize : The 1D tilesize in the direction to be considered
 */
AMREX_FORCE_INLINE
int getMaxTboxAlongDim (int nCells, int tilesize){
    // Must be consistent with amrex::getTileIndex: a box smaller than a tile is a single tile
    const int nTiles = amrex::max(nCells / tilesize, 1);
    return (nCells + nTiles - 1) / nTiles;
}

/*
 * \brief atomically add the values from the local deposition buffer back to the global array.
 * \param bx : Box defining the index space of the local buffer
 * \param global : The global array
 * \param local : The local array
 */
#if defined(AMREX_USE_HIP) || defined(AMREX_USE_CUDA)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void addLocalToGlobal (const amrex::Box& bx,
                       const amrex::Array4<amrex::Real>& global,
                       const amrex::Array4<amrex::Real>& local) noexcept
{
    using namespace amrex::literals;

    const auto lo  = amrex::lbound(bx);
    const auto len = amrex::length(bx);
    for (int icell = threadIdx.x; icell < bx.numPts(); icell += blockDim.x)
    {
        int k =  icell / (len.x*len.y);
        int j = (icell - k*(len.x*len.y)) /   len.x;
        int i = (icell - k*(len.x*len.y)) - j*len.x;
        i += lo.x;
        j += lo.y;
        k += lo.z;
        if (amrex::Math::abs(local(i, j, k)) > 0.0_rt) {
            amrex::Gpu::Atomic::AddNoRet( &global(i, j, k), local(i, j, k));
        }
    }
}
#elif defined(AMREX_USE_SYCL)
/**
 * \brief SYCL overload of addLocalToGlobal. SYCL has no built-in thread indices,
 * so they are obtained from the Gpu::Handler passed to the kernel by amrex::launch.
 * \param bx : Box defining the index space of the local buffer
 * \param global : The global array
 * \param local : The local array
 * \param handler : The Gpu::Handler of the calling kernel
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void addLocalToGlobal (const amrex::Box& bx,
                       const amrex::Array4<amrex::Real>& global,
                       const amrex::Array4<amrex::Real>& local,
                       amrex::Gpu::Handler const& handler) noexcept
{
    using namespace amrex::literals;

    // Local stand-ins for the CUDA/HIP built-in thread indices, so that the
    // body below is identical to the CUDA/HIP overload
    const amrex::dim3 threadIdx{unsigned(handler.threadIdx())};
    const amrex::dim3 blockDim {unsigned(handler.blockDim())};

    const auto lo  = amrex::lbound(bx);
    const auto len = amrex::length(bx);
    for (int icell = threadIdx.x; icell < bx.numPts(); icell += blockDim.x)
    {
        int k =  icell / (len.x*len.y);
        int j = (icell - k*(len.x*len.y)) /   len.x;
        int i = (icell - k*(len.x*len.y)) - j*len.x;
        i += lo.x;
        j += lo.y;
        k += lo.z;
        if (amrex::Math::abs(local(i, j, k)) > 0.0_rt) {
            amrex::Gpu::Atomic::AddNoRet( &global(i, j, k), local(i, j, k));
        }
    }
}
#endif

#if (defined(AMREX_USE_HIP) || defined(AMREX_USE_CUDA)) && \
    !(defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE))
/**
 * \brief Implementation of doSharedDeposition, for a given choice of the use of shared
 *        memory: launches one thread block per bin, which deposits the particles of the bin
 *        into shared memory arrays, then adds the shared memory arrays to the global arrays.
 *
 * \tparam fused  if true, deposit into all the arrays in a single pass, with one shared memory
 *                array per global array; otherwise, deposit into them one at a time using a
 *                single shared memory array, which requires less shared memory but deposits
 *                each particle N times.
 * \tparam N      number of arrays to deposit into
 * \tparam DepositParticle  type of deposit_particle, see doSharedDeposition
 * \tparam Bins   type of the bins (amrex::DenseBins)
 * \param deposit_particle  functor that deposits one particle, see doSharedDeposition
 * \param arrays            the global arrays to deposit into
 * \param types             index types of the shared memory arrays
 * \param a_bins            bins used for particle sorting
 * \param box               the current box
 * \param threads_per_block number of threads to use per block in shared deposition
 * \param bin_size          tileSize to use for shared current deposition operations
 * \param ngrow             number of cells by which the tiles are grown for the shared memory
 *                          arrays
 * \param npts              number of points of the largest shared memory array, for the
 *                          unfused version
 * \param shared_mem_bytes  size of shared memory per block
 */
template <bool fused, int N, typename DepositParticle, typename Bins>
void doSharedDepositionImpl (const DepositParticle& deposit_particle,
                             const amrex::GpuArray<amrex::Array4<amrex::Real>, N>& arrays,
                             const amrex::GpuArray<amrex::IntVect, N>& types,
                             const Bins& a_bins,
                             const amrex::Box& box,
                             const int threads_per_block,
                             const amrex::IntVect bin_size,
                             const int ngrow,
                             const amrex::Long npts,
                             const std::size_t shared_mem_bytes)
{
    using namespace amrex::literals;

    auto permutation = a_bins.permutationPtr();
    const int nblocks = a_bins.numBins();
    const auto offsets_ptr = a_bins.offsetsPtr();

    // Launch one thread-block per bin
    amrex::launch(
            nblocks, threads_per_block, shared_mem_bytes, amrex::Gpu::gpuStream(),
            [=] AMREX_GPU_DEVICE () noexcept {
        const int bin_id = blockIdx.x;
        const unsigned int bin_start = offsets_ptr[bin_id];
        const unsigned int bin_stop = offsets_ptr[bin_id+1];

        if (bin_start == bin_stop) { return; /*this bin has no particles*/ }

        // These boxes define the index space for the shared memory arrays.
        // Tile of this bin (the bins are numbered as by amrex::getTileIndex)
        amrex::Box shared_memory_box = amrex::getTileBoxFromIndex(bin_id, box, bin_size);
        shared_memory_box.grow(ngrow);
        amrex::GpuArray<amrex::Box, N> tbox;
        for (int n = 0; n < N; ++n) {
            tbox[n] = amrex::convert(shared_memory_box, types[n]);
        }

        amrex::Gpu::SharedMemory<amrex::Real> gsm;
        amrex::Real* const shared_memory_pointer = gsm.dataPtr();

        // Note: not `if constexpr`, since nvcc does not allow an extended __device__ lambda
        // to first-capture variables in a constexpr-if context. `fused` is a template
        // parameter, so the branch is still resolved at compile time.
        if (fused) {
            // Deposit into one shared memory array per global array, then add them to the
            // global arrays
            amrex::GpuArray<amrex::Array4<amrex::Real>, N> shared_memory_arrays;
            int nshared = 0;
            for (int n = 0; n < N; ++n) {
                shared_memory_arrays[n] = amrex::Array4<amrex::Real>(
                    shared_memory_pointer + nshared,
                    amrex::begin(tbox[n]), amrex::end(tbox[n]), 1);
                nshared += static_cast<int>(tbox[n].numPts());
            }
            for (int i = threadIdx.x; i < nshared; i += blockDim.x) {
                shared_memory_pointer[i] = 0.0_rt;
            }
            __syncthreads();
            // Deposit current into shared memory
            // Each thread processes a different set of particles; runs over all particles within this bin
            for (unsigned int ip_orig = bin_start+threadIdx.x; ip_orig<bin_stop;
                 ip_orig += blockDim.x)
            {
                const unsigned int ip = permutation[ip_orig];
                deposit_particle.template deposit<(1 << N) - 1>(ip, shared_memory_arrays);
            }
            __syncthreads();
            // Add current from shared memory into the current stored in global memory
            // Operates on all components of J at the same time
            // Each thread runs over a different set of cells
            for (int n = 0; n < N; ++n) {
                addLocalToGlobal(tbox[n], arrays[n], shared_memory_arrays[n]);
            }
        } else {
            // Deposit into one array at a time: deposit into the shared memory array, then
            // add the shared memory array to the global array
            amrex::constexpr_for<0, N>([&] (auto n) {
                amrex::Array4<amrex::Real> const shared_memory_array(shared_memory_pointer,
                    amrex::begin(tbox[n]), amrex::end(tbox[n]), 1);
                amrex::GpuArray<amrex::Array4<amrex::Real>, N> shared_memory_arrays;
                for (int m = 0; m < N; ++m) { shared_memory_arrays[m] = shared_memory_array; }
                for (int i = threadIdx.x; i < npts; i += blockDim.x) {
                    shared_memory_pointer[i] = 0.0_rt;
                }
                __syncthreads();
                // Deposit current into shared memory
                // Each thread processes a different set of particles; runs over all particles within this bin
                for (unsigned int ip_orig = bin_start+threadIdx.x; ip_orig<bin_stop;
                     ip_orig += blockDim.x)
                {
                    const unsigned int ip = permutation[ip_orig];
                    deposit_particle.template deposit<(1 << decltype(n)::value)>(
                        ip, shared_memory_arrays);
                }
                __syncthreads();
                // Add current from shared memory into the current stored in global memory
                // Each thread runs over a different set of cells
                addLocalToGlobal(tbox[n], arrays[n], shared_memory_array);
                __syncthreads();
            });
        }
    });
}

/**
 * \brief Deposition using shared memory arrays. Particles are binned into tiles of bin_size
 *        cells, and each tile is processed by one GPU thread block, which accumulates the
 *        deposited quantities in shared memory before adding them to the global arrays.
 *        Only available for CUDA and HIP.
 *
 * The deposition of each particle is done by deposit_particle, with a member function
 * template deposit, templated on a bitmask of the arrays to deposit into (bit n for array n),
 * that takes the index of the particle and an amrex::GpuArray of N Array4. The arrays that
 * are not in the bitmask must not be accessed. The deposition is done in one pass if the
 * shared memory arrays for all the arrays fit in shared memory, otherwise one array at a time.
 *
 * \tparam N      number of arrays to deposit into
 * \tparam DepositParticle  type of deposit_particle
 * \tparam Bins   type of the bins (amrex::DenseBins)
 * \param deposit_particle  functor that deposits one particle
 * \param arrays            the global arrays to deposit into
 * \param types             index types of the shared memory arrays
 * \param ngrow             number of cells by which the tiles are grown for the shared memory
 *                          arrays, so that they contain the deposition stencils of the particles
 * \param a_bins            bins used for particle sorting
 * \param box               the current box
 * \param a_tbox_max_size   the maximum size of a tilebox
 * \param threads_per_block number of threads to use per block in shared deposition
 * \param bin_size          tileSize to use for shared current deposition operations
 */
template <int N, typename DepositParticle, typename Bins>
void doSharedDeposition (const DepositParticle& deposit_particle,
                         const amrex::GpuArray<amrex::Array4<amrex::Real>, N>& arrays,
                         const amrex::GpuArray<amrex::IntVect, N>& types,
                         const int ngrow,
                         const Bins& a_bins,
                         const amrex::Box& box,
                         const amrex::IntVect& a_tbox_max_size,
                         const int threads_per_block,
                         const amrex::IntVect bin_size)
{
    amrex::Box sample_tbox(amrex::IntVect(AMREX_D_DECL(0,0,0)), a_tbox_max_size - 1);
    sample_tbox.grow(ngrow);
    amrex::Long npts = 0;
    amrex::Long npts_fused = 0;
    for (int n = 0; n < N; ++n) {
        const amrex::Long np = amrex::convert(sample_tbox, types[n]).numPts();
        npts = amrex::max(npts, np);
        npts_fused += np;
    }

    const std::size_t max_shared_mem_bytes = amrex::Gpu::Device::sharedMemPerBlock();
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(npts*sizeof(amrex::Real) <= max_shared_mem_bytes,
                                     "Tile size too big for GPU shared memory current deposition");

    // Deposit into all the arrays in a single pass if their shared memory arrays fit in
    // shared memory
    const bool fused = (npts_fused*sizeof(amrex::Real) <= max_shared_mem_bytes);
    const std::size_t shared_mem_bytes = (fused ? npts_fused : npts)*sizeof(amrex::Real);
    if (fused) {
        doSharedDepositionImpl<true, N>(deposit_particle, arrays, types, a_bins, box,
            threads_per_block, bin_size, ngrow, npts, shared_mem_bytes);
    } else {
        doSharedDepositionImpl<false, N>(deposit_particle, arrays, types, a_bins, box,
            threads_per_block, bin_size, ngrow, npts, shared_mem_bytes);
    }
}
#endif

#if (defined(AMREX_USE_HIP) || defined(AMREX_USE_CUDA) || defined(AMREX_USE_SYCL)) && \
    !(defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE))
template <int depos_order>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void depositComponent (const GetParticlePosition<PIdx>& GetPosition,
                       const amrex::ParticleReal * const wp,
                       const amrex::ParticleReal * const uxp,
                       const amrex::ParticleReal * const uyp,
                       const amrex::ParticleReal * const uzp,
                       const int* ion_lev,
                       amrex::Array4<amrex::Real> const& j_buff,
                       amrex::IntVect const j_type,
                       const amrex::Real relative_time,
                       const amrex::XDim3 dinv,
                       const amrex::XDim3 xyzmin,
                       const amrex::Dim3 lo,
                       const amrex::Real q,
                       const int n_rz_azimuthal_modes,
                       const unsigned int ip,
                       const int zdir, const int NODE, const int CELL, const int dir)
{
    using namespace amrex::literals;

#if !defined(WARPX_DIM_RZ)
    amrex::ignore_unused(n_rz_azimuthal_modes);
#endif

    // Whether ion_lev is a null pointer (do_ionization=0) or a real pointer
    // (do_ionization=1)
    const bool do_ionization = ion_lev;

    const amrex::Real invvol = dinv.x*dinv.y*dinv.z;

    const amrex::Real inv_c2 = PhysConst::inv_c2;

    // --- Get particle quantities
    const amrex::Real gaminv = 1.0_rt/std::sqrt(1.0_rt + uxp[ip]*uxp[ip]*inv_c2
                                                + uyp[ip]*uyp[ip]*inv_c2
                                                + uzp[ip]*uzp[ip]*inv_c2);
    amrex::Real wq  = q*wp[ip];
    if (do_ionization){
        wq *= ion_lev[ip];
    }

    amrex::ParticleReal xp, yp, zp;
    GetPosition(ip, xp, yp, zp);

    const amrex::Real vx = uxp[ip]*gaminv;
    const amrex::Real vy = uyp[ip]*gaminv;
    const amrex::Real vz = uzp[ip]*gaminv;
    // pcurrent is the particle current in the deposited direction
#if defined(WARPX_DIM_RZ)
    // In RZ, wqx is actually wqr, and wqy is wqtheta
    // Convert to cylindrical at the mid point
    const amrex::Real xpmid = xp + relative_time*vx;
    const amrex::Real ypmid = yp + relative_time*vy;
    const amrex::Real rpmid = std::sqrt(xpmid*xpmid + ypmid*ypmid);
    amrex::Real costheta;
    amrex::Real sintheta;
    if (rpmid > 0._rt) {
        costheta = xpmid/rpmid;
        sintheta = ypmid/rpmid;
    } else {
        costheta = 1._rt;
        sintheta = 0._rt;
    }
    const Complex xy0 = Complex{costheta, sintheta};
    const amrex::Real wqx = wq*invvol*(+vx*costheta + vy*sintheta);
    const amrex::Real wqy = wq*invvol*(-vx*sintheta + vy*costheta);
#else
    const amrex::Real wqx = wq*invvol*vx;
    const amrex::Real wqy = wq*invvol*vy;
#endif
    const amrex::Real wqz = wq*invvol*vz;

    amrex::Real pcurrent = 0.0;
    if (dir == 0) {
        pcurrent = wqx;
    } else if (dir == 1) {
        pcurrent = wqy;
    } else if (dir == 2) {
        pcurrent = wqz;
    }

    // --- Compute shape factors
    Compute_shape_factor< depos_order > const compute_shape_factor;
#if defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ) || defined(WARPX_DIM_3D)

    // x direction
    // Get particle position after 1/2 push back in position
#if defined(WARPX_DIM_RZ)
    // Keep these double to avoid bug in single precision
    const double xmid = (rpmid - xyzmin.x)*dinv.x;
#else
    const double xmid = ((xp - xyzmin.x) + relative_time*vx)*dinv.x;
#endif
    // j_j[xyz] leftmost grid point in x that the particle touches for the centering of each current
    // sx_j[xyz] shape factor along x for the centering of each current
    // There are only two possible centerings, node or cell centered, so at most only two shape factor
    // arrays will be needed.
    // Keep these double to avoid bug in single precision
    double sx_node[depos_order + 1] = {0.};
    double sx_cell[depos_order + 1] = {0.};
    int j_node = 0;
    int j_cell = 0;
    if (j_type[0] == NODE) {
        j_node = compute_shape_factor(sx_node, xmid);
    }
    if (j_type[0] == CELL) {
        j_cell = compute_shape_factor(sx_cell, xmid - 0.5);
    }

    amrex::Real sx_j[depos_order + 1] = {0._rt};
    for (int ix=0; ix<=depos_order; ix++)
    {
        sx_j[ix] = ((j_type[0] == NODE) ? amrex::Real(sx_node[ix]) : amrex::Real(sx_cell[ix]));
    }

    int const j_j = ((j_type[0] == NODE) ? j_node : j_cell);
#endif //AMREX_SPACEDIM >= 2

#if defined(WARPX_DIM_3D)
    // y direction
    // Keep these double to avoid bug in single precision
    const double ymid = ((yp - xyzmin.y) + relative_time*vy)*dinv.y;
    double sy_node[depos_order + 1] = {0.};
    double sy_cell[depos_order + 1] = {0.};
    int k_node = 0;
    int k_cell = 0;
    if (j_type[1] == NODE) {
        k_node = compute_shape_factor(sy_node, ymid);
    }
    if (j_type[1] == CELL) {
        k_cell = compute_shape_factor(sy_cell, ymid - 0.5);
    }
    amrex::Real sy_j[depos_order + 1] = {0._rt};
    for (int iy=0; iy<=depos_order; iy++)
    {
        sy_j[iy] = ((j_type[1] == NODE) ? amrex::Real(sy_node[iy]) : amrex::Real(sy_cell[iy]));
    }
    int const k_j = ((j_type[1] == NODE) ? k_node : k_cell);
#endif

    // z direction
    // Keep these double to avoid bug in single precision
    const double zmid = ((zp - xyzmin.z) + relative_time*vz)*dinv.z;
    double sz_node[depos_order + 1] = {0.};
    double sz_cell[depos_order + 1] = {0.};
    int l_node = 0;
    int l_cell = 0;
    if (j_type[zdir] == NODE) {
        l_node = compute_shape_factor(sz_node, zmid);
    }
    if (j_type[zdir] == CELL) {
        l_cell = compute_shape_factor(sz_cell, zmid - 0.5);
    }
    amrex::Real sz_j[depos_order + 1] = {0._rt};
    for (int iz=0; iz<=depos_order; iz++)
    {
        sz_j[iz] = ((j_type[zdir] == NODE) ? amrex::Real(sz_node[iz]) : amrex::Real(sz_cell[iz]));
    }
    int const l_j = ((j_type[zdir] == NODE) ? l_node : l_cell);

    // Deposit current into j_buff (shared/local memory buffer)
#if defined(WARPX_DIM_1D_Z)
    for (int iz=0; iz<=depos_order; iz++){
        addToSharedBuffer(
                          &j_buff(lo.x+l_j+iz, 0, 0, 0),
                          sz_j[iz]*pcurrent);
    }
#endif
#if defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
    for (int iz=0; iz<=depos_order; iz++){
        for (int ix=0; ix<=depos_order; ix++){
            addToSharedBuffer(
                              &j_buff(lo.x+j_j+ix, lo.y+l_j+iz, 0, 0),
                              sx_j[ix]*sz_j[iz]*pcurrent);
#if defined(WARPX_DIM_RZ)
            Complex xy = xy0; // Note that xy is equal to e^{i m theta}
            for (int imode=1 ; imode < n_rz_azimuthal_modes ; imode++) {
                // The factor 2 on the weighting comes from the normalization of the modes
                addToSharedBuffer( &j_buff(lo.x+j_j+ix, lo.y+l_j+iz, 0, 2*imode-1), 2._rt*sx_j[ix]*sz_j[iz]*wqx*xy.real());
                addToSharedBuffer( &j_buff(lo.x+j_j+ix, lo.y+l_j+iz, 0, 2*imode  ), 2._rt*sx_j[ix]*sz_j[iz]*wqx*xy.imag());
                xy = xy*xy0;
            }
#endif
        }
    }
#elif defined(WARPX_DIM_3D)
    for (int iz=0; iz<=depos_order; iz++){
        for (int iy=0; iy<=depos_order; iy++){
            for (int ix=0; ix<=depos_order; ix++){
                addToSharedBuffer(
                                  &j_buff(lo.x+j_j+ix, lo.y+k_j+iy, lo.z+l_j+iz),
                                  sx_j[ix]*sy_j[iy]*sz_j[iz]*pcurrent);
            }
        }
    }
#endif
}
#endif

#endif // WARPX_SHAREDDEPOSITIONUTILS_H_
