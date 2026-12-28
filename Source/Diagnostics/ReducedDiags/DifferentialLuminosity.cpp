/* Copyright 2023 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Arianna Formenti, Yinjian Zhao
 * License: BSD-3-Clause-LBNL
 */
#include "DifferentialLuminosity.H"

#include "Diagnostics/ReducedDiags/ReducedDiags.H"
#include "Particles/Collision/BinaryCollision/ParticleShufflers.H"
#include "Particles/MultiParticleContainer.H"
#include "Particles/Pusher/GetAndSetPosition.H"
#include "Particles/SpeciesPhysicalProperties.H"
#include "Particles/WarpXParticleContainer.H"
#include "Utils/ParticleUtils.H"
#include "Utils/Parser/ParserUtils.H"
#include "Utils/WarpXConst.H"
#include "Utils/TextMsg.H"
#include "WarpX.H"

#include <AMReX_Algorithm.H>
#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Dim3.H>
#include <AMReX_Extension.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_FabArray.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IndexType.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>
#include <AMReX_PODVector.H>
#include <AMReX_ParIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_ParticleReduce.H>
#include <AMReX_Particles.H>
#include <AMReX_Print.H>
#include <AMReX_REAL.H>
#include <AMReX_Reduce.H>
#include <AMReX_Tuple.H>
#include <AMReX_Vector.H>

#include <ablastr/profiler/ProfilerWrapper.H>
#include <ablastr/warn_manager/WarnManager.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <vector>


DifferentialLuminosity::DifferentialLuminosity (const std::string& rd_name)
: ReducedDiags{rd_name}
{
    using namespace amrex::literals;

    // read colliding species names - must be 2
    const amrex::ParmParse pp_rd_name(m_rd_name);
    pp_rd_name.getarr("species", m_beam_name);

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_beam_name.size() == 2u,
        "DifferentialLuminosity diagnostics must involve exactly two species");

    // RZ coordinate is not supported
#if (defined WARPX_DIM_RZ) || (defined WARPX_DIM_RCYLINDER) || (defined WARPX_DIM_RSPHERE)
    WARPX_ABORT_WITH_MESSAGE(
        "DifferentialLuminosity diagnostics do not work in cylindrical and spherical geometry.");
#endif

    // read bin parameters
    int bin_num = 0;
    amrex::Real bin_max = 0.0_rt, bin_min = 0.0_rt;
    utils::parser::getWithParser(pp_rd_name, "bin_number", bin_num);
    utils::parser::getWithParser(pp_rd_name, "bin_max",    bin_max);
    utils::parser::getWithParser(pp_rd_name, "bin_min",    bin_min);
    m_bin_num = bin_num;
    m_bin_max = bin_max;
    m_bin_min = bin_min;
    m_bin_size = (bin_max - bin_min) / bin_num;

    // resize and zero-out data array.
    // The last entry is the total luminosity accumulated without binning.
    m_data.resize(m_bin_num+1,0.0_rt);
    d_data.resize(m_bin_num+1,0.0_rt);

    if (amrex::ParallelDescriptor::IOProcessor())
    {
        if ( m_write_header )
        {
            // open file
            std::ofstream ofs;
            ofs.open(m_path + m_rd_name + "." + m_extension,
                std::ofstream::out | std::ofstream::app);
            // write header row
            int off = 0;
            ofs << "#";
            ofs << "[" << off++ << "]step()";
            ofs << m_sep;
            ofs << "[" << off++ << "]time(s)";
            for (int i = 0; i < m_bin_num; ++i)
            {
                ofs << m_sep;
                ofs << "[" << off++ << "]";
                const amrex::Real b = m_bin_min + m_bin_size*(amrex::Real(i)+0.5_rt);
                ofs << "bin" << 1+i << "=" << b << "(eV)";
            }
            ofs << m_sep;
            ofs << "[" << off++ << "]";
#if (defined WARPX_DIM_3D)
            ofs << "total_luminosity(m^-2)";
#elif (defined WARPX_DIM_XZ)
            ofs << "total_luminosity(m^-1)";
#else
            ofs << "total_luminosity()";
#endif
            ofs << "\n";
            // close file
            ofs.close();
        }
    }
}

void DifferentialLuminosity::ComputeDiags (int step)
{
#if (defined WARPX_DIM_RZ) || (defined WARPX_DIM_RCYLINDER) || (defined WARPX_DIM_RSPHERE)
    amrex::ignore_unused(step);
#else
    ABLASTR_PROFILE("DifferentialLuminosity::ComputeDiags");

    using namespace amrex;
    using ParticleTileType = WarpXParticleContainer::ParticleTileType;
    using ParticleTileDataType = ParticleTileType::ParticleTileDataType;
    using ParticleBins = amrex::DenseBins<ParticleTileDataType>;
    using index_type = ParticleBins::index_type;

    // Since this diagnostic *accumulates* the luminosity in the
    // array d_data, we add contributions at *each timestep*, but
    // we only write the data to file at intervals specified by the user.
    constexpr Real c2 = PhysConst::c2;
    const Real c_over_qe = PhysConst::c/PhysConst::q_e;

    // get a reference to WarpX instance
    auto& warpx = WarpX::GetInstance();

    // declare local variables
    auto const num_bins = m_bin_num;
    Real const bin_min  = m_bin_min;
    Real const bin_size = m_bin_size;

    // get MultiParticleContainer class object
    const MultiParticleContainer& mypc = warpx.GetPartContainer();

    auto& species_1 = mypc.GetParticleContainerFromName(m_beam_name[0]);
    auto& species_2 = mypc.GetParticleContainerFromName(m_beam_name[1]);

    const ParticleReal m1 = species_1.getMass();
    const ParticleReal m2 = species_2.getMass();

    amrex::Real* const AMREX_RESTRICT dptr_data = d_data.dataPtr();

    int const nlevs = std::max(0, species_1.finestLevel()+1); // species_1 ?
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (int lev = 0; lev < nlevs; ++lev) {
        // get cell volume and timestep at current level
        Geometry const & geom = warpx.Geom(lev);
        const Real dV = AMREX_D_TERM(geom.CellSize(0), *geom.CellSize(1), *geom.CellSize(2));
        const Real dt = warpx.getdt(lev);

        for (amrex::MFIter mfi = species_1.MakeMFIter(lev); mfi.isValid(); ++mfi){

            ParticleTileType& ptile_1 = species_1.ParticlesAt(lev, mfi);
            ParticleTileType& ptile_2 = species_2.ParticlesAt(lev, mfi);

            ParticleBins bins_1 = ParticleUtils::findParticlesInEachCell( geom, mfi, ptile_1 );
            ParticleBins bins_2 = ParticleUtils::findParticlesInEachCell( geom, mfi, ptile_2 );

            // Species 1
            const auto soa_1 = ptile_1.getParticleTileData();
            index_type* AMREX_RESTRICT indices_1 = bins_1.permutationPtr();
            index_type const* AMREX_RESTRICT cell_offsets_1 = bins_1.offsetsPtr();

            // Particle data in the tile/box
            amrex::ParticleReal * const AMREX_RESTRICT w1  = soa_1.m_rdata[PIdx::w];
            amrex::ParticleReal * const AMREX_RESTRICT u1x = soa_1.m_rdata[PIdx::ux];
            amrex::ParticleReal * const AMREX_RESTRICT u1y = soa_1.m_rdata[PIdx::uy]; // v*gamma=p/m
            amrex::ParticleReal * const AMREX_RESTRICT u1z = soa_1.m_rdata[PIdx::uz];
            bool const species1_is_photon = species_1.AmIA<PhysicalSpecies::photon>();

            // Species 2
            const auto soa_2 = ptile_2.getParticleTileData();
            index_type* AMREX_RESTRICT indices_2 = bins_2.permutationPtr();
            index_type const* AMREX_RESTRICT cell_offsets_2 = bins_2.offsetsPtr();

            amrex::ParticleReal * const AMREX_RESTRICT w2  = soa_2.m_rdata[PIdx::w];
            amrex::ParticleReal * const AMREX_RESTRICT u2x = soa_2.m_rdata[PIdx::ux];
            amrex::ParticleReal * const AMREX_RESTRICT u2y = soa_2.m_rdata[PIdx::uy];
            amrex::ParticleReal * const AMREX_RESTRICT u2z = soa_2.m_rdata[PIdx::uz];
            bool const species2_is_photon = species_2.AmIA<PhysicalSpecies::photon>();

            // Extract low-level data
            auto const n_cells = static_cast<int>(bins_1.numBins());

            IndependentPairHelper<index_type> indep_pairs(n_cells, cell_offsets_1, cell_offsets_2);
            indep_pairs.shuffle(indices_1, indices_2);

            const int n_independent_pairs = indep_pairs.numIndependentPairs();
            const index_type*  AMREX_RESTRICT p_coll_offsets = indep_pairs.collisionOffsetsPtr();

            // Loop over independent pairs
            // This uses the Takizuka and Abe pairing algorithm
            // (https://doi.org/10.1016/0021-9991(77)90099-7)
            // to estimate the number of collisions in each cell.
            // Instead of evaluating the number of collisions for every `NI1*NI2`
            // pair of macroparticles, it samples max(NI1,NI2) pairs
            // and scales the resulting number by multiplying by min(NI1,NI2).
            // The parallelization strategy follows: https://dl.acm.org/doi/10.1145/3732775.3733578
            // amrex::For: iterations accumulate into shared luminosity bins;
            // in serial (non-OpenMP) builds HostDevice::Atomic::Add is a plain
            // +=, which is unsafe under the SIMD pragma of ParallelFor
            // (see issue #7097)
            amrex::For( n_independent_pairs, [=] AMREX_GPU_DEVICE (int i_coll) noexcept
            {
                // to avoid type mismatch errors
                auto ui_coll = (index_type)i_coll;

                // Use a bisection algorithm to find the index of the cell in which this pair is located
                const int i_cell = amrex::bisect( p_coll_offsets, 0, n_cells, ui_coll );

                // The particles from species1 that are in the cell `i_cell` are
                // given by the `indices_1[cell_start_1:cell_stop_1]`
                index_type const cell_start_1 = cell_offsets_1[i_cell];
                index_type const cell_stop_1  = cell_offsets_1[i_cell+1];

                // Same for species 2
                index_type const cell_start_2 = cell_offsets_2[i_cell];
                index_type const cell_stop_2  = cell_offsets_2[i_cell+1];

                const index_type NI1 = cell_stop_1 - cell_start_1;
                const index_type NI2 = cell_stop_2 - cell_start_2;
                const index_type max_N = amrex::max(NI1,NI2);
                const index_type min_N = amrex::min(NI1,NI2);

                // collision number of the cell
                const index_type coll_idx = ui_coll - p_coll_offsets[i_cell];
                index_type i_1 = cell_start_1 + coll_idx;
                index_type i_2 = cell_start_2 + coll_idx;

                // we will start from collision number = coll_idx and then add
                // stride (smaller set size) until we do all collisions (larger set size)
                Real total_luminosity = 0.0_rt;
                for (index_type k = coll_idx; k < max_N; k += min_N)
                {
                    index_type const j_1 = indices_1[i_1];
                    index_type const j_2 = indices_2[i_2];

                    Real p1t=0, p1x=0, p1y=0, p1z=0; // components of 4-momentum of particle 1
                    Real const u1_sq =  u1x[j_1]*u1x[j_1] + u1y[j_1]*u1y[j_1] + u1z[j_1]*u1z[j_1];
                    if (species1_is_photon) {
                        // photon case (momentum is normalized by m_e in WarpX)
                        p1t = PhysConst::m_e*std::sqrt( u1_sq );
                        p1x = PhysConst::m_e*u1x[j_1];
                        p1y = PhysConst::m_e*u1y[j_1];
                        p1z = PhysConst::m_e*u1z[j_1];
                    } else {
                        p1t = m1*std::sqrt( c2 + u1_sq );
                        p1x = m1*u1x[j_1];
                        p1y = m1*u1y[j_1];
                        p1z = m1*u1z[j_1];
                    }

                    Real p2t=0, p2x=0, p2y=0, p2z=0; // components of 4-momentum of particle 2
                    Real const u2_sq =  u2x[j_2]*u2x[j_2] + u2y[j_2]*u2y[j_2] + u2z[j_2]*u2z[j_2];
                    if (species2_is_photon) {
                        // photon case (momentum is normalized by m_e in WarpX)
                        p2t = PhysConst::m_e*std::sqrt(u2_sq);
                        p2x = PhysConst::m_e*u2x[j_2];
                        p2y = PhysConst::m_e*u2y[j_2];
                        p2z = PhysConst::m_e*u2z[j_2];
                    } else {
                        p2t = m2*std::sqrt( c2 + u2_sq );
                        p2x = m2*u2x[j_2];
                        p2y = m2*u2y[j_2];
                        p2z = m2*u2z[j_2];
                    }

                    Real const inv_p1t = 1.0_rt/p1t;
                    Real const inv_p2t = 1.0_rt/p2t;

                    Real const beta1_sq = (p1x*p1x + p1y*p1y + p1z*p1z) * inv_p1t*inv_p1t;
                    Real const beta2_sq = (p2x*p2x + p2y*p2y + p2z*p2z) * inv_p2t*inv_p2t;
                    Real const beta1_dot_beta2 = (p1x*p2x + p1y*p2y + p1z*p2z) * inv_p1t*inv_p2t;

                    // Here we use the fact that:
                    // (v1 - v2)^2 = v1^2 + v2^2 - 2 v1.v2
                    // and (v1 x v2)^2 = v1^2 v2^2 - (v1.v2)^2
                    // we also use beta=v/c instead of v

                    Real const radicand = beta1_sq + beta2_sq - 2*beta1_dot_beta2 - beta1_sq*beta2_sq + beta1_dot_beta2*beta1_dot_beta2;
                    // Scale the number of collisions by multiplying by `min_N` to reflect
                    // the fact that we only sampled `max_N` pairs instead of `NI1*NI2`
                    Real const luminosity = PhysConst::c * std::sqrt(amrex::max(radicand, 0.0_rt)) * min_N * w1[j_1] * w2[j_2] / dV * dt;

                    total_luminosity += luminosity;

                    // center of mass energy in eV
                    Real const E_com = c_over_qe * std::sqrt(m1*m1*c2 + m2*m2*c2 + 2*(p1t*p2t - p1x*p2x - p1y*p2y - p1z*p2z));

                    // determine particle bin
                    int const bin = int(Math::floor((E_com-bin_min)/bin_size));

                    if ( bin>=0 && bin<num_bins ) {
                        Real const dL_dEcom = luminosity / bin_size; // m^-2 eV^-1

                        amrex::HostDevice::Atomic::Add(&dptr_data[bin], dL_dEcom);
                    }

                    if (max_N == NI1) {
                        i_1 += min_N;
                    }
                    if (max_N == NI2) {
                        i_2 += min_N;
                    }
                } // k
                amrex::HostDevice::Atomic::Add(&dptr_data[num_bins], total_luminosity);
            }); // independent pairs

            // bins_1, bins_2 and indep_pairs go out of scope (and their device
            // buffers may be reused by the next box, on a different GPU stream)
            // before the amrex::For above is guaranteed to have finished reading them
            amrex::Gpu::streamSynchronize();
        } // boxes
    } // levels

    // Only write to file at intervals specified by the user.
    // At these intervals, the data needs to ready on the CPU,
    // so we copy it from the GPU to the CPU and reduce across MPI ranks.
    if (m_intervals.contains(step+1)) {
        // blocking copy from device to host
        amrex::Gpu::copy(amrex::Gpu::deviceToHost,
            d_data.begin(), d_data.end(), m_data.begin());

        // reduced sum over mpi ranks
        ParallelDescriptor::ReduceRealSum
            (m_data.data(), static_cast<int>(m_data.size()), ParallelDescriptor::IOProcessorNumber());
    }

#endif // not RZ

}
