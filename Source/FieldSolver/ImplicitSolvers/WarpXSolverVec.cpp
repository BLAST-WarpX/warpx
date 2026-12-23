/* Copyright 2024 Justin Angus
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "FieldSolver/ImplicitSolvers/WarpXSolverVec.H"
#include "WarpX.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuControl.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <memory>

using warpx::fields::FieldType;
std::unique_ptr<WarpXSolverDOF> WarpXSolverVec::m_dofs = nullptr;

WarpXSolverVec::~WarpXSolverVec ()
{
    for (auto & lvl : m_array_vec)
    {
        for (int i =0; i<3; ++i)
        {
            delete lvl[i];
        }
    }
}

void WarpXSolverVec::Define ( WarpX*  a_WarpX,
                         const std::string&  a_vector_type_name,
                         const std::string&  a_scalar_type_name )
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        !IsDefined(),
        "WarpXSolverVec::Define() called on already defined WarpXSolverVec");

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        a_WarpX != nullptr,
        "WarpXSolverVec::Define() called with a nullptr WarpX instance");

    m_WarpX = a_WarpX;

    m_num_amr_levels = 1;

    m_vector_type_name = a_vector_type_name;
    m_scalar_type_name = a_scalar_type_name;

    if (m_vector_type_name=="Efield_fp") {
        m_array_type = FieldType::Efield_fp;
    }
    else if (m_vector_type_name=="Bfield_fp") {
        m_array_type = FieldType::Bfield_fp;
    }
    else if (m_vector_type_name=="vector_potential_fp_nodal") {
        m_array_type = FieldType::vector_potential_fp_nodal;
    }
    else if (m_vector_type_name!="none") {
        WARPX_ABORT_WITH_MESSAGE(a_vector_type_name+" "
                    +"is not a valid option for array type used in Definining "
                    +"a WarpXSolverVec. Valid array types are: Efield_fp, Bfield_fp, "
                    +"and vector_potential_fp_nodal");
    }

    if (m_scalar_type_name=="phi_fp") {
        m_scalar_type = FieldType::phi_fp;
    }
    else if (m_scalar_type_name!="none") {
        WARPX_ABORT_WITH_MESSAGE(a_scalar_type_name+" "
                    +"is not a valid option for scalar type used in Definining "
                    +"a WarpXSolverVec. Valid scalar types are: phi_fp");
    }

    m_array_vec.resize(m_num_amr_levels);
    m_scalar_vec.resize(m_num_amr_levels);

    // Define the 3D vector field data container
    if (m_array_type != FieldType::None) {
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            isFieldArray(m_array_type),
            "WarpXSolverVec::Define() called with array_type not an array field");
        for (int lev = 0; lev < m_num_amr_levels; ++lev) {
            const ablastr::fields::VectorField this_array = m_WarpX->m_fields.get_alldirs(m_vector_type_name, lev);
            for (int n = 0; n < 3; n++) {
                m_array_vec[lev][n] = new amrex::MultiFab( this_array[n]->boxArray(),
                                                           this_array[n]->DistributionMap(),
                                                           this_array[n]->nComp(),
                                                           amrex::IntVect::TheZeroVector() );
            }
        }
    }

    // Define the scalar data container
    if (m_scalar_type != FieldType::None) {
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            !isFieldArray(m_scalar_type),
            "WarpXSolverVec::Define() called with scalar_type not a scalar field ");
        for (int lev = 0; lev < m_num_amr_levels; ++lev) {
            const amrex::MultiFab* this_mf = m_WarpX->m_fields.get(m_scalar_type_name,lev);
            m_scalar_vec[lev] = new amrex::MultiFab( this_mf->boxArray(),
                                                     this_mf->DistributionMap(),
                                                     this_mf->nComp(),
                                                     amrex::IntVect::TheZeroVector() );
        }
    }

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_array_type != FieldType::None ||
        m_scalar_type != FieldType::None,
        "WarpXSolverVec cannot be defined with both array and scalar vecs FieldType::None");
    if (m_dofs == nullptr) {
        m_dofs = std::make_unique<WarpXSolverDOF>();
        m_dofs->Define(m_WarpX, m_num_amr_levels, m_vector_type_name, m_scalar_type_name);
        amrex::ExecOnFinalize([p=&m_dofs] () { p->reset(); });
    }

    m_is_defined = true;
}

void WarpXSolverVec::Copy ( warpx::fields::FieldType  a_array_type,
                            warpx::fields::FieldType  a_scalar_type,
                            bool allow_type_mismatch)
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        IsDefined(),
        "WarpXSolverVec::Copy() called on undefined WarpXSolverVec");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        (a_array_type==m_array_type &&
        a_scalar_type==m_scalar_type) || allow_type_mismatch,
        "WarpXSolverVec::Copy() called with vecs of different types");

    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            const ablastr::fields::VectorField this_array = m_WarpX->m_fields.get_alldirs(a_array_type, lev);
            for (int n = 0; n < 3; ++n) {
                amrex::MultiFab::Copy( *m_array_vec[lev][n], *this_array[n], 0, 0, m_ncomp,
                                       amrex::IntVect::TheZeroVector() );
            }
        }
        if (m_scalar_type != FieldType::None) {
            const amrex::MultiFab* this_mf = m_WarpX->m_fields.get(a_scalar_type,lev);
            amrex::MultiFab::Copy( *m_scalar_vec[lev], *this_mf, 0, 0, m_ncomp,
                                   amrex::IntVect::TheZeroVector() );
        }
    }
}

void WarpXSolverVec::copyFrom ( const amrex::Real* const a_arr)
{
    BL_PROFILE("WarpXSolverVec::copyFrom");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        IsDefined(),
        "WarpXSolverVec::CopyFrom() called on undefined WarpXSolverVec");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        (m_dofs != nullptr),
        "WarpXSolverVec::CopyFrom() DOF object is a nullptr");
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            for (int n = 0; n < 3; ++n) {
                auto ncomp = m_array_vec[lev][n]->nComp();
                for (amrex::MFIter mfi(*(m_dofs->m_array)[lev][n]); mfi.isValid(); ++mfi) {
                    auto bx = mfi.tilebox();
                    auto data_arr = m_array_vec[lev][n]->array(mfi);
                    auto dof_arr = m_dofs->m_array[lev][n]->const_array(mfi);
                    ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        for (int v = 0; v < ncomp; v++) {
                            const  int dof = dof_arr(i,j,k,2*v); // local
                            if (dof >= 0) {
                                data_arr(i,j,k,v) = a_arr[dof];
                            }
                        }
                    });
                }
                m_array_vec[lev][n]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
            }
        }
        if (m_scalar_type != FieldType::None) {
            auto ncomp = m_scalar_vec[lev]->nComp();
            for (amrex::MFIter mfi(*(m_dofs->m_scalar)[lev]); mfi.isValid(); ++mfi) {
                auto bx = mfi.tilebox();
                auto data_arr = m_scalar_vec[lev]->array(mfi);
                auto dof_arr = m_dofs->m_scalar[lev]->const_array(mfi);
                ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    for (int v = 0; v < ncomp; v++) {
                        const int dof = dof_arr(i,j,k,2*v); // local
                        if (dof >= 0) {
                            data_arr(i,j,k,v) = a_arr[dof];
                        }
                    }
                });
            }
            m_scalar_vec[lev]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
        }
    }
}

void WarpXSolverVec::copyTo ( amrex::Real* const a_arr) const
{
    BL_PROFILE("WarpXSolverVec::copyTo");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        IsDefined(),
        "WarpXSolverVec::CopyTo() called on undefined WarpXSolverVec");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        (m_dofs != nullptr),
        "WarpXSolverVec::CopyTo() DOF object is a nullptr");
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            for (int n = 0; n < 3; ++n) {
                auto ncomp = m_array_vec[lev][n]->nComp();
                for (amrex::MFIter mfi(*(m_dofs->m_array)[lev][n]); mfi.isValid(); ++mfi) {
                    auto bx = mfi.tilebox();
                    auto data_arr = m_array_vec[lev][n]->const_array(mfi);
                    auto dof_arr = m_dofs->m_array[lev][n]->const_array(mfi);
                    ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        for (int v = 0; v < ncomp; v++) {
                            const int dof = dof_arr(i,j,k,2*v); // local
                            if (dof >= 0) {
                                a_arr[dof] = data_arr(i,j,k,v);
                            }
                        }
                    });
                }
            }
        }
        if (m_scalar_type != FieldType::None) {
            auto ncomp = m_scalar_vec[lev]->nComp();
            for (amrex::MFIter mfi(*(m_dofs->m_scalar)[lev]); mfi.isValid(); ++mfi) {
                auto bx = mfi.tilebox();
                auto data_arr = m_scalar_vec[lev]->const_array(mfi);
                auto dof_arr = m_dofs->m_scalar[lev]->const_array(mfi);
                ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    for (int v = 0; v < ncomp; v++) {
                        const int dof = dof_arr(i,j,k,2*v); // local
                        if (dof >= 0) {
                            a_arr[dof] = data_arr(i,j,k,v);
                        }
                    }
                });
            }
        }
    }
}

[[nodiscard]] amrex::Real WarpXSolverVec::dotProduct ( const WarpXSolverVec&  a_X, bool a_local ) const
{
    assertIsDefined( a_X );
    assertSameType( a_X );

    amrex::Real result = 0.0;
    const bool local = true;
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            for (int n = 0; n < 3; ++n) {
                const amrex::iMultiFab* dotMask = m_WarpX->getFieldDotMaskPointer(m_array_type, lev, ablastr::fields::Direction{n});
                auto rtmp = amrex::MultiFab::Dot( *dotMask,
                                                  *m_array_vec[lev][n], 0,
                                                  *a_X.getArrayVec()[lev][n], 0, 1, 0, local);
                result += rtmp;
            }
        }
        if (m_scalar_type != FieldType::None) {
            const amrex::iMultiFab* dotMask = m_WarpX->getFieldDotMaskPointer(m_scalar_type,lev, ablastr::fields::Direction{0});
            auto rtmp = amrex::MultiFab::Dot( *dotMask,
                                              *m_scalar_vec[lev], 0,
                                              *a_X.getScalarVec()[lev], 0, 1, 0, local);
            result += rtmp;
        }
    }
    if (!a_local) {
        amrex::ParallelAllReduce::Sum(result, amrex::ParallelContext::CommunicatorSub());
    }
    return result;
}

namespace
{
    using amrex::Real;

    // Number of vectors that one kernel of WarpXSolverVec::dotProducts() handles
    constexpr int dot_batch_size = 8;

    // Sums of the dot products with one batch of vectors
    struct DotBatch
    {
        using Ops = amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum,
                                     amrex::ReduceOpSum, amrex::ReduceOpSum,
                                     amrex::ReduceOpSum, amrex::ReduceOpSum,
                                     amrex::ReduceOpSum, amrex::ReduceOpSum>;
        using Data = amrex::ReduceData<Real, Real, Real, Real, Real, Real, Real, Real>;
        using Tuple = typename Data::Type;
        static_assert(amrex::GpuTupleSize<Tuple>::value == dot_batch_size);

        Ops ops;
        Data data{ops};
    };

    // Add the dot products of a_y with each MultiFab in a_x to a_batches,
    // without waiting for the kernels
    void launchDotProducts (const amrex::iMultiFab& a_mask, const amrex::MultiFab& a_y,
                            const amrex::Vector<const amrex::MultiFab*>& a_x,
                            amrex::Vector<std::unique_ptr<DotBatch>>& a_batches)
    {
        const int last = static_cast<int>(a_x.size()) - 1;
        auto const& mask = a_mask.const_arrays();
        auto const& y = a_y.const_arrays();
        for (int ib = 0; ib < static_cast<int>(a_batches.size()); ++ib) {
            // The last batch repeats the last vector to fill up; those sums are not used
            amrex::GpuArray<amrex::MultiArray4<Real const>, dot_batch_size> x;
            for (int m = 0; m < dot_batch_size; ++m) {
                x[m] = a_x[std::min(ib*dot_batch_size+m, last)]->const_arrays();
            }
            [[maybe_unused]] const amrex::Gpu::NoSyncRegion no_sync;
            a_batches[ib]->ops.eval(a_y, amrex::IntVect(0), a_batches[ib]->data,
            [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept -> DotBatch::Tuple
            {
                // points shared by several boxes count once
                if (!mask[box_no](i,j,k)) {
                    return {Real(0.0), Real(0.0), Real(0.0), Real(0.0),
                            Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
                }
                const Real yv = y[box_no](i,j,k);
                return {yv*x[0][box_no](i,j,k), yv*x[1][box_no](i,j,k),
                        yv*x[2][box_no](i,j,k), yv*x[3][box_no](i,j,k),
                        yv*x[4][box_no](i,j,k), yv*x[5][box_no](i,j,k),
                        yv*x[6][box_no](i,j,k), yv*x[7][box_no](i,j,k)};
            });
        }
    }
}

void WarpXSolverVec::dotProducts ( const amrex::Vector<const WarpXSolverVec*>& a_X,
                                   amrex::Vector<amrex::Real>& a_result ) const
{
    BL_PROFILE("WarpXSolverVec::dotProducts()");

    const int nvecs = static_cast<int>(a_X.size());
    a_result.resize(nvecs);
    if (nvecs == 0) { return; }

    if (amrex::Gpu::notInLaunchRegion()) {
        // On CPU there are no kernel launches or device waits to save
        for (int m = 0; m < nvecs; ++m) {
            a_result[m] = dotProduct(*a_X[m], true);
        }
        amrex::ParallelAllReduce::Sum(a_result.data(), nvecs, amrex::ParallelContext::CommunicatorSub());
        return;
    }

    assertIsDefined( *this );
    for (const auto* x : a_X) {
        assertIsDefined( *x );
        assertSameType( *x );
    }

    amrex::Vector<std::unique_ptr<DotBatch>> batches;
    for (int first = 0; first < nvecs; first += dot_batch_size) {
        batches.push_back(std::make_unique<DotBatch>());
    }

    amrex::Vector<const amrex::MultiFab*> x_mfs(nvecs);
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            for (int n = 0; n < 3; ++n) {
                const amrex::iMultiFab* dotMask = m_WarpX->getFieldDotMaskPointer(m_array_type, lev, ablastr::fields::Direction{n});
                for (int m = 0; m < nvecs; ++m) { x_mfs[m] = a_X[m]->getArrayVec()[lev][n]; }
                launchDotProducts(*dotMask, *m_array_vec[lev][n], x_mfs, batches);
            }
        }
        if (m_scalar_type != FieldType::None) {
            const amrex::iMultiFab* dotMask = m_WarpX->getFieldDotMaskPointer(m_scalar_type, lev, ablastr::fields::Direction{0});
            for (int m = 0; m < nvecs; ++m) { x_mfs[m] = a_X[m]->getScalarVec()[lev]; }
            launchDotProducts(*dotMask, *m_scalar_vec[lev], x_mfs, batches);
        }
    }
    // Large boxes are handled on several streams
    amrex::Gpu::streamSynchronizeAll();

    for (int ib = 0; ib < static_cast<int>(batches.size()); ++ib) {
        const DotBatch::Tuple r = batches[ib]->data.value(batches[ib]->ops);
        const amrex::GpuArray<amrex::Real, dot_batch_size> sums{
            amrex::get<0>(r), amrex::get<1>(r), amrex::get<2>(r), amrex::get<3>(r),
            amrex::get<4>(r), amrex::get<5>(r), amrex::get<6>(r), amrex::get<7>(r)};
        const int first = ib*dot_batch_size;
        for (int m = 0; m < std::min(dot_batch_size, nvecs-first); ++m) {
            a_result[first+m] = sums[m];
        }
    }

    amrex::ParallelAllReduce::Sum(a_result.data(), nvecs, amrex::ParallelContext::CommunicatorSub());
}
