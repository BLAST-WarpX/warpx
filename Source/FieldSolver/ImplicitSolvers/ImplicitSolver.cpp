#include "ImplicitSolver.H"
#include "MassMatrixSolverOps.H"
#include "SparseJacobianMatrix.H"
#include "Fields.H"
#include "WarpX.H"
#include "Particles/MultiParticleContainer.H"
#include "Utils/WarpXAlgorithmSelection.H"

#include <AMReX_Array.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#ifdef AMREX_USE_PETSC
#   include <petscconf.h>
#   include <petscversion.h>
#endif

#include <algorithm>
#include <sstream>

using namespace amrex;
using namespace amrex::literals;

void ImplicitSolver::FinishImplicitParticleUpdate (
    amrex::Real const time,
    int const step)
{
    m_WarpX->FinishImplicitParticleUpdate(time, m_dt);

    std::map<std::string, amrex::Long> local_suborbit_counts;
    for (auto const& pc : m_WarpX->GetPartContainer()) {
        if (!pc->HasiAttrib("nsuborbits")) { continue; }

        amrex::Gpu::Buffer<amrex::Long> suborbit_count({0});
        amrex::Long* const suborbit_count_ptr = suborbit_count.data();

        for (int lev = 0; lev <= m_WarpX->finestLevel(); ++lev) {
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
            {
                for (WarpXParIter pti(*pc, lev); pti.isValid(); ++pti) {
                    int const* const nsuborbits =
                        pti.GetiAttribs("nsuborbits").dataPtr();
                    long const np = pti.numParticles();
                    int const suborbit_warning_threshold = m_suborbit_warning_threshold;
                    // amrex::For and HostDevice atomic: all iterations and all
                    // OpenMP threads increment the same counter.
                    amrex::For(np, [=] AMREX_GPU_DEVICE (long ip)
                    {
                        if (nsuborbits[ip] >= suborbit_warning_threshold) {
                            amrex::HostDevice::Atomic::Add(
                                suborbit_count_ptr, amrex::Long(1));
                        }
                    });
                }
            }
        }

        local_suborbit_counts[pc->getName()] =
            *(suborbit_count.copyToHost());
    }

    AccumulateSuborbitStatistics(local_suborbit_counts, step);
}

void ImplicitSolver::AccumulateSuborbitStatistics (
    std::map<std::string, amrex::Long> const& local_suborbit_counts,
    int const step)
{
    if (m_suborbit_statistics_start_step < 0) {
        m_suborbit_statistics_start_step = step+1;
    }
    for (auto const& [species, local_count] : local_suborbit_counts) {
        m_accumulated_suborbit_counts[species] += local_count;
    }

    if ((step+1) % m_suborbit_statistics_interval != 0) { return; }

    std::stringstream statistics_msg;
    amrex::Long global_total = 0;
    bool have_statistics = false;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        statistics_msg << "During steps "
                       << m_suborbit_statistics_start_step << "-" << step+1
                       << ", particles requiring " << m_suborbit_warning_threshold
                       << " or more suborbits by species:\n";
    }
    for (auto& [species, local_count] : m_accumulated_suborbit_counts) {
        amrex::Long global_count = local_count;
        amrex::ParallelDescriptor::ReduceLongSum(global_count);
        if (amrex::ParallelDescriptor::IOProcessor() && global_count > 0) {
            statistics_msg << "  " << species << ": " << global_count << "\n";
            global_total += global_count;
            have_statistics = true;
        }
        local_count = 0;
    }
    if (amrex::ParallelDescriptor::IOProcessor() && have_statistics) {
        statistics_msg << "  total: " << global_total;
        amrex::Print() << "\nSuborbit particle statistics:\n"
                       << statistics_msg.str() << "\n\n";
    }
    m_suborbit_statistics_start_step = step+2;
}

void ImplicitSolver::CreateParticleAttributes () const
{
    // Set comm to false so that the attributes are not communicated
    // nor written to the checkpoint files
    int const comm = 0;

    // Add space to save the positions and velocities at the start of the time steps
    for (auto const& pc : m_WarpX->GetPartContainer()) {
#if !defined(WARPX_DIM_1D_Z)
        pc->AddRealComp("x_n", comm);
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        pc->AddRealComp("y_n", comm);
#endif
#if !defined(WARPX_DIM_RCYLINDER)
        pc->AddRealComp("z_n", comm);
#endif
        pc->AddRealComp("ux_n", comm);
        pc->AddRealComp("uy_n", comm);
        pc->AddRealComp("uz_n", comm);

        if (m_particle_suborbits) {
            pc->AddIntComp("nsuborbits", comm);
        }
    }
}

const Geometry& ImplicitSolver::GetGeometry (const int a_lvl) const
{
    AMREX_ASSERT((a_lvl >= 0) && (a_lvl < m_num_amr_levels));
    return m_WarpX->Geom(a_lvl);
}

const Array<FieldBoundaryType,AMREX_SPACEDIM>& ImplicitSolver::GetFieldBoundaryLo () const
{
    return m_WarpX->GetFieldBoundaryLo();
}

const Array<FieldBoundaryType,AMREX_SPACEDIM>& ImplicitSolver::GetFieldBoundaryHi () const
{
    return m_WarpX->GetFieldBoundaryHi();
}

Array<LinOpBCType,AMREX_SPACEDIM> ImplicitSolver::GetLinOpBCLo () const
{
    return convertFieldBCToLinOpBC(m_WarpX->GetFieldBoundaryLo(),/*bdry_side=*/0);
}

Array<LinOpBCType,AMREX_SPACEDIM> ImplicitSolver::GetLinOpBCHi () const
{
    return convertFieldBCToLinOpBC(m_WarpX->GetFieldBoundaryHi(),/*bdry_side=*/1);
}

Array<LinOpBCType,AMREX_SPACEDIM> ImplicitSolver::convertFieldBCToLinOpBC (const Array<FieldBoundaryType,AMREX_SPACEDIM>& a_fbc, const int bdry_side) const
{
    Array<LinOpBCType, AMREX_SPACEDIM> lbc;
    for (auto& bc : lbc) { bc = LinOpBCType::interior; }
    for (int i = 0; i < AMREX_SPACEDIM; i++) {
        if (a_fbc[i] == FieldBoundaryType::PML) {
            WARPX_ABORT_WITH_MESSAGE("LinOpBCType not set for this FieldBoundaryType");
        } else if (a_fbc[i] == FieldBoundaryType::Periodic) {
            lbc[i] = LinOpBCType::Periodic;
        } else if (a_fbc[i] == FieldBoundaryType::PEC) {
            lbc[i] = LinOpBCType::Dirichlet;
        } else if (a_fbc[i] == FieldBoundaryType::Damped) {
            WARPX_ABORT_WITH_MESSAGE("LinOpBCType not set for this FieldBoundaryType");
        } else if (a_fbc[i] == FieldBoundaryType::Absorbing_Silver_Mueller) {
            ablastr::warn_manager::WMRecordWarning("Implicit solver",
                "With SilverMueller, in the Curl-Curl preconditioner Symmetry boundary will be used since the full boundary is not yet implemented.",
                ablastr::warn_manager::WarnPriority::medium);
            lbc[i] = LinOpBCType::symmetry;
        } else if (a_fbc[i] == FieldBoundaryType::Neumann) {
            // Also for FieldBoundaryType::PMC
            lbc[i] = LinOpBCType::symmetry;
        } else if (a_fbc[i] == FieldBoundaryType::PEC_Insulator) {
            const int voltage_driven = m_WarpX->GetPECInsulator_IsESet(i,bdry_side);
            if (voltage_driven) { // Dirichlet for E
                lbc[i] = LinOpBCType::Dirichlet;
            } else { // Dirichlet for B
                ablastr::warn_manager::WMRecordWarning("Implicit solver with current-driven PECInsulator",
                    "in the Curl-Curl preconditioner. Symmetry boundary will be used since the full boundary is not yet implemented.",
                    ablastr::warn_manager::WarnPriority::medium);
                lbc[i] = LinOpBCType::symmetry;
            }
        } else if (a_fbc[i] == FieldBoundaryType::None) {
            WARPX_ABORT_WITH_MESSAGE("LinOpBCType not set for this FieldBoundaryType");
        } else if (a_fbc[i] == FieldBoundaryType::Open) {
            WARPX_ABORT_WITH_MESSAGE("LinOpBCType not set for this FieldBoundaryType");
        } else {
            WARPX_ABORT_WITH_MESSAGE("Invalid value for FieldBoundaryType");
        }
    }
    return lbc;
}

int ImplicitSolver::OneStep (const amrex::Real  start_time,
                             const amrex::Real  a_dt,
                             const int          a_step,
                             const bool verbose_step)
{
    BL_PROFILE("ImplicitSolver::OneStep()");

    // Fields have E^{n} and B^{n}
    // Particles have up^{n} and xp^{n}.

    // Set the member time step
    m_dt = a_dt;

    // Setup variables to handle substepping in case it is needed
    int isubstep = 0;
    m_nsubsteps = 1;
    int const max_substeps = 8;
    amrex::Real substep_start_time = start_time;
    int exit_status;

    while (isubstep < m_nsubsteps) {

        SetupStep(substep_start_time);

        while (true) {

            if (m_nsubsteps > 1) {
                amrex::Print() << "ImplicitSolver::OneStep: starting substep " << isubstep+1 << " of " << m_nsubsteps << "\n";
            }

            // Refresh the stage time on every attempt, including reduced-dt retries.
            m_field_time = substep_start_time + m_theta*m_dt;

            // Solve nonlinear system at t_{n+theta}
            // Disable PC lagging throughout adaptive substepping.
            m_nlsolver->ForcePreconditionerUpdate(m_nsubsteps > 1);
            exit_status = DoSolve(substep_start_time, a_step, verbose_step);

            if (exit_status >= 0) {
                // The solve succeeded. Increment the step number and continue to the next.
                isubstep += 1;
                break;
            } else {
                // Try again, dividing the step size in half.
                // This will restart from the end of the last substep that succeeded.
                ablastr::warn_manager::WMRecordWarning("ImplicitSolver",
                    "Notice: solver failed at step " + std::to_string(a_step+1) +
                    " during subcycling step " + std::to_string(isubstep+1) +
                    " of " + std::to_string(m_nsubsteps) +
                    " substeps, with exit status " + std::to_string(exit_status) + ".",
                    ablastr::warn_manager::WarnPriority::low);
                m_nsubsteps *= 2;
                if (m_nsubsteps > max_substeps) {
                    // Give up and just return the bad exit status
                    m_nlsolver->InvalidatePreconditioner();
                    return exit_status;
                }
                m_dt /= 2._rt;
                ResetStep(substep_start_time);
                isubstep *= 2;
            }
        }

        FinishStep(substep_start_time, a_step);

        substep_start_time += m_dt;

    }

    if (m_nsubsteps > 1) {
        // Rebuild the PC with the full timestep's dt on the next solve.
        m_nlsolver->InvalidatePreconditioner();
    }

    return exit_status;
}

void ImplicitSolver::ReinitializePETScIfDue (const int a_step, const bool verbose_step)
{
    if (m_nlsolver && m_petsc_reinit_interval > 0 && (a_step + 1) % m_petsc_reinit_interval == 0) {
        if (m_nlsolver->ReinitializePETSc() && verbose_step) {
            amrex::Print() << "Re-initialized PETSc\n";
        }
    }
}

void ImplicitSolver::CumulateJ ()
{

    // Add J0, which contains J from particles included in the mass matrices (MM) to current_fp, which
    // is either zero or contains J from suborbit particles that are not included in the MM.
    // Do this BEFORE call to SyncCurrentAndRho().
    //
    // J during the linear stage of JFNK is computed as J(E=E0+dE) = J_suborbit + J0 + MM*(E - E0),
    // where MM are the mass matrices (i.e., dJ/dE), E0 is the electric field at the start of the Newton
    // step (see SaveE function), J0 is the current associated with particles that are included in the MM
    // using E0, and J_suborbit is the current associated with particles that have suborbits.

    using warpx::fields::FieldType;
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        ablastr::fields::VectorField J = m_WarpX->m_fields.get_alldirs(FieldType::current_fp, lev);
        const ablastr::fields::VectorField J0 = m_WarpX->m_fields.get_alldirs(FieldType::current_fp_non_suborbit, lev);
        amrex::MultiFab::Add(*J[0], *J0[0], 0, 0, J0[0]->nComp(), J0[0]->nGrowVect());
        amrex::MultiFab::Add(*J[1], *J0[1], 0, 0, J0[1]->nComp(), J0[1]->nGrowVect());
        amrex::MultiFab::Add(*J[2], *J0[2], 0, 0, J0[2]->nComp(), J0[2]->nGrowVect());
    }

}

void ImplicitSolver::SaveE ()
{
    // Copy Efield_fp to E0.
    using warpx::fields::FieldType;
    CopyVectorField(FieldType::Efield_fp_save, FieldType::Efield_fp);
}

amrex::IntVect ImplicitSolver::MassMatricesStencilHalfWidth () const
{
    // For each of the nine blocks, ApplyMassMatrices() gathers over the offsets
    // -offset_ab ... ncomp_ab-1-offset_ab, where offset_ab is either
    // (ncomp_ab-1)/2 or ncomp_ab/2 depending on the relative staggering of the
    // two components involved. In both cases the furthest cell reached in a
    // given direction is ncomp_ab/2 (integer division) away, so take the
    // largest such reach over all nine blocks.
    amrex::IntVect half_width = amrex::IntVect::TheZeroVector();
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        half_width[dir] = std::max({
            m_ncomp_xx[dir]/2, m_ncomp_xy[dir]/2, m_ncomp_xz[dir]/2,
            m_ncomp_yx[dir]/2, m_ncomp_yy[dir]/2, m_ncomp_yz[dir]/2,
            m_ncomp_zx[dir]/2, m_ncomp_zy[dir]/2, m_ncomp_zz[dir]/2 });
    }
    return half_width;
}

void ImplicitSolver::ApplyMassMatrices (
    ablastr::fields::MultiLevelVectorField& a_out,
    const ablastr::fields::MultiLevelVectorField& a_in,
    const ablastr::fields::MultiLevelVectorField* a_in_ref,
    const ablastr::fields::MultiLevelVectorField* a_baseline,
    const amrex::Real a_scale,
    const bool a_zero_out_first )
{
    BL_PROFILE("ImplicitSolver::ApplyMassMatrices()");
    using namespace amrex::literals;

    using warpx::fields::FieldType;

    const int ncomps = 1;
    const int nlevs = static_cast<int>(a_out.size());
    const bool use_delta = (a_in_ref != nullptr);
    const bool use_baseline = (a_baseline != nullptr);

    AMREX_ALWAYS_ASSERT(a_in.size() == nlevs);
    if (use_delta) {
        AMREX_ALWAYS_ASSERT(a_in_ref->size() == nlevs);
    }
    if (use_baseline) {
        AMREX_ALWAYS_ASSERT(a_baseline->size() == nlevs);
    }

    for (int lev = 0; lev < nlevs; ++lev) {

        ablastr::fields::VectorField SX = m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_X, lev);
#if !defined(WARPX_EM_TEY)
        ablastr::fields::VectorField SY = m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_Y, lev);
#endif
        ablastr::fields::VectorField SZ = m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_Z, lev);

        if (a_zero_out_first) {
            a_out[lev][0]->setVal(0.0);
            a_out[lev][1]->setVal(0.0);
            a_out[lev][2]->setVal(0.0);
        }

        const amrex::IntVect outx_nodal = a_out[lev][0]->ixType().toIntVect();
#if !defined(WARPX_EM_TEY)
        const amrex::IntVect outy_nodal = a_out[lev][1]->ixType().toIntVect();
#endif
        const amrex::IntVect outz_nodal = a_out[lev][2]->ixType().toIntVect();

        // Compute the component offset in each direction (careful with staggering)
        amrex::IntVect offset_xx, offset_xz, offset_zx, offset_zz;
#if !defined(WARPX_EM_TEY)
        amrex::IntVect offset_xy, offset_yx, offset_yy, offset_yz, offset_zy;
#endif
        for (int dir = 0; dir < AMREX_SPACEDIM; dir++) {
            offset_xx[dir] = (m_ncomp_xx[dir]-1)/2;
            offset_xz[dir] = (outx_nodal[dir] > outz_nodal[dir]) ?  (m_ncomp_xz[dir]/2)
                                                                 : ((m_ncomp_xz[dir]-1)/2);
#if !defined(WARPX_EM_TEY)
            offset_xy[dir] = (outx_nodal[dir] > outy_nodal[dir]) ?  (m_ncomp_xy[dir]/2)
                                                                 : ((m_ncomp_xy[dir]-1)/2);
            offset_yx[dir] = (outy_nodal[dir] > outx_nodal[dir]) ?  (m_ncomp_yx[dir]/2)
                                                                 : ((m_ncomp_yx[dir]-1)/2);
            offset_yy[dir] = (m_ncomp_yy[dir]-1)/2;
            offset_yz[dir] = (outy_nodal[dir] > outz_nodal[dir]) ?  (m_ncomp_yz[dir]/2)
                                                                 : ((m_ncomp_yz[dir]-1)/2);
            offset_zy[dir] = (outz_nodal[dir] > outy_nodal[dir]) ?  (m_ncomp_zy[dir]/2)
                                                                 : ((m_ncomp_zy[dir]-1)/2);
#endif
            offset_zx[dir] = (outz_nodal[dir] > outx_nodal[dir]) ?  (m_ncomp_zx[dir]/2)
                                                                 : ((m_ncomp_zx[dir]-1)/2);
            offset_zz[dir] = (m_ncomp_zz[dir]-1)/2;
        }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( amrex::MFIter mfi(*a_out[lev][0], false); mfi.isValid(); ++mfi )
        {
            amrex::Array4<amrex::Real> const& out_arr_x = a_out[lev][0]->array(mfi);
            amrex::Array4<amrex::Real> const& out_arr_z = a_out[lev][2]->array(mfi);

            amrex::Array4<const amrex::Real> const& in_arr_x = a_in[lev][0]->array(mfi);
            amrex::Array4<const amrex::Real> const& in_arr_z = a_in[lev][2]->array(mfi);

            // These are only read when use_delta/use_baseline is true; otherwise
            // they are left as empty (null) Array4 handles and never dereferenced.
            amrex::Array4<const amrex::Real> const& ref_arr_x = use_delta ? (*a_in_ref)[lev][0]->array(mfi)
                                                                          : amrex::Array4<const amrex::Real>{};
            amrex::Array4<const amrex::Real> const& ref_arr_z = use_delta ? (*a_in_ref)[lev][2]->array(mfi)
                                                                          : amrex::Array4<const amrex::Real>{};

            amrex::Array4<const amrex::Real> const& baseline_arr_x = use_baseline ? (*a_baseline)[lev][0]->array(mfi)
                                                                                  : amrex::Array4<const amrex::Real>{};
            amrex::Array4<const amrex::Real> const& baseline_arr_z = use_baseline ? (*a_baseline)[lev][2]->array(mfi)
                                                                                  : amrex::Array4<const amrex::Real>{};

#if !defined(WARPX_EM_TEY)
            amrex::Array4<amrex::Real> const& out_arr_y = a_out[lev][1]->array(mfi);
            amrex::Array4<const amrex::Real> const& in_arr_y = a_in[lev][1]->array(mfi);
            amrex::Array4<const amrex::Real> const& ref_arr_y = use_delta ? (*a_in_ref)[lev][1]->array(mfi)
                                                                          : amrex::Array4<const amrex::Real>{};
            amrex::Array4<const amrex::Real> const& baseline_arr_y = use_baseline ? (*a_baseline)[lev][1]->array(mfi)
                                                                                  : amrex::Array4<const amrex::Real>{};
#endif

            amrex::Array4<const amrex::Real> const& Sxx = SX[0]->array(mfi);
            amrex::Array4<const amrex::Real> const& Sxz = SX[2]->array(mfi);
#if !defined(WARPX_EM_TEY)
            amrex::Array4<const amrex::Real> const& Sxy = SX[1]->array(mfi);
            amrex::Array4<const amrex::Real> const& Syx = SY[0]->array(mfi);
            amrex::Array4<const amrex::Real> const& Syy = SY[1]->array(mfi);
            amrex::Array4<const amrex::Real> const& Syz = SY[2]->array(mfi);
            amrex::Array4<const amrex::Real> const& Szy = SZ[1]->array(mfi);
#endif
            amrex::Array4<const amrex::Real> const& Szx = SZ[0]->array(mfi);
            amrex::Array4<const amrex::Real> const& Szz = SZ[2]->array(mfi);

            // The outer loop below reads Sxx/Sxy/Sxz (etc.) directly at (i,j,k),
            // so it must stay within the mass matrices' own ghost region - grow
            // by the min of the input's and the mass matrices' ghost widths.
            amrex::Box outbx = amrex::convert(mfi.validbox(),a_out[lev][0]->ixType());
            amrex::Box outbz = amrex::convert(mfi.validbox(),a_out[lev][2]->ixType());
            outbx.grow(amrex::elemwiseMin(a_out[lev][0]->nGrowVect(), SX[0]->nGrowVect()));
            outbz.grow(amrex::elemwiseMin(a_out[lev][2]->nGrowVect(), SZ[2]->nGrowVect()));

            // The inner stencil reads are bounded by the input field's own
            // (potentially wider) ghost region, which holds correct
            // periodic-wrapped data via FillBoundaryAndSync.
            amrex::Box in_fullbx = amrex::convert(mfi.validbox(),a_in[lev][0]->ixType());
            amrex::Box in_fullbz = amrex::convert(mfi.validbox(),a_in[lev][2]->ixType());
            in_fullbx.grow(a_in[lev][0]->nGrowVect());
            in_fullbz.grow(a_in[lev][2]->nGrowVect());

#if !defined(WARPX_EM_TEY)
            amrex::Box outby = amrex::convert(mfi.validbox(),a_out[lev][1]->ixType());
            outby.grow(amrex::elemwiseMin(a_out[lev][1]->nGrowVect(), SY[1]->nGrowVect()));
            amrex::Box in_fullby = amrex::convert(mfi.validbox(),a_in[lev][1]->ixType());
            in_fullby.grow(a_in[lev][1]->nGrowVect());
#endif

            const amrex::IntVect ncomp_xx = m_ncomp_xx;
            const amrex::IntVect ncomp_xz = m_ncomp_xz;
#if !defined(WARPX_EM_TEY)
            const amrex::IntVect ncomp_xy = m_ncomp_xy;
            const amrex::IntVect ncomp_yx = m_ncomp_yx;
            const amrex::IntVect ncomp_yy = m_ncomp_yy;
            const amrex::IntVect ncomp_yz = m_ncomp_yz;
            const amrex::IntVect ncomp_zy = m_ncomp_zy;
#endif
            const amrex::IntVect ncomp_zx = m_ncomp_zx;
            const amrex::IntVect ncomp_zz = m_ncomp_zz;

            if (!m_blank_electric_field[0]) {
            amrex::ParallelFor(
            outbx, ncomps, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                const int idx[3] = {i, j, k};
                amrex::GpuArray<int, 3> index_min = {0, 0, 0};
                amrex::GpuArray<int, 3> index_max = {0, 0, 0};

                // Compute Sxx*d_in_x
                for (int dim=0; dim<AMREX_SPACEDIM; ++dim) {
                    index_min[dim] = std::max(-offset_xx[dim],in_fullbx.smallEnd(dim)-idx[dim]);
                    index_max[dim] = std::min(ncomp_xx[dim]-1-offset_xx[dim],in_fullbx.bigEnd(dim)-idx[dim]);
                }
                amrex::Real Sxx_d_in_x = 0.0;
                for (int ii = index_min[0]; ii <= index_max[0]; ++ii) {
                    for (int jj = index_min[1]; jj <= index_max[1]; ++jj) {
                        for (int kk = index_min[2]; kk <= index_max[2]; ++kk) {
                            const int Nc = AMREX_D_TERM( ii+offset_xx[0],
                                         + ncomp_xx[0]*( jj+offset_xx[1] ),
                                         + ncomp_xx[0]*ncomp_xx[1]*( kk+offset_xx[2] ) );
                            amrex::Real dval = in_arr_x(i+ii,j+jj,k+kk,n);
                            if (use_delta) { dval -= ref_arr_x(i+ii,j+jj,k+kk,n); }
                            Sxx_d_in_x += Sxx(i,j,k,Nc)*dval;
                        }
                    }
                }

#if !defined(WARPX_EM_TEY)
                // Compute Sxy*d_in_y
                for (int dim=0; dim<AMREX_SPACEDIM; ++dim) {
                    index_min[dim] = std::max(-offset_xy[dim],in_fullby.smallEnd(dim)-idx[dim]);
                    index_max[dim] = std::min(ncomp_xy[dim]-1-offset_xy[dim],in_fullby.bigEnd(dim)-idx[dim]);
                }

                amrex::Real Sxy_d_in_y = 0.0;
                for (int ii = index_min[0]; ii <= index_max[0]; ++ii) {
                    for (int jj = index_min[1]; jj <= index_max[1]; ++jj) {
                        for (int kk = index_min[2]; kk <= index_max[2]; ++kk) {
                            const int Nc = AMREX_D_TERM( ii+offset_xy[0],
                                         + ncomp_xy[0]*( jj+offset_xy[1] ),
                                         + ncomp_xy[0]*ncomp_xy[1]*( kk+offset_xy[2] ) );
                            amrex::Real dval = in_arr_y(i+ii,j+jj,k+kk,n);
                            if (use_delta) { dval -= ref_arr_y(i+ii,j+jj,k+kk,n); }
                            Sxy_d_in_y += Sxy(i,j,k,Nc)*dval;
                        }
                    }
                }
#endif

                // Compute Sxz*d_in_z
                for (int dim=0; dim<AMREX_SPACEDIM; ++dim) {
                    index_min[dim] = std::max(-offset_xz[dim],in_fullbz.smallEnd(dim)-idx[dim]);
                    index_max[dim] = std::min(ncomp_xz[dim]-1-offset_xz[dim],in_fullbz.bigEnd(dim)-idx[dim]);
                }
                amrex::Real Sxz_d_in_z = 0.0;
                for (int ii = index_min[0]; ii <= index_max[0]; ++ii) {
                    for (int jj = index_min[1]; jj <= index_max[1]; ++jj) {
                        for (int kk = index_min[2]; kk <= index_max[2]; ++kk) {
                            const int Nc = AMREX_D_TERM( ii+offset_xz[0],
                                         + ncomp_xz[0]*( jj+offset_xz[1] ),
                                         + ncomp_xz[0]*ncomp_xz[1]*( kk+offset_xz[2] ) );
                            amrex::Real dval = in_arr_z(i+ii,j+jj,k+kk,n);
                            if (use_delta) { dval -= ref_arr_z(i+ii,j+jj,k+kk,n); }
                            Sxz_d_in_z += Sxz(i,j,k,Nc)*dval;
                        }
                    }
                }

                if (use_baseline) { out_arr_x(i,j,k,n) += baseline_arr_x(i,j,k,n); }
#if defined(WARPX_EM_TEY)
                out_arr_x(i,j,k,n) += a_scale * (Sxx_d_in_x + Sxz_d_in_z);
#else
                out_arr_x(i,j,k,n) += a_scale * (Sxx_d_in_x + Sxy_d_in_y + Sxz_d_in_z);
#endif
            });
            }
#if !defined(WARPX_EM_TEY)
            if (!m_blank_electric_field[1]) {
            amrex::ParallelFor(
            outby, ncomps, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                const int idx[3] = {i, j, k};
                amrex::GpuArray<int, 3> index_min = {0, 0, 0};
                amrex::GpuArray<int, 3> index_max = {0, 0, 0};

                // Compute Syx*d_in_x
                for (int dim=0; dim<AMREX_SPACEDIM; ++dim) {
                    index_min[dim] = std::max(-offset_yx[dim],in_fullbx.smallEnd(dim)-idx[dim]);
                    index_max[dim] = std::min(ncomp_yx[dim]-1-offset_yx[dim],in_fullbx.bigEnd(dim)-idx[dim]);
                }
                amrex::Real Syx_d_in_x = 0.0;
                for (int ii = index_min[0]; ii <= index_max[0]; ++ii) {
                    for (int jj = index_min[1]; jj <= index_max[1]; ++jj) {
                        for (int kk = index_min[2]; kk <= index_max[2]; ++kk) {
                            const int Nc = AMREX_D_TERM( ii+offset_yx[0],
                                         + ncomp_yx[0]*( jj+offset_yx[1] ),
                                         + ncomp_yx[0]*ncomp_yx[1]*( kk+offset_yx[2] ) );
                            amrex::Real dval = in_arr_x(i+ii,j+jj,k+kk,n);
                            if (use_delta) { dval -= ref_arr_x(i+ii,j+jj,k+kk,n); }
                            Syx_d_in_x += Syx(i,j,k,Nc)*dval;
                        }
                    }
                }

                // Compute Syy*d_in_y
                for (int dim=0; dim<AMREX_SPACEDIM; ++dim) {
                    index_min[dim] = std::max(-offset_yy[dim],in_fullby.smallEnd(dim)-idx[dim]);
                    index_max[dim] = std::min(ncomp_yy[dim]-1-offset_yy[dim],in_fullby.bigEnd(dim)-idx[dim]);
                }
                amrex::Real Syy_d_in_y = 0.0;
                for (int ii = index_min[0]; ii <= index_max[0]; ++ii) {
                    for (int jj = index_min[1]; jj <= index_max[1]; ++jj) {
                        for (int kk = index_min[2]; kk <= index_max[2]; ++kk) {
                            const int Nc = AMREX_D_TERM( ii+offset_yy[0],
                                         + ncomp_yy[0]*( jj+offset_yy[1] ),
                                         + ncomp_yy[0]*ncomp_yy[1]*( kk+offset_yy[2] ) );
                            amrex::Real dval = in_arr_y(i+ii,j+jj,k+kk,n);
                            if (use_delta) { dval -= ref_arr_y(i+ii,j+jj,k+kk,n); }
                            Syy_d_in_y += Syy(i,j,k,Nc)*dval;
                        }
                    }
                }

                // Compute Syz*d_in_z
                for (int dim=0; dim<AMREX_SPACEDIM; ++dim) {
                    index_min[dim] = std::max(-offset_yz[dim],in_fullbz.smallEnd(dim)-idx[dim]);
                    index_max[dim] = std::min(ncomp_yz[dim]-1-offset_yz[dim],in_fullbz.bigEnd(dim)-idx[dim]);
                }
                amrex::Real Syz_d_in_z = 0.0;
                for (int ii = index_min[0]; ii <= index_max[0]; ++ii) {
                    for (int jj = index_min[1]; jj <= index_max[1]; ++jj) {
                        for (int kk = index_min[2]; kk <= index_max[2]; ++kk) {
                            const int Nc = AMREX_D_TERM( ii+offset_yz[0],
                                         + ncomp_yz[0]*( jj+offset_yz[1] ),
                                         + ncomp_yz[0]*ncomp_yz[1]*( kk+offset_yz[2] ) );
                            amrex::Real dval = in_arr_z(i+ii,j+jj,k+kk,n);
                            if (use_delta) { dval -= ref_arr_z(i+ii,j+jj,k+kk,n); }
                            Syz_d_in_z += Syz(i,j,k,Nc)*dval;
                        }
                    }
                }

                if (use_baseline) { out_arr_y(i,j,k,n) += baseline_arr_y(i,j,k,n); }
                out_arr_y(i,j,k,n) += a_scale * (Syx_d_in_x + Syy_d_in_y + Syz_d_in_z);
            });
            }
#endif
            if (!m_blank_electric_field[2]) {
            amrex::ParallelFor(
            outbz, ncomps, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                const int idx[3] = {i, j, k};
                amrex::GpuArray<int, 3> index_min = {0, 0, 0};
                amrex::GpuArray<int, 3> index_max = {0, 0, 0};

                // Compute Szx*d_in_x
                for (int dim=0; dim<AMREX_SPACEDIM; ++dim) {
                    index_min[dim] = std::max(-offset_zx[dim],in_fullbx.smallEnd(dim)-idx[dim]);
                    index_max[dim] = std::min(ncomp_zx[dim]-1-offset_zx[dim],in_fullbx.bigEnd(dim)-idx[dim]);
                }
                amrex::Real Szx_d_in_x = 0.0;
                for (int ii = index_min[0]; ii <= index_max[0]; ++ii) {
                    for (int jj = index_min[1]; jj <= index_max[1]; ++jj) {
                        for (int kk = index_min[2]; kk <= index_max[2]; ++kk) {
                            const int Nc = AMREX_D_TERM( ii+offset_zx[0],
                                         + ncomp_zx[0]*( jj+offset_zx[1] ),
                                         + ncomp_zx[0]*ncomp_zx[1]*( kk+offset_zx[2] ) );
                            amrex::Real dval = in_arr_x(i+ii,j+jj,k+kk,n);
                            if (use_delta) { dval -= ref_arr_x(i+ii,j+jj,k+kk,n); }
                            Szx_d_in_x += Szx(i,j,k,Nc)*dval;
                        }
                    }
                }

#if !defined(WARPX_EM_TEY)
                // Compute Szy*d_in_y
                for (int dim=0; dim<AMREX_SPACEDIM; ++dim) {
                    index_min[dim] = std::max(-offset_zy[dim],in_fullby.smallEnd(dim)-idx[dim]);
                    index_max[dim] = std::min(ncomp_zy[dim]-1-offset_zy[dim],in_fullby.bigEnd(dim)-idx[dim]);
                }

                amrex::Real Szy_d_in_y = 0.0;
                for (int ii = index_min[0]; ii <= index_max[0]; ++ii) {
                    for (int jj = index_min[1]; jj <= index_max[1]; ++jj) {
                        for (int kk = index_min[2]; kk <= index_max[2]; ++kk) {
                            const int Nc = AMREX_D_TERM( ii+offset_zy[0],
                                         + ncomp_zy[0]*( jj+offset_zy[1] ),
                                         + ncomp_zy[0]*ncomp_zy[1]*( kk+offset_zy[2] ) );
                            amrex::Real dval = in_arr_y(i+ii,j+jj,k+kk,n);
                            if (use_delta) { dval -= ref_arr_y(i+ii,j+jj,k+kk,n); }
                            Szy_d_in_y += Szy(i,j,k,Nc)*dval;
                        }
                    }
                }
#endif

                // Compute Szz*d_in_z
                for (int dim=0; dim<AMREX_SPACEDIM; ++dim) {
                    index_min[dim] = std::max(-offset_zz[dim],in_fullbz.smallEnd(dim)-idx[dim]);
                    index_max[dim] = std::min(ncomp_zz[dim]-1-offset_zz[dim],in_fullbz.bigEnd(dim)-idx[dim]);
                }
                amrex::Real Szz_d_in_z = 0.0;
                for (int ii = index_min[0]; ii <= index_max[0]; ++ii) {
                    for (int jj = index_min[1]; jj <= index_max[1]; ++jj) {
                        for (int kk = index_min[2]; kk <= index_max[2]; ++kk) {
                            const int Nc = AMREX_D_TERM( ii+offset_zz[0],
                                         + ncomp_zz[0]*( jj+offset_zz[1] ),
                                         + ncomp_zz[0]*ncomp_zz[1]*( kk+offset_zz[2] ) );
                            amrex::Real dval = in_arr_z(i+ii,j+jj,k+kk,n);
                            if (use_delta) { dval -= ref_arr_z(i+ii,j+jj,k+kk,n); }
                            Szz_d_in_z += Szz(i,j,k,Nc)*dval;
                        }
                    }
                }

                if (use_baseline) { out_arr_z(i,j,k,n) += baseline_arr_z(i,j,k,n); }
#if defined(WARPX_EM_TEY)
                out_arr_z(i,j,k,n) += a_scale * (Szx_d_in_x + Szz_d_in_z);
#else
                out_arr_z(i,j,k,n) += a_scale * (Szx_d_in_x + Szy_d_in_y + Szz_d_in_z);
#endif
            });
            }
        }
    }
}

void ImplicitSolver::AssertMassMatricesStencilNotClipped (
    const ablastr::fields::MultiLevelVectorField& a_out,
    const ablastr::fields::MultiLevelVectorField& a_in ) const
{
    // Number of components of the mass matrix S_ab, which maps a_in[b] to a_out[a]
    const amrex::IntVect ncomp[3][3] = {{m_ncomp_xx, m_ncomp_xy, m_ncomp_xz},
                                        {m_ncomp_yx, m_ncomp_yy, m_ncomp_yz},
                                        {m_ncomp_zx, m_ncomp_zy, m_ncomp_zz}};

    // The check does not depend on the position of the box, so use a single
    // cell-centered cell as the valid box, as in the loops of ApplyMassMatrices
    const amrex::Box validbox(amrex::IntVect(0), amrex::IntVect(0));

    for (int lev = 0; lev < static_cast<int>(a_out.size()); ++lev) {
        for (int a = 0; a < 3; ++a) {
            const amrex::IntVect out_nodal = a_out[lev][a]->ixType().toIntVect();
            const amrex::Box outb = amrex::convert(validbox, a_out[lev][a]->ixType());
            for (int b = 0; b < 3; ++b) {
                const amrex::IntVect in_nodal = a_in[lev][b]->ixType().toIntVect();
                amrex::Box in_fullb = amrex::convert(validbox, a_in[lev][b]->ixType());
                in_fullb.grow(a_in[lev][b]->nGrowVect());
                for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                    // Same stencil offset and extent as in ApplyMassMatrices
                    const int offset = (out_nodal[dir] > in_nodal[dir]) ? (ncomp[a][b][dir]/2)
                                                                        : ((ncomp[a][b][dir]-1)/2);
                    const bool fits =
                        (outb.smallEnd(dir) - offset >= in_fullb.smallEnd(dir)) &&
                        (outb.bigEnd(dir) + ncomp[a][b][dir]-1-offset <= in_fullb.bigEnd(dir));
                    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(fits,
                        "The stencil of the mass matrices reaches beyond the guard cells "
                        "of the field they are applied to, and would be silently clipped "
                        "in ImplicitSolver::ApplyMassMatrices.");
                }
            }
        }
    }
}

void ImplicitSolver::ComputeJfromMassMatrices (const bool  a_J_from_MM_only)
{
    BL_PROFILE("ImplicitSolver::ComputeJfromMassMatrices()");
    using warpx::fields::FieldType;

    const int finest_level = m_num_amr_levels - 1;

    ablastr::fields::MultiLevelVectorField J_ml =
        m_WarpX->m_fields.get_mr_levels_alldirs(FieldType::current_fp, finest_level);
    const ablastr::fields::MultiLevelVectorField E_ml =
        m_WarpX->m_fields.get_mr_levels_alldirs(FieldType::Efield_fp, finest_level);
    const ablastr::fields::MultiLevelVectorField E0_ml =
        m_WarpX->m_fields.get_mr_levels_alldirs(FieldType::Efield_fp_save, finest_level);
    const ablastr::fields::MultiLevelVectorField J0_ml =
        m_WarpX->m_fields.get_mr_levels_alldirs(FieldType::current_fp_non_suborbit, finest_level);

    ApplyMassMatrices(
        /* a_out           = */ J_ml,
        /* a_in            = */ E_ml,
        /* a_in_ref        = */ &E0_ml,
        /* a_baseline      = */ &J0_ml,
        /* a_scale         = */ 1.0_rt,
        /* a_zero_out_first = */ a_J_from_MM_only);
}

void ImplicitSolver::parseBaseImplicitSolverParams ()
{
    const amrex::ParmParse pp("implicit_evolve");

    amrex::Vector<int> tmp(3);
    if (pp.queryarr("blank_electric_field", tmp)) {
        for (int dir = 0; dir < 3; ++dir) {
            m_blank_electric_field[dir] = (tmp[dir] != 0);
        }
#if defined(WARPX_EM_TEY)
        m_blank_electric_field[1] = true;
#endif
    }

    parseNonlinearSolverParams(pp);
}

void ImplicitSolver::parseNonlinearSolverParams (const amrex::ParmParse& pp)
{

    pp.get("nonlinear_solver", m_nlsolver_type);
#ifdef AMREX_USE_PETSC
    // PETSc 3.26.1 fixed the host memory growth that the re-initialization works around.
    // Not PETSC_VERSION_GE(), which is always true on the PETSc main branch.
#   if PETSC_VERSION_MAJOR > 3 || (PETSC_VERSION_MAJOR == 3 && (PETSC_VERSION_MINOR > 26 || \
        (PETSC_VERSION_MINOR == 26 && PETSC_VERSION_SUBMINOR >= 1)))
    m_petsc_reinit_interval = 0;
#   endif
#endif
    const bool reinit_interval_set = pp.query("petsc_reinit_interval", m_petsc_reinit_interval);
#if defined(AMREX_USE_PETSC) && defined(PETSC_HAVE_KOKKOS)
    // PETSc uses Kokkos on the device (e.g. in PetscSF), and Kokkos cannot be initialized twice
    if (m_petsc_reinit_interval > 0) {
        if (reinit_interval_set) {
            ablastr::warn_manager::WMRecordWarning("ImplicitSolver",
                "implicit_evolve.petsc_reinit_interval is ignored: PETSc is built with Kokkos, "
                "which cannot be re-initialized.");
        }
        m_petsc_reinit_interval = 0;
    }
#else
    amrex::ignore_unused(reinit_interval_set);
#endif

    if (m_nlsolver_type == NonlinearSolverType::picard) {

        // Picard
        m_nlsolver = std::make_unique<PicardSolver<WarpXSolverVec,ImplicitSolver>>();
        m_max_particle_iterations = 1;
        m_particle_tolerance = 0.0;

    }
    else if (      (m_nlsolver_type == NonlinearSolverType::newton)
                || (m_nlsolver_type == NonlinearSolverType::petsc_snes) ) {

        // JFNK solvers
        if (m_nlsolver_type == NonlinearSolverType::newton) {
            m_nlsolver = std::make_unique<NewtonSolver<WarpXSolverVec,ImplicitSolver>>();
        } else {
#ifdef AMREX_USE_PETSC
            m_nlsolver = std::make_unique<PETScSNES<WarpXSolverVec,ImplicitSolver>>();
#else
            WARPX_ABORT_WITH_MESSAGE("ImplicitSolver::parseNonlinearSolverParams(): must compile with PETSc to use petsc_snes (AMREX_USE_PETSC must be defined)");
#endif
        }
        pp.query("max_particle_iterations", m_max_particle_iterations);
        pp.query("particle_tolerance", m_particle_tolerance);
        pp.query("particle_suborbits", m_particle_suborbits);
        pp.query("print_unconverged_particle_details", m_print_unconverged_particle_details);
        pp.query("suborbit_warning_threshold", m_suborbit_warning_threshold);
        pp.query("suborbit_statistics_interval", m_suborbit_statistics_interval);
        pp.query("use_mass_matrices_jacobian", m_use_mass_matrices_jacobian);
        pp.query("use_mass_matrices_pc", m_use_mass_matrices_pc);
        if (m_use_mass_matrices_jacobian || m_use_mass_matrices_pc) {
            m_use_mass_matrices = true;
        }
        if (m_use_mass_matrices_jacobian) {
            // Default m_skip_particle_picard_init to true if using suborbits
            if (m_particle_suborbits) { m_skip_particle_picard_init = true; }
            pp.query("skip_particle_picard_init", m_skip_particle_picard_init);
            pp.query("update_mass_matrices_newton_interval", m_update_mass_matrices_newton_interval);
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
                m_update_mass_matrices_newton_interval >= 0,
                "ImplicitSolver: updat_mass_matrices_newton_interval must be a non-negative integer");
        }
        if (m_use_mass_matrices_pc) {
            m_mass_matrices_pc_width = 1;
            pp.query("mass_matrices_pc_width", m_mass_matrices_pc_width);
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
                m_mass_matrices_pc_width >= 0,
                "ImplicitSolver: mass_matrices_pc_width must be a non-negative integer");
        }
        if ( (WarpX::current_deposition_algo == CurrentDepositionAlgo::Villasenor ||
              WarpX::current_deposition_algo == CurrentDepositionAlgo::Esirkepov) &&
             (WarpX::nox < 2) ) {
            std::stringstream warningMsg;
            warningMsg << "Particle-suppressed JFNK (e.g., theta-implicit evolve with newton nonlinear solver) ";
            warningMsg << "is being used with a charge-conserving deposition (esirkepov or villasenor) and particle_shape = 1.\n";
            warningMsg << "Some particle orbits may not converge!!!\n";
            warningMsg << "Consider using particle_shape > 1.\n";
            ablastr::warn_manager::WMRecordWarning("ImplicitSolver", warningMsg.str());
        }
    }
    else {
        WARPX_ABORT_WITH_MESSAGE(
            "invalid nonlinear_solver specified. Valid options are picard and newton.");
    }

}

void ImplicitSolver::CopyVectorField (warpx::fields::FieldType dst, warpx::fields::FieldType src)
{
    // Copy the MultiFabs in a VectorField
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        const ablastr::fields::VectorField src_vec = m_WarpX->m_fields.get_alldirs(src, lev);
        ablastr::fields::VectorField dst_vec = m_WarpX->m_fields.get_alldirs(dst, lev);
        for (int n = 0; n < 3; ++n) {
            amrex::MultiFab::Copy(*dst_vec[n], *src_vec[n], 0, 0, dst_vec[n]->nComp(), dst_vec[n]->nGrowVect());
        }
    }
}

void ImplicitSolver::SaveEoldMultifab ()
{
    // E_old multifab is needed for diagnostics and saving at checkpoints
    using warpx::fields::FieldType;
    CopyVectorField(FieldType::E_old, FieldType::Efield_fp);
}

std::unique_ptr<MatrixSolverOps<WarpXSolverVec>> ImplicitSolver::MakePCMatrixOps (ImplicitSolver* a_ops)
{
    auto ops = std::make_unique<MassMatrixSolverOps<WarpXSolverVec,ImplicitSolver>>();
    ops->Define(a_ops);
    return ops;
}

void ImplicitSolver::InitializeMassMatrices (int particle_shape)
{

    // Initializes the MassMatrices and MassMatrices_PC containers
    // The latter has a reduced number of elements that is used for the preconditioner.
    //
    // dJx = MassMatrices_xx*dEx + MassMatrices_xy*dEy + MassMatrices_xz*dEz
    // dJy = MassMatrices_yx*dEx + MassMatrices_yy*dEy + MassMatrices_yz*dEz
    // dJz = MassMatrices_zx*dEx + MassMatrices_zy*dEy + MassMatrices_zz*dEz

    // check that PC is being used by nonlinear solver
    if (m_use_mass_matrices_pc) {
        const PreconditionerType pc_type = m_nlsolver->GetPreconditionerType();
        if (pc_type == PreconditionerType::none) {
            m_use_mass_matrices_pc = false;
        }
        if (pc_type == PreconditionerType::pc_curl_curl_mlmg) {
            // This PC does not yet support off-diagonal mass matrix terms
            if (m_use_mass_matrices_pc) { m_mass_matrices_pc_width = 0; }
            else { m_mass_matrices_pc_width = -1; }
        }
    }

    using ablastr::fields::Direction;
    using warpx::fields::FieldType;

    // The mass matrices are deposited with the shape their stencil is sized for
    m_implicit_options.particle_shape = particle_shape;
    const int shape = particle_shape;
    const amrex::IntVect ngJ = m_WarpX->m_fields.get(FieldType::current_fp, Direction{0}, 0)->nGrowVect();
    const amrex::IntVect ngE = m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{0}, 0)->nGrowVect();

#if !defined(WARPX_DIM_RSPHERE)
    // Get nodal flags for each component of J
    const ablastr::fields::VectorField J = m_WarpX->m_fields.get_alldirs(FieldType::current_fp, 0);
    const amrex::IntVect Jx_nodal = J[0]->ixType().toIntVect();
    const amrex::IntVect Jy_nodal = J[1]->ixType().toIntVect();
    const amrex::IntVect Jz_nodal = J[2]->ixType().toIntVect();
#endif

    // Compute the total number of components for each mass matrices container.
    // This depends on the particle shape factor and the type of current deposition.
    int Nc_tot_xx = 1, Nc_tot_xy = 1, Nc_tot_xz = 1;
    int Nc_tot_yx = 1, Nc_tot_yy = 1, Nc_tot_yz = 1;
    int Nc_tot_zx = 1, Nc_tot_zy = 1, Nc_tot_zz = 1;
    if (m_use_mass_matrices) {
        if (m_use_mass_matrices_jacobian) {
            for (int dir=0; dir<AMREX_SPACEDIM; dir++) {
                WARPX_ALWAYS_ASSERT_WITH_MESSAGE( ngE[dir]>=ngJ[dir],
                    "Mass Matrices for Jacobian requires guard cells for E "
                    "to be at least as many as those for J.");
            }
        }

        if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Direct) {
            for (int dir=0; dir<AMREX_SPACEDIM; dir++) {
                m_ncomp_xx[dir] = 1 + 2*shape;
#if !defined(WARPX_DIM_RSPHERE)
                m_ncomp_xy[dir] = 1 + 2*shape + ( (Jx_nodal[dir] + Jy_nodal[dir]) % 2 );
                m_ncomp_xz[dir] = 1 + 2*shape + ( (Jx_nodal[dir] + Jz_nodal[dir]) % 2 );
                m_ncomp_yy[dir] = 1 + 2*shape;
                m_ncomp_yx[dir] = 1 + 2*shape + ( (Jy_nodal[dir] + Jx_nodal[dir]) % 2 );
                m_ncomp_yz[dir] = 1 + 2*shape + ( (Jy_nodal[dir] + Jz_nodal[dir]) % 2 );
                m_ncomp_zz[dir] = 1 + 2*shape;
                m_ncomp_zx[dir] = 1 + 2*shape + ( (Jz_nodal[dir] + Jx_nodal[dir]) % 2 );
                m_ncomp_zy[dir] = 1 + 2*shape + ( (Jz_nodal[dir] + Jy_nodal[dir]) % 2 );
#endif
                Nc_tot_xx *= m_ncomp_xx[dir];
                Nc_tot_xy *= m_ncomp_xy[dir];
                Nc_tot_xz *= m_ncomp_xz[dir];
                Nc_tot_yx *= m_ncomp_yx[dir];
                Nc_tot_yy *= m_ncomp_yy[dir];
                Nc_tot_yz *= m_ncomp_yz[dir];
                Nc_tot_zx *= m_ncomp_zx[dir];
                Nc_tot_zy *= m_ncomp_zy[dir];
                Nc_tot_zz *= m_ncomp_zz[dir];
            }
        }
        else if (WarpX::current_deposition_algo == CurrentDepositionAlgo::Villasenor) {
#ifdef WARPX_DIM_3D
            if (m_use_mass_matrices_jacobian) {
                WARPX_ABORT_WITH_MESSAGE(
                    "ImplicitSolver: Mass matrices for Jacobian with Villasenor deposition "
                    "is not yet implemented in 3D. Use algo.current_deposition = direct.");
            }
            else if (m_use_mass_matrices_pc && m_mass_matrices_pc_width > 0) {
                WARPX_ABORT_WITH_MESSAGE(
                    "ImplicitSolver: Mass matrices pc width > 0 with the "
                    "Villasenor deposition in 3D is not yet supported. "
                    "Set implicit_evolve.mass_matrices_pc_width = 0.");
            }
#else
            const int max_grid_crossings = WarpX::particle_max_grid_crossings;
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(max_grid_crossings > 0,
                "Mass matrices with Villasenor deposition require "
                "particles.max_grid_crossings > 0 for both Jacobian and preconditioner use.");
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
                max_grid_crossings <= WarpX::villasenor_mass_matrices_max_grid_crossings,
                "Mass matrices with Villasenor deposition require "
                "particles.max_grid_crossings <= WarpX::villasenor_mass_matrices_max_grid_crossings "
                "for both Jacobian and preconditioner use.");
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                WARPX_ALWAYS_ASSERT_WITH_MESSAGE(ngJ[dir] >= shape / 2 + max_grid_crossings,
                    "Mass matrices with Villasenor deposition require at least "
                    "particle_shape / 2 + particles.max_grid_crossings guard cells for J "
                    "in each direction for both Jacobian and preconditioner use.");
            }
#endif
            // Comment on direction-dependent number of mass matrices components
            // set below for charge-conserving Villasenor deposition:
            // 1 + 2*(shape - 1) (both comps centered)
            // 0 + 2*shape       (mixed nodal/centered comps)
            // 1 + 2*shape       (both comps nodal)
#if defined(WARPX_DIM_1D_Z)
            // x and y are nodal, z is centered
            m_ncomp_xx[0] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_xy[0] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_xz[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yx[0] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yy[0] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yz[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zx[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zy[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zz[0] = 1 + 2*(shape-1) + 2*max_grid_crossings;
#elif defined(WARPX_DIM_RSPHERE) || defined(WARPX_DIM_RCYLINDER)
            // x is centered, y and z are nodal
            m_ncomp_xx[0] = 1 + 2*(shape-1) + 2*max_grid_crossings;
#if defined(WARPX_DIM_RCYLINDER)
            m_ncomp_xy[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_xz[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yx[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yy[0] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yz[0] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zx[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zy[0] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zz[0] = 1 + 2*shape + 2*max_grid_crossings;
#endif
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
            // dir = 0: x is centered, y and z are nodal
            m_ncomp_xx[0] = 1 + 2*(shape-1) + 2*max_grid_crossings;
            m_ncomp_xy[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_xz[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yx[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yy[0] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yz[0] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zx[0] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zy[0] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zz[0] = 1 + 2*shape + 2*max_grid_crossings;
            // dir = 1: x and y are nodal, z is centered
            m_ncomp_xx[1] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_xy[1] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_xz[1] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yx[1] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yy[1] = 1 + 2*shape + 2*max_grid_crossings;
            m_ncomp_yz[1] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zx[1] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zy[1] = 0 + 2*shape + 2*max_grid_crossings;
            m_ncomp_zz[1] = 1 + 2*(shape-1) + 2*max_grid_crossings;
#elif defined(WARPX_DIM_3D)
            m_ncomp_xx = amrex::IntVect{1};
            m_ncomp_yy = amrex::IntVect{1};
            m_ncomp_zz = amrex::IntVect{1};
#endif
            for (int dir=0; dir<AMREX_SPACEDIM; dir++) {
                Nc_tot_xx *= m_ncomp_xx[dir];
                Nc_tot_xy *= m_ncomp_xy[dir];
                Nc_tot_xz *= m_ncomp_xz[dir];
                Nc_tot_yx *= m_ncomp_yx[dir];
                Nc_tot_yy *= m_ncomp_yy[dir];
                Nc_tot_yz *= m_ncomp_yz[dir];
                Nc_tot_zx *= m_ncomp_zx[dir];
                Nc_tot_zy *= m_ncomp_zy[dir];
                Nc_tot_zz *= m_ncomp_zz[dir];
            }
        }
        else {
            WARPX_ABORT_WITH_MESSAGE("Mass matrices can only be used with Direct and Villasenor depositions.");
        }
    }

    int ncomp_tot_pc_xx = 1;
#if defined(WARPX_DIM_RSPHERE)
    int ncomp_tot_pc_yy = 0;
    int ncomp_tot_pc_zz = 0;
#else
    int ncomp_tot_pc_yy = 1;
    int ncomp_tot_pc_zz = 1;
#endif
    const int ncomp_dir_pc = m_use_mass_matrices_pc ? 1 + 2*m_mass_matrices_pc_width : 1;
    for (int dir=0; dir<AMREX_SPACEDIM; dir++) {
        m_ncomp_pc_xx[dir] = std::min(m_ncomp_xx[dir], ncomp_dir_pc);
        ncomp_tot_pc_xx *= m_ncomp_pc_xx[dir];
#if !defined(WARPX_DIM_RSPHERE)
#if defined(WARPX_EM_TEY)
        m_ncomp_pc_yy[dir] = 1;
#else
        m_ncomp_pc_yy[dir] = std::min(m_ncomp_yy[dir], ncomp_dir_pc);
#endif
        m_ncomp_pc_zz[dir] = std::min(m_ncomp_zz[dir], ncomp_dir_pc);
        ncomp_tot_pc_yy *= m_ncomp_pc_yy[dir];
        ncomp_tot_pc_zz *= m_ncomp_pc_zz[dir];
#endif
    }

    if (!m_use_mass_matrices_jacobian) {
        // Store only the selected diagonal stencil when mass matrices are used for the PC alone.
        m_ncomp_xx = m_ncomp_pc_xx;
        m_ncomp_yy = m_ncomp_pc_yy;
        m_ncomp_zz = m_ncomp_pc_zz;
        m_ncomp_xy = amrex::IntVect{0};
        m_ncomp_xz = amrex::IntVect{0};
        m_ncomp_yx = amrex::IntVect{0};
        m_ncomp_yz = amrex::IntVect{0};
        m_ncomp_zx = amrex::IntVect{0};
        m_ncomp_zy = amrex::IntVect{0};
        Nc_tot_xx = ncomp_tot_pc_xx;
        Nc_tot_yy = ncomp_tot_pc_yy;
        Nc_tot_zz = ncomp_tot_pc_zz;
        Nc_tot_xy = 0;
        Nc_tot_xz = 0;
        Nc_tot_yx = 0;
        Nc_tot_yz = 0;
        Nc_tot_zx = 0;
        Nc_tot_zy = 0;
    }

#if defined(WARPX_EM_TEY)
    for (int dir=0; dir<AMREX_SPACEDIM; dir++) {
        m_ncomp_xy[dir] = 0;
        m_ncomp_yx[dir] = 0;
        m_ncomp_yy[dir] = 0;
        m_ncomp_yz[dir] = 0;
        m_ncomp_zy[dir] = 0;
    }
    Nc_tot_xy = 0;
    Nc_tot_yx = 0;
    Nc_tot_yy = 0;
    Nc_tot_yz = 0;
    Nc_tot_zy = 0;
#endif

    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        const auto& ba_Jx = m_WarpX->m_fields.get(FieldType::current_fp, Direction{0}, lev)->boxArray();
        const auto& ba_Jy = m_WarpX->m_fields.get(FieldType::current_fp, Direction{1}, lev)->boxArray();
        const auto& ba_Jz = m_WarpX->m_fields.get(FieldType::current_fp, Direction{2}, lev)->boxArray();
        const auto& dm = m_WarpX->m_fields.get(FieldType::current_fp, Direction{0}, lev)->DistributionMap();
        //
        if (m_use_mass_matrices_jacobian) {
            m_WarpX->m_fields.alloc_init(FieldType::Efield_fp_save, Direction{0}, lev, ba_Jx, dm, 1, ngE, 0.0_rt);
            m_WarpX->m_fields.alloc_init(FieldType::Efield_fp_save, Direction{1}, lev, ba_Jy, dm, 1, ngE, 0.0_rt);
            m_WarpX->m_fields.alloc_init(FieldType::Efield_fp_save, Direction{2}, lev, ba_Jz, dm, 1, ngE, 0.0_rt);
        }
        //
        m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_X, Direction{0}, lev, ba_Jx, dm, Nc_tot_xx, ngJ, 0.0_rt);
        m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_X, Direction{1}, lev, ba_Jx, dm, Nc_tot_xy, ngJ, 0.0_rt);
        m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_X, Direction{2}, lev, ba_Jx, dm, Nc_tot_xz, ngJ, 0.0_rt);
        //
        m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_Y, Direction{0}, lev, ba_Jy, dm, Nc_tot_yx, ngJ, 0.0_rt);
        m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_Y, Direction{1}, lev, ba_Jy, dm, Nc_tot_yy, ngJ, 0.0_rt);
        m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_Y, Direction{2}, lev, ba_Jy, dm, Nc_tot_yz, ngJ, 0.0_rt);
        //
        m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_Z, Direction{0}, lev, ba_Jz, dm, Nc_tot_zx, ngJ, 0.0_rt);
        m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_Z, Direction{1}, lev, ba_Jz, dm, Nc_tot_zy, ngJ, 0.0_rt);
        m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_Z, Direction{2}, lev, ba_Jz, dm, Nc_tot_zz, ngJ, 0.0_rt);
        //
        if (m_use_mass_matrices_pc) {
            m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_PC, Direction{0}, lev, ba_Jx, dm, ncomp_tot_pc_xx, ngJ, 0.0_rt);
            m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_PC, Direction{1}, lev, ba_Jy, dm, ncomp_tot_pc_yy, ngJ, 0.0_rt);
            m_WarpX->m_fields.alloc_init(FieldType::MassMatrices_PC, Direction{2}, lev, ba_Jz, dm, ncomp_tot_pc_zz, ngJ, 0.0_rt);
        }
    }

    // Set the pointer to mass matrix MultiFab
    if (m_use_mass_matrices_pc) {
        for (int lev = 0; lev < m_num_amr_levels; ++lev) {
            m_mmpc_mfarrvec.push_back(m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_PC, lev));
        }
    }

}

void ImplicitSolver::InitializeImplicitOptions ()
{
    // Called after mass-matrix allocation has finalized the component counts.
    m_implicit_options.max_particle_iterations = m_max_particle_iterations;
    m_implicit_options.particle_tolerance = m_particle_tolerance;
    m_implicit_options.print_unconverged_particle_details = m_print_unconverged_particle_details;
    m_implicit_options.use_mass_matrices_jacobian = m_use_mass_matrices_jacobian;
    m_implicit_options.ncomp_xx = m_ncomp_xx;
    m_implicit_options.ncomp_yy = m_ncomp_yy;
    m_implicit_options.ncomp_zz = m_ncomp_zz;
}

void ImplicitSolver::PreLinearSolve (const bool update_pc,
                                     const int nl_iter)
{
    BL_PROFILE("ImplicitSolver::PreLinearSolve()");

    const bool update_jacobian = (nl_iter == 0) || (m_update_mass_matrices_newton_interval > 0
                                  && nl_iter % m_update_mass_matrices_newton_interval == 0);

    const bool deposit_mm = (m_use_mass_matrices_jacobian && update_jacobian) ||
                            (m_use_mass_matrices_pc && update_pc);

    if (deposit_mm) {
        // Match the field-evaluation time used by ComputeRHS for this substep.
        ImplicitOptions options = m_implicit_options;
        options.field_time = m_field_time;
        m_WarpX->DepositMassMatrices(m_dt, options);
        FinishMassMatricesDeposition();
    }

    if (m_use_mass_matrices_jacobian) {
        SaveE();
    }

    if (m_use_mass_matrices_pc && update_pc) {
        SyncMassMatricesPCAndApplyBCs();
        const amrex::Real theta_dt = m_theta*m_dt;
        SetMassMatricesForPC(theta_dt);
    }

}

void ImplicitSolver::PreRHSOp (const amrex::Real a_cur_time,
                               const int         a_nl_iter,
                               const bool        a_from_jacobian,
                               const amrex::Real a_dt_scale)
{
    BL_PROFILE("ImplicitSolver::PreRHSOp()");

    using warpx::fields::FieldType;

    if (WarpX::use_filter) {
        const int finest_level = 0;
        m_WarpX->ApplyFilterMF(m_WarpX->m_fields.get_mr_levels_alldirs(FieldType::Efield_fp, finest_level), 0);
    }

    // Advance the particle positions by 1/2 dt,
    // particle velocities by dt, then take average of old and new v,
    // deposit currents, giving J at n+1/2
    // This uses Efield_fp and Bfield_fp, the field at n+1/2 from the previous iteration.
    const bool skip_deposition = false;

    // Copy stable options, then set values specific to this RHS evaluation.
    ImplicitOptions options = m_implicit_options;
    options.field_time = a_cur_time;
    options.linear_stage_of_jfnk = a_from_jacobian;
    options.evolve_suborbit_particles_only = false;

    if (a_nl_iter == 0 && !a_from_jacobian &&
        m_use_mass_matrices_jacobian && m_skip_particle_picard_init) {
        // Only do a single Picard iteration for particles on the initial Newton step.
        options.max_particle_iterations = 1;
        options.particle_tolerance = 0.0;
    }

    if (m_use_mass_matrices_jacobian && a_from_jacobian) { // Called from linear stage of JFNK
                                                           // and using mass matrices for Jacobian
        if (m_particle_suborbits) {
            options.evolve_suborbit_particles_only = true;
            m_WarpX->PushParticlesandDeposit(a_cur_time, skip_deposition, PositionPushType::Full,
                                             MomentumPushType::Full, a_dt_scale, &options);
        }
        const bool J_from_MM_only = !options.evolve_suborbit_particles_only;
        ComputeJfromMassMatrices(J_from_MM_only);
    }
    else { // Conventional particle-suppressed JFNK
        m_WarpX->PushParticlesandDeposit(a_cur_time, skip_deposition, PositionPushType::Full,
                                         MomentumPushType::Full, a_dt_scale, &options);
        CumulateJ();
    }

    m_WarpX->SyncCurrentAndRho(); // Sum guard cells
    m_WarpX->FinalizeRho(); // Apply BCs to rho, then apply inverse volume scaling
    m_WarpX->FinalizeJ();   // Apply Bcs to J, then apply inverse volume scaling

}

void ImplicitSolver::SyncMassMatricesPCAndApplyBCs ()
{
    using ablastr::fields::Direction;
    using warpx::fields::FieldType;

    // Copy the retained mass-matrix stencil components into the PC containers.

    const int diag_comp_xx = (AMREX_D_TERM(m_ncomp_xx[0],*m_ncomp_xx[1],*m_ncomp_xx[2])-1)/2;
    const int diag_comp_zz = (AMREX_D_TERM(m_ncomp_zz[0],*m_ncomp_zz[1],*m_ncomp_zz[2])-1)/2;
    amrex::GpuArray<int,3> MM_ncomp_xx = {1, 1, 1};
    amrex::GpuArray<int,3> MM_ncomp_zz = {1, 1, 1};
    amrex::GpuArray<int,3> MM_PC_ncomp_xx = {1, 1, 1};
#if !defined(WARPX_EM_TEY)
    const int diag_comp_yy = (AMREX_D_TERM(m_ncomp_yy[0],*m_ncomp_yy[1],*m_ncomp_yy[2])-1)/2;
    amrex::GpuArray<int,3> MM_ncomp_yy = {1, 1, 1};
    amrex::GpuArray<int,3> MM_PC_ncomp_yy = {1, 1, 1};
    amrex::GpuArray<int,3> MM_PC_width_yy = {0, 0, 0};
#endif
    amrex::GpuArray<int,3> MM_PC_ncomp_zz = {1, 1, 1};
    amrex::GpuArray<int,3> MM_PC_width_xx = {0, 0, 0};
    amrex::GpuArray<int,3> MM_PC_width_zz = {0, 0, 0};
    for (int dir = 0; dir < AMREX_SPACEDIM; dir++) {
        MM_ncomp_xx[dir]     = m_ncomp_xx[dir];
        MM_ncomp_zz[dir]     = m_ncomp_zz[dir];
        MM_PC_ncomp_xx[dir]  = m_ncomp_pc_xx[dir];
        MM_PC_ncomp_zz[dir]  = m_ncomp_pc_zz[dir];
        MM_PC_width_xx[dir]  = (m_ncomp_pc_xx[dir] - 1)/2;
        MM_PC_width_zz[dir]  = (m_ncomp_pc_zz[dir] - 1)/2;
#if !defined(WARPX_EM_TEY)
        MM_ncomp_yy[dir]     = m_ncomp_yy[dir];
        MM_PC_ncomp_yy[dir]  = m_ncomp_pc_yy[dir];
        MM_PC_width_yy[dir]  = (m_ncomp_pc_yy[dir] - 1)/2;
#endif
    }
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {

        const amrex::MultiFab* MM_xx = m_WarpX->m_fields.get(FieldType::MassMatrices_X, Direction{0}, lev);
#if !defined(WARPX_EM_TEY)
        const amrex::MultiFab* MM_yy = m_WarpX->m_fields.get(FieldType::MassMatrices_Y, Direction{1}, lev);
#endif
        const amrex::MultiFab* MM_zz = m_WarpX->m_fields.get(FieldType::MassMatrices_Z, Direction{2}, lev);
        ablastr::fields::VectorField MM_PC = m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_PC, lev);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(*MM_PC[0], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const Sxx = MM_xx->const_array(mfi);
            auto const Szz = MM_zz->const_array(mfi);
#if !defined(WARPX_EM_TEY)
            auto const Syy = MM_yy->const_array(mfi);
            auto const Syy_pc = MM_PC[1]->array(mfi);
#endif
            auto const Sxx_pc = MM_PC[0]->array(mfi);
            auto const Szz_pc = MM_PC[2]->array(mfi);

            // Include guard cells at grid-box edges without overlapping interior tiles.
            const amrex::Box bx = mfi.tilebox(MM_PC[0]->ixType().toIntVect(), MM_xx->nGrowVect());
#if !defined(WARPX_EM_TEY)
            const amrex::Box by = mfi.tilebox(MM_PC[1]->ixType().toIntVect(), MM_yy->nGrowVect());
#endif
            const amrex::Box bz = mfi.tilebox(MM_PC[2]->ixType().toIntVect(), MM_zz->nGrowVect());

            // Decode each PC component into its centered stencil offset in the source matrix.
            // All three diagonal blocks and all retained components share one kernel launch.
            amrex::ParallelFor(
                bx, MM_PC[0]->nComp(), [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
                {
                    const int ii = n % MM_PC_ncomp_xx[0] - MM_PC_width_xx[0];
                    const int jj = (n / MM_PC_ncomp_xx[0]) % MM_PC_ncomp_xx[1] - MM_PC_width_xx[1];
                    const int kk = n / (MM_PC_ncomp_xx[0]*MM_PC_ncomp_xx[1]) - MM_PC_width_xx[2];
                    const int src_comp = diag_comp_xx + ii + MM_ncomp_xx[0]*(jj + MM_ncomp_xx[1]*kk);
                    Sxx_pc(i,j,k,n) = Sxx(i,j,k,src_comp);
                },
#if !defined(WARPX_EM_TEY)
                by, MM_PC[1]->nComp(), [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
                {
                    const int ii = n % MM_PC_ncomp_yy[0] - MM_PC_width_yy[0];
                    const int jj = (n / MM_PC_ncomp_yy[0]) % MM_PC_ncomp_yy[1] - MM_PC_width_yy[1];
                    const int kk = n / (MM_PC_ncomp_yy[0]*MM_PC_ncomp_yy[1]) - MM_PC_width_yy[2];
                    const int src_comp = diag_comp_yy + ii + MM_ncomp_yy[0]*(jj + MM_ncomp_yy[1]*kk);
                    Syy_pc(i,j,k,n) = Syy(i,j,k,src_comp);
                },
#endif
                bz, MM_PC[2]->nComp(), [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
                {
                    const int ii = n % MM_PC_ncomp_zz[0] - MM_PC_width_zz[0];
                    const int jj = (n / MM_PC_ncomp_zz[0]) % MM_PC_ncomp_zz[1] - MM_PC_width_zz[1];
                    const int kk = n / (MM_PC_ncomp_zz[0]*MM_PC_ncomp_zz[1]) - MM_PC_width_zz[2];
                    const int src_comp = diag_comp_zz + ii + MM_ncomp_zz[0]*(jj + MM_ncomp_zz[1]*kk);
                    Szz_pc(i,j,k,n) = Szz(i,j,k,src_comp);
                });
        }

    }

    // Sum raw coefficients, fold boundaries, then apply inverse-volume scaling
    // using each destination current row's volume factor.
    m_WarpX->SyncMassMatricesPC();

    // Apply BCs to MassMatrices_PC
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        ablastr::fields::VectorField MM_PC = m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_PC, lev);
        m_WarpX->ApplyDiagonalMassMatricesBoundary(lev, MM_PC[0], MM_PC[1], MM_PC[2],
            m_ncomp_pc_xx, m_ncomp_pc_yy, m_ncomp_pc_zz, PatchType::fine);
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        m_WarpX->ApplyInverseVolumeScalingToMassMatricesPC(MM_PC[0], MM_PC[1], MM_PC[2], lev);
#endif
    }
}

amrex::Real ImplicitSolver::GetCurlCurlCoefficient (const amrex::Real a_dt) const
{
    const amrex::Real theta_c_dt = GetThetaForPC() * a_dt * PhysConst::c;
    return theta_c_dt * theta_c_dt / m_WarpX->getEpsilonR();
}

void ImplicitSolver::SetMassMatricesForPC ( const amrex::Real a_theta_dt )
{

    using namespace amrex::literals;
    using ablastr::fields::Direction;
    using warpx::fields::FieldType;

    // Scale the current response by c^2*mu0*theta*dt/epsilon_r for Ampere's law.
    // Add one to diagonal terms when using the curl_curl_mlmg pc_type.
    // The pc_type petsc already has the one from the curl curl operator
    // Note: This should be done after Sync/communication has been called

    const amrex::Real pc_factor = PhysConst::c2 * PhysConst::mu0 * a_theta_dt / m_WarpX->getEpsilonR();
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        amrex::MultiFab* MMxx_PC = m_WarpX->m_fields.get(FieldType::MassMatrices_PC, Direction{0}, lev);
        MMxx_PC->mult(pc_factor, 0, MMxx_PC->nComp());
#if !defined(WARPX_DIM_RSPHERE)
#if !defined(WARPX_EM_TEY)
        amrex::MultiFab* MMyy_PC = m_WarpX->m_fields.get(FieldType::MassMatrices_PC, Direction{1}, lev);
        MMyy_PC->mult(pc_factor, 0, MMyy_PC->nComp());
#endif
        amrex::MultiFab* MMzz_PC = m_WarpX->m_fields.get(FieldType::MassMatrices_PC, Direction{2}, lev);
        MMzz_PC->mult(pc_factor, 0, MMzz_PC->nComp());
#endif
        const PreconditionerType pc_type = m_nlsolver->GetPreconditionerType();
        if (pc_type == PreconditionerType::pc_curl_curl_mlmg) {
            // Need to add 1 to the diagonal terms for the curl_curl pc
            const int diag_comp_Mxx = (MMxx_PC->nComp()-1)/2;
            MMxx_PC->plus(1.0_rt, diag_comp_Mxx, 1, 0);
#if !defined(WARPX_DIM_RSPHERE)
#if !defined(WARPX_EM_TEY)
            const int diag_comp_Myy = (MMyy_PC->nComp()-1)/2;
            MMyy_PC->plus(1.0_rt, diag_comp_Myy, 1, 0);
#endif
            const int diag_comp_Mzz = (MMzz_PC->nComp()-1)/2;
            MMzz_PC->plus(1.0_rt, diag_comp_Mzz, 1, 0);
#endif
        }
    }

}

namespace
{
    /**
     * \brief Fill the upper half of the stencil of a diagonal mass matrix at cell (i,j,k)
     *        from its deposited lower half.
     *
     * The diagonal mass matrices (i.e. Sxx, Syy, Szz) are symmetric:
     * S(iv, d) = S(iv + d, -d), where d = (ii,jj,kk)
     * is the stencil offset of the E node from the J node, stored as component of S
     * c = (ii + width[0]) + ncomp[0]*((jj + width[1]) + ncomp[1]*(kk + width[2])).
     * The deposition kernels in MassMatricesDeposition.H only deposit the lower half of the
     * stencil (ii + jj + kk < 0, or ii + jj + kk == 0 with jj <= 0); the upper half is copied
     * here. The components written (upper half) are disjoint from the components read (lower
     * half), so the copy can be done in place and the iterations over cells are independent
     * (see issue #7097).
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void FoldMassMatrix (int i, int j, int k,
                         amrex::Array4<amrex::Real> const& S, amrex::Box const& Sb,
                         amrex::GpuArray<int,3> const& ncomp, amrex::GpuArray<int,3> const& width)
    {
        amrex::ignore_unused(j, k);
        const int ncomp_tot = ncomp[0]*ncomp[1]*ncomp[2];
        const amrex::IntVect iv_dst(AMREX_D_DECL(i,j,k));
        // Loop over the storage indices (c0,c1,c2) in S; (ii,jj,kk) is the corresponding
        // offset of the E node from the J node; each can go from -width[dir] to +width[dir]
        for (int c2 = 0; c2 < ncomp[2]; ++c2) {
            const int kk = c2 - width[2];
            for (int c1 = 0; c1 < ncomp[1]; ++c1) {
                const int jj = c1 - width[1];
                for (int c0 = 0; c0 < ncomp[0]; ++c0) {
                    const int ii = c0 - width[0];
                    // Skip the lower half (already written by the deposition kernel); the upper
                    // half (not yet written) is filled in by symmetry below
                    const int sum = ii + jj + kk;
                    if (sum < 0 || (sum == 0 && jj <= 0)) { continue; }
                    // Mirror entry to copy from: S(iv_dst, d) = S(iv_dst + d, -d)
                    const amrex::IntVect iv_src = iv_dst + amrex::IntVect(AMREX_D_DECL(ii,jj,kk));
                    // Skip if the mirror node is outside this box (nothing to copy from)
                    if (!Sb.contains(iv_src)) { continue; }
                    const int dst_comp = c0 + ncomp[0]*(c1 + ncomp[1]*c2);
                    // Copy from the component of offset -d
                    S(iv_dst, dst_comp) = S(iv_src, ncomp_tot - 1 - dst_comp);
                }
            }
        }
    }
}

#if defined(WARPX_EM_TEY)
void ImplicitSolver::CopyMassMatrixXZToZX ()
{
    BL_PROFILE("ImplicitSolver::CopyMassMatrixXZToZX()");

    using warpx::fields::FieldType;

    amrex::GpuArray<int,3> ncomp = {1,1,1};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        // Off-diagonal containers have no components when only the PC is deposited.
        if (m_ncomp_xz[dir] == 0) { return; }
        AMREX_ALWAYS_ASSERT(m_ncomp_xz[dir] == m_ncomp_zx[dir]);
        ncomp[dir] = m_ncomp_zx[dir];
    }
    const int ncomp_tot = ncomp[0]*ncomp[1]*ncomp[2];

    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        const auto SX = m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_X, lev);
        const auto SZ = m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_Z, lev);
        const amrex::IntVect x_nodal = SX[2]->ixType().toIntVect();
        const amrex::IntVect z_nodal = SZ[0]->ixType().toIntVect();
        amrex::GpuArray<int,3> offset_zx = {0,0,0};
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            offset_zx[dir] = (z_nodal[dir] > x_nodal[dir])
                ? ncomp[dir]/2 : (ncomp[dir]-1)/2;
        }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(*SZ[0], false); mfi.isValid(); ++mfi) {
            const auto Sxz = SX[2]->const_array(mfi);
            const auto Szx = SZ[0]->array(mfi);
            amrex::Box Sxz_box = amrex::convert(mfi.validbox(), SX[2]->ixType());
            Sxz_box.grow(SX[2]->nGrowVect());
            const amrex::Box Szx_box = mfi.fabbox();

            // Szx(q,c) = -Sxz(q + c - offset_zx, reversed(c)).
            // The shifted Ex column becomes the source Jx row. Reversing each
            // stencil index gives its Ez column at the original destination Jz row,
            // since offset_xz + offset_zx = ncomp - 1 in each direction.
            // Distinct arrays and one write per entry make these iterations independent.
            amrex::ParallelFor(Szx_box, ncomp_tot,
                [=] AMREX_GPU_DEVICE (int i, int j, int k, int c)
            {
                amrex::ignore_unused(j, k);
                const int c0 = c % ncomp[0];
                const int c1 = (c / ncomp[0]) % ncomp[1];
                const int c2 = c / (ncomp[0]*ncomp[1]);
                const int ii = c0 - offset_zx[0];
                [[maybe_unused]] const int jj = c1 - offset_zx[1];
                [[maybe_unused]] const int kk = c2 - offset_zx[2];
                const amrex::IntVect iv_dst(AMREX_D_DECL(i,j,k));
                const amrex::IntVect iv_src = iv_dst
                    + amrex::IntVect(AMREX_D_DECL(ii,jj,kk));
                // As in FoldMassMatrix, skip entries with no local source row.
                if (!Sxz_box.contains(iv_src)) { return; }
                Szx(iv_dst, c) = -Sxz(iv_src, ncomp_tot - 1 - c);
            });
        }
    }
}
#endif

void ImplicitSolver::FinishMassMatricesDeposition ()
{
    BL_PROFILE("ImplicitSolver::FinishMassMatricesDeposition()");

    // The full MM deposit routines take advantage of symmetry for the diagonal mass
    // matrices to only deposit half of the values. The remainder are computed
    // via copy here in this routine (see FoldMassMatrix).

    // The full mass-matrix deposit leaves some diagonal-stencil components
    // to be filled by symmetry in FoldMassMatrix. The PC-only deposit writes
    // every retained stencil component directly, so no fold is needed.
    if (!m_use_mass_matrices_jacobian) { return; }

    using warpx::fields::FieldType;

    amrex::GpuArray<int,3> ncomp_xx = {1,1,1};
    amrex::GpuArray<int,3> ncomp_zz = {1,1,1};
    amrex::GpuArray<int,3> Sxx_width = {0,0,0};
    amrex::GpuArray<int,3> Szz_width = {0,0,0};
#if !defined(WARPX_EM_TEY)
    amrex::GpuArray<int,3> ncomp_yy = {1,1,1};
    amrex::GpuArray<int,3> Syy_width = {0,0,0};
#endif
    for (int dir = 0; dir < AMREX_SPACEDIM; dir++) {
        ncomp_xx[dir] = m_ncomp_xx[dir];
        ncomp_zz[dir] = m_ncomp_zz[dir];
        Sxx_width[dir] = (ncomp_xx[dir] - 1)/2;
        Szz_width[dir] = (ncomp_zz[dir] - 1)/2;
#if !defined(WARPX_EM_TEY)
        ncomp_yy[dir] = m_ncomp_yy[dir];
        Syy_width[dir] = (ncomp_yy[dir] - 1)/2;
#endif
    }

    for (int lev = 0; lev < m_num_amr_levels; ++lev) {

        ablastr::fields::VectorField SX = m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_X, lev);
#if !defined(WARPX_EM_TEY)
        ablastr::fields::VectorField SY = m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_Y, lev);
#endif
        ablastr::fields::VectorField SZ = m_WarpX->m_fields.get_alldirs(FieldType::MassMatrices_Z, lev);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( amrex::MFIter mfi(*SX[0], false); mfi.isValid(); ++mfi )
        {

            amrex::Array4<amrex::Real> const& Sxx = SX[0]->array(mfi);
            amrex::Array4<amrex::Real> const& Szz = SZ[2]->array(mfi);

            // Use grown boxes here with all S guard cells
            amrex::Box Sbx = amrex::convert(mfi.validbox(),SX[0]->ixType());
            amrex::Box Sbz = amrex::convert(mfi.validbox(),SZ[2]->ixType());
            Sbx.grow(SX[0]->nGrowVect());
            Sbz.grow(SZ[2]->nGrowVect());

#if !defined(WARPX_EM_TEY)
            amrex::Array4<amrex::Real> const& Syy = SY[1]->array(mfi);
            amrex::Box Sby = amrex::convert(mfi.validbox(),SY[1]->ixType());
            Sby.grow(SY[1]->nGrowVect());
#endif

#if defined(WARPX_EM_TEY)
            amrex::ParallelFor( Sbx, Sbz,
#else
            amrex::ParallelFor( Sbx, Sby, Sbz,
#endif

                [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                FoldMassMatrix(i, j, k, Sxx, Sbx, ncomp_xx, Sxx_width);
            },
#if !defined(WARPX_EM_TEY)
                [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                FoldMassMatrix(i, j, k, Syy, Sby, ncomp_yy, Syy_width);
            },
#endif
                [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                FoldMassMatrix(i, j, k, Szz, Sbz, ncomp_zz, Szz_width);
            });
        }
    }

#if defined(WARPX_EM_TEY) && !defined(WARPX_DIM_3D)
    CopyMassMatrixXZToZX();
#endif
}

void ImplicitSolver::PrintBaseImplicitSolverParameters () const
{
    amrex::Print() << "Blank x-electric field:              " << (m_blank_electric_field[0] ? "true":"false") << "\n";
    amrex::Print() << "Blank y-electric field:              " << (m_blank_electric_field[1] ? "true":"false") << "\n";
    amrex::Print() << "Blank z-electric field:              " << (m_blank_electric_field[2] ? "true":"false") << "\n";
    amrex::Print() << "max particle iterations:             " << m_max_particle_iterations << "\n";
    amrex::Print() << "particle relative tolerance:         " << m_particle_tolerance << "\n";
    amrex::Print() << "use particle suborbits:              " << (m_particle_suborbits ? "true":"false") << "\n";
    if (m_particle_suborbits) {
        amrex::Print() << "suborbit warning threshold:          " << m_suborbit_warning_threshold << "\n";
        amrex::Print() << "suborbit statistics interval:        " << m_suborbit_statistics_interval << "\n";
        amrex::Print() << "print unconverged particle details:  " << (m_print_unconverged_particle_details ? "true":"false") << "\n";
    }
    amrex::Print() << "Nonlinear solver type:               " << amrex::getEnumNameString(m_nlsolver_type) << "\n";
    if ( (m_nlsolver_type == NonlinearSolverType::newton)
      || (m_nlsolver_type == NonlinearSolverType::petsc_snes) ) {
        amrex::Print() << "use mass matrices:                   " << (m_use_mass_matrices ? "true":"false") << "\n";
        if (m_use_mass_matrices) {
            amrex::Print() << "    for jacobian calc:   " << (m_use_mass_matrices_jacobian ? "true":"false") << "\n";
            if (m_use_mass_matrices_jacobian) {
                amrex::Print() << "        skip particle picard init:  " << (m_skip_particle_picard_init ? "true":"false") << "\n";
                amrex::Print() << "        update mass matrices newton interval:  " << m_update_mass_matrices_newton_interval << "\n";
            }
            amrex::Print() << "    for preconditioner:  " << (m_use_mass_matrices_pc ? "true":"false") << "\n";
            if (m_use_mass_matrices_pc) {
                amrex::Print() << "    mass matrices pc width:  " << m_mass_matrices_pc_width << "\n";
            }
            amrex::Print() << "    ncomp_xx:  " << m_ncomp_xx << ";  ncomp_pc_xx:  " << m_ncomp_pc_xx << "\n";
            amrex::Print() << "    ncomp_xy:  " << m_ncomp_xy << ";  ncomp_pc_xy:  " << amrex::IntVect(0) << "\n";
            amrex::Print() << "    ncomp_xz:  " << m_ncomp_xz << ";  ncomp_pc_xz:  " << amrex::IntVect(0) << "\n";
            amrex::Print() << "    ncomp_yx:  " << m_ncomp_yx << ";  ncomp_pc_yx:  " << amrex::IntVect(0) << "\n";
            amrex::Print() << "    ncomp_yy:  " << m_ncomp_yy << ";  ncomp_pc_yy:  " << m_ncomp_pc_yy << "\n";
            amrex::Print() << "    ncomp_yz:  " << m_ncomp_yz << ";  ncomp_pc_yz:  " << amrex::IntVect(0) << "\n";
            amrex::Print() << "    ncomp_zx:  " << m_ncomp_zx << ";  ncomp_pc_zx:  " << amrex::IntVect(0) << "\n";
            amrex::Print() << "    ncomp_zy:  " << m_ncomp_zy << ";  ncomp_pc_zy:  " << amrex::IntVect(0) << "\n";
            amrex::Print() << "    ncomp_zz:  " << m_ncomp_zz << ";  ncomp_pc_zz:  " << m_ncomp_pc_zz << "\n";
        }
    }
}

void ImplicitSolver::AssemblePCMatrix ()
{
    BL_PROFILE("ImplicitSolver::AssemblePCMatrix()");

    // The DOF object is shared by every solver vector.
    const auto* dofs = WarpXSolverVec::getDOFsObject().get();
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        dofs != nullptr,
        "ImplicitSolver::AssemblePCMatrix() DOF object is a nullptr");

    // Lazy initialization on first call
    if (!m_pc_matrix_assembly_initialized) {
        InitializePCMatrixAssembly();
        m_pc_matrix_assembly_initialized = true;
    }
    if (!m_sparse_jacobian) {
        m_sparse_jacobian = std::make_unique<SparseJacobianMatrix>();
        m_sparse_jacobian->Define(
            static_cast<int>(dofs->m_nDoFs_l),
            static_cast<int>(dofs->m_nDoFs_g));
    }

    // Gather geometry
    Vector<Geometry> geom(m_num_amr_levels);
    for (int lev = 0; lev < m_num_amr_levels; lev++) {
        geom[lev] = GetGeometry(lev);
    }

    // Gather BC masks
    Vector<Array<const MultiFab*,3>> bc_masks(m_num_amr_levels);
    for (int lev = 0; lev < m_num_amr_levels; lev++) {
        for (int dir = 0; dir < 3; dir++) {
            bc_masks[lev][dir] = GetCurl2BCmask(lev, dir);
        }
    }

    // Gather mass matrix ncomp info
    Array<IntVect,3> mm_ncomp;
    for (int field_dir = 0; field_dir < 3; field_dir++) {
        for (int d = 0; d < AMREX_SPACEDIM; d++) {
            mm_ncomp[field_dir][d] = GetMassMatricesPCnComp(field_dir, d);
        }
    }

    const Real curl_curl_coefficient = GetCurlCurlCoefficient(m_dt);

    m_sparse_jacobian->SetBlankElectricField(m_blank_electric_field);
    m_sparse_jacobian->Update(
        dofs,
        geom,
        curl_curl_coefficient,
        bc_masks,
        GetMassMatricesCoeff(),
        mm_ncomp);
}

void ImplicitSolver::GetPCMatrix (
    Gpu::DeviceVector<int>& a_r_indices_g,
    Gpu::DeviceVector<int>& a_num_nz,
    Gpu::DeviceVector<int>& a_c_indices_g,
    Gpu::DeviceVector<Real>& a_a_ij,
    int& a_n, int& a_ncols_max)
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_sparse_jacobian != nullptr,
        "ImplicitSolver::GetPCMatrix() called before AssemblePCMatrix()");
    m_sparse_jacobian->GetMatrix(a_r_indices_g, a_num_nz, a_c_indices_g,
                                 a_a_ij, a_n, a_ncols_max);
}
