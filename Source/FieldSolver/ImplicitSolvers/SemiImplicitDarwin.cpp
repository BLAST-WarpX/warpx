/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Roelof Groenewald (Realta Fusion)
 *
 * License: BSD-3-Clause-LBNL
 */
#include "SemiImplicitDarwin.H"

#include "BoundaryConditions/WarpX_PEC.H"
#include "EmbeddedBoundary/Enabled.H"
#include "Fields.H"
#include "Python/callbacks.H"
#include "Utils/Parser/ParserUtils.H"
#include "WarpX.H"

#include <ablastr/warn_manager/WarnManager.H>

#include <AMReX_GpuContainers.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Reduce.H>

#include <array>
#include <memory>

using warpx::fields::FieldType;
using namespace amrex::literals;

void SemiImplicitDarwin::Define ( WarpX*  a_WarpX, bool from_restart)
{
    amrex::ignore_unused(from_restart);
    BL_PROFILE("SemiImplicitDarwin::Define()");

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        !m_is_defined,
        "SemiImplicitDarwin object is already defined!");

    // Retain a pointer back to main WarpX class
    m_WarpX = a_WarpX;

    // The solver only operates on level 0
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_WarpX->maxLevel() == 0,
        "The semi-implicit Darwin solver does not support mesh refinement "
        "(amr.max_level must be 0).");

#if defined(WARPX_DIM_1D_Z) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_3D)
    // Each field boundary can be periodic or a conducting (PEC) wall. The wall
    // treatment (image-symmetry guard-cell fills of Z and dA, folds of the
    // guard-cell J and of the guard-cell mass-matrix product, and projection
    // of the constrained wall degrees of freedom) is applied wherever
    // m_has_pec is set below.
    {
        const auto& fbl = m_WarpX->GetFieldBoundaryLo();
        const auto& fbh = m_WarpX->GetFieldBoundaryHi();
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
                (fbl[idim] == FieldBoundaryType::Periodic || fbl[idim] == FieldBoundaryType::PEC) &&
                (fbh[idim] == FieldBoundaryType::Periodic || fbh[idim] == FieldBoundaryType::PEC),
                "The semi-implicit Darwin solver only supports periodic and PEC "
                "field boundary conditions.");
            m_has_pec = m_has_pec ||
                (fbl[idim] == FieldBoundaryType::PEC) || (fbh[idim] == FieldBoundaryType::PEC);
        }
    }
    // The wall treatment assumes that the conductor is at the domain
    // boundary, and has not been combined with the masking of the field
    // equations at an embedded boundary.
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        !(EB::enabled() && m_has_pec),
        "The semi-implicit Darwin solver does not support embedded boundaries "
        "together with PEC field boundaries. Use periodic field boundaries with "
        "an embedded boundary.");
    if (m_has_pec) {
        // Orbit cropping at PEC walls is applied to the current deposition
        // only, not to the mass matrices deposition, so the two would be
        // inconsistent. The guard-cell deposits are instead folded back into
        // the domain (see AccumulateCurrentAndMassMatrices and
        // ApplyScaledMassMatrices).
        bool crop_on_pec = false;
        const amrex::ParmParse pp_particles("particles");
        pp_particles.query("crop_on_PEC_boundary", crop_on_pec);
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            !crop_on_pec,
            "particles.crop_on_PEC_boundary is not supported with the semi-implicit "
            "Darwin solver.");
    }
#else
    // The wall treatment is only implemented for Cartesian geometries.
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            m_WarpX->Geom(lev).isAllPeriodic(),
            "The semi-implicit Darwin solver requires periodic field boundary "
            "conditions in all directions in this geometry.");
    }
#endif

    // The Darwin step gathers fields from Efield_fp/Bfield_fp in the particle pushes
    // and from Bfield_aux in the mass matrices, and never calls UpdateAuxiliaryData.
    // This is only correct when the aux fields alias the fp fields, so check that
    // the underlying data is shared rather than listing the input options that break
    // it. See https://github.com/BLAST-WarpX/warpx/issues/7543
    using ablastr::fields::Direction;
    {
        auto const shares_data = [] (amrex::MultiFab const* aux, amrex::MultiFab const* fp)
        {
            if (aux->local_size() != fp->local_size()) { return false; }
            for (int i = 0; i < fp->local_size(); ++i) {
                int const idx = fp->IndexArray()[i];
                if (aux->IndexArray()[i] != idx ||
                    aux->get(idx).dataPtr() != fp->get(idx).dataPtr()) {
                    return false;
                }
            }
            return true;
        };
        for (int lev = 0; lev < m_num_amr_levels; ++lev) {
            for (int dir = 0; dir < 3; ++dir) {
                WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
                    shares_data(m_WarpX->m_fields.get(FieldType::Efield_aux, Direction{dir}, lev),
                                m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{dir}, lev)) &&
                    shares_data(m_WarpX->m_fields.get(FieldType::Bfield_aux, Direction{dir}, lev),
                                m_WarpX->m_fields.get(FieldType::Bfield_fp, Direction{dir}, lev)),
                    "The semi-implicit Darwin solver requires the aux fields to alias the fp "
                    "fields, since it gathers from the fp fields and never calls "
                    "UpdateAuxiliaryData. Known causes: "
                    "particles.E_ext_particle_init_style or "
                    "particles.B_ext_particle_init_style = read_from_file, and "
                    "algo.field_gathering = momentum-conserving. See WarpX issue #7543 "
                    "(https://github.com/BLAST-WarpX/warpx/issues/7543).");
            }
        }
    }
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        const auto& ba_Ex = m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{0}, lev)->boxArray();
        const auto& ba_Ey = m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{1}, lev)->boxArray();
        const auto& ba_Ez = m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{2}, lev)->boxArray();
        const auto& dm_E = m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{0}, lev)->DistributionMap();
        const amrex::IntVect nge = m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{0}, lev)->nGrowVect();
        m_WarpX->m_fields.alloc_init(FieldType::dA_fp, Direction{0}, lev, ba_Ex, dm_E, 1, nge, 0.0_rt);
        m_WarpX->m_fields.alloc_init(FieldType::dA_fp, Direction{1}, lev, ba_Ey, dm_E, 1, nge, 0.0_rt);
        m_WarpX->m_fields.alloc_init(FieldType::dA_fp, Direction{2}, lev, ba_Ez, dm_E, 1, nge, 0.0_rt);
    }

    // Define WarpXSolverVec instances for the magnetoinductive equation solution (Z) and source
    m_Z.Define( m_WarpX, "Bfield_fp");
    m_Z.zero();
    m_source.Define(m_Z);
    m_source.zero();

    // With PEC walls, a constant Z component is an exact null vector of the
    // wall-projected operator, unless it is normal to a wall (i.e., nodal in
    // the wall-normal direction), since the wall projection zeroes it there.
    if (m_has_pec) {
        const auto& fbl = m_WarpX->GetFieldBoundaryLo();
        const auto& fbh = m_WarpX->GetFieldBoundaryHi();
        for (int comp = 0; comp < 3; ++comp) {
            const amrex::IntVect z_nodal = m_Z.getArrayVec()[0][comp]->ixType().toIntVect();
            m_null_constant_comp[comp] = true;
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                if ((fbl[idim] == FieldBoundaryType::PEC || fbh[idim] == FieldBoundaryType::PEC)
                    && z_nodal[idim] == 1) {
                    m_null_constant_comp[comp] = false;
                }
            }
        }
    }

    // Particle shape used for the magnetostatic part of the solve (current and
    // mass matrices deposition, inductive E-field gather, and B-field gather).
    // Defaults to the electrostatic particle shape, algo.particle_shape.
    m_magnetostatic_particle_shape = WarpX::nox;
    const amrex::ParmParse pp_implicit_evolve("implicit_evolve");
    utils::parser::queryWithParser(
        pp_implicit_evolve, "magnetostatic_particle_shape", m_magnetostatic_particle_shape);
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_magnetostatic_particle_shape >= 1 && m_magnetostatic_particle_shape <= WarpX::nox,
        "implicit_evolve.magnetostatic_particle_shape must be between 1 and algo.particle_shape");

    // Multiplier of the grad-div penalty coefficient (see AddGradDivZTerm)
    utils::parser::queryWithParser(pp_implicit_evolve, "graddiv_factor", m_graddiv_factor);
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_graddiv_factor >= 0.0_rt,
        "implicit_evolve.graddiv_factor must be non-negative");
#if !(defined(WARPX_DIM_1D_Z) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_3D))
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_graddiv_factor == 0.0_rt,
        "implicit_evolve.graddiv_factor is only supported in Cartesian geometries");
#endif
    if (m_graddiv_factor > 0.0_rt) {
        // div(Z) of the B-staggered Z is cell-centered. One guard layer, so
        // that its gradient can be taken without a boundary fill.
        const auto& Zx = *m_Z.getArrayVec()[0][0];
        m_divZ.define(amrex::convert(Zx.boxArray(), amrex::IndexType::TheCellType()),
                      Zx.DistributionMap(), /*nvar=*/1, /*ngrow=*/amrex::IntVect(1));
    }

    // Set parameters used by `InitializeMassMatrices`
    m_use_mass_matrices = true;
    m_use_mass_matrices_pc = false;
    m_use_mass_matrices_jacobian = true;

    // Initialize the mass matrices for plasma response (their stencil width
    // is set by the magnetostatic particle shape). This has to come before the
    // linear operator is defined below, since the operator sizes its scratch
    // space from the mass matrix stencil.
    InitializeMassMatrices(m_magnetostatic_particle_shape);
    InitializeImplicitOptions();

    // Get the linear solver input parameters
    const amrex::ParmParse pp_l(amrex::getEnumNameString(m_linear_solver_type));
    pp_l.query("verbose_int",         m_linsol_verbose_int);
    pp_l.query("restart_length",      m_linsol_restart_length);
    pp_l.query("absolute_tolerance",  m_linsol_atol);
    pp_l.query("relative_tolerance",  m_linsol_rtol);
    pp_l.query("max_iterations",      m_linsol_maxits);
    pp_l.query("pc_type",             m_pc_type);
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_pc_type == PreconditionerType::none ||
        m_pc_type == PreconditionerType::pc_darwin_mlmg,
        "The semi-implicit Darwin solver only supports pc_darwin_mlmg as "
        "the GMRES preconditioner (amrex_gmres.pc_type).");
    // The MLMG preconditioner solves over the whole box and does not know
    // about the embedded boundary, so it is not used with one.
    if (EB::enabled() && m_pc_type == PreconditionerType::pc_darwin_mlmg) {
        ablastr::warn_manager::WMRecordWarning("Semi-implicit Darwin",
            "The pc_darwin_mlmg preconditioner does not support embedded "
            "boundaries: no preconditioner is used.",
            ablastr::warn_manager::WarnPriority::medium);
        m_pc_type = PreconditionerType::none;
    }

    // Define the linear operator (this also allocates the scratch space it
    // uses to evaluate the operator on each GMRES iteration)
    m_linear_function = std::make_unique<DarwinLinearFieldOperator>();
    m_linear_function->define(m_Z, this, m_pc_type);

    // Define the linear solver
    if (m_linear_solver_type == LinearSolverType::amrex_gmres) {
        m_linear_solver = std::make_unique<AMReXGMRES<WarpXSolverVec,DarwinLinearFieldOperator>>();
    }
    else {
        amrex::Abort("Darwin linear solver: unknown type");
    }
    m_linear_solver->define(*m_linear_function);
    m_linear_solver->setVerbose( m_linsol_verbose_int );
    m_linear_solver->setRestartLength( m_linsol_restart_length );
    m_linear_solver->setMaxIters( m_linsol_maxits );

    // The predictor velocity push gathers the electrostatic E-field with the
    // Galerkin scheme, except with momentum-conserving gathering (currently
    // rejected above, see issue #7543).
    m_predictor_use_galerkin = (WarpX::field_gathering_algo != GatheringAlgo::MomentumConserving);

    m_is_defined = true;
}

void SemiImplicitDarwin::PrintParameters () const
{
    amrex::Print() << "\n";
    amrex::Print() << "-----------------------------------------------------------\n";
    amrex::Print() << "--------- SEMI IMPLICIT DARWIN SOLVER PARAMETERS ----------\n";
    amrex::Print() << "-----------------------------------------------------------\n";

    auto linsol_name = amrex::getEnumNameString(m_linear_solver_type);
    amrex::Print()     << "Linear solver (" << linsol_name << ") verbose:            " << m_linsol_verbose_int << "\n";
    amrex::Print()     << "Linear solver (" << linsol_name << ") restart length:     " << m_linsol_restart_length << "\n";
    amrex::Print()     << "Linear solver (" << linsol_name << ") max iterations:     " << m_linsol_maxits << "\n";
    amrex::Print()     << "Linear solver (" << linsol_name << ") relative tolerance: " << m_linsol_rtol << "\n";
    amrex::Print()     << "Linear solver (" << linsol_name << ") absolute tolerance: " << m_linsol_atol << "\n";
    amrex::Print()     << "Linear solver (" << linsol_name << ") preconditioner:     " << amrex::getEnumNameString(m_pc_type) << "\n";
    amrex::Print()     << "Magnetostatic particle shape:                  " << m_magnetostatic_particle_shape << "\n";
    amrex::Print()     << "Grad-div penalty factor:                       " << m_graddiv_factor << "\n";
    if (m_linear_function) { m_linear_function->printParameters(); }
    amrex::Print() << "-----------------------------------------------------------\n\n";
}

int SemiImplicitDarwin::OneStep ( amrex::Real  start_time,
                                                   amrex::Real  a_dt,
                                                   int          a_step,
                                                   bool verbose_step)
{
    BL_PROFILE("SemiImplicitDarwin::OneStep()");

    using ablastr::fields::Direction;

    // Set the member time step
    m_dt = a_dt;
    // The velocity advance is centered at t^n; evaluate external maps at that time.
    m_field_time = start_time;

    const int finest_level = 0;

    // Fields have E^{n} (from phi^n only), B^{n-1/2}
    // Particles have u^{n-1/2} and x^{n}.

    // The electrostatic solve at the end of the previous step only sets E in the
    // valid cells, so exchange guard cells now (this happens in
    // WarpX::ExplicitFillBoundaryEBUpdateAux for explicit solvers).
    m_WarpX->FillBoundaryE(m_WarpX->getngEB());

    // Save u and x at the start of the time step
    // TODO: only save u since we don't need to keep x
    m_WarpX->SaveParticlesAtImplicitStepStart();

    // Push particle velocities with E_fp (which currently just contains -grad(phi) since
    // the E-field was cleared during the last Poisson solve). E is gathered with the
    // Galerkin scheme (unless the user explicitly requested momentum-conserving
    // gathering), with the electrostatic particle shape. B is gathered exactly as in
    // the corrector push and the mass matrices, i.e., with the magnetostatic particle shape.
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        m_WarpX->GetPartContainer().PushP(
            lev,
            m_dt,
            *m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{0}, lev),
            *m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{1}, lev),
            *m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{2}, lev),
            *m_WarpX->m_fields.get(FieldType::Bfield_fp, Direction{0}, lev),
            *m_WarpX->m_fields.get(FieldType::Bfield_fp, Direction{1}, lev),
            *m_WarpX->m_fields.get(FieldType::Bfield_fp, Direction{2}, lev),
            MomentumPushType::Full,
            FieldGatherOrders{/*e_shape=*/WarpX::nox, /*e_galerkin=*/m_predictor_use_galerkin,
                              /*b_shape=*/m_magnetostatic_particle_shape}
        );
    }

    // Prepare current deposition: the velocities are time centered with
    // u -> (u^{n+1/2} + u^{n-1/2}) / 2.0 (with just the ES acceleration applied
    // for the advanced velocity), and the advanced velocity is saved to u_n
    PrepareVelocitiesForCurrentDeposition();

    // Accumulate current* and the mass matrices (with the magnetostatic shape)
    AccumulateCurrentAndMassMatrices();

    // Python callback insertion
    ExecutePythonCallback("afterdeposition");

    // Populate the source vector
    // i.e. fill m_source with `2 * laplacian(B) + 2 * mu_0 curl(J)`
    CalculateSourceVector();

    // Refresh the preconditioner from the freshly deposited mass matrices
    // (no-op unless a preconditioner is enabled).
    m_linear_function->updatePreCondMat();

    // Solve the magnetoinductive equation:
    // bilaplacian(Z) + curl(chi curl(Z)) = 2 * laplacian(B) + 2 * mu_0 curl(J)
    // where chi is the mass matrix scaled by 2 * mu_0 / dt (see
    // ApplyScaledMassMatrices), i.e. the linear response of the deposited
    // current to the inductive E-field that this solve produces.
    int const verbosity = verbose_step ? m_linsol_verbose_int : 0;
    m_linear_solver->setVerbose(verbosity);

    // Project the warm-start initial guess (the previous step's Z) at
    // conducting (PEC) walls: the wall-normal rows of the projected system
    // have identically zero residual, so a nonzero wall value in the initial
    // guess would persist through the solve.
    ApplyPECtoZ(m_Z.getArrayVec()[0], 0, amrex::IntVect(0));

    m_linear_solver->solve(m_Z, m_source, m_linsol_rtol, m_linsol_atol);

    // Map a failed linear solve onto the negative-means-failure convention
    // used by the caller.
    const int exit_status = m_linear_solver->converged() ? 0 : -1;
    if (exit_status < 0) {
        return exit_status;
    }

    // Set E = -dA/dt (B is updated after the corrector push below)
    ComputeInductiveEfromdA(a_step);

    // Set particle velocities to 0 since the push below is just calculating
    // the acceleration due to the inductive E-field
    ClearParticleVelocities();

    // Push particle velocities (E-field now only includes the inductive component).
    // E and B are gathered with the magnetostatic particle shape and without order
    // reduction, as the mass matrices assume: the E gather is then the transpose of the
    // (direct) current deposition, and B is the same as in the predictor push and the
    // mass matrices.
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        m_WarpX->GetPartContainer().PushP(
            lev,
            m_dt,
            *m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{0}, lev),
            *m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{1}, lev),
            *m_WarpX->m_fields.get(FieldType::Efield_fp, Direction{2}, lev),
            *m_WarpX->m_fields.get(FieldType::Bfield_fp, Direction{0}, lev),
            *m_WarpX->m_fields.get(FieldType::Bfield_fp, Direction{1}, lev),
            *m_WarpX->m_fields.get(FieldType::Bfield_fp, Direction{2}, lev),
            MomentumPushType::Full,
            FieldGatherOrders{/*e_shape=*/m_magnetostatic_particle_shape,
                              /*e_galerkin=*/false,
                              /*b_shape=*/m_magnetostatic_particle_shape}
        );
    }

    // Update particle velocities to include acceleration from both
    // electrostatic and inductive electric field components
    FinishVelocityUpdate();

    // Push particle positions forward (velocities are already updated)
    m_WarpX->GetPartContainer().PushX(m_dt);

    // Update magnetic field using dB/dt = -curl(E)
    m_WarpX->EvolveB(m_dt, SubcyclingHalf::None, a_step*m_dt);
    m_WarpX->FillBoundaryB(m_WarpX->getngEB(), true);

    // EvolveB applies the PEC boundary condition before the guard-cell
    // exchange above, so guard cells that are beyond both a wall and a box
    // edge still mirror values from the previous step. Apply it again from
    // the updated guard cells.
    if (m_has_pec) {
        m_WarpX->ApplyBfieldBoundary(0, PatchType::fine, SubcyclingHalf::None, a_step*m_dt);
    }

    return exit_status;
}

void SemiImplicitDarwin::ComputeRHS ( [[maybe_unused]] WarpXSolverVec& a_RHS,
                                      [[maybe_unused]] const WarpXSolverVec& a_Z,
                                      [[maybe_unused]] amrex::Real start_time,
                                      [[maybe_unused]] int a_nl_iter,
                                      [[maybe_unused]] bool a_from_jacobian )
{
    // The Darwin scheme is linear in its unknown and never installs a
    // nonlinear solver, so it has no nonlinear residual to compute. This
    // override only exists because ImplicitSolver::ComputeRHS() is pure
    // virtual. The linear operator that GMRES applies each iteration is
    // DarwinLinearFieldOperator::apply() instead.
    WARPX_ABORT_WITH_MESSAGE(
        "SemiImplicitDarwin::ComputeRHS() is not implemented: the semi-implicit "
        "Darwin solver is linear and uses DarwinLinearFieldOperator::apply() instead.");
}

void SemiImplicitDarwin::PrepareVelocitiesForCurrentDeposition ()
{
    BL_PROFILE("SemiImplicitDarwin::PrepareVelocitiesForCurrentDeposition()");
    // On entry, u holds the velocity after the electrostatic-only push
    // (PushP in OneStep()) and u_n holds the velocity saved at the start of
    // the step (SaveParticlesAtImplicitStepStart()). This function sets u to
    // the time-centered average of the two, which is what
    // GetImplicitGammaInverse() and setMassMatricesKernels() (shared with
    // the electromagnetic implicit schemes) expect as the deposition-time
    // velocity to compute a correct relativistic gamma factor from.
    // u_n is left holding the electrostatic-only velocity (the u value at the
    // start of this function) rather than the step-start value, since
    // FinishVelocityUpdate() later reads u_n to recombine the electrostatic
    // and inductive velocity contributions; GetImplicitGammaInverse()'s
    // reconstruction is symmetric under swapping which of the two sampled
    // velocities is treated as "u_n" vs "u_nph", so this substitution does
    // not affect the deposition-time physics.

    for (auto const& pc : m_WarpX->GetPartContainer()) {

        // for (int lev = 0; lev <= finest_level; ++lev)
        const int lev = 0;
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
            auto particle_comps = pc->GetRealSoANames();

            for (WarpXParIter pti(*pc, lev); pti.isValid(); ++pti) {

                auto& attribs = pti.GetAttribs();
                amrex::ParticleReal* const AMREX_RESTRICT ux = attribs[PIdx::ux].dataPtr();
                amrex::ParticleReal* const AMREX_RESTRICT uy = attribs[PIdx::uy].dataPtr();
                amrex::ParticleReal* const AMREX_RESTRICT uz = attribs[PIdx::uz].dataPtr();

                amrex::ParticleReal* ux_n = pti.GetAttribs("ux_n").dataPtr();
                amrex::ParticleReal* uy_n = pti.GetAttribs("uy_n").dataPtr();
                amrex::ParticleReal* uz_n = pti.GetAttribs("uz_n").dataPtr();

                const long np = pti.numParticles();

                amrex::ParallelFor( np, [=] AMREX_GPU_DEVICE (long ip)
                {
                    const amrex::ParticleReal ux_es = ux[ip];
                    ux[ip] = 0.5_prt*(ux_es + ux_n[ip]);
                    ux_n[ip] = ux_es;

                    const amrex::ParticleReal uy_es = uy[ip];
                    uy[ip] = 0.5_prt*(uy_es + uy_n[ip]);
                    uy_n[ip] = uy_es;

                    const amrex::ParticleReal uz_es = uz[ip];
                    uz[ip] = 0.5_prt*(uz_es + uz_n[ip]);
                    uz_n[ip] = uz_es;
                });
            }
        }
    }
}

void SemiImplicitDarwin::AccumulateCurrentAndMassMatrices ()
{

    BL_PROFILE("SemiImplicitDarwin::AccumulateCurrentAndMassMatrices()");

    using warpx::fields::FieldType;

    const int lev = 0;

    // Deposit the current density from all species, using the time-centered
    // particle velocities as appropriate for the implicit push and the
    // magnetostatic particle shape. This also resets the current MultiFabs
    // before depositing.
    m_WarpX->GetPartContainer().DepositCurrent(
        m_WarpX->m_fields.get_mr_levels_alldirs(FieldType::current_fp, lev),
        m_dt, 0.0_rt, PushType::Implicit, m_magnetostatic_particle_shape);

    // Zero and accumulate the mass matrices from all species. This shares the
    // zero-then-deposit machinery with the electromagnetic implicit solvers
    // (see ImplicitSolver::PreLinearSolve), which drive the same
    // WarpX::DepositMassMatrices() -> MultiParticleContainer::DepositMassMatrices(),
    // here with the magnetostatic particle shape (set in m_implicit_options).
    ImplicitOptions options = m_implicit_options;
    options.field_time = m_field_time;
    m_WarpX->DepositMassMatrices(m_dt, options);

    // The deposit routine only fills half of each diagonal mass matrix's
    // band (exploiting symmetry); mirror the other half to complete
    // deposition before boundary summation.
    FinishMassMatricesDeposition();

    // Sync current (filter and sum boundaries)
    m_WarpX->SyncCurrent("current_fp");

    // Apply the current boundary conditions. At conducting (PEC) walls, fold
    // the guard-cell current deposited by particles near the wall back into
    // the domain, and set image guard values, which curl(J) in
    // CalculateSourceVector() reads. See FoldGuardCellsAtPEC() for why this
    // always uses the PEC fold convention, whatever the particle boundary
    // condition. It replaces WarpX::FinalizeJ(), whose fold follows the
    // particle boundary condition: applying both would fold the current twice
    // (with reflecting particles, the two folds cancel the current within the
    // guard-cell depth of the wall).
    if (m_has_pec) {
        FoldGuardCellsAtPEC(
            m_WarpX->m_fields.get_alldirs(FieldType::current_fp, lev), lev);
    } else {
        m_WarpX->FinalizeJ();
    }

    // Sum boundaries for mass matrices.
    // At conducting (PEC) walls the mass matrices are deliberately NOT folded:
    // the guard-cell deposits at a physical wall have no communication
    // partner and are left in place by SyncMassMatrices(), and
    // ApplyScaledMassMatrices() consumes them directly, by evaluating the
    // product with dA over the guard cells too and then folding the result.
    // Folding the mass matrices themselves would require remapping their
    // stencil-band components under reflection.
    m_WarpX->SyncMassMatrices();

    // Refresh the grad-div penalty coefficient (see AddGradDivZTerm) from the
    // mass matrices: the row sum of a diagonal block is the local chi that
    // curl(chi curl(Z)) applies to a uniform dA, so the domain mean, averaged
    // over the three diagonal blocks, is the mean chi of the solenoidal modes.
    // The coefficient must be uniform, since a varying alpha would couple the
    // curl-free and solenoidal modes, and change dA.
    if (m_graddiv_factor > 0.0_rt) {
        m_graddiv_alpha = m_graddiv_factor * ComputeMeanScaledMassMatrix();
    }
}

void SemiImplicitDarwin::CalculateSourceVector ()
{
    // Compute the right-hand side of the magnetoinductive equation
    // bilaplacian(Z) + curl(chi curl(Z)) = 2 * laplacian(B) + 2 * mu_0 curl(J)
    // where chi is the mass matrix scaled by 2 * mu_0 / dt (see
    // ApplyScaledMassMatrices).
    BL_PROFILE("SemiImplicitDarwin::CalculateSourceVector()");

    const int lev = 0;

    // Zero out existing source values
    m_source.zero();

    // Grab the magnetic field and current density
    ablastr::fields::MultiLevelVectorField Bfield = m_WarpX->m_fields.get_mr_levels_alldirs(FieldType::Bfield_fp, lev);
    ablastr::fields::MultiLevelVectorField jfield = m_WarpX->m_fields.get_mr_levels_alldirs(FieldType::current_fp, lev);

    // Ensure guard cells are valid before differentiating these fields below -
    // this function doesn't otherwise control when Bfield_fp/current_fp were
    // last synced, so don't rely on that happening elsewhere.
    for (int ii = 0; ii < 3; ii++)
    {
        Bfield[lev][ii]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
        jfield[lev][ii]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
    }

    // Create temporary multifabs with B-staggering for storage
    amrex::MultiFab lapB_x(Bfield[lev][0]->boxArray(), Bfield[lev][0]->DistributionMap(),
                           Bfield[lev][0]->nComp(), Bfield[lev][0]->nGrowVect());
    amrex::MultiFab lapB_y(Bfield[lev][1]->boxArray(), Bfield[lev][1]->DistributionMap(),
                           Bfield[lev][1]->nComp(), Bfield[lev][1]->nGrowVect());
    amrex::MultiFab lapB_z(Bfield[lev][2]->boxArray(), Bfield[lev][2]->DistributionMap(),
                           Bfield[lev][2]->nComp(), Bfield[lev][2]->nGrowVect());
    ablastr::fields::VectorField lapB = {&lapB_x, &lapB_y, &lapB_z};

    amrex::MultiFab curlJ_x(Bfield[lev][0]->boxArray(), Bfield[lev][0]->DistributionMap(),
                            Bfield[lev][0]->nComp(), Bfield[lev][0]->nGrowVect());
    amrex::MultiFab curlJ_y(Bfield[lev][1]->boxArray(), Bfield[lev][1]->DistributionMap(),
                            Bfield[lev][1]->nComp(), Bfield[lev][1]->nGrowVect());
    amrex::MultiFab curlJ_z(Bfield[lev][2]->boxArray(), Bfield[lev][2]->DistributionMap(),
                            Bfield[lev][2]->nComp(), Bfield[lev][2]->nGrowVect());
    ablastr::fields::VectorField curlJ = {&curlJ_x, &curlJ_y, &curlJ_z};

    // With an embedded boundary, laplacian(B) reads B through image values
    // at the wall, as at PEC walls, instead of the B held in the conductor.
    // The images are filled on a copy, so that B itself is not changed.
    ablastr::fields::VectorField Blap = Bfield[lev];
    std::array<std::unique_ptr<amrex::MultiFab>, 3> Bimage;
    if (EB::enabled()) {
        if (!m_eb_null_constants_initialized) { InitEBNullConstants(lev); }
        for (int ii = 0; ii < 3; ii++)
        {
            const amrex::MultiFab& B = *Bfield[lev][ii];
            Bimage[ii] = std::make_unique<amrex::MultiFab>(
                B.boxArray(), B.DistributionMap(), B.nComp(), B.nGrowVect());
            amrex::MultiFab::Copy(*Bimage[ii], B, 0, 0, B.nComp(), B.nGrowVect());
            Blap[ii] = Bimage[ii].get();
        }
        FillEBImageValues(Blap, lev);
    }

    // Calculate the vector Laplacian of B and write result into first temporary MF
    m_WarpX->get_pointer_fdtd_solver_fp(lev)->ComputeVectorLaplacian(
        lapB, Blap, m_WarpX->GetEBUpdateBFlag_fp()[lev], lev
    );

    // Calculate the curl of J and write result into second temporary MF
    m_WarpX->get_pointer_fdtd_solver_fp(lev)->ComputeCurlA(
        curlJ, jfield[lev], m_WarpX->GetEBUpdateBFlag_fp()[lev], lev
    );

    // Calculate 2 * laplacian(B) + 2 * mu_0 curl(J) and write result in m_source
    const auto& b = m_source.getArrayVec();
    for (int ii = 0; ii < 3; ii++)
    {
        amrex::MultiFab::LinComb(
            *b[lev][ii], 2.0*PhysConst::mu0, *curlJ[ii], 0, 2.0, *lapB[ii], 0, 0, 1, 0
        );
    }

    // This is the RHS GMRES solves against for the entire step.
    for (int ii = 0; ii < 3; ii++)
    {
        b[lev][ii]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
    }

    // Project the source at conducting (PEC) walls: zero the constrained
    // wall-normal rows so that b lies in the range of the projected operator
    // (see DarwinLinearFieldOperator::apply), and remove its component along
    // the constant null vectors of that operator.
    ApplyPECtoZ(b[lev], lev, amrex::IntVect(0));
    ApplyEBtoZ(b[lev], lev);
    ProjectOutNullConstants(b[lev], lev);
}

void SemiImplicitDarwin::ComputeInductiveEfromdA ( int astep )
{
    // This function updates the Efield_fp MF to hold the new inductive E-field.
    BL_PROFILE("SemiImplicitDarwin::ComputeInductiveEfromdA()");

    const int lev = 0;

    // Grab the E-field MultiFabs
    ablastr::fields::MultiLevelVectorField Efield = m_WarpX->m_fields.get_mr_levels_alldirs(FieldType::Efield_fp, lev);

    // Grab the dA_fp MultiFabs to store dA = curl(Z) (the solved-for Z lives
    // on B's staggering; dA lives on A/E's staggering)
    ablastr::fields::MultiLevelVectorField dAfield = m_WarpX->m_fields.get_mr_levels_alldirs(FieldType::dA_fp, lev);

    // Grab m_Z MultiFabs (the solved-for Z). Z's valid region is sound at this
    // point - it is a linear combination of vectors that were themselves
    // consistent, and GMRES's arithmetic is element-wise - but WarpXSolverVec
    // always allocates with zero guard cells (see its Define()), so there are
    // none to fill in place, while the ComputeCurlB stencil below reads i-1.
    // Hence the copy into a local scratch one cell wider, and the boundary fill
    // on that, same as in the linear operator.
    const auto& Zfield = m_Z.getArrayVec();
    const amrex::IntVect curl_ng = amrex::IntVect(1);
    amrex::MultiFab Zscratch_x(Zfield[lev][0]->boxArray(), Zfield[lev][0]->DistributionMap(),
                               Zfield[lev][0]->nComp(), curl_ng);
    amrex::MultiFab Zscratch_y(Zfield[lev][1]->boxArray(), Zfield[lev][1]->DistributionMap(),
                               Zfield[lev][1]->nComp(), curl_ng);
    amrex::MultiFab Zscratch_z(Zfield[lev][2]->boxArray(), Zfield[lev][2]->DistributionMap(),
                               Zfield[lev][2]->nComp(), curl_ng);
    ablastr::fields::VectorField Zscratch = {&Zscratch_x, &Zscratch_y, &Zscratch_z};
    for (int ii = 0; ii < 3; ii++)
    {
        amrex::MultiFab::Copy(*Zscratch[ii], *Zfield[lev][ii], 0, 0, 1, 0);
        // Z's transverse components are nodal, so transverse end points are
        // *valid* cells possibly representing the same periodic-wrapped point.
        // Plain FillBoundary only reconciles true ghost cells, not two
        // overlapping valid cells - use FillBoundaryAndSync instead.
        Zscratch[ii]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
    }

    // At conducting (PEC) walls, fill Zscratch's guard cells with the B-type
    // image symmetry so that the tangential components of dA = curl(Z)
    // vanish on the wall.
    ApplyPECtoZ(Zscratch, lev, curl_ng);
    // Same at the embedded boundary, as in the linear operator
    FillEBImageValues(Zscratch, lev);

    // Calculate dA = curl(Z)
    m_WarpX->get_pointer_fdtd_solver_fp(lev)->ComputeCurlB(
        dAfield[lev], Zscratch, m_WarpX->GetEBUpdateEFlag_fp()[lev], lev
    );
    for (int ii = 0; ii < 3; ii++)
    {
        dAfield[lev][ii]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
    }

    // At conducting (PEC) walls, set dA's image guard values (and re-zero
    // the on-wall tangential values against stencil roundoff) so that the
    // guard-inclusive copy into Efield_fp below carries consistent data.
    ApplyPECtodA(dAfield[lev], lev, dAfield[lev][0]->nGrowVect());

    const auto prefac = -1.0_rt / m_dt;
    for (int ii = 0; ii < 3; ii++)
    {
        // Set E = -dA/dt, including the guard cells: at PEC walls, the
        // boundary condition applied below fills the guard cells beyond the
        // wall from the guard cells along it, and FillBoundaryE does not
        // overwrite the result afterwards.
        Efield[lev][ii]->setVal(0.0_rt);
        amrex::MultiFab::Saxpy(*Efield[lev][ii], prefac, *dAfield[lev][ii], 0, 0, 1,
                               dAfield[lev][ii]->nGrowVect());
    }

    // Apply E-field boundary
    m_WarpX->ApplyEfieldBoundary(0, PatchType::fine, astep*m_dt);
    m_WarpX->FillBoundaryE(m_WarpX->getngEB(), true);
}

void SemiImplicitDarwin::ClearParticleVelocities ()
{
    BL_PROFILE("SemiImplicitDarwin::ClearParticleVelocities()");
    // This function sets the particle velocities to zero since the "corrector"
    // velocity push only calculate the velocity due to acceleration from
    // the inductive E-field. The actual velocities are still stored in u_n.

    for (auto const& pc : m_WarpX->GetPartContainer()) {

        // for (int lev = 0; lev <= finest_level; ++lev)
        const int lev = 0;
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
            auto particle_comps = pc->GetRealSoANames();

            for (WarpXParIter pti(*pc, lev); pti.isValid(); ++pti) {

                auto& attribs = pti.GetAttribs();
                amrex::ParticleReal* const AMREX_RESTRICT ux = attribs[PIdx::ux].dataPtr();
                amrex::ParticleReal* const AMREX_RESTRICT uy = attribs[PIdx::uy].dataPtr();
                amrex::ParticleReal* const AMREX_RESTRICT uz = attribs[PIdx::uz].dataPtr();

                const long np = pti.numParticles();

                amrex::ParallelFor( np, [=] AMREX_GPU_DEVICE (long ip)
                {
                    ux[ip] = 0.0;
                    uy[ip] = 0.0;
                    uz[ip] = 0.0;
                });
            }
        }
    }
}

void SemiImplicitDarwin::FinishVelocityUpdate ()
{
    BL_PROFILE("SemiImplicitDarwin::FinishVelocityUpdate()");
    // This function sets the particle velocities to include the acceleration
    // from both the electrostatic field (currently held in u_n) and the
    // inductive field (currently held in u)

    for (auto const& pc : m_WarpX->GetPartContainer()) {

        // for (int lev = 0; lev <= finest_level; ++lev)
        const int lev = 0;
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
            auto particle_comps = pc->GetRealSoANames();

            for (WarpXParIter pti(*pc, lev); pti.isValid(); ++pti) {

                auto& attribs = pti.GetAttribs();
                amrex::ParticleReal* const AMREX_RESTRICT ux = attribs[PIdx::ux].dataPtr();
                amrex::ParticleReal* const AMREX_RESTRICT uy = attribs[PIdx::uy].dataPtr();
                amrex::ParticleReal* const AMREX_RESTRICT uz = attribs[PIdx::uz].dataPtr();

                amrex::ParticleReal* ux_n = pti.GetAttribs("ux_n").dataPtr();
                amrex::ParticleReal* uy_n = pti.GetAttribs("uy_n").dataPtr();
                amrex::ParticleReal* uz_n = pti.GetAttribs("uz_n").dataPtr();

                const long np = pti.numParticles();

                amrex::ParallelFor( np, [=] AMREX_GPU_DEVICE (long ip)
                {
                    ux[ip] += ux_n[ip];
                    uy[ip] += uy_n[ip];
                    uz[ip] += uz_n[ip];
                });
            }
        }
    }
}

void SemiImplicitDarwin::ApplyScaledMassMatrices (
    ablastr::fields::MultiLevelVectorField& rhs,
    const ablastr::fields::MultiLevelVectorField& dA )
{
    BL_PROFILE("SemiImplicitDarwin::ApplyScaledMassMatrices()");
    using namespace amrex::literals;

    const amrex::Real scale = 2._prt * PhysConst::mu0 / m_dt;

    // The mass matrices were summed over their guard cells (SyncMassMatrices),
    // so that the stencil of a valid cell reaches one cell beyond the guard
    // cells of J (see guardCellManager::Init). Check that dA has enough guard
    // cells for the valid cells of rhs not to be clipped.
    AssertMassMatricesStencilNotClipped(rhs, dA);

    // Without PEC walls, no guard-cell exchange is needed on the result:
    // ApplyMassMatrices() already fills as many guard cells of `rhs` as `rhs`
    // and the mass matrices have in common, computing them from the same
    // wide-stencil read of `dA` that the valid region uses. The caller sizes
    // `rhs` so that this covers whatever it goes on to read.
    ApplyMassMatrices(
        /* a_out           = */ rhs,
        /* a_in            = */ dA,
        /* a_in_ref        = */ nullptr,
        /* a_baseline      = */ nullptr,
        /* a_scale         = */ scale,
        /* a_zero_out_first = */ false);

    // At conducting (PEC) walls, fold the guard-cell products (from the
    // guard-cell mass-matrix deposits, which are not folded themselves, and the
    // image-filled dA values) back into the domain and set image guard values,
    // consistently with the fold of the deposited current (see
    // AccumulateCurrentAndMassMatrices). The fold changes valid cells next to
    // the walls, so, unlike in the periodic case, the guard cells of rhs must
    // then be re-exchanged for neighboring boxes to pick up the folded values.
    // The caller sizes rhs to hold all the guard-cell deposits of the mass
    // matrices when there is a PEC wall (see DarwinLinearFieldOperator::define).
    if (m_has_pec) {
        using ablastr::fields::Direction;
        const FieldType mm_diag[3] = {FieldType::MassMatrices_X,
                                      FieldType::MassMatrices_Y,
                                      FieldType::MassMatrices_Z};
        for (int lev = 0; lev < static_cast<int>(rhs.size()); ++lev) {
            for (int a = 0; a < 3; ++a) {
                WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
                    rhs[lev][a]->nGrowVect().allGE(
                        m_WarpX->m_fields.get(mm_diag[a], Direction{a}, lev)->nGrowVect()),
                    "ApplyScaledMassMatrices(): with PEC walls, rhs must hold all the "
                    "guard cells of the mass matrices.");
            }
            FoldGuardCellsAtPEC(rhs[lev], lev);
            rhs[lev][0]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
            rhs[lev][1]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
            rhs[lev][2]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
        }
    }
}

void SemiImplicitDarwin::ComputeScaledMassMatrixCC ( amrex::MultiFab& a_chi_xx_cc,
                                                     amrex::MultiFab& a_chi_yy_cc,
                                                     amrex::MultiFab& a_chi_zz_cc ) const
{
    BL_PROFILE("SemiImplicitDarwin::ComputeScaledMassMatrixCC()");

    using ablastr::fields::Direction;

    const int lev = 0;
    const amrex::MultiFab* Sdiag[3] = {
        m_WarpX->m_fields.get(FieldType::MassMatrices_X, Direction{0}, lev),
        m_WarpX->m_fields.get(FieldType::MassMatrices_Y, Direction{1}, lev),
        m_WarpX->m_fields.get(FieldType::MassMatrices_Z, Direction{2}, lev)};
    amrex::MultiFab* chi_cc[3] = {&a_chi_xx_cc, &a_chi_yy_cc, &a_chi_zz_cc};

    // Scale by the same 2 mu0/dt prefactor the operator applies to the
    // mass-matrix product.
    const amrex::Real fac = 2.0_rt * PhysConst::mu0 / m_dt;

    for (int d = 0; d < 3; ++d) {
        const int nc = Sdiag[d]->nComp();

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(*chi_cc[d], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& tbx = mfi.tilebox();
            amrex::Array4<amrex::Real> const& chi = chi_cc[d]->array(mfi);
            amrex::Array4<const amrex::Real> const& S = Sdiag[d]->const_array(mfi);
            amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                // Row-sum this block's stencil-band components at (i,j,k),
                // then collocate onto the cell center by index identification
                // (same convention DarwinMLMGPC uses for Z): a plain (i,j,k)
                // fetch already reads the point at S's own native staggering
                // that shares (i,j,k) with the target cell-centered array.
                // This keeps chi_dd collocated with where curl(Z)_d itself
                // would land under the same convention, and avoids zeroing the
                // nodal-dimension Nyquist mode the way pair-averaging would.
                amrex::Real s = 0.0;
                for (int c = 0; c < nc; ++c) {
                    s += S(i,j,k,c);
                }
                chi(i,j,k) = fac*s;
            });
        }
    }
}

void SemiImplicitDarwin::ApplyPECtoZ ( const ablastr::fields::VectorField& a_field,
                                       int lev, const amrex::IntVect& ng ) const
{
    if (!m_has_pec) { return; }
    // Z shares B's staggering, so the B-type PEC image symmetry (tangential
    // components even-mirrored, normal components odd-mirrored and zeroed on
    // the wall plane) is exactly what makes dA = curl(Z) satisfy the E-type
    // PEC symmetry (tangential dA = 0 on the wall).
    PEC::ApplyPECtoBfield(
        a_field,
        m_WarpX->GetFieldBoundaryLo(), m_WarpX->GetFieldBoundaryHi(),
        FieldBoundaryType::PEC, ng,
        m_WarpX->Geom(lev), lev, PatchType::fine, m_WarpX->refRatio());
}

void SemiImplicitDarwin::ApplyPECtodA ( const ablastr::fields::VectorField& a_field,
                                        int lev, const amrex::IntVect& ng ) const
{
    if (!m_has_pec) { return; }
    // dA shares E's staggering (E = -dA/dt), so the E-type PEC image
    // symmetry applies directly.
    PEC::ApplyPECtoEfield(
        a_field,
        m_WarpX->GetFieldBoundaryLo(), m_WarpX->GetFieldBoundaryHi(),
        FieldBoundaryType::PEC, ng,
        m_WarpX->Geom(lev), lev, PatchType::fine, m_WarpX->refRatio());
}

void SemiImplicitDarwin::ApplyEBtoZ ( const ablastr::fields::VectorField& a_field,
                                      int lev ) const
{
    if (!EB::enabled()) { return; }
    BL_PROFILE("SemiImplicitDarwin::ApplyEBtoZ()");

    // Z shares B's staggering, so the B update flags mark the points that are
    // not unknowns of the solve (staircase approximation of the conductor).
    auto const& eb_update_B = m_WarpX->GetEBUpdateBFlag_fp()[lev];
    for (int comp = 0; comp < 3; ++comp) {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(*a_field[comp], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& tbx = mfi.tilebox();
            amrex::Array4<amrex::Real> const& Z = a_field[comp]->array(mfi);
            amrex::Array4<const int> const& update = eb_update_B[comp]->const_array(mfi);
            amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (update(i,j,k) == 0) { Z(i,j,k) = 0.0_rt; }
            });
        }
    }
}

void SemiImplicitDarwin::FillEBImageValues ( const ablastr::fields::VectorField& a_field,
                                             int lev ) const
{
    if (!EB::enabled()) { return; }
    BL_PROFILE("SemiImplicitDarwin::FillEBImageValues()");

    // Depth of the image layer: the bilaplacian and grad-div stencils of an
    // updated point reach 2 points into the conductor.
    constexpr int max_depth = 2;

    auto const& eb_update_B = m_WarpX->GetEBUpdateBFlag_fp()[lev];
    for (int comp = 0; comp < 3; ++comp) {
        amrex::MultiFab& F = *a_field[comp];
        // The images read the original values (wall nodes included), so they
        // are computed from a copy.
        amrex::MultiFab Fsrc(F.boxArray(), F.DistributionMap(), 1, F.nGrowVect());
        amrex::MultiFab::Copy(Fsrc, F, 0, 0, 1, F.nGrowVect());

        // A component nodal along an axis is normal to the wall faces
        // normal to that axis (odd image); cell-centered, it is tangential
        // (even image).
        amrex::GpuArray<int, AMREX_SPACEDIM> nodal{};
        for (int a = 0; a < AMREX_SPACEDIM; ++a) {
            nodal[a] = F.ixType().nodeCentered(a) ? 1 : 0;
        }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(F, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            amrex::Array4<amrex::Real> const& out = F.array(mfi);
            amrex::Array4<const amrex::Real> const& src = Fsrc.const_array(mfi);
            amrex::Array4<const int> const& update = eb_update_B[comp]->const_array(mfi);
            const amrex::Box bx = mfi.growntilebox() & (*eb_update_B[comp])[mfi].box();

            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (update(i,j,k) != 0) { return; }

                // Point at `n` steps from (i,j,k) along axis `a`, and whether
                // it is updated (false outside of the available data)
                auto is_updated = [&] (int a, int n) -> bool {
                    int o[3] = {0, 0, 0};
                    o[a] = n;
                    const int ii = i + o[0], jj = j + o[1], kk = k + o[2];
                    return update.contains(ii,jj,kk) && src.contains(ii,jj,kk)
                        && update(ii,jj,kk) != 0;
                };
                auto value_at = [&] (int a, int n) -> amrex::Real {
                    int o[3] = {0, 0, 0};
                    o[a] = n;
                    return src(i + o[0], j + o[1], k + o[2]);
                };

                int m_min = max_depth + 1;
                amrex::Real sum = 0.0_rt;
                int count = 0;
                for (int a = 0; a < AMREX_SPACEDIM; ++a) {
                    for (int s = -1; s <= 1; s += 2) {
                        // distance to the first updated point along this side
                        int m = 0;
                        for (int n = 1; n <= max_depth; ++n) {
                            if (is_updated(a, n*s)) { m = n; break; }
                        }
                        if (m == 0 || m > m_min) { continue; }

                        amrex::Real image = 0.0_rt;
                        if (nodal[a]) {
                            // The wall is on the last masked node, at m-1.
                            // On it, the value is kept; beyond it, odd image
                            // about the wall value.
                            if (m == 1) {
                                image = src(i,j,k);
                            } else {
                                if (!is_updated(a, 2*(m-1)*s)) { continue; }
                                image = 2.0_rt*value_at(a, (m-1)*s) - value_at(a, 2*(m-1)*s);
                            }
                        } else {
                            // The wall is on the face between m-1 and m:
                            // even image
                            if (!is_updated(a, (2*m-1)*s)) { continue; }
                            image = value_at(a, (2*m-1)*s);
                        }
                        if (m < m_min) { m_min = m; sum = 0.0_rt; count = 0; }
                        sum += image;
                        ++count;
                    }
                }
                if (count > 0) { out(i,j,k) = sum / static_cast<amrex::Real>(count); }
            });
        }
    }
}

void SemiImplicitDarwin::InitEBNullConstants ( int lev )
{
    BL_PROFILE("SemiImplicitDarwin::InitEBNullConstants()");

    const amrex::Geometry& geom = m_WarpX->Geom(lev);
    auto const& eb_update_B = m_WarpX->GetEBUpdateBFlag_fp()[lev];
    for (int comp = 0; comp < 3; ++comp) {
        const amrex::iMultiFab& update_mf = *eb_update_B[comp];

        // A wall face normal to the component exists where an updated point
        // has a masked neighbor along an axis on which the component is
        // nodal: there the image is odd, and a constant is not a null vector.
        amrex::GpuArray<int, AMREX_SPACEDIM> nodal{};
        for (int a = 0; a < AMREX_SPACEDIM; ++a) {
            nodal[a] = update_mf.ixType().nodeCentered(a) ? 1 : 0;
        }
        amrex::ReduceOps<amrex::ReduceOpMax> reduce_op;
        amrex::ReduceData<int> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;

        // Number of unique updated points, from the flags as a real field
        amrex::MultiFab updated(update_mf.boxArray(), update_mf.DistributionMap(), 1, 0);

        for (amrex::MFIter mfi(update_mf); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.validbox();
            amrex::Array4<const int> const& update = update_mf.const_array(mfi);
            amrex::Array4<amrex::Real> const& upd = updated.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                upd(i,j,k) = (update(i,j,k) != 0) ? 1.0_rt : 0.0_rt;
            });
            reduce_op.eval(bx, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
            {
                if (update(i,j,k) == 0) { return {0}; }
                for (int a = 0; a < AMREX_SPACEDIM; ++a) {
                    if (!nodal[a]) { continue; }
                    int o[3] = {0, 0, 0};
                    o[a] = 1;
                    if (update(i-o[0], j-o[1], k-o[2]) == 0 ||
                        update(i+o[0], j+o[1], k+o[2]) == 0) { return {1}; }
                }
                return {0};
            });
        }
        int has_normal_wall = amrex::get<0>(reduce_data.value(reduce_op));
        amrex::ParallelAllReduce::Max(has_normal_wall, amrex::ParallelContext::CommunicatorSub());

        m_null_constant_comp[comp] = (has_normal_wall == 0);
        m_eb_num_updated[comp] = updated.sum_unique(0, false, geom.periodicity());
    }
    m_eb_null_constants_initialized = true;
}

void SemiImplicitDarwin::ProjectOutNullConstants ( const ablastr::fields::VectorField& a_field,
                                                   int lev ) const
{
    if (!m_has_pec && !EB::enabled()) { return; }
    BL_PROFILE("SemiImplicitDarwin::ProjectOutNullConstants()");

    const amrex::Geometry& geom = m_WarpX->Geom(lev);
    if (EB::enabled()) {
        // The masked points are zero, so the sum runs over the updated
        // points, and the mean is removed from those only.
        auto const& eb_update_B = m_WarpX->GetEBUpdateBFlag_fp()[lev];
        for (int comp = 0; comp < 3; ++comp) {
            if (!m_null_constant_comp[comp] || m_eb_num_updated[comp] <= 0.0_rt) { continue; }
            const amrex::Real mean = a_field[comp]->sum_unique(0, false, geom.periodicity())
                / m_eb_num_updated[comp];
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (amrex::MFIter mfi(*a_field[comp], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                amrex::Array4<amrex::Real> const& Z = a_field[comp]->array(mfi);
                amrex::Array4<const int> const& update = eb_update_B[comp]->const_array(mfi);
                amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    if (update(i,j,k) != 0) { Z(i,j,k) -= mean; }
                });
            }
        }
        return;
    }
    for (int comp = 0; comp < 3; ++comp) {
        if (!m_null_constant_comp[comp]) { continue; }
        // The component is only nodal in periodic directions, so its number
        // of unique points (excluding the points shared between boxes and the
        // periodic images, consistently with the masked dot product used by
        // GMRES) is the number of cells in the domain.
        const amrex::Real mean = a_field[comp]->sum_unique(0, false, geom.periodicity())
            / static_cast<amrex::Real>(geom.Domain().numPts());
        a_field[comp]->plus(-mean, 0, 1, 0);
    }
}

void SemiImplicitDarwin::FoldGuardCellsAtPEC ( const ablastr::fields::VectorField& a_field,
                                               int lev ) const
{
    if (!m_has_pec) { return; }
    // At a PEC wall, the inductive E-field gathered by the particles reads
    // guard cells holding the E-type image values (see ApplyPECtodA), so the
    // energy-consistent deposition, i.e., the adjoint of that gather, folds the
    // guard-cell deposits back into the domain with the same image symmetry:
    // tangential components odd, normal components even. This is the fold of
    // PEC::ApplyReflectiveBoundarytoJfield for absorbing particles, and it is
    // used here whatever the particle boundary condition. In particular,
    // WarpX::ApplyJfieldBoundary would use the opposite symmetry for
    // reflecting particles, which makes the deposited current inconsistent
    // with both the gather and the linear operator, and drives an instability
    // at the walls. Only the transverse (curl) part of the current enters the
    // Darwin solve, so the charge-conserving fold is not needed here.
    const amrex::Array<ParticleBoundaryType, AMREX_SPACEDIM> no_particle_reflection =
        {{AMREX_D_DECL(ParticleBoundaryType::Absorbing,
                       ParticleBoundaryType::Absorbing,
                       ParticleBoundaryType::Absorbing)}};
    PEC::ApplyReflectiveBoundarytoJfield(
        a_field[0], a_field[1], a_field[2],
        m_WarpX->GetFieldBoundaryLo(), m_WarpX->GetFieldBoundaryHi(),
        no_particle_reflection, no_particle_reflection,
        m_WarpX->Geom(lev), lev, PatchType::fine, m_WarpX->refRatio());
}

amrex::Real SemiImplicitDarwin::ComputeMeanScaledMassMatrix () const
{
    BL_PROFILE("SemiImplicitDarwin::ComputeMeanScaledMassMatrix()");

    using ablastr::fields::Direction;

    const int lev = 0;
    const amrex::MultiFab* Sdiag[3] = {
        m_WarpX->m_fields.get(FieldType::MassMatrices_X, Direction{0}, lev),
        m_WarpX->m_fields.get(FieldType::MassMatrices_Y, Direction{1}, lev),
        m_WarpX->m_fields.get(FieldType::MassMatrices_Z, Direction{2}, lev)};
    const int nc[3] = {Sdiag[0]->nComp(), Sdiag[1]->nComp(), Sdiag[2]->nComp()};

    // Same row sums and index identification as ComputeScaledMassMatrixCC,
    // reduced over the cell-centered boxes without storing them. With an
    // embedded boundary, the mean is taken over the points where E is
    // updated (the E update flags, read with the same index identification),
    // so that the region covered by the conductor does not dilute it.
    const bool eb_enabled = EB::enabled();
    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum> reduce_op;
    amrex::ReduceData<amrex::Real, amrex::Long> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

    for (int d = 0; d < 3; ++d) {
        const int ncomp = nc[d];
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(m_divZ, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.tilebox();
            amrex::Array4<const amrex::Real> const& S = Sdiag[d]->const_array(mfi);
            amrex::Array4<const int> update_E;
            if (eb_enabled) {
                update_E = m_WarpX->GetEBUpdateEFlag_fp()[lev][d]->const_array(mfi);
            }
            reduce_op.eval(bx, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
            {
                if (update_E && update_E(i,j,k) == 0) { return {0.0_rt, 0}; }
                amrex::Real s = 0.0;
                for (int c = 0; c < ncomp; ++c) {
                    s += S(i,j,k,c);
                }
                return {s, 1};
            });
        }
    }

    auto const reduced = reduce_data.value(reduce_op);
    amrex::Real sum = amrex::get<0>(reduced);
    amrex::ParallelAllReduce::Sum(sum, amrex::ParallelContext::CommunicatorSub());

    // Without an embedded boundary, every point counts
    amrex::Real npts = 3.0_rt * static_cast<amrex::Real>(m_divZ.boxArray().numPts());
    if (eb_enabled) {
        amrex::Long count = amrex::get<1>(reduced);
        amrex::ParallelAllReduce::Sum(count, amrex::ParallelContext::CommunicatorSub());
        if (count == 0) { return 0.0_rt; }
        npts = static_cast<amrex::Real>(count);
    }

    const amrex::Real fac = 2.0_rt * PhysConst::mu0 / m_dt;
    return fac * sum / npts;
}

// NOLINTNEXTLINE(readability-make-member-function-const): writes m_divZ except in RZ
void SemiImplicitDarwin::AddGradDivZTerm ( const ablastr::fields::VectorField& a_rhs,
                                           const ablastr::fields::VectorField& a_Z,
                                           int lev )
{
    if (m_graddiv_alpha == 0.0_rt) { return; }
    BL_PROFILE("SemiImplicitDarwin::AddGradDivZTerm()");

#if defined(WARPX_DIM_1D_Z) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_3D)
    // Each component of the B-staggered Z is nodal in its own direction, so
    // the forward difference of each component gives a cell-centered div(Z),
    // and the backward difference of that gives a gradient back on Z's
    // staggering. This pair makes the term symmetric positive semidefinite,
    // and curl-free since the backward gradient commutes with the curl
    // stencils.
    const auto dxinv = m_WarpX->Geom(lev).InvCellSizeArray();
    const amrex::Real alpha = m_graddiv_alpha;

    // div(Z) is evaluated on each box grown by one cell (reading the periodic
    // and PEC image values in the guard cells of a_Z) and consumed by the
    // gradient within the same box, which avoids a boundary fill. This is why
    // the loop is not tiled: tiles grown by one cell would overlap.
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(m_divZ, false); mfi.isValid(); ++mfi)
    {
        amrex::Array4<amrex::Real> const& divZ = m_divZ.array(mfi);

        amrex::Array4<const amrex::Real> const& Zx = a_Z[0]->const_array(mfi);
        amrex::Array4<const amrex::Real> const& Zy = a_Z[1]->const_array(mfi);
        amrex::Array4<const amrex::Real> const& Zz = a_Z[2]->const_array(mfi);

        amrex::Array4<amrex::Real> const& Fx = a_rhs[0]->array(mfi);
        amrex::Array4<amrex::Real> const& Fy = a_rhs[1]->array(mfi);
        amrex::Array4<amrex::Real> const& Fz = a_rhs[2]->array(mfi);

        const amrex::Box gbx = amrex::grow(mfi.validbox(), 1);
        const amrex::Box tbx = amrex::convert(mfi.validbox(), a_rhs[0]->ixType());
        const amrex::Box tby = amrex::convert(mfi.validbox(), a_rhs[1]->ixType());
        const amrex::Box tbz = amrex::convert(mfi.validbox(), a_rhs[2]->ixType());

#if defined(WARPX_DIM_1D_Z)
        // Only Zz varies along z, so only it enters div(Z) and gets a gradient
        const amrex::Real dzi = dxinv[0];
        amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            divZ(i,j,k) = (Zz(i+1,j,k) - Zz(i,j,k))*dzi;
        });
        amrex::ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Fz(i,j,k) -= alpha*(divZ(i,j,k) - divZ(i-1,j,k))*dzi;
        });
        amrex::ignore_unused(Zx, Zy, Fx, Fy, tbx, tby);
#elif defined(WARPX_DIM_XZ)
        // The out-of-plane component Zy does not enter div(Z) and gets no gradient
        const amrex::Real dxi = dxinv[0];
        const amrex::Real dzi = dxinv[1];
        amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            divZ(i,j,k) = (Zx(i+1,j,k) - Zx(i,j,k))*dxi
                        + (Zz(i,j+1,k) - Zz(i,j,k))*dzi;
        });
        amrex::ParallelFor(tbx, tbz,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Fx(i,j,k) -= alpha*(divZ(i,j,k) - divZ(i-1,j,k))*dxi;
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Fz(i,j,k) -= alpha*(divZ(i,j,k) - divZ(i,j-1,k))*dzi;
            });
        amrex::ignore_unused(Zy, Fy, tby);
#else
        const amrex::Real dxi = dxinv[0];
        const amrex::Real dyi = dxinv[1];
        const amrex::Real dzi = dxinv[2];
        amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            divZ(i,j,k) = (Zx(i+1,j,k) - Zx(i,j,k))*dxi
                        + (Zy(i,j+1,k) - Zy(i,j,k))*dyi
                        + (Zz(i,j,k+1) - Zz(i,j,k))*dzi;
        });
        amrex::ParallelFor(tbx, tby, tbz,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Fx(i,j,k) -= alpha*(divZ(i,j,k) - divZ(i-1,j,k))*dxi;
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Fy(i,j,k) -= alpha*(divZ(i,j,k) - divZ(i,j-1,k))*dyi;
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Fz(i,j,k) -= alpha*(divZ(i,j,k) - divZ(i,j,k-1))*dzi;
            });
#endif
    }
#else
    amrex::ignore_unused(a_rhs, a_Z, lev);
#endif
}
