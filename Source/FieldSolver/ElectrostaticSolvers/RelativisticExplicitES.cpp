/* Copyright 2024 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Remi Lehe, Roelof Groenewald, Arianna Formenti, Revathi Jambunathan
 *
 * License: BSD-3-Clause-LBNL
 */
#include "RelativisticExplicitES.H"

#include "Fields.H"
#include "Particles/MultiParticleContainer.H"
#include "Particles/WarpXParticleContainer.H"
#include "WarpX.H"


using namespace amrex;

void RelativisticExplicitES::InitData () {
    auto & warpx = WarpX::GetInstance();
    bool prepare_field_solve = (WarpX::electrostatic_solver_id == ElectrostaticSolverAlgo::Relativistic);
    // check if any of the particle containers have initialize_self_fields = True
    for (auto const& species : warpx.GetPartContainer()) {
        prepare_field_solve |= species->initialize_self_fields;
    }
    prepare_field_solve |= m_poisson_boundary_handler->m_boundary_potential_specified;

    if (prepare_field_solve) {
        m_poisson_boundary_handler->DefinePhiBCs(warpx.Geom(0));
    }
}

void RelativisticExplicitES::ComputeSpaceChargeField (
    ablastr::fields::MultiFabRegister& fields,
    MultiParticleContainer& mpc,
    [[maybe_unused]] MultiFluidContainer* mfl,
    int max_level,
    bool verbose_step)
{
    ABLASTR_PROFILE("RelativisticExplicitES::ComputeSpaceChargeField");

    using ablastr::fields::MultiLevelVectorField;
    using warpx::fields::FieldType;

    const bool always_run_solve = (WarpX::electrostatic_solver_id == ElectrostaticSolverAlgo::Relativistic);

    MultiLevelVectorField Efield_fp = fields.get_mr_levels_alldirs(FieldType::Efield_fp, max_level);
    MultiLevelVectorField Bfield_fp = fields.get_mr_levels_alldirs(FieldType::Bfield_fp, max_level);

    // Loop over the species and add their space-charge contribution to E and B.
    // Note that the fields calculated here does not include the E field
    // due to simulation boundary potentials
    for (auto const& species : mpc) {
        if (always_run_solve || (species->initialize_self_fields)) {
            int const verbosity = verbose_step ? species->self_fields_verbosity : 0;
            AddSpaceChargeField(*species, Efield_fp, Bfield_fp, verbosity);
        }
    }

    // Add the field due to the boundary potentials
    if (always_run_solve || (m_poisson_boundary_handler->m_boundary_potential_specified))
    {
        AddBoundaryField(Efield_fp);
    }
}

void RelativisticExplicitES::AddSpaceChargeField (
    WarpXParticleContainer& pc,
    ablastr::fields::MultiLevelVectorField& Efield_fp,
    ablastr::fields::MultiLevelVectorField& Bfield_fp,
    int const verbosity)
{
    ABLASTR_PROFILE("RelativisticExplicitES::AddSpaceChargeField");

    if (pc.getCharge() == 0) { return; }

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        WarpX::GetInstance().getEpsilonR() == 1._rt,
        "initialize_self_fields is not supported with warpx.epsilon_r != 1; "
        "the relativistic self-field initialization assumes vacuum Maxwell equations.");

#ifdef WARPX_DIM_RZ
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(WarpX::n_rz_azimuthal_modes == 1,
                                     "Error: RZ electrostatic only implemented for a single mode");
#endif

    auto & warpx = WarpX::GetInstance();

    // Allocate fields for charge and potential
    Vector<std::unique_ptr<MultiFab>> rho(num_levels);
    Vector<std::unique_ptr<MultiFab>> rho_coarse(num_levels); // Used in order to interpolate between levels
    Vector<std::unique_ptr<MultiFab>> phi(num_levels);
    // Use number of guard cells used for local deposition of rho
    const amrex::IntVect ng = warpx.get_ng_depos_rho();
    for (int lev = 0; lev < num_levels; lev++) {
        BoxArray nba = warpx.boxArray(lev);
        nba.surroundingNodes();
        rho[lev] = std::make_unique<MultiFab>(nba, warpx.DistributionMap(lev), 1, ng);
        rho[lev]->setVal(0.);
        phi[lev] = std::make_unique<MultiFab>(nba, warpx.DistributionMap(lev), 1, 1);
        phi[lev]->setVal(0.);
        if (lev > 0) {
            // For MR levels: allocated the coarsened version of rho
            BoxArray cba = nba;
            cba.coarsen(warpx.refRatio(lev-1));
            rho_coarse[lev] = std::make_unique<MultiFab>(cba, warpx.DistributionMap(lev), 1, ng);
            rho_coarse[lev]->setVal(0.);
        }
    }
    // Deposit particle charge density (source of Poisson solver)
    // The options below are identical to those in MultiParticleContainer::DepositCharge
    bool const local = true;
    bool const reset = false;
    bool const interpolate_across_levels = false;
    if ( !pc.do_not_deposit) {
        pc.DepositCharge(amrex::GetVecOfPtrs(rho),
            local, reset,
            interpolate_across_levels);
    }

    // Apply filter, perform MPI exchange, interpolate across levels
    const Vector<std::unique_ptr<MultiFab>> rho_buf(num_levels);
    warpx.SyncRho(
        amrex::GetVecOfPtrs(rho),
        amrex::GetVecOfPtrs(rho_coarse),
        amrex::GetVecOfPtrs(rho_buf));

    for (int lev = 0; lev < num_levels; ++lev) {
        warpx.FinalizeRhoOnLevel(lev, rho[lev].get(), PatchType::fine);
    }

    // Get the particle beta vector
    bool const local_average = false; // Average across all MPI ranks
    std::array<ParticleReal, 3> beta_pr = pc.meanParticleVelocity(local_average);
    std::array<Real, 3> beta;
    for (int i=0 ; i < static_cast<int>(beta.size()) ; i++) {
        beta[i] = beta_pr[i]/PhysConst::c; // Normalize
    }

    // The convergence and verbosity settings are given per species for the
    // relativistic solver; the remaining MLMG options are shared.
    auto species_mlmg_options = m_mlmg_options;
    species_mlmg_options.relative_tolerance = pc.self_fields_required_precision;
    species_mlmg_options.absolute_tolerance = pc.self_fields_absolute_tolerance;
    species_mlmg_options.max_iters = pc.self_fields_max_iters;
    species_mlmg_options.verbosity = verbosity;

    // Compute the potential phi, by solving the Poisson equation
    computePhi( amrex::GetVecOfPtrs(rho), amrex::GetVecOfPtrs(phi),
                beta, species_mlmg_options, is_igf_2d_slices);

    // Compute the corresponding electric and magnetic field, from the potential phi
    computeE( Efield_fp, amrex::GetVecOfPtrs(phi), beta );
    computeB( Bfield_fp, amrex::GetVecOfPtrs(phi), beta );

}

void RelativisticExplicitES::AddBoundaryField (ablastr::fields::MultiLevelVectorField& Efield_fp)
{
    ABLASTR_PROFILE("RelativisticExplicitES::AddBoundaryField");

    auto & warpx = WarpX::GetInstance();

    // Allocate fields for charge and potential
    Vector<std::unique_ptr<MultiFab>> rho(num_levels);
    Vector<std::unique_ptr<MultiFab>> phi(num_levels);
    // Use number of guard cells used for local deposition of rho
    const amrex::IntVect ng = warpx.get_ng_depos_rho();
    for (int lev = 0; lev < num_levels; lev++) {
        BoxArray nba = warpx.boxArray(lev);
        nba.surroundingNodes();
        rho[lev] = std::make_unique<amrex::MultiFab>(nba, warpx.DistributionMap(lev), 1, ng);
        rho[lev]->setVal(0.);
        phi[lev] = std::make_unique<amrex::MultiFab>(nba, warpx.DistributionMap(lev), 1, 1);
        phi[lev]->setVal(0.);
    }

    // Set the boundary potentials appropriately
    setPhiBC( amrex::GetVecOfPtrs(phi), warpx.gett_new(0));

    // beta is zero for boundaries
    const std::array<Real, 3> beta = {0._rt};

    // Compute the potential phi, by solving the Poisson equation
    computePhi( amrex::GetVecOfPtrs(rho), amrex::GetVecOfPtrs(phi),
                beta, m_mlmg_options, is_igf_2d_slices);

    // Compute the corresponding electric field, from the potential phi.
    computeE( Efield_fp, amrex::GetVecOfPtrs(phi), beta );
}
