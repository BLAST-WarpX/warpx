 /* Copyright 2024 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: S. Eric Clark (Helion Energy, Inc.)
 *
 * License: BSD-3-Clause-LBNL
 */

#include "ProjectionDivCleaner.H"

#include "BoundaryConditions/WarpX_PEC.H"
#include "Fields.H"
#include <Initialization/ExternalField.H>
#include <WarpX.H>
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
    #include <FieldSolver/FiniteDifferenceSolver/FiniteDifferenceAlgorithms/CylindricalYeeAlgorithm.H>
#elif defined(WARPX_DIM_RSPHERE)
    #include <FieldSolver/FiniteDifferenceSolver/FiniteDifferenceAlgorithms/SphericalYeeAlgorithm.H>
#else
    #include <FieldSolver/FiniteDifferenceSolver/FiniteDifferenceAlgorithms/CartesianYeeAlgorithm.H>
    #include <FieldSolver/FiniteDifferenceSolver/FiniteDifferenceAlgorithms/CartesianNodalAlgorithm.H>
#endif
#include <ablastr/profiler/ProfilerWrapper.H>
#include <ablastr/utils/Communication.H>

#include <AMReX_MLPoisson.H>
#include <AMReX_MLNodeLaplacian.H>
#include <AMReX_MultiFabUtil.H>

#include <algorithm>
#include <map>

using namespace amrex;

namespace warpx::initialization {

ProjectionDivCleaner::ProjectionDivCleaner(std::string const& a_field_name, bool a_vector_potential,
                                           int a_comp) :
    m_field_name{a_field_name},
    m_grid_type{WarpX::grid_type},
    m_vector_potential{a_vector_potential},
    m_comp{a_comp}
{
    using ablastr::fields::Direction;
    ReadParameters();

    auto& warpx = WarpX::GetInstance();

    // Only div clean level 0
    if (warpx.finestLevel() > 0) {
        ablastr::warn_manager::WMRecordWarning("Projection Div Cleaner",
            "Multiple AMR levels detected, only first level has been cleaned.",
            ablastr::warn_manager::WarnPriority::low);
    }

    m_solution.resize(m_levels);
    m_source.resize(m_levels);

    const int ncomps = WarpX::ncomps;
    const amrex::IntVect ng = amrex::max(
        warpx.m_fields.get(m_field_name, Direction{0}, 0)->nGrowVect(),
        amrex::IntVect(1));

    IntVect nodal_flag{};
    if (m_grid_type == GridType::Collocated || m_vector_potential) {
        nodal_flag = IntVect::TheNodeVector();
    } else {
        nodal_flag = IntVect::TheCellVector();
    }


    for (int lev = 0; lev < m_levels; ++lev)
    {
        // Default BoxArray and DistributionMap for initializing the output MultiFab, m_mf_output.
        const amrex::BoxArray& ba = warpx.boxArray(lev);
        const amrex::DistributionMapping& dmap = warpx.DistributionMap(lev);

        m_solution[lev].reset();
        m_source[lev].reset();

        const auto tag1 = amrex::MFInfo().SetTag("div_cleaner_solution");
        m_solution[lev] = std::make_unique<MultiFab>(amrex::convert(ba, nodal_flag),
            dmap, ncomps, ng, tag1);
        const auto tag2 = amrex::MFInfo().SetTag("div_cleaner_source");
        m_source[lev] = std::make_unique<MultiFab>(amrex::convert(ba, nodal_flag),
            dmap, ncomps, ng, tag2);

        m_solution[lev]->setVal(0.0, ng);
        m_source[lev]->setVal(0.0, ng);
    }

    auto cell_size = WarpX::CellSize(0);
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
    CylindricalYeeAlgorithm::InitializeStencilCoefficients( cell_size,
        m_h_stencil_coefs_x, m_h_stencil_coefs_z );
#elif defined(WARPX_DIM_RSPHERE)
    SphericalYeeAlgorithm::InitializeStencilCoefficients( cell_size,
        m_h_stencil_coefs_x );
#else
    if (m_grid_type == GridType::Collocated) {
        CartesianNodalAlgorithm::InitializeStencilCoefficients( cell_size,
            m_h_stencil_coefs_x, m_h_stencil_coefs_y, m_h_stencil_coefs_z );
    } else {
        CartesianYeeAlgorithm::InitializeStencilCoefficients( cell_size,
            m_h_stencil_coefs_x, m_h_stencil_coefs_y, m_h_stencil_coefs_z );
    }
#endif

    if (!m_h_stencil_coefs_x.empty()) {
        m_stencil_coefs_x.resize(m_h_stencil_coefs_x.size());
        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                              m_h_stencil_coefs_x.begin(), m_h_stencil_coefs_x.end(),
                              m_stencil_coefs_x.begin());
    }
    if (!m_h_stencil_coefs_y.empty()) {
        m_stencil_coefs_y.resize(m_h_stencil_coefs_y.size());
        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                              m_h_stencil_coefs_y.begin(), m_h_stencil_coefs_y.end(),
                              m_stencil_coefs_y.begin());
    }
    if (!m_h_stencil_coefs_z.empty()) {
        m_stencil_coefs_z.resize(m_h_stencil_coefs_z.size());
        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                              m_h_stencil_coefs_z.begin(), m_h_stencil_coefs_z.end(),
                              m_stencil_coefs_z.begin());
    }
    amrex::Gpu::synchronize();
}

void
ProjectionDivCleaner::ReadParameters ()
{
    // Initialize tolerance based on field precision
    if constexpr (std::is_same_v<Real, float>) {
        m_rtol = 5e-5;
        m_atol = 0.0;
    }
    else {
        m_rtol = 5e-12;
        m_atol = 0.0;
    }

    const ParmParse pp_div_cleaner("warpx.projection_div_cleaner");

    // Defaults to rtol 5e-12 for double fields and 5e-5 for single
    utils::parser::queryWithParser(pp_div_cleaner, "atol", m_atol);
    utils::parser::queryWithParser(pp_div_cleaner, "rtol", m_rtol);
}

void
ProjectionDivCleaner::solve ()
{
    // Get WarpX object
    auto & warpx = WarpX::GetInstance();

    const auto& ba = warpx.boxArray();
    const auto& dmap = warpx.DistributionMap();
    const auto& geom = warpx.Geom();

    // Pull boundary conditions from WarpX class
    // bogus values are overwritten.
    amrex::Array<LinOpBCType,AMREX_SPACEDIM> lobc({AMREX_D_DECL(LinOpBCType::bogus,
                                                                LinOpBCType::bogus,
                                                                LinOpBCType::bogus)});
    amrex::Array<LinOpBCType,AMREX_SPACEDIM> hibc({AMREX_D_DECL(LinOpBCType::bogus,
                                                                LinOpBCType::bogus,
                                                                LinOpBCType::bogus)});

    // In electromagnetic solvers (Yee, HybridPIC), grid B fields obey magnetic PEC/PMC
    // boundary conditions (B_n = 0 on PEC -> Neumann phi; B_t = 0 on PMC -> Dirichlet phi),
    // which are dual to the E-like boundary conditions obeyed by vector potential A.
    // In electrostatic/magnetostatic modes (and for externally-applied particle B fields),
    // field_boundary_lo/hi specifies electrostatic potential BCs (Dirichlet/Neumann on phi_E)
    // rather than superconducting walls excluding external magnet coils, so keep the
    // original Dirichlet-on-PEC / Neumann-on-Neumann mapping.
    const bool use_em_bfield_bc = !m_vector_potential
        && (WarpX::electromagnetic_solver_id != ElectromagneticSolverAlgo::None)
        && (m_field_name == "Bfield_fp_external");
    const std::map<FieldBoundaryType, LinOpBCType> bcmap = use_em_bfield_bc
        ? std::map<FieldBoundaryType, LinOpBCType>{
            {FieldBoundaryType::PEC, LinOpBCType::Neumann},
            {FieldBoundaryType::Neumann, LinOpBCType::Dirichlet}, // Note that PMC is the same as Neumann
            {FieldBoundaryType::Periodic, LinOpBCType::Periodic},
            {FieldBoundaryType::None, LinOpBCType::Neumann}
        }
        : std::map<FieldBoundaryType, LinOpBCType>{
            {FieldBoundaryType::PEC, LinOpBCType::Dirichlet},
            {FieldBoundaryType::Neumann, LinOpBCType::Neumann}, // Note that PMC is the same as Neumann
            {FieldBoundaryType::Periodic, LinOpBCType::Periodic},
            {FieldBoundaryType::None, LinOpBCType::Neumann}
        };

    for (int idim=0; idim<AMREX_SPACEDIM; idim++){
        auto itlo = bcmap.find(WarpX::field_boundary_lo[idim]);
        auto ithi = bcmap.find(WarpX::field_boundary_hi[idim]);
        if (itlo == bcmap.end() || ithi == bcmap.end()) {
            WARPX_ABORT_WITH_MESSAGE(
                "Field boundary conditions have to be either periodic, PEC, PMC, or neumann "
                "when using the MLMG projection based divergence cleaner solver."
            );
        }

        lobc[idim] = itlo->second;
        hibc[idim] = ithi->second;
    }

    LPInfo info;
    info.setAgglomeration(m_agglomeration);
    info.setConsolidation(m_consolidation);
    info.setMaxCoarseningLevel(m_max_coarsening_level);
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
    info.setMetricTerm(true);
#endif


    for (int ilev = 0; ilev < m_levels; ++ilev)
    {
        if (m_grid_type == GridType::Collocated || m_vector_potential) {
#if defined(AMREX_USE_EB)
            const amrex::Vector<amrex::EBFArrayBoxFactory const *> eb_farray_box_factory{};
#else
            const amrex::Vector<amrex::FabFactory<amrex::FArrayBox> const*> eb_farray_box_factory{};
#endif

            MLNodeLaplacian linop({geom[ilev]}, {ba[ilev]}, {dmap[ilev]}, info, eb_farray_box_factory, 1.0_rt);
            runMLMG<MLNodeLaplacian>(linop, lobc, hibc, ilev);
        } else {
            MLPoisson linop({geom[ilev]}, {ba[ilev]}, {dmap[ilev]}, info);
            runMLMG<MLPoisson>(linop, lobc, hibc, ilev);
        }
        // Synchronize the ghost cells, do halo exchange
        ablastr::utils::communication::FillBoundary(*m_solution[ilev],
                                                m_solution[ilev]->nGrowVect(),
                                                WarpX::do_single_precision_comms,
                                                geom[ilev].periodicity(),
                                                true);
    }
}

void
ProjectionDivCleaner::setSourceFromField ()
{
    using ablastr::fields::Direction;

    // Get WarpX object
    auto & warpx = WarpX::GetInstance();
    const auto& geom = warpx.Geom();

    // This function will compute -divB and store it in the source multifab
    for (int ilev = 0; ilev < m_levels; ++ilev)
    {
        // Grab B-field multifabs at this level, aliasing the single component to clean.
        // External fields may stack several independent field maps as separate components,
        // so we clean one component (one map) at a time with the same single-field machinery.
        amrex::MultiFab Bx(
            *warpx.m_fields.get(m_field_name, Direction{0}, ilev),
            amrex::make_alias, m_comp, 1);
        amrex::MultiFab By(
            *warpx.m_fields.get(m_field_name, Direction{1}, ilev),
            amrex::make_alias, m_comp, 1);
        amrex::MultiFab Bz(
            *warpx.m_fields.get(m_field_name, Direction{2}, ilev),
            amrex::make_alias, m_comp, 1);

        // Synchronize the ghost cells, do halo exchange
        // This is done to ensure the boundaries ae filled prior to
        // generating source
        ablastr::utils::communication::FillBoundary(Bx,
                Bx.nGrowVect(),
                WarpX::do_single_precision_comms,
                geom[ilev].periodicity(),
                true);
        ablastr::utils::communication::FillBoundary(By,
                By.nGrowVect(),
                WarpX::do_single_precision_comms,
                geom[ilev].periodicity(),
                true);
        ablastr::utils::communication::FillBoundary(Bz,
                Bz.nGrowVect(),
                WarpX::do_single_precision_comms,
                geom[ilev].periodicity(),
                true);

        amrex::Gpu::streamSynchronize();

        WarpX::ComputeDivB(
            *m_source[ilev],
            0,
            {&Bx, &By, &Bz},
            WarpX::CellSize(0)
            );

        m_source[ilev]->mult(-1._rt);

        // Synchronize the ghost cells, do halo exchange
        ablastr::utils::communication::FillBoundary(*m_source[ilev],
                                                m_source[ilev]->nGrowVect(),
                                                WarpX::do_single_precision_comms,
                                                geom[ilev].periodicity(),
                                                true);
    }
}

template <typename T>
AMREX_FORCE_INLINE
void correctFieldCartesian_kernel (
    const Box & tbx, const Box & tby, const Box & tbz,
    Real const * const AMREX_RESTRICT coefs_x,
    Real const * const AMREX_RESTRICT coefs_y,
    Real const * const AMREX_RESTRICT coefs_z,
    const int n_coefs_x, const int n_coefs_y, const int n_coefs_z,
    amrex::Array4<Real> const& Bx_arr,
    amrex::Array4<Real> const& By_arr,
    amrex::Array4<Real> const& Bz_arr,
    amrex::Array4<Real> const& sol_arr
    )
{
    amrex::ParallelFor(tbx, tby, tbz,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Bx_arr(i,j,k) += T::DownwardDx(sol_arr, coefs_x, n_coefs_x, i, j, k);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            By_arr(i,j,k) += T::DownwardDy(sol_arr, coefs_y, n_coefs_y, i, j, k);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Bz_arr(i,j,k) += T::DownwardDz(sol_arr, coefs_z, n_coefs_z, i, j, k);
        });
}

void
ProjectionDivCleaner::correctField ()
{
    using ablastr::fields::Direction;

    // Get WarpX object
    auto & warpx = WarpX::GetInstance();
    const auto& geom = warpx.Geom();

    // This function computes the gradient of the solution and subtracts out divB component from B
    for (int ilev = 0; ilev < m_levels; ++ilev)
    {
        // Grab field multifabs at this level, aliasing the single component to clean.
        // External fields may stack several independent field maps as separate components,
        // so we correct one component (one map) at a time with the same single-field machinery.
        amrex::MultiFab Bx(
            *warpx.m_fields.get(m_field_name, Direction{0}, ilev),
            amrex::make_alias, m_comp, 1);
        amrex::MultiFab By(
            *warpx.m_fields.get(m_field_name, Direction{1}, ilev),
            amrex::make_alias, m_comp, 1);
        amrex::MultiFab Bz(
            *warpx.m_fields.get(m_field_name, Direction{2}, ilev),
            amrex::make_alias, m_comp, 1);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*m_solution[ilev], TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            // Grab references to B field arrays for this grid/tile
            amrex::Array4<Real> const& Bx_arr = Bx.array(mfi);
            Real const * const AMREX_RESTRICT coefs_x = m_stencil_coefs_x.dataPtr();
            auto const n_coefs_x = static_cast<int>(m_stencil_coefs_x.size());
            const Box& tbx = mfi.tilebox(Bx.ixType().toIntVect());

#if !defined(WARPX_DIM_RZ) && !defined(WARPX_DIM_RCYLINDER) && !defined(WARPX_DIM_RSPHERE)
            amrex::Array4<Real> const& By_arr = By.array(mfi);
            Real const * const AMREX_RESTRICT coefs_y = m_stencil_coefs_y.dataPtr();
            auto const n_coefs_y = static_cast<int>(m_stencil_coefs_y.size());
            const Box& tby = mfi.tilebox(By.ixType().toIntVect());
#endif

#if !defined(WARPX_DIM_RSPHERE)
            amrex::Array4<Real> const& Bz_arr = Bz.array(mfi);
            Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
            auto const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());
            const Box& tbz = mfi.tilebox(Bz.ixType().toIntVect());
#endif

            amrex::Array4<Real> const& sol_arr = m_solution[ilev]->array(mfi);

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
            amrex::ParallelFor(tbx, tbz,
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/)
            {
                Bx_arr(i,j,0) += CylindricalYeeAlgorithm::DownwardDr(sol_arr, coefs_x, n_coefs_x, i, j, 0, 0);
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/)
            {
                Bz_arr(i,j,0) += CylindricalYeeAlgorithm::DownwardDz(sol_arr, coefs_z, n_coefs_z, i, j, 0, 0);
            });
#elif defined(WARPX_DIM_RSPHERE)
            amrex::ParallelFor(tbx,
            [=] AMREX_GPU_DEVICE (int i, int /*j*/, int /*k*/)
            {
                Bx_arr(i,0,0) += SphericalYeeAlgorithm::DownwardDr(sol_arr, coefs_x, n_coefs_x, i, 0, 0, 0);
            });
#else
            if (m_grid_type == GridType::Collocated)
            {
                correctFieldCartesian_kernel<CartesianNodalAlgorithm>(tbx, tby, tbz, coefs_x, coefs_y, coefs_z,
                    n_coefs_x, n_coefs_y, n_coefs_z, Bx_arr, By_arr, Bz_arr, sol_arr);
            } else {
                correctFieldCartesian_kernel<CartesianYeeAlgorithm>(tbx, tby, tbz, coefs_x, coefs_y, coefs_z,
                    n_coefs_x, n_coefs_y, n_coefs_z, Bx_arr, By_arr, Bz_arr, sol_arr);
            }
#endif
        }
        // Synchronize the ghost cells, do halo exchange
        ablastr::utils::communication::FillBoundary(Bx,
                                                    Bx.nGrowVect(),
                                                    WarpX::do_single_precision_comms,
                                                    geom[ilev].periodicity(),
                                                    true);
        ablastr::utils::communication::FillBoundary(By,
                                                    By.nGrowVect(),
                                                    WarpX::do_single_precision_comms,
                                                    geom[ilev].periodicity(),
                                                    true);
        ablastr::utils::communication::FillBoundary(Bz,
                                                    Bz.nGrowVect(),
                                                    WarpX::do_single_precision_comms,
                                                    geom[ilev].periodicity(),
                                                    true);
        amrex::Gpu::synchronize();
    }
}

} // namespace warpx::initialization

void
WarpX::ProjectionCleanDivB() {
    ABLASTR_PROFILE("WarpX::ProjectionDivCleanB()");

    if ( (WarpX::electromagnetic_solver_id == ElectromagneticSolverAlgo::Yee
            ||  WarpX::electromagnetic_solver_id == ElectromagneticSolverAlgo::HybridPIC
            ||  ( (WarpX::electrostatic_solver_id == ElectrostaticSolverAlgo::LabFrame
                || WarpX::electrostatic_solver_id == ElectrostaticSolverAlgo::LabFrameElectroMagnetostatic)
                && WarpX::poisson_solver_id == PoissonSolverAlgo::Multigrid))
#if defined(WARPX_DIM_RZ)
                && WarpX::grid_type == GridType::Staggered
#endif
            )
    {
        amrex::Print() << Utils::TextMsg::Info( "Starting Projection B-Field divergence cleaner.");

        if constexpr (!std::is_same_v<Real, double>) {
            ablastr::warn_manager::WMRecordWarning("Projection Div Cleaner",
                "WarpX is running with a field precision of SINGLE."
                "Convergence of projection based div cleaner is not optimal and may fail.",
                ablastr::warn_manager::WarnPriority::low);
        }

        auto & warpx = WarpX::GetInstance();

        bool cleaned_any = false;

        // External B field loaded onto the grid (warpx.B_ext_grid_init_style, i.e.
        // LoadInitialField / AnalyticInitialField / LoadInitialFieldFromPython). It is added
        // directly to the solver B field and is a single component.
        if (warpx.m_fields.has_vector("Bfield_fp_external", 0)) {
            warpx::initialization::ProjectionDivCleaner dc("Bfield_fp_external");
            if (WarpX::electromagnetic_solver_id != ElectromagneticSolverAlgo::None) {
                // In electromagnetic solvers, ApplyBfieldBoundary enforces B_n = 0 on PEC
                // and B_t = 0 on PMC walls. Apply those conditions before computing div(B)
                // so the Neumann projection is compatible on all-PEC domains and matches
                // ApplyBfieldBoundary without re-injecting boundary div(B).
                const auto has_bc = [&](FieldBoundaryType bc) {
                    return std::any_of(field_boundary_lo.begin(), field_boundary_lo.end(),
                                       [bc](FieldBoundaryType b) { return b == bc; })
                        || std::any_of(field_boundary_hi.begin(), field_boundary_hi.end(),
                                       [bc](FieldBoundaryType b) { return b == bc; });
                };
                const bool has_pec = has_bc(FieldBoundaryType::PEC);
                const bool has_pmc = has_bc(FieldBoundaryType::PMC);
                amrex::Real bnorm_before = 0.0_rt;
                if (has_pec || has_pmc) {
                    dc.setSourceFromField();
                    bnorm_before = dc.sourceNormInf();
                }
                if (has_pec) {
                    PEC::ApplyPECtoBfield(
                        m_fields.get_alldirs(warpx::fields::FieldType::Bfield_fp_external, 0),
                        field_boundary_lo, field_boundary_hi, FieldBoundaryType::PEC,
                        get_ng_fieldgather(), Geom(0), 0, PatchType::fine, ref_ratio);
                }
                if (has_pmc) {
                    PEC::ApplyPECtoEfield(
                        m_fields.get_alldirs(warpx::fields::FieldType::Bfield_fp_external, 0),
                        field_boundary_lo, field_boundary_hi, FieldBoundaryType::PMC,
                        get_ng_fieldgather(), Geom(0), 0, PatchType::fine, ref_ratio);
                }
                dc.setSourceFromField();
                if (has_pec || has_pmc) {
                    // Clamping a non-zero boundary normal component introduces an O(1/dx)
                    // boundary jump in div(B); scale rtol so MLMG's relative-to-bnorm stopping
                    // criterion still converges interior div(B) to the requested tolerance,
                    // without relaxing a stricter user-requested rtol (including rtol = 0).
                    const amrex::Real bnorm_after = dc.sourceNormInf();
                    if (bnorm_before > 0.0_rt && bnorm_after > bnorm_before) {
                        const amrex::Real min_rtol = std::is_same_v<amrex::Real, float>
                            ? amrex::Real(1e-6) : amrex::Real(1e-14);
                        const amrex::Real requested_rtol = dc.getRtol();
                        dc.setRtol(std::min(
                            requested_rtol,
                            std::max(requested_rtol * (bnorm_before / bnorm_after), min_rtol)));
                    }
                }
            } else {
                dc.setSourceFromField();
            }
            dc.solve();
            dc.correctField();
            cleaned_any = true;
        }

        // Externally-applied particle B field (particles.B_ext_particle_init_style =
        // read_from_file, i.e. LoadAppliedField). Several applied-field maps may be stacked as
        // independent components; each is cleaned separately so that the gathered field stays
        // divergence free for any combination of per-map time dependences.
        if (warpx.m_fields.has_vector("B_external_particle_field", 0)) {
            const int ncomp = warpx.m_fields.get(
                "B_external_particle_field", ablastr::fields::Direction{0}, 0)->nComp();
            for (int ic = 0; ic < ncomp; ++ic) {
                warpx::initialization::ProjectionDivCleaner dc(
                    "B_external_particle_field", false, ic);
                dc.setSourceFromField();
                dc.solve();
                dc.correctField();
            }
            cleaned_any = true;
        }

        if (cleaned_any) {
            amrex::Print() << Utils::TextMsg::Info(
                "Finished Projection B-Field divergence cleaner.");
        } else {
            ablastr::warn_manager::WMRecordWarning("Projection Div Cleaner",
                "warpx.do_initial_div_cleaning is enabled but no external B field was loaded, "
                "so there is nothing to clean.",
                ablastr::warn_manager::WarnPriority::low);
        }
    } else {
        ablastr::warn_manager::WMRecordWarning("Projection Div Cleaner",
            "Only Yee, HybridPIC, and MLMG based static Labframe solvers are currently supported, so divB not cleaned. "
            "Interpolation may lead to non-zero B field divergence.",
            ablastr::warn_manager::WarnPriority::low);
    }
}
