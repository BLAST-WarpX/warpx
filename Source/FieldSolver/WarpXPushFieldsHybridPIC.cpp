/* Copyright 2023-2024 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Roelof Groenewald (TAE Technologies)
 *          S. Eric Clark (Helion Energy)
 *
 * License: BSD-3-Clause-LBNL
 */
#include "Fields.H"
#include "FieldSolver/FiniteDifferenceSolver/HybridPICModel/HybridPICModel.H"
#include "Particles/MultiParticleContainer.H"
#include "Utils/TextMsg.H"
#include "Fluids/MultiFluidContainer.H"
#include "Fluids/WarpXFluidContainer.H"
#include "WarpX.H"

#include <ablastr/fields/MultiFabRegister.H>
#include <ablastr/profiler/ProfilerWrapper.H>
#include <ablastr/utils/Communication.H>
#include <ablastr/warn_manager/WarnManager.H>


using namespace amrex;

void WarpX::HybridPICEvolveFields ()
{
    using ablastr::fields::Direction;
    using warpx::fields::FieldType;

    ABLASTR_PROFILE("WarpX::HybridPICEvolveFields()");

    // The below deposition is hard coded for a single level simulation
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        finest_level == 0,
        "Ohm's law E-solve only works with a single level.");

    // Get flag to include external fields.
    const bool add_external_fields = m_hybrid_pic_model->m_add_external_fields;

    // Handle field splitting for Hybrid field push
    if (add_external_fields) {
        // Get the external fields
        m_hybrid_pic_model->m_external_vector_potential->UpdateHybridExternalFields(
            gett_old(0),
            0.5_rt*dt[0]);

        // If using split fields, subtract the external field at the old time
        for (int lev = 0; lev <= finest_level; ++lev) {
            for (int idim = 0; idim < 3; ++idim) {
                MultiFab::Subtract(
                    *m_fields.get(FieldType::Bfield_fp, Direction{idim}, lev),
                    *m_fields.get(FieldType::hybrid_B_fp_external, Direction{idim}, lev),
                    0, 0, 1,
                    m_fields.get(FieldType::Bfield_fp, Direction{idim}, lev)->nGrowVect());
            }
        }
    }

    // The particles have now been pushed to their t_{n+1} positions.
    // Perform charge deposition at t_{n+1} and current deposition at t_{n+1/2}.
    HybridPICDepositRhoAndJ();

    // Electron pressure/temperature update at t=n+1, right after the
    // deposition. With solve_electron_energy_equation on, the QDSMC
    // entropy-transport step advances T_e and emits Pe = n_e k_B T_e at the
    // end (it needs rho_fp = rho^{n+1} and hybrid_rho_fp_temp = rho^{n},
    // which the deposit just above established). Otherwise the algebraic
    // closure fills Pe (and mirrors the implied T_e for diagnostics) at
    // this same point.
    if (m_hybrid_pic_model->m_solve_electron_energy_equation) {
        m_hybrid_pic_model->AdvanceElectronEnergyQDSMC(dt[0]);
    } else {
        m_hybrid_pic_model->CalculateElectronPressure();
    }

    // Get the external current
    m_hybrid_pic_model->GetCurrentExternal();

    // Compute the per-species resistive friction from the start-of-step
    // fields, split into the frozen ion-drift remainder and the lagged
    // coefficient that the E-solves below multiply by the live plasma
    // current (see ComputeResistiveOverlay). The slow moments (Vs, rho_s,
    // T_e) are per-step quantities; the plasma-current response stays live
    // through the coefficient.
    if (m_hybrid_pic_model->m_has_per_species_eta) {
        m_hybrid_pic_model->ComputeResistiveOverlay();
    }

    // Reference hybrid-PIC multifabs
    ablastr::fields::MultiLevelScalarField rho_fp_temp = m_fields.get_mr_levels(FieldType::hybrid_rho_fp_temp, finest_level);
    ablastr::fields::MultiLevelVectorField current_fp_temp = m_fields.get_mr_levels_alldirs(FieldType::hybrid_current_fp_temp, finest_level);

    // During the above deposition the charge and current density were updated
    // so that, at this time, we have rho^{n} in rho_fp_temp, rho{n+1} in the
    // 0'th index of `rho_fp`, J_i^{n-1/2} in `current_fp_temp` and J_i^{n+1/2}
    // in `current_fp`.

    // Note: E^{n} is recalculated with the accurate J_i^{n} since at the end
    // of the last step we had to "guess" it. It also needs to be
    // recalculated to include the resistivity before evolving B.

    // J_i^{n} is calculated as the average of J_i^{n-1/2} and J_i^{n+1/2}.
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        for (int idim = 0; idim < 3; ++idim) {
            // Perform a linear combination of all components (every azimuthal
            // mode in RZ) of J_i^{n-1/2} and J_i^{n+1/2} (with 0.5 prefactors),
            // writing the result into `current_fp_temp[lev][idim]`
            MultiFab::LinComb(
                *current_fp_temp[lev][idim],
                0.5_rt, *current_fp_temp[lev][idim], 0,
                0.5_rt, *m_fields.get(FieldType::current_fp, Direction{idim}, lev), 0,
                0, current_fp_temp[lev][idim]->nComp(), current_fp_temp[lev][idim]->nGrowVect()
            );
        }
    }

    // Push the B field from t=n to t=n+1/2 using the current and density
    // at t=n, while updating the E field along with B using the electron
    // momentum equation
    if (m_hybrid_pic_model->m_solve_electron_energy_equation) {
        m_hybrid_pic_model->QDSMCFillElectronPressureFromTe(rho_fp_temp);
    }
    m_hybrid_pic_model->BfieldEvolve(
        m_fields.get_mr_levels_alldirs(FieldType::Bfield_fp, finest_level),
        m_fields.get_mr_levels_alldirs(FieldType::Efield_fp, finest_level),
        current_fp_temp, rho_fp_temp,
        m_eb_update_E_fp,
        getistep(0),
        0.5_rt*dt[0],
        SubcyclingHalf::FirstHalf, guard_cells.ng_FieldSolver,
        WarpX::sync_nodal_points
    );

    // Average rho^{n} and rho^{n+1} to get rho^{n+1/2} in rho_fp_temp
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        // Perform a linear combination of all components (every azimuthal
        // mode in RZ) of rho^{n} and rho^{n+1} (with 0.5 prefactors), writing
        // the result into `rho_fp_temp[lev]`
        MultiFab::LinComb(
            *rho_fp_temp[lev], 0.5_rt, *rho_fp_temp[lev], 0,
            0.5_rt, *m_fields.get(FieldType::rho_fp, lev), 0, 0, rho_fp_temp[lev]->nComp(), rho_fp_temp[lev]->nGrowVect()
        );
    }

    if (add_external_fields) {
        // Get the external fields at E^{n+1/2}
        m_hybrid_pic_model->m_external_vector_potential->UpdateHybridExternalFields(
            gett_old(0) + 0.5_rt*dt[0],
            0.5_rt*dt[0]);
    }

    // Re-center the per-species friction linearization on the half-step
    // fields before the second half-step B-advance: refresh J_plasma from
    // the accepted B^{n+1/2} and recompute the remainder/coefficient pair
    // about it (see ComputeResistiveOverlay).
    if (m_hybrid_pic_model->m_has_per_species_eta) {
        m_hybrid_pic_model->CalculatePlasmaCurrent(
            m_fields.get_mr_levels_alldirs(FieldType::Bfield_fp, finest_level),
            m_eb_update_E_fp);
        m_hybrid_pic_model->ComputeResistiveOverlay();
    }

    // Now push the B field from t=n+1/2 to t=n+1 using the n+1/2 quantities
    if (m_hybrid_pic_model->m_solve_electron_energy_equation) {
        m_hybrid_pic_model->QDSMCFillElectronPressureFromTe(rho_fp_temp);
    }
    m_hybrid_pic_model->BfieldEvolve(
        m_fields.get_mr_levels_alldirs(FieldType::Bfield_fp, finest_level),
        m_fields.get_mr_levels_alldirs(FieldType::Efield_fp, finest_level),
        m_fields.get_mr_levels_alldirs(FieldType::current_fp, finest_level),
        rho_fp_temp,
        m_eb_update_E_fp,
        getistep(0),
        0.5_rt*dt[0],
        SubcyclingHalf::SecondHalf, guard_cells.ng_FieldSolver,
        WarpX::sync_nodal_points
    );

    // Extrapolate the ion current density to t=n+1 using
    // J_i^{n+1} = 1/2 * J_i^{n-1/2} + 3/2 * J_i^{n+1/2}, and recalling that
    // now current_fp_temp = J_i^{n} = 1/2 * (J_i^{n-1/2} + J_i^{n+1/2})
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        for (int idim = 0; idim < 3; ++idim) {
            // Perform a linear combination of all components (every azimuthal
            // mode in RZ) of J_i^{n-1/2} and J_i^{n+1/2} (with -1.0 and 2.0
            // prefactors), writing the result into `current_fp_temp[lev][idim]`
            MultiFab::LinComb(
                *current_fp_temp[lev][idim],
                -1._rt, *current_fp_temp[lev][idim], 0,
                2._rt, *m_fields.get(FieldType::current_fp, Direction{idim}, lev), 0,
                0, current_fp_temp[lev][idim]->nComp(), current_fp_temp[lev][idim]->nGrowVect()
            );
        }
    }

    if (add_external_fields) {
        m_hybrid_pic_model->m_external_vector_potential->UpdateHybridExternalFields(
            gett_new(0),
            0.5_rt*dt[0]);
    }

    // Update the E field to t=n+1 using the extrapolated J_i^n+1 value
    if (m_hybrid_pic_model->m_solve_electron_energy_equation) {
        m_hybrid_pic_model->QDSMCFillElectronPressureFromTe(
            m_fields.get_mr_levels(FieldType::rho_fp, finest_level));
    }
    m_hybrid_pic_model->CalculatePlasmaCurrent(
        m_fields.get_mr_levels_alldirs(FieldType::Bfield_fp, finest_level),
        m_eb_update_E_fp);
    m_hybrid_pic_model->HybridPICSolveE(
        m_fields.get_mr_levels_alldirs(FieldType::Efield_fp, finest_level),
        current_fp_temp,
        m_fields.get_mr_levels_alldirs(FieldType::Bfield_fp, finest_level),
        m_fields.get_mr_levels(FieldType::rho_fp, finest_level),
        m_eb_update_E_fp, false);
    FillBoundaryE(guard_cells.ng_FieldSolver, WarpX::sync_nodal_points);
    // Update the guard cells outside the domain that the boundary conditions
    // fill from guard cells refreshed by the exchange above (see FieldPush).
    for (int lev = 0; lev <= finest_level; ++lev) {
        ApplyEfieldBoundary(lev, PatchType::fine, gett_old(0) + getdt(0));
    }

    // Update Ve_fp and per-species Vs_fp at t=n+1 for the next step's
    // particle-level drag operator and per-species resistive overlay.
    if (m_hybrid_pic_model->m_need_fluid_velocities) {
        m_hybrid_pic_model->CalculateElectronFluidVelocity();
        m_hybrid_pic_model->CalculateIonFluidVelocity();
    }

    // The drag operator also gathers J_plasma (the |J| parser argument) at
    // the particle shape order, which can read beyond the single ghost
    // layer CalculateCurrentAmpere computes: refresh the ghosts, and in
    // radial geometries the below-axis guards.
    if (m_hybrid_pic_model->m_has_resistive_drag) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            ablastr::fields::VectorField J_plasma =
                m_fields.get_alldirs(FieldType::hybrid_current_fp_plasma, lev);
            for (int idim = 0; idim < 3; ++idim) {
                ablastr::utils::communication::FillBoundary(
                    *J_plasma[idim], J_plasma[idim]->nGrowVect(),
                    WarpX::do_single_precision_comms, Geom(lev).periodicity());
            }
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
            ApplyFieldBoundaryOnAxis(J_plasma[0], J_plasma[1], J_plasma[2], lev);
#endif
        }
    }

    // Handle field splitting for Hybrid field push
    if (add_external_fields) {
        // If using split fields, add the external field at the new time
        for (int lev = 0; lev <= finest_level; ++lev) {
            for (int idim = 0; idim < 3; ++idim) {
                MultiFab::Add(
                    *m_fields.get(FieldType::Bfield_fp, Direction{idim}, lev),
                    *m_fields.get(FieldType::hybrid_B_fp_external, Direction{idim}, lev),
                    0, 0, 1,
                    m_fields.get(FieldType::Bfield_fp, Direction{idim}, lev)->nGrowVect());
                MultiFab::Add(
                    *m_fields.get(FieldType::Efield_fp, Direction{idim}, lev),
                    *m_fields.get(FieldType::hybrid_E_fp_external, Direction{idim}, lev),
                    0, 0, 1,
                    m_fields.get(FieldType::Efield_fp, Direction{idim}, lev)->nGrowVect());
            }
        }
    }

    // Copy the rho^{n+1} values to rho_fp_temp and the J_i^{n+1/2} values to
    // current_fp_temp since at the next step those values will be needed as
    // rho^{n} and J_i^{n-1/2}.
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        // copy all components (every azimuthal mode in RZ)
        MultiFab::Copy(*rho_fp_temp[lev], *m_fields.get(FieldType::rho_fp, lev),
                        0, 0, rho_fp_temp[lev]->nComp(), rho_fp_temp[lev]->nGrowVect());
        for (int idim = 0; idim < 3; ++idim) {
            MultiFab::Copy(*current_fp_temp[lev][idim], *m_fields.get(FieldType::current_fp, Direction{idim}, lev),
                           0, 0, current_fp_temp[lev][idim]->nComp(), current_fp_temp[lev][idim]->nGrowVect());
        }
    }
}

void WarpX::HybridPICDepositRhoAndJ ()
{
    using ablastr::fields::Direction;
    using warpx::fields::FieldType;

    auto current_fp = m_fields.get_mr_levels_alldirs(FieldType::current_fp, finest_level);
    auto rho_fp = m_fields.get_mr_levels(FieldType::rho_fp, finest_level);
    if (m_hybrid_pic_model->m_need_per_species_fields) {
        // Per-species deposition at t_{n+1} (rho) and t_{n-1/2} (J): each
        // charged species deposits once into its own MultiFabs and the raw
        // deposits are accumulated into the totals rho_fp / current_fp. The
        // per-species fields are synchronized and converted to physical
        // density units below for downstream coupling (electron-energy
        // sources, per-species resistivity and resistive drag).
        auto rho_species_sum = m_fields.get_mr_levels("hybrid_rho_species_sum_fp", finest_level);
        for (int lev = 0; lev <= finest_level; ++lev) {
            rho_fp[lev]->setVal(0._rt);
            rho_species_sum[lev]->setVal(0._rt);
            for (int idim = 0; idim < 3; ++idim) { current_fp[lev][idim]->setVal(0._rt); }
        }
        for (auto const & spec : mypc->GetSpeciesNames()) {
            auto & pc = mypc->GetParticleContainerFromName(spec);
            if (pc.getCharge() == 0._prt || pc.do_not_deposit) { continue; }
            auto J_spec = m_fields.get_mr_levels_alldirs("current_fp_" + spec, finest_level);
            auto rho_spec = m_fields.get_mr_levels("rho_fp_" + spec, finest_level);
            for (auto const & J_lev : J_spec) {
                for (int idim = 0; idim < 3; ++idim) { J_lev[idim]->setVal(0._rt); }
            }
            pc.DepositCurrent(J_spec, dt[0], -0.5_rt * dt[0]);
            pc.DepositCharge(rho_spec, /*local*/true, /*reset*/true,
                             /*interpolate_across_levels*/false);
            // Accumulate the RAW (locally deposited, unsummed) per-species
            // fields into the totals: shape-spread contributions near box
            // edges sit in guard cells at this point and are folded into the
            // valid cells of the totals later by SyncCurrentAndRho, exactly
            // as in the single-pass deposition path.
            for (int lev = 0; lev <= finest_level; ++lev) {
                MultiFab::Add(*rho_fp[lev], *rho_spec[lev],
                              0, 0, rho_fp[lev]->nComp(), rho_fp[lev]->nGrowVect());
                for (int idim = 0; idim < 3; ++idim) {
                    MultiFab::Add(*current_fp[lev][idim], *J_spec[lev][idim],
                                  0, 0, current_fp[lev][idim]->nComp(), current_fp[lev][idim]->nGrowVect());
                }
            }

            // The per-species fields themselves are consumed directly
            // (Vs = Js/rhos, species fractions, per-species resistivity,
            // resistive drag) and need their own guard-cell sum here;
            // dst_ng = nGrowVect() also leaves the ghosts neighbor-
            // consistent for the drag's particle gathers.
            for (int lev = 0; lev <= finest_level; ++lev) {
                ablastr::utils::communication::SumBoundary(
                    *rho_spec[lev], 0, rho_spec[lev]->nComp(),
                    rho_spec[lev]->nGrowVect(), rho_spec[lev]->nGrowVect(),
                    WarpX::do_single_precision_comms, Geom(lev).periodicity());
                for (int idim = 0; idim < 3; ++idim) {
                    ablastr::utils::communication::SumBoundary(
                        *J_spec[lev][idim], 0, J_spec[lev][idim]->nComp(),
                        J_spec[lev][idim]->nGrowVect(), J_spec[lev][idim]->nGrowVect(),
                        WarpX::do_single_precision_comms, Geom(lev).periodicity());
                }
                // Apply boundary conditions to rho_spec, and then apply volume scaling
                FinalizeRhoOnLevel(lev, rho_spec[lev], PatchType::fine);
                // Apply boundary conditions to J_spec, and then apply volume scaling
                FinalizeJOnLevel(lev, J_spec[lev][0], J_spec[lev][1],
                                 J_spec[lev][2], PatchType::fine);
            }
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
            // Below-axis guard cells still hold raw deposit remnants after
            // the fold; fill them by parity reflection (as for E and B) for
            // the drag operator's particle gathers near r = 0.
            if (m_hybrid_pic_model->m_has_resistive_drag) {
                for (int lev = 0; lev <= finest_level; ++lev) {
                    ApplyFieldBoundaryOnAxis(
                        J_spec[lev][0], J_spec[lev][1], J_spec[lev][2], lev);
                }
            }
#endif
            // Species-summed physical charge density (same form as the
            // rho_fp_s numerators), shared by the electron-energy-equation
            // and per-species-resistivity consumers. Accumulated AFTER the
            // guard-cell sum so its valid and ghost cells are final.
            for (int lev = 0; lev <= finest_level; ++lev) {
                MultiFab::Add(*rho_species_sum[lev], *rho_spec[lev],
                              0, 0, rho_species_sum[lev]->nComp(), rho_species_sum[lev]->nGrowVect());
            }
        }
    } else {
        // Single-pass deposition (rho at t_{n+1}, J at t_{n-1/2}): no active
        // feature consumes the per-species fields, so skip the per-species
        // deposits and guard-cell sums entirely. Zeroing is handled inside;
        // boundary conditions and radial volume scaling are applied below,
        // in FinalizeRho() and FinalizeJ().
        mypc->DepositCharge(rho_fp, 0._rt);
        mypc->DepositCurrent(current_fp, dt[0], -0.5_rt * dt[0]);
    }

    // TODO: Perhaps add flag here for when using temperature accumulation in Hybrid
    // Perform Temperature Deposition at time t_{n}
    mypc->DepositTemperatures(m_fields, 0.0_rt);

    // Deposit cold-relativistic fluid charge and current
    if (do_fluid_species) {
        int const lev = 0;
        myfl->DepositCharge(m_fields, *m_fields.get(FieldType::rho_fp, lev), lev);
        myfl->DepositCurrent(m_fields,
            *m_fields.get(FieldType::current_fp, Direction{0}, lev),
            *m_fields.get(FieldType::current_fp, Direction{1}, lev),
            *m_fields.get(FieldType::current_fp, Direction{2}, lev),
            lev);
    }

    // Synchronize J and rho:
    // filter (if used), exchange guard cells, interpolate across MR levels
    SyncCurrentAndRho();

    // Apply boundary conditions to Rho and J, and then apply volume scaling.
    FinalizeRho();
    FinalizeJ();

#ifdef WARPX_DIM_RZ
    // Multimode: impose the on-axis regularity of the deposited rho and J_i
    // used by the Ohm's-law solve. Scalars and z components have vanishing
    // m >= 1 modes at r = 0, which the deposition (divided by the small axis
    // volume) does not reproduce. The transverse m = 1 current is finite on
    // the axis with J_theta,1 = -i J_r,1; J_r is cell-centered in r and is
    // extrapolated linearly to r = 0 from its two innermost cells.
    if (n_rz_azimuthal_modes > 1 && Geom(0).ProbLo(0) == 0._rt) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            amrex::MultiFab& rho = *m_fields.get(FieldType::rho_fp, lev);
            amrex::MultiFab& Jr = *m_fields.get(FieldType::current_fp, Direction{0}, lev);
            amrex::MultiFab& Jt = *m_fields.get(FieldType::current_fp, Direction{1}, lev);
            amrex::MultiFab& Jz = *m_fields.get(FieldType::current_fp, Direction{2}, lev);
            // Mode components: m = 0, then (Re, Im) of each m >= 1
            const int nc = 2*n_rz_azimuthal_modes - 1;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (amrex::MFIter mfi(rho, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                // The axis nodes of this tile, for each field with its own
                // staggering in z: together, the tiles then cover every
                // point of each field.
                const auto axis_box = [&mfi] (amrex::MultiFab const& mf) {
                    amrex::Box bx = mfi.tilebox(mf.ixType().toIntVect());
                    bx.setRange(0, 0, 1);
                    return bx;
                };
                if (mfi.tilebox().smallEnd(0) > 0) { continue; }
                amrex::Array4<amrex::Real> const& rho_arr = rho.array(mfi);
                amrex::Array4<amrex::Real> const& Jr_arr = Jr.array(mfi);
                amrex::Array4<amrex::Real> const& Jt_arr = Jt.array(mfi);
                amrex::Array4<amrex::Real> const& Jz_arr = Jz.array(mfi);
                amrex::ParallelFor(axis_box(rho), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    for (int n = 1; n < nc; ++n) { rho_arr(i, j, k, n) = 0._rt; }
                });
                amrex::ParallelFor(axis_box(Jz), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    for (int n = 1; n < nc; ++n) { Jz_arr(i, j, k, n) = 0._rt; }
                });
                amrex::ParallelFor(axis_box(Jt), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    const amrex::Real Jr1_re = 1.5_rt*Jr_arr(i, j, k, 1) - 0.5_rt*Jr_arr(i+1, j, k, 1);
                    const amrex::Real Jr1_im = 1.5_rt*Jr_arr(i, j, k, 2) - 0.5_rt*Jr_arr(i+1, j, k, 2);
                    Jt_arr(i, j, k, 1) =  Jr1_im;
                    Jt_arr(i, j, k, 2) = -Jr1_re;
                    for (int n = 3; n < nc; ++n) { Jt_arr(i, j, k, n) = 0._rt; }
                });
            }
        }
    }
#endif

    // SyncCurrent does not include a call to FillBoundary, but it is needed
    // for the hybrid-PIC solver since current values are interpolated to
    // a nodal grid
    for (int lev = 0; lev <= finest_level; ++lev) {
        ablastr::utils::communication::FillBoundary(
            *m_fields.get(FieldType::rho_fp, lev),
            m_fields.get(FieldType::rho_fp, lev)->nGrowVect(),
            WarpX::do_single_precision_comms,
            Geom(lev).periodicity(),
            true
        );
        for (int idim = 0; idim < 3; ++idim) {
            ablastr::utils::communication::FillBoundary(
                *m_fields.get(FieldType::current_fp, Direction{idim}, lev),
                m_fields.get(FieldType::current_fp, Direction{idim}, lev)->nGrowVect(),
                WarpX::do_single_precision_comms,
                Geom(lev).periodicity(),
                true
            );
        }
    }
}

void WarpX::HybridPICInitializeRhoJandB ()
{
    // The Ohm's law solver requires two timesteps' values for the charge
    // and current densities. This function is called at the start of
    // the PIC loop (before particles have been pushed for the first time,
    // but after their positions and velocities have been de-synchronized).

    using warpx::fields::FieldType;
    using ablastr::fields::Direction;

    // Deposit rho^n and J_i^{n-1/2} from the particles. This must also run on
    // restart: the checkpoint does not contain rho_fp (and contains current_fp
    // only when written synchronized), while the particles are restored at
    // exactly (x^n, v^{n-1/2}) on both paths, so the deposit deterministically
    // reconstructs both fields. Without it the first restarted step runs the
    // adaptive B integration with rho = 0 everywhere: every node falls into
    // the below-n_floor branch of the Ohm's-law E-solve on top of the full
    // mid-run curl(B), which is catastrophically stiff (or, with the vacuum
    // treatment, silently wrong physics for one step).
    HybridPICDepositRhoAndJ();

    // Fill the electron pressure using the freshly deposited rho. On a fresh
    // start this seeds Pe^0 for the first step's B-substep E-solves (the
    // iteration-0 diagnostics were already written at the end of InitData,
    // before this runs); on restart it restores Pe(rho^n), which is not
    // checkpointed and would otherwise be zero for the whole first restarted
    // step. From the first step onward, HybridPICEvolveFields refreshes Pe
    // right after each deposition (via the closure, or via the QDSMC entropy
    // transport when solve_electron_energy_equation is on).
    // With the energy equation on the closure is evaluated on floored density.
    //
    // Restart with the energy equation: T_e is evolved state and is
    // checkpointed (HybridPICModel::AllocateLevelMFs), so the restored T_e is
    // the truth and Pe is emitted from it. A checkpoint written before T_e
    // was checkpointed lacks the file: MultiFabRegister::read_restarts skips
    // it and T_e keeps its zero alloc-init value, which is detected here
    // (a filled T_e is strictly positive) and falls back to the adiabat seed
    // with a warning. norm0 without `local` performs the global reduction, so
    // every rank takes the same branch.
    const bool energy_eq = m_hybrid_pic_model->m_solve_electron_energy_equation;
    const bool restarting = !restart_chkfile.empty();
    bool te_restored = energy_eq && restarting;
    if (te_restored) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            amrex::Real const te_max = m_fields.get(
                FieldType::hybrid_electron_temperature_fp, lev)->norm0(0, 0);
            if (te_max <= 0._rt) { te_restored = false; }
        }
        if (te_restored) {
            amrex::Print() << Utils::TextMsg::Info(
                "restart: electron temperature restored from checkpoint "
                "(adiabat seed suppressed)");
        } else {
            ablastr::warn_manager::WMRecordWarning(
                "HybridPIC",
                "Restarting with the electron energy equation from a checkpoint "
                "that does not contain the electron temperature: T_e will be "
                "re-seeded from the density adiabat, so evolved electron thermal "
                "structure from before the checkpoint is not preserved.",
                ablastr::warn_manager::WarnPriority::high);
        }
    }
    if (te_restored) {
        // Emit Pe from the RESTORED T_e (with the boundary treatment grad Pe
        // needs) rather than re-running the adiabat seed, which would
        // overwrite it and discard the evolved thermal structure.
        for (int lev = 0; lev <= finest_level; ++lev) {
            m_hybrid_pic_model->QDSMCFillElectronPressureFromTe(
                lev, *m_fields.get(FieldType::rho_fp, lev));
        }
    } else {
        m_hybrid_pic_model->CalculateElectronPressure(energy_eq);
    }

    // Handle field splitting for the hybrid field push: stage the external
    // fields and add their contribution to the total field once, at the
    // true start of the run. This entry point executes at the first step
    // of EVERY Evolve() call, and beyond the first entry Bfield_fp already
    // carries the external contribution (segmented stepping through
    // repeated sim.step() calls re-enters here mid-run) -- adding it again
    // double-counts the external field on every re-entry. On restart the
    // checkpointed fields likewise already contain it.
    if (restart_chkfile.empty() && istep[0] == 0) {
        if (m_hybrid_pic_model->m_add_external_fields) {
            // Get the external fields
            // Currently t_new is what t_old will be when entering the solver since
            // after initialization the t_old is set to t_new, then t_new is incremented by dt
            m_hybrid_pic_model->m_external_vector_potential->UpdateHybridExternalFields(
                gett_new(0),
                0.5_rt*dt[0]);

            // If using split fields, add the external field at t=0
            for (int lev = 0; lev <= finest_level; ++lev) {
                for (int idim = 0; idim < 3; ++idim) {
                    // Check to make sure field only contains numeric values
                    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
                        m_fields.get(FieldType::hybrid_B_fp_external, Direction{idim}, lev)->is_finite(),
                        "Non-finite value detected in external B-field at t=0."
                    );

                    MultiFab::Add(
                        *m_fields.get(FieldType::Bfield_fp, Direction{idim}, lev),
                        *m_fields.get(FieldType::hybrid_B_fp_external, Direction{idim}, lev),
                        0, 0, 1,
                        m_fields.get(FieldType::Bfield_fp, Direction{idim}, lev)->nGrowVect());
                }
            }
        }
    }

    // Copy the rho_fp values to rho_fp_temp and the current_fp values to
    // current_fp_temp, since the "temp" multifabs are meant to store the
    // particle and current densities from the previous step during the field
    // solve routine and are needed when the first field solve is
    // performed after pushing the particles.
    ablastr::fields::MultiLevelScalarField rho_fp_temp = m_fields.get_mr_levels(FieldType::hybrid_rho_fp_temp, finest_level);
    ablastr::fields::MultiLevelVectorField current_fp_temp = m_fields.get_mr_levels_alldirs(FieldType::hybrid_current_fp_temp, finest_level);
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        // copy all components (every azimuthal mode in RZ)
        MultiFab::Copy(*rho_fp_temp[lev], *m_fields.get(FieldType::rho_fp, lev),
                        0, 0, rho_fp_temp[lev]->nComp(), rho_fp_temp[lev]->nGrowVect());
        for (int idim = 0; idim < 3; ++idim) {
            MultiFab::Copy(*current_fp_temp[lev][idim], *m_fields.get(FieldType::current_fp, Direction{idim}, lev),
                        0, 0, current_fp_temp[lev][idim]->nComp(), current_fp_temp[lev][idim]->nGrowVect());
        }
    }

    // Seed Ve_fp / Vs_fp (and the J_plasma they derive from) for the first
    // step: collisions run before the first HybridPICEvolveFields, so the
    // resistive drag would otherwise gather the alloc-init zeros. This
    // matters especially on restart, where the checkpointed E already
    // contains the eta*J term while Ve/Vs are not checkpointed.
    if (m_hybrid_pic_model->m_need_fluid_velocities) {
        m_hybrid_pic_model->GetCurrentExternal();
        m_hybrid_pic_model->CalculatePlasmaCurrent(
            m_fields.get_mr_levels_alldirs(FieldType::Bfield_fp, finest_level),
            m_eb_update_E_fp);
        m_hybrid_pic_model->CalculateElectronFluidVelocity();
        m_hybrid_pic_model->CalculateIonFluidVelocity();
    }
    if (m_hybrid_pic_model->m_has_resistive_drag) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            ablastr::fields::VectorField J_plasma =
                m_fields.get_alldirs(FieldType::hybrid_current_fp_plasma, lev);
            for (int idim = 0; idim < 3; ++idim) {
                ablastr::utils::communication::FillBoundary(
                    *J_plasma[idim], J_plasma[idim]->nGrowVect(),
                    WarpX::do_single_precision_comms, Geom(lev).periodicity());
            }
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
            ApplyFieldBoundaryOnAxis(J_plasma[0], J_plasma[1], J_plasma[2], lev);
#endif
        }
    }
}

void
WarpX::CalculateExternalCurlA() {
    ABLASTR_PROFILE("WarpX::CalculateExternalCurlA()");

    auto & warpx = WarpX::GetInstance();

    // Get reference to External Field Object
    auto* ext_vector = warpx.m_hybrid_pic_model->m_external_vector_potential.get();
    ext_vector->CalculateExternalCurlA();

}
