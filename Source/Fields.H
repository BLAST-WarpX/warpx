/* Copyright 2024 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 * Authors: Luca Fedeli, Justin Angus, Remi Lehe, Axel Huebl
 */
#ifndef WARPX_FIELDS_H_
#define WARPX_FIELDS_H_

#include <ablastr/fields/MultiFabRegister.H>

#include <AMReX_Enum.H>

#include <algorithm>
#include <iterator>


namespace warpx::fields
{
    /** Unique identifiers for WarpX scalar and vector fields.
     *
     * These are implemented as amrex::MultiFab (one or one per component "direction",
     * respectively) and stored in the ablastr::fields::MultiFabRegister .
     */
    AMREX_ENUM(FieldType,
        None,
        Efield_aux, /**< Field that the particles gather from. Obtained from Efield_fp (and Efield_cp when using MR); see UpdateAuxiliaryData */
        Bfield_aux, /**< Field that the particles gather from. Obtained from Bfield_fp (and Bfield_cp when using MR); see UpdateAuxiliaryData */
        Efield_fp,  /**< The field that is updated by the field solver at each timestep */
        Bfield_fp,  /**< The field that is updated by the field solver at each timestep */
        Efield_fp_external, /**< Stores grid particle fields provided by the user as  through an openPMD file */
        Bfield_fp_external, /**< Stores grid particle fields provided by the user as  through an openPMD file */
        current_fp, /**< The current that is used as a source for the field solver */
        current_fp_nodal, /**< Only used when using nodal current deposition */
        current_fp_vay,   /**< Only used when using Vay current deposition */
        current_buf, /**< Particles that are close to the edge of the MR patch (i.e. in the deposition buffer) deposit to this field. */
        current_store, /**< Only used when doing subcycling with mesh refinement, for book-keeping of currents */
        rho_buf, /**< Particles that are close to the edge of the MR patch (i.e. in the deposition buffer) deposit to this field. */
        rho_fp,  /**< The charge density that is used as a source for the field solver (mostly for labframe electrostatic and PSATD) */
        F_fp, /**< Used for divE cleaning */
        G_fp, /**< Used for divB cleaning */
        phi_fp, /**< Obtained by the Poisson solver, for labframe electrostatic */
        vector_potential_fp, /**< Obtained by the magnetostatic solver */
        vector_potential_fp_nodal,
        vector_potential_grad_buf_e_stag,
        vector_potential_grad_buf_b_stag,
        hybrid_electron_pressure_fp, /**< Used with Ohm's law solver. Stores the electron pressure */
        hybrid_electron_temperature_fp, /**< Used with Ohm's law solver. Stores the electron temperature T_e (K): implied by the electron-pressure closure by default, or the QDSMC electron-energy-equation state variable (updated each step from the entropy K_e) when that equation is solved. */
        hybrid_entropy_fp,           /**< Used with the QDSMC electron-energy equation. Stores the electron entropy K_e = T_e * n_e^(1-gamma) on the grid; the QDSMC fictitious particles read this at the start of each step and rewrite it after Lagrangian advection. */
        hybrid_qdsmc_weights_fp,     /**< Used with the QDSMC electron-energy equation. Scratch field for the per-cell weight (N_e) deposited by QDSMC particles after their push, used to recover K_e^{n+1} as (deposited K*N) / (deposited N). */
        hybrid_electron_velocity_fp, /**< Used with the QDSMC electron-energy equation. Stores the electron fluid velocity V_e = -(J_plasma - J_i) / (q_e * n_e) on a NODAL grid (3 components); read by QDSMC SetV at the start of each step to advect the entropy-carrying particles. */
        hybrid_rho_fp_temp,          /**< Used with Ohm's law solver. Stores the time interpolated/extrapolated charge density */
        hybrid_current_fp_temp,      /**< Used with Ohm's law solver. Stores the time interpolated/extrapolated current density */
        hybrid_current_fp_plasma,    /**< Used with Ohm's law solver. Stores plasma current calculated as J_plasma = curl x B / mu0 - J_ext */
        hybrid_current_fp_external,  /**< Used with Ohm's law solver. Stores external current */
        hybrid_B_fp_external,       /**< Used with Ohm's law solver. Stores external B field */
        hybrid_E_fp_external,       /**< Used with Ohm's law solver. Stores external E field */
        Efield_cp,  /**< Only used with MR. The field that is updated by the field solver at each timestep, on the coarse patch of each level */
        Bfield_cp,  /**< Only used with MR. The field that is updated by the field solver at each timestep, on the coarse patch of each level */
        current_cp, /**< Only used with MR. The current that is used as a source for the field solver, on the coarse patch of each level */
        rho_cp, /**< Only used with MR. The charge density that is used as a source for the field solver, on the coarse patch of each level */
        F_cp,   /**< Only used with MR. Used for divE cleaning, on the coarse patch of each level */
        G_cp,   /**< Only used with MR. Used for divB cleaning, on the coarse patch of each level */
        Efield_cax, /**< Only used with MR. Particles that are close to the edge of the MR patch (i.e. in the gather buffer) gather from this field */
        Bfield_cax, /**< Only used with MR. Particles that are close to the edge of the MR patch (i.e. in the gather buffer) gather from this field */
        E_external_particle_field, /**< Stores external particle fields provided by the user as  through an openPMD file */
        B_external_particle_field, /**< Stores external particle fields provided by the user as  through an openPMD file */
        distance_to_eb, /**< Only used with embedded boundaries (EB). Stores the distance to the nearest EB */
        edge_lengths,   /**< Only used with the ECT solver. Indicates the length of the cell edge that is covered by the EB, in SI units */
        face_areas,     /**< Only used with the ECT solver. Indicates the area of the cell face that is covered by the EB, in SI units */
        area_mod,
        pml_E_fp,
        pml_B_fp,
        pml_j_fp,
        pml_F_fp,
        pml_G_fp,
        pml_E_cp,
        pml_B_cp,
        pml_j_cp,
        pml_F_cp,
        pml_G_cp,
        Efield_avg_fp,
        Bfield_avg_fp,
        Efield_avg_cp,
        Bfield_avg_cp,
        B_old, // Stores the value of B at the beginning of the timestep, for the implicit solver
        E_old, // Stores the value of E at the beginning of the timestep, for the implicit solver
        Efield_fp_save,  // E at start of Newton step used by the implicit solvers
        current_fp_non_suborbit, // J from non-suborbit particles used by the implicit solvers
        MassMatrices_X,  // Stores full mass matrix elements for Jx used by the implicit solvers
        MassMatrices_Y,  // Stores full mass matrix elements for Jy used by the implicit solvers
        MassMatrices_Z,  // Stores full mass matrix elements for Jz used by the implicit solvers
        MassMatrices_PC, // Stores reduced mass matrix elements for the implicit solver preconditioner (PC)
        curl2_BC_mask,   // Masks used to incorporate boundary conditions into the curl curl matrix
        ECTRhofield,
        Venl,
        global_debye_length, // Plasma Debye length including all charged species
        global_plasma_frequency, // Plasma frequency including all charged species
        global_nuei, // Coulomb collision frequency summed over all electron-ion species pairs, for inverse Bremsstrahlung
        photon_absorption, // Energy and momentum absorbed from photons, for inverse Bremsstrahlung
        nuei, // Coulomb collision frequency summed over ion species, for inverse Bremsstrahlung
        dA_fp,   /**< Used by the Darwin solver; the change in vector potential over one step */
        effective_potential_sigma,  /**< Only used with effective potential ES solver. Stores the Poisson equation dressing */
        dielectric_epsilon,  /**< Relative permittivity of the dielectric materials (cell-centered) */
        dielectric_signed_distance,  /**< Signed distance to the nearest dielectric material (nodal) */
        dielectric_mask  /**< Index (starting at 1) of the dielectric material at each node, 0 outside (nodal) */
    );

    /** these are vector fields */
    inline constexpr FieldType ArrayFieldTypes[] = {
        FieldType::Efield_aux,
        FieldType::Bfield_aux,
        FieldType::Efield_fp,
        FieldType::Bfield_fp,
        FieldType::Efield_fp_external,
        FieldType::Bfield_fp_external,
        FieldType::current_fp,
        FieldType::current_fp_nodal,
        FieldType::current_fp_vay,
        FieldType::current_buf,
        FieldType::current_store,
        FieldType::vector_potential_fp,
        FieldType::vector_potential_fp_nodal,
        FieldType::vector_potential_grad_buf_e_stag,
        FieldType::vector_potential_grad_buf_b_stag,
        FieldType::hybrid_electron_velocity_fp,
        FieldType::hybrid_current_fp_temp,
        FieldType::hybrid_current_fp_plasma,
        FieldType::hybrid_current_fp_external,
        FieldType::hybrid_B_fp_external,
        FieldType::hybrid_E_fp_external,
        FieldType::Efield_cp,
        FieldType::Bfield_cp,
        FieldType::current_cp,
        FieldType::Efield_cax,
        FieldType::Bfield_cax,
        FieldType::E_external_particle_field,
        FieldType::B_external_particle_field,
        FieldType::edge_lengths,
        FieldType::face_areas,
        FieldType::area_mod,
        FieldType::pml_E_fp,
        FieldType::pml_B_fp,
        FieldType::pml_j_fp,
        FieldType::pml_E_cp,
        FieldType::pml_B_cp,
        FieldType::pml_j_cp,
        FieldType::Efield_avg_fp,
        FieldType::Bfield_avg_fp,
        FieldType::Efield_avg_cp,
        FieldType::Bfield_avg_cp,
        FieldType::B_old,
        FieldType::E_old,
        FieldType::Efield_fp_save,
        FieldType::current_fp_non_suborbit,
        FieldType::MassMatrices_X,
        FieldType::MassMatrices_Y,
        FieldType::MassMatrices_Z,
        FieldType::MassMatrices_PC,
        FieldType::curl2_BC_mask,
        FieldType::ECTRhofield,
        FieldType::Venl,
        FieldType::dA_fp,
    };

    /** Returns true if a FieldType represents a vector field */
    [[nodiscard]] constexpr bool
    isFieldArray (const FieldType field_type)
    {
        return std::ranges::any_of(ArrayFieldTypes,
            [field_type](const FieldType& f) { return f == field_type; });
    }

}

#endif //WARPX_FIELDS_H_
