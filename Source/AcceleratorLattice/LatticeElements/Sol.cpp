/* Copyright 2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of WarpX.
 *
 * Authors: David Grote, Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "Sol.H"
#include "Utils/Parser/ParserUtils.H"
#include "Utils/TextMsg.H"

#include <ablastr/warn_manager/WarnManager.H>

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include <string>

void
Sol::ReadInputs (amrex::ParmParse const & pp_element, amrex::ParticleReal & z_location)
{
    using namespace amrex::literals;

#if defined(WARPX_DIM_XZ)
    WARPX_ABORT_WITH_MESSAGE("The lattice element type sol is not supported in 2D (XZ), "
        "where the position in y of the particles that rotate in the solenoid is not known.");
#endif

    LatticeElementBase::ReadInputs(pp_element, z_location);

    utils::parser::getWithParser(pp_element, "bscale", m_bscale);
    utils::parser::getWithParser(pp_element, "coil_radius", m_coil_radius);
    m_fringe_length = 10._prt*m_coil_radius;
    utils::parser::queryWithParser(pp_element, "fringe_length", m_fringe_length);
    utils::parser::queryWithParser(pp_element, "nonlinear_terms", m_nonlinear_terms);

    std::string const & name = pp_element.getPrefix();
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_ze > m_zs && m_coil_radius > 0,
        name + ".ds and " + name + ".coil_radius must be positive");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_fringe_length >= 0,
        name + ".fringe_length must not be negative");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(m_nonlinear_terms >= 0 && m_nonlinear_terms <= max_nonlinear_terms,
        name + ".nonlinear_terms must be between 0 and " + std::to_string(max_nonlinear_terms));

    // Cutting off the fringe fields changes the focusing if the field is not small there
    amrex::ParticleReal const field_at_ends = current_sheet_profile<2>(
        0.5_prt*(m_ze - m_zs) + m_fringe_length, m_ze - m_zs, m_coil_radius, 2)[0];
    if (field_at_ends > 0.01_prt) {
        ablastr::warn_manager::WMRecordWarning("Lattice",
            name + ".fringe_length cuts off the fringe fields: at their ends, the field on the axis is "
            + std::to_string(100._prt*field_at_ends) + "% of " + name + ".bscale",
            ablastr::warn_manager::WarnPriority::medium);
    }
}
