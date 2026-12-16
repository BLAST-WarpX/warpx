/* Copyright 2022 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "HardEdgedQuadrupole.H"
#include "Utils/Parser/ParserUtils.H"

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

void
HardEdgedQuadrupole::ReadInputs (amrex::ParmParse const & pp_element, amrex::ParticleReal & z_location)
{
    LatticeElementBase::ReadInputs(pp_element, z_location);

    utils::parser::queryWithParser(pp_element, "dEdx", m_dEdx);
    utils::parser::queryWithParser(pp_element, "dBdx", m_dBdx);
}
