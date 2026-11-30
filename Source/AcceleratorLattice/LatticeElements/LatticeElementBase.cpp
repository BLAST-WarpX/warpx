/* Copyright 2022 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "LatticeElementBase.H"
#include "Utils/Parser/ParserUtils.H"

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

void
LatticeElementBase::ReadInputs (amrex::ParmParse const & pp_element, amrex::ParticleReal & z_location)
{
    // Read in the length of the element, save its start and end, and update z_location
    amrex::ParticleReal ds = 0; // Quiet GCC warning maybe-uninitialized
    utils::parser::getWithParser(pp_element, "ds", ds);

    m_zs = z_location;
    z_location += ds;
    m_ze = z_location;
}
