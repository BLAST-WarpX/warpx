/* Copyright 2022-2023 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of WarpX.
 *
 * Authors: David Grote, Axel HUebl
 * License: BSD-3-Clause-LBNL
 */
#include "AcceleratorLattice.H"
#include "LatticeElements/Drift.H"
#include "LatticeElements/HardEdgedQuadrupole.H"
#include "LatticeElements/HardEdgedPlasmaLens.H"
#include "LatticeElements/LatticeElementTable.H"
#include "LatticeElements/Sol.H"

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace
{
    /** \brief Read in an element of the given type and add it at the end of its table
     *
     * @param[inout] table the elements of this type
     * @param[in] element_name the name of the element in the inputs
     * @param[in] pp_element The ParmParse instance to read in the data
     * @param[inout] z_location The current z location in the lattice, moved to the end of the element
     */
    template <typename T_Element>
    void AddElement (LatticeElementTable<T_Element> & table, std::string const & element_name,
                     amrex::ParmParse const & pp_element, amrex::ParticleReal & z_location)
    {
        T_Element element;
        element.ReadInputs(pp_element, z_location);
        table.push_back(element_name, element);
    }

    /** \brief Abort if the fields of elements of the same type overlap or are not in order along z
     *
     * The element finder only finds one element of each type at a given location.
     *
     * @param[in] table the elements of this type
     */
    template <typename T_Element>
    void CheckFieldOverlap (LatticeElementTable<T_Element> const & table)
    {
        for (int i = 1; i < table.size(); ++i) {
            amrex::ParticleReal const end = table[i-1].field_end();
            amrex::ParticleReal const start = table[i].field_start();
            // Fields that touch each other can overlap by the round-off of the summed-up lengths
            amrex::ParticleReal const tolerance = 100 * std::numeric_limits<amrex::ParticleReal>::epsilon()
                * std::max(std::abs(start), std::abs(end));
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(start >= end - tolerance,
                "The fields of the lattice elements " + table.names()[i-1] + " and " + table.names()[i]
                + " overlap, including their fringe fields. This is not supported yet for elements of the same type.");
        }
    }
}


AcceleratorLattice::AcceleratorLattice ()
{

#if defined(WARPX_ZINDEX)

    using namespace amrex::literals;

    /* Get the inputs for and initialize all of the lattice element types */
    amrex::ParticleReal z_location = 0._prt;
    ReadLattice("lattice", z_location);

    CheckFieldOverlap(m_sol);

#else

    // The lattice elements are laid out along z, which these geometries do not have
    amrex::ParmParse const pp_lattice("lattice");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(!pp_lattice.contains("elements"),
        "The accelerator lattice (lattice.elements) is not supported in the RCYLINDER and RSPHERE geometries.");

#endif

}

void
AcceleratorLattice::ReadLattice (std::string const & root_name, amrex::ParticleReal & z_location)
{
    std::vector<std::string> open_lines;
    ReadLattice(root_name, z_location, open_lines);
}

void
AcceleratorLattice::ReadLattice (std::string const & root_name, amrex::ParticleReal & z_location,
                                 std::vector<std::string> & open_lines)
{
    // A line that contains itself, directly or through other lines, would be read forever.
    // Using the same line several times one after the other is fine.
    if (std::ranges::find(open_lines, root_name) != open_lines.end()) {
        std::string chain;
        for (std::string const & line : open_lines) { chain += line + " -> "; }
        WARPX_ABORT_WITH_MESSAGE("The accelerator lattice line " + root_name + " contains itself: " + chain + root_name);
    }
    open_lines.push_back(root_name);

    amrex::ParmParse pp_lattice(root_name);
    std::vector<std::string> lattice_elements;
    pp_lattice.queryarr("elements", lattice_elements);

    if (!lattice_elements.empty()) {
        m_lattice_defined = true;
    }

    bool reverse = false;
    pp_lattice.queryAdd("reverse", reverse);

    if (reverse) {
        std::ranges::reverse(lattice_elements);
    }

    // Loop through lattice elements
    for (std::string const & element_name : lattice_elements) {
        // Check the element type
        amrex::ParmParse const pp_element(element_name);
        std::string element_type;
        pp_element.get("type", element_type);

        // Initialize the corresponding element according to its type
        if (element_type == "drift") {
            AddElement(m_drift, element_name, pp_element, z_location);
        }
        else if (element_type == "quad") {
            AddElement(m_quad, element_name, pp_element, z_location);
        }
        else if (element_type == "plasmalens") {
            AddElement(m_plasmalens, element_name, pp_element, z_location);
        }
        else if (element_type == "sol") {
            AddElement(m_sol, element_name, pp_element, z_location);
        }
        else if (element_type == "line") {
            ReadLattice(element_name, z_location, open_lines);
        }
        else {
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(false,
                "ERROR: Unknown accelerator lattice element type " + element_type);
        }
    }

    open_lines.pop_back();
}

void
AcceleratorLattice::InitElementFinder (
    int const lev, amrex::Real const gamma_boost,
    const amrex::Vector<amrex::Real>& time,
    amrex::BoxArray const & ba, amrex::DistributionMapping const & dm)
{
    if (m_lattice_defined) {
        if (lev >= static_cast<int>(m_element_finder.size())) {
            m_element_finder.resize(lev + 1);
        }
        m_element_finder[lev] = std::make_unique<amrex::LayoutData<LatticeElementFinder>>(ba, dm);
        for (amrex::MFIter mfi(*m_element_finder[lev]); mfi.isValid(); ++mfi)
        {
            (*m_element_finder[lev])[mfi].InitElementFinder(lev, gamma_boost, time, mfi, *this);
        }
    }
}

void
AcceleratorLattice::UpdateElementFinder (int const lev, const amrex::Vector<amrex::Real>& time) // NOLINT(readability-make-member-function-const)
{                                                       // Technically clang-tidy is correct because
                                                        // m_element_finder holds unique_ptrs, not const*.
    if (m_lattice_defined) {
        for (amrex::MFIter mfi(*m_element_finder[lev]); mfi.isValid(); ++mfi)
        {
            (*m_element_finder[lev])[mfi].UpdateIndices(lev, mfi, *this, time);
        }
    }
}

LatticeElementFinderDevice
AcceleratorLattice::GetFinderDeviceInstance (WarpXParIter const& a_pti, int const a_offset, amrex::Real const time,
                                             amrex::Real const push_t_start, amrex::Real const push_t_end) const
{
    const LatticeElementFinder & finder = (*m_element_finder[a_pti.GetLevel()])[a_pti];
    return finder.GetFinderDeviceInstance(a_pti, a_offset, *this, time, push_t_start, push_t_end);
}
