/* Copyright 2022 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_ACCELERATORLATTICE_ACCELERATORLATTICE_H_
#define WARPX_ACCELERATORLATTICE_ACCELERATORLATTICE_H_

#include "LatticeElementFinder.H"
#include "LatticeElements/Drift.H"
#include "LatticeElements/HardEdgedQuadrupole.H"
#include "LatticeElements/HardEdgedPlasmaLens.H"
#include "LatticeElements/LatticeElementTable.H"
#include "LatticeElements/Sol.H"

#include <AMReX_REAL.H>

#include <string>
#include <vector>

/* \brief AcceleratorLattice contains the lattice elements, which are the same on all levels of refinement */
class AcceleratorLattice
{
public:

    AcceleratorLattice ();

    /**
     * \brief Read in the MAD like lattice description
     *
     * @param[in] root_name base name for the input variables
     * @param[in] z_location starting z location for the lattice
     */
    void
    ReadLattice (std::string const & root_name, amrex::ParticleReal & z_location);

    /* Flags where any lattice elements have been specified by the user */
    bool m_lattice_defined = false;

    /* All of the available lattice element types */
    LatticeElementTable<Drift> m_drift;
    LatticeElementTable<HardEdgedQuadrupole> m_quad;
    LatticeElementTable<HardEdgedPlasmaLens> m_plasmalens;
    LatticeElementTable<Sol> m_sol;

private:

    /**
     * \brief Read in the MAD like lattice description of a line
     *
     * @param[in] root_name base name for the input variables of the line
     * @param[in,out] z_location starting z location for the line, updated to its end
     * @param[in,out] open_lines names of the lines that are currently being read,
     *                to detect a line that contains itself
     */
    void
    ReadLattice (std::string const & root_name, amrex::ParticleReal & z_location,
                 std::vector<std::string> & open_lines);

};

#endif // WARPX_ACCELERATORLATTICE_ACCELERATORLATTICE_H_
